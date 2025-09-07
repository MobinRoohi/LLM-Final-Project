from getpass import getpass
from src.baseline import Baseline
from src.judge import Judge
from src.critique_net import CritiqueNet
from src.dataset import PeerRead, PeerReadRAG
from src.evaluator import evaluate
from src.evaluator import normalize_ground_truth
from src.utils import print_report, print_judge_results
import argparse


def run_reviews(
        gemini_api_key: str, 
        openrouter_api_key: str, 
        model_name: str = "gemini-2.0-flash", 
        subset: str = "validation", 
        limit: int = 4, 
        filter_arxiv: bool = False,
        use_rag: bool = False,
        writer_rag: bool = False,
        rag_top_k: int = 3,
        start=0,
        end=4,
    ):
    # Load models
    rag = PeerReadRAG(gemini_api_key) if use_rag else None
    cq_net = CritiqueNet(
        gemini_api_key,
        openrouter_api_key,
        model_name=model_name,
        use_rag=use_rag,
        writer_rag=writer_rag,
        rag_top_k=rag_top_k,
        rag=rag,
    )
    baseline = Baseline(gemini_api_key, openrouter_api_key, model_name=model_name)
    judge = Judge(gemini_api_key, openrouter_api_key, model_name="gemini-2.5-flash-lite")

    # Load dataset
    ds_builder = PeerRead(subset=subset).filter_missing()
    if filter_arxiv:
        ds_builder = ds_builder.filter_out_arxiv_papers()
    peer_read_ds = ds_builder.get_dataset()

    baseline_preds = []
    baseline_gts = []
    cqnet_preds = []
    cqnet_gts = []
    jdge_chce = []

    # Iterate
    print(f"Running reviews from {start} to {end}")
    for paper in peer_read_ds.select(range(start, end)):
        # --- Baseline ---
        baseline_review, baseline_decision = baseline.review(paper['paper_text'])
        baseline_preds.append(baseline_decision)      
        baseline_gts.append(normalize_ground_truth(paper['accepted']))        
        print(f"\n{baseline_review}\n")

        # --- CritiqueNet ---
        cq_net_review, final_decision = cq_net.run_graph(paper['paper_text'])
        cqnet_preds.append(final_decision)            
        cqnet_gts.append(normalize_ground_truth(paper['accepted']))           
        print(f"\n{cq_net_review}\n")

        # --- LLM as a Judge ---
        judge_choice = judge.review(paper['paper_text'], baseline_review, cq_net_review)
        jdge_chce.append(judge_choice)
        

    baseline_report = evaluate(baseline_preds, baseline_gts)
    cqnet_report = evaluate(cqnet_preds, cqnet_gts)

    # Print classification reports
    print(f"Report from {start} to {end}:")
    print_report("Baseline", baseline_report)
    print_report("CritiqueNet", cqnet_report)

    # Print review reports
    print_judge_results(jdge_chce)

    print(f"model name = {model_name}")

        




if __name__ == '__main__':
    # Setup parser
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--model", "-m", type=str, required=True, help="Model ID for Agents and Baseline")
    arg_parser.add_argument("--start", "-s", type=int, required=True, help="The start index for the data to be processed")
    arg_parser.add_argument("--end", "-e", type=int, required=True, help="The end index for the data to be processed")
    arg_parser.add_argument("--rag", action="store_true", help="Enable RAG retrieval for micro-review agents")
    arg_parser.add_argument("--writer-rag", action="store_true", help="Enable RAG retrieval for final writer")
    arg_parser.add_argument("--rag-top-k", type=int, default=3, help="Number of retrieved chunks to pass to agents")
    
    args = arg_parser.parse_args()

    gemini_api_key = getpass('Enter your Gemini API Key: ')
    openrouter_api_key = getpass('Enter OpenRouter API Key: ')
    run_reviews(
        gemini_api_key,
        openrouter_api_key,
        model_name=args.model,
        use_rag=args.rag,
        writer_rag=args.writer_rag,
        rag_top_k=args.rag_top_k,
        start=args.start,
        end=args.end
    )