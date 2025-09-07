from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START
from functools import partial
from typing import Optional
from src.dataset import PeerReadRAG
from src.evaluator import decision_from_review
import src.prompts as prompts


class MessageStructure(MessagesState):
    paper_text: str
    micro_review_dict : dict
    final_review: str
    rag_context: str

class CritiqueNet:

    def __init__(
        self,
        GEMINI_API_KEY: Optional[str] = None,
        OPENROUTER_API_KEY: Optional[str] = None,
        model_name: str = "gemini-2.0-flash",
        use_rag: bool = False,
        writer_rag: bool = False,
        rag_top_k: int = 5,
        rag: Optional[PeerReadRAG] = None,
    ):
        self.chat_graph = StateGraph(MessageStructure)
        self.evaluation_goals = ["Clarity", "Originality", "Contribution", "Correctness", "Errors"]
        self.GEMINI_API_KEY = GEMINI_API_KEY
        self.OPENROUTER_API_KEY = OPENROUTER_API_KEY
        self.model_name = model_name
        self.use_rag = use_rag
        self.writer_rag = writer_rag
        self.rag_top_k = rag_top_k
        self.rag = rag if rag is not None else (PeerReadRAG(self.GEMINI_API_KEY) if use_rag else None)
    

        self.chat_graph.add_node(
            "clarity_agent",
            partial(self.micro_review_nodes, evaluation_goal="Clarity", system_prompt_msg=prompts.CLARITY_PROMPT)
        )
        self.chat_graph.add_node(
            "originality_agent",
            partial(self.micro_review_nodes, evaluation_goal="Originality", system_prompt_msg=prompts.ORIGINALITY_PROMPT)
        )
        self.chat_graph.add_node(
            "contribution_agent",
            partial(self.micro_review_nodes, evaluation_goal="Contribution", system_prompt_msg=prompts.CONTRIBUTION_PROMPT)
        )
        self.chat_graph.add_node(
            "correctness_agent",
            partial(self.micro_review_nodes, evaluation_goal="Correctness", system_prompt_msg=prompts.CORRECTNESS_PROMPT)
        )
        self.chat_graph.add_node(
            "error_finder_agent",
            partial(self.micro_review_nodes, evaluation_goal="Errors", system_prompt_msg=prompts.ERRORS_PROMPT)
        )
        self.chat_graph.add_node(
            "writer_agent",
            partial(self.writer_agent, system_prompt_msg=prompts.WRITER_PROMPT)
        )
        

        # Edges
        self.chat_graph.add_edge(START, "clarity_agent")
        self.chat_graph.add_edge("clarity_agent", "originality_agent")
        self.chat_graph.add_edge("originality_agent", "contribution_agent")
        self.chat_graph.add_edge("contribution_agent", "correctness_agent")
        self.chat_graph.add_edge("correctness_agent", "error_finder_agent")
        self.chat_graph.add_edge("error_finder_agent", "writer_agent")
        

        self.chat_graph = self.chat_graph.compile()

    def return_graph(self):
        return self.chat_graph
    

    def run_graph(self, text):
        rag_context = ""
        if self.use_rag and self.rag is not None:
            try:
                results = self.rag.retrieve_similar_abstracts(text, k=self.rag_top_k)
                rag_chunks = []
                for doc in results:
                    title = doc.metadata.get("title", "Untitled") if hasattr(doc, "metadata") else "Untitled"
                    rag_chunks.append(f"Title: {title}\n{doc.page_content}")
                rag_context = "\n\n".join(rag_chunks)
            except Exception as e:
                rag_context = f"[RAG retrieval failed: {e}]"

        response = self.chat_graph.invoke(
            MessagesState(
                paper_text=text,
                micro_review_dict=dict(),
                final_review=None,
                rag_context=rag_context,
            )
        )
        final_review = response["final_review"]
        final_decision = decision_from_review(final_review, 5)
        return final_review, final_decision


    def micro_review_nodes(
        self, 
        state: MessageStructure, 
        evaluation_goal: str,
        system_prompt_msg: str,
        temperature=0,
        ) -> MessagesState:

        # System prompt of the agent
        system_message = SystemMessage(content=system_prompt_msg)

        # Paper prompt
        human_msg = (
            f"""
            ===== Paper Text =====
            {state['paper_text']}\n
            """
        )
        if state.get("rag_context"):
            human_msg += f"\n===== Retrieved Context =====\n{state['rag_context']}\n"
        human_msg += f"==== {evaluation_goal} Evaluation ====\n"
        human_message = HumanMessage(content=human_msg)
        messages = [system_message, human_message]

        # Create LLM agent
        if "gemini" in self.model_name:
            node_agent = ChatGoogleGenerativeAI(
                model=self.model_name,
                temperature=temperature,
                api_key=self.GEMINI_API_KEY,
            )
        elif "openai" in self.model_name:
            node_agent = ChatOpenAI(
                model=self.model_name,
                temperature=temperature,
                api_key=self.OPENROUTER_API_KEY,
                base_url="https://openrouter.ai/api/v1",
            )

        print("Model used for micro-review agents: ", self.model_name)

        # Invoke the agent
        response = node_agent.invoke(messages)
        response_text = response.content.strip() 

        # Set in the MessageStructure format
        state["micro_review_dict"][evaluation_goal] = response_text
        
        return state
    
    
    def writer_agent(
        self, 
        state: MessageStructure, 
        system_prompt_msg: str,
        temperature=0,
        ) -> MessagesState:

        # System prompt of the agent
        system_message = SystemMessage(content=system_prompt_msg)

        # Concatenated reviews
        human_msg = (
            f"""
            ===== Micro Reviews =====\n
            """
        )

        if self.writer_rag and state.get("rag_context"):
            human_msg += f"\n===== Retrieved Context =====\n{state['rag_context']}\n"

        for goal in self.evaluation_goals:
            human_msg += f"{goal} Review: {state['micro_review_dict'][goal]}\n"
        
        print(f"\n\nThe concatenated reviews are:\n{human_msg}\n\n\n")
        human_message = HumanMessage(content=human_msg)
        messages = [system_message, human_message]

        # Create LLM agent
        if "gemini" in self.model_name:
            node_agent = ChatGoogleGenerativeAI(
                model=self.model_name,
                temperature=temperature,
                api_key=self.GEMINI_API_KEY,
            )
        elif "openai" in self.model_name:
            node_agent = ChatOpenAI(
                model=self.model_name,
                temperature=temperature,
                api_key=self.OPENROUTER_API_KEY,
                base_url="https://openrouter.ai/api/v1",
            )
        print("Model used for final review agent: ", self.model_name)

        # Invoke the agent
        response = node_agent.invoke(messages)
        response_text = response.content.strip() 

        # Set in the MessageStructure format
        state["final_review"] = response_text
        
        return state


