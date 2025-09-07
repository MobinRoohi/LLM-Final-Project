from datasets import load_dataset, Dataset
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from getpass import getpass
from tqdm import tqdm
import os


class PeerRead:
    def __init__(self, subset="validation", max_length=100000):
        # Load both splits (aligned by index)
        self.parsed = load_dataset("allenai/peer_read", "parsed_pdfs", split=subset, trust_remote_code=True)
        self.reviews = load_dataset("allenai/peer_read", "reviews", split=subset, trust_remote_code=True)
        self.max_length = max_length
        # Merge them
        self.dataset = self._merge_datasets()

    def _merge_datasets(self):
        merged = []
        for parsed_ex, review_ex in zip(self.parsed, self.reviews):
            metadata = parsed_ex.get('metadata', {})

            # Prefer title/abstract from reviews
            title = review_ex.get('title') or metadata.get('title') or ""
            abstract = review_ex.get('abstract', "")

            # Sections from parsed PDFs
            sections = metadata.get('sections', {})
            headings = sections.get('heading', [])
            texts = sections.get('text', [])
            conf = review_ex.get('conference', "")
            comments = review_ex.get('comments', "")

            # Build combined text
            paper_text = f"Title: {title}\n\nAbstract:\n{abstract}\n\n"
            for header, text in zip(headings, texts):
                paper_text += f"{header}\n{text}\n"
            if len(paper_text) >= self.max_length:
                paper_text = None

            merged.append({
                "paper_text": paper_text,
                "reviews": review_ex.get('reviews', []),
                "accepted": review_ex.get('accepted', None),
                "title": title,
                "abstract": abstract,
                "conference": conf,
                "comments": comments,
            })

        return Dataset.from_list(merged)

    def get_dataset(self):
        return self.dataset

    def filter_missing(self):
        self.dataset = self.dataset.filter(lambda x: x['paper_text'] is not None)
        return self

    def filter_out_arxiv_papers(self):
        self.dataset = self.dataset.filter(lambda x: "arxiv" not in x['conference'])
        return self
    

class PeerReadRAG:
    def __init__(
        self, 
        gemini_api_key=None, 
        dataset_name="allenai/peer_read", 
        index_path="faiss_peeread_index", 
        config="reviews", 
        split="train"
        ):

        self.dataset_name = dataset_name
        self.index_path = index_path
        self.config = config
        self.split = split
        self.gemini_api_key = gemini_api_key
        self.vstore = self._load_faiss_index_local()
        if self.vstore is None:
            self.docs = self._load_peeread_abstracts()
            self.vstore = self._build_and_save_faiss_index(self.docs)

    
    def _load_peeread_abstracts(self):
        dataset = load_dataset(self.dataset_name, self.config, split=self.split, trust_remote_code=True)

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ".", " "]
        )

        docs = []
        for paper in dataset:
            abstract = paper.get("abstract")
            title = paper.get("title", "Untitled")
            conf = paper.get("conference", "Unknown")
            year = paper.get("year", None)

            if abstract and isinstance(abstract, str) and len(abstract.strip()) > 20:
                chunks = text_splitter.split_text(abstract.strip())

                for i, chunk in enumerate(chunks):
                    doc = Document(
                        page_content=chunk,
                        metadata={
                            "title": title,
                            "conference": conf,
                            "year": year,
                            "chunk_id": i
                        }
                    )
                    docs.append(doc)

        print(f"Loaded {len(docs)} chunked abstract documents from PeerRead.")
        return docs

    
    def _build_and_save_faiss_index(self, docs,):
        # Save index to disk
        if not os.path.exists(self.index_path):
            os.makedirs(self.index_path)

        # Embed documents
        # embedding_model = GoogleGenerativeAIEmbeddings(
        #     model="models/embedding-001", 
        #     api_key=self.gemini_api_key
        # )

        embedding_model = HuggingFaceEmbeddings(
                model_name="BAAI/bge-small-en",
                model_kwargs={"device": "cuda"},
                encode_kwargs={"normalize_embeddings": True}
            )

        # Build FAISS index
        vectorstore = FAISS.from_documents(tqdm(docs), embedding=embedding_model)
        vectorstore.save_local(self.index_path)
        print(f"FAISS index saved to: {self.index_path}")

        return vectorstore
    

    def _load_faiss_index_local(self):
        if not os.path.isdir(self.index_path):
            print(f"FAISS index not found at: {self.index_path}")
            return None

        # embedding_model = GoogleGenerativeAIEmbeddings(
        #     model="models/embedding-001", 
        #     api_key=self.gemini_api_key
        # )

        embedding_model = HuggingFaceEmbeddings(
                model_name="BAAI/bge-small-en",
                model_kwargs={"device": "cuda"},
                encode_kwargs={"normalize_embeddings": True}
            )
        
        print(f"Loading FAISS index from: {self.index_path}")
        return FAISS.load_local(self.index_path, embeddings=embedding_model, allow_dangerous_deserialization=True)
    
    def retrieve_similar_abstracts(self, query, k=5):
        if self.vstore is None:
            raise RuntimeError("Vectorstore is not initialized.")
        return self.vstore.similarity_search(query, k=k)




if __name__ == "__main__":
    merged = PeerRead(subset="validation").filter_missing().filter_out_arxiv_papers().get_dataset()
    print(merged[0].keys())  # ['paper_text', 'reviews', 'accepted', 'title', 'abstract']

    rag = PeerReadRAG(getpass('Enter your Gemini API Key: '))
    
    results = rag.retrieve_similar_abstracts("Transformers in natural language understanding")
    for doc in results:
        print(doc.metadata["title"], "\n", doc.page_content, "\n")
