from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from src.evaluator import decision_from_review
import src.prompts as prompts

class Baseline:

    def __init__(self, GEMINI_API_KEY, OPENROUTER_API_KEY, model_name = "gemini-2.0-flash", temperature=0):
        self.GEMINI_API_KEY = GEMINI_API_KEY
        self.OPENROUTER_API_KEY = OPENROUTER_API_KEY
        # Create LLM agent
        if "gemini" in model_name:
            self.chat_model = ChatGoogleGenerativeAI(
                model=model_name,
                temperature=temperature,
                api_key=self.GEMINI_API_KEY,
            )
        elif "openai" in model_name:
            self.chat_model = ChatOpenAI(
                model=model_name,
                temperature=temperature,
                api_key=self.OPENROUTER_API_KEY,
                base_url="https://openrouter.ai/api/v1",
            )
        else:
            assert "openai" in model_name

        print("Model used for baseline: ", model_name)

    def review(self, paper : str):

        # System prompt
        system_message = SystemMessage(
            content=(prompts.BASELINE_PROMPT)
        )

        # Prompt with paper info    
        human_message = HumanMessage(content=f"Paper: {paper}\nReview:\n")
        messages = [system_message, human_message]

        # Invoke the model with the messages
        response = self.chat_model.invoke(messages)
        response_text = response.content.strip()

        decision = decision_from_review(response_text, 4)

        return response_text, decision
        
    def chat(self, msg : str):
        human_message = HumanMessage(
            content=msg
        )
        messages = [human_message]

        # Invoke the model with the messages
        response = self.chat_model.invoke(messages)
        response_text = response.content.strip()

        return response_text