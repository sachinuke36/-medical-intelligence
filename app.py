"""
Medical Intelligence - Gradio Interface for Hugging Face Spaces
"""

import os
import gradio as gr
import httpx
from typing import List, Tuple

# API Configuration - Set your backend URL here or use environment variable
API_URL = os.getenv("API_URL", "http://localhost:8000")

# For HF Spaces, we'll run the backend locally
# Import backend components
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

# Initialize backend components
from config.settings import get_settings
from src.graph.supervisor import MedicalSupervisor, SupervisorConfig
from src.retrieval.service import RetrievalService
from src.vectorstore.pinecone_store import PineconeVectorStore
from src.embeddings.sentence_transformer import SentenceTransformerEmbedding
from src.llm.groq_llm import GroqLLM

# Global instances
supervisor = None
retrieval_service = None

async def initialize():
    """Initialize all services."""
    global supervisor, retrieval_service

    if supervisor is not None:
        return

    settings = get_settings()

    # Initialize components
    embedding = SentenceTransformerEmbedding()
    vector_store = PineconeVectorStore()
    await vector_store.initialize()

    retrieval_service = RetrievalService(
        vector_store=vector_store,
        embedding=embedding,
    )

    llm = GroqLLM()

    supervisor = MedicalSupervisor(
        retrieval_service=retrieval_service,
        llm=llm,
        config=SupervisorConfig(
            enable_multi_agent=True,
            include_disclaimer=True,
        ),
    )

    print("Services initialized successfully!")

async def chat(message: str, history: List[Tuple[str, str]]) -> str:
    """Process a chat message and return response."""
    global supervisor

    # Initialize on first message
    if supervisor is None:
        await initialize()

    try:
        # Process the query
        result = await supervisor.process(
            query=message,
            session_id=None,
        )

        response = result.response

        # Add citations if available
        if result.citations:
            response += "\n\n**Sources:**\n"
            for i, citation in enumerate(result.citations[:3], 1):
                source = citation.get("source_name", "FDA")
                response += f"- {source}\n"

        # Add disclaimer
        response += "\n\n---\n*This information is for educational purposes only. Always consult a healthcare provider.*"

        return response

    except Exception as e:
        return f"I apologize, but I encountered an error processing your question. Please try again.\n\nError: {str(e)}"

# Create Gradio interface
with gr.Blocks(
    title="Medical Intelligence",
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="gray",
    ),
) as demo:
    gr.Markdown(
        """
        # Medical Intelligence
        ### AI-Powered Medical Information Assistant

        Ask questions about medications, drug interactions, side effects, dosages, and more.

        **Example questions:**
        - What are the side effects of metformin?
        - Can I take ibuprofen with blood thinners?
        - What is the recommended dosage for lisinopril?
        - What are the interactions between aspirin and warfarin?
        """
    )

    chatbot = gr.Chatbot(
        label="Chat",
        height=500,
        show_copy_button=True,
    )

    msg = gr.Textbox(
        label="Your Question",
        placeholder="Ask about medications, interactions, side effects...",
        lines=2,
    )

    with gr.Row():
        submit = gr.Button("Send", variant="primary")
        clear = gr.Button("Clear")

    # Example queries
    gr.Examples(
        examples=[
            "What are the common side effects of metformin?",
            "Can I take aspirin with warfarin?",
            "What is lisinopril used for?",
            "What are the drug interactions of omeprazole?",
            "Is it safe to take ibuprofen during pregnancy?",
        ],
        inputs=msg,
    )

    gr.Markdown(
        """
        ---
        **Disclaimer:** This AI assistant provides general medical information for educational purposes only.
        It is not a substitute for professional medical advice, diagnosis, or treatment.
        Always consult with a qualified healthcare provider before making any changes to your medication regimen.
        """
    )

    # Event handlers
    async def respond(message, chat_history):
        bot_message = await chat(message, chat_history)
        chat_history.append((message, bot_message))
        return "", chat_history

    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    submit.click(respond, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: None, None, chatbot, queue=False)

# Launch the app
if __name__ == "__main__":
    import asyncio
    asyncio.run(initialize())
    demo.launch()
