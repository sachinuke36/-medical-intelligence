"""
Medical Intelligence - Full RAG System for HuggingFace Spaces
Uses HF Inference API for embeddings (no local PyTorch needed)
"""

import os
import gradio as gr
import httpx
from groq import Groq
from pinecone import Pinecone

# Initialize clients
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

pinecone_client = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX_NAME", "medical-docs")
index = pinecone_client.Index(index_name)

# HF Inference API for embeddings
HF_API_URL = "https://api-inference.huggingface.co/pipeline/feature-extraction/sentence-transformers/all-MiniLM-L6-v2"
HF_TOKEN = os.getenv("HF_TOKEN", "")

def get_embedding(text: str) -> list:
    """Get embedding using HF Inference API."""
    headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}

    response = httpx.post(
        HF_API_URL,
        headers=headers,
        json={"inputs": text, "options": {"wait_for_model": True}},
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()

def search_pinecone(query: str, top_k: int = 5) -> list:
    """Search Pinecone for relevant medical information."""
    try:
        # Get query embedding
        query_embedding = get_embedding(query)

        # Search Pinecone
        results = index.query(
            vector=query_embedding,
            top_k=top_k,
            namespace="medical-docs",
            include_metadata=True,
        )

        # Extract content from results
        contexts = []
        for match in results.matches:
            if match.score > 0.3:  # Relevance threshold
                metadata = match.metadata or {}
                content = metadata.get("content", "")
                source = metadata.get("source_name", "FDA")
                drug_names = metadata.get("drug_names", [])

                contexts.append({
                    "content": content,
                    "source": source,
                    "drugs": drug_names,
                    "score": match.score,
                })

        return contexts

    except Exception as e:
        print(f"Pinecone search error: {e}")
        return []

def build_context(search_results: list) -> str:
    """Build context string from search results."""
    if not search_results:
        return ""

    context_parts = []
    for i, result in enumerate(search_results, 1):
        context_parts.append(
            f"[Source {i}: {result['source']}]\n{result['content']}\n"
        )

    return "\n".join(context_parts)

def build_citations(search_results: list) -> str:
    """Build citations from search results."""
    if not search_results:
        return ""

    citations = []
    sources_seen = set()

    for result in search_results:
        source = result['source']
        if source not in sources_seen:
            sources_seen.add(source)
            drugs = ", ".join(result['drugs'][:3]) if result['drugs'] else "General"
            citations.append(f"- {source}: {drugs}")

    return "\n".join(citations)

# System prompt
SYSTEM_PROMPT = """You are Medical Intelligence, an AI-powered medical information assistant with access to FDA drug databases.

You provide accurate, evidence-based information about:
- Medications and their uses
- Drug interactions and safety
- Side effects and warnings
- Dosage guidance

IMPORTANT RULES:
1. Base your answers on the provided context from FDA sources
2. Include relevant warnings and contraindications from the context
3. If the context doesn't contain relevant information, say so
4. Recommend consulting a healthcare provider for personal medical decisions
5. Never diagnose conditions or replace professional medical advice

Format responses clearly with sections when appropriate."""

def chat(message: str, history: list) -> str:
    """Process chat with RAG."""

    # Search for relevant information
    search_results = search_pinecone(message, top_k=5)
    context = build_context(search_results)
    citations = build_citations(search_results)

    # Build messages
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Add history
    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})

    # Add current message with context
    if context:
        user_content = f"""Based on the following medical information from FDA sources:

{context}

User Question: {message}

Please provide a comprehensive answer based on the above information."""
    else:
        user_content = message

    messages.append({"role": "user", "content": user_content})

    try:
        # Call Groq
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.1,
            max_tokens=2048,
        )

        answer = response.choices[0].message.content

        # Add citations
        if citations:
            answer += f"\n\n**Sources:**\n{citations}"

        # Add disclaimer
        answer += "\n\n---\n*Disclaimer: This information is from FDA sources and is for educational purposes only. Consult a healthcare provider for medical advice.*"

        return answer

    except Exception as e:
        return f"Error: {str(e)}"

# Create Gradio interface
demo = gr.ChatInterface(
    fn=chat,
    title="💊 Medical Intelligence",
    description="""**AI-powered Medical Information Assistant with RAG**

This system searches FDA drug databases to provide evidence-based answers about medications, interactions, side effects, and dosages.

**Powered by:** Pinecone Vector DB | Groq LLM | HuggingFace Embeddings""",
    examples=[
        "What are the side effects of metformin?",
        "Can I take ibuprofen with blood thinners?",
        "What is lisinopril used for?",
        "What are drug interactions of omeprazole?",
        "Is acetaminophen safe during pregnancy?",
    ],
    theme=gr.themes.Soft(primary_hue="blue"),
)

if __name__ == "__main__":
    demo.launch()
