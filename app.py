"""
Medical Intelligence - Full RAG System with Streamlit
"""

import os
import streamlit as st
import httpx
from groq import Groq
from pinecone import Pinecone

# Page config
st.set_page_config(
    page_title="Medical Intelligence",
    page_icon="💊",
    layout="centered",
)

# Initialize clients
@st.cache_resource
def init_clients():
    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    pinecone_client = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index_name = os.getenv("PINECONE_INDEX_NAME", "medical-docs")
    index = pinecone_client.Index(index_name)
    return groq_client, index

groq_client, index = init_clients()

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
        query_embedding = get_embedding(query)
        results = index.query(
            vector=query_embedding,
            top_k=top_k,
            namespace="medical-docs",
            include_metadata=True,
        )

        contexts = []
        for match in results.matches:
            if match.score > 0.3:
                metadata = match.metadata or {}
                contexts.append({
                    "content": metadata.get("content", ""),
                    "source": metadata.get("source_name", "FDA"),
                    "drugs": metadata.get("drug_names", []),
                    "score": match.score,
                })
        return contexts
    except Exception as e:
        st.error(f"Search error: {e}")
        return []

def generate_response(query: str, contexts: list, history: list) -> str:
    """Generate response using Groq."""

    system_prompt = """You are Medical Intelligence, an AI medical information assistant with FDA drug database access.

Provide accurate, evidence-based information about medications, interactions, side effects, and dosages.
Base answers on the provided FDA context. Include warnings and recommend consulting healthcare providers."""

    # Build context
    context_text = ""
    if contexts:
        context_text = "\n\n".join([f"[{c['source']}]: {c['content']}" for c in contexts])

    messages = [{"role": "system", "content": system_prompt}]

    # Add history
    for h in history:
        messages.append({"role": h["role"], "content": h["content"]})

    # Add current query with context
    if context_text:
        user_msg = f"FDA Context:\n{context_text}\n\nQuestion: {query}"
    else:
        user_msg = query

    messages.append({"role": "user", "content": user_msg})

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=0.1,
        max_tokens=2048,
    )

    return response.choices[0].message.content

# UI
st.title("💊 Medical Intelligence")
st.caption("AI-powered Medical Information Assistant with RAG")

st.markdown("""
**Powered by:** Pinecone Vector DB | Groq LLM | HuggingFace Embeddings

Ask about medications, drug interactions, side effects, and dosages.
""")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Example queries
if not st.session_state.messages:
    st.markdown("**Example questions:**")
    cols = st.columns(2)
    examples = [
        "What are the side effects of metformin?",
        "Can I take ibuprofen with blood thinners?",
        "What is lisinopril used for?",
        "Drug interactions of omeprazole?",
    ]
    for i, example in enumerate(examples):
        if cols[i % 2].button(example, key=f"ex_{i}"):
            st.session_state.pending_query = example
            st.rerun()

# Handle pending query from examples
if "pending_query" in st.session_state:
    query = st.session_state.pending_query
    del st.session_state.pending_query

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching FDA database..."):
            contexts = search_pinecone(query)

        with st.spinner("Generating response..."):
            response = generate_response(query, contexts, st.session_state.messages[:-1])

        # Add citations
        if contexts:
            sources = set([c["source"] for c in contexts])
            response += f"\n\n**Sources:** {', '.join(sources)}"

        response += "\n\n---\n*Disclaimer: For educational purposes only. Consult a healthcare provider for medical advice.*"

        st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})

# Chat input
if query := st.chat_input("Ask about medications..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching FDA database..."):
            contexts = search_pinecone(query)

        with st.spinner("Generating response..."):
            response = generate_response(query, contexts, st.session_state.messages[:-1])

        if contexts:
            sources = set([c["source"] for c in contexts])
            response += f"\n\n**Sources:** {', '.join(sources)}"

        response += "\n\n---\n*Disclaimer: For educational purposes only. Consult a healthcare provider for medical advice.*"

        st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})

# Sidebar
with st.sidebar:
    st.markdown("### About")
    st.markdown("""
    Medical Intelligence uses RAG (Retrieval Augmented Generation) to provide
    evidence-based medical information from FDA drug databases.

    **Features:**
    - 3,000+ FDA drug records
    - Drug interaction checking
    - Side effects information
    - Dosage guidance
    """)

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
