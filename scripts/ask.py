#!/usr/bin/env python3
"""
Simple CLI to ask medical questions.

Usage:
    python scripts/ask.py "What are the side effects of metformin?"
    python scripts/ask.py  # Interactive mode
"""

import asyncio
import sys

from src.vectorstore.pinecone_store import PineconeVectorStore
from src.embeddings.sentence_transformer import SentenceTransformerEmbedding
from src.llm.groq_llm import GroqLLM
from src.llm.base import Message
from src.vectorstore.base import SearchQuery


async def query_system(question: str, embedder, store, llm):
    """Query the medical intelligence system."""
    # Search for relevant context
    query_embedding = embedder.embed_query(question)
    results = await store.search(SearchQuery(query_embedding=query_embedding, top_k=5))

    if not results:
        return "No relevant information found in the database.", []

    # Build context from results
    context = '\n\n'.join([
        f'[{r.section_name}] (Drug: {", ".join(r.metadata.get("drug_names", []))}): {r.content}'
        for r in results
    ])

    # Generate response
    prompt = f'''You are a medical information assistant for healthcare professionals.
Answer the question based on the provided FDA drug label context.
Be concise but thorough. Include relevant drug names and cite sections.
Add a brief disclaimer at the end.

Context:
{context}

Question: {question}

Answer:'''

    response = await llm.generate([Message.user(prompt)], max_tokens=600)
    return response.content, results


async def interactive_mode():
    """Run interactive query session."""
    print("=" * 60)
    print("  MEDICAL INTELLIGENCE - Interactive Query")
    print("=" * 60)
    print("Loading components...")

    # Initialize once
    embedder = SentenceTransformerEmbedding()
    store = PineconeVectorStore()
    await store.initialize()
    llm = GroqLLM()

    # Pre-load embedding model
    embedder.embed_query("test")

    print("Ready! Type your question (or 'quit' to exit)\n")

    while True:
        try:
            question = input("\n>> ").strip()

            if not question:
                continue
            if question.lower() in ('quit', 'exit', 'q'):
                break

            print("\nSearching and generating response...\n")
            answer, sources = await query_system(question, embedder, store, llm)

            print("-" * 60)
            print(answer)
            print("-" * 60)
            print(f"[{len(sources)} sources retrieved]")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")

    await store.close()
    print("\nGoodbye!")


async def single_query(question: str):
    """Run a single query."""
    embedder = SentenceTransformerEmbedding()
    store = PineconeVectorStore()
    await store.initialize()
    llm = GroqLLM()

    # Pre-load
    embedder.embed_query("test")

    answer, sources = await query_system(question, embedder, store, llm)

    print("\n" + "=" * 60)
    print(f"Question: {question}")
    print("=" * 60)
    print(answer)
    print("-" * 60)
    print(f"[{len(sources)} sources retrieved]")

    await store.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Single question mode
        question = " ".join(sys.argv[1:])
        asyncio.run(single_query(question))
    else:
        # Interactive mode
        asyncio.run(interactive_mode())
