"""
Vector store implementations for Medical Intelligence.
"""

from src.vectorstore.base import BaseVectorStore, SearchResult, SearchQuery
from src.vectorstore.pinecone_store import PineconeVectorStore
from src.vectorstore.collection_manager import CollectionManager
from config.settings import get_settings


def get_vector_store() -> BaseVectorStore:
    """
    Factory function to get the configured vector store.

    Returns:
        BaseVectorStore instance based on VECTOR_DB_PROVIDER setting
    """
    settings = get_settings()
    provider = settings.vector_db_provider.lower()

    if provider == "pinecone":
        return PineconeVectorStore()
    elif provider == "milvus":
        # Lazy import to avoid pymilvus dependency when not needed
        from src.vectorstore.milvus_store import MilvusVectorStore
        return MilvusVectorStore()
    else:
        raise ValueError(f"Unknown vector database provider: {provider}")


__all__ = [
    "BaseVectorStore",
    "SearchResult",
    "SearchQuery",
    "PineconeVectorStore",
    "CollectionManager",
    "get_vector_store",
]
