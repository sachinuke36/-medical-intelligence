"""
Base vector store interface.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

from src.models.documents import DocumentChunk


@dataclass
class SearchResult:
    """Result from vector similarity search."""

    chunk_id: str
    document_id: str
    content: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Optional fields populated from metadata
    source_name: Optional[str] = None
    source_url: Optional[str] = None
    section_name: Optional[str] = None
    drug_names: List[str] = field(default_factory=list)
    page_number: Optional[int] = None

    def __post_init__(self):
        """Extract common fields from metadata."""
        if self.metadata:
            self.source_name = self.metadata.get("source_name", self.source_name)
            self.source_url = self.metadata.get("source_url", self.source_url)
            self.section_name = self.metadata.get("section_name", self.section_name)
            self.drug_names = self.metadata.get("drug_names", self.drug_names) or []
            self.page_number = self.metadata.get("page_number", self.page_number)


@dataclass
class SearchQuery:
    """Query parameters for vector search."""

    query_embedding: List[float]
    top_k: int = 10
    score_threshold: Optional[float] = None

    # Metadata filters
    document_ids: Optional[List[str]] = None
    source_names: Optional[List[str]] = None
    document_types: Optional[List[str]] = None
    drug_names: Optional[List[str]] = None
    categories: Optional[List[str]] = None

    def has_filters(self) -> bool:
        """Check if any filters are specified."""
        return any([
            self.document_ids,
            self.source_names,
            self.document_types,
            self.drug_names,
            self.categories,
        ])


class BaseVectorStore(ABC):
    """Abstract base class for vector stores."""

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the vector store connection."""
        pass

    @abstractmethod
    async def close(self) -> None:
        """Close the vector store connection."""
        pass

    @abstractmethod
    async def insert(
        self,
        chunks: List[DocumentChunk],
    ) -> int:
        """
        Insert document chunks into the vector store.

        Args:
            chunks: List of DocumentChunk with embeddings

        Returns:
            Number of chunks inserted
        """
        pass

    @abstractmethod
    async def search(
        self,
        query: SearchQuery,
    ) -> List[SearchResult]:
        """
        Search for similar documents.

        Args:
            query: Search query parameters

        Returns:
            List of SearchResult objects
        """
        pass

    @abstractmethod
    async def delete_by_document_id(
        self,
        document_id: str,
    ) -> int:
        """
        Delete all chunks for a document.

        Args:
            document_id: Document ID to delete

        Returns:
            Number of chunks deleted
        """
        pass

    @abstractmethod
    async def delete_by_chunk_ids(
        self,
        chunk_ids: List[str],
    ) -> int:
        """
        Delete specific chunks by ID.

        Args:
            chunk_ids: List of chunk IDs to delete

        Returns:
            Number of chunks deleted
        """
        pass

    @abstractmethod
    async def get_chunk(
        self,
        chunk_id: str,
    ) -> Optional[SearchResult]:
        """
        Get a specific chunk by ID.

        Args:
            chunk_id: Chunk ID

        Returns:
            SearchResult or None if not found
        """
        pass

    @abstractmethod
    async def count(self) -> int:
        """
        Get total number of chunks in the store.

        Returns:
            Total chunk count
        """
        pass

    @abstractmethod
    async def list_documents(self) -> List[str]:
        """
        List all unique document IDs in the store.

        Returns:
            List of document IDs
        """
        pass

    # Convenience methods with default implementations

    async def search_by_embedding(
        self,
        embedding: List[float],
        top_k: int = 10,
        score_threshold: Optional[float] = None,
        **filters,
    ) -> List[SearchResult]:
        """
        Search using an embedding vector.

        Args:
            embedding: Query embedding
            top_k: Number of results
            score_threshold: Minimum score
            **filters: Additional filters

        Returns:
            Search results
        """
        query = SearchQuery(
            query_embedding=embedding,
            top_k=top_k,
            score_threshold=score_threshold,
            document_ids=filters.get("document_ids"),
            source_names=filters.get("source_names"),
            document_types=filters.get("document_types"),
            drug_names=filters.get("drug_names"),
            categories=filters.get("categories"),
        )
        return await self.search(query)

    async def search_by_drug(
        self,
        embedding: List[float],
        drug_name: str,
        top_k: int = 10,
    ) -> List[SearchResult]:
        """
        Search filtered by drug name.

        Args:
            embedding: Query embedding
            drug_name: Drug name to filter by
            top_k: Number of results

        Returns:
            Search results for the drug
        """
        return await self.search_by_embedding(
            embedding=embedding,
            top_k=top_k,
            drug_names=[drug_name.lower()],
        )
