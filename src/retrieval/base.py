"""
Base retrieval interfaces and types.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum


class RetrievalMethod(str, Enum):
    """Retrieval method identifiers."""

    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"


@dataclass
class RetrievalResult:
    """Result from retrieval operation."""

    chunk_id: str
    document_id: str
    content: str
    score: float
    method: RetrievalMethod = RetrievalMethod.DENSE

    # Metadata
    source_name: Optional[str] = None
    source_url: Optional[str] = None
    section_name: Optional[str] = None
    drug_names: List[str] = field(default_factory=list)
    page_number: Optional[int] = None
    category: Optional[str] = None

    # Additional metadata dict
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Scores from different methods (for hybrid)
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rerank_score: Optional[float] = None

    def __post_init__(self):
        """Extract fields from metadata if present."""
        if self.metadata:
            self.source_name = self.metadata.get("source_name", self.source_name)
            self.source_url = self.metadata.get("source_url", self.source_url)
            self.section_name = self.metadata.get("section_name", self.section_name)
            self.drug_names = self.metadata.get("drug_names", self.drug_names) or []
            self.page_number = self.metadata.get("page_number", self.page_number)
            self.category = self.metadata.get("category", self.category)


@dataclass
class RetrievalQuery:
    """Query for retrieval operations."""

    text: str
    top_k: int = 10
    score_threshold: Optional[float] = None

    # Filters
    document_ids: Optional[List[str]] = None
    source_names: Optional[List[str]] = None
    document_types: Optional[List[str]] = None
    drug_names: Optional[List[str]] = None
    categories: Optional[List[str]] = None
    section_names: Optional[List[str]] = None

    # Processed query (after expansion, normalization)
    processed_text: Optional[str] = None
    expanded_terms: List[str] = field(default_factory=list)

    def has_filters(self) -> bool:
        """Check if any filters are specified."""
        return any([
            self.document_ids,
            self.source_names,
            self.document_types,
            self.drug_names,
            self.categories,
            self.section_names,
        ])

    def get_search_text(self) -> str:
        """Get the text to use for search."""
        return self.processed_text or self.text


class BaseRetriever(ABC):
    """Abstract base class for retrievers."""

    @property
    @abstractmethod
    def method(self) -> RetrievalMethod:
        """Get the retrieval method type."""
        pass

    @abstractmethod
    async def retrieve(
        self,
        query: RetrievalQuery,
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Retrieval query with text and filters

        Returns:
            List of RetrievalResult objects sorted by relevance
        """
        pass

    async def retrieve_text(
        self,
        text: str,
        top_k: int = 10,
        **filters,
    ) -> List[RetrievalResult]:
        """
        Convenience method to retrieve using just text.

        Args:
            text: Query text
            top_k: Number of results
            **filters: Additional filters

        Returns:
            List of RetrievalResult objects
        """
        query = RetrievalQuery(
            text=text,
            top_k=top_k,
            document_ids=filters.get("document_ids"),
            source_names=filters.get("source_names"),
            document_types=filters.get("document_types"),
            drug_names=filters.get("drug_names"),
            categories=filters.get("categories"),
            section_names=filters.get("section_names"),
        )
        return await self.retrieve(query)

    async def retrieve_for_drug(
        self,
        text: str,
        drug_name: str,
        top_k: int = 10,
    ) -> List[RetrievalResult]:
        """
        Retrieve documents filtered by drug name.

        Args:
            text: Query text
            drug_name: Drug name to filter by
            top_k: Number of results

        Returns:
            List of RetrievalResult objects
        """
        return await self.retrieve_text(
            text=text,
            top_k=top_k,
            drug_names=[drug_name.lower()],
        )


class RetrieverConfig:
    """Configuration for retriever components."""

    def __init__(
        self,
        top_k: int = 10,
        score_threshold: Optional[float] = None,
        enable_reranking: bool = True,
        rerank_top_k: int = 5,
        hybrid_alpha: float = 0.5,
    ):
        """
        Initialize retriever configuration.

        Args:
            top_k: Number of initial results to retrieve
            score_threshold: Minimum score threshold
            enable_reranking: Whether to apply reranking
            rerank_top_k: Number of results after reranking
            hybrid_alpha: Weight for dense vs sparse (0=sparse, 1=dense)
        """
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.enable_reranking = enable_reranking
        self.rerank_top_k = rerank_top_k
        self.hybrid_alpha = hybrid_alpha
