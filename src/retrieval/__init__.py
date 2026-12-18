"""
Retrieval module for medical information retrieval.

This module provides dense, sparse, and hybrid retrieval capabilities
optimized for medical and drug information.

Components:
- Dense retriever: Semantic similarity using embeddings
- Sparse retriever: BM25 lexical matching
- Hybrid retriever: Combines dense + sparse with RRF
- Reranker: Cross-encoder reranking for improved relevance
- Query processor: Medical NER, intent classification, query expansion
- Filters: Metadata filtering and result grouping
- Service: Unified retrieval API
"""

from src.retrieval.base import (
    BaseRetriever,
    RetrievalMethod,
    RetrievalQuery,
    RetrievalResult,
    RetrieverConfig,
)
from src.retrieval.dense_retriever import (
    DenseRetriever,
    MultiVectorRetriever,
)
from src.retrieval.sparse_retriever import (
    BM25Retriever,
    BM25RetrieverWithIndex,
    IndexedDocument,
)
from src.retrieval.hybrid_retriever import (
    HybridRetriever,
    WeightedHybridRetriever,
)
from src.retrieval.reranker import (
    CrossEncoderReranker,
    LightweightReranker,
)
from src.retrieval.query_processor import (
    QueryProcessor,
    ProcessedQuery,
)
from src.retrieval.filters import (
    FilterOperator,
    MetadataFilter,
    FilterGroup,
    ResultFilter,
    ResultDeduplicator,
    ResultGrouper,
)
from src.retrieval.service import (
    RetrievalService,
    RetrievalResponse,
)

__all__ = [
    # Base
    "BaseRetriever",
    "RetrievalMethod",
    "RetrievalQuery",
    "RetrievalResult",
    "RetrieverConfig",
    # Dense
    "DenseRetriever",
    "MultiVectorRetriever",
    # Sparse
    "BM25Retriever",
    "BM25RetrieverWithIndex",
    "IndexedDocument",
    # Hybrid
    "HybridRetriever",
    "WeightedHybridRetriever",
    # Reranker
    "CrossEncoderReranker",
    "LightweightReranker",
    # Query Processing
    "QueryProcessor",
    "ProcessedQuery",
    # Filters
    "FilterOperator",
    "MetadataFilter",
    "FilterGroup",
    "ResultFilter",
    "ResultDeduplicator",
    "ResultGrouper",
    # Service
    "RetrievalService",
    "RetrievalResponse",
]
