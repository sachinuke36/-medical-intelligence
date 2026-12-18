"""
Sparse retrieval using BM25.
"""

import re
from typing import List, Optional, Dict, Set
from dataclasses import dataclass
import math

from rank_bm25 import BM25Okapi

from config.logging_config import get_logger
from src.retrieval.base import (
    BaseRetriever,
    RetrievalMethod,
    RetrievalQuery,
    RetrievalResult,
)

logger = get_logger(__name__)


@dataclass
class IndexedDocument:
    """Document indexed for BM25 search."""

    chunk_id: str
    document_id: str
    content: str
    tokens: List[str]
    metadata: Dict


class BM25Retriever(BaseRetriever):
    """
    BM25 sparse retriever for lexical matching.

    Uses term frequency and inverse document frequency for
    keyword-based retrieval. Complements dense retrieval
    for exact term matching.

    Features:
    - Lexical/keyword matching
    - Medical term tokenization
    - Stopword removal
    - In-memory index
    """

    # Medical stopwords to remove
    MEDICAL_STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "must", "shall", "can", "need", "dare",
        "ought", "used", "to", "of", "in", "for", "on", "with", "at", "by",
        "from", "as", "into", "through", "during", "before", "after", "above",
        "below", "between", "under", "again", "further", "then", "once",
        "here", "there", "when", "where", "why", "how", "all", "each", "few",
        "more", "most", "other", "some", "such", "no", "nor", "not", "only",
        "own", "same", "so", "than", "too", "very", "just", "and", "but",
        "if", "or", "because", "until", "while", "this", "that", "these",
        "those", "it", "its", "they", "their", "them", "what", "which", "who",
        "whom", "whose", "also", "however", "therefore", "thus", "hence",
        "patient", "patients", "drug", "drugs", "medication", "medications",
        "treatment", "use", "used", "using", "mg", "ml", "tablet", "tablets",
        "capsule", "capsules", "dose", "doses", "daily", "per", "day",
    }

    def __init__(
        self,
        documents: Optional[List[IndexedDocument]] = None,
        k1: float = 1.5,
        b: float = 0.75,
        custom_stopwords: Optional[Set[str]] = None,
    ):
        """
        Initialize BM25 retriever.

        Args:
            documents: Initial documents to index
            k1: BM25 k1 parameter (term frequency saturation)
            b: BM25 b parameter (length normalization)
            custom_stopwords: Additional stopwords to filter
        """
        self.k1 = k1
        self.b = b
        self.stopwords = self.MEDICAL_STOPWORDS.copy()
        if custom_stopwords:
            self.stopwords.update(custom_stopwords)

        self._documents: List[IndexedDocument] = []
        self._bm25: Optional[BM25Okapi] = None
        self._doc_id_to_index: Dict[str, int] = {}

        if documents:
            self.index_documents(documents)

    @property
    def method(self) -> RetrievalMethod:
        return RetrievalMethod.SPARSE

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text for BM25 indexing.

        Args:
            text: Text to tokenize

        Returns:
            List of tokens
        """
        # Lowercase
        text = text.lower()

        # Remove special characters but keep hyphens in drug names
        text = re.sub(r"[^\w\s\-]", " ", text)

        # Split into tokens
        tokens = text.split()

        # Remove stopwords and short tokens
        tokens = [
            t for t in tokens
            if t not in self.stopwords and len(t) > 2
        ]

        return tokens

    def index_documents(
        self,
        documents: List[IndexedDocument],
    ) -> None:
        """
        Index documents for BM25 search.

        Args:
            documents: Documents to index
        """
        self._documents = documents
        self._doc_id_to_index = {
            doc.chunk_id: i for i, doc in enumerate(documents)
        }

        # Tokenize all documents
        corpus = [doc.tokens for doc in documents]

        # Build BM25 index
        self._bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)

        logger.info(
            "Indexed documents for BM25",
            count=len(documents),
            avg_tokens=sum(len(doc.tokens) for doc in documents) / len(documents) if documents else 0,
        )

    def add_documents(
        self,
        chunks: List[Dict],
    ) -> None:
        """
        Add document chunks to the index.

        Args:
            chunks: List of chunk dictionaries with content and metadata
        """
        new_docs = []
        for chunk in chunks:
            content = chunk.get("content", "")
            tokens = self.tokenize(content)

            doc = IndexedDocument(
                chunk_id=chunk.get("chunk_id", ""),
                document_id=chunk.get("document_id", ""),
                content=content,
                tokens=tokens,
                metadata=chunk.get("metadata", {}),
            )
            new_docs.append(doc)

        # Reindex all documents
        all_docs = self._documents + new_docs
        self.index_documents(all_docs)

    async def retrieve(
        self,
        query: RetrievalQuery,
    ) -> List[RetrievalResult]:
        """
        Retrieve documents using BM25.

        Args:
            query: Retrieval query

        Returns:
            List of RetrievalResult sorted by BM25 score
        """
        if not self._bm25 or not self._documents:
            logger.warning("BM25 index is empty")
            return []

        # Tokenize query
        search_text = query.get_search_text()
        query_tokens = self.tokenize(search_text)

        if not query_tokens:
            logger.warning("Query tokenized to empty")
            return []

        # Get BM25 scores
        scores = self._bm25.get_scores(query_tokens)

        # Create (index, score) pairs and sort
        scored_docs = [(i, score) for i, score in enumerate(scores)]
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # Apply filters and collect results
        results = []
        for idx, score in scored_docs:
            if len(results) >= query.top_k:
                break

            if query.score_threshold and score < query.score_threshold:
                continue

            doc = self._documents[idx]

            # Apply metadata filters
            if not self._passes_filters(doc, query):
                continue

            result = RetrievalResult(
                chunk_id=doc.chunk_id,
                document_id=doc.document_id,
                content=doc.content,
                score=score,
                method=RetrievalMethod.SPARSE,
                sparse_score=score,
                metadata=doc.metadata,
            )
            results.append(result)

        logger.debug(
            "BM25 retrieval complete",
            query_tokens=len(query_tokens),
            results=len(results),
            top_score=results[0].score if results else None,
        )

        return results

    def _passes_filters(
        self,
        doc: IndexedDocument,
        query: RetrievalQuery,
    ) -> bool:
        """Check if document passes query filters."""
        metadata = doc.metadata

        if query.document_ids and doc.document_id not in query.document_ids:
            return False

        if query.source_names:
            source = metadata.get("source_name", "")
            if source not in query.source_names:
                return False

        if query.document_types:
            doc_type = metadata.get("document_type", "")
            if doc_type not in query.document_types:
                return False

        if query.drug_names:
            doc_drugs = set(metadata.get("drug_names", []))
            query_drugs = set(query.drug_names)
            if not doc_drugs.intersection(query_drugs):
                return False

        if query.categories:
            category = metadata.get("category", "")
            if category not in query.categories:
                return False

        if query.section_names:
            section = metadata.get("section_name", "")
            if section and section not in query.section_names:
                return False

        return True

    def get_document_frequency(self, term: str) -> int:
        """Get number of documents containing a term."""
        if not self._bm25:
            return 0

        term_lower = term.lower()
        count = 0
        for doc in self._documents:
            if term_lower in doc.tokens:
                count += 1
        return count

    def get_term_importance(self, term: str) -> float:
        """Calculate IDF-based importance of a term."""
        if not self._documents:
            return 0.0

        df = self.get_document_frequency(term)
        if df == 0:
            return 0.0

        n = len(self._documents)
        return math.log((n - df + 0.5) / (df + 0.5) + 1)


class BM25RetrieverWithIndex(BM25Retriever):
    """
    BM25 retriever that loads documents from vector store.

    Synchronizes with Milvus to maintain BM25 index.
    """

    def __init__(
        self,
        vector_store,
        **kwargs,
    ):
        """
        Initialize with vector store reference.

        Args:
            vector_store: Vector store to load documents from
            **kwargs: BM25Retriever arguments
        """
        super().__init__(**kwargs)
        self.vector_store = vector_store

    async def sync_from_vector_store(self) -> int:
        """
        Load all documents from vector store into BM25 index.

        Returns:
            Number of documents indexed
        """
        # This would need to query all documents from Milvus
        # Implementation depends on vector store capabilities
        logger.info("Syncing BM25 index from vector store")

        # Get all documents (paginated in production)
        # For now, this is a placeholder
        return len(self._documents)
