"""
Dense retrieval using embedding similarity.
"""

from typing import List, Optional

from config.logging_config import get_logger
from src.embeddings.base import BaseEmbedding
from src.vectorstore.base import BaseVectorStore, SearchQuery
from src.retrieval.base import (
    BaseRetriever,
    RetrievalMethod,
    RetrievalQuery,
    RetrievalResult,
)

logger = get_logger(__name__)


class DenseRetriever(BaseRetriever):
    """
    Dense retriever using embedding similarity search.

    Uses a vector store (Milvus) to find semantically similar documents
    based on embedding distance.

    Features:
    - Semantic similarity search
    - Metadata filtering
    - Score thresholding
    - Query embedding caching
    """

    def __init__(
        self,
        embedding_model: BaseEmbedding,
        vector_store: BaseVectorStore,
        default_top_k: int = 10,
        score_threshold: Optional[float] = None,
    ):
        """
        Initialize dense retriever.

        Args:
            embedding_model: Model for generating embeddings
            vector_store: Vector store for similarity search
            default_top_k: Default number of results
            score_threshold: Minimum similarity score
        """
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.score_threshold = score_threshold

    @property
    def method(self) -> RetrievalMethod:
        return RetrievalMethod.DENSE

    async def retrieve(
        self,
        query: RetrievalQuery,
    ) -> List[RetrievalResult]:
        """
        Retrieve documents using dense embedding search.

        Args:
            query: Retrieval query

        Returns:
            List of RetrievalResult sorted by similarity
        """
        # Generate query embedding
        search_text = query.get_search_text()
        query_embedding = self.embedding_model.embed_query(search_text)

        # Build vector store query
        search_query = SearchQuery(
            query_embedding=query_embedding,
            top_k=query.top_k or self.default_top_k,
            score_threshold=query.score_threshold or self.score_threshold,
            document_ids=query.document_ids,
            source_names=query.source_names,
            document_types=query.document_types,
            drug_names=query.drug_names,
            categories=query.categories,
        )

        # Execute search
        search_results = await self.vector_store.search(search_query)

        # Convert to RetrievalResult
        results = []
        for sr in search_results:
            result = RetrievalResult(
                chunk_id=sr.chunk_id,
                document_id=sr.document_id,
                content=sr.content,
                score=sr.score,
                method=RetrievalMethod.DENSE,
                dense_score=sr.score,
                metadata=sr.metadata,
            )
            results.append(result)

        logger.debug(
            "Dense retrieval complete",
            query_length=len(search_text),
            results=len(results),
            top_score=results[0].score if results else None,
        )

        return results

    async def retrieve_with_embedding(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        **filters,
    ) -> List[RetrievalResult]:
        """
        Retrieve using a pre-computed embedding.

        Args:
            query_embedding: Pre-computed query embedding
            top_k: Number of results
            **filters: Metadata filters

        Returns:
            List of RetrievalResult
        """
        search_query = SearchQuery(
            query_embedding=query_embedding,
            top_k=top_k,
            document_ids=filters.get("document_ids"),
            source_names=filters.get("source_names"),
            document_types=filters.get("document_types"),
            drug_names=filters.get("drug_names"),
            categories=filters.get("categories"),
        )

        search_results = await self.vector_store.search(search_query)

        return [
            RetrievalResult(
                chunk_id=sr.chunk_id,
                document_id=sr.document_id,
                content=sr.content,
                score=sr.score,
                method=RetrievalMethod.DENSE,
                dense_score=sr.score,
                metadata=sr.metadata,
            )
            for sr in search_results
        ]


class MultiVectorRetriever(DenseRetriever):
    """
    Dense retriever supporting multiple vector representations.

    Can use different embeddings for different query types
    (e.g., question vs statement).
    """

    def __init__(
        self,
        question_embedding_model: BaseEmbedding,
        document_embedding_model: BaseEmbedding,
        vector_store: BaseVectorStore,
        **kwargs,
    ):
        """
        Initialize multi-vector retriever.

        Args:
            question_embedding_model: Model for query embeddings
            document_embedding_model: Model used for document embeddings
            vector_store: Vector store
            **kwargs: Additional arguments for DenseRetriever
        """
        # Use question model as primary
        super().__init__(
            embedding_model=question_embedding_model,
            vector_store=vector_store,
            **kwargs,
        )
        self.question_model = question_embedding_model
        self.document_model = document_embedding_model

    async def retrieve_as_document(
        self,
        query: RetrievalQuery,
    ) -> List[RetrievalResult]:
        """
        Retrieve treating the query as a document rather than question.

        Useful for finding similar content rather than answering questions.

        Args:
            query: Retrieval query

        Returns:
            List of RetrievalResult
        """
        search_text = query.get_search_text()

        # Use document embedding model
        query_embedding = self.document_model.embed_text(search_text)

        return await self.retrieve_with_embedding(
            query_embedding=query_embedding,
            top_k=query.top_k or self.default_top_k,
            document_ids=query.document_ids,
            source_names=query.source_names,
            document_types=query.document_types,
            drug_names=query.drug_names,
            categories=query.categories,
        )
