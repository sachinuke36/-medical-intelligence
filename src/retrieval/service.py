"""
Unified retrieval service combining all retrieval components.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass

from config.settings import get_settings
from config.logging_config import get_logger
from src.embeddings.base import BaseEmbedding
from src.vectorstore.base import BaseVectorStore
from src.retrieval.base import (
    RetrievalQuery,
    RetrievalResult,
    RetrieverConfig,
)
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.sparse_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker, LightweightReranker
from src.retrieval.query_processor import QueryProcessor, ProcessedQuery
from src.retrieval.filters import ResultFilter, ResultDeduplicator

logger = get_logger(__name__)


@dataclass
class RetrievalResponse:
    """Complete response from retrieval service."""

    results: List[RetrievalResult]
    query: ProcessedQuery
    total_found: int
    method_used: str
    reranked: bool
    deduplicated: bool


class RetrievalService:
    """
    Unified retrieval service for medical information.

    Provides a high-level API that:
    - Processes queries (NER, expansion, intent)
    - Retrieves using hybrid search
    - Reranks results
    - Deduplicates and filters

    Usage:
        service = RetrievalService(
            embedding_model=embedding_model,
            vector_store=vector_store,
        )

        response = await service.retrieve("What are the side effects of metformin?")
    """

    def __init__(
        self,
        embedding_model: BaseEmbedding,
        vector_store: BaseVectorStore,
        sparse_retriever: Optional[BM25Retriever] = None,
        config: Optional[RetrieverConfig] = None,
        enable_reranking: bool = True,
        enable_lightweight_reranker: bool = False,
        enable_query_processing: bool = True,
        enable_deduplication: bool = True,
        dedup_threshold: float = 0.9,
    ):
        """
        Initialize retrieval service.

        Args:
            embedding_model: Embedding model for dense retrieval
            vector_store: Vector store (Milvus)
            sparse_retriever: Optional BM25 retriever for hybrid search
            config: Retriever configuration
            enable_reranking: Enable cross-encoder reranking
            enable_lightweight_reranker: Use lightweight instead of cross-encoder
            enable_query_processing: Enable medical query processing
            enable_deduplication: Enable result deduplication
            dedup_threshold: Similarity threshold for deduplication
        """
        settings = get_settings()
        self.config = config or RetrieverConfig()

        # Initialize retrievers
        self.dense_retriever = DenseRetriever(
            embedding_model=embedding_model,
            vector_store=vector_store,
            default_top_k=self.config.top_k,
            score_threshold=self.config.score_threshold,
        )

        self.sparse_retriever = sparse_retriever

        # Hybrid retriever (if sparse is available)
        self.hybrid_retriever = None
        if self.sparse_retriever:
            self.hybrid_retriever = HybridRetriever(
                dense_retriever=self.dense_retriever,
                sparse_retriever=self.sparse_retriever,
                alpha=self.config.hybrid_alpha,
            )

        # Reranker
        self.reranker = None
        if enable_reranking:
            if enable_lightweight_reranker:
                self.reranker = LightweightReranker()
            else:
                try:
                    self.reranker = CrossEncoderReranker()
                except Exception as e:
                    logger.warning(
                        "Failed to load cross-encoder, using lightweight",
                        error=str(e),
                    )
                    self.reranker = LightweightReranker()

        # Query processor
        self.query_processor = None
        if enable_query_processing:
            self.query_processor = QueryProcessor(
                enable_expansion=True,
                max_expansions=3,
            )

        # Deduplicator
        self.deduplicator = None
        if enable_deduplication:
            self.deduplicator = ResultDeduplicator(
                similarity_threshold=dedup_threshold,
            )

        logger.info(
            "Initialized RetrievalService",
            hybrid=self.hybrid_retriever is not None,
            reranking=self.reranker is not None,
            query_processing=self.query_processor is not None,
        )

    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        use_hybrid: bool = True,
        apply_reranking: bool = True,
        apply_deduplication: bool = True,
        drug_names: Optional[List[str]] = None,
        categories: Optional[List[str]] = None,
        section_names: Optional[List[str]] = None,
        source_names: Optional[List[str]] = None,
    ) -> RetrievalResponse:
        """
        Retrieve relevant documents for a query.

        Args:
            query: User query text
            top_k: Number of results (uses config default if None)
            use_hybrid: Use hybrid retrieval if available
            apply_reranking: Apply reranking to results
            apply_deduplication: Remove duplicate results
            drug_names: Filter by drug names
            categories: Filter by categories
            section_names: Filter by section names
            source_names: Filter by source names

        Returns:
            RetrievalResponse with results and metadata
        """
        top_k = top_k or self.config.top_k

        # Process query
        processed_query = None
        search_query = query

        if self.query_processor:
            processed_query = self.query_processor.process(query)
            # Use processed text with expansions
            if processed_query.expanded_terms:
                expansion_text = " ".join(processed_query.expanded_terms[:3])
                search_query = f"{processed_query.processed} {expansion_text}"
            else:
                search_query = processed_query.processed

            # Merge extracted filters with explicit filters
            if not drug_names and processed_query.drug_names:
                drug_names = processed_query.drug_names

            logger.debug(
                "Query processed",
                original=query,
                processed=search_query,
                intent=processed_query.intent,
                drugs=processed_query.drug_names,
            )
        else:
            processed_query = ProcessedQuery(
                original=query,
                processed=query,
                drug_names=[],
                medical_terms=[],
                intent="general",
                expanded_terms=[],
                filters={},
            )

        # Build retrieval query
        retrieval_query = RetrievalQuery(
            text=query,
            processed_text=search_query,
            top_k=top_k * 2 if apply_reranking else top_k,  # Fetch more for reranking
            drug_names=drug_names,
            categories=categories,
            section_names=section_names,
            source_names=source_names,
        )

        # Execute retrieval
        method_used = "dense"
        if use_hybrid and self.hybrid_retriever:
            results = await self.hybrid_retriever.retrieve(retrieval_query)
            method_used = "hybrid"
        else:
            results = await self.dense_retriever.retrieve(retrieval_query)

        total_found = len(results)

        # Apply reranking
        reranked = False
        if apply_reranking and self.reranker and results:
            results = self.reranker.rerank(query, results, top_k=top_k)
            reranked = True

        # Apply deduplication
        deduplicated = False
        if apply_deduplication and self.deduplicator and results:
            original_count = len(results)
            results = self.deduplicator.deduplicate(results)
            deduplicated = len(results) < original_count

        # Trim to final top_k
        results = results[:top_k]

        logger.info(
            "Retrieval complete",
            query_length=len(query),
            method=method_used,
            reranked=reranked,
            results=len(results),
        )

        return RetrievalResponse(
            results=results,
            query=processed_query,
            total_found=total_found,
            method_used=method_used,
            reranked=reranked,
            deduplicated=deduplicated,
        )

    async def retrieve_for_drug(
        self,
        query: str,
        drug_name: str,
        top_k: int = 10,
        section: Optional[str] = None,
    ) -> RetrievalResponse:
        """
        Retrieve information specific to a drug.

        Args:
            query: Query about the drug
            drug_name: Drug name to filter by
            top_k: Number of results
            section: Optional section to filter (e.g., "warnings")

        Returns:
            RetrievalResponse filtered by drug
        """
        section_names = [section] if section else None

        return await self.retrieve(
            query=f"{drug_name} {query}",
            top_k=top_k,
            drug_names=[drug_name.lower()],
            section_names=section_names,
        )

    async def retrieve_interactions(
        self,
        drug1: str,
        drug2: str,
        top_k: int = 10,
    ) -> RetrievalResponse:
        """
        Retrieve drug interaction information.

        Args:
            drug1: First drug name
            drug2: Second drug name
            top_k: Number of results

        Returns:
            RetrievalResponse with interaction information
        """
        query = f"drug interaction between {drug1} and {drug2}"

        return await self.retrieve(
            query=query,
            top_k=top_k,
            drug_names=[drug1.lower(), drug2.lower()],
            categories=["interactions"],
        )

    async def retrieve_adverse_effects(
        self,
        drug_name: str,
        top_k: int = 10,
    ) -> RetrievalResponse:
        """
        Retrieve adverse effect information for a drug.

        Args:
            drug_name: Drug name
            top_k: Number of results

        Returns:
            RetrievalResponse with adverse effect information
        """
        query = f"adverse effects side effects of {drug_name}"

        return await self.retrieve(
            query=query,
            top_k=top_k,
            drug_names=[drug_name.lower()],
            section_names=["adverse_reactions", "warnings"],
        )

    async def retrieve_dosing(
        self,
        drug_name: str,
        population: Optional[str] = None,
        top_k: int = 10,
    ) -> RetrievalResponse:
        """
        Retrieve dosing information for a drug.

        Args:
            drug_name: Drug name
            population: Optional population (e.g., "elderly", "pediatric")
            top_k: Number of results

        Returns:
            RetrievalResponse with dosing information
        """
        if population:
            query = f"{drug_name} dosing for {population}"
        else:
            query = f"{drug_name} dosage dosing administration"

        return await self.retrieve(
            query=query,
            top_k=top_k,
            drug_names=[drug_name.lower()],
            section_names=["dosage", "administration"],
        )

    def apply_filters(
        self,
        results: List[RetrievalResult],
        filters: Dict[str, Any],
    ) -> List[RetrievalResult]:
        """
        Apply post-retrieval filters to results.

        Args:
            results: Retrieval results
            filters: Filter criteria

        Returns:
            Filtered results
        """
        result_filter = ResultFilter()

        if "min_score" in filters:
            result_filter.add_score_threshold(filters["min_score"])

        if "drug_names" in filters:
            result_filter.add_drug_filter(filters["drug_names"])

        if "source_names" in filters:
            result_filter.add_source_filter(filters["source_names"])

        if "section_names" in filters:
            result_filter.add_section_filter(filters["section_names"])

        return result_filter.apply(results)

    async def health_check(self) -> Dict[str, Any]:
        """
        Check health of retrieval components.

        Returns:
            Health status of each component
        """
        health = {
            "dense_retriever": True,
            "sparse_retriever": self.sparse_retriever is not None,
            "hybrid_retriever": self.hybrid_retriever is not None,
            "reranker": self.reranker is not None,
            "query_processor": self.query_processor is not None,
        }

        # Test dense retriever
        try:
            test_query = RetrievalQuery(text="test", top_k=1)
            await self.dense_retriever.retrieve(test_query)
        except Exception as e:
            health["dense_retriever"] = False
            health["dense_error"] = str(e)

        return health
