"""
Hybrid retrieval combining dense and sparse methods.
"""

from typing import List, Optional, Dict
from collections import defaultdict

from config.logging_config import get_logger
from src.retrieval.base import (
    BaseRetriever,
    RetrievalMethod,
    RetrievalQuery,
    RetrievalResult,
)
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.sparse_retriever import BM25Retriever

logger = get_logger(__name__)


class HybridRetriever(BaseRetriever):
    """
    Hybrid retriever combining dense and sparse retrieval.

    Uses Reciprocal Rank Fusion (RRF) to combine results from
    different retrieval methods.

    Features:
    - Combines semantic (dense) and lexical (sparse) search
    - Reciprocal Rank Fusion for score combination
    - Configurable weighting
    - Fallback to single method if other fails
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: BM25Retriever,
        alpha: float = 0.5,
        rrf_k: int = 60,
        fetch_multiplier: float = 1.5,
    ):
        """
        Initialize hybrid retriever.

        Args:
            dense_retriever: Dense/embedding retriever
            sparse_retriever: Sparse/BM25 retriever
            alpha: Weight for dense results (0=sparse only, 1=dense only)
            rrf_k: RRF constant (higher = less aggressive rank weighting)
            fetch_multiplier: Multiply top_k by this for initial retrieval
        """
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.alpha = alpha
        self.rrf_k = rrf_k
        self.fetch_multiplier = fetch_multiplier

    @property
    def method(self) -> RetrievalMethod:
        return RetrievalMethod.HYBRID

    async def retrieve(
        self,
        query: RetrievalQuery,
    ) -> List[RetrievalResult]:
        """
        Retrieve using hybrid dense + sparse search.

        Args:
            query: Retrieval query

        Returns:
            List of RetrievalResult with combined scores
        """
        # Fetch more results initially for better fusion
        fetch_k = int(query.top_k * self.fetch_multiplier)
        fetch_query = RetrievalQuery(
            text=query.text,
            top_k=fetch_k,
            processed_text=query.processed_text,
            expanded_terms=query.expanded_terms,
            document_ids=query.document_ids,
            source_names=query.source_names,
            document_types=query.document_types,
            drug_names=query.drug_names,
            categories=query.categories,
            section_names=query.section_names,
        )

        # Run both retrievers
        dense_results = []
        sparse_results = []

        try:
            dense_results = await self.dense_retriever.retrieve(fetch_query)
        except Exception as e:
            logger.warning("Dense retrieval failed", error=str(e))

        try:
            sparse_results = await self.sparse_retriever.retrieve(fetch_query)
        except Exception as e:
            logger.warning("Sparse retrieval failed", error=str(e))

        # Handle fallback cases
        if not dense_results and not sparse_results:
            logger.warning("Both retrievers returned no results")
            return []

        if not sparse_results:
            logger.info("Using dense results only")
            return dense_results[:query.top_k]

        if not dense_results:
            logger.info("Using sparse results only")
            return sparse_results[:query.top_k]

        # Combine using RRF
        combined = self._reciprocal_rank_fusion(
            dense_results,
            sparse_results,
        )

        # Apply score threshold if specified
        if query.score_threshold:
            combined = [
                r for r in combined
                if r.score >= query.score_threshold
            ]

        logger.debug(
            "Hybrid retrieval complete",
            dense_count=len(dense_results),
            sparse_count=len(sparse_results),
            combined_count=len(combined[:query.top_k]),
        )

        return combined[:query.top_k]

    def _reciprocal_rank_fusion(
        self,
        dense_results: List[RetrievalResult],
        sparse_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """
        Combine results using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank)) for each result list

        Args:
            dense_results: Results from dense retrieval
            sparse_results: Results from sparse retrieval

        Returns:
            Combined and sorted results
        """
        # Track RRF scores by chunk_id
        rrf_scores: Dict[str, float] = defaultdict(float)
        result_map: Dict[str, RetrievalResult] = {}

        # Process dense results
        for rank, result in enumerate(dense_results):
            chunk_id = result.chunk_id
            rrf_score = self.alpha / (self.rrf_k + rank + 1)
            rrf_scores[chunk_id] += rrf_score

            if chunk_id not in result_map:
                result_map[chunk_id] = RetrievalResult(
                    chunk_id=result.chunk_id,
                    document_id=result.document_id,
                    content=result.content,
                    score=0.0,  # Will be set to RRF score
                    method=RetrievalMethod.HYBRID,
                    dense_score=result.score,
                    metadata=result.metadata,
                )
            else:
                result_map[chunk_id].dense_score = result.score

        # Process sparse results
        for rank, result in enumerate(sparse_results):
            chunk_id = result.chunk_id
            rrf_score = (1 - self.alpha) / (self.rrf_k + rank + 1)
            rrf_scores[chunk_id] += rrf_score

            if chunk_id not in result_map:
                result_map[chunk_id] = RetrievalResult(
                    chunk_id=result.chunk_id,
                    document_id=result.document_id,
                    content=result.content,
                    score=0.0,
                    method=RetrievalMethod.HYBRID,
                    sparse_score=result.score,
                    metadata=result.metadata,
                )
            else:
                result_map[chunk_id].sparse_score = result.score

        # Set final RRF scores
        for chunk_id, rrf_score in rrf_scores.items():
            result_map[chunk_id].score = rrf_score

        # Sort by RRF score
        combined = list(result_map.values())
        combined.sort(key=lambda x: x.score, reverse=True)

        return combined


class WeightedHybridRetriever(HybridRetriever):
    """
    Hybrid retriever with score-based weighting instead of RRF.

    Normalizes scores from each method and combines with weights.
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: BM25Retriever,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        normalize_scores: bool = True,
    ):
        """
        Initialize weighted hybrid retriever.

        Args:
            dense_retriever: Dense retriever
            sparse_retriever: Sparse retriever
            dense_weight: Weight for dense scores
            sparse_weight: Weight for sparse scores
            normalize_scores: Whether to normalize scores before combining
        """
        super().__init__(
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
            alpha=dense_weight,  # Not used directly, stored for compatibility
        )
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.normalize_scores = normalize_scores

    def _combine_scores(
        self,
        dense_results: List[RetrievalResult],
        sparse_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """
        Combine results using weighted score combination.

        Args:
            dense_results: Dense retrieval results
            sparse_results: Sparse retrieval results

        Returns:
            Combined results sorted by weighted score
        """
        # Normalize scores if enabled
        if self.normalize_scores:
            dense_results = self._normalize_scores(dense_results)
            sparse_results = self._normalize_scores(sparse_results)

        # Create result map
        result_map: Dict[str, RetrievalResult] = {}

        # Process dense results
        for result in dense_results:
            chunk_id = result.chunk_id
            result_map[chunk_id] = RetrievalResult(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                content=result.content,
                score=result.score * self.dense_weight,
                method=RetrievalMethod.HYBRID,
                dense_score=result.score,
                metadata=result.metadata,
            )

        # Process sparse results
        for result in sparse_results:
            chunk_id = result.chunk_id
            sparse_contribution = result.score * self.sparse_weight

            if chunk_id in result_map:
                result_map[chunk_id].score += sparse_contribution
                result_map[chunk_id].sparse_score = result.score
            else:
                result_map[chunk_id] = RetrievalResult(
                    chunk_id=result.chunk_id,
                    document_id=result.document_id,
                    content=result.content,
                    score=sparse_contribution,
                    method=RetrievalMethod.HYBRID,
                    sparse_score=result.score,
                    metadata=result.metadata,
                )

        # Sort by combined score
        combined = list(result_map.values())
        combined.sort(key=lambda x: x.score, reverse=True)

        return combined

    def _normalize_scores(
        self,
        results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """Normalize scores to [0, 1] range."""
        if not results:
            return results

        scores = [r.score for r in results]
        min_score = min(scores)
        max_score = max(scores)

        if max_score == min_score:
            # All same score
            return [
                RetrievalResult(
                    chunk_id=r.chunk_id,
                    document_id=r.document_id,
                    content=r.content,
                    score=1.0,
                    method=r.method,
                    metadata=r.metadata,
                )
                for r in results
            ]

        normalized = []
        for r in results:
            norm_score = (r.score - min_score) / (max_score - min_score)
            normalized.append(RetrievalResult(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                content=r.content,
                score=norm_score,
                method=r.method,
                metadata=r.metadata,
            ))

        return normalized
