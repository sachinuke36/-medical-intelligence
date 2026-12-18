"""
Cross-encoder reranking for improved relevance.
"""

from typing import List, Optional, Tuple
import threading

from config.settings import get_settings
from config.logging_config import get_logger
from src.retrieval.base import RetrievalResult

logger = get_logger(__name__)


class CrossEncoderReranker:
    """
    Cross-encoder reranker for improved relevance scoring.

    Uses a cross-encoder model that jointly encodes query and document
    for more accurate relevance scoring than bi-encoder similarity.

    Features:
    - Joint query-document encoding
    - Batch processing
    - Score normalization
    - Lazy model loading
    """

    # Common cross-encoder models
    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Medical-specific models
    MEDICAL_MODELS = {
        "general": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "qa": "cross-encoder/ms-marco-MiniLM-L-12-v2",
        "medical": "cross-encoder/ms-marco-MiniLM-L-6-v2",  # Could use medical-specific
    }

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 32,
        normalize_scores: bool = True,
    ):
        """
        Initialize cross-encoder reranker.

        Args:
            model_name: Cross-encoder model name
            device: Device to use ('cpu', 'cuda', 'mps')
            batch_size: Batch size for scoring
            normalize_scores: Normalize scores to [0, 1]
        """
        settings = get_settings()
        self.model_name = model_name or settings.reranker_model or self.DEFAULT_MODEL
        self.device = device
        self.batch_size = batch_size
        self.normalize_scores = normalize_scores

        # Lazy loading
        self._model = None
        self._model_lock = threading.Lock()

        logger.info(
            "Initialized CrossEncoderReranker",
            model=self.model_name,
        )

    def _load_model(self):
        """Lazy load the cross-encoder model."""
        if self._model is not None:
            return

        with self._model_lock:
            if self._model is not None:
                return

            logger.info("Loading cross-encoder model", model=self.model_name)

            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(
                    self.model_name,
                    device=self.device,
                )

                logger.info("Loaded cross-encoder model")

            except Exception as e:
                logger.error("Failed to load cross-encoder", error=str(e))
                raise

    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """
        Rerank results using cross-encoder.

        Args:
            query: Query text
            results: Initial retrieval results
            top_k: Number of results to return (None = all)

        Returns:
            Reranked results with updated scores
        """
        if not results:
            return []

        self._load_model()

        # Create query-document pairs
        pairs = [(query, r.content) for r in results]

        # Score pairs in batches
        scores = self._score_pairs(pairs)

        # Normalize if requested
        if self.normalize_scores:
            scores = self._normalize(scores)

        # Update results with rerank scores
        reranked = []
        for result, score in zip(results, scores):
            reranked_result = RetrievalResult(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                content=result.content,
                score=score,  # Use rerank score as primary
                method=result.method,
                dense_score=result.dense_score,
                sparse_score=result.sparse_score,
                rerank_score=score,
                metadata=result.metadata,
            )
            reranked.append(reranked_result)

        # Sort by rerank score
        reranked.sort(key=lambda x: x.score, reverse=True)

        # Apply top_k
        if top_k:
            reranked = reranked[:top_k]

        logger.debug(
            "Reranking complete",
            input_count=len(results),
            output_count=len(reranked),
            top_score=reranked[0].score if reranked else None,
        )

        return reranked

    def _score_pairs(
        self,
        pairs: List[Tuple[str, str]],
    ) -> List[float]:
        """Score query-document pairs."""
        all_scores = []

        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i:i + self.batch_size]
            batch_scores = self._model.predict(batch)

            # Handle both single values and arrays
            if hasattr(batch_scores, "__iter__"):
                all_scores.extend(batch_scores.tolist())
            else:
                all_scores.append(float(batch_scores))

        return all_scores

    def _normalize(self, scores: List[float]) -> List[float]:
        """Normalize scores to [0, 1] range using sigmoid."""
        import math

        def sigmoid(x):
            return 1 / (1 + math.exp(-x))

        return [sigmoid(s) for s in scores]

    async def arerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """
        Async version of rerank.

        Runs synchronous reranking in thread pool.
        """
        import asyncio
        from concurrent.futures import ThreadPoolExecutor

        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor() as executor:
            return await loop.run_in_executor(
                executor,
                lambda: self.rerank(query, results, top_k),
            )


class LightweightReranker:
    """
    Lightweight reranker using simpler scoring methods.

    For when cross-encoder is too slow or resources are limited.
    """

    def __init__(
        self,
        query_boost_terms: Optional[List[str]] = None,
    ):
        """
        Initialize lightweight reranker.

        Args:
            query_boost_terms: Terms that boost relevance if present
        """
        self.query_boost_terms = set(
            t.lower() for t in (query_boost_terms or [])
        )

    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """
        Rerank using lightweight heuristics.

        Considers:
        - Query term coverage
        - Exact phrase matches
        - Section relevance
        - Drug name matches
        """
        query_terms = set(query.lower().split())

        scored_results = []
        for result in results:
            # Calculate boost score
            boost = self._calculate_boost(query, query_terms, result)

            # Combine with original score
            new_score = result.score * (1 + boost)

            scored_results.append(RetrievalResult(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                content=result.content,
                score=new_score,
                method=result.method,
                dense_score=result.dense_score,
                sparse_score=result.sparse_score,
                rerank_score=new_score,
                metadata=result.metadata,
            ))

        # Sort by boosted score
        scored_results.sort(key=lambda x: x.score, reverse=True)

        if top_k:
            scored_results = scored_results[:top_k]

        return scored_results

    def _calculate_boost(
        self,
        query: str,
        query_terms: set,
        result: RetrievalResult,
    ) -> float:
        """Calculate boost factor for a result."""
        boost = 0.0
        content_lower = result.content.lower()

        # Exact phrase match
        if query.lower() in content_lower:
            boost += 0.3

        # Query term coverage
        content_terms = set(content_lower.split())
        overlap = len(query_terms.intersection(content_terms))
        coverage = overlap / len(query_terms) if query_terms else 0
        boost += coverage * 0.2

        # Drug name match
        result_drugs = set(d.lower() for d in result.drug_names)
        query_drug_overlap = len(query_terms.intersection(result_drugs))
        if query_drug_overlap > 0:
            boost += 0.2

        # Section relevance (warnings, interactions more important for safety queries)
        safety_sections = {"warnings", "contraindications", "adverse", "interactions"}
        section = (result.section_name or "").lower()
        if any(s in section for s in safety_sections):
            safety_terms = {"warning", "danger", "risk", "interaction", "contraindication"}
            if query_terms.intersection(safety_terms):
                boost += 0.15

        return min(boost, 1.0)  # Cap boost at 100%
