"""
Sentence Transformers embedding implementation.
"""

from typing import List, Optional
import threading

from config.settings import get_settings
from config.logging_config import get_logger
from src.embeddings.base import BaseEmbedding, EmbeddingResult, EmbeddingCache

logger = get_logger(__name__)


class SentenceTransformerEmbedding(BaseEmbedding):
    """
    Embedding generator using Sentence Transformers.

    Supports various models including:
    - all-MiniLM-L6-v2 (fast, general purpose)
    - all-mpnet-base-v2 (higher quality)
    - pritamdeka/S-PubMedBert-MS-MARCO (medical domain)
    - microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract (biomedical)

    Features:
    - Lazy model loading
    - Thread-safe
    - Optional caching
    - Batch processing
    - Query vs document encoding
    """

    # Model dimension mapping for common models
    MODEL_DIMENSIONS = {
        "sentence-transformers/all-MiniLM-L6-v2": 384,
        "sentence-transformers/all-mpnet-base-v2": 768,
        "sentence-transformers/multi-qa-MiniLM-L6-cos-v1": 384,
        "pritamdeka/S-PubMedBert-MS-MARCO": 768,
        "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract": 768,
    }

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        cache_enabled: bool = True,
        cache_size: int = 10000,
        normalize_embeddings: bool = True,
        max_seq_length: Optional[int] = None,
    ):
        """
        Initialize Sentence Transformer embedding.

        Args:
            model_name: Model name/path (defaults to config)
            device: Device to use ('cpu', 'cuda', 'mps')
            cache_enabled: Enable embedding cache
            cache_size: Maximum cache entries
            normalize_embeddings: L2 normalize embeddings
            max_seq_length: Maximum sequence length (truncation)
        """
        settings = get_settings()
        self._model_name = model_name or settings.embedding_model
        self._device = device
        self._normalize = normalize_embeddings
        self._max_seq_length = max_seq_length

        # Lazy loading
        self._model = None
        self._model_lock = threading.Lock()

        # Caching
        self._cache = EmbeddingCache(max_size=cache_size) if cache_enabled else None

        # Dimension (may be updated after model load)
        self._dimension = self.MODEL_DIMENSIONS.get(
            self._model_name,
            settings.embedding_dimension
        )

        logger.info(
            "Initialized SentenceTransformerEmbedding",
            model=self._model_name,
            dimension=self._dimension,
            cache_enabled=cache_enabled,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _load_model(self):
        """Lazy load the model."""
        if self._model is not None:
            return

        with self._model_lock:
            # Double-check after acquiring lock
            if self._model is not None:
                return

            logger.info("Loading embedding model", model=self._model_name)

            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(
                    self._model_name,
                    device=self._device,
                )

                # Update dimension from actual model
                self._dimension = self._model.get_sentence_embedding_dimension()

                # Set max sequence length if specified
                if self._max_seq_length:
                    self._model.max_seq_length = self._max_seq_length

                logger.info(
                    "Loaded embedding model",
                    model=self._model_name,
                    dimension=self._dimension,
                    max_seq_length=self._model.max_seq_length,
                )

            except Exception as e:
                logger.error("Failed to load embedding model", error=str(e))
                raise

    def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            EmbeddingResult with embeddings
        """
        if not texts:
            return EmbeddingResult(
                embeddings=[],
                model_name=self._model_name,
                dimension=self._dimension,
            )

        # Check cache for existing embeddings
        texts_to_embed = texts
        cached_embeddings = None
        miss_indices = None

        if self._cache:
            cached_embeddings, miss_indices = self._cache.get_many(texts)

            if not miss_indices:
                # All cached
                return EmbeddingResult(
                    embeddings=cached_embeddings,
                    model_name=self._model_name,
                    dimension=self._dimension,
                )

            # Only embed uncached texts
            texts_to_embed = [texts[i] for i in miss_indices]

        # Load model if needed
        self._load_model()

        # Generate embeddings
        try:
            embeddings = self._model.encode(
                texts_to_embed,
                normalize_embeddings=self._normalize,
                show_progress_bar=len(texts_to_embed) > 100,
                convert_to_numpy=True,
            )

            # Convert to list of lists
            embeddings_list = embeddings.tolist()

            # Update cache
            if self._cache:
                self._cache.set_many(texts_to_embed, embeddings_list)

                # Merge with cached results
                result_embeddings = []
                embed_idx = 0
                for i, cached in enumerate(cached_embeddings):
                    if cached is not None:
                        result_embeddings.append(cached)
                    else:
                        result_embeddings.append(embeddings_list[embed_idx])
                        embed_idx += 1
                embeddings_list = result_embeddings

            return EmbeddingResult(
                embeddings=embeddings_list,
                model_name=self._model_name,
                dimension=self._dimension,
            )

        except Exception as e:
            logger.error("Embedding generation failed", error=str(e))
            raise

    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a query.

        Uses the same encoding as documents for symmetric models.
        For asymmetric models, may need different handling.

        Args:
            query: Query text

        Returns:
            Embedding vector
        """
        # Check cache
        if self._cache:
            cached = self._cache.get(f"query:{query}")
            if cached:
                return cached

        # Load model if needed
        self._load_model()

        # Generate embedding
        embedding = self._model.encode(
            query,
            normalize_embeddings=self._normalize,
            convert_to_numpy=True,
        )

        embedding_list = embedding.tolist()

        # Cache with query prefix
        if self._cache:
            self._cache.set(f"query:{query}", embedding_list)

        return embedding_list

    def embed_documents(
        self,
        documents: List[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> EmbeddingResult:
        """
        Embed documents with batching for memory efficiency.

        Args:
            documents: List of document texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar

        Returns:
            EmbeddingResult with all embeddings
        """
        self._load_model()

        all_embeddings = []

        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]

            embeddings = self._model.encode(
                batch,
                normalize_embeddings=self._normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )

            all_embeddings.extend(embeddings.tolist())

            if show_progress and (i + batch_size) % (batch_size * 10) == 0:
                logger.debug(
                    "Embedding progress",
                    completed=min(i + batch_size, len(documents)),
                    total=len(documents),
                )

        return EmbeddingResult(
            embeddings=all_embeddings,
            model_name=self._model_name,
            dimension=self._dimension,
        )

    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        if self._cache:
            self._cache.clear()

    @property
    def cache_size(self) -> int:
        """Get current cache size."""
        return self._cache.size if self._cache else 0


class MedicalEmbedding(SentenceTransformerEmbedding):
    """
    Embedding model optimized for medical/biomedical text.

    Uses PubMedBERT or similar biomedical models.
    """

    DEFAULT_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"

    def __init__(
        self,
        model_name: Optional[str] = None,
        **kwargs,
    ):
        """
        Initialize medical embedding model.

        Args:
            model_name: Model name (defaults to PubMedBERT)
            **kwargs: Additional arguments for SentenceTransformerEmbedding
        """
        super().__init__(
            model_name=model_name or self.DEFAULT_MODEL,
            **kwargs,
        )
