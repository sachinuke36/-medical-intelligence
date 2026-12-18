"""
Base embedding interface and types.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Union
from dataclasses import dataclass

import numpy as np


@dataclass
class EmbeddingResult:
    """Result of embedding generation."""

    embeddings: List[List[float]]
    model_name: str
    dimension: int
    token_counts: Optional[List[int]] = None

    @property
    def num_embeddings(self) -> int:
        return len(self.embeddings)

    def to_numpy(self) -> np.ndarray:
        """Convert embeddings to numpy array."""
        return np.array(self.embeddings, dtype=np.float32)


class BaseEmbedding(ABC):
    """Abstract base class for embedding models."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Get the model name/identifier."""
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Get the embedding dimension."""
        pass

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed

        Returns:
            EmbeddingResult containing embeddings and metadata
        """
        pass

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a single query.

        May use different encoding strategy than documents.

        Args:
            query: Query text to embed

        Returns:
            Embedding vector as list of floats
        """
        pass

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as list of floats
        """
        result = self.embed_texts([text])
        return result.embeddings[0]

    async def aembed_texts(self, texts: List[str]) -> EmbeddingResult:
        """
        Async version of embed_texts.

        Default implementation runs synchronously.
        Override for true async support.
        """
        return self.embed_texts(texts)

    async def aembed_query(self, query: str) -> List[float]:
        """
        Async version of embed_query.

        Default implementation runs synchronously.
        """
        return self.embed_query(query)


class EmbeddingCache:
    """
    Simple in-memory cache for embeddings.

    Uses text hash as key to avoid re-computing embeddings.
    """

    def __init__(self, max_size: int = 10000):
        """
        Initialize cache.

        Args:
            max_size: Maximum number of embeddings to cache
        """
        self.max_size = max_size
        self._cache: dict[str, List[float]] = {}
        self._access_order: List[str] = []

    def _hash_text(self, text: str) -> str:
        """Generate hash key for text."""
        import hashlib
        return hashlib.md5(text.encode()).hexdigest()

    def get(self, text: str) -> Optional[List[float]]:
        """Get cached embedding if exists."""
        key = self._hash_text(text)
        if key in self._cache:
            # Move to end (most recently used)
            self._access_order.remove(key)
            self._access_order.append(key)
            return self._cache[key]
        return None

    def set(self, text: str, embedding: List[float]) -> None:
        """Cache an embedding."""
        key = self._hash_text(text)

        # Evict if at capacity
        while len(self._cache) >= self.max_size and self._access_order:
            oldest_key = self._access_order.pop(0)
            self._cache.pop(oldest_key, None)

        self._cache[key] = embedding
        self._access_order.append(key)

    def get_many(self, texts: List[str]) -> tuple[List[Optional[List[float]]], List[int]]:
        """
        Get cached embeddings for multiple texts.

        Returns:
            Tuple of (embeddings list with None for misses, indices of misses)
        """
        embeddings = []
        miss_indices = []

        for i, text in enumerate(texts):
            cached = self.get(text)
            embeddings.append(cached)
            if cached is None:
                miss_indices.append(i)

        return embeddings, miss_indices

    def set_many(self, texts: List[str], embeddings: List[List[float]]) -> None:
        """Cache multiple embeddings."""
        for text, embedding in zip(texts, embeddings):
            self.set(text, embedding)

    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()
        self._access_order.clear()

    @property
    def size(self) -> int:
        """Current cache size."""
        return len(self._cache)
