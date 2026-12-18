"""
Caching utilities for performance optimization.
"""

import asyncio
import hashlib
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Generic, Optional, TypeVar
from functools import wraps


T = TypeVar("T")


# =============================================================================
# Cache Entry
# =============================================================================

@dataclass
class CacheEntry(Generic[T]):
    """Cache entry with metadata."""

    value: T
    created_at: float = field(default_factory=time.time)
    accessed_at: float = field(default_factory=time.time)
    access_count: int = 0
    ttl_seconds: Optional[float] = None

    def is_expired(self) -> bool:
        """Check if entry is expired."""
        if self.ttl_seconds is None:
            return False
        return time.time() - self.created_at > self.ttl_seconds

    def touch(self) -> None:
        """Update access time and count."""
        self.accessed_at = time.time()
        self.access_count += 1


# =============================================================================
# Cache Interface
# =============================================================================

class CacheBackend(ABC, Generic[T]):
    """Abstract cache backend interface."""

    @abstractmethod
    async def get(self, key: str) -> Optional[T]:
        """Get value from cache."""
        pass

    @abstractmethod
    async def set(
        self,
        key: str,
        value: T,
        ttl_seconds: Optional[float] = None,
    ) -> None:
        """Set value in cache."""
        pass

    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Delete value from cache."""
        pass

    @abstractmethod
    async def clear(self) -> None:
        """Clear all cache entries."""
        pass

    @abstractmethod
    async def exists(self, key: str) -> bool:
        """Check if key exists in cache."""
        pass


# =============================================================================
# In-Memory Cache
# =============================================================================

class InMemoryCache(CacheBackend[T]):
    """
    In-memory cache with LRU eviction and TTL support.

    Thread-safe for async operations.
    """

    def __init__(
        self,
        max_size: int = 1000,
        default_ttl: Optional[float] = 300.0,
    ):
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._cache: Dict[str, CacheEntry[T]] = {}
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Optional[T]:
        """Get value from cache."""
        async with self._lock:
            entry = self._cache.get(key)

            if entry is None:
                return None

            if entry.is_expired():
                del self._cache[key]
                return None

            entry.touch()
            return entry.value

    async def set(
        self,
        key: str,
        value: T,
        ttl_seconds: Optional[float] = None,
    ) -> None:
        """Set value in cache."""
        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl

        async with self._lock:
            # Evict if at capacity
            if len(self._cache) >= self.max_size and key not in self._cache:
                await self._evict_lru()

            self._cache[key] = CacheEntry(value=value, ttl_seconds=ttl)

    async def delete(self, key: str) -> bool:
        """Delete value from cache."""
        async with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False

    async def clear(self) -> None:
        """Clear all cache entries."""
        async with self._lock:
            self._cache.clear()

    async def exists(self, key: str) -> bool:
        """Check if key exists and is not expired."""
        async with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return False
            if entry.is_expired():
                del self._cache[key]
                return False
            return True

    async def _evict_lru(self) -> None:
        """Evict least recently used entry."""
        if not self._cache:
            return

        # Find LRU entry
        lru_key = min(
            self._cache.keys(),
            key=lambda k: self._cache[k].accessed_at,
        )
        del self._cache[lru_key]

    async def cleanup_expired(self) -> int:
        """Remove all expired entries. Returns count removed."""
        async with self._lock:
            expired = [
                key for key, entry in self._cache.items()
                if entry.is_expired()
            ]
            for key in expired:
                del self._cache[key]
            return len(expired)

    @property
    def size(self) -> int:
        """Current cache size."""
        return len(self._cache)

    def stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total_accesses = sum(e.access_count for e in self._cache.values())
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "total_accesses": total_accesses,
            "default_ttl": self.default_ttl,
        }


# =============================================================================
# Redis Cache
# =============================================================================

class RedisCache(CacheBackend[T]):
    """
    Redis-backed cache implementation.

    Requires redis-py async client.
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        prefix: str = "medical_intelligence:",
        default_ttl: Optional[float] = 300.0,
    ):
        self.redis_url = redis_url
        self.prefix = prefix
        self.default_ttl = default_ttl
        self._client = None

    async def _get_client(self):
        """Get or create Redis client."""
        if self._client is None:
            try:
                import redis.asyncio as redis
                self._client = redis.from_url(self.redis_url)
            except ImportError:
                raise RuntimeError("redis package required for RedisCache")
        return self._client

    def _make_key(self, key: str) -> str:
        """Create prefixed key."""
        return f"{self.prefix}{key}"

    async def get(self, key: str) -> Optional[T]:
        """Get value from Redis."""
        client = await self._get_client()
        value = await client.get(self._make_key(key))

        if value is None:
            return None

        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value

    async def set(
        self,
        key: str,
        value: T,
        ttl_seconds: Optional[float] = None,
    ) -> None:
        """Set value in Redis."""
        client = await self._get_client()
        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl

        serialized = json.dumps(value) if not isinstance(value, (str, bytes)) else value

        if ttl:
            await client.setex(self._make_key(key), int(ttl), serialized)
        else:
            await client.set(self._make_key(key), serialized)

    async def delete(self, key: str) -> bool:
        """Delete value from Redis."""
        client = await self._get_client()
        result = await client.delete(self._make_key(key))
        return result > 0

    async def clear(self) -> None:
        """Clear all cache entries with prefix."""
        client = await self._get_client()
        pattern = f"{self.prefix}*"
        cursor = 0

        while True:
            cursor, keys = await client.scan(cursor, match=pattern, count=100)
            if keys:
                await client.delete(*keys)
            if cursor == 0:
                break

    async def exists(self, key: str) -> bool:
        """Check if key exists in Redis."""
        client = await self._get_client()
        return await client.exists(self._make_key(key)) > 0

    async def close(self) -> None:
        """Close Redis connection."""
        if self._client:
            await self._client.close()
            self._client = None


# =============================================================================
# Cache Decorators
# =============================================================================

def cached(
    cache: CacheBackend,
    key_func: Optional[Callable[..., str]] = None,
    ttl_seconds: Optional[float] = None,
):
    """
    Decorator to cache function results.

    Args:
        cache: Cache backend to use
        key_func: Function to generate cache key from arguments
        ttl_seconds: TTL for cached values

    Usage:
        cache = InMemoryCache()

        @cached(cache, ttl_seconds=60)
        async def get_data(id: str):
            return await fetch_data(id)
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> T:
            # Generate cache key
            if key_func:
                key = key_func(*args, **kwargs)
            else:
                key = _default_key_func(func.__name__, args, kwargs)

            # Try to get from cache
            cached_value = await cache.get(key)
            if cached_value is not None:
                return cached_value

            # Compute value
            value = await func(*args, **kwargs)

            # Store in cache
            await cache.set(key, value, ttl_seconds)

            return value

        return wrapper

    return decorator


def _default_key_func(func_name: str, args: tuple, kwargs: dict) -> str:
    """Generate default cache key from function call."""
    key_parts = [func_name]

    # Add positional args
    for arg in args:
        key_parts.append(str(arg))

    # Add keyword args
    for k, v in sorted(kwargs.items()):
        key_parts.append(f"{k}={v}")

    key_string = ":".join(key_parts)

    # Hash if too long
    if len(key_string) > 200:
        return hashlib.md5(key_string.encode()).hexdigest()

    return key_string


# =============================================================================
# Query Cache
# =============================================================================

class QueryCache:
    """
    Specialized cache for medical query results.

    Features:
    - Query normalization
    - Drug name indexing
    - Response caching with citations
    """

    def __init__(
        self,
        backend: CacheBackend,
        default_ttl: float = 3600.0,  # 1 hour
    ):
        self.backend = backend
        self.default_ttl = default_ttl

    def _normalize_query(self, query: str) -> str:
        """Normalize query for caching."""
        # Lowercase, strip whitespace, remove extra spaces
        normalized = " ".join(query.lower().strip().split())
        return normalized

    def _make_key(self, query: str, session_id: Optional[str] = None) -> str:
        """Generate cache key for query."""
        normalized = self._normalize_query(query)
        key_hash = hashlib.md5(normalized.encode()).hexdigest()[:16]

        if session_id:
            # Session-specific cache
            return f"query:{session_id}:{key_hash}"
        else:
            # Global cache
            return f"query:global:{key_hash}"

    async def get_response(
        self,
        query: str,
        session_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Get cached response for query."""
        key = self._make_key(query, session_id)
        return await self.backend.get(key)

    async def cache_response(
        self,
        query: str,
        response: Dict[str, Any],
        session_id: Optional[str] = None,
        ttl_seconds: Optional[float] = None,
    ) -> None:
        """Cache response for query."""
        key = self._make_key(query, session_id)
        ttl = ttl_seconds or self.default_ttl
        await self.backend.set(key, response, ttl)

    async def invalidate(
        self,
        query: str,
        session_id: Optional[str] = None,
    ) -> None:
        """Invalidate cached response."""
        key = self._make_key(query, session_id)
        await self.backend.delete(key)


# =============================================================================
# Embedding Cache
# =============================================================================

class EmbeddingCache:
    """
    Cache for text embeddings.

    Avoids recomputing embeddings for the same text.
    """

    def __init__(
        self,
        backend: CacheBackend,
        default_ttl: float = 86400.0,  # 24 hours
    ):
        self.backend = backend
        self.default_ttl = default_ttl

    def _make_key(self, text: str, model: str = "default") -> str:
        """Generate cache key for text embedding."""
        text_hash = hashlib.md5(text.encode()).hexdigest()
        return f"embedding:{model}:{text_hash}"

    async def get_embedding(
        self,
        text: str,
        model: str = "default",
    ) -> Optional[list]:
        """Get cached embedding."""
        key = self._make_key(text, model)
        return await self.backend.get(key)

    async def cache_embedding(
        self,
        text: str,
        embedding: list,
        model: str = "default",
        ttl_seconds: Optional[float] = None,
    ) -> None:
        """Cache embedding."""
        key = self._make_key(text, model)
        ttl = ttl_seconds or self.default_ttl
        await self.backend.set(key, embedding, ttl)

    async def get_or_compute(
        self,
        text: str,
        compute_func: Callable[[str], list],
        model: str = "default",
    ) -> list:
        """Get cached embedding or compute and cache."""
        cached = await self.get_embedding(text, model)
        if cached is not None:
            return cached

        embedding = compute_func(text)
        await self.cache_embedding(text, embedding, model)
        return embedding
