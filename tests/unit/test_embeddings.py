"""
Tests for embedding generation.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import numpy as np

from src.embeddings.base import EmbeddingResult, EmbeddingCache
from src.embeddings.sentence_transformer import SentenceTransformerEmbedding


class TestEmbeddingResult:
    """Tests for EmbeddingResult dataclass."""

    def test_num_embeddings(self):
        """Test embedding count."""
        result = EmbeddingResult(
            embeddings=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            model_name="test-model",
            dimension=2,
        )
        assert result.num_embeddings == 3

    def test_to_numpy(self):
        """Test numpy conversion."""
        result = EmbeddingResult(
            embeddings=[[0.1, 0.2], [0.3, 0.4]],
            model_name="test-model",
            dimension=2,
        )
        arr = result.to_numpy()

        assert isinstance(arr, np.ndarray)
        assert arr.shape == (2, 2)
        assert arr.dtype == np.float32


class TestEmbeddingCache:
    """Tests for embedding cache."""

    def test_cache_set_get(self):
        """Test basic set and get."""
        cache = EmbeddingCache(max_size=100)

        cache.set("hello", [0.1, 0.2, 0.3])
        result = cache.get("hello")

        assert result == [0.1, 0.2, 0.3]

    def test_cache_miss(self):
        """Test cache miss returns None."""
        cache = EmbeddingCache(max_size=100)

        result = cache.get("nonexistent")
        assert result is None

    def test_cache_eviction(self):
        """Test LRU eviction when at capacity."""
        cache = EmbeddingCache(max_size=3)

        cache.set("a", [1.0])
        cache.set("b", [2.0])
        cache.set("c", [3.0])

        # Access 'a' to make it recently used
        cache.get("a")

        # Add new item, should evict 'b' (least recently used)
        cache.set("d", [4.0])

        assert cache.get("a") == [1.0]  # Still exists
        assert cache.get("b") is None   # Evicted
        assert cache.get("c") == [3.0]  # Still exists
        assert cache.get("d") == [4.0]  # New item

    def test_get_many(self):
        """Test batch get with partial hits."""
        cache = EmbeddingCache(max_size=100)

        cache.set("a", [1.0])
        cache.set("c", [3.0])

        embeddings, misses = cache.get_many(["a", "b", "c", "d"])

        assert embeddings[0] == [1.0]  # Hit
        assert embeddings[1] is None   # Miss
        assert embeddings[2] == [3.0]  # Hit
        assert embeddings[3] is None   # Miss
        assert misses == [1, 3]

    def test_set_many(self):
        """Test batch set."""
        cache = EmbeddingCache(max_size=100)

        cache.set_many(
            ["a", "b", "c"],
            [[1.0], [2.0], [3.0]],
        )

        assert cache.get("a") == [1.0]
        assert cache.get("b") == [2.0]
        assert cache.get("c") == [3.0]

    def test_clear(self):
        """Test cache clear."""
        cache = EmbeddingCache(max_size=100)

        cache.set("a", [1.0])
        cache.set("b", [2.0])

        assert cache.size == 2

        cache.clear()

        assert cache.size == 0
        assert cache.get("a") is None


class TestSentenceTransformerEmbedding:
    """Tests for SentenceTransformerEmbedding."""

    @pytest.fixture
    def mock_model(self):
        """Create mock SentenceTransformer model."""
        with patch("src.embeddings.sentence_transformer.SentenceTransformer") as mock:
            model_instance = MagicMock()
            model_instance.get_sentence_embedding_dimension.return_value = 384
            model_instance.max_seq_length = 512
            model_instance.encode.return_value = np.array([
                [0.1] * 384,
                [0.2] * 384,
            ])
            mock.return_value = model_instance
            yield mock

    def test_initialization(self):
        """Test embedding model initialization."""
        embedding = SentenceTransformerEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            cache_enabled=True,
        )

        assert embedding.model_name == "sentence-transformers/all-MiniLM-L6-v2"
        assert embedding.dimension == 384

    def test_embed_texts(self, mock_model):
        """Test embedding multiple texts."""
        embedding = SentenceTransformerEmbedding(
            model_name="test-model",
            cache_enabled=False,
        )

        result = embedding.embed_texts(["hello", "world"])

        assert result.num_embeddings == 2
        assert result.dimension == 384
        assert result.model_name == "test-model"

    def test_embed_query(self, mock_model):
        """Test single query embedding."""
        # Update mock for single query
        mock_model.return_value.encode.return_value = np.array([0.1] * 384)

        embedding = SentenceTransformerEmbedding(
            model_name="test-model",
            cache_enabled=False,
        )

        result = embedding.embed_query("test query")

        assert len(result) == 384

    def test_caching(self, mock_model):
        """Test that caching works."""
        embedding = SentenceTransformerEmbedding(
            model_name="test-model",
            cache_enabled=True,
            cache_size=100,
        )

        # First call
        result1 = embedding.embed_texts(["hello"])

        # Reset mock call count
        mock_model.return_value.encode.reset_mock()

        # Second call with same text should use cache
        result2 = embedding.embed_texts(["hello"])

        # Model should not be called again
        mock_model.return_value.encode.assert_not_called()

        # Results should be the same
        assert result1.embeddings == result2.embeddings

    def test_empty_input(self, mock_model):
        """Test handling empty input."""
        embedding = SentenceTransformerEmbedding(
            model_name="test-model",
            cache_enabled=False,
        )

        result = embedding.embed_texts([])

        assert result.num_embeddings == 0
        assert result.embeddings == []


class TestBatchEmbeddingProcessor:
    """Tests for BatchEmbeddingProcessor."""

    @pytest.fixture
    def mock_embedding_model(self):
        """Create mock embedding model."""
        model = Mock()
        model.embed_texts.return_value = EmbeddingResult(
            embeddings=[[0.1] * 384] * 3,
            model_name="test",
            dimension=384,
        )
        model.embed_query.return_value = [0.1] * 384
        return model

    @pytest.mark.asyncio
    async def test_process_chunks(self, mock_embedding_model, sample_document):
        """Test processing document chunks."""
        from src.embeddings.batch_processor import BatchEmbeddingProcessor
        from src.ingestion.chunkers.recursive_chunker import RecursiveChunker

        # Create chunks
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk(sample_document)

        # Adjust mock for chunk count
        mock_embedding_model.embed_texts.return_value = EmbeddingResult(
            embeddings=[[0.1] * 384] * len(chunks),
            model_name="test",
            dimension=384,
        )

        # Process
        processor = BatchEmbeddingProcessor(
            embedding_model=mock_embedding_model,
            batch_size=10,
        )

        embedded = await processor.process_chunks(chunks)

        assert len(embedded) == len(chunks)
        for chunk in embedded:
            assert chunk.embedding is not None
            assert len(chunk.embedding) == 384
