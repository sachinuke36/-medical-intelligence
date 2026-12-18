"""
Tests for vector store components.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock, AsyncMock

from src.vectorstore.base import SearchResult, SearchQuery
from src.vectorstore.index_config import IndexConfigs, IndexType, MetricType, SearchConfigs


class TestSearchResult:
    """Tests for SearchResult dataclass."""

    def test_basic_creation(self):
        """Test basic SearchResult creation."""
        result = SearchResult(
            chunk_id="chunk-123",
            document_id="doc-456",
            content="Test content",
            score=0.95,
        )

        assert result.chunk_id == "chunk-123"
        assert result.document_id == "doc-456"
        assert result.content == "Test content"
        assert result.score == 0.95

    def test_metadata_extraction(self):
        """Test that metadata is extracted to fields."""
        result = SearchResult(
            chunk_id="chunk-123",
            document_id="doc-456",
            content="Test content",
            score=0.95,
            metadata={
                "source_name": "openfda",
                "source_url": "https://example.com",
                "section_name": "INDICATIONS",
                "drug_names": ["aspirin", "acetylsalicylic acid"],
                "page_number": 5,
            },
        )

        assert result.source_name == "openfda"
        assert result.source_url == "https://example.com"
        assert result.section_name == "INDICATIONS"
        assert result.drug_names == ["aspirin", "acetylsalicylic acid"]
        assert result.page_number == 5


class TestSearchQuery:
    """Tests for SearchQuery dataclass."""

    def test_basic_query(self):
        """Test basic query creation."""
        query = SearchQuery(
            query_embedding=[0.1] * 384,
            top_k=10,
        )

        assert len(query.query_embedding) == 384
        assert query.top_k == 10
        assert not query.has_filters()

    def test_query_with_filters(self):
        """Test query with filters."""
        query = SearchQuery(
            query_embedding=[0.1] * 384,
            top_k=10,
            drug_names=["aspirin"],
            source_names=["openfda"],
        )

        assert query.has_filters()
        assert query.drug_names == ["aspirin"]
        assert query.source_names == ["openfda"]

    def test_query_with_threshold(self):
        """Test query with score threshold."""
        query = SearchQuery(
            query_embedding=[0.1] * 384,
            top_k=10,
            score_threshold=0.7,
        )

        assert query.score_threshold == 0.7


class TestIndexConfigs:
    """Tests for predefined index configurations."""

    def test_high_accuracy(self):
        """Test high accuracy index config."""
        config = IndexConfigs.high_accuracy()

        assert config.index_type == IndexType.FLAT
        assert config.metric_type == MetricType.COSINE

    def test_balanced(self):
        """Test balanced index config."""
        config = IndexConfigs.balanced(nlist=256)

        assert config.index_type == IndexType.IVF_FLAT
        assert config.metric_type == MetricType.COSINE
        assert config.params["nlist"] == 256

    def test_high_speed(self):
        """Test high speed index config."""
        config = IndexConfigs.high_speed()

        assert config.index_type == IndexType.IVF_SQ8

    def test_hnsw(self):
        """Test HNSW index config."""
        config = IndexConfigs.hnsw(m=32, ef_construction=400)

        assert config.index_type == IndexType.HNSW
        assert config.params["M"] == 32
        assert config.params["efConstruction"] == 400

    def test_for_dataset_size_small(self):
        """Test index selection for small dataset."""
        config = IndexConfigs.for_dataset_size(5000)

        assert config.index_type == IndexType.FLAT

    def test_for_dataset_size_medium(self):
        """Test index selection for medium dataset."""
        config = IndexConfigs.for_dataset_size(50000)

        assert config.index_type == IndexType.IVF_FLAT

    def test_for_dataset_size_large(self):
        """Test index selection for large dataset."""
        config = IndexConfigs.for_dataset_size(500000)

        assert config.index_type == IndexType.IVF_SQ8

    def test_for_dataset_size_very_large(self):
        """Test index selection for very large dataset."""
        config = IndexConfigs.for_dataset_size(5000000)

        assert config.index_type == IndexType.HNSW

    def test_to_dict(self):
        """Test config conversion to dict."""
        config = IndexConfigs.balanced()
        config_dict = config.to_dict()

        assert config_dict["index_type"] == "IVF_FLAT"
        assert config_dict["metric_type"] == "COSINE"
        assert "params" in config_dict


class TestSearchConfigs:
    """Tests for search configurations."""

    def test_high_recall(self):
        """Test high recall config."""
        config = SearchConfigs.high_recall()

        assert config.nprobe == 64
        assert config.ef == 256

    def test_balanced(self):
        """Test balanced config."""
        config = SearchConfigs.balanced()

        assert config.nprobe == 16
        assert config.ef == 64

    def test_fast(self):
        """Test fast config."""
        config = SearchConfigs.fast()

        assert config.nprobe == 8
        assert config.ef == 32

    def test_to_params_ivf(self):
        """Test params generation for IVF index."""
        config = SearchConfigs.balanced()
        params = config.to_params(IndexType.IVF_FLAT)

        assert params == {"nprobe": 16}

    def test_to_params_hnsw(self):
        """Test params generation for HNSW index."""
        config = SearchConfigs.balanced()
        params = config.to_params(IndexType.HNSW)

        assert params == {"ef": 64}

    def test_to_params_flat(self):
        """Test params generation for FLAT index."""
        config = SearchConfigs.balanced()
        params = config.to_params(IndexType.FLAT)

        assert params == {}


class TestMilvusVectorStore:
    """Tests for Milvus vector store (mocked)."""

    @pytest.fixture
    def mock_milvus(self):
        """Mock Milvus connections and utilities."""
        with patch("src.vectorstore.milvus_store.connections") as mock_conn, \
             patch("src.vectorstore.milvus_store.utility") as mock_util, \
             patch("src.vectorstore.milvus_store.Collection") as mock_coll:

            # Setup mock collection
            mock_collection = MagicMock()
            mock_collection.num_entities = 100
            mock_coll.return_value = mock_collection

            mock_util.has_collection.return_value = True

            yield {
                "connections": mock_conn,
                "utility": mock_util,
                "Collection": mock_coll,
                "collection": mock_collection,
            }

    @pytest.mark.asyncio
    async def test_initialize(self, mock_milvus):
        """Test vector store initialization."""
        from src.vectorstore.milvus_store import MilvusVectorStore

        store = MilvusVectorStore(
            collection_name="test_collection",
            embedding_dim=384,
        )

        await store.initialize()

        mock_milvus["connections"].connect.assert_called_once()
        mock_milvus["collection"].load.assert_called_once()

    @pytest.mark.asyncio
    async def test_close(self, mock_milvus):
        """Test vector store close."""
        from src.vectorstore.milvus_store import MilvusVectorStore

        store = MilvusVectorStore(
            collection_name="test_collection",
            embedding_dim=384,
        )

        await store.initialize()
        await store.close()

        mock_milvus["connections"].disconnect.assert_called_once()

    @pytest.mark.asyncio
    async def test_count(self, mock_milvus):
        """Test entity count."""
        from src.vectorstore.milvus_store import MilvusVectorStore

        store = MilvusVectorStore(
            collection_name="test_collection",
            embedding_dim=384,
        )

        await store.initialize()
        count = await store.count()

        assert count == 100
