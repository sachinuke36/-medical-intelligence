"""
Integration tests for the ingestion pipeline.

These tests require external services (Milvus) to be running.
Skip with: pytest -m "not integration"
"""

import pytest
import asyncio

from src.models.documents import DocumentMetadata
from src.ingestion.pipeline import IngestionPipeline
from config.constants import SourceName, DocumentType


# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration


class TestIngestionPipeline:
    """Integration tests for IngestionPipeline."""

    @pytest.fixture
    def pipeline(self):
        """Create ingestion pipeline."""
        return IngestionPipeline(
            chunk_size=256,
            chunk_overlap=30,
            chunker_type="recursive",
            normalize_drug_names=False,  # Skip API calls in tests
        )

    @pytest.fixture
    def sample_content(self):
        """Sample drug label content."""
        return """
# SAMPLE DRUG

## INDICATIONS AND USAGE
This drug is indicated for the treatment of test conditions.
It should be used under medical supervision.

## DOSAGE AND ADMINISTRATION
Adults: Take 1-2 tablets daily.
Children: Consult a healthcare provider.

## WARNINGS
Do not use if allergic to any ingredients.
May cause drowsiness.

## ADVERSE REACTIONS
Common side effects include headache and nausea.
"""

    @pytest.fixture
    def sample_metadata(self):
        """Sample metadata."""
        return DocumentMetadata(
            source_name=SourceName.CUSTOM,
            source_url="file:///test/sample.md",
            document_type=DocumentType.DRUG_LABEL,
            drug_names=["sample drug"],
        )

    @pytest.mark.asyncio
    async def test_process_content(
        self,
        pipeline,
        sample_content,
        sample_metadata,
    ):
        """Test processing raw content."""
        result = await pipeline.process_content(
            content=sample_content,
            metadata=sample_metadata,
            content_type="markdown",
        )

        assert result.document is not None
        assert len(result.chunks) > 0

        # Check metadata propagation
        for chunk in result.chunks:
            assert chunk.metadata.source_name == SourceName.CUSTOM
            assert chunk.metadata.document_type == DocumentType.DRUG_LABEL

    @pytest.mark.asyncio
    async def test_chunk_indexing(
        self,
        pipeline,
        sample_content,
        sample_metadata,
    ):
        """Test that chunks are properly indexed."""
        result = await pipeline.process_content(
            content=sample_content,
            metadata=sample_metadata,
            content_type="markdown",
        )

        # Check chunk indices
        indices = [c.metadata.chunk_index for c in result.chunks]
        assert indices == list(range(len(result.chunks)))

        # Check total_chunks
        total = len(result.chunks)
        for chunk in result.chunks:
            assert chunk.metadata.total_chunks == total

    @pytest.mark.asyncio
    async def test_different_chunker_types(self, sample_content, sample_metadata):
        """Test different chunking strategies."""
        for chunker_type in ["recursive", "semantic", "section"]:
            pipeline = IngestionPipeline(
                chunk_size=200,
                chunk_overlap=20,
                chunker_type=chunker_type,
                normalize_drug_names=False,
            )

            result = await pipeline.process_content(
                content=sample_content,
                metadata=sample_metadata,
                content_type="markdown",
            )

            assert len(result.chunks) > 0, f"Chunker {chunker_type} produced no chunks"


@pytest.mark.integration
class TestEndToEndPipeline:
    """
    End-to-end integration tests.

    These tests require Milvus to be running.
    """

    @pytest.fixture
    def check_milvus(self):
        """Check if Milvus is available."""
        from src.vectorstore.collection_manager import MilvusHealthCheck

        health = MilvusHealthCheck()
        if not health.check_connection():
            pytest.skip("Milvus is not available")

    @pytest.mark.asyncio
    async def test_ingest_embed_store(self, check_milvus):
        """Test complete pipeline: ingest, embed, store."""
        from src.embeddings.sentence_transformer import SentenceTransformerEmbedding
        from src.embeddings.batch_processor import BatchEmbeddingProcessor
        from src.vectorstore.milvus_store import MilvusVectorStore

        # Create components
        pipeline = IngestionPipeline(
            chunk_size=256,
            chunk_overlap=30,
            chunker_type="recursive",
        )

        embedding_model = SentenceTransformerEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            cache_enabled=True,
        )

        batch_processor = BatchEmbeddingProcessor(
            embedding_model=embedding_model,
            batch_size=8,
        )

        vector_store = MilvusVectorStore(
            collection_name="test_integration",
            embedding_dim=384,
        )

        try:
            await vector_store.initialize()

            # Process content
            content = "# Test Drug\n\nThis is a test drug label content."
            metadata = DocumentMetadata(
                source_name=SourceName.CUSTOM,
                source_url="file:///test.md",
                document_type=DocumentType.DRUG_LABEL,
                drug_names=["test drug"],
            )

            result = await pipeline.process_content(
                content=content,
                metadata=metadata,
                content_type="markdown",
            )

            # Generate embeddings
            embedded_chunks = await batch_processor.process_chunks(result.chunks)

            # Store in Milvus
            count = await vector_store.insert(embedded_chunks)

            assert count > 0

            # Verify storage
            total = await vector_store.count()
            assert total >= count

        finally:
            # Cleanup
            await vector_store.close()
            batch_processor.shutdown()
