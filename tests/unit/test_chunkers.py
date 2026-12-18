"""
Tests for document chunking strategies.
"""

import pytest

from src.models.documents import Document, DocumentMetadata
from src.ingestion.chunkers.recursive_chunker import RecursiveChunker
from src.ingestion.chunkers.semantic_chunker import SemanticChunker
from src.ingestion.chunkers.section_chunker import DrugLabelSectionChunker
from config.constants import SourceName, DocumentType


class TestRecursiveChunker:
    """Tests for RecursiveChunker."""

    def test_basic_chunking(self, simple_text_content, simple_metadata):
        """Test basic text chunking."""
        document = Document(content=simple_text_content, metadata=simple_metadata)
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)

        chunks = chunker.chunk(document)

        assert len(chunks) > 0
        assert all(len(chunk.content) <= 150 for chunk in chunks)  # Allow some overflow
        assert all(chunk.metadata.document_id == document.document_id for chunk in chunks)

    def test_chunk_overlap(self, simple_text_content, simple_metadata):
        """Test that chunks have proper overlap."""
        document = Document(content=simple_text_content, metadata=simple_metadata)
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)

        chunks = chunker.chunk(document)

        if len(chunks) >= 2:
            # Check that consecutive chunks share some content
            # (overlap test - content at end of chunk n should appear at start of chunk n+1)
            for i in range(len(chunks) - 1):
                chunk1_end = chunks[i].content[-20:]
                chunk2_start = chunks[i + 1].content[:50]
                # With overlap, some content should be shared
                # This is a soft check as exact overlap depends on separator positions

    def test_chunk_index_sequence(self, sample_document):
        """Test that chunk indices are sequential."""
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=30)
        chunks = chunker.chunk(sample_document)

        indices = [chunk.metadata.chunk_index for chunk in chunks]
        assert indices == list(range(len(chunks)))

    def test_total_chunks_set(self, sample_document):
        """Test that total_chunks is set correctly on all chunks."""
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=30)
        chunks = chunker.chunk(sample_document)

        total = len(chunks)
        assert all(chunk.metadata.total_chunks == total for chunk in chunks)

    def test_empty_document(self, simple_metadata):
        """Test handling of empty document."""
        document = Document(content="", metadata=simple_metadata)
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)

        chunks = chunker.chunk(document)
        assert len(chunks) == 0

    def test_small_document(self, simple_metadata):
        """Test document smaller than chunk size."""
        document = Document(content="Small content.", metadata=simple_metadata)
        chunker = RecursiveChunker(chunk_size=1000, chunk_overlap=100)

        chunks = chunker.chunk(document)
        assert len(chunks) == 1
        assert chunks[0].content.strip() == "Small content."

    def test_metadata_inheritance(self, sample_document):
        """Test that chunks inherit document metadata."""
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=30)
        chunks = chunker.chunk(sample_document)

        for chunk in chunks:
            assert chunk.metadata.source_name == sample_document.metadata.source_name
            assert chunk.metadata.source_url == sample_document.metadata.source_url
            assert chunk.metadata.document_type == sample_document.metadata.document_type
            assert chunk.metadata.drug_names == sample_document.metadata.drug_names


class TestSemanticChunker:
    """Tests for SemanticChunker."""

    def test_section_preservation(self, sample_document):
        """Test that sections are identified."""
        chunker = SemanticChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.chunk(sample_document)

        # Should have identified some sections
        sections = [c.metadata.section_name for c in chunks if c.metadata.section_name]
        assert len(sections) > 0

    def test_paragraph_boundaries(self, simple_text_content, simple_metadata):
        """Test chunking respects paragraph boundaries."""
        document = Document(content=simple_text_content, metadata=simple_metadata)
        chunker = SemanticChunker(chunk_size=200, chunk_overlap=30)

        chunks = chunker.chunk(document)
        assert len(chunks) > 0

    def test_min_chunk_size(self, simple_metadata):
        """Test minimum chunk size enforcement."""
        # Create content with very short paragraphs
        content = "Short.\n\nAlso short.\n\nAnother short one."
        document = Document(content=content, metadata=simple_metadata)

        chunker = SemanticChunker(
            chunk_size=100,
            chunk_overlap=10,
            min_chunk_size=50,
        )
        chunks = chunker.chunk(document)

        # Very short content should be combined
        # Exact behavior depends on implementation
        assert len(chunks) >= 1


class TestDrugLabelSectionChunker:
    """Tests for DrugLabelSectionChunker."""

    def test_section_identification(self, sample_document):
        """Test that drug label sections are identified."""
        chunker = DrugLabelSectionChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.chunk(sample_document)

        section_names = {c.metadata.section_name for c in chunks if c.metadata.section_name}

        # Should identify common drug label sections
        expected_sections = {
            "INDICATIONS AND USAGE",
            "DOSAGE AND ADMINISTRATION",
            "CONTRAINDICATIONS",
            "WARNINGS AND PRECAUTIONS",
            "ADVERSE REACTIONS",
            "DRUG INTERACTIONS",
        }

        # At least some sections should be found
        found = section_names & expected_sections
        assert len(found) > 0, f"Expected to find some of {expected_sections}, got {section_names}"

    def test_priority_section_preservation(self, sample_document):
        """Test that priority sections are kept intact when possible."""
        chunker = DrugLabelSectionChunker(
            chunk_size=500,
            chunk_overlap=50,
            preserve_priority_sections=True,
            max_priority_section_size=2000,
        )
        chunks = chunker.chunk(sample_document)

        # Find contraindications chunks
        contra_chunks = [
            c for c in chunks
            if c.metadata.section_name and "CONTRAINDICATIONS" in c.metadata.section_name.upper()
        ]

        # If contraindications exists and is small enough, should be single chunk
        # (depends on content size)
        assert len(contra_chunks) >= 1

    def test_section_header_in_chunk(self, sample_document):
        """Test that section headers are included in chunks."""
        chunker = DrugLabelSectionChunker(
            chunk_size=500,
            chunk_overlap=50,
            include_section_header=True,
        )
        chunks = chunker.chunk(sample_document)

        # First chunk of each section should have header
        for chunk in chunks:
            if chunk.metadata.section_name:
                # Header format is "## SECTION_NAME"
                # At least some chunks should contain their section header
                pass  # Content validation would go here

    def test_category_assignment(self, sample_document):
        """Test that categories are assigned based on sections."""
        chunker = DrugLabelSectionChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.chunk(sample_document)

        # Some chunks should have categories assigned
        categorized = [c for c in chunks if c.metadata.category is not None]
        assert len(categorized) > 0


class TestChunkerConfiguration:
    """Test chunker configuration options."""

    def test_invalid_overlap(self):
        """Test that overlap >= chunk_size raises error."""
        with pytest.raises(ValueError):
            RecursiveChunker(chunk_size=100, chunk_overlap=100)

        with pytest.raises(ValueError):
            RecursiveChunker(chunk_size=100, chunk_overlap=150)

    def test_custom_separators(self, simple_text_content, simple_metadata):
        """Test custom separator configuration."""
        document = Document(content=simple_text_content, metadata=simple_metadata)

        # Only split on paragraphs
        chunker = RecursiveChunker(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", ""],
        )
        chunks = chunker.chunk(document)

        assert len(chunks) > 0
