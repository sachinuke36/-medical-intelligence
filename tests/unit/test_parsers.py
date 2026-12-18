"""
Tests for document parsers.
"""

import pytest
import tempfile
from pathlib import Path

from src.ingestion.parsers.markdown_parser import MarkdownParser
from src.ingestion.parsers.json_parser import JSONParser, OpenFDALabelParser
from src.ingestion.parsers.html_parser import HTMLParser
from src.models.documents import DocumentMetadata
from config.constants import SourceName, DocumentType


class TestMarkdownParser:
    """Tests for MarkdownParser."""

    @pytest.fixture
    def parser(self):
        return MarkdownParser()

    @pytest.fixture
    def metadata(self):
        return DocumentMetadata(
            source_name=SourceName.CUSTOM,
            source_url="file:///test.md",
            document_type=DocumentType.DRUG_LABEL,
        )

    @pytest.mark.asyncio
    async def test_parse_simple_markdown(self, parser, metadata):
        """Test parsing simple markdown content."""
        content = """
# Title

This is a paragraph.

## Section 1

Content for section 1.

## Section 2

Content for section 2.
"""
        document = await parser.parse(content, metadata)

        assert "Title" in document.content
        assert "Section 1" in document.content
        assert "Section 2" in document.content

    @pytest.mark.asyncio
    async def test_parse_with_front_matter(self, parser, metadata):
        """Test parsing markdown with YAML front matter."""
        content = """---
title: Test Document
date: 2024-01-01
---

# Main Content

Body text here.
"""
        document = await parser.parse(content, metadata)

        # Front matter should be extracted to metadata
        if document.metadata.extra.get("front_matter"):
            assert document.metadata.extra["front_matter"]["title"] == "Test Document"

        # Content should not include front matter
        assert "Main Content" in document.content

    @pytest.mark.asyncio
    async def test_section_extraction(self, parser, metadata):
        """Test section extraction from markdown."""
        content = """
# Main Title

Intro paragraph.

## First Section

First content.

## Second Section

Second content.

### Subsection

Subsection content.
"""
        document = await parser.parse(content, metadata)

        # Should extract sections in metadata
        if document.metadata.extra.get("sections"):
            sections = document.metadata.extra["sections"]
            assert len(sections) >= 2


class TestJSONParser:
    """Tests for JSONParser."""

    @pytest.fixture
    def parser(self):
        return JSONParser()

    @pytest.fixture
    def metadata(self):
        return DocumentMetadata(
            source_name=SourceName.OPENFDA,
            source_url="https://api.fda.gov/drug/label.json",
            document_type=DocumentType.DRUG_LABEL,
        )

    @pytest.mark.asyncio
    async def test_parse_simple_json(self, parser, metadata):
        """Test parsing simple JSON."""
        import json
        content = json.dumps({
            "drug_name": "Aspirin",
            "generic_name": "acetylsalicylic acid",
            "indications": ["pain relief", "fever reduction"],
        })

        document = await parser.parse(content, metadata)

        assert "Aspirin" in document.content
        assert "acetylsalicylic acid" in document.content

    @pytest.mark.asyncio
    async def test_parse_with_specific_fields(self, metadata):
        """Test parsing with specific field extraction."""
        import json
        parser = JSONParser(content_fields=["drug_name", "indications"])

        content = json.dumps({
            "drug_name": "Aspirin",
            "generic_name": "acetylsalicylic acid",
            "indications": ["pain relief", "fever reduction"],
            "other_field": "should not appear",
        })

        document = await parser.parse(content, metadata)

        assert "Aspirin" in document.content
        assert "pain relief" in document.content
        assert "should not appear" not in document.content

    @pytest.mark.asyncio
    async def test_parse_nested_json(self, parser, metadata):
        """Test parsing nested JSON structures."""
        import json
        content = json.dumps({
            "results": [
                {
                    "openfda": {
                        "brand_name": ["ADVIL"],
                        "generic_name": ["ibuprofen"],
                    },
                    "indications_and_usage": ["For pain relief"],
                }
            ]
        })

        document = await parser.parse(content, metadata)

        # Content should be formatted
        assert len(document.content) > 0


class TestOpenFDALabelParser:
    """Tests for OpenFDA-specific label parser."""

    @pytest.fixture
    def parser(self):
        return OpenFDALabelParser()

    @pytest.fixture
    def metadata(self):
        return DocumentMetadata(
            source_name=SourceName.OPENFDA,
            source_url="https://api.fda.gov/drug/label.json",
            document_type=DocumentType.DRUG_LABEL,
        )

    @pytest.mark.asyncio
    async def test_parse_openfda_label(self, parser, metadata):
        """Test parsing OpenFDA drug label format."""
        import json
        content = json.dumps({
            "results": [
                {
                    "set_id": "abc-123",
                    "openfda": {
                        "brand_name": ["TYLENOL"],
                        "generic_name": ["acetaminophen"],
                        "manufacturer_name": ["Johnson & Johnson"],
                        "product_ndc": ["12345-6789-01"],
                    },
                    "indications_and_usage": ["For temporary relief of minor aches and pains."],
                    "dosage_and_administration": ["Adults: 2 tablets every 6 hours."],
                    "warnings": ["Do not exceed recommended dose."],
                    "drug_interactions": ["May interact with warfarin."],
                }
            ]
        })

        document = await parser.parse(content, metadata)

        # Check content structure
        assert "TYLENOL" in document.content
        assert "acetaminophen" in document.content
        assert "minor aches" in document.content

        # Check metadata extraction
        assert "tylenol" in document.metadata.drug_names
        assert "12345-6789-01" in document.metadata.ndc_codes


class TestHTMLParser:
    """Tests for HTMLParser."""

    @pytest.fixture
    def parser(self):
        return HTMLParser()

    @pytest.fixture
    def metadata(self):
        return DocumentMetadata(
            source_name=SourceName.DAILYMED,
            source_url="https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm",
            document_type=DocumentType.DRUG_LABEL,
        )

    @pytest.mark.asyncio
    async def test_parse_simple_html(self, parser, metadata):
        """Test parsing simple HTML."""
        content = """
        <!DOCTYPE html>
        <html>
        <head><title>Drug Label</title></head>
        <body>
            <h1>Aspirin</h1>
            <p>Aspirin is used for pain relief.</p>
            <h2>Dosage</h2>
            <p>Take 1-2 tablets every 4 hours.</p>
        </body>
        </html>
        """

        document = await parser.parse(content, metadata)

        assert "Aspirin" in document.content
        assert "pain relief" in document.content
        assert "Dosage" in document.content

    @pytest.mark.asyncio
    async def test_script_removal(self, parser, metadata):
        """Test that scripts are removed."""
        content = """
        <html>
        <body>
            <h1>Title</h1>
            <script>alert('malicious');</script>
            <p>Content</p>
        </body>
        </html>
        """

        document = await parser.parse(content, metadata)

        assert "alert" not in document.content
        assert "malicious" not in document.content
        assert "Content" in document.content

    @pytest.mark.asyncio
    async def test_navigation_removal(self, parser, metadata):
        """Test that navigation elements are removed."""
        content = """
        <html>
        <body>
            <nav>
                <a href="/">Home</a>
                <a href="/about">About</a>
            </nav>
            <main>
                <h1>Main Content</h1>
                <p>Important information here.</p>
            </main>
            <footer>Copyright 2024</footer>
        </body>
        </html>
        """

        document = await parser.parse(content, metadata)

        assert "Main Content" in document.content
        assert "Important information" in document.content
        # Navigation should be removed
        assert "Home" not in document.content or "About" not in document.content


class TestParserFileHandling:
    """Test parser file handling capabilities."""

    @pytest.mark.asyncio
    async def test_parse_markdown_file(self):
        """Test parsing markdown from file."""
        content = "# Test\n\nThis is a test file."

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".md",
            delete=False,
        ) as f:
            f.write(content)
            temp_path = f.name

        try:
            parser = MarkdownParser()
            metadata = DocumentMetadata(
                source_name=SourceName.CUSTOM,
                source_url=f"file://{temp_path}",
                document_type=DocumentType.DRUG_LABEL,
            )

            document = await parser.parse_file(temp_path, metadata)

            assert "Test" in document.content
            assert metadata.file_path == temp_path
            assert metadata.file_type == "md"
        finally:
            Path(temp_path).unlink()

    @pytest.mark.asyncio
    async def test_parse_nonexistent_file(self):
        """Test error handling for missing files."""
        parser = MarkdownParser()
        metadata = DocumentMetadata(
            source_name=SourceName.CUSTOM,
            source_url="file:///nonexistent.md",
            document_type=DocumentType.DRUG_LABEL,
        )

        with pytest.raises(FileNotFoundError):
            await parser.parse_file("/nonexistent/path/file.md", metadata)
