"""
PDF document parser using pdfplumber for text extraction.
"""

import io
from pathlib import Path
from typing import List, Union, BinaryIO, Optional

import pdfplumber

from config.logging_config import get_logger
from src.ingestion.base import BaseParser
from src.models.documents import Document, DocumentMetadata

logger = get_logger(__name__)


class PDFParser(BaseParser):
    """
    PDF parser using pdfplumber for accurate text extraction.

    Features:
    - Page-by-page extraction with page numbers
    - Table detection and formatting
    - Preserves document structure
    - Handles multi-column layouts
    """

    @property
    def supported_extensions(self) -> List[str]:
        return [".pdf"]

    def __init__(
        self,
        extract_tables: bool = True,
        table_separator: str = " | ",
        page_separator: str = "\n\n---PAGE {page}---\n\n",
    ):
        """
        Initialize PDF parser.

        Args:
            extract_tables: Whether to extract and format tables
            table_separator: Separator between table cells
            page_separator: Format string for page separators (use {page} for page number)
        """
        self.extract_tables = extract_tables
        self.table_separator = table_separator
        self.page_separator = page_separator

    async def parse(
        self,
        source: Union[str, Path, BinaryIO, bytes],
        metadata: DocumentMetadata,
    ) -> Document:
        """
        Parse a PDF document.

        Args:
            source: File path, file object, or raw bytes
            metadata: Pre-populated metadata

        Returns:
            Parsed Document with page-delimited content
        """
        try:
            # Handle different source types
            if isinstance(source, (str, Path)):
                pdf_file = pdfplumber.open(source)
            elif isinstance(source, bytes):
                pdf_file = pdfplumber.open(io.BytesIO(source))
            else:
                pdf_file = pdfplumber.open(source)

            with pdf_file as pdf:
                pages_text: List[str] = []
                total_pages = len(pdf.pages)
                metadata.total_pages = total_pages

                for page_num, page in enumerate(pdf.pages, start=1):
                    page_content = self._extract_page_content(page)

                    if page_content.strip():
                        # Add page marker
                        if self.page_separator:
                            page_header = self.page_separator.format(page=page_num)
                            pages_text.append(f"{page_header}{page_content}")
                        else:
                            pages_text.append(page_content)

                full_content = "\n".join(pages_text)

                logger.info(
                    "Parsed PDF document",
                    document_id=metadata.document_id,
                    total_pages=total_pages,
                    content_length=len(full_content),
                )

                return Document(content=full_content, metadata=metadata)

        except Exception as e:
            logger.error(
                "Failed to parse PDF",
                document_id=metadata.document_id,
                error=str(e),
            )
            raise

    def _extract_page_content(self, page: pdfplumber.page.Page) -> str:
        """Extract content from a single page."""
        content_parts: List[str] = []

        # Extract main text
        text = page.extract_text()
        if text:
            content_parts.append(text)

        # Extract tables if enabled
        if self.extract_tables:
            tables = page.extract_tables()
            for table in tables:
                table_text = self._format_table(table)
                if table_text:
                    content_parts.append(f"\n[TABLE]\n{table_text}\n[/TABLE]")

        return "\n".join(content_parts)

    def _format_table(self, table: List[List[Optional[str]]]) -> str:
        """Format a table as text."""
        if not table:
            return ""

        rows: List[str] = []
        for row in table:
            # Clean and join cells
            cells = [
                (cell or "").strip().replace("\n", " ")
                for cell in row
            ]
            if any(cells):  # Skip empty rows
                rows.append(self.table_separator.join(cells))

        return "\n".join(rows)


class PDFParserWithOCR(PDFParser):
    """
    PDF parser with OCR fallback for scanned documents.

    Note: Requires pytesseract and pdf2image packages.
    """

    def __init__(
        self,
        use_ocr_fallback: bool = True,
        ocr_language: str = "eng",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.use_ocr_fallback = use_ocr_fallback
        self.ocr_language = ocr_language

    async def parse(
        self,
        source: Union[str, Path, BinaryIO, bytes],
        metadata: DocumentMetadata,
    ) -> Document:
        """Parse PDF with OCR fallback if needed."""
        # First try regular extraction
        document = await super().parse(source, metadata)

        # Check if content is too short (might be scanned)
        if self.use_ocr_fallback and len(document.content.strip()) < 100:
            logger.info(
                "PDF appears to be scanned, attempting OCR",
                document_id=metadata.document_id,
            )
            try:
                ocr_content = await self._extract_with_ocr(source)
                if len(ocr_content) > len(document.content):
                    document = Document(content=ocr_content, metadata=metadata)
                    metadata.extra["ocr_used"] = True
            except ImportError:
                logger.warning("OCR packages not installed, skipping OCR extraction")
            except Exception as e:
                logger.warning(f"OCR extraction failed: {e}")

        return document

    async def _extract_with_ocr(self, source: Union[str, Path, BinaryIO, bytes]) -> str:
        """Extract text using OCR."""
        try:
            import pytesseract
            from pdf2image import convert_from_path, convert_from_bytes
        except ImportError:
            raise ImportError(
                "OCR requires pytesseract and pdf2image. "
                "Install with: pip install pytesseract pdf2image"
            )

        # Convert PDF to images
        if isinstance(source, (str, Path)):
            images = convert_from_path(str(source))
        elif isinstance(source, bytes):
            images = convert_from_bytes(source)
        else:
            # Read bytes from file object
            source.seek(0)
            images = convert_from_bytes(source.read())

        # Extract text from each page
        pages_text = []
        for i, image in enumerate(images, start=1):
            text = pytesseract.image_to_string(image, lang=self.ocr_language)
            if text.strip():
                pages_text.append(f"\n---PAGE {i}---\n{text}")

        return "\n".join(pages_text)
