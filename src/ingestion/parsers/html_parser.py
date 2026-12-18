"""
HTML document parser with structure preservation.
"""

import re
from pathlib import Path
from typing import List, Union, BinaryIO, Optional

from bs4 import BeautifulSoup, Tag
import markdownify

from config.logging_config import get_logger
from src.ingestion.base import BaseParser
from src.models.documents import Document, DocumentMetadata

logger = get_logger(__name__)


class HTMLParser(BaseParser):
    """
    HTML parser that preserves document structure.

    Features:
    - Extracts main content, filtering navigation/ads
    - Preserves headings and section structure
    - Converts to clean markdown format
    - Handles FDA drug label HTML format
    """

    @property
    def supported_extensions(self) -> List[str]:
        return [".html", ".htm"]

    def __init__(
        self,
        convert_to_markdown: bool = True,
        preserve_links: bool = True,
        remove_scripts: bool = True,
        remove_styles: bool = True,
        content_selectors: Optional[List[str]] = None,
        exclude_selectors: Optional[List[str]] = None,
    ):
        """
        Initialize HTML parser.

        Args:
            convert_to_markdown: Convert HTML to markdown format
            preserve_links: Keep hyperlinks in output
            remove_scripts: Remove script tags
            remove_styles: Remove style tags and attributes
            content_selectors: CSS selectors for main content (priority order)
            exclude_selectors: CSS selectors for elements to exclude
        """
        self.convert_to_markdown = convert_to_markdown
        self.preserve_links = preserve_links
        self.remove_scripts = remove_scripts
        self.remove_styles = remove_styles

        # Default content selectors - common patterns for medical sites
        self.content_selectors = content_selectors or [
            "article",
            "main",
            '[role="main"]',
            ".content",
            "#content",
            ".drug-label-sections",  # DailyMed specific
            ".document-content",
        ]

        # Default exclusions - navigation, ads, etc.
        self.exclude_selectors = exclude_selectors or [
            "nav",
            "header",
            "footer",
            ".navigation",
            ".sidebar",
            ".advertisement",
            ".cookie-notice",
            "#comments",
            ".social-share",
        ]

    async def parse(
        self,
        source: Union[str, Path, BinaryIO, bytes],
        metadata: DocumentMetadata,
    ) -> Document:
        """
        Parse an HTML document.

        Args:
            source: File path, file object, URL content, or raw bytes
            metadata: Pre-populated metadata

        Returns:
            Parsed Document with clean text content
        """
        try:
            # Read HTML content
            html_content = await self._read_source(source)

            # Parse with BeautifulSoup
            soup = BeautifulSoup(html_content, "lxml")

            # Clean the document
            self._clean_document(soup)

            # Extract main content
            main_content = self._extract_main_content(soup)

            # Convert to text/markdown
            if self.convert_to_markdown:
                content = self._convert_to_markdown(main_content)
            else:
                content = self._extract_text(main_content)

            # Clean up whitespace
            content = self._clean_whitespace(content)

            logger.info(
                "Parsed HTML document",
                document_id=metadata.document_id,
                content_length=len(content),
            )

            return Document(content=content, metadata=metadata)

        except Exception as e:
            logger.error(
                "Failed to parse HTML",
                document_id=metadata.document_id,
                error=str(e),
            )
            raise

    async def _read_source(
        self,
        source: Union[str, Path, BinaryIO, bytes],
    ) -> str:
        """Read HTML content from various source types."""
        if isinstance(source, bytes):
            return source.decode("utf-8", errors="replace")
        elif isinstance(source, (str, Path)):
            path = Path(source)
            if path.exists():
                return path.read_text(encoding="utf-8", errors="replace")
            else:
                # Assume it's HTML string content
                return str(source)
        else:
            # File-like object
            content = source.read()
            if isinstance(content, bytes):
                return content.decode("utf-8", errors="replace")
            return content

    def _clean_document(self, soup: BeautifulSoup) -> None:
        """Remove unwanted elements from the document."""
        # Remove scripts
        if self.remove_scripts:
            for script in soup.find_all("script"):
                script.decompose()

        # Remove styles
        if self.remove_styles:
            for style in soup.find_all("style"):
                style.decompose()
            # Remove inline styles
            for tag in soup.find_all(attrs={"style": True}):
                del tag["style"]

        # Remove excluded elements
        for selector in self.exclude_selectors:
            for element in soup.select(selector):
                element.decompose()

        # Remove comments
        from bs4 import Comment
        for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
            comment.extract()

    def _extract_main_content(self, soup: BeautifulSoup) -> Tag:
        """Extract the main content area of the document."""
        # Try content selectors in order
        for selector in self.content_selectors:
            content = soup.select_one(selector)
            if content and content.get_text(strip=True):
                return content

        # Fall back to body
        body = soup.find("body")
        if body:
            return body

        # Last resort: entire document
        return soup

    def _convert_to_markdown(self, element: Tag) -> str:
        """Convert HTML element to markdown."""
        # Configure markdownify
        md = markdownify.markdownify(
            str(element),
            heading_style="atx",
            bullets="-",
            strip=["img"] if not self.preserve_links else [],
        )
        return md

    def _extract_text(self, element: Tag) -> str:
        """Extract plain text with structure preservation."""
        lines = []
        for elem in element.descendants:
            if isinstance(elem, str):
                text = elem.strip()
                if text:
                    lines.append(text)
            elif elem.name in ["h1", "h2", "h3", "h4", "h5", "h6"]:
                level = int(elem.name[1])
                text = elem.get_text(strip=True)
                if text:
                    lines.append(f"\n{'#' * level} {text}\n")
            elif elem.name == "p":
                text = elem.get_text(strip=True)
                if text:
                    lines.append(f"\n{text}\n")
            elif elem.name in ["li"]:
                text = elem.get_text(strip=True)
                if text:
                    lines.append(f"- {text}")

        return "\n".join(lines)

    def _clean_whitespace(self, text: str) -> str:
        """Clean up excessive whitespace."""
        # Replace multiple newlines with double newline
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Replace multiple spaces with single space
        text = re.sub(r" {2,}", " ", text)
        # Strip lines
        lines = [line.strip() for line in text.split("\n")]
        return "\n".join(lines).strip()


class DailyMedHTMLParser(HTMLParser):
    """
    Specialized parser for DailyMed FDA drug label HTML pages.

    Extracts structured sections from drug labels.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # DailyMed-specific selectors
        self.content_selectors = [
            ".drug-label-sections",
            "#defined-sections",
            ".contentTableTitle",
        ]

    async def parse(
        self,
        source: Union[str, Path, BinaryIO, bytes],
        metadata: DocumentMetadata,
    ) -> Document:
        """Parse DailyMed drug label HTML."""
        html_content = await self._read_source(source)
        soup = BeautifulSoup(html_content, "lxml")
        self._clean_document(soup)

        # Extract sections with their headers
        sections = self._extract_label_sections(soup)

        # Format content with section markers
        content_parts = []
        for section_name, section_content in sections.items():
            content_parts.append(f"\n## {section_name}\n\n{section_content}")

        content = "\n".join(content_parts)

        # Store section info in metadata
        metadata.extra["sections"] = list(sections.keys())

        logger.info(
            "Parsed DailyMed drug label",
            document_id=metadata.document_id,
            sections=len(sections),
        )

        return Document(content=content, metadata=metadata)

    def _extract_label_sections(self, soup: BeautifulSoup) -> dict:
        """Extract labeled sections from DailyMed format."""
        sections = {}

        # Look for section headers
        section_headers = soup.find_all(["h2", "h3"], class_=re.compile(r"section"))

        for header in section_headers:
            section_name = header.get_text(strip=True)
            if not section_name:
                continue

            # Find content following the header
            content_parts = []
            for sibling in header.find_next_siblings():
                # Stop at next section header
                if sibling.name in ["h2", "h3"] and sibling.get("class"):
                    break
                text = sibling.get_text(strip=True)
                if text:
                    content_parts.append(text)

            if content_parts:
                sections[section_name] = "\n".join(content_parts)

        return sections
