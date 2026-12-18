"""
XML document parser for SPL (Structured Product Labeling) and other formats.
"""

import re
from pathlib import Path
from typing import List, Union, BinaryIO, Dict, Optional
from xml.etree import ElementTree as ET

from bs4 import BeautifulSoup

from config.logging_config import get_logger
from config.constants import FDA_LABEL_SECTIONS, SECTION_CATEGORY_MAP
from src.ingestion.base import BaseParser
from src.models.documents import Document, DocumentMetadata

logger = get_logger(__name__)


class XMLParser(BaseParser):
    """
    Generic XML parser with customizable element extraction.
    """

    @property
    def supported_extensions(self) -> List[str]:
        return [".xml"]

    def __init__(
        self,
        content_tags: Optional[List[str]] = None,
        text_separator: str = "\n",
        preserve_structure: bool = True,
    ):
        """
        Initialize XML parser.

        Args:
            content_tags: Tags to extract content from (None = all text)
            text_separator: Separator between text elements
            preserve_structure: Preserve heading structure in output
        """
        self.content_tags = content_tags
        self.text_separator = text_separator
        self.preserve_structure = preserve_structure

    async def parse(
        self,
        source: Union[str, Path, BinaryIO, bytes],
        metadata: DocumentMetadata,
    ) -> Document:
        """
        Parse an XML document.

        Args:
            source: File path, file object, or raw bytes/string
            metadata: Pre-populated metadata

        Returns:
            Parsed Document with text content
        """
        try:
            xml_content = await self._read_source(source)

            # Parse XML
            root = ET.fromstring(xml_content)

            # Extract text content
            content = self._extract_content(root)

            logger.info(
                "Parsed XML document",
                document_id=metadata.document_id,
                content_length=len(content),
            )

            return Document(content=content, metadata=metadata)

        except ET.ParseError as e:
            logger.error(
                "Invalid XML",
                document_id=metadata.document_id,
                error=str(e),
            )
            raise
        except Exception as e:
            logger.error(
                "Failed to parse XML",
                document_id=metadata.document_id,
                error=str(e),
            )
            raise

    async def _read_source(
        self,
        source: Union[str, Path, BinaryIO, bytes],
    ) -> str:
        """Read XML content from various source types."""
        if isinstance(source, bytes):
            return source.decode("utf-8", errors="replace")
        elif isinstance(source, (str, Path)):
            path = Path(source)
            if path.exists():
                return path.read_text(encoding="utf-8", errors="replace")
            else:
                return str(source)
        else:
            content = source.read()
            if isinstance(content, bytes):
                return content.decode("utf-8", errors="replace")
            return content

    def _extract_content(self, element: ET.Element, depth: int = 0) -> str:
        """Recursively extract text content from XML elements."""
        parts = []

        # Check if this element should be extracted
        tag_name = element.tag.split("}")[-1] if "}" in element.tag else element.tag

        if self.content_tags is None or tag_name in self.content_tags:
            # Get element text
            if element.text and element.text.strip():
                text = element.text.strip()
                if self.preserve_structure and tag_name.lower() in ["title", "heading", "h1", "h2", "h3"]:
                    text = f"{'#' * min(depth + 1, 6)} {text}"
                parts.append(text)

        # Process child elements
        for child in element:
            child_content = self._extract_content(child, depth + 1)
            if child_content:
                parts.append(child_content)

            # Get tail text
            if child.tail and child.tail.strip():
                parts.append(child.tail.strip())

        return self.text_separator.join(parts)


class SPLParser(BaseParser):
    """
    Parser for FDA Structured Product Labeling (SPL) XML format.

    SPL is the standard format for drug labeling submitted to the FDA.
    """

    # SPL XML namespaces
    NAMESPACES = {
        "spl": "urn:hl7-org:v3",
        "xsi": "http://www.w3.org/2001/XMLSchema-instance",
    }

    @property
    def supported_extensions(self) -> List[str]:
        return [".xml"]

    async def parse(
        self,
        source: Union[str, Path, BinaryIO, bytes],
        metadata: DocumentMetadata,
    ) -> Document:
        """
        Parse an SPL XML document.

        Args:
            source: File path, file object, or raw bytes
            metadata: Pre-populated metadata

        Returns:
            Parsed Document with structured content
        """
        try:
            # Read XML content
            if isinstance(source, bytes):
                xml_content = source.decode("utf-8", errors="replace")
            elif isinstance(source, (str, Path)):
                path = Path(source)
                if path.exists():
                    xml_content = path.read_text(encoding="utf-8", errors="replace")
                else:
                    xml_content = str(source)
            else:
                content = source.read()
                xml_content = content.decode("utf-8") if isinstance(content, bytes) else content

            # Use BeautifulSoup for more flexible parsing (handles namespaces better)
            soup = BeautifulSoup(xml_content, "xml")

            # Extract document info
            self._extract_metadata(soup, metadata)

            # Extract sections
            sections = self._extract_sections(soup)

            # Format content
            content_parts = []

            # Header
            if metadata.drug_names:
                content_parts.append(f"# {', '.join(metadata.drug_names).title()}")

            # Sections
            for section_name, section_content in sections.items():
                content_parts.append(f"\n## {section_name}\n\n{section_content}")

            content = "\n".join(content_parts)

            logger.info(
                "Parsed SPL document",
                document_id=metadata.document_id,
                drug_names=metadata.drug_names,
                sections=len(sections),
            )

            return Document(content=content, metadata=metadata)

        except Exception as e:
            logger.error(
                "Failed to parse SPL XML",
                document_id=metadata.document_id,
                error=str(e),
            )
            raise

    def _extract_metadata(self, soup: BeautifulSoup, metadata: DocumentMetadata) -> None:
        """Extract metadata from SPL document."""
        # Find drug names
        drug_names = []

        # Look for manufactured product
        for name_elem in soup.find_all("name"):
            name_text = name_elem.get_text(strip=True)
            if name_text:
                drug_names.append(name_text)

        # Look for generic name
        for generic in soup.find_all("genericMedicine"):
            name_elem = generic.find("name")
            if name_elem:
                drug_names.append(name_elem.get_text(strip=True))

        # Look for active ingredients
        for ingredient in soup.find_all("activeIngredientSubstance"):
            name_elem = ingredient.find("name")
            if name_elem:
                drug_names.append(name_elem.get_text(strip=True))

        metadata.drug_names = list(set(name.lower() for name in drug_names if name))

        # Extract document ID
        set_id = soup.find("setId")
        if set_id and set_id.get("root"):
            metadata.extra["set_id"] = set_id["root"]

        # Extract version
        version = soup.find("versionNumber")
        if version and version.get("value"):
            metadata.version = version["value"]

    def _extract_sections(self, soup: BeautifulSoup) -> Dict[str, str]:
        """Extract labeled sections from SPL document."""
        sections = {}

        # Find all component sections
        for component in soup.find_all("component"):
            section = component.find("section")
            if not section:
                continue

            # Get section code
            code_elem = section.find("code")
            section_code = ""
            section_name = ""

            if code_elem:
                section_code = code_elem.get("code", "")
                section_name = code_elem.get("displayName", "")

            # Try to get title
            title_elem = section.find("title")
            if title_elem:
                section_name = title_elem.get_text(strip=True)

            # Map to standard section names
            if not section_name and section_code:
                section_name = FDA_LABEL_SECTIONS.get(section_code, f"Section {section_code}")

            if not section_name:
                continue

            # Extract section text
            text_parts = []
            for text_elem in section.find_all("text"):
                text = self._extract_text_content(text_elem)
                if text:
                    text_parts.append(text)

            if text_parts:
                sections[section_name] = "\n\n".join(text_parts)

        return sections

    def _extract_text_content(self, element) -> str:
        """Extract clean text from an SPL text element."""
        # Get all text, handling nested elements
        text = element.get_text(separator=" ", strip=True)

        # Clean up whitespace
        text = re.sub(r"\s+", " ", text)

        # Handle list items
        for item in element.find_all("item"):
            item_text = item.get_text(strip=True)
            if item_text:
                text = text.replace(item_text, f"\n- {item_text}")

        return text.strip()
