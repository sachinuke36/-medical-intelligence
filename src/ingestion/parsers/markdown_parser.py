"""
Markdown document parser with structure extraction.
"""

import re
from pathlib import Path
from typing import List, Union, BinaryIO, Dict, Optional, Tuple

from config.logging_config import get_logger
from src.ingestion.base import BaseParser
from src.models.documents import Document, DocumentMetadata

logger = get_logger(__name__)


class MarkdownParser(BaseParser):
    """
    Markdown parser that preserves document structure.

    Features:
    - Extracts headings and sections
    - Preserves code blocks
    - Handles tables
    - Extracts metadata from front matter
    """

    @property
    def supported_extensions(self) -> List[str]:
        return [".md", ".markdown"]

    def __init__(
        self,
        extract_front_matter: bool = True,
        preserve_code_blocks: bool = True,
        normalize_headings: bool = False,
    ):
        """
        Initialize Markdown parser.

        Args:
            extract_front_matter: Parse YAML front matter if present
            preserve_code_blocks: Keep code blocks intact
            normalize_headings: Normalize heading levels (start from h1)
        """
        self.extract_front_matter = extract_front_matter
        self.preserve_code_blocks = preserve_code_blocks
        self.normalize_headings = normalize_headings

    async def parse(
        self,
        source: Union[str, Path, BinaryIO, bytes],
        metadata: DocumentMetadata,
    ) -> Document:
        """
        Parse a Markdown document.

        Args:
            source: File path, file object, or raw content
            metadata: Pre-populated metadata

        Returns:
            Parsed Document with markdown content
        """
        try:
            content = await self._read_source(source)

            # Extract front matter if present
            if self.extract_front_matter:
                front_matter, content = self._extract_front_matter(content)
                if front_matter:
                    metadata.extra["front_matter"] = front_matter
                    # Extract common metadata fields
                    if "title" in front_matter:
                        metadata.extra["title"] = front_matter["title"]
                    if "date" in front_matter:
                        metadata.extra["date"] = front_matter["date"]

            # Normalize headings if requested
            if self.normalize_headings:
                content = self._normalize_headings(content)

            # Extract sections for metadata
            sections = self._extract_sections(content)
            if sections:
                metadata.extra["sections"] = list(sections.keys())

            logger.info(
                "Parsed Markdown document",
                document_id=metadata.document_id,
                content_length=len(content),
                sections=len(sections),
            )

            return Document(content=content, metadata=metadata)

        except Exception as e:
            logger.error(
                "Failed to parse Markdown",
                document_id=metadata.document_id,
                error=str(e),
            )
            raise

    async def _read_source(
        self,
        source: Union[str, Path, BinaryIO, bytes],
    ) -> str:
        """Read Markdown content from various source types."""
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

    def _extract_front_matter(self, content: str) -> Tuple[Optional[Dict], str]:
        """Extract YAML front matter from markdown content."""
        # Check for YAML front matter (---\n...\n---)
        if not content.startswith("---"):
            return None, content

        # Find closing delimiter
        end_match = re.search(r"\n---\s*\n", content[3:])
        if not end_match:
            return None, content

        front_matter_text = content[3 : end_match.start() + 3]
        remaining_content = content[end_match.end() + 3 :]

        # Parse YAML
        try:
            import yaml

            front_matter = yaml.safe_load(front_matter_text)
            return front_matter, remaining_content
        except ImportError:
            # YAML not available, skip front matter parsing
            logger.warning("PyYAML not installed, skipping front matter extraction")
            return None, content
        except Exception as e:
            logger.warning(f"Failed to parse front matter: {e}")
            return None, content

    def _normalize_headings(self, content: str) -> str:
        """Normalize heading levels to start from h1."""
        lines = content.split("\n")

        # Find minimum heading level
        min_level = 6
        for line in lines:
            match = re.match(r"^(#{1,6})\s", line)
            if match:
                level = len(match.group(1))
                min_level = min(min_level, level)

        if min_level == 1 or min_level == 6:
            return content

        # Adjust heading levels
        adjustment = min_level - 1
        adjusted_lines = []
        for line in lines:
            match = re.match(r"^(#{1,6})\s(.*)$", line)
            if match:
                level = len(match.group(1)) - adjustment
                level = max(1, min(6, level))  # Clamp to 1-6
                line = f"{'#' * level} {match.group(2)}"
            adjusted_lines.append(line)

        return "\n".join(adjusted_lines)

    def _extract_sections(self, content: str) -> Dict[str, str]:
        """Extract sections based on headings."""
        sections = {}
        current_heading = None
        current_content = []

        for line in content.split("\n"):
            heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)
            if heading_match:
                # Save previous section
                if current_heading and current_content:
                    sections[current_heading] = "\n".join(current_content).strip()

                current_heading = heading_match.group(2).strip()
                current_content = []
            else:
                current_content.append(line)

        # Save last section
        if current_heading and current_content:
            sections[current_heading] = "\n".join(current_content).strip()

        return sections

    def get_sections(self, content: str) -> List[Tuple[int, str, str]]:
        """
        Get all sections with their heading level.

        Returns:
            List of (level, heading_text, section_content) tuples
        """
        sections = []
        current_level = 0
        current_heading = ""
        current_content = []

        for line in content.split("\n"):
            heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)
            if heading_match:
                # Save previous section
                if current_heading:
                    sections.append((
                        current_level,
                        current_heading,
                        "\n".join(current_content).strip()
                    ))

                current_level = len(heading_match.group(1))
                current_heading = heading_match.group(2).strip()
                current_content = []
            else:
                current_content.append(line)

        # Save last section
        if current_heading:
            sections.append((
                current_level,
                current_heading,
                "\n".join(current_content).strip()
            ))

        return sections
