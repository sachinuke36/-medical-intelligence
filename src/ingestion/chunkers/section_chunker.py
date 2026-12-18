"""
Section-aware chunker for FDA drug labels.

Preserves the structure of drug labels by chunking within sections,
maintaining context about which section each chunk belongs to.
"""

import re
from typing import List, Optional, Dict, Tuple

from config.logging_config import get_logger
from config.constants import FDA_LABEL_SECTIONS, SECTION_CATEGORY_MAP, DocumentCategory
from src.ingestion.chunkers.base_chunker import BaseChunker
from src.ingestion.chunkers.recursive_chunker import RecursiveChunker
from src.models.documents import Document, DocumentChunk

logger = get_logger(__name__)


class DrugLabelSectionChunker(BaseChunker):
    """
    Section-aware chunker specifically for FDA drug labels.

    Features:
    - Preserves FDA label section structure
    - Maintains section metadata on each chunk
    - Maps sections to categories (dosing, safety, interactions, etc.)
    - Handles hierarchical subsections
    - Keeps warnings and black box warnings intact when possible
    """

    # Section header patterns
    SECTION_PATTERNS = [
        # Markdown headers
        re.compile(r"^#{1,3}\s+(.+?)$", re.MULTILINE),
        # Numbered sections
        re.compile(r"^(\d+\.[\d.]*)\s+([A-Z][A-Z\s&]+)$", re.MULTILINE),
        # All caps section headers
        re.compile(r"^([A-Z][A-Z\s&]{3,})(?:\s*:)?$", re.MULTILINE),
    ]

    # Priority sections that should be kept intact if possible
    PRIORITY_SECTIONS = {
        "BOXED WARNING",
        "BLACK BOX WARNING",
        "CONTRAINDICATIONS",
        "WARNINGS AND PRECAUTIONS",
    }

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        preserve_priority_sections: bool = True,
        max_priority_section_size: int = 2048,
        include_section_header: bool = True,
    ):
        """
        Initialize drug label chunker.

        Args:
            chunk_size: Target chunk size
            chunk_overlap: Overlap between chunks
            preserve_priority_sections: Keep priority sections intact if under max size
            max_priority_section_size: Max size for priority section preservation
            include_section_header: Include section header in each chunk
        """
        super().__init__(chunk_size, chunk_overlap)
        self.preserve_priority_sections = preserve_priority_sections
        self.max_priority_section_size = max_priority_section_size
        self.include_section_header = include_section_header

        # Fallback chunker for large sections
        self._fallback_chunker = RecursiveChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk(self, document: Document) -> List[DocumentChunk]:
        """
        Chunk a drug label document preserving section structure.

        Args:
            document: The drug label document

        Returns:
            List of DocumentChunk objects with section metadata
        """
        text = document.content

        # Extract sections
        sections = self._extract_sections(text)

        logger.debug(
            "Extracted sections from drug label",
            document_id=document.document_id,
            num_sections=len(sections),
        )

        all_chunks = []

        for section_num, section_name, section_content, start_pos in sections:
            # Determine category from section
            category = self._get_section_category(section_num, section_name)

            # Create chunks for this section
            section_chunks = self._chunk_section(
                section_name=section_name,
                section_number=section_num,
                content=section_content,
                document=document,
                chunk_start_index=len(all_chunks),
                char_start=start_pos,
                category=category,
            )

            all_chunks.extend(section_chunks)

        # Update total chunks
        total = len(all_chunks)
        for chunk in all_chunks:
            chunk.metadata.total_chunks = total

        logger.info(
            "Chunked drug label",
            document_id=document.document_id,
            total_chunks=total,
            sections=len(sections),
        )

        return all_chunks

    def _extract_sections(
        self,
        text: str,
    ) -> List[Tuple[Optional[str], str, str, int]]:
        """
        Extract sections from drug label text.

        Returns:
            List of (section_number, section_name, content, start_position)
        """
        sections = []

        # Find all section headers
        all_matches = []

        for pattern in self.SECTION_PATTERNS:
            for match in pattern.finditer(text):
                # Extract section info based on pattern
                if pattern == self.SECTION_PATTERNS[0]:  # Markdown
                    section_name = match.group(1).strip()
                    section_num = None
                elif pattern == self.SECTION_PATTERNS[1]:  # Numbered
                    section_num = match.group(1).strip()
                    section_name = match.group(2).strip()
                else:  # All caps
                    section_num = None
                    section_name = match.group(1).strip()

                all_matches.append((match.start(), match.end(), section_num, section_name))

        # Sort by position
        all_matches.sort(key=lambda x: x[0])

        # Remove duplicates (overlapping matches)
        filtered_matches = []
        last_end = -1
        for start, end, num, name in all_matches:
            if start >= last_end:
                filtered_matches.append((start, end, num, name))
                last_end = end

        # Extract content between sections
        for i, (start, header_end, section_num, section_name) in enumerate(filtered_matches):
            # Find end of section
            if i + 1 < len(filtered_matches):
                content_end = filtered_matches[i + 1][0]
            else:
                content_end = len(text)

            content = text[header_end:content_end].strip()

            if content:
                sections.append((section_num, section_name, content, start))

        # Include content before first section if any
        if filtered_matches and filtered_matches[0][0] > 0:
            pre_content = text[:filtered_matches[0][0]].strip()
            if pre_content and len(pre_content) > 50:
                sections.insert(0, (None, "HEADER", pre_content, 0))

        return sections

    def _get_section_category(
        self,
        section_num: Optional[str],
        section_name: str,
    ) -> Optional[DocumentCategory]:
        """Map section to document category."""
        # Try section number first
        if section_num:
            # Extract primary section number
            primary_num = section_num.split(".")[0]
            if primary_num in SECTION_CATEGORY_MAP:
                return SECTION_CATEGORY_MAP[primary_num]

        # Try section name matching
        name_upper = section_name.upper()

        category_keywords = {
            DocumentCategory.DOSING: ["DOSAGE", "ADMINISTRATION", "DOSE"],
            DocumentCategory.SAFETY: ["WARNING", "PRECAUTION", "CAUTION", "BOXED"],
            DocumentCategory.INTERACTIONS: ["INTERACTION", "DRUG INTERACTION"],
            DocumentCategory.CONTRAINDICATIONS: ["CONTRAINDICATION"],
            DocumentCategory.ADVERSE_EFFECTS: ["ADVERSE", "SIDE EFFECT", "REACTION"],
            DocumentCategory.PHARMACOKINETICS: ["PHARMACOKINETIC", "ABSORPTION", "METABOLISM"],
            DocumentCategory.PHARMACODYNAMICS: ["PHARMACODYNAMIC", "MECHANISM"],
            DocumentCategory.INDICATIONS: ["INDICATION", "USAGE"],
        }

        for category, keywords in category_keywords.items():
            if any(kw in name_upper for kw in keywords):
                return category

        return None

    def _chunk_section(
        self,
        section_name: str,
        section_number: Optional[str],
        content: str,
        document: Document,
        chunk_start_index: int,
        char_start: int,
        category: Optional[DocumentCategory],
    ) -> List[DocumentChunk]:
        """Chunk a single section."""
        chunks = []

        # Check if this is a priority section
        is_priority = any(
            ps in section_name.upper() for ps in self.PRIORITY_SECTIONS
        )

        # Try to keep priority sections intact
        if (
            self.preserve_priority_sections
            and is_priority
            and len(content) <= self.max_priority_section_size
        ):
            chunk_content = content
            if self.include_section_header:
                chunk_content = f"## {section_name}\n\n{content}"

            chunk = self._create_section_chunk(
                content=chunk_content,
                document=document,
                chunk_index=chunk_start_index,
                section_name=section_name,
                section_number=section_number,
                category=category,
                start_char=char_start,
                end_char=char_start + len(content),
            )
            return [chunk]

        # Section is too large or not priority - split it
        if len(content) <= self.chunk_size:
            chunk_content = content
            if self.include_section_header:
                chunk_content = f"## {section_name}\n\n{content}"

            chunk = self._create_section_chunk(
                content=chunk_content,
                document=document,
                chunk_index=chunk_start_index,
                section_name=section_name,
                section_number=section_number,
                category=category,
                start_char=char_start,
                end_char=char_start + len(content),
            )
            return [chunk]

        # Use fallback chunker for large sections
        # Create temporary document for chunking
        temp_doc = Document(
            content=content,
            metadata=document.metadata,
        )
        sub_chunks = self._fallback_chunker.chunk(temp_doc)

        # Update chunks with section info
        for i, sub_chunk in enumerate(sub_chunks):
            chunk_content = sub_chunk.content
            if self.include_section_header and i == 0:
                chunk_content = f"## {section_name}\n\n{chunk_content}"
            elif self.include_section_header:
                chunk_content = f"## {section_name} (continued)\n\n{chunk_content}"

            chunk = self._create_section_chunk(
                content=chunk_content,
                document=document,
                chunk_index=chunk_start_index + len(chunks),
                section_name=section_name,
                section_number=section_number,
                category=category,
                start_char=char_start + (sub_chunk.metadata.start_char or 0),
                end_char=char_start + (sub_chunk.metadata.end_char or len(chunk_content)),
            )
            chunks.append(chunk)

        return chunks

    def _create_section_chunk(
        self,
        content: str,
        document: Document,
        chunk_index: int,
        section_name: str,
        section_number: Optional[str],
        category: Optional[DocumentCategory],
        start_char: int,
        end_char: int,
    ) -> DocumentChunk:
        """Create a chunk with section metadata."""
        chunk = self._create_chunk(
            content=content,
            document=document,
            chunk_index=chunk_index,
            section_name=section_name,
            section_number=section_number,
            start_char=start_char,
            end_char=end_char,
        )

        # Override category if determined from section
        if category:
            chunk.metadata.category = category

        return chunk
