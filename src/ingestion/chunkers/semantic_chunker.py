"""
Semantic chunker that respects document structure and meaning.
"""

import re
from typing import List, Optional, Tuple

from config.logging_config import get_logger
from src.ingestion.chunkers.base_chunker import BaseChunker
from src.models.documents import Document, DocumentChunk

logger = get_logger(__name__)


class SemanticChunker(BaseChunker):
    """
    Semantic chunker that respects document structure.

    Features:
    - Preserves sections and headings
    - Keeps paragraphs together when possible
    - Handles lists and tables as units
    - Falls back to recursive splitting for large sections
    """

    # Patterns for section detection
    HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)$", re.MULTILINE)
    NUMBERED_SECTION_PATTERN = re.compile(r"^(\d+\.[\d.]*)\s+([A-Z][A-Za-z\s]+)$", re.MULTILINE)
    LIST_ITEM_PATTERN = re.compile(r"^[\s]*[-*•]\s+", re.MULTILINE)
    TABLE_PATTERN = re.compile(r"\[TABLE\].*?\[/TABLE\]", re.DOTALL)

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        min_chunk_size: int = 100,
        preserve_tables: bool = True,
        preserve_lists: bool = True,
    ):
        """
        Initialize semantic chunker.

        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks
            min_chunk_size: Minimum chunk size (don't create tiny chunks)
            preserve_tables: Keep tables as single chunks
            preserve_lists: Keep list items together when possible
        """
        super().__init__(chunk_size, chunk_overlap)
        self.min_chunk_size = min_chunk_size
        self.preserve_tables = preserve_tables
        self.preserve_lists = preserve_lists

    def chunk(self, document: Document) -> List[DocumentChunk]:
        """
        Split document into semantically meaningful chunks.

        Args:
            document: The document to chunk

        Returns:
            List of DocumentChunk objects
        """
        text = document.content

        # Extract structural elements
        sections = self._extract_sections(text)

        # Process each section
        all_chunks = []

        for section_name, section_content, start_pos in sections:
            section_chunks = self._chunk_section(
                section_content,
                section_name,
                document,
                len(all_chunks),
                start_pos,
            )
            all_chunks.extend(section_chunks)

        # Update total chunks count
        total = len(all_chunks)
        for chunk in all_chunks:
            chunk.metadata.total_chunks = total

        logger.info(
            "Semantically chunked document",
            document_id=document.document_id,
            total_chunks=total,
            sections=len(sections),
        )

        return all_chunks

    def _extract_sections(self, text: str) -> List[Tuple[Optional[str], str, int]]:
        """
        Extract sections from document text.

        Returns:
            List of (section_name, section_content, start_position) tuples
        """
        sections = []

        # Find all headings
        headings = list(self.HEADING_PATTERN.finditer(text))

        if not headings:
            # No sections found, treat entire document as one section
            return [(None, text, 0)]

        # Extract content between headings
        for i, match in enumerate(headings):
            heading_text = match.group(2).strip()
            start = match.start()

            # Find end of section (next heading or end of document)
            if i + 1 < len(headings):
                end = headings[i + 1].start()
            else:
                end = len(text)

            section_content = text[match.end():end].strip()

            if section_content:
                sections.append((heading_text, section_content, start))

        # Include content before first heading if any
        if headings and headings[0].start() > 0:
            pre_content = text[:headings[0].start()].strip()
            if pre_content:
                sections.insert(0, (None, pre_content, 0))

        return sections

    def _chunk_section(
        self,
        content: str,
        section_name: Optional[str],
        document: Document,
        chunk_start_index: int,
        char_start: int,
    ) -> List[DocumentChunk]:
        """Chunk a single section of content."""
        chunks = []

        # Handle special elements first
        if self.preserve_tables:
            content, table_chunks = self._extract_tables(
                content, section_name, document, chunk_start_index, char_start
            )
            # We'll insert table chunks at the right positions later

        # If section is small enough, keep as single chunk
        if len(content) <= self.chunk_size:
            if len(content) >= self.min_chunk_size:
                chunk = self._create_chunk(
                    content=content,
                    document=document,
                    chunk_index=chunk_start_index + len(chunks),
                    section_name=section_name,
                    start_char=char_start,
                    end_char=char_start + len(content),
                )
                chunks.append(chunk)
            return chunks

        # Split by paragraphs
        paragraphs = self._split_paragraphs(content)

        # Merge paragraphs into chunks
        current_text = ""
        current_start = char_start

        for para in paragraphs:
            if not para.strip():
                continue

            # Check if adding paragraph exceeds limit
            if current_text and len(current_text) + len(para) + 2 > self.chunk_size:
                # Create chunk
                chunk = self._create_chunk(
                    content=current_text.strip(),
                    document=document,
                    chunk_index=chunk_start_index + len(chunks),
                    section_name=section_name,
                    start_char=current_start,
                    end_char=current_start + len(current_text),
                )
                chunks.append(chunk)

                # Start new chunk
                current_start = current_start + len(current_text)
                current_text = para
            else:
                if current_text:
                    current_text += "\n\n" + para
                else:
                    current_text = para

        # Create final chunk
        if current_text.strip() and len(current_text.strip()) >= self.min_chunk_size:
            chunk = self._create_chunk(
                content=current_text.strip(),
                document=document,
                chunk_index=chunk_start_index + len(chunks),
                section_name=section_name,
                start_char=current_start,
                end_char=current_start + len(current_text),
            )
            chunks.append(chunk)

        return chunks

    def _split_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs."""
        # Split on double newlines
        paragraphs = re.split(r"\n\s*\n", text)
        return [p.strip() for p in paragraphs if p.strip()]

    def _extract_tables(
        self,
        content: str,
        section_name: Optional[str],
        document: Document,
        chunk_start_index: int,
        char_start: int,
    ) -> Tuple[str, List[DocumentChunk]]:
        """Extract tables as separate chunks."""
        table_chunks = []
        new_content = content

        for match in self.TABLE_PATTERN.finditer(content):
            table_text = match.group()

            # Create table chunk
            chunk = self._create_chunk(
                content=table_text,
                document=document,
                chunk_index=chunk_start_index + len(table_chunks),
                section_name=f"{section_name} [Table]" if section_name else "[Table]",
                start_char=char_start + match.start(),
                end_char=char_start + match.end(),
            )
            table_chunks.append(chunk)

            # Replace table with placeholder
            new_content = new_content.replace(table_text, "[TABLE EXTRACTED]")

        return new_content, table_chunks


class SentenceChunker(BaseChunker):
    """
    Chunker that splits on sentence boundaries.

    Useful for maintaining semantic coherence at sentence level.
    """

    # Sentence boundary pattern
    SENTENCE_PATTERN = re.compile(
        r'(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])\s*\n',
        re.MULTILINE
    )

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        min_sentences: int = 1,
    ):
        """
        Initialize sentence chunker.

        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks (in characters, will round to sentences)
            min_sentences: Minimum sentences per chunk
        """
        super().__init__(chunk_size, chunk_overlap)
        self.min_sentences = min_sentences

    def chunk(self, document: Document) -> List[DocumentChunk]:
        """Split document into chunks at sentence boundaries."""
        text = document.content

        # Split into sentences
        sentences = self.SENTENCE_PATTERN.split(text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return []

        chunks = []
        current_sentences = []
        current_length = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            # Check if adding sentence exceeds limit
            if current_length + sentence_len > self.chunk_size and len(current_sentences) >= self.min_sentences:
                # Create chunk
                chunk_text = " ".join(current_sentences)
                chunk = self._create_chunk(
                    content=chunk_text,
                    document=document,
                    chunk_index=len(chunks),
                )
                chunks.append(chunk)

                # Calculate overlap (number of sentences to keep)
                overlap_sentences = []
                overlap_length = 0
                for s in reversed(current_sentences):
                    if overlap_length + len(s) > self.chunk_overlap:
                        break
                    overlap_sentences.insert(0, s)
                    overlap_length += len(s)

                current_sentences = overlap_sentences
                current_length = overlap_length

            current_sentences.append(sentence)
            current_length += sentence_len

        # Create final chunk
        if current_sentences:
            chunk_text = " ".join(current_sentences)
            chunk = self._create_chunk(
                content=chunk_text,
                document=document,
                chunk_index=len(chunks),
            )
            chunks.append(chunk)

        # Update total chunks
        total = len(chunks)
        for chunk in chunks:
            chunk.metadata.total_chunks = total

        return chunks
