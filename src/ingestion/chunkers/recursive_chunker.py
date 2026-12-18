"""
Recursive character text splitter with configurable separators.
"""

import re
from typing import List, Optional

from config.logging_config import get_logger
from src.ingestion.chunkers.base_chunker import BaseChunker
from src.models.documents import Document, DocumentChunk

logger = get_logger(__name__)


class RecursiveChunker(BaseChunker):
    """
    Recursive character text splitter.

    Splits text recursively using a hierarchy of separators,
    trying to keep semantically related text together.

    Default separator hierarchy:
    1. Double newlines (paragraph breaks)
    2. Single newlines
    3. Sentences (period + space)
    4. Words (spaces)
    5. Characters

    Features:
    - Preserves paragraph structure where possible
    - Handles page markers for PDFs
    - Tracks character positions
    - Configurable separators
    """

    DEFAULT_SEPARATORS = [
        "\n\n",  # Paragraphs
        "\n",    # Lines
        ". ",    # Sentences
        ", ",    # Clauses
        " ",     # Words
        "",      # Characters (last resort)
    ]

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None,
        keep_separator: bool = True,
        strip_whitespace: bool = True,
    ):
        """
        Initialize recursive chunker.

        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks
            separators: List of separators in order of preference
            keep_separator: Keep separator at end of chunks
            strip_whitespace: Strip whitespace from chunks
        """
        super().__init__(chunk_size, chunk_overlap)
        self.separators = separators or self.DEFAULT_SEPARATORS
        self.keep_separator = keep_separator
        self.strip_whitespace = strip_whitespace

    def chunk(self, document: Document) -> List[DocumentChunk]:
        """
        Split document into chunks.

        Args:
            document: The document to chunk

        Returns:
            List of DocumentChunk objects
        """
        text = document.content

        # Split recursively
        splits = self._split_text(text, self.separators)

        # Merge small splits and create chunks
        chunks = self._merge_splits(splits, document)

        # Update total_chunks in all chunk metadata
        total = len(chunks)
        for chunk in chunks:
            chunk.metadata.total_chunks = total

        logger.info(
            "Chunked document",
            document_id=document.document_id,
            total_chunks=total,
            avg_chunk_size=sum(len(c.content) for c in chunks) // max(total, 1),
        )

        return chunks

    def _split_text(
        self,
        text: str,
        separators: List[str],
    ) -> List[str]:
        """Recursively split text using separator hierarchy."""
        if not text:
            return []

        # Try each separator
        for i, separator in enumerate(separators):
            if separator == "":
                # Last resort: split by characters
                return list(text)

            if separator in text:
                splits = self._split_with_separator(text, separator)

                # Check if any split is too large
                final_splits = []
                remaining_separators = separators[i + 1:]

                for split in splits:
                    if len(split) > self.chunk_size and remaining_separators:
                        # Recursively split with next separator
                        sub_splits = self._split_text(split, remaining_separators)
                        final_splits.extend(sub_splits)
                    else:
                        final_splits.append(split)

                return final_splits

        # No separator found, return as-is
        return [text]

    def _split_with_separator(self, text: str, separator: str) -> List[str]:
        """Split text by separator, optionally keeping separator."""
        if not separator:
            return [text]

        if self.keep_separator:
            # Keep separator at end of each split (except last)
            parts = text.split(separator)
            splits = []
            for i, part in enumerate(parts):
                if i < len(parts) - 1:
                    splits.append(part + separator)
                elif part:  # Don't add empty last part
                    splits.append(part)
            return splits
        else:
            return [s for s in text.split(separator) if s]

    def _merge_splits(
        self,
        splits: List[str],
        document: Document,
    ) -> List[DocumentChunk]:
        """Merge small splits into chunks of appropriate size."""
        chunks = []
        current_text = ""
        current_start = 0

        for split in splits:
            # Check if adding this split would exceed chunk size
            if current_text and len(current_text) + len(split) > self.chunk_size:
                # Create chunk from current text
                chunk = self._create_chunk_from_text(
                    current_text,
                    document,
                    len(chunks),
                    current_start,
                )
                chunks.append(chunk)

                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_text)
                current_start = current_start + len(current_text) - len(overlap_text)
                current_text = overlap_text + split
            else:
                current_text += split

        # Create final chunk
        if current_text:
            if self.strip_whitespace:
                current_text = current_text.strip()

            if current_text:  # Check again after stripping
                chunk = self._create_chunk_from_text(
                    current_text,
                    document,
                    len(chunks),
                    current_start,
                )
                chunks.append(chunk)

        return chunks

    def _get_overlap_text(self, text: str) -> str:
        """Get the overlap portion from the end of text."""
        if self.chunk_overlap == 0:
            return ""

        if len(text) <= self.chunk_overlap:
            return text

        # Try to break at a natural boundary
        overlap_region = text[-self.chunk_overlap:]

        # Try to find a sentence boundary
        for sep in [". ", "\n", ", ", " "]:
            idx = overlap_region.find(sep)
            if idx != -1:
                return overlap_region[idx + len(sep):]

        return overlap_region

    def _create_chunk_from_text(
        self,
        text: str,
        document: Document,
        chunk_index: int,
        start_char: int,
    ) -> DocumentChunk:
        """Create a document chunk from text."""
        if self.strip_whitespace:
            text = text.strip()

        # Try to extract page number from page markers
        page_number = self._extract_page_number(text)

        # Try to extract section name
        section_name = self._extract_section_name(text)

        return self._create_chunk(
            content=text,
            document=document,
            chunk_index=chunk_index,
            section_name=section_name,
            page_number=page_number,
            start_char=start_char,
            end_char=start_char + len(text),
        )

    def _extract_page_number(self, text: str) -> Optional[int]:
        """Extract page number from page markers in text."""
        # Look for page markers like "---PAGE 1---"
        match = re.search(r"---PAGE\s+(\d+)---", text)
        if match:
            return int(match.group(1))
        return None

    def _extract_section_name(self, text: str) -> Optional[str]:
        """Extract section name from markdown headers."""
        # Look for markdown headers
        match = re.match(r"^#{1,6}\s+(.+?)(?:\n|$)", text)
        if match:
            return match.group(1).strip()
        return None
