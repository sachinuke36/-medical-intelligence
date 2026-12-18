"""
Base chunker class with shared functionality.
"""

from abc import ABC, abstractmethod
from typing import List, Optional

from src.models.documents import Document, DocumentChunk, ChunkMetadata


class BaseChunker(ABC):
    """Abstract base class for document chunkers."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
    ):
        """
        Initialize the chunker.

        Args:
            chunk_size: Target size for each chunk (in characters)
            chunk_overlap: Overlap between consecutive chunks
        """
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunk(self, document: Document) -> List[DocumentChunk]:
        """
        Split a document into chunks.

        Args:
            document: The document to chunk

        Returns:
            List of DocumentChunk objects
        """
        pass

    def _create_chunk(
        self,
        content: str,
        document: Document,
        chunk_index: int,
        total_chunks: Optional[int] = None,
        section_name: Optional[str] = None,
        section_number: Optional[str] = None,
        page_number: Optional[int] = None,
        start_char: Optional[int] = None,
        end_char: Optional[int] = None,
    ) -> DocumentChunk:
        """Create a DocumentChunk with proper metadata."""
        metadata = ChunkMetadata(
            document_id=document.metadata.document_id,
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            section_name=section_name,
            section_number=section_number,
            page_number=page_number,
            start_char=start_char,
            end_char=end_char,
            source_name=document.metadata.source_name,
            source_url=document.metadata.source_url,
            document_type=document.metadata.document_type,
            category=document.metadata.category,
            drug_names=document.metadata.drug_names,
        )

        return DocumentChunk(content=content, metadata=metadata)

    def _estimate_token_count(self, text: str) -> int:
        """
        Estimate token count for a text string.

        Uses a simple heuristic: ~4 characters per token for English text.
        """
        return len(text) // 4
