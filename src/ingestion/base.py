"""
Base classes for document parsing and chunking.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Union, BinaryIO

from src.models.documents import Document, DocumentChunk, DocumentMetadata


class BaseParser(ABC):
    """Abstract base class for document parsers."""

    @property
    @abstractmethod
    def supported_extensions(self) -> List[str]:
        """List of file extensions this parser supports."""
        pass

    @abstractmethod
    async def parse(
        self,
        source: Union[str, Path, BinaryIO, bytes],
        metadata: DocumentMetadata,
    ) -> Document:
        """
        Parse a document from various source types.

        Args:
            source: File path, file object, or raw bytes
            metadata: Pre-populated metadata for the document

        Returns:
            Parsed Document object
        """
        pass

    def can_parse(self, file_path: Union[str, Path]) -> bool:
        """Check if this parser can handle the given file."""
        path = Path(file_path) if isinstance(file_path, str) else file_path
        return path.suffix.lower() in self.supported_extensions

    async def parse_file(
        self,
        file_path: Union[str, Path],
        metadata: DocumentMetadata,
    ) -> Document:
        """
        Parse a document from a file path.

        Args:
            file_path: Path to the file
            metadata: Pre-populated metadata

        Returns:
            Parsed Document object
        """
        path = Path(file_path) if isinstance(file_path, str) else file_path

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if not self.can_parse(path):
            raise ValueError(
                f"Unsupported file type: {path.suffix}. "
                f"Supported: {self.supported_extensions}"
            )

        # Update metadata with file info
        metadata.file_path = str(path)
        metadata.file_type = path.suffix.lower().lstrip(".")

        return await self.parse(path, metadata)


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
            chunk_size: Target size for each chunk (in characters or tokens)
            chunk_overlap: Overlap between consecutive chunks
        """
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

    def _create_chunk_metadata(
        self,
        document: Document,
        chunk_index: int,
        total_chunks: Optional[int] = None,
        section_name: Optional[str] = None,
        section_number: Optional[str] = None,
        page_number: Optional[int] = None,
        start_char: Optional[int] = None,
        end_char: Optional[int] = None,
    ):
        """Create metadata for a chunk inheriting from document metadata."""
        from src.models.documents import ChunkMetadata

        return ChunkMetadata(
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


class ParserRegistry:
    """Registry for document parsers."""

    _parsers: dict[str, BaseParser] = {}

    @classmethod
    def register(cls, parser: BaseParser) -> None:
        """Register a parser for its supported extensions."""
        for ext in parser.supported_extensions:
            cls._parsers[ext.lower()] = parser

    @classmethod
    def get_parser(cls, file_path: Union[str, Path]) -> Optional[BaseParser]:
        """Get a parser for the given file."""
        path = Path(file_path) if isinstance(file_path, str) else file_path
        ext = path.suffix.lower()
        return cls._parsers.get(ext)

    @classmethod
    def list_supported_extensions(cls) -> List[str]:
        """List all supported file extensions."""
        return list(cls._parsers.keys())
