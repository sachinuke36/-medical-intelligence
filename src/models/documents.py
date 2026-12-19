"""
Document and chunk models for the ingestion pipeline.
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from config.constants import DocumentType, SourceName, DocumentCategory


class DocumentMetadata(BaseModel):
    """Metadata for a source document."""

    document_id: str = Field(default_factory=lambda: str(uuid4()))
    source_name: SourceName
    source_url: str
    document_type: DocumentType
    category: Optional[DocumentCategory] = None
    drug_names: List[str] = Field(default_factory=list)
    rxnorm_ids: List[str] = Field(default_factory=list)
    ndc_codes: List[str] = Field(default_factory=list)
    version: Optional[str] = None
    publication_date: Optional[datetime] = None
    ingestion_timestamp: datetime = Field(default_factory=datetime.utcnow)
    file_path: Optional[str] = None
    file_type: Optional[str] = None  # pdf, html, json, xml, md
    total_pages: Optional[int] = None
    extra: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("drug_names", mode="before")
    @classmethod
    def normalize_drug_names(cls, v: List[str]) -> List[str]:
        """Normalize drug names to lowercase for consistency."""
        if v is None:
            return []
        return [name.lower().strip() for name in v if name]

    def to_filter_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for Milvus filtering."""
        return {
            "document_id": self.document_id,
            "source_name": self.source_name.value,
            "document_type": self.document_type.value,
            "category": self.category.value if self.category else None,
            "drug_names": self.drug_names,
        }


class ChunkMetadata(BaseModel):
    """Metadata for a document chunk."""

    chunk_id: str = Field(default_factory=lambda: str(uuid4()))
    document_id: str
    chunk_index: int
    total_chunks: Optional[int] = None
    section_name: Optional[str] = None
    section_number: Optional[str] = None
    page_number: Optional[int] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None

    # Inherited from document
    source_name: SourceName
    source_url: str
    document_type: DocumentType
    category: Optional[DocumentCategory] = None
    drug_names: List[str] = Field(default_factory=list)

    # Processing metadata
    token_count: Optional[int] = None
    embedding_model: Optional[str] = None

    def to_milvus_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for Milvus insertion."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "section_name": self.section_name or "",
            "source_name": self.source_name.value,
            "source_url": self.source_url,
            "document_type": self.document_type.value,
            "category": self.category.value if self.category else "",
            "drug_names": self.drug_names,
            "page_number": self.page_number or 0,
        }


class Document(BaseModel):
    """Raw document before processing."""

    content: str
    metadata: DocumentMetadata

    @property
    def document_id(self) -> str:
        return self.metadata.document_id


class DocumentChunk(BaseModel):
    """A chunk of a document with its metadata."""

    content: str
    metadata: ChunkMetadata
    embedding: Optional[List[float]] = None

    @property
    def chunk_id(self) -> str:
        return self.metadata.chunk_id

    @property
    def document_id(self) -> str:
        return self.metadata.document_id

    def with_embedding(self, embedding: List[float]) -> "DocumentChunk":
        """Return a new chunk with the embedding set."""
        return DocumentChunk(
            content=self.content,
            metadata=self.metadata,
            embedding=embedding,
        )


class ProcessedDocument(BaseModel):
    """A document that has been processed into chunks."""

    document: Document
    chunks: List[DocumentChunk]
    processing_time_ms: float

    @property
    def document_id(self) -> str:
        return self.document.document_id

    @property
    def num_chunks(self) -> int:
        return len(self.chunks)


class IngestionResult(BaseModel):
    """Result of ingesting documents."""

    total_documents: int
    successful_documents: int
    failed_documents: int
    total_chunks: int
    errors: List[Dict[str, str]] = Field(default_factory=list)
    processing_time_seconds: float

    @property
    def success_rate(self) -> float:
        if self.total_documents == 0:
            return 0.0
        return self.successful_documents / self.total_documents


class RetrievedChunk(BaseModel):
    """A chunk retrieved from the vector store with relevance score."""

    chunk: DocumentChunk
    relevance_score: float
    retrieval_method: str = "dense"  # dense, sparse, hybrid

    @property
    def content(self) -> str:
        return self.chunk.content

    @property
    def metadata(self) -> ChunkMetadata:
        return self.chunk.metadata
