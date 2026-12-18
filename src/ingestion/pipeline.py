"""
Main document ingestion pipeline.

Orchestrates the complete ingestion process:
1. Fetch documents from sources
2. Parse documents
3. Extract metadata
4. Chunk documents
5. Generate embeddings (delegated to embedding module)
6. Store in vector database (delegated to vectorstore module)
"""

import asyncio
import time
from pathlib import Path
from typing import List, Optional, Union, AsyncIterator, Type
from datetime import datetime

from config.settings import get_settings
from config.logging_config import get_logger
from config.constants import DocumentType, SourceName

from src.models.documents import (
    Document,
    DocumentChunk,
    DocumentMetadata,
    ProcessedDocument,
    IngestionResult,
)
from src.ingestion.base import BaseParser, BaseChunker
from src.ingestion.parsers import (
    PDFParser,
    HTMLParser,
    JSONParser,
    XMLParser,
    MarkdownParser,
)
from src.ingestion.parsers.json_parser import OpenFDALabelParser
from src.ingestion.parsers.xml_parser import SPLParser
from src.ingestion.chunkers import (
    RecursiveChunker,
    SemanticChunker,
    DrugLabelSectionChunker,
)
from src.ingestion.processors.drug_normalizer import DrugNameNormalizer
from src.ingestion.processors.metadata_extractor import MetadataExtractor

logger = get_logger(__name__)


class IngestionPipeline:
    """
    Main ingestion pipeline for processing medical documents.

    Supports:
    - Multiple file formats (PDF, HTML, JSON, XML, Markdown)
    - Multiple data sources (DailyMed, OpenFDA, local files)
    - Configurable chunking strategies
    - Drug name normalization
    - Metadata extraction
    """

    # Map file extensions to parsers
    PARSER_MAP: dict[str, Type[BaseParser]] = {
        ".pdf": PDFParser,
        ".html": HTMLParser,
        ".htm": HTMLParser,
        ".json": JSONParser,
        ".xml": XMLParser,
        ".md": MarkdownParser,
        ".markdown": MarkdownParser,
    }

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        chunker_type: str = "recursive",
        normalize_drug_names: bool = True,
        extract_metadata: bool = True,
    ):
        """
        Initialize ingestion pipeline.

        Args:
            chunk_size: Size of document chunks
            chunk_overlap: Overlap between chunks
            chunker_type: Type of chunker ("recursive", "semantic", "section")
            normalize_drug_names: Whether to normalize drug names
            extract_metadata: Whether to extract additional metadata
        """
        settings = get_settings()

        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        # Initialize chunker
        self.chunker = self._create_chunker(chunker_type)

        # Initialize processors
        self.drug_normalizer = DrugNameNormalizer(use_api=False) if normalize_drug_names else None
        self.metadata_extractor = MetadataExtractor() if extract_metadata else None

        # Initialize parsers (lazy loading)
        self._parsers: dict[str, BaseParser] = {}

        logger.info(
            "Initialized ingestion pipeline",
            chunker_type=chunker_type,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

    def _create_chunker(self, chunker_type: str) -> BaseChunker:
        """Create chunker instance based on type."""
        if chunker_type == "recursive":
            return RecursiveChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        elif chunker_type == "semantic":
            return SemanticChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        elif chunker_type == "section":
            return DrugLabelSectionChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        else:
            raise ValueError(f"Unknown chunker type: {chunker_type}")

    def _get_parser(self, file_extension: str) -> BaseParser:
        """Get or create parser for file extension."""
        ext = file_extension.lower()
        if ext not in self._parsers:
            parser_class = self.PARSER_MAP.get(ext)
            if not parser_class:
                raise ValueError(f"No parser for extension: {ext}")
            self._parsers[ext] = parser_class()
        return self._parsers[ext]

    async def process_file(
        self,
        file_path: Union[str, Path],
        metadata: Optional[DocumentMetadata] = None,
    ) -> ProcessedDocument:
        """
        Process a single file.

        Args:
            file_path: Path to the file
            metadata: Optional pre-populated metadata

        Returns:
            ProcessedDocument with chunks
        """
        start_time = time.time()
        path = Path(file_path)

        # Create metadata if not provided
        if metadata is None:
            metadata = DocumentMetadata(
                source_name=SourceName.CUSTOM,
                source_url=f"file://{path.absolute()}",
                document_type=DocumentType.DRUG_LABEL,
                file_path=str(path),
                file_type=path.suffix.lower().lstrip("."),
            )

        # Get parser
        parser = self._get_parser(path.suffix)

        # Parse document
        document = await parser.parse_file(path, metadata)

        # Process document
        processed = await self._process_document(document)

        processing_time = (time.time() - start_time) * 1000

        return ProcessedDocument(
            document=document,
            chunks=processed,
            processing_time_ms=processing_time,
        )

    async def process_content(
        self,
        content: Union[str, bytes],
        metadata: DocumentMetadata,
        content_type: str = "text",
    ) -> ProcessedDocument:
        """
        Process raw content.

        Args:
            content: Raw content (string or bytes)
            metadata: Document metadata
            content_type: Content type (text, html, json, xml, pdf)

        Returns:
            ProcessedDocument with chunks
        """
        start_time = time.time()

        # Map content type to extension
        ext_map = {
            "text": ".md",
            "html": ".html",
            "json": ".json",
            "xml": ".xml",
            "pdf": ".pdf",
            "markdown": ".md",
        }
        ext = ext_map.get(content_type.lower(), ".md")

        # Get parser
        parser = self._get_parser(ext)

        # Parse content
        document = await parser.parse(content, metadata)

        # Process document
        chunks = await self._process_document(document)

        processing_time = (time.time() - start_time) * 1000

        return ProcessedDocument(
            document=document,
            chunks=chunks,
            processing_time_ms=processing_time,
        )

    async def process_documents(
        self,
        documents: List[Document],
    ) -> List[ProcessedDocument]:
        """
        Process multiple documents.

        Args:
            documents: List of Document objects

        Returns:
            List of ProcessedDocument objects
        """
        results = []

        for document in documents:
            start_time = time.time()

            try:
                chunks = await self._process_document(document)
                processing_time = (time.time() - start_time) * 1000

                results.append(ProcessedDocument(
                    document=document,
                    chunks=chunks,
                    processing_time_ms=processing_time,
                ))
            except Exception as e:
                logger.error(
                    "Failed to process document",
                    document_id=document.document_id,
                    error=str(e),
                )

        return results

    async def _process_document(self, document: Document) -> List[DocumentChunk]:
        """Process a single document into chunks."""
        # Extract additional metadata if enabled
        if self.metadata_extractor:
            extracted = self.metadata_extractor.extract_all(document.content)

            # Add extracted drug names
            if extracted.get("drug_names"):
                existing_names = set(document.metadata.drug_names)
                existing_names.update(extracted["drug_names"])
                document.metadata.drug_names = list(existing_names)

            # Add extracted NDC codes
            if extracted.get("ndc_codes"):
                existing_ndcs = set(document.metadata.ndc_codes)
                existing_ndcs.update(extracted["ndc_codes"])
                document.metadata.ndc_codes = list(existing_ndcs)

            # Detect primary category if not set
            if not document.metadata.category and extracted.get("categories"):
                document.metadata.category = extracted["categories"][0]

        # Normalize drug names if enabled
        if self.drug_normalizer and document.metadata.drug_names:
            normalized = []
            for name in document.metadata.drug_names:
                result = self.drug_normalizer.normalize(name)
                normalized.append(result.normalized_name)

                # Add RxNorm ID if found
                if result.rxnorm_id:
                    if result.rxnorm_id not in document.metadata.rxnorm_ids:
                        document.metadata.rxnorm_ids.append(result.rxnorm_id)

            document.metadata.drug_names = list(set(normalized))

        # Chunk document
        chunks = self.chunker.chunk(document)

        logger.debug(
            "Processed document",
            document_id=document.document_id,
            num_chunks=len(chunks),
            drug_names=document.metadata.drug_names,
        )

        return chunks

    async def ingest_directory(
        self,
        directory: Union[str, Path],
        recursive: bool = True,
        file_patterns: Optional[List[str]] = None,
    ) -> IngestionResult:
        """
        Ingest all documents from a directory.

        Args:
            directory: Directory path
            recursive: Whether to search recursively
            file_patterns: List of glob patterns to match

        Returns:
            IngestionResult with statistics
        """
        start_time = time.time()
        dir_path = Path(directory)

        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        # Default patterns
        patterns = file_patterns or ["*.pdf", "*.html", "*.json", "*.xml", "*.md"]

        # Find all matching files
        files = []
        for pattern in patterns:
            if recursive:
                files.extend(dir_path.rglob(pattern))
            else:
                files.extend(dir_path.glob(pattern))

        # Process files
        total_documents = len(files)
        successful_documents = 0
        failed_documents = 0
        total_chunks = 0
        errors = []

        for file_path in files:
            try:
                processed = await self.process_file(file_path)
                successful_documents += 1
                total_chunks += len(processed.chunks)

                logger.info(
                    "Ingested file",
                    file=str(file_path),
                    chunks=len(processed.chunks),
                )

            except Exception as e:
                failed_documents += 1
                errors.append({
                    "file": str(file_path),
                    "error": str(e),
                })
                logger.error(
                    "Failed to ingest file",
                    file=str(file_path),
                    error=str(e),
                )

        processing_time = time.time() - start_time

        result = IngestionResult(
            total_documents=total_documents,
            successful_documents=successful_documents,
            failed_documents=failed_documents,
            total_chunks=total_chunks,
            errors=errors,
            processing_time_seconds=processing_time,
        )

        logger.info(
            "Directory ingestion complete",
            directory=str(directory),
            total=total_documents,
            successful=successful_documents,
            failed=failed_documents,
            chunks=total_chunks,
            time_seconds=processing_time,
        )

        return result

    async def ingest_from_openfda(
        self,
        drug_names: List[str],
        max_per_drug: int = 1,
    ) -> AsyncIterator[ProcessedDocument]:
        """
        Ingest drug labels from OpenFDA.

        Args:
            drug_names: List of drug names to fetch
            max_per_drug: Maximum labels per drug

        Yields:
            ProcessedDocument for each drug
        """
        from src.ingestion.sources.openfda import OpenFDASource

        source = OpenFDASource()

        async for document in source.fetch_drug_labels(drug_names):
            try:
                chunks = await self._process_document(document)

                yield ProcessedDocument(
                    document=document,
                    chunks=chunks,
                    processing_time_ms=0,
                )

            except Exception as e:
                logger.error(
                    "Failed to process OpenFDA document",
                    drug_names=document.metadata.drug_names,
                    error=str(e),
                )

    async def ingest_from_dailymed(
        self,
        drug_names: List[str],
        max_per_drug: int = 1,
    ) -> AsyncIterator[ProcessedDocument]:
        """
        Ingest drug labels from DailyMed.

        Args:
            drug_names: List of drug names to fetch
            max_per_drug: Maximum labels per drug

        Yields:
            ProcessedDocument for each drug
        """
        from src.ingestion.sources.dailymed import DailyMedSource

        source = DailyMedSource()

        async for document in source.fetch_drug_labels(drug_names, max_per_drug):
            try:
                chunks = await self._process_document(document)

                yield ProcessedDocument(
                    document=document,
                    chunks=chunks,
                    processing_time_ms=0,
                )

            except Exception as e:
                logger.error(
                    "Failed to process DailyMed document",
                    drug_names=document.metadata.drug_names,
                    error=str(e),
                )


async def run_ingestion_example():
    """Example usage of the ingestion pipeline."""
    pipeline = IngestionPipeline(
        chunk_size=512,
        chunk_overlap=50,
        chunker_type="section",
    )

    # Example: Ingest from OpenFDA
    drug_names = ["aspirin", "ibuprofen", "acetaminophen"]

    print("Ingesting drug labels from OpenFDA...")

    async for processed in pipeline.ingest_from_openfda(drug_names):
        print(f"\nProcessed: {processed.document.metadata.drug_names}")
        print(f"  Chunks: {len(processed.chunks)}")
        print(f"  Source: {processed.document.metadata.source_url}")

        # Show first chunk
        if processed.chunks:
            first_chunk = processed.chunks[0]
            print(f"  First chunk preview: {first_chunk.content[:200]}...")


if __name__ == "__main__":
    asyncio.run(run_ingestion_example())
