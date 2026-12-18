"""
Batch embedding processor for efficient document embedding.
"""

import asyncio
from typing import List, Optional, AsyncIterator
from concurrent.futures import ThreadPoolExecutor
import time

from config.logging_config import get_logger
from src.models.documents import DocumentChunk, ProcessedDocument
from src.embeddings.base import BaseEmbedding

logger = get_logger(__name__)


class BatchEmbeddingProcessor:
    """
    Efficient batch processor for generating document embeddings.

    Features:
    - Configurable batch sizes
    - Async processing
    - Progress tracking
    - Memory-efficient streaming
    - Retry logic
    """

    def __init__(
        self,
        embedding_model: BaseEmbedding,
        batch_size: int = 32,
        max_workers: int = 4,
        max_retries: int = 3,
    ):
        """
        Initialize batch processor.

        Args:
            embedding_model: Embedding model to use
            batch_size: Number of texts per batch
            max_workers: Max thread pool workers for async
            max_retries: Max retries on failure
        """
        self.embedding_model = embedding_model
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.max_retries = max_retries

        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    async def process_chunks(
        self,
        chunks: List[DocumentChunk],
        show_progress: bool = True,
    ) -> List[DocumentChunk]:
        """
        Generate embeddings for document chunks.

        Args:
            chunks: List of DocumentChunk objects
            show_progress: Log progress updates

        Returns:
            Chunks with embeddings attached
        """
        if not chunks:
            return []

        start_time = time.time()
        total_chunks = len(chunks)

        # Extract text content
        texts = [chunk.content for chunk in chunks]

        # Process in batches
        all_embeddings = []

        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            batch_num = i // self.batch_size + 1
            total_batches = (len(texts) + self.batch_size - 1) // self.batch_size

            # Generate embeddings with retry
            embeddings = await self._embed_batch_with_retry(batch_texts)
            all_embeddings.extend(embeddings)

            if show_progress:
                progress = min(i + self.batch_size, len(texts))
                logger.debug(
                    "Embedding progress",
                    batch=f"{batch_num}/{total_batches}",
                    chunks=f"{progress}/{total_chunks}",
                )

        # Attach embeddings to chunks
        embedded_chunks = []
        for chunk, embedding in zip(chunks, all_embeddings):
            embedded_chunk = chunk.with_embedding(embedding)
            embedded_chunks.append(embedded_chunk)

        elapsed = time.time() - start_time
        logger.info(
            "Batch embedding complete",
            total_chunks=total_chunks,
            elapsed_seconds=round(elapsed, 2),
            chunks_per_second=round(total_chunks / elapsed, 1) if elapsed > 0 else 0,
        )

        return embedded_chunks

    async def _embed_batch_with_retry(
        self,
        texts: List[str],
    ) -> List[List[float]]:
        """Embed a batch with retry logic."""
        last_error = None

        for attempt in range(self.max_retries):
            try:
                # Run embedding in thread pool
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    self._executor,
                    lambda: self.embedding_model.embed_texts(texts),
                )
                return result.embeddings

            except Exception as e:
                last_error = e
                logger.warning(
                    "Embedding batch failed, retrying",
                    attempt=attempt + 1,
                    max_retries=self.max_retries,
                    error=str(e),
                )
                await asyncio.sleep(1 * (attempt + 1))  # Backoff

        raise RuntimeError(f"Embedding failed after {self.max_retries} attempts: {last_error}")

    async def process_documents(
        self,
        documents: List[ProcessedDocument],
        show_progress: bool = True,
    ) -> List[ProcessedDocument]:
        """
        Generate embeddings for all chunks in processed documents.

        Args:
            documents: List of ProcessedDocument objects
            show_progress: Log progress updates

        Returns:
            Documents with embedded chunks
        """
        # Collect all chunks
        all_chunks = []
        chunk_doc_mapping = []  # Track which doc each chunk belongs to

        for doc_idx, doc in enumerate(documents):
            for chunk in doc.chunks:
                all_chunks.append(chunk)
                chunk_doc_mapping.append(doc_idx)

        # Embed all chunks
        embedded_chunks = await self.process_chunks(all_chunks, show_progress)

        # Reconstruct documents with embedded chunks
        result_documents = []
        chunk_idx = 0

        for doc_idx, doc in enumerate(documents):
            doc_chunks = []
            for _ in doc.chunks:
                doc_chunks.append(embedded_chunks[chunk_idx])
                chunk_idx += 1

            result_documents.append(ProcessedDocument(
                document=doc.document,
                chunks=doc_chunks,
                processing_time_ms=doc.processing_time_ms,
            ))

        return result_documents

    async def stream_embeddings(
        self,
        chunks: List[DocumentChunk],
    ) -> AsyncIterator[DocumentChunk]:
        """
        Stream embedded chunks as they're processed.

        Yields chunks with embeddings as batches complete.

        Args:
            chunks: Chunks to embed

        Yields:
            DocumentChunk with embedding attached
        """
        texts = [chunk.content for chunk in chunks]

        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            batch_chunks = chunks[i:i + self.batch_size]

            embeddings = await self._embed_batch_with_retry(batch_texts)

            for chunk, embedding in zip(batch_chunks, embeddings):
                yield chunk.with_embedding(embedding)

    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single query synchronously.

        Args:
            query: Query text

        Returns:
            Query embedding
        """
        return self.embedding_model.embed_query(query)

    async def aembed_query(self, query: str) -> List[float]:
        """
        Embed a single query asynchronously.

        Args:
            query: Query text

        Returns:
            Query embedding
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.embedding_model.embed_query(query),
        )

    def shutdown(self) -> None:
        """Shutdown the thread pool executor."""
        self._executor.shutdown(wait=True)


class EmbeddingPipeline:
    """
    Complete embedding pipeline combining ingestion and embedding.
    """

    def __init__(
        self,
        embedding_model: BaseEmbedding,
        batch_size: int = 32,
    ):
        """
        Initialize embedding pipeline.

        Args:
            embedding_model: Embedding model
            batch_size: Batch size for processing
        """
        self.processor = BatchEmbeddingProcessor(
            embedding_model=embedding_model,
            batch_size=batch_size,
        )

    async def embed_and_prepare(
        self,
        chunks: List[DocumentChunk],
    ) -> List[dict]:
        """
        Embed chunks and prepare for vector store insertion.

        Args:
            chunks: Document chunks

        Returns:
            List of dicts ready for Milvus insertion
        """
        # Generate embeddings
        embedded_chunks = await self.processor.process_chunks(chunks)

        # Prepare for insertion
        records = []
        for chunk in embedded_chunks:
            record = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "content": chunk.content,
                "embedding": chunk.embedding,
                **chunk.metadata.to_milvus_dict(),
            }
            records.append(record)

        return records
