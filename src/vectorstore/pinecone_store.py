"""
Pinecone vector store implementation.

Cloud-hosted vector database - no Docker required.
"""

from typing import List, Optional, Dict, Any
import asyncio

from config.logging_config import get_logger
from config.settings import get_settings
from src.models.documents import DocumentChunk
from src.vectorstore.base import BaseVectorStore, SearchResult, SearchQuery

logger = get_logger(__name__)


class PineconeVectorStore(BaseVectorStore):
    """
    Pinecone vector store implementation.

    Features:
    - Cloud-hosted, no local setup required
    - Automatic scaling
    - Metadata filtering
    - Fast similarity search

    Usage:
        store = PineconeVectorStore()
        await store.initialize()
        await store.insert(chunks)
        results = await store.search(query)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        index_name: Optional[str] = None,
        environment: Optional[str] = None,
        namespace: str = "medical-docs",
    ):
        """
        Initialize Pinecone vector store.

        Args:
            api_key: Pinecone API key (uses settings if not provided)
            index_name: Index name (uses settings if not provided)
            environment: Pinecone environment (uses settings if not provided)
            namespace: Namespace for vectors
        """
        settings = get_settings()

        self.api_key = api_key or settings.pinecone_api_key
        self.index_name = index_name or settings.pinecone_index_name
        self.environment = environment or settings.pinecone_environment
        self.namespace = namespace
        self.dimension = settings.embedding_dimension

        if not self.api_key:
            raise ValueError(
                "Pinecone API key not provided. Set PINECONE_API_KEY environment variable."
            )

        self._pc = None
        self._index = None
        self._initialized = False

    async def initialize(self) -> None:
        """Initialize Pinecone connection and create index if needed."""
        if self._initialized:
            return

        try:
            from pinecone import Pinecone, ServerlessSpec

            # Initialize Pinecone client
            self._pc = Pinecone(api_key=self.api_key)

            # Check if index exists
            existing_indexes = [idx.name for idx in self._pc.list_indexes()]

            if self.index_name not in existing_indexes:
                logger.info(f"Creating Pinecone index: {self.index_name}")
                self._pc.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region=self.environment,
                    ),
                )
                # Wait for index to be ready
                await asyncio.sleep(2)

            # Connect to index
            self._index = self._pc.Index(self.index_name)
            self._initialized = True

            logger.info(
                "Initialized PineconeVectorStore",
                index=self.index_name,
                namespace=self.namespace,
            )

        except ImportError:
            raise ImportError(
                "pinecone-client not installed. Run: pip install pinecone-client"
            )
        except Exception as e:
            logger.error(f"Failed to initialize Pinecone: {e}")
            raise

    async def close(self) -> None:
        """Close Pinecone connection."""
        self._initialized = False
        self._index = None
        self._pc = None
        logger.info("Closed PineconeVectorStore connection")

    async def insert(self, chunks: List[DocumentChunk]) -> int:
        """
        Insert document chunks into Pinecone.

        Args:
            chunks: List of DocumentChunk with embeddings

        Returns:
            Number of chunks inserted
        """
        if not self._initialized:
            await self.initialize()

        if not chunks:
            return 0

        # Prepare vectors for upsert
        vectors = []
        for chunk in chunks:
            if chunk.embedding is None:
                logger.warning(f"Skipping chunk {chunk.chunk_id} - no embedding")
                continue

            # Prepare metadata (Pinecone has metadata size limits)
            metadata = {
                "document_id": chunk.document_id,
                "content": chunk.content[:1000],  # Limit content size
                "chunk_index": chunk.metadata.chunk_index,
                "source_name": chunk.metadata.source_name.value if chunk.metadata.source_name else None,
                "source_url": chunk.metadata.source_url,
                "section_name": chunk.metadata.section_name,
                "drug_names": chunk.metadata.drug_names or [],
                "document_type": chunk.metadata.document_type.value if chunk.metadata.document_type else None,
                "category": chunk.metadata.category.value if chunk.metadata.category else None,
            }
            # Remove None values
            metadata = {k: v for k, v in metadata.items() if v is not None}

            vectors.append({
                "id": chunk.chunk_id,
                "values": chunk.embedding,
                "metadata": metadata,
            })

        # Upsert in batches (Pinecone limit is 100 vectors per request)
        batch_size = 100
        total_inserted = 0

        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self._index.upsert(vectors=batch, namespace=self.namespace)
            total_inserted += len(batch)

        logger.info(f"Inserted {total_inserted} chunks into Pinecone")
        return total_inserted

    async def search(self, query: SearchQuery) -> List[SearchResult]:
        """
        Search for similar documents.

        Args:
            query: Search query parameters

        Returns:
            List of SearchResult objects
        """
        if not self._initialized:
            await self.initialize()

        # Build metadata filter
        filter_dict = {}

        if query.document_ids:
            filter_dict["document_id"] = {"$in": query.document_ids}

        if query.source_names:
            filter_dict["source_name"] = {"$in": query.source_names}

        if query.document_types:
            filter_dict["document_type"] = {"$in": query.document_types}

        # NOTE: Drug names filter disabled - semantic search handles drug matching better
        # Exact matching fails for "zinc" vs "zinc sulfate", etc.
        # if query.drug_names:
        #     filter_dict["drug_names"] = {"$in": [d.lower() for d in query.drug_names]}

        if query.categories:
            filter_dict["category"] = {"$in": query.categories}

        # Perform search
        results = self._index.query(
            vector=query.query_embedding,
            top_k=query.top_k,
            namespace=self.namespace,
            include_metadata=True,
            filter=filter_dict if filter_dict else None,
        )

        # Convert to SearchResult objects
        search_results = []
        for match in results.matches:
            metadata = match.metadata or {}

            # Apply score threshold
            if query.score_threshold and match.score < query.score_threshold:
                continue

            search_results.append(
                SearchResult(
                    chunk_id=match.id,
                    document_id=metadata.get("document_id", ""),
                    content=metadata.get("content", ""),
                    score=match.score,
                    metadata=metadata,
                    source_name=metadata.get("source_name"),
                    source_url=metadata.get("source_url"),
                    section_name=metadata.get("section_name"),
                    drug_names=metadata.get("drug_names", []),
                )
            )

        return search_results

    async def delete_by_document_id(self, document_id: str) -> int:
        """
        Delete all chunks for a document.

        Args:
            document_id: Document ID to delete

        Returns:
            Number of chunks deleted
        """
        if not self._initialized:
            await self.initialize()

        # Pinecone requires fetching IDs first, then deleting
        # For serverless, we can use delete with filter
        try:
            self._index.delete(
                filter={"document_id": document_id},
                namespace=self.namespace,
            )
            logger.info(f"Deleted chunks for document: {document_id}")
            return 1  # Pinecone doesn't return count
        except Exception as e:
            logger.error(f"Failed to delete document {document_id}: {e}")
            return 0

    async def delete_by_chunk_ids(self, chunk_ids: List[str]) -> int:
        """
        Delete specific chunks by ID.

        Args:
            chunk_ids: List of chunk IDs to delete

        Returns:
            Number of chunks deleted
        """
        if not self._initialized:
            await self.initialize()

        if not chunk_ids:
            return 0

        self._index.delete(ids=chunk_ids, namespace=self.namespace)
        logger.info(f"Deleted {len(chunk_ids)} chunks")
        return len(chunk_ids)

    async def get_chunk(self, chunk_id: str) -> Optional[SearchResult]:
        """
        Get a specific chunk by ID.

        Args:
            chunk_id: Chunk ID

        Returns:
            SearchResult or None if not found
        """
        if not self._initialized:
            await self.initialize()

        result = self._index.fetch(ids=[chunk_id], namespace=self.namespace)

        if chunk_id not in result.vectors:
            return None

        vector = result.vectors[chunk_id]
        metadata = vector.metadata or {}

        return SearchResult(
            chunk_id=chunk_id,
            document_id=metadata.get("document_id", ""),
            content=metadata.get("content", ""),
            score=1.0,  # Exact match
            metadata=metadata,
            source_name=metadata.get("source_name"),
            source_url=metadata.get("source_url"),
            section_name=metadata.get("section_name"),
            drug_names=metadata.get("drug_names", []),
        )

    async def count(self) -> int:
        """
        Get total number of chunks in the store.

        Returns:
            Total chunk count
        """
        if not self._initialized:
            await self.initialize()

        stats = self._index.describe_index_stats()
        namespace_stats = stats.namespaces.get(self.namespace, {})
        return namespace_stats.get("vector_count", 0)

    async def list_documents(self) -> List[str]:
        """
        List all unique document IDs in the store.

        Note: Pinecone doesn't directly support listing unique metadata values.
        This is an approximation using a sample query.

        Returns:
            List of document IDs
        """
        if not self._initialized:
            await self.initialize()

        # Pinecone doesn't have a direct way to list unique metadata values
        # We'd need to maintain a separate index or use a different approach
        logger.warning("list_documents not fully supported in Pinecone")
        return []

    async def health_check(self) -> bool:
        """
        Check if Pinecone is accessible.

        Returns:
            True if healthy
        """
        try:
            if not self._initialized:
                await self.initialize()
            stats = self._index.describe_index_stats()
            return stats is not None
        except Exception as e:
            logger.error(f"Pinecone health check failed: {e}")
            return False
