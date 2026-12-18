"""
Milvus vector store implementation.
"""

from typing import List, Optional, Dict, Any

from pymilvus import (
    connections,
    Collection,
    FieldSchema,
    CollectionSchema,
    DataType,
    utility,
)

from config.settings import get_settings
from config.logging_config import get_logger
from src.models.documents import DocumentChunk
from src.vectorstore.base import BaseVectorStore, SearchResult, SearchQuery

logger = get_logger(__name__)


class MilvusVectorStore(BaseVectorStore):
    """
    Milvus vector store for document embeddings.

    Features:
    - Automatic collection creation
    - Hybrid search support (dense + scalar filtering)
    - Metadata indexing
    - Batch operations
    - Connection pooling
    """

    # Schema field definitions
    SCHEMA_FIELDS = [
        ("chunk_id", DataType.VARCHAR, {"max_length": 64, "is_primary": True}),
        ("document_id", DataType.VARCHAR, {"max_length": 64}),
        ("content", DataType.VARCHAR, {"max_length": 65535}),
        ("embedding", DataType.FLOAT_VECTOR, {}),  # dim set dynamically
        ("chunk_index", DataType.INT32, {}),
        ("section_name", DataType.VARCHAR, {"max_length": 256}),
        ("source_name", DataType.VARCHAR, {"max_length": 64}),
        ("source_url", DataType.VARCHAR, {"max_length": 1024}),
        ("document_type", DataType.VARCHAR, {"max_length": 64}),
        ("category", DataType.VARCHAR, {"max_length": 64}),
        ("drug_names", DataType.ARRAY, {"element_type": DataType.VARCHAR, "max_capacity": 20, "max_length": 128}),
        ("page_number", DataType.INT32, {}),
    ]

    def __init__(
        self,
        collection_name: Optional[str] = None,
        embedding_dim: Optional[int] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        index_type: str = "IVF_FLAT",
        metric_type: str = "COSINE",
        nlist: int = 128,
    ):
        """
        Initialize Milvus vector store.

        Args:
            collection_name: Name of the Milvus collection
            embedding_dim: Dimension of embedding vectors
            host: Milvus host
            port: Milvus port
            index_type: Index type (IVF_FLAT, IVF_SQ8, HNSW)
            metric_type: Distance metric (COSINE, L2, IP)
            nlist: Number of cluster units for IVF indexes
        """
        settings = get_settings()

        self.collection_name = collection_name or settings.milvus_collection
        self.embedding_dim = embedding_dim or settings.embedding_dimension
        self.host = host or settings.milvus_host
        self.port = port or settings.milvus_port
        self.index_type = index_type
        self.metric_type = metric_type
        self.nlist = nlist

        self._collection: Optional[Collection] = None
        self._connected = False

    async def initialize(self) -> None:
        """Initialize connection and create collection if needed."""
        try:
            # Connect to Milvus
            connections.connect(
                alias="default",
                host=self.host,
                port=self.port,
            )
            self._connected = True

            logger.info(
                "Connected to Milvus",
                host=self.host,
                port=self.port,
            )

            # Create or get collection
            if utility.has_collection(self.collection_name):
                self._collection = Collection(self.collection_name)
                logger.info("Using existing collection", name=self.collection_name)
            else:
                await self._create_collection()

            # Load collection into memory
            self._collection.load()

        except Exception as e:
            logger.error("Failed to initialize Milvus", error=str(e))
            raise

    async def _create_collection(self) -> None:
        """Create the Milvus collection with schema and indexes."""
        fields = []

        for field_name, data_type, params in self.SCHEMA_FIELDS:
            if data_type == DataType.FLOAT_VECTOR:
                params["dim"] = self.embedding_dim

            field = FieldSchema(
                name=field_name,
                dtype=data_type,
                **params,
            )
            fields.append(field)

        schema = CollectionSchema(
            fields=fields,
            description="Medical document chunks with embeddings",
        )

        self._collection = Collection(
            name=self.collection_name,
            schema=schema,
        )

        # Create vector index
        index_params = {
            "index_type": self.index_type,
            "metric_type": self.metric_type,
            "params": {"nlist": self.nlist},
        }

        self._collection.create_index(
            field_name="embedding",
            index_params=index_params,
        )

        # Create scalar indexes for filtering
        self._collection.create_index(
            field_name="document_id",
            index_name="idx_document_id",
        )
        self._collection.create_index(
            field_name="source_name",
            index_name="idx_source_name",
        )

        logger.info(
            "Created Milvus collection",
            name=self.collection_name,
            embedding_dim=self.embedding_dim,
            index_type=self.index_type,
        )

    async def close(self) -> None:
        """Close the Milvus connection."""
        if self._connected:
            if self._collection:
                self._collection.release()
            connections.disconnect("default")
            self._connected = False
            logger.info("Disconnected from Milvus")

    async def insert(
        self,
        chunks: List[DocumentChunk],
        batch_size: int = 1000,
    ) -> int:
        """
        Insert document chunks into Milvus.

        Args:
            chunks: List of DocumentChunk with embeddings
            batch_size: Batch size for insertion

        Returns:
            Number of chunks inserted
        """
        if not chunks:
            return 0

        # Validate embeddings
        for chunk in chunks:
            if chunk.embedding is None:
                raise ValueError(f"Chunk {chunk.chunk_id} has no embedding")

        total_inserted = 0

        # Process in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            # Prepare data for insertion
            data = self._prepare_insert_data(batch)

            # Insert
            self._collection.insert(data)
            total_inserted += len(batch)

            logger.debug(
                "Inserted batch",
                batch_num=i // batch_size + 1,
                batch_size=len(batch),
            )

        # Flush to ensure data is persisted
        self._collection.flush()

        logger.info(
            "Inserted chunks into Milvus",
            total=total_inserted,
            collection=self.collection_name,
        )

        return total_inserted

    def _prepare_insert_data(
        self,
        chunks: List[DocumentChunk],
    ) -> List[List[Any]]:
        """Prepare chunk data for Milvus insertion."""
        data = [
            # chunk_id
            [chunk.chunk_id for chunk in chunks],
            # document_id
            [chunk.document_id for chunk in chunks],
            # content
            [chunk.content[:65535] for chunk in chunks],  # Truncate if needed
            # embedding
            [chunk.embedding for chunk in chunks],
            # chunk_index
            [chunk.metadata.chunk_index for chunk in chunks],
            # section_name
            [chunk.metadata.section_name or "" for chunk in chunks],
            # source_name
            [chunk.metadata.source_name.value for chunk in chunks],
            # source_url
            [chunk.metadata.source_url[:1024] for chunk in chunks],
            # document_type
            [chunk.metadata.document_type.value for chunk in chunks],
            # category
            [chunk.metadata.category.value if chunk.metadata.category else "" for chunk in chunks],
            # drug_names
            [chunk.metadata.drug_names[:20] for chunk in chunks],  # Limit to 20
            # page_number
            [chunk.metadata.page_number or 0 for chunk in chunks],
        ]

        return data

    async def search(
        self,
        query: SearchQuery,
    ) -> List[SearchResult]:
        """
        Search for similar documents.

        Args:
            query: Search query with embedding and filters

        Returns:
            List of SearchResult objects
        """
        # Build filter expression
        filter_expr = self._build_filter_expression(query)

        # Search parameters
        search_params = {
            "metric_type": self.metric_type,
            "params": {"nprobe": 16},
        }

        # Perform search
        results = self._collection.search(
            data=[query.query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=query.top_k,
            expr=filter_expr,
            output_fields=[
                "chunk_id", "document_id", "content", "chunk_index",
                "section_name", "source_name", "source_url",
                "document_type", "category", "drug_names", "page_number",
            ],
        )

        # Convert to SearchResult objects
        search_results = []

        for hits in results:
            for hit in hits:
                # Apply score threshold if specified
                if query.score_threshold and hit.score < query.score_threshold:
                    continue

                entity = hit.entity

                result = SearchResult(
                    chunk_id=entity.get("chunk_id"),
                    document_id=entity.get("document_id"),
                    content=entity.get("content"),
                    score=hit.score,
                    metadata={
                        "chunk_index": entity.get("chunk_index"),
                        "section_name": entity.get("section_name"),
                        "source_name": entity.get("source_name"),
                        "source_url": entity.get("source_url"),
                        "document_type": entity.get("document_type"),
                        "category": entity.get("category"),
                        "drug_names": entity.get("drug_names", []),
                        "page_number": entity.get("page_number"),
                    },
                )
                search_results.append(result)

        logger.debug(
            "Search completed",
            results=len(search_results),
            top_k=query.top_k,
            has_filters=query.has_filters(),
        )

        return search_results

    def _build_filter_expression(self, query: SearchQuery) -> Optional[str]:
        """Build Milvus filter expression from query."""
        conditions = []

        if query.document_ids:
            ids_str = ", ".join(f'"{id}"' for id in query.document_ids)
            conditions.append(f"document_id in [{ids_str}]")

        if query.source_names:
            names_str = ", ".join(f'"{name}"' for name in query.source_names)
            conditions.append(f"source_name in [{names_str}]")

        if query.document_types:
            types_str = ", ".join(f'"{t}"' for t in query.document_types)
            conditions.append(f"document_type in [{types_str}]")

        if query.categories:
            cats_str = ", ".join(f'"{c}"' for c in query.categories)
            conditions.append(f"category in [{cats_str}]")

        if query.drug_names:
            # Array contains any of the drug names
            drug_conditions = []
            for drug in query.drug_names:
                drug_conditions.append(f'array_contains(drug_names, "{drug}")')
            if drug_conditions:
                conditions.append(f"({' or '.join(drug_conditions)})")

        if conditions:
            return " and ".join(conditions)

        return None

    async def delete_by_document_id(self, document_id: str) -> int:
        """Delete all chunks for a document."""
        expr = f'document_id == "{document_id}"'

        # Get count before deletion
        count_before = self._collection.query(
            expr=expr,
            output_fields=["chunk_id"],
        )

        # Delete
        self._collection.delete(expr=expr)
        self._collection.flush()

        deleted = len(count_before)
        logger.info(
            "Deleted document chunks",
            document_id=document_id,
            count=deleted,
        )

        return deleted

    async def delete_by_chunk_ids(self, chunk_ids: List[str]) -> int:
        """Delete specific chunks by ID."""
        if not chunk_ids:
            return 0

        ids_str = ", ".join(f'"{id}"' for id in chunk_ids)
        expr = f"chunk_id in [{ids_str}]"

        self._collection.delete(expr=expr)
        self._collection.flush()

        logger.info("Deleted chunks", count=len(chunk_ids))
        return len(chunk_ids)

    async def get_chunk(self, chunk_id: str) -> Optional[SearchResult]:
        """Get a specific chunk by ID."""
        results = self._collection.query(
            expr=f'chunk_id == "{chunk_id}"',
            output_fields=[
                "chunk_id", "document_id", "content", "chunk_index",
                "section_name", "source_name", "source_url",
                "document_type", "category", "drug_names", "page_number",
            ],
        )

        if not results:
            return None

        entity = results[0]
        return SearchResult(
            chunk_id=entity.get("chunk_id"),
            document_id=entity.get("document_id"),
            content=entity.get("content"),
            score=1.0,  # Exact match
            metadata={
                "chunk_index": entity.get("chunk_index"),
                "section_name": entity.get("section_name"),
                "source_name": entity.get("source_name"),
                "source_url": entity.get("source_url"),
                "document_type": entity.get("document_type"),
                "category": entity.get("category"),
                "drug_names": entity.get("drug_names", []),
                "page_number": entity.get("page_number"),
            },
        )

    async def count(self) -> int:
        """Get total number of chunks."""
        return self._collection.num_entities

    async def list_documents(self) -> List[str]:
        """List all unique document IDs."""
        # Query all document IDs
        results = self._collection.query(
            expr="chunk_index >= 0",  # Match all
            output_fields=["document_id"],
        )

        # Extract unique IDs
        doc_ids = set()
        for result in results:
            doc_ids.add(result.get("document_id"))

        return list(doc_ids)

    async def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        return {
            "collection_name": self.collection_name,
            "num_entities": self._collection.num_entities,
            "index_type": self.index_type,
            "metric_type": self.metric_type,
            "embedding_dim": self.embedding_dim,
        }
