"""
Milvus collection management utilities.
"""

from typing import List, Optional, Dict, Any

from pymilvus import connections, utility, Collection

from config.settings import get_settings
from config.logging_config import get_logger

logger = get_logger(__name__)


class CollectionManager:
    """
    Manager for Milvus collections.

    Provides utilities for:
    - Creating/dropping collections
    - Listing collections
    - Collection statistics
    - Index management
    - Data migration
    """

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
    ):
        """
        Initialize collection manager.

        Args:
            host: Milvus host
            port: Milvus port
        """
        settings = get_settings()
        self.host = host or settings.milvus_host
        self.port = port or settings.milvus_port
        self._connected = False

    def connect(self) -> None:
        """Connect to Milvus."""
        if not self._connected:
            connections.connect(
                alias="default",
                host=self.host,
                port=self.port,
            )
            self._connected = True
            logger.info("Connected to Milvus", host=self.host, port=self.port)

    def disconnect(self) -> None:
        """Disconnect from Milvus."""
        if self._connected:
            connections.disconnect("default")
            self._connected = False
            logger.info("Disconnected from Milvus")

    def list_collections(self) -> List[str]:
        """List all collections."""
        self.connect()
        return utility.list_collections()

    def collection_exists(self, name: str) -> bool:
        """Check if collection exists."""
        self.connect()
        return utility.has_collection(name)

    def drop_collection(self, name: str) -> bool:
        """
        Drop a collection.

        Args:
            name: Collection name

        Returns:
            True if dropped, False if didn't exist
        """
        self.connect()

        if not utility.has_collection(name):
            logger.info("Collection does not exist", name=name)
            return False

        utility.drop_collection(name)
        logger.info("Dropped collection", name=name)
        return True

    def get_collection_info(self, name: str) -> Optional[Dict[str, Any]]:
        """
        Get collection information.

        Args:
            name: Collection name

        Returns:
            Collection info dict or None if not found
        """
        self.connect()

        if not utility.has_collection(name):
            return None

        collection = Collection(name)

        # Get schema info
        schema = collection.schema

        fields = []
        for field in schema.fields:
            field_info = {
                "name": field.name,
                "dtype": str(field.dtype),
                "is_primary": field.is_primary,
            }
            if hasattr(field, "dim"):
                field_info["dim"] = field.dim
            if hasattr(field, "max_length"):
                field_info["max_length"] = field.max_length
            fields.append(field_info)

        # Get index info
        indexes = []
        for index in collection.indexes:
            indexes.append({
                "field_name": index.field_name,
                "index_type": index.params.get("index_type"),
                "metric_type": index.params.get("metric_type"),
            })

        return {
            "name": name,
            "description": schema.description,
            "num_entities": collection.num_entities,
            "fields": fields,
            "indexes": indexes,
        }

    def get_all_collections_info(self) -> List[Dict[str, Any]]:
        """Get info for all collections."""
        collections = self.list_collections()
        return [
            self.get_collection_info(name)
            for name in collections
        ]

    def compact_collection(self, name: str) -> None:
        """
        Compact a collection to optimize storage.

        Args:
            name: Collection name
        """
        self.connect()

        if not utility.has_collection(name):
            raise ValueError(f"Collection {name} does not exist")

        collection = Collection(name)
        collection.compact()
        logger.info("Compacted collection", name=name)

    def flush_collection(self, name: str) -> None:
        """
        Flush a collection to persist data.

        Args:
            name: Collection name
        """
        self.connect()

        if not utility.has_collection(name):
            raise ValueError(f"Collection {name} does not exist")

        collection = Collection(name)
        collection.flush()
        logger.info("Flushed collection", name=name)

    def load_collection(self, name: str) -> None:
        """
        Load a collection into memory.

        Args:
            name: Collection name
        """
        self.connect()

        if not utility.has_collection(name):
            raise ValueError(f"Collection {name} does not exist")

        collection = Collection(name)
        collection.load()
        logger.info("Loaded collection", name=name)

    def release_collection(self, name: str) -> None:
        """
        Release a collection from memory.

        Args:
            name: Collection name
        """
        self.connect()

        if not utility.has_collection(name):
            raise ValueError(f"Collection {name} does not exist")

        collection = Collection(name)
        collection.release()
        logger.info("Released collection", name=name)

    def create_index(
        self,
        collection_name: str,
        field_name: str,
        index_type: str = "IVF_FLAT",
        metric_type: str = "COSINE",
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Create an index on a collection field.

        Args:
            collection_name: Collection name
            field_name: Field to index
            index_type: Index type
            metric_type: Distance metric
            params: Additional index parameters
        """
        self.connect()

        if not utility.has_collection(collection_name):
            raise ValueError(f"Collection {collection_name} does not exist")

        collection = Collection(collection_name)

        index_params = {
            "index_type": index_type,
            "metric_type": metric_type,
            "params": params or {"nlist": 128},
        }

        collection.create_index(
            field_name=field_name,
            index_params=index_params,
        )

        logger.info(
            "Created index",
            collection=collection_name,
            field=field_name,
            index_type=index_type,
        )

    def drop_index(self, collection_name: str, field_name: str) -> None:
        """
        Drop an index from a collection field.

        Args:
            collection_name: Collection name
            field_name: Field name
        """
        self.connect()

        if not utility.has_collection(collection_name):
            raise ValueError(f"Collection {collection_name} does not exist")

        collection = Collection(collection_name)
        collection.drop_index(field_name=field_name)

        logger.info(
            "Dropped index",
            collection=collection_name,
            field=field_name,
        )

    def rename_collection(self, old_name: str, new_name: str) -> None:
        """
        Rename a collection.

        Args:
            old_name: Current collection name
            new_name: New collection name
        """
        self.connect()

        if not utility.has_collection(old_name):
            raise ValueError(f"Collection {old_name} does not exist")

        if utility.has_collection(new_name):
            raise ValueError(f"Collection {new_name} already exists")

        utility.rename_collection(old_name, new_name)
        logger.info("Renamed collection", old_name=old_name, new_name=new_name)

    def get_loading_progress(self, name: str) -> Dict[str, int]:
        """
        Get collection loading progress.

        Args:
            name: Collection name

        Returns:
            Dict with loading progress info
        """
        self.connect()
        progress = utility.loading_progress(name)
        return {"progress": progress}


class MilvusHealthCheck:
    """Health check utilities for Milvus."""

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
    ):
        settings = get_settings()
        self.host = host or settings.milvus_host
        self.port = port or settings.milvus_port

    def check_connection(self) -> bool:
        """Check if Milvus is reachable."""
        try:
            connections.connect(
                alias="health_check",
                host=self.host,
                port=self.port,
            )
            connections.disconnect("health_check")
            return True
        except Exception as e:
            logger.warning("Milvus health check failed", error=str(e))
            return False

    def get_server_version(self) -> Optional[str]:
        """Get Milvus server version."""
        try:
            connections.connect(
                alias="version_check",
                host=self.host,
                port=self.port,
            )
            version = utility.get_server_version()
            connections.disconnect("version_check")
            return version
        except Exception:
            return None

    def full_health_check(self) -> Dict[str, Any]:
        """
        Perform full health check.

        Returns:
            Dict with health status information
        """
        result = {
            "status": "unknown",
            "connected": False,
            "version": None,
            "collections": [],
            "error": None,
        }

        try:
            # Check connection
            result["connected"] = self.check_connection()

            if result["connected"]:
                result["version"] = self.get_server_version()

                # Get collections
                manager = CollectionManager(self.host, self.port)
                result["collections"] = manager.list_collections()

                result["status"] = "healthy"
            else:
                result["status"] = "unhealthy"
                result["error"] = "Cannot connect to Milvus"

        except Exception as e:
            result["status"] = "error"
            result["error"] = str(e)

        return result
