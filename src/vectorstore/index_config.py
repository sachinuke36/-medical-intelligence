"""
Milvus index configuration and optimization.
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum


class IndexType(str, Enum):
    """Milvus index types."""

    # Flat indexes (brute force, highest accuracy)
    FLAT = "FLAT"

    # IVF indexes (inverted file, good balance)
    IVF_FLAT = "IVF_FLAT"
    IVF_SQ8 = "IVF_SQ8"
    IVF_PQ = "IVF_PQ"

    # Graph-based indexes (best for high-dimensional)
    HNSW = "HNSW"

    # GPU indexes
    GPU_IVF_FLAT = "GPU_IVF_FLAT"
    GPU_IVF_PQ = "GPU_IVF_PQ"

    # Disk-based
    DISKANN = "DISKANN"


class MetricType(str, Enum):
    """Distance/similarity metrics."""

    # Cosine similarity (normalized)
    COSINE = "COSINE"

    # Euclidean distance (L2)
    L2 = "L2"

    # Inner product
    IP = "IP"


@dataclass
class IndexConfig:
    """Configuration for a Milvus index."""

    index_type: IndexType
    metric_type: MetricType
    params: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to Milvus index params dict."""
        return {
            "index_type": self.index_type.value,
            "metric_type": self.metric_type.value,
            "params": self.params,
        }


# Predefined index configurations for different use cases

class IndexConfigs:
    """Predefined index configurations."""

    @staticmethod
    def high_accuracy(metric: MetricType = MetricType.COSINE) -> IndexConfig:
        """
        High accuracy index (slower, more memory).

        Best for small datasets or when accuracy is critical.
        """
        return IndexConfig(
            index_type=IndexType.FLAT,
            metric_type=metric,
            params={},
        )

    @staticmethod
    def balanced(
        nlist: int = 128,
        metric: MetricType = MetricType.COSINE,
    ) -> IndexConfig:
        """
        Balanced index (good accuracy, reasonable speed).

        Best for most use cases with medium-sized datasets.
        """
        return IndexConfig(
            index_type=IndexType.IVF_FLAT,
            metric_type=metric,
            params={"nlist": nlist},
        )

    @staticmethod
    def high_speed(
        nlist: int = 256,
        metric: MetricType = MetricType.COSINE,
    ) -> IndexConfig:
        """
        High speed index (slightly lower accuracy).

        Best for large datasets where speed is important.
        """
        return IndexConfig(
            index_type=IndexType.IVF_SQ8,
            metric_type=metric,
            params={"nlist": nlist},
        )

    @staticmethod
    def memory_efficient(
        nlist: int = 128,
        m: int = 8,
        nbits: int = 8,
        metric: MetricType = MetricType.COSINE,
    ) -> IndexConfig:
        """
        Memory efficient index with product quantization.

        Best for very large datasets with memory constraints.
        """
        return IndexConfig(
            index_type=IndexType.IVF_PQ,
            metric_type=metric,
            params={
                "nlist": nlist,
                "m": m,
                "nbits": nbits,
            },
        )

    @staticmethod
    def hnsw(
        m: int = 16,
        ef_construction: int = 200,
        metric: MetricType = MetricType.COSINE,
    ) -> IndexConfig:
        """
        HNSW graph-based index.

        Best for high-dimensional vectors with good recall requirements.

        Args:
            m: Number of bi-directional links (higher = better recall, more memory)
            ef_construction: Construction time/accuracy tradeoff
        """
        return IndexConfig(
            index_type=IndexType.HNSW,
            metric_type=metric,
            params={
                "M": m,
                "efConstruction": ef_construction,
            },
        )

    @staticmethod
    def for_dataset_size(
        num_vectors: int,
        metric: MetricType = MetricType.COSINE,
    ) -> IndexConfig:
        """
        Select index based on dataset size.

        Args:
            num_vectors: Expected number of vectors
            metric: Distance metric

        Returns:
            Appropriate IndexConfig
        """
        if num_vectors < 10_000:
            # Small dataset: use FLAT for best accuracy
            return IndexConfigs.high_accuracy(metric)

        elif num_vectors < 100_000:
            # Medium dataset: IVF_FLAT
            nlist = max(64, min(num_vectors // 100, 256))
            return IndexConfigs.balanced(nlist, metric)

        elif num_vectors < 1_000_000:
            # Large dataset: IVF_SQ8
            nlist = max(128, min(num_vectors // 100, 512))
            return IndexConfigs.high_speed(nlist, metric)

        else:
            # Very large: HNSW or IVF_PQ
            return IndexConfigs.hnsw(metric=metric)


@dataclass
class SearchConfig:
    """Configuration for search operations."""

    # Number of clusters to probe (IVF indexes)
    nprobe: int = 16

    # ef parameter for HNSW search
    ef: int = 64

    # Radius for range search
    radius: Optional[float] = None

    # Range filter
    range_filter: Optional[float] = None

    def to_params(self, index_type: IndexType) -> Dict[str, Any]:
        """
        Convert to Milvus search params.

        Args:
            index_type: The index type being searched

        Returns:
            Search params dict
        """
        if index_type in [IndexType.IVF_FLAT, IndexType.IVF_SQ8, IndexType.IVF_PQ]:
            return {"nprobe": self.nprobe}

        elif index_type == IndexType.HNSW:
            return {"ef": self.ef}

        elif index_type == IndexType.FLAT:
            return {}

        else:
            return {"nprobe": self.nprobe}


class SearchConfigs:
    """Predefined search configurations."""

    @staticmethod
    def high_recall() -> SearchConfig:
        """High recall search (slower, more accurate)."""
        return SearchConfig(nprobe=64, ef=256)

    @staticmethod
    def balanced() -> SearchConfig:
        """Balanced search configuration."""
        return SearchConfig(nprobe=16, ef=64)

    @staticmethod
    def fast() -> SearchConfig:
        """Fast search (may miss some results)."""
        return SearchConfig(nprobe=8, ef=32)
