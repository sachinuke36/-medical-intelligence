"""
Document ingestion pipeline for Medical Intelligence.
"""

from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.base import BaseParser, BaseChunker

__all__ = [
    "IngestionPipeline",
    "BaseParser",
    "BaseChunker",
]
