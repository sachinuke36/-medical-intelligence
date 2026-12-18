"""
Document processors for metadata extraction and normalization.
"""

from src.ingestion.processors.drug_normalizer import DrugNameNormalizer
from src.ingestion.processors.metadata_extractor import MetadataExtractor

__all__ = [
    "DrugNameNormalizer",
    "MetadataExtractor",
]
