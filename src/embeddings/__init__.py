"""
Embedding generation for Medical Intelligence.
"""

import os
from src.embeddings.base import BaseEmbedding, EmbeddingResult
from src.embeddings.batch_processor import BatchEmbeddingProcessor

# Choose embedding provider based on environment
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "hf_inference")

if EMBEDDING_PROVIDER == "local":
    from src.embeddings.sentence_transformer import SentenceTransformerEmbedding
    DefaultEmbedding = SentenceTransformerEmbedding
else:
    from src.embeddings.hf_inference import HFInferenceEmbedding
    DefaultEmbedding = HFInferenceEmbedding

# Also import both for explicit use
try:
    from src.embeddings.sentence_transformer import SentenceTransformerEmbedding
except ImportError:
    SentenceTransformerEmbedding = None

from src.embeddings.hf_inference import HFInferenceEmbedding

__all__ = [
    "BaseEmbedding",
    "EmbeddingResult",
    "SentenceTransformerEmbedding",
    "HFInferenceEmbedding",
    "DefaultEmbedding",
    "BatchEmbeddingProcessor",
]
