"""
Embedding generation for Medical Intelligence.
"""

import os
from dotenv import load_dotenv

# Load .env file for local development
load_dotenv()

from src.embeddings.base import BaseEmbedding, EmbeddingResult
from src.embeddings.batch_processor import BatchEmbeddingProcessor

# Choose embedding provider based on environment
# Default to hf_inference (384 dimensions, matches existing Pinecone index)
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "hf_inference")

if EMBEDDING_PROVIDER == "local":
    from src.embeddings.sentence_transformer import SentenceTransformerEmbedding
    DefaultEmbedding = SentenceTransformerEmbedding
elif EMBEDDING_PROVIDER == "hf_inference":
    from src.embeddings.hf_inference import HFInferenceEmbedding
    DefaultEmbedding = HFInferenceEmbedding
else:
    # Default: Use Pinecone Inference API (most reliable for cloud)
    from src.embeddings.pinecone_inference import PineconeInferenceEmbedding
    DefaultEmbedding = PineconeInferenceEmbedding

# Also import for explicit use
try:
    from src.embeddings.sentence_transformer import SentenceTransformerEmbedding
except ImportError:
    SentenceTransformerEmbedding = None

from src.embeddings.hf_inference import HFInferenceEmbedding
from src.embeddings.pinecone_inference import PineconeInferenceEmbedding

__all__ = [
    "BaseEmbedding",
    "EmbeddingResult",
    "SentenceTransformerEmbedding",
    "HFInferenceEmbedding",
    "PineconeInferenceEmbedding",
    "DefaultEmbedding",
    "BatchEmbeddingProcessor",
]
