"""
Pinecone Inference API embedding implementation.
Uses Pinecone's built-in embedding service.
"""

import os
from typing import List, Optional
from pinecone import Pinecone

from config.logging_config import get_logger
from src.embeddings.base import BaseEmbedding, EmbeddingResult

logger = get_logger(__name__)


class PineconeInferenceEmbedding(BaseEmbedding):
    """
    Embedding generator using Pinecone Inference API.
    Uses Pinecone's multilingual-e5-large model.
    """

    def __init__(
        self,
        model_name: str = "multilingual-e5-large",
        api_key: Optional[str] = None,
    ):
        self._model_name = model_name
        self._api_key = api_key or os.getenv("PINECONE_API_KEY")
        self._dimension = 1024  # multilingual-e5-large dimension

        if not self._api_key:
            raise ValueError("PINECONE_API_KEY is required")

        self._pc = Pinecone(api_key=self._api_key)
        logger.info(f"Initialized PineconeInferenceEmbedding with model: {model_name}")

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        """Generate embeddings using Pinecone Inference API."""
        if not texts:
            return EmbeddingResult(
                embeddings=[],
                model_name=self._model_name,
                dimension=self._dimension,
            )

        try:
            response = self._pc.inference.embed(
                model=self._model_name,
                inputs=texts,
                parameters={"input_type": "passage"}
            )

            embeddings = [item.values for item in response.data]

            return EmbeddingResult(
                embeddings=embeddings,
                model_name=self._model_name,
                dimension=self._dimension,
            )

        except Exception as e:
            logger.error(f"Pinecone Inference API error: {e}")
            raise

    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single query."""
        try:
            response = self._pc.inference.embed(
                model=self._model_name,
                inputs=[query],
                parameters={"input_type": "query"}
            )
            return response.data[0].values if response.data else []
        except Exception as e:
            logger.error(f"Pinecone Inference API error: {e}")
            raise

    def embed_documents(
        self,
        documents: List[str],
        batch_size: int = 96,
        show_progress: bool = True,
    ) -> EmbeddingResult:
        """Embed documents in batches."""
        all_embeddings = []

        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            result = self.embed_texts(batch)
            all_embeddings.extend(result.embeddings)

        return EmbeddingResult(
            embeddings=all_embeddings,
            model_name=self._model_name,
            dimension=self._dimension,
        )
