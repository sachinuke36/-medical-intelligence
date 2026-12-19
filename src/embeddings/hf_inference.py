"""
HuggingFace Inference API embedding implementation.
No local PyTorch required - uses HF API for embeddings.
"""

import os
import time
import requests
from typing import List, Optional

from config.logging_config import get_logger
from src.embeddings.base import BaseEmbedding, EmbeddingResult

logger = get_logger(__name__)


class HFInferenceEmbedding(BaseEmbedding):
    """
    Embedding generator using HuggingFace Inference API.

    No local model loading - calls HF API directly.
    Free tier available with rate limits.
    """

    API_URL = "https://api-inference.huggingface.co/pipeline/feature-extraction/"

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        api_key: Optional[str] = None,
    ):
        self._model_name = model_name
        self._api_key = api_key or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
        self._dimension = 384  # all-MiniLM-L6-v2

        if "mpnet" in model_name or "PubMed" in model_name:
            self._dimension = 768

        self._headers = {}
        if self._api_key:
            self._headers["Authorization"] = f"Bearer {self._api_key}"

        logger.info(f"Initialized HFInferenceEmbedding with model: {model_name}")

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        """Generate embeddings using HF Inference API with retry logic."""
        if not texts:
            return EmbeddingResult(
                embeddings=[],
                model_name=self._model_name,
                dimension=self._dimension,
            )

        url = f"{self.API_URL}{self._model_name}"
        max_retries = 3

        for attempt in range(max_retries):
            try:
                response = requests.post(
                    url,
                    headers=self._headers,
                    json={"inputs": texts, "options": {"wait_for_model": True}},
                    timeout=60,
                )
                response.raise_for_status()
                embeddings = response.json()

                return EmbeddingResult(
                    embeddings=embeddings,
                    model_name=self._model_name,
                    dimension=self._dimension,
                )

            except Exception as e:
                logger.error(f"HF Inference API error (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    raise

    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single query."""
        result = self.embed_texts([query])
        return result.embeddings[0] if result.embeddings else []

    def embed_documents(
        self,
        documents: List[str],
        batch_size: int = 32,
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
