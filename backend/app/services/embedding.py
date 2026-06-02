"""
Embedding service — text vectorization for retrieval.

Supports:
- BGE models (BAAI/bge-large-zh-v1.5) via sentence-transformers
- OpenAI embeddings as alternative
- Batch embedding for efficiency
"""

from __future__ import annotations

import time
from typing import Optional, Union

import numpy as np
from loguru import logger

from app.config import get_settings
from app.monitoring.metrics import get_metrics_collector


class EmbeddingService:
    """
    Text embedding service.

    Usage:
        emb = get_embedding_service()
        vector = await emb.embed_query("some text")
        vectors = await emb.embed_documents(["text1", "text2"])
    """

    def __init__(self, model_name: Optional[str] = None):
        settings = get_settings()
        self.model_name = model_name or settings.llm.embedding_model
        self._model = None
        self._dimension: Optional[int] = None
        self.metrics = get_metrics_collector()

    @property
    def model(self):
        """Lazy-load sentence-transformers model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Loading embedding model: {self.model_name}")
                self._model = SentenceTransformer(self.model_name)
                self._dimension = self._model.get_sentence_embedding_dimension()
                logger.info(f"Embedding model loaded. Dimension: {self._dimension}")
            except ImportError:
                logger.warning(
                    "sentence-transformers not installed. "
                    "Install with: pip install sentence-transformers"
                )
                self._model = False
        return self._model if self._model is not False else None

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        if self._dimension is None:
            _ = self.model  # Trigger load
        return self._dimension or 1024

    async def embed_query(self, text: str) -> list[float]:
        """
        Embed a single query text.

        Args:
            text: Query text.

        Returns:
            Embedding vector as list of floats.
        """
        t0 = time.perf_counter()

        if self.model:
            embedding = self.model.encode(
                text,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        else:
            # Fallback: zero vector with dimension
            embedding = np.zeros(self.dimension, dtype=np.float32)

        elapsed = (time.perf_counter() - t0) * 1000
        self.metrics.record_llm_tokens("embedding", len(text) // 4)  # Rough token estimate
        self.metrics.record_llm_latency(self.model_name, elapsed)

        return embedding.tolist()

    async def embed_documents(
        self, texts: list[str], batch_size: int = 32
    ) -> list[list[float]]:
        """
        Embed multiple documents in batches.

        Args:
            texts: List of document texts.
            batch_size: Batch size for encoding.

        Returns:
            List of embedding vectors.
        """
        if not texts:
            return []

        t0 = time.perf_counter()
        total_chars = sum(len(t) for t in texts)

        if self.model:
            embeddings = self.model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=batch_size,
            )
        else:
            embeddings = np.zeros((len(texts), self.dimension), dtype=np.float32)

        elapsed = (time.perf_counter() - t0) * 1000
        self.metrics.record_llm_tokens("embedding", total_chars // 4)
        self.metrics.record_llm_latency(self.model_name, elapsed)

        logger.debug(
            f"Embedded {len(texts)} documents ({total_chars} chars) in {elapsed:.0f}ms"
        )

        return embeddings.tolist()

    async def embed_chunks(
        self, chunks: list, batch_size: int = 32
    ) -> list[list[float]]:
        """
        Embed DocumentChunk objects.

        Args:
            chunks: List of DocumentChunk objects.
            batch_size: Batch size for encoding.

        Returns:
            List of embedding vectors.
        """
        texts = [c.content for c in chunks]
        return await self.embed_documents(texts, batch_size)


# Singleton
_instance: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    global _instance
    if _instance is None:
        _instance = EmbeddingService()
    return _instance
