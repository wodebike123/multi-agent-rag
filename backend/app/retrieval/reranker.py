"""
BGE Reranker for cross-encoding relevance scoring.

Re-ranks retrieved candidates using BAAI/bge-reranker-large
for more precise relevance estimation than bi-encoder similarity.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from loguru import logger

from app.config import get_settings
from app.models.schemas import RetrievalResult


class BGEReranker:
    """
    Cross-encoder reranker using BGE-reranker model.

    Unlike bi-encoder (embedding) similarity, cross-encoders process
    query-document pairs jointly through attention, yielding more
    accurate relevance scores at the cost of higher compute.
    """

    def __init__(self, model_name: Optional[str] = None):
        settings = get_settings()
        self.model_name = model_name or settings.retrieval.reranker_model
        self._model = None
        self._tokenizer = None

    @property
    def model(self):
        """Lazy-load the reranker model."""
        if self._model is None:
            try:
                from FlagEmbedding import FlagReranker
                self._model = FlagReranker(
                    self.model_name,
                    use_fp16=True,
                )
                logger.info(f"Loaded reranker: {self.model_name}")
            except ImportError:
                logger.warning(
                    "FlagEmbedding not installed. "
                    "Install with: pip install FlagEmbedding"
                )
                self._model = False  # Sentinel to avoid retry
        return self._model if self._model is not False else None

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int = 20,
    ) -> list[RetrievalResult]:
        """
        Re-rank candidates using cross-encoder.

        Args:
            query: Original user query.
            candidates: Retrieved candidates to rerank.
            top_k: Number of top results to return after reranking.

        Returns:
            Re-ranked list with updated scores and rerank_score field.
        """
        if not candidates:
            return candidates

        if not self.model:
            logger.debug("Reranker not available, returning original order")
            return candidates[:top_k]

        # Prepare pairs
        pairs = [[query, c.content[:2000]] for c in candidates]

        try:
            scores = self.model.compute_score(pairs, normalize=True)

            # Handle single-result case
            if isinstance(scores, float):
                scores = [scores]

            # Attach rerank scores
            for candidate, score in zip(candidates, scores):
                candidate.rerank_score = float(score)
                # Blend original and rerank scores
                candidate.score = 0.3 * candidate.score + 0.7 * float(score)

            # Sort by new score descending
            candidates.sort(key=lambda x: x.score, reverse=True)

            logger.debug(
                f"Reranked {len(candidates)} candidates → top {top_k} "
                f"(score range: {candidates[0].score:.3f} - {candidates[-1].score:.3f})"
            )

        except Exception as e:
            logger.warning(f"Reranking failed: {e}, returning original order")

        return candidates[:top_k]

    async def rerank_fused(
        self,
        query: str,
        fused_results: list[RetrievalResult],
        top_k: int = 20,
    ) -> list[RetrievalResult]:
        """
        Re-rank already-fused results. Same as rerank but preserves
        the fusion metadata.
        """
        return await self.rerank(query, fused_results, top_k)


# Singleton
_instance: Optional[BGEReranker] = None


def get_reranker() -> BGEReranker:
    global _instance
    if _instance is None:
        _instance = BGEReranker()
    return _instance
