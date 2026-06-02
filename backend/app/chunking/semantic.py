"""
Semantic chunking strategy.

Uses embedding similarity between sentences to find natural topic boundaries.
Chunks are split where semantic similarity drops below a threshold.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Callable

from app.models.schemas import DocumentChunk, ChunkType


class SemanticChunker:
    """
    Splits text into chunks at semantic boundaries.

    Algorithm:
    1. Split text into sentences.
    2. Compute embeddings for each sentence.
    3. Calculate cosine similarity between consecutive sentences.
    4. Split at points where similarity drops below threshold (indicating topic shift).
    5. Merge sentences between split points into chunks.
    """

    def __init__(
        self,
        embedding_fn: Optional[Callable] = None,
        similarity_threshold: float = 0.5,
        min_chunk_size: int = 100,
        max_chunk_size: int = 1024,
    ):
        """
        Args:
            embedding_fn: Async callable (texts: list[str]) -> list[list[float]].
            similarity_threshold: Cosine similarity below which we split.
            min_chunk_size: Minimum characters per chunk.
            max_chunk_size: Maximum characters per chunk.
        """
        self.embedding_fn = embedding_fn
        self.similarity_threshold = similarity_threshold
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

    async def chunk(
        self,
        text: str,
        document_id: str,
    ) -> list[DocumentChunk]:
        """
        Chunk text at semantic boundaries.

        Args:
            text: Raw text to chunk.
            document_id: Parent document identifier.

        Returns:
            List of semantically coherent chunks.
        """
        import re

        # Split into sentences
        sentences = re.split(r"(?<=[。！？.!?])\s*", text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) <= 1:
            return [DocumentChunk(
                document_id=document_id,
                content=text,
                chunk_type=ChunkType.TEXT,
            )]

        # Compute embeddings if available
        if self.embedding_fn:
            try:
                embeddings = await self.embedding_fn(sentences)
                embeddings = np.array(embeddings)
            except Exception:
                # Embedding failed, fall back to length-based chunking
                return self._fallback_chunk(text, document_id)
        else:
            return self._fallback_chunk(text, document_id)

        # Calculate similarities between consecutive sentences
        split_indices = []
        for i in range(1, len(sentences)):
            sim = self._cosine_similarity(embeddings[i - 1], embeddings[i])
            if sim < self.similarity_threshold:
                split_indices.append(i)

        # Build chunks from split points
        chunks: list[DocumentChunk] = []
        start = 0
        for split_idx in split_indices:
            chunk_text = " ".join(sentences[start:split_idx])
            if len(chunk_text) >= self.min_chunk_size:
                # Handle oversized chunks by recursive splitting
                if len(chunk_text) > self.max_chunk_size:
                    sub_chunks = self._split_oversized(chunk_text, document_id)
                    chunks.extend(sub_chunks)
                else:
                    chunks.append(DocumentChunk(
                        document_id=document_id,
                        content=chunk_text,
                        chunk_type=ChunkType.TEXT,
                        metadata={"chunking_method": "semantic"},
                    ))
                start = split_idx

        # Last chunk
        remaining = " ".join(sentences[start:])
        if len(remaining.strip()) >= self.min_chunk_size:
            if len(remaining) > self.max_chunk_size:
                chunks.extend(self._split_oversized(remaining, document_id))
            else:
                chunks.append(DocumentChunk(
                    document_id=document_id,
                    content=remaining.strip(),
                    chunk_type=ChunkType.TEXT,
                    metadata={"chunking_method": "semantic"},
                ))

        return chunks

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def _split_oversized(
        self, text: str, document_id: str
    ) -> list[DocumentChunk]:
        """Split an oversized text into smaller chunks at sentence boundaries."""
        import re

        sentences = re.split(r"(?<=[。！？.!?])\s*", text)
        chunks: list[DocumentChunk] = []
        current = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(current) + len(sent) > self.max_chunk_size and current:
                chunks.append(DocumentChunk(
                    document_id=document_id,
                    content=current.strip(),
                    chunk_type=ChunkType.TEXT,
                    metadata={"chunking_method": "semantic_oversized"},
                ))
                current = sent
            else:
                current = f"{current} {sent}" if current else sent
        if current.strip():
            chunks.append(DocumentChunk(
                document_id=document_id,
                content=current.strip(),
                chunk_type=ChunkType.TEXT,
                metadata={"chunking_method": "semantic_oversized"},
            ))
        return chunks

    def _fallback_chunk(
        self, text: str, document_id: str
    ) -> list[DocumentChunk]:
        """Simple length-based chunking as fallback."""
        chunks: list[DocumentChunk] = []
        start = 0
        chunk_idx = 0
        while start < len(text):
            end = min(start + self.max_chunk_size, len(text))
            # Try to break at sentence boundary
            if end < len(text):
                for sep in [". ", "。", "! ", "？", "\n\n", "\n", " "]:
                    last_sep = text.rfind(sep, start, end)
                    if last_sep > start + self.min_chunk_size:
                        end = last_sep + len(sep)
                        break
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(DocumentChunk(
                    document_id=document_id,
                    content=chunk_text,
                    chunk_type=ChunkType.TEXT,
                    metadata={
                        "chunking_method": "fallback_length",
                        "chunk_index": chunk_idx,
                    },
                ))
                chunk_idx += 1
            start = end
        return chunks
