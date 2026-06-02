"""
Qdrant vector store integration.

Provides dense vector similarity search with metadata filtering.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from qdrant_client.http.exceptions import UnexpectedResponse
from loguru import logger

from app.config import get_settings
from app.models.schemas import DocumentChunk, RetrievalResult, RetrievalSource


class QdrantVectorStore:
    """
    Qdrant vector database wrapper.

    Handles:
    - Collection management
    - Vector insertion with payload metadata
    - Dense similarity search with score threshold
    - Batch operations for efficiency
    """

    def __init__(
        self,
        url: Optional[str] = None,
        collection_name: Optional[str] = None,
        vector_size: Optional[int] = None,
    ):
        settings = get_settings()
        self.url = url or settings.qdrant.url
        self.collection_name = collection_name or settings.qdrant.collection_name
        self.vector_size = vector_size or settings.qdrant.vector_size
        self._client: Optional[QdrantClient] = None

    @property
    def client(self) -> QdrantClient:
        """Lazy-init Qdrant client."""
        if self._client is None:
            self._client = QdrantClient(url=self.url)
        return self._client

    async def ensure_collection(self) -> None:
        """Create collection if it doesn't exist."""
        try:
            self.client.get_collection(self.collection_name)
            logger.debug(f"Collection '{self.collection_name}' exists")
        except (UnexpectedResponse, Exception):
            logger.info(f"Creating collection '{self.collection_name}'")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=self.vector_size,
                    distance=qmodels.Distance.COSINE,
                ),
            )
            # Create payload indexes for filtering
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="document_id",
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="chunk_type",
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )

    async def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
        batch_size: int = 100,
    ) -> int:
        """
        Insert or update chunks with their embeddings.

        Args:
            chunks: Document chunks to index.
            embeddings: Corresponding embedding vectors.
            batch_size: Points per batch upsert.

        Returns:
            Number of points upserted.
        """
        await self.ensure_collection()

        points = []
        for chunk, vector in zip(chunks, embeddings):
            if not vector or len(vector) != self.vector_size:
                logger.warning(
                    f"Skipping chunk {chunk.chunk_id}: vector size mismatch "
                    f"(expected {self.vector_size}, got {len(vector) if vector else 0})"
                )
                continue

            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
            points.append(qmodels.PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "content": chunk.content[:10000],  # Truncate for storage
                    "chunk_type": chunk.chunk_type.value,
                    "page_number": chunk.page_number,
                    "section_title": chunk.section_title,
                    **{f"m_{k}": str(v)[:500] for k, v in chunk.metadata.items()},
                },
            ))

        # Batch upsert
        total = 0
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True,
            )
            total += len(batch)

        logger.info(f"Upserted {total} vectors to Qdrant collection '{self.collection_name}'")
        return total

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 100,
        score_threshold: float = 0.7,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[RetrievalResult]:
        """
        Dense vector similarity search.

        Args:
            query_vector: Query embedding.
            top_k: Maximum results to return.
            score_threshold: Minimum similarity score.
            filters: Optional metadata filters.

        Returns:
            Ranked list of RetrievalResult.
        """
        t0 = time.perf_counter()

        # Build Qdrant filter if needed
        qdrant_filter = None
        if filters:
            conditions = []
            for key, value in filters.items():
                conditions.append(qmodels.FieldCondition(
                    key=f"m_{key}" if not key.startswith("m_") else key,
                    match=qmodels.MatchValue(value=str(value)),
                ))
            if conditions:
                qdrant_filter = qmodels.Filter(must=conditions)

        try:
            response = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
                score_threshold=score_threshold,
                query_filter=qdrant_filter,
                with_payload=True,
            )
        except Exception as e:
            logger.error(f"Qdrant search failed: {e}")
            return []

        latency = (time.perf_counter() - t0) * 1000

        results = []
        for hit in response:
            payload = hit.payload or {}
            results.append(RetrievalResult(
                chunk_id=payload.get("chunk_id", ""),
                document_id=payload.get("document_id", ""),
                content=payload.get("content", ""),
                score=float(hit.score),
                source=RetrievalSource.VECTOR,
                chunk_type=payload.get("chunk_type", "text"),
                metadata={
                    k: v for k, v in payload.items()
                    if not k.startswith("m_")
                },
            ))

        logger.debug(
            f"Qdrant search: {len(results)} results in {latency:.1f}ms "
            f"(query dim={len(query_vector)}, top_k={top_k})"
        )

        return results

    async def delete_document(self, document_id: str) -> int:
        """Delete all vectors for a document."""
        response = self.client.delete(
            collection_name=self.collection_name,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[qmodels.FieldCondition(
                        key="document_id",
                        match=qmodels.MatchValue(value=document_id),
                    )],
                ),
            ),
        )
        deleted = response.status == "completed"
        logger.info(f"Deleted vectors for document {document_id}: {deleted}")
        return 1 if deleted else 0

    async def health_check(self) -> dict:
        """Check Qdrant health."""
        try:
            collections = self.client.get_collections()
            return {
                "status": "healthy",
                "collections": len(collections.collections),
                "collection_name": self.collection_name,
            }
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}


# Singleton
_store_instance: Optional[QdrantVectorStore] = None


def get_vector_store() -> QdrantVectorStore:
    global _store_instance
    if _store_instance is None:
        _store_instance = QdrantVectorStore()
    return _store_instance
