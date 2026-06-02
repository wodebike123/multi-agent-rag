"""
BM25 keyword search via Elasticsearch.

Provides sparse lexical retrieval complementary to dense vector search.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from elasticsearch import AsyncElasticsearch
from loguru import logger

from app.config import get_settings
from app.models.schemas import DocumentChunk, RetrievalResult, RetrievalSource


class KeywordSearch:
    """
    Elasticsearch-based BM25 keyword search.

    Indexes full text of chunks for traditional lexical retrieval.
    Complements vector search by catching exact term matches.
    """

    def __init__(
        self,
        url: Optional[str] = None,
        index: Optional[str] = None,
    ):
        settings = get_settings()
        self.url = url or settings.elasticsearch.url
        self.index = index or settings.elasticsearch.index
        self._client: Optional[AsyncElasticsearch] = None

    @property
    def client(self) -> AsyncElasticsearch:
        """Lazy-init async ES client."""
        if self._client is None:
            self._client = AsyncElasticsearch([self.url])
        return self._client

    async def ensure_index(self) -> None:
        """Create index with BM25 mapping if not exists."""
        exists = await self.client.indices.exists(index=self.index)
        if not exists:
            await self.client.indices.create(
                index=self.index,
                body={
                    "settings": {
                        "number_of_shards": 1,
                        "number_of_replicas": 0,
                        "similarity": {"default": {"type": "BM25"}},
                    },
                    "mappings": {
                        "properties": {
                            "chunk_id": {"type": "keyword"},
                            "document_id": {"type": "keyword"},
                            "content": {
                                "type": "text",
                                "analyzer": "standard",
                                "search_analyzer": "standard",
                            },
                            "chunk_type": {"type": "keyword"},
                            "page_number": {"type": "integer"},
                            "section_title": {"type": "text"},
                        },
                    },
                },
            )
            logger.info(f"Created ES index '{self.index}'")

    async def index_chunks(
        self, chunks: list[DocumentChunk], batch_size: int = 100
    ) -> int:
        """Index document chunks for keyword search."""
        await self.ensure_index()

        operations = []
        for chunk in chunks:
            operations.append({"index": {"_index": self.index, "_id": chunk.chunk_id}})
            operations.append({
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "content": chunk.content,
                "chunk_type": chunk.chunk_type.value,
                "page_number": chunk.page_number,
                "section_title": chunk.section_title,
            })

        # Bulk index in batches
        total = 0
        for i in range(0, len(operations), batch_size * 2):
            batch = operations[i:i + batch_size * 2]
            if batch:
                await self.client.bulk(body=batch, refresh=False)

        await self.client.indices.refresh(index=self.index)

        logger.info(f"Indexed {len(chunks)} chunks to ES index '{self.index}'")
        return len(chunks)

    async def search(
        self,
        query: str,
        top_k: int = 100,
        score_threshold: float = 0.7,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[RetrievalResult]:
        """
        BM25 keyword search.

        Args:
            query: Natural language query.
            top_k: Maximum results.
            score_threshold: Minimum BM25 score (scaled to cosine-like range).
            filters: Optional metadata filters.

        Returns:
            Ranked list of RetrievalResult.
        """
        t0 = time.perf_counter()

        search_body: dict = {
            "query": {
                "bool": {
                    "must": [
                        {
                            "multi_match": {
                                "query": query,
                                "fields": ["content^2", "section_title^3"],
                                "type": "best_fields",
                                "fuzziness": "AUTO",
                            },
                        },
                    ],
                },
            },
            "size": top_k,
            "min_score": score_threshold,
            "_source": True,
        }

        # Add filters
        if filters:
            filter_clauses = []
            for key, value in filters.items():
                filter_clauses.append({"term": {key: value}})
            search_body["query"]["bool"]["filter"] = filter_clauses

        try:
            response = await self.client.search(
                index=self.index,
                body=search_body,
            )
        except Exception as e:
            logger.error(f"ES search failed: {e}")
            return []

        latency = (time.perf_counter() - t0) * 1000

        results = []
        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            results.append(RetrievalResult(
                chunk_id=source.get("chunk_id", ""),
                document_id=source.get("document_id", ""),
                content=source.get("content", ""),
                score=float(hit["_score"]),
                source=RetrievalSource.KEYWORD,
                chunk_type=source.get("chunk_type", "text"),
                metadata={
                    "page_number": source.get("page_number"),
                    "section_title": source.get("section_title"),
                },
            ))

        logger.debug(f"ES keyword search: {len(results)} results in {latency:.1f}ms")
        return results

    async def delete_document(self, document_id: str) -> int:
        """Delete chunks for a document by query."""
        response = await self.client.delete_by_query(
            index=self.index,
            body={"query": {"term": {"document_id": document_id}}},
            refresh=True,
        )
        deleted = response.get("deleted", 0)
        logger.info(f"Deleted {deleted} docs from ES for document {document_id}")
        return deleted

    async def health_check(self) -> dict:
        """Check Elasticsearch health."""
        try:
            health = await self.client.cluster.health()
            return {
                "status": health.get("status", "unknown"),
                "cluster": health.get("cluster_name", ""),
                "nodes": health.get("number_of_nodes", 0),
            }
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}


# Singleton
_instance: Optional[KeywordSearch] = None


def get_keyword_search() -> KeywordSearch:
    global _instance
    if _instance is None:
        _instance = KeywordSearch()
    return _instance
