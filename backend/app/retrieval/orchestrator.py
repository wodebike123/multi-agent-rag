"""
Retrieval Orchestrator — coordinates triple-path parallel retrieval.

Pipeline:
1. Vector search (Qdrant) ─┐
2. Keyword search (ES)    ─┼─ Parallel
3. Graph search (Neo4j)   ─┘
4. Reciprocal Rank Fusion (RRF)
5. [Optional] BGE Reranker
6. Deduplicate and return top_k

Handles multi-knowledge-base retrieval, fallback on failure,
and latency/error monitoring.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

from loguru import logger

from app.config import get_settings
from app.models.schemas import (
    RetrievalQuery,
    RetrievalResult,
    RetrievalResponse,
    RetrievalSource,
)
from app.retrieval.vector_store import get_vector_store, QdrantVectorStore
from app.retrieval.graph_store import get_graph_store, Neo4jGraphStore
from app.retrieval.keyword_search import get_keyword_search, KeywordSearch
from app.retrieval.reranker import get_reranker, BGEReranker
from app.monitoring.metrics import get_metrics_collector, MetricsCollector


class RetrievalOrchestrator:
    """
    Orchestrates parallel multi-path retrieval with fallback and fusion.

    Usage:
        orch = get_orchestrator()
        response = await orch.retrieve(RetrievalQuery(query_text="..."))
    """

    def __init__(
        self,
        vector_store: Optional[QdrantVectorStore] = None,
        graph_store: Optional[Neo4jGraphStore] = None,
        keyword_search: Optional[KeywordSearch] = None,
        reranker: Optional[BGEReranker] = None,
        metrics: Optional[MetricsCollector] = None,
    ):
        self.vector_store = vector_store or get_vector_store()
        self.graph_store = graph_store or get_graph_store()
        self.keyword_search = keyword_search or get_keyword_search()
        self.reranker = reranker or get_reranker()
        self.metrics = metrics or get_metrics_collector()
        self.settings = get_settings()

    async def retrieve(
        self,
        query: RetrievalQuery,
        embedding_fn: Optional[Any] = None,
    ) -> RetrievalResponse:
        """
        Execute the full retrieval pipeline.

        Args:
            query: Retrieval query with parameters.
            embedding_fn: Async function to embed the query text → list[float].

        Returns:
            RetrievalResponse with fused, ranked results and metrics.
        """
        t_start = time.perf_counter()
        latencies: dict[str, float] = {}

        # ── Phase 1: Parallel retrieval ──────────────────────────────────
        tasks = []
        sources = query.sources

        # Vector search
        if RetrievalSource.VECTOR in sources and embedding_fn:
            tasks.append(("vector", self._vector_retrieve(query, embedding_fn)))
        else:
            latencies["vector"] = 0

        # Keyword search
        if RetrievalSource.KEYWORD in sources:
            tasks.append(("keyword", self._keyword_retrieve(query)))
        else:
            latencies["keyword"] = 0

        # Graph search
        if RetrievalSource.GRAPH in sources:
            tasks.append(("graph", self._graph_retrieve(query)))
        else:
            latencies["graph"] = 0

        # Run all in parallel
        parallel_results: dict[str, list[RetrievalResult]] = {}
        if tasks:
            task_futures = [t[1] for t in tasks]
            task_names = [t[0] for t in tasks]
            results_list = await asyncio.gather(*task_futures, return_exceptions=True)

            for name, result in zip(task_names, results_list):
                if isinstance(result, Exception):
                    logger.error(f"{name} retrieval failed: {result}")
                    parallel_results[name] = []
                    self.metrics.record_retrieval_error(name)
                else:
                    parallel_results[name] = result

        # Fill missing sources
        for src in ["vector", "keyword", "graph"]:
            if src not in parallel_results:
                parallel_results[src] = []

        # ── Phase 2: Result Fusion (RRF) ────────────────────────────────
        fused = self._reciprocal_rank_fusion(
            vector_results=parallel_results["vector"],
            keyword_results=parallel_results["keyword"],
            graph_results=parallel_results["graph"],
            k=60,  # RRF constant
        )

        # ── Phase 3: Deduplication ──────────────────────────────────────
        fused = self._deduplicate(fused)

        # ── Phase 4: Optional Reranking ─────────────────────────────────
        if query.enable_rerank and self.settings.retrieval.enable_reranker:
            t_rerank = time.perf_counter()
            fused = await self.reranker.rerank_fused(
                query.query_text,
                fused,
                top_k=query.top_k,
            )
            latencies["rerank"] = (time.perf_counter() - t_rerank) * 1000

        # ── Phase 5: Fallback if no results ─────────────────────────────
        fallback_used = False
        if len(fused) == 0:
            logger.warning("No results from primary retrieval, using fallback")
            fallback_used = True
            fused = await self._fallback_retrieve(query)
            self.metrics.record_fallback()

        # Trim to top_k
        fused = fused[:query.top_k]

        total_latency = (time.perf_counter() - t_start) * 1000
        self.metrics.record_retrieval_latency(total_latency)

        return RetrievalResponse(
            query=query.query_text,
            results=fused,
            total_hits=len(fused),
            fusion_method="reciprocal_rank_fusion",
            latency_ms={
                **latencies,
                "total": total_latency,
            },
            fallback_used=fallback_used,
        )

    async def _vector_retrieve(
        self,
        query: RetrievalQuery,
        embedding_fn: Any,
    ) -> list[RetrievalResult]:
        """Execute vector search via Qdrant."""
        t0 = time.perf_counter()
        try:
            query_vector = await embedding_fn(query.query_text)
            results = await self.vector_store.search(
                query_vector=query_vector,
                top_k=query.top_k,
                score_threshold=query.score_threshold,
                filters=query.filters,
            )
        except Exception as e:
            logger.error(f"Vector retrieval error: {e}")
            results = []

        self.metrics.record_retrieval_path("vector", (time.perf_counter() - t0) * 1000)
        return results

    async def _keyword_retrieve(
        self, query: RetrievalQuery
    ) -> list[RetrievalResult]:
        """Execute keyword search via Elasticsearch."""
        t0 = time.perf_counter()
        try:
            results = await self.keyword_search.search(
                query=query.query_text,
                top_k=query.top_k,
                score_threshold=query.score_threshold,
                filters=query.filters,
            )
        except Exception as e:
            logger.error(f"Keyword retrieval error: {e}")
            results = []

        self.metrics.record_retrieval_path("keyword", (time.perf_counter() - t0) * 1000)
        return results

    async def _graph_retrieve(
        self, query: RetrievalQuery
    ) -> list[RetrievalResult]:
        """Execute graph search via Neo4j."""
        t0 = time.perf_counter()
        try:
            results = await self.graph_store.search(
                query=query.query_text,
                top_k=query.top_k,
                score_threshold=query.score_threshold,
            )
        except Exception as e:
            logger.error(f"Graph retrieval error: {e}")
            results = []

        self.metrics.record_retrieval_path("graph", (time.perf_counter() - t0) * 1000)
        return results

    def _reciprocal_rank_fusion(
        self,
        vector_results: list[RetrievalResult],
        keyword_results: list[RetrievalResult],
        graph_results: list[RetrievalResult],
        k: int = 60,
    ) -> list[RetrievalResult]:
        """
        Reciprocal Rank Fusion (RRF).

        RRF score = sum( 1 / (k + rank_in_path) ) over all retrieval paths.
        This naturally combines heterogeneous score distributions.
        """
        weights = self.settings.retrieval.fusion_weights

        # Build score map: chunk_id → accumulated_rrf_score
        score_map: dict[str, float] = {}
        result_map: dict[str, RetrievalResult] = {}

        for path_results, weight_key, weight in [
            (vector_results, "vector", weights.get("vector", 0.4)),
            (keyword_results, "keyword", weights.get("keyword", 0.3)),
            (graph_results, "graph", weights.get("graph", 0.3)),
        ]:
            for rank, result in enumerate(path_results):
                key = result.chunk_id
                rrf = weight / (k + rank + 1)

                if key in score_map:
                    score_map[key] += rrf
                    # Update source to HYBRID for fused results
                    result_map[key].source = RetrievalSource.HYBRID
                    result_map[key].metadata["fusion_sources"] = (
                        result_map[key].metadata.get("fusion_sources", [])
                        + [result.source.value]
                    )
                else:
                    score_map[key] = rrf
                    result_map[key] = result

        # Sort by fused score
        fused = sorted(
            result_map.values(),
            key=lambda x: score_map.get(x.chunk_id, 0),
            reverse=True,
        )

        # Update scores to fused values
        for r in fused:
            r.metadata["fusion_score"] = score_map.get(r.chunk_id, 0)

        logger.debug(
            f"RRF fused: {len(vector_results)}v + {len(keyword_results)}k "
            f"+ {len(graph_results)}g → {len(fused)} unique"
        )

        return fused

    def _deduplicate(
        self, results: list[RetrievalResult]
    ) -> list[RetrievalResult]:
        """Remove duplicate or near-duplicate results by content hash."""
        seen_hashes: set[str] = set()
        deduped: list[RetrievalResult] = []

        for result in results:
            # Simple content hash (first 100 chars normalized)
            content_hash = hash(result.content[:100].strip().lower())
            if content_hash not in seen_hashes:
                seen_hashes.add(content_hash)
                deduped.append(result)

        return deduped

    async def _fallback_retrieve(
        self, query: RetrievalQuery
    ) -> list[RetrievalResult]:
        """
        Fallback retrieval when all primary paths fail.

        Strategy:
        1. Relaxed keyword search (lower threshold)
        2. Broader vector search
        3. Last resort: return document context from cache/prefetch
        """
        results: list[RetrievalResult] = []

        # Relaxed keyword search
        try:
            results = await self.keyword_search.search(
                query=query.query_text,
                top_k=50,
                score_threshold=0.3,  # Lower threshold
            )
        except Exception:
            pass

        # Try graph without score threshold
        if len(results) < 5:
            try:
                graph_results = await self.graph_store.search(
                    query=query.query_text,
                    top_k=50,
                    score_threshold=0.3,
                )
                results.extend(graph_results)
            except Exception:
                pass

        # Deduplicate
        results = self._deduplicate(results)

        logger.info(f"Fallback retrieval returned {len(results)} results")
        return results

    async def multi_kb_retrieve(
        self,
        query: RetrievalQuery,
        knowledge_base_ids: list[str],
        embedding_fn: Any,
    ) -> RetrievalResponse:
        """
        Multi-knowledge-base parallel retrieval.

        Executes the same retrieval pipeline across multiple KBs
        and merges results with source labels.
        """
        if not knowledge_base_ids:
            return await self.retrieve(query, embedding_fn)

        # Run retrieval for each KB in parallel
        tasks = []
        for kb_id in knowledge_base_ids:
            kb_query = RetrievalQuery(
                query_text=query.query_text,
                top_k=query.top_k,
                score_threshold=query.score_threshold,
                sources=query.sources,
                enable_rerank=False,  # Rerank after merge
                filters={**query.filters, "kb_id": kb_id},
            )
            tasks.append(self.retrieve(kb_query, embedding_fn))

        responses = await asyncio.gather(*tasks, return_exceptions=True)

        # Merge results
        all_results: list[RetrievalResult] = []
        total_latency = 0.0
        for i, resp in enumerate(responses):
            if isinstance(resp, RetrievalResponse):
                all_results.extend(resp.results)
                total_latency += resp.latency_ms.get("total", 0)

        # Fuse (simple RRF across KBs)
        score_map: dict[str, float] = {}
        result_map: dict[str, RetrievalResult] = {}
        for rank, result in enumerate(all_results):
            key = result.chunk_id
            rrf = 1.0 / (60 + rank + 1)
            if key in score_map:
                score_map[key] += rrf
            else:
                score_map[key] = rrf
                result_map[key] = result

        merged = sorted(
            result_map.values(),
            key=lambda x: score_map.get(x.chunk_id, 0),
            reverse=True,
        )

        # Rerank merged
        if query.enable_rerank and self.settings.retrieval.enable_reranker:
            merged = await self.reranker.rerank_fused(
                query.query_text, merged, top_k=query.top_k
            )

        merged = merged[:query.top_k]

        return RetrievalResponse(
            query=query.query_text,
            results=merged,
            total_hits=len(merged),
            fusion_method="multi_kb_rrf",
            latency_ms={"total": total_latency},
        )

    async def health_check(self) -> dict:
        """Run health checks on all retrieval paths."""
        checks = {}
        # Check vector store
        checks["vector_store"] = await self.vector_store.health_check()
        # Check graph store
        checks["graph_store"] = await self.graph_store.health_check()
        # Check keyword search
        checks["keyword_search"] = await self.keyword_search.health_check()
        # Overall
        all_healthy = all(
            c.get("status") == "healthy" for c in checks.values()
        )
        return {
            "status": "healthy" if all_healthy else "degraded",
            "services": checks,
        }


# Singleton
_instance: Optional[RetrievalOrchestrator] = None


def get_orchestrator() -> RetrievalOrchestrator:
    global _instance
    if _instance is None:
        _instance = RetrievalOrchestrator()
    return _instance
