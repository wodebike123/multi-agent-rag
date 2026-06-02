"""
Metrics collection for retrieval pipeline and agent workflow.

Tracks latency, error rates, and operational metrics for /health and /metrics endpoints.
Uses Prometheus for time-series metrics.
"""

from __future__ import annotations

import time
import threading
from collections import defaultdict
from typing import Optional

from prometheus_client import Counter, Histogram, Gauge, Info


class MetricsCollector:
    """
    Centralized metrics collector.

    Tracks:
    - Retrieval latency (p50, p95, p99)
    - Retrieval error rate
    - Agent execution times
    - LLM token usage
    - Fallback trigger count
    - Per-path retrieval performance
    """

    def __init__(self):
        # ── Retrieval Metrics ────────────────────────────────────────────
        self.retrieval_latency = Histogram(
            "rag_retrieval_latency_ms",
            "Retrieval pipeline latency in milliseconds",
            buckets=[10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000],
        )
        self.retrieval_path_latency = Histogram(
            "rag_retrieval_path_latency_ms",
            "Per-path retrieval latency",
            ["path"],
            buckets=[10, 25, 50, 100, 250, 500, 1000, 2500],
        )
        self.retrieval_errors = Counter(
            "rag_retrieval_errors_total",
            "Total retrieval errors",
            ["path"],
        )
        self.retrieval_requests = Counter(
            "rag_retrieval_requests_total",
            "Total retrieval requests",
        )
        self.retrieval_fallbacks = Counter(
            "rag_retrieval_fallbacks_total",
            "Total fallback retrievals triggered",
        )

        # ── Agent Metrics ────────────────────────────────────────────────
        self.agent_execution_time = Histogram(
            "rag_agent_execution_ms",
            "Agent execution time in milliseconds",
            ["agent_role"],
            buckets=[100, 500, 1000, 2500, 5000, 10000, 30000, 60000],
        )
        self.agent_timeouts = Counter(
            "rag_agent_timeouts_total",
            "Agent execution timeouts",
            ["agent_role"],
        )
        self.agent_errors = Counter(
            "rag_agent_errors_total",
            "Agent execution errors",
            ["agent_role"],
        )

        # ── LLM Metrics ──────────────────────────────────────────────────
        self.llm_token_usage = Counter(
            "rag_llm_token_usage_total",
            "Total LLM tokens used",
            ["operation"],  # "embedding", "generation", "rerank"
        )
        self.llm_latency = Histogram(
            "rag_llm_latency_ms",
            "LLM API latency in milliseconds",
            ["model"],
            buckets=[50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000],
        )

        # ── Document Processing Metrics ──────────────────────────────────
        self.doc_processing_time = Histogram(
            "rag_doc_processing_ms",
            "Document processing time (parse+chunk+embed+index)",
            buckets=[100, 500, 1000, 5000, 10000, 30000, 60000],
        )
        self.doc_chunks_generated = Counter(
            "rag_doc_chunks_total",
            "Total chunks generated",
            ["chunk_type"],
        )

        # ── System Metrics ───────────────────────────────────────────────
        self.uptime_gauge = Gauge(
            "rag_uptime_seconds",
            "Service uptime in seconds",
        )
        self.active_requests = Gauge(
            "rag_active_requests",
            "Currently active requests",
        )
        self.system_info = Info(
            "rag_system",
            "RAG system information",
        )

        # ── In-memory rolling buffers (for instant query) ────────────────
        self._lock = threading.Lock()
        self._recent_retrieval_latencies: list[float] = []  # Last 1000
        self._recent_agent_times: dict[str, list[float]] = defaultdict(list)
        self._start_time = time.time()

    # ── Retrieval recording ──────────────────────────────────────────────

    def record_retrieval_latency(self, latency_ms: float) -> None:
        """Record a retrieval pipeline latency."""
        self.retrieval_latency.observe(latency_ms)
        self.retrieval_requests.inc()
        with self._lock:
            self._recent_retrieval_latencies.append(latency_ms)
            if len(self._recent_retrieval_latencies) > 1000:
                self._recent_retrieval_latencies = self._recent_retrieval_latencies[-1000:]

    def record_retrieval_path(self, path: str, latency_ms: float) -> None:
        """Record per-path retrieval latency."""
        self.retrieval_path_latency.labels(path=path).observe(latency_ms)

    def record_retrieval_error(self, path: str) -> None:
        """Record a retrieval error for a specific path."""
        self.retrieval_errors.labels(path=path).inc()

    def record_fallback(self) -> None:
        """Record that a fallback retrieval was triggered."""
        self.retrieval_fallbacks.inc()

    # ── Agent recording ──────────────────────────────────────────────────

    def record_agent_execution(self, role: str, latency_ms: float) -> None:
        """Record agent execution time."""
        self.agent_execution_time.labels(agent_role=role).observe(latency_ms)
        with self._lock:
            self._recent_agent_times[role].append(latency_ms)
            if len(self._recent_agent_times[role]) > 500:
                self._recent_agent_times[role] = self._recent_agent_times[role][-500:]

    def record_agent_timeout(self, role: str) -> None:
        """Record agent timeout."""
        self.agent_timeouts.labels(agent_role=role).inc()

    def record_agent_error(self, role: str) -> None:
        """Record agent error."""
        self.agent_errors.labels(agent_role=role).inc()

    # ── LLM recording ────────────────────────────────────────────────────

    def record_llm_tokens(self, operation: str, count: int) -> None:
        """Record LLM token usage."""
        self.llm_token_usage.labels(operation=operation).inc(count)

    def record_llm_latency(self, model: str, latency_ms: float) -> None:
        """Record LLM API call latency."""
        self.llm_latency.labels(model=model).observe(latency_ms)

    # ── Document recording ───────────────────────────────────────────────

    def record_document_processed(self, latency_ms: float, chunk_counts: dict[str, int]) -> None:
        """Record document processing metrics."""
        self.doc_processing_time.observe(latency_ms)
        for chunk_type, count in chunk_counts.items():
            self.doc_chunks_generated.labels(chunk_type=chunk_type).inc(count)

    # ── Snapshots ────────────────────────────────────────────────────────

    def get_snapshot(self) -> dict:
        """Return current metrics snapshot for /health/metrics endpoint."""
        with self._lock:
            retrieval_lats = list(self._recent_retrieval_latencies)

        if retrieval_lats:
            sorted_lats = sorted(retrieval_lats)
            p50 = sorted_lats[len(sorted_lats) // 2]
            p95 = sorted_lats[int(len(sorted_lats) * 0.95)]
            p99 = sorted_lats[int(len(sorted_lats) * 0.99)]
        else:
            p50 = p95 = p99 = 0.0

        # Calculate error rate
        total_requests = self.retrieval_requests._value.get()
        total_errors = sum(
            self.retrieval_errors.labels(path=p)._value.get()
            for p in ["vector", "keyword", "graph"]
        )
        error_rate = total_errors / max(total_requests, 1)

        # Agent timeout rate
        total_agent_runs = sum(
            self.agent_execution_time.labels(agent_role=r)._sum.get() > 0
            for r in ["planner", "coordinator", "expert", "summary"]
        )
        total_timeouts = sum(
            self.agent_timeouts.labels(agent_role=r)._value.get()
            for r in ["planner", "coordinator", "expert", "summary"]
        )
        timeout_rate = total_timeouts / max(total_agent_runs, 1)

        # Agent p50
        all_agent_times = []
        with self._lock:
            for role_times in self._recent_agent_times.values():
                all_agent_times.extend(role_times)

        if all_agent_times:
            sorted_agent = sorted(all_agent_times)
            agent_p50 = sorted_agent[len(sorted_agent) // 2]
            agent_p95 = sorted_agent[int(len(sorted_agent) * 0.95)]
        else:
            agent_p50 = agent_p95 = 0.0

        # LLM p50
        llm_p50 = 0.0
        total_tokens = sum(
            self.llm_token_usage.labels(operation=op)._value.get()
            for op in ["embedding", "generation", "rerank"]
        )

        return {
            "retrieval_latency_p50": round(p50, 1),
            "retrieval_latency_p95": round(p95, 1),
            "retrieval_latency_p99": round(p99, 1),
            "retrieval_error_rate": round(error_rate, 4),
            "retrieval_requests_total": total_requests,
            "agent_execution_time_p50": round(agent_p50, 0),
            "agent_execution_time_p95": round(agent_p95, 0),
            "agent_timeout_rate": round(timeout_rate, 4),
            "llm_token_usage_total": int(total_tokens),
            "llm_latency_p50": round(llm_p50, 0),
            "fallback_triggered_count": int(self.retrieval_fallbacks._value.get()),
            "uptime_seconds": time.time() - self._start_time,
        }


# Singleton
_instance: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    global _instance
    if _instance is None:
        _instance = MetricsCollector()
    return _instance
