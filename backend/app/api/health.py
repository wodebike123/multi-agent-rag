"""
Health check and metrics API endpoints.

Endpoints:
- GET /health — Basic health check
- GET /health/metrics — Detailed metrics snapshot
- GET /health/ready — Readiness probe
- GET /metrics — Prometheus metrics endpoint
"""

from __future__ import annotations

import time

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from app.models.schemas import HealthStatus, MetricsSnapshot
from app.monitoring.metrics import get_metrics_collector
from app.retrieval.vector_store import get_vector_store
from app.retrieval.graph_store import get_graph_store
from app.retrieval.keyword_search import get_keyword_search

router = APIRouter(tags=["health"])
_start_time = time.time()


@router.get("/health", response_model=HealthStatus)
async def health_check():
    """
    Basic health check.

    Returns status of all services: healthy, degraded, or unhealthy.
    """
    metrics = get_metrics_collector()
    snapshot = metrics.get_snapshot()

    # Check individual services
    services = {}

    # Vector store check
    try:
        vs_health = await get_vector_store().health_check()
        services["qdrant"] = vs_health.get("status", "unknown")
    except Exception:
        services["qdrant"] = "unhealthy"

    # Graph store check
    try:
        gs_health = await get_graph_store().health_check()
        services["neo4j"] = gs_health.get("status", "unknown")
    except Exception:
        services["neo4j"] = "unhealthy"

    # Keyword search check
    try:
        ks_health = await get_keyword_search().health_check()
        services["elasticsearch"] = ks_health.get("status", "unknown")
    except Exception:
        services["elasticsearch"] = "unhealthy"

    # Determine overall status
    unhealthy_count = sum(1 for s in services.values() if s == "unhealthy")
    if unhealthy_count == 0:
        overall = "healthy"
    elif unhealthy_count >= 2:
        overall = "unhealthy"
    else:
        overall = "degraded"

    return HealthStatus(
        status=overall,
        version="1.0.0",
        services=services,
        uptime_seconds=round(time.time() - _start_time, 1),
    )


@router.get("/health/metrics")
async def metrics_snapshot():
    """
    Detailed metrics snapshot for monitoring dashboards.

    Returns latency percentiles, error rates, token usage, etc.
    """
    metrics = get_metrics_collector()
    return metrics.get_snapshot()


@router.get("/health/ready")
async def readiness_probe():
    """
    Kubernetes-style readiness probe.

    Returns 200 if all services are ready, 503 if not.
    """
    from fastapi.responses import JSONResponse

    checks = {}
    all_ready = True

    try:
        vs = await get_vector_store().health_check()
        checks["qdrant"] = vs
        if vs.get("status") != "healthy":
            all_ready = False
    except Exception as e:
        checks["qdrant"] = {"status": "unhealthy", "error": str(e)}
        all_ready = False

    try:
        ks = await get_keyword_search().health_check()
        checks["elasticsearch"] = ks
        if ks.get("status") not in ("healthy", "green", "yellow"):
            all_ready = False
    except Exception as e:
        checks["elasticsearch"] = {"status": "unhealthy", "error": str(e)}
        all_ready = False

    status_code = 200 if all_ready else 503
    return JSONResponse(
        content={"ready": all_ready, "checks": checks},
        status_code=status_code,
    )


@router.get("/metrics")
async def prometheus_metrics():
    """
    Prometheus metrics endpoint.

    Returns metrics in Prometheus text format for scraping.
    """
    return PlainTextResponse(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
