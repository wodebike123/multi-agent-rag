"""
FastAPI application entry point for the Multi-Agent RAG System.

Run:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator
from loguru import logger

from app.config import get_settings
from app.api import upload, chat, health, knowledge_base


# ── Logging setup ─────────────────────────────────────────────────────────────

def setup_logging():
    """Configure loguru logging."""
    settings = get_settings()
    log_dir = settings.log_dir
    os.makedirs(log_dir, exist_ok=True)

    logger.remove()  # Remove default handler
    logger.add(
        sys.stderr,
        level=settings.server.log_level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
    )
    logger.add(
        log_dir / "rag_{time:YYYY-MM-DD}.log",
        rotation="100 MB",
        retention="7 days",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
    )


# ── Application lifecycle ─────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifecycle manager.

    Startup: Initialize stores, warm up models.
    Shutdown: Close connections gracefully.
    """
    setup_logging()
    settings = get_settings()
    logger.info(f"Starting Multi-Agent RAG System v1.0.0")
    logger.info(f"Qdrant: {settings.qdrant.url}")
    logger.info(f"Neo4j: {settings.neo4j.uri}")
    logger.info(f"Elasticsearch: {settings.elasticsearch.url}")

    # Pre-warm embedding model (optional, in background)
    try:
        from app.services.embedding import get_embedding_service
        emb = get_embedding_service()
        _ = emb.dimension  # Trigger model load
        logger.info(f"Embedding model ready: dimension={emb.dimension}")
    except Exception as e:
        logger.warning(f"Embedding model warm-up failed: {e}")

    # Ensure vector store collection exists
    try:
        from app.retrieval.vector_store import get_vector_store
        await get_vector_store().ensure_collection()
    except Exception as e:
        logger.warning(f"Qdrant collection init failed: {e}")

    # Ensure ES index exists
    try:
        from app.retrieval.keyword_search import get_keyword_search
        await get_keyword_search().ensure_index()
    except Exception as e:
        logger.warning(f"ES index init failed: {e}")

    # Ensure Neo4j schema
    try:
        from app.retrieval.graph_store import get_graph_store
        await get_graph_store().ensure_schema()
    except Exception as e:
        logger.warning(f"Neo4j schema init failed: {e}")

    logger.info("RAG system ready")

    yield  # Application runs here

    logger.info("Shutting down RAG system")


# ── App creation ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Multi-Agent RAG System",
    description="""
## Multi-Agent RAG System with Hybrid Retrieval

### Features
- **Multi-Agent Workflow**: Planner → Coordinator → Expert(s) → Summary
- **Hybrid Chunking**: Rule-based (code/formula/table preservation) + Semantic chunking
- **Triple-Path Retrieval**: Vector (Qdrant) + Keyword (Elasticsearch) + Graph (Neo4j)
- **BGE Reranker**: Cross-encoder reranking for precision
- **SSE Streaming**: Real-time agent workflow progress
- **Multi-KB Support**: Parallel retrieval across knowledge bases
- **Health/Metrics**: Prometheus metrics + health monitoring

### Pipeline
1. Document Upload → Multi-format Parse → Hybrid Chunk → Knowledge Extract → Vectorize → Multi-Store Index
2. User Query → Planner → Coordinator → Expert Agents → Retrieval → Summary → Streamed Answer
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "*",  # Allow all in dev; restrict in production
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Prometheus Instrumentation ────────────────────────────────────────────────

instrumentator = Instrumentator(
    should_group_status_codes=True,
    should_ignore_untemplated=True,
    should_respect_env_var=True,
)
instrumentator.instrument(app).expose(app, endpoint="/metrics-prometheus")

# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(upload.router)
app.include_router(chat.router)
app.include_router(health.router)
app.include_router(knowledge_base.router)


# ── Root endpoint ─────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    """API root with basic info."""
    return {
        "name": "Multi-Agent RAG System",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/health/metrics",
    }
