"""
Document upload and processing API.

Endpoints:
- POST /api/v1/documents/upload — Upload and process a document
- GET /api/v1/documents — List processed documents
- DELETE /api/v1/documents/{id} — Delete a document
"""

from __future__ import annotations

import time
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from loguru import logger

from app.config import get_settings
from app.models.schemas import (
    DocumentUploadResponse,
    DocumentFormat,
)
from app.parsing.parser import DocumentParser, get_parser
from app.chunking.hybrid import HybridChunker
from app.parsing.extractor import KnowledgeExtractor
from app.services.embedding import get_embedding_service
from app.retrieval.vector_store import get_vector_store
from app.retrieval.keyword_search import get_keyword_search
from app.retrieval.graph_store import get_graph_store
from app.monitoring.metrics import get_metrics_collector

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])

# In-memory document registry (replace with DB in production)
_document_registry: dict[str, dict] = {}


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: Optional[int] = Query(None, description="Override default chunk size"),
    enable_graph: bool = Query(True, description="Enable knowledge graph extraction"),
):
    """
    Upload and process a document through the full pipeline:

    1. Parse (multi-format)
    2. Hybrid chunking (rule-based + semantic)
    3. Knowledge extraction (entities + relations)
    4. Embedding generation
    5. Multi-store indexing (Qdrant + ES + Neo4j)
    """
    t_start = time.perf_counter()
    settings = get_settings()
    metrics = get_metrics_collector()

    # Validate file
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    content = await file.read()
    max_size = settings.server.max_upload_size_mb * 1024 * 1024
    if len(content) > max_size:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max size: {settings.server.max_upload_size_mb}MB",
        )

    logger.info(f"Processing upload: {file.filename} ({len(content)} bytes)")

    try:
        # ── Step 1: Parse ────────────────────────────────────────────────
        parser = get_parser()
        parsed_doc = await parser.parse(file.filename, content)

        # ── Step 2: Hybrid Chunking ──────────────────────────────────────
        embedding_service = get_embedding_service()
        chunker = HybridChunker(
            embedding_fn=embedding_service.embed_documents,
            text_chunk_size=chunk_size or settings.chunking.chunk_size,
            text_chunk_overlap=settings.chunking.chunk_overlap,
            code_chunk_size=settings.chunking.code_chunk_size,
        )
        chunks = await chunker.chunk(parsed_doc)

        if not chunks:
            raise HTTPException(status_code=400, detail="No content extracted from document")

        # ── Step 3: Knowledge Extraction ─────────────────────────────────
        entities = []
        relations = []
        if enable_graph:
            extractor = KnowledgeExtractor()
            entities, relations = await extractor.extract_from_chunks(
                chunks, parsed_doc.document_id
            )

        # ── Step 4: Embedding ────────────────────────────────────────────
        embeddings = await embedding_service.embed_chunks(chunks)

        # ── Step 5: Index to Vector Store (Qdrant) ───────────────────────
        vector_store = get_vector_store()
        await vector_store.upsert_chunks(chunks, embeddings)

        # ── Step 6: Index to Keyword Search (Elasticsearch) ──────────────
        keyword_search = get_keyword_search()
        await keyword_search.index_chunks(chunks)

        # ── Step 7: Index to Graph Store (Neo4j) ─────────────────────────
        if enable_graph and entities:
            graph_store = get_graph_store()
            await graph_store.upsert_entities(entities, parsed_doc.document_id)
            if relations:
                await graph_store.upsert_relations(relations)
            await graph_store.link_chunks_to_entities(chunks, entities)

        # ── Step 8: Record metrics ───────────────────────────────────────
        total_time = (time.perf_counter() - t_start) * 1000

        chunk_type_counts = {}
        for chunk in chunks:
            t_val = chunk.chunk_type.value
            chunk_type_counts[t_val] = chunk_type_counts.get(t_val, 0) + 1

        metrics.record_document_processed(total_time, chunk_type_counts)

        # Register document
        _document_registry[parsed_doc.document_id] = {
            "filename": file.filename,
            "format": parsed_doc.format.value,
            "chunk_count": len(chunks),
            "entity_count": len(entities),
            "relation_count": len(relations),
            "processed_at": time.time(),
        }

        logger.info(
            f"Document {file.filename} processed: {len(chunks)} chunks, "
            f"{len(entities)} entities, {len(relations)} relations "
            f"in {total_time:.0f}ms"
        )

        return DocumentUploadResponse(
            document_id=parsed_doc.document_id,
            filename=file.filename,
            format=DocumentFormat(parsed_doc.format.value),
            chunk_count=len(chunks),
            status="processed",
            processing_time_ms=round(total_time, 1),
            entities_extracted=len(entities),
            relations_extracted=len(relations),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Document processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


@router.get("/")
async def list_documents(
    limit: int = Query(50, le=100),
    offset: int = Query(0, ge=0),
):
    """List all processed documents."""
    docs = list(_document_registry.values())[offset:offset + limit]
    return {
        "documents": docs,
        "total": len(_document_registry),
        "limit": limit,
        "offset": offset,
    }


@router.get("/{document_id}")
async def get_document(document_id: str):
    """Get document processing status."""
    if document_id not in _document_registry:
        raise HTTPException(status_code=404, detail="Document not found")
    return _document_registry[document_id]


@router.delete("/{document_id}")
async def delete_document(document_id: str):
    """Delete a document from all stores."""
    if document_id not in _document_registry:
        raise HTTPException(status_code=404, detail="Document not found")

    # Remove from all stores
    errors = []
    try:
        await get_vector_store().delete_document(document_id)
    except Exception as e:
        errors.append(f"vector_store: {e}")

    try:
        await get_keyword_search().delete_document(document_id)
    except Exception as e:
        errors.append(f"keyword_search: {e}")

    try:
        await get_graph_store().delete_document(document_id)
    except Exception as e:
        errors.append(f"graph_store: {e}")

    del _document_registry[document_id]

    if errors:
        return {"status": "partial", "errors": errors}

    return {"status": "deleted", "document_id": document_id}
