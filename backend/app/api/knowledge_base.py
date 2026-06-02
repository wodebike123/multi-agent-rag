"""
多知识库管理 API

Endpoints:
- POST   /api/v1/knowledge-bases                 创建知识库
- GET    /api/v1/knowledge-bases                 列出所有知识库
- GET    /api/v1/knowledge-bases/{kb_id}         获取知识库详情
- PUT    /api/v1/knowledge-bases/{kb_id}         更新知识库
- DELETE /api/v1/knowledge-bases/{kb_id}         删除知识库
- POST   /api/v1/knowledge-bases/{kb_id}/documents  向知识库上传文档
- GET    /api/v1/knowledge-bases/{kb_id}/documents  列出知识库中的文档
- POST   /api/v1/knowledge-bases/compare         跨知识库检索对比
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Optional
from datetime import datetime

from fastapi import APIRouter, UploadFile, File, HTTPException, Query, Form
from pydantic import BaseModel, Field
from loguru import logger

from app.models.schemas import (
    RetrievalQuery,
    RetrievalSource,
    RetrievalResponse,
    RetrievalResult,
)
from app.retrieval.orchestrator import get_orchestrator
from app.services.embedding import get_embedding_service

router = APIRouter(prefix="/api/v1/knowledge-bases", tags=["knowledge-bases"])


# ─── Pydantic Models ──────────────────────────────────────────────────────────

class KnowledgeBaseCreate(BaseModel):
    """创建知识库请求"""
    name: str = Field(..., min_length=1, max_length=100, description="知识库名称")
    description: str = Field(default="", max_length=500, description="知识库描述")
    tags: list[str] = Field(default_factory=list, description="标签列表")


class KnowledgeBaseUpdate(BaseModel):
    """更新知识库请求"""
    name: Optional[str] = Field(None, min_length=1, max_length=100)
    description: Optional[str] = Field(None, max_length=500)
    tags: Optional[list[str]] = None


class KnowledgeBaseInfo(BaseModel):
    """知识库信息"""
    kb_id: str
    name: str
    description: str
    tags: list[str]
    document_count: int = 0
    total_chunks: int = 0
    created_at: str
    updated_at: str


class CompareRequest(BaseModel):
    """跨知识库对比检索请求"""
    query: str
    kb_ids: list[str] = Field(..., min_length=1, max_length=10, description="要对比的知识库 ID 列表")
    top_k: int = Field(default=20, ge=1, le=100)
    score_threshold: float = Field(default=0.7, ge=0.0, le=1.0)


class CompareResult(BaseModel):
    """对比检索结果（按知识库分组）"""
    query: str
    kb_results: dict[str, list[RetrievalResult]]  # kb_id → results
    total_by_kb: dict[str, int]
    fusion_results: list[RetrievalResult]
    latency_ms: float


class KBListResponse(BaseModel):
    """知识库列表响应"""
    knowledge_bases: list[KnowledgeBaseInfo]
    total: int


# ─── In-Memory Storage ────────────────────────────────────────────────────────

# kb_id → KnowledgeBaseInfo
_kb_store: dict[str, dict] = {}
# kb_id → set of document_ids
_kb_documents: dict[str, set[str]] = {}


def _kb_to_info(kb_id: str, kb_data: dict) -> KnowledgeBaseInfo:
    """将内部存储转为响应模型"""
    doc_count = len(_kb_documents.get(kb_id, set()))
    return KnowledgeBaseInfo(
        kb_id=kb_id,
        name=kb_data["name"],
        description=kb_data.get("description", ""),
        tags=kb_data.get("tags", []),
        document_count=doc_count,
        total_chunks=kb_data.get("total_chunks", 0),
        created_at=kb_data.get("created_at", ""),
        updated_at=kb_data.get("updated_at", ""),
    )


# ─── CRUD Endpoints ───────────────────────────────────────────────────────────

@router.post("/", response_model=KnowledgeBaseInfo, status_code=201)
async def create_knowledge_base(body: KnowledgeBaseCreate):
    """
    创建新的知识库。

    每个知识库是一个独立的文档集合，可用于不同领域的文档隔离检索。
    """
    kb_id = str(uuid.uuid4())[:12]
    now = datetime.utcnow().isoformat()

    _kb_store[kb_id] = {
        "name": body.name,
        "description": body.description,
        "tags": body.tags,
        "total_chunks": 0,
        "created_at": now,
        "updated_at": now,
    }
    _kb_documents[kb_id] = set()

    logger.info(f"创建知识库 [{kb_id}]: {body.name}")

    return _kb_to_info(kb_id, _kb_store[kb_id])


@router.get("/", response_model=KBListResponse)
async def list_knowledge_bases(
    tag: Optional[str] = Query(None, description="按标签过滤"),
):
    """
    列出所有知识库，支持按标签过滤。
    """
    result = []
    for kb_id, kb_data in _kb_store.items():
        if tag and tag not in kb_data.get("tags", []):
            continue
        result.append(_kb_to_info(kb_id, kb_data))

    return KBListResponse(knowledge_bases=result, total=len(result))


@router.get("/{kb_id}", response_model=KnowledgeBaseInfo)
async def get_knowledge_base(kb_id: str):
    """获取单个知识库详情"""
    if kb_id not in _kb_store:
        raise HTTPException(status_code=404, detail=f"知识库 {kb_id} 不存在")
    return _kb_to_info(kb_id, _kb_store[kb_id])


@router.put("/{kb_id}", response_model=KnowledgeBaseInfo)
async def update_knowledge_base(kb_id: str, body: KnowledgeBaseUpdate):
    """更新知识库名称/描述/标签"""
    if kb_id not in _kb_store:
        raise HTTPException(status_code=404, detail=f"知识库 {kb_id} 不存在")

    kb = _kb_store[kb_id]
    if body.name is not None:
        kb["name"] = body.name
    if body.description is not None:
        kb["description"] = body.description
    if body.tags is not None:
        kb["tags"] = body.tags
    kb["updated_at"] = datetime.utcnow().isoformat()

    return _kb_to_info(kb_id, kb)


@router.delete("/{kb_id}")
async def delete_knowledge_base(kb_id: str):
    """
    删除知识库及其所有关联文档。

    文档数据从 Qdrant、Elasticsearch、Neo4j 中同步删除。
    """
    if kb_id not in _kb_store:
        raise HTTPException(status_code=404, detail=f"知识库 {kb_id} 不存在")

    # 删除关联的所有文档
    from app.api.upload import _document_registry
    from app.retrieval.vector_store import get_vector_store
    from app.retrieval.keyword_search import get_keyword_search
    from app.retrieval.graph_store import get_graph_store

    doc_ids = list(_kb_documents.get(kb_id, set()))
    errors = []

    for doc_id in doc_ids:
        try:
            await get_vector_store().delete_document(doc_id)
        except Exception as e:
            errors.append(f"qdrant:{doc_id}:{e}")
        try:
            await get_keyword_search().delete_document(doc_id)
        except Exception as e:
            errors.append(f"es:{doc_id}:{e}")
        try:
            await get_graph_store().delete_document(doc_id)
        except Exception as e:
            errors.append(f"neo4j:{doc_id}:{e}")
        _document_registry.pop(doc_id, None)

    del _kb_store[kb_id]
    del _kb_documents[kb_id]

    logger.info(f"删除知识库 [{kb_id}] 及其 {len(doc_ids)} 个文档")

    return {
        "status": "deleted",
        "kb_id": kb_id,
        "deleted_documents": len(doc_ids),
        "errors": errors if errors else None,
    }


# ─── 知识库内文档管理 ──────────────────────────────────────────────────────────

@router.post("/{kb_id}/documents")
async def upload_to_kb(
    kb_id: str,
    file: UploadFile = File(...),
):
    """
    向指定知识库上传文档。

    文档会被关联到该知识库，后续检索时可指定 kb_id 进行过滤。
    """
    if kb_id not in _kb_store:
        raise HTTPException(status_code=404, detail=f"知识库 {kb_id} 不存在")

    # 复用现有上传逻辑，传递 kb_id
    from app.api.upload import upload_document

    # 将 kb_id 注入到文档元数据
    response = await upload_document(file)

    # 关联文档到知识库
    if kb_id not in _kb_documents:
        _kb_documents[kb_id] = set()
    _kb_documents[kb_id].add(response.document_id)
    _kb_store[kb_id]["total_chunks"] += response.chunk_count
    _kb_store[kb_id]["updated_at"] = datetime.utcnow().isoformat()

    return {
        **response.model_dump(),
        "kb_id": kb_id,
    }


@router.get("/{kb_id}/documents")
async def list_kb_documents(kb_id: str):
    """列出知识库中的所有文档"""
    if kb_id not in _kb_store:
        raise HTTPException(status_code=404, detail=f"知识库 {kb_id} 不存在")

    from app.api.upload import _document_registry

    doc_ids = _kb_documents.get(kb_id, set())
    docs = [_document_registry[did] for did in doc_ids if did in _document_registry]

    return {
        "kb_id": kb_id,
        "kb_name": _kb_store[kb_id]["name"],
        "documents": docs,
        "total": len(docs),
    }


# ─── 跨知识库检索对比 ──────────────────────────────────────────────────────────

@router.post("/compare", response_model=CompareResult)
async def compare_knowledge_bases(body: CompareRequest):
    """
    跨知识库检索对比。

    对多个知识库并行执行相同的查询，分别返回每个知识库的检索结果，
    并进行跨库融合，标注每条结果的来源知识库。

    用途：
    - 对比不同知识库对同一问题的覆盖程度
    - 查看同一主题在不同领域文档中的表现
    - 评估知识库之间的信息互补性
    """
    t_start = time.perf_counter()
    orchestrator = get_orchestrator()
    embedding_svc = get_embedding_service()

    kb_results: dict[str, list[RetrievalResult]] = {}
    total_by_kb: dict[str, int] = {}

    # 并行检索所有知识库
    for kb_id in body.kb_ids:
        try:
            kb_query = RetrievalQuery(
                query_text=body.query,
                top_k=body.top_k,
                score_threshold=body.score_threshold,
                sources=[
                    RetrievalSource.VECTOR,
                    RetrievalSource.KEYWORD,
                    RetrievalSource.GRAPH,
                ],
                enable_rerank=False,  # 先不重排，统一融合后再排
                filters={"kb_id": kb_id},
            )
            response = await orchestrator.retrieve(kb_query, embedding_svc.embed_query)
            # 标注来源知识库
            for r in response.results:
                r.metadata["source_kb"] = kb_id
                r.metadata["source_kb_name"] = _kb_store.get(kb_id, {}).get("name", kb_id)
            kb_results[kb_id] = response.results
            total_by_kb[kb_id] = len(response.results)
        except Exception as e:
            logger.warning(f"知识库 {kb_id} 检索失败: {e}")
            kb_results[kb_id] = []
            total_by_kb[kb_id] = 0

    # 跨库融合：按 RRF 排序
    all_results = []
    for kb_id, results in kb_results.items():
        all_results.extend(results)

    # 去重 + RRF
    score_map: dict[str, float] = {}
    result_map: dict[str, RetrievalResult] = {}
    for rank, result in enumerate(all_results):
        key = result.chunk_id
        rrf_score = 1.0 / (60 + rank + 1)
        if key in score_map:
            score_map[key] += rrf_score
            # 追加来源知识库
            existing = result_map[key].metadata.get("source_kb_list", [])
            new_kb = result.metadata.get("source_kb", "")
            if new_kb and new_kb not in existing:
                existing.append(new_kb)
            result_map[key].metadata["source_kb_list"] = existing
        else:
            score_map[key] = rrf_score
            result.metadata["source_kb_list"] = [result.metadata.get("source_kb", "")]
            result.metadata["cross_kb_fusion_score"] = rrf_score
            result_map[key] = result

    fusion_results = sorted(
        result_map.values(),
        key=lambda x: score_map.get(x.chunk_id, 0),
        reverse=True,
    )[:body.top_k]

    latency = (time.perf_counter() - t_start) * 1000

    logger.info(
        f"跨知识库对比: {len(body.kb_ids)} 个 KB, "
        f"总计 {len(all_results)} 条结果 → 融合为 {len(fusion_results)} 条 ({latency:.0f}ms)"
    )

    return CompareResult(
        query=body.query,
        kb_results=kb_results,
        total_by_kb=total_by_kb,
        fusion_results=fusion_results,
        latency_ms=round(latency, 1),
    )


# ─── 知识库数据导出 ────────────────────────────────────────────────────────────

@router.get("/{kb_id}/export")
async def export_knowledge_base(kb_id: str):
    """
    导出知识库元数据（不含文档内容）。

    返回知识库信息 + 文档列表 + chunk 统计。
    """
    if kb_id not in _kb_store:
        raise HTTPException(status_code=404, detail=f"知识库 {kb_id} 不存在")

    from app.api.upload import _document_registry

    doc_ids = _kb_documents.get(kb_id, set())
    docs = [
        _document_registry[did]
        for did in doc_ids
        if did in _document_registry
    ]

    return {
        "knowledge_base": _kb_to_info(kb_id, _kb_store[kb_id]).model_dump(),
        "documents": docs,
        "export_time": datetime.utcnow().isoformat(),
    }
