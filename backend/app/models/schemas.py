"""
Pydantic data models for the Multi-Agent RAG System.

Covers request/response schemas, agent communication, and internal data structures.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, validator


# ─── Enums ────────────────────────────────────────────────────────────────────

class AgentRole(str, Enum):
    """Roles in the multi-agent workflow."""
    PLANNER = "planner"
    COORDINATOR = "coordinator"
    EXPERT = "expert"
    SUMMARY = "summary"


class AgentStatus(str, Enum):
    """Execution status of an agent task."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"


class DocumentFormat(str, Enum):
    """Supported document formats."""
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MD = "md"
    HTML = "html"
    PPTX = "pptx"
    XLSX = "xlsx"
    CSV = "csv"


class ChunkType(str, Enum):
    """Types of document chunks."""
    TEXT = "text"
    CODE = "code"
    TABLE = "table"
    FORMULA = "formula"
    HEADING = "heading"
    LIST = "list"


class RetrievalSource(str, Enum):
    """Sources for retrieval results."""
    VECTOR = "vector"       # Dense vector search (Qdrant)
    KEYWORD = "keyword"     # BM25 / Elasticsearch
    GRAPH = "graph"         # Neo4j knowledge graph
    HYBRID = "hybrid"       # Fused result


# ─── Document Models ──────────────────────────────────────────────────────────

class DocumentUploadResponse(BaseModel):
    """Response after document upload and processing."""
    document_id: str
    filename: str
    format: DocumentFormat
    chunk_count: int
    status: str = "processed"
    processing_time_ms: float
    entities_extracted: int = 0
    relations_extracted: int = 0


class DocumentChunk(BaseModel):
    """A single document chunk with metadata."""
    chunk_id: str = Field(default_factory=lambda: str(uuid4()))
    document_id: str
    content: str
    chunk_type: ChunkType = ChunkType.TEXT
    metadata: dict[str, Any] = Field(default_factory=dict)
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    embedding: Optional[list[float]] = None


class KnowledgeEntity(BaseModel):
    """Entity extracted for the knowledge graph."""
    entity_id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    entity_type: str  # e.g., "person", "concept", "code_class", "formula"
    properties: dict[str, Any] = Field(default_factory=dict)
    source_chunk_ids: list[str] = Field(default_factory=list)


class KnowledgeRelation(BaseModel):
    """Relation between entities in the knowledge graph."""
    relation_id: str = Field(default_factory=lambda: str(uuid4()))
    source_entity_id: str
    target_entity_id: str
    relation_type: str  # e.g., "relates_to", "cites", "depends_on"
    properties: dict[str, Any] = Field(default_factory=dict)
    weight: float = 1.0


# ─── Retrieval Models ─────────────────────────────────────────────────────────

class RetrievalQuery(BaseModel):
    """A single retrieval query."""
    query_text: str
    top_k: int = 100
    score_threshold: float = 0.7
    sources: list[RetrievalSource] = Field(
        default=[RetrievalSource.VECTOR, RetrievalSource.KEYWORD, RetrievalSource.GRAPH]
    )
    enable_rerank: bool = True
    filters: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """A single retrieval result."""
    chunk_id: str
    document_id: str
    content: str
    score: float
    source: RetrievalSource
    chunk_type: ChunkType = ChunkType.TEXT
    metadata: dict[str, Any] = Field(default_factory=dict)
    rerank_score: Optional[float] = None


class RetrievalResponse(BaseModel):
    """Response from the retrieval pipeline."""
    query_id: str = Field(default_factory=lambda: str(uuid4()))
    query: str
    results: list[RetrievalResult]
    total_hits: int
    fusion_method: str = "reciprocal_rank_fusion"
    latency_ms: dict[str, float] = Field(default_factory=dict)
    fallback_used: bool = False


# ─── Agent Communication Models ───────────────────────────────────────────────

class AgentMessage(BaseModel):
    """Message exchanged between agents in the workflow."""
    message_id: str = Field(default_factory=lambda: str(uuid4()))
    sender: AgentRole
    recipient: AgentRole
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class AgentTask(BaseModel):
    """A task assigned to an agent."""
    task_id: str = Field(default_factory=lambda: str(uuid4()))
    assigned_to: AgentRole
    description: str
    context: dict[str, Any] = Field(default_factory=dict)
    priority: int = 0
    status: AgentStatus = AgentStatus.PENDING
    dependencies: list[str] = Field(default_factory=list)
    result: Optional[dict[str, Any]] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None


class WorkflowPlan(BaseModel):
    """Plan generated by the Planner agent."""
    plan_id: str = Field(default_factory=lambda: str(uuid4()))
    original_query: str
    tasks: list[AgentTask]
    reasoning: str = ""
    estimated_complexity: str = "medium"  # low | medium | high
    created_at: datetime = Field(default_factory=datetime.utcnow)


class ExpertOutput(BaseModel):
    """Output from an expert agent."""
    expert_id: str
    expert_name: str
    domain: str
    analysis: str
    citations: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    retrieval_results: list[RetrievalResult] = Field(default_factory=list)


class SummaryOutput(BaseModel):
    """Final synthesized answer from the Summary agent."""
    summary_id: str = Field(default_factory=lambda: str(uuid4()))
    original_query: str
    answer: str
    reasoning_steps: list[str] = Field(default_factory=list)
    expert_contributions: list[ExpertOutput] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    workflow_latency_ms: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)


# ─── Chat & SSE Models ────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """Chat request from the frontend."""
    query: str
    conversation_id: Optional[str] = None
    knowledge_base_ids: list[str] = Field(default_factory=list)
    enable_deep_research: bool = False
    max_experts: int = 3


class ChatSSEEvent(BaseModel):
    """An SSE event emitted during agent workflow execution."""
    event_type: str  # "planning", "retrieving", "expert_analysis", "summarizing", "done", "error"
    agent_role: Optional[AgentRole] = None
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class HealthStatus(BaseModel):
    """System health check response."""
    status: str  # "healthy" | "degraded" | "unhealthy"
    version: str = "1.0.0"
    services: dict[str, str]
    uptime_seconds: float


class MetricsSnapshot(BaseModel):
    """Metrics data for monitoring."""
    retrieval_latency_p50: float = 0.0
    retrieval_latency_p95: float = 0.0
    retrieval_latency_p99: float = 0.0
    retrieval_error_rate: float = 0.0
    retrieval_requests_total: int = 0
    agent_execution_time_p50: float = 0.0
    agent_execution_time_p95: float = 0.0
    agent_timeout_rate: float = 0.0
    llm_token_usage_total: int = 0
    llm_latency_p50: float = 0.0
    fallback_triggered_count: int = 0
    timestamp: datetime = Field(default_factory=datetime.utcnow)
