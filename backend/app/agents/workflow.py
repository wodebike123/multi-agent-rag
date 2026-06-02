"""
Agent Workflow — high-level orchestration entry point.

Ties together the entire multi-agent pipeline:
1. Coordinator → Planner → Expert(s) → Summary
2. Supports both streaming (SSE) and non-streaming execution
3. Handles end-to-end latency tracking and error boundaries
"""

from __future__ import annotations

from typing import Optional, AsyncIterator

from app.agents.coordinator import CoordinatorAgent
from app.agents.planner import PlannerAgent
from app.agents.expert import ExpertAgent
from app.agents.summary import SummaryAgent
from app.models.schemas import (
    ChatRequest,
    ChatSSEEvent,
    SummaryOutput,
)
from app.services.llm import get_llm_service
from app.services.embedding import get_embedding_service
from app.retrieval.orchestrator import get_orchestrator


class AgentWorkflow:
    """
    High-level workflow executor.

    Usage:
        workflow = get_workflow()
        async for event in workflow.stream(request):
            yield event  # SSE to frontend
    """

    def __init__(self):
        self.llm = get_llm_service()
        self.embedding = get_embedding_service()
        self.retrieval = get_orchestrator()
        self.coordinator = CoordinatorAgent(
            llm_service=self.llm,
            embedding_service=self.embedding,
            retrieval_orchestrator=self.retrieval,
        )

    async def stream(
        self, request: ChatRequest
    ) -> AsyncIterator[ChatSSEEvent]:
        """
        Execute workflow with real-time SSE streaming.

        Args:
            request: The chat request.

        Yields:
            ChatSSEEvent at each pipeline stage.
        """
        async for event in self.coordinator.execute(request):
            yield event

    async def execute(self, request: ChatRequest) -> Optional[SummaryOutput]:
        """
        Execute workflow synchronously and return the final summary.

        Args:
            request: The chat request.

        Returns:
            SummaryOutput if successful, None on error.
        """
        summary = None
        async for event in self.coordinator.execute(request):
            if event.event_type == "done":
                # Reconstruct SummaryOutput from event metadata
                import json
                meta = event.metadata
                summary = SummaryOutput(
                    original_query=request.query,
                    answer=event.content,
                    reasoning_steps=meta.get("reasoning_steps", []),
                    citations=meta.get("citations", []),
                    confidence=meta.get("confidence", 0.0),
                    workflow_latency_ms=meta.get("total_latency_ms", 0.0),
                    token_usage=meta.get("token_usage", {}),
                )
            elif event.event_type == "error":
                return None

        return summary


# Singleton
_instance: Optional[AgentWorkflow] = None


def get_workflow() -> AgentWorkflow:
    global _instance
    if _instance is None:
        _instance = AgentWorkflow()
    return _instance
