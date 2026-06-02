"""
Coordinator Agent — orchestrates the multi-agent workflow.

The Coordinator is the central agent that:
1. Receives the Planner's WorkflowPlan
2. Routes tasks to appropriate Expert agents
3. Manages execution order (sequential with dependency resolution)
4. Aggregates expert outputs
5. Passes results to the Summary agent
6. Handles timeouts, retries, and error recovery
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Optional, AsyncIterator

from loguru import logger

from app.models.schemas import (
    AgentRole,
    AgentTask,
    AgentStatus,
    AgentMessage,
    WorkflowPlan,
    ExpertOutput,
    SummaryOutput,
    ChatRequest,
    ChatSSEEvent,
    RetrievalResult,
)
from app.agents.planner import PlannerAgent
from app.agents.expert import ExpertAgent
from app.agents.summary import SummaryAgent
from app.monitoring.metrics import get_metrics_collector


class CoordinatorAgent:
    """
    Coordinator agent — the central orchestrator of the Agent workflow.

    Responsibilities:
    - Task planning delegation (to Planner)
    - Agent routing and expert selection
    - Dependency-aware sequential execution
    - Timeout management and fallback
    - Streaming progress events
    - Result aggregation
    """

    # Timeout per agent (seconds)
    AGENT_TIMEOUT = 60
    # Max retries per agent
    MAX_RETRIES = 1

    def __init__(
        self,
        llm_service=None,
        embedding_service=None,
        retrieval_orchestrator=None,
    ):
        self._llm = llm_service
        self._embedding = embedding_service
        self._retrieval = retrieval_orchestrator
        self.planner = PlannerAgent(llm_service=llm_service)
        self.expert = ExpertAgent(
            llm_service=llm_service,
            embedding_service=embedding_service,
            retrieval_orchestrator=retrieval_orchestrator,
        )
        self.summarizer = SummaryAgent(llm_service=llm_service)
        self.metrics = get_metrics_collector()
        self.role = AgentRole.COORDINATOR

    async def execute(
        self,
        request: ChatRequest,
    ) -> AsyncIterator[ChatSSEEvent]:
        """
        Execute the full multi-agent workflow with SSE streaming.

        Yields SSE events at each stage for real-time frontend updates.

        Args:
            request: The user chat request.

        Yields:
            ChatSSEEvent at each workflow stage.
        """
        t_start = time.perf_counter()

        # ── Stage 1: Planning ───────────────────────────────────────────
        yield ChatSSEEvent(
            event_type="planning",
            agent_role=AgentRole.PLANNER,
            content="Analyzing your question and planning the research strategy...",
            metadata={"stage": "planning"},
        )

        try:
            plan = await asyncio.wait_for(
                self.planner.plan(request),
                timeout=self.AGENT_TIMEOUT,
            )
        except asyncio.TimeoutError:
            logger.error("Planner timed out")
            self.metrics.record_agent_timeout("planner")
            yield ChatSSEEvent(
                event_type="error",
                content="Planning timed out. Using default strategy.",
            )
            plan = self.planner._rule_plan(request)

        yield ChatSSEEvent(
            event_type="planning_complete",
            agent_role=AgentRole.PLANNER,
            content=f"Research plan ready: {len(plan.tasks)} sub-tasks identified",
            metadata={
                "plan_id": plan.plan_id,
                "task_count": len(plan.tasks),
                "complexity": plan.estimated_complexity,
                "reasoning": plan.reasoning,
            },
        )

        # ── Stage 2: Expert Execution (sequential, dependency-respecting) ──
        expert_outputs: list[ExpertOutput] = []
        completed_task_ids: set[str] = set()

        for task in plan.tasks:
            # Check dependencies
            deps_met = all(dep in completed_task_ids for dep in task.dependencies)
            if not deps_met:
                logger.warning(
                    f"Task {task.task_id} dependencies not met, skipping: {task.dependencies}"
                )
                continue

            task.status = AgentStatus.RUNNING
            task.started_at = task.started_at or time.time()

            yield ChatSSEEvent(
                event_type="expert_start",
                agent_role=AgentRole.EXPERT,
                content=f"Expert analyzing: {task.description[:100]}",
                metadata={
                    "task_id": task.task_id,
                    "domain": task.context.get("domain", "general"),
                    "priority": task.priority,
                },
            )

            # Execute expert with timeout
            try:
                expert_result = await asyncio.wait_for(
                    self._execute_expert_task(task, request),
                    timeout=self.AGENT_TIMEOUT,
                )
                expert_outputs.append(expert_result)
                completed_task_ids.add(task.task_id)
                task.status = AgentStatus.COMPLETED
                task.result = {"confidence": expert_result.confidence}

                yield ChatSSEEvent(
                    event_type="expert_complete",
                    agent_role=AgentRole.EXPERT,
                    content=f"Expert analysis complete (confidence: {expert_result.confidence:.2f})",
                    metadata={
                        "task_id": task.task_id,
                        "expert_name": expert_result.expert_name,
                        "domain": expert_result.domain,
                        "citations": len(expert_result.citations),
                    },
                )

            except asyncio.TimeoutError:
                logger.error(f"Expert task {task.task_id} timed out")
                self.metrics.record_agent_timeout("expert")
                task.status = AgentStatus.TIMEOUT
                # Create minimal fallback output
                expert_outputs.append(ExpertOutput(
                    expert_id=task.task_id,
                    expert_name=task.context.get("expert_name", "fallback_expert"),
                    domain=task.context.get("domain", "general"),
                    analysis=f"Analysis of {task.context.get('domain', 'general')} domain was not available within time limit.",
                    confidence=0.1,
                ))

            except Exception as e:
                logger.error(f"Expert task {task.task_id} failed: {e}")
                self.metrics.record_agent_error("expert")
                task.status = AgentStatus.FAILED
                task.error_message = str(e)

        # ── Stage 3: Summarization ──────────────────────────────────────
        yield ChatSSEEvent(
            event_type="summarizing",
            agent_role=AgentRole.SUMMARY,
            content="Synthesizing expert findings into a comprehensive answer...",
            metadata={
                "expert_count": len(expert_outputs),
                "total_citations": sum(len(e.citations) for e in expert_outputs),
            },
        )

        try:
            summary = await asyncio.wait_for(
                self.summarizer.summarize(
                    original_query=request.query,
                    expert_outputs=expert_outputs,
                    plan=plan,
                ),
                timeout=self.AGENT_TIMEOUT,
            )
        except asyncio.TimeoutError:
            logger.error("Summarizer timed out")
            self.metrics.record_agent_timeout("summary")
            summary = SummaryOutput(
                original_query=request.query,
                answer=self._fallback_summary(expert_outputs),
                reasoning_steps=[e.analysis[:200] for e in expert_outputs],
                expert_contributions=expert_outputs,
                confidence=0.3,
            )

        total_latency = (time.perf_counter() - t_start) * 1000
        summary.workflow_latency_ms = total_latency
        self.metrics.record_agent_execution("coordinator", total_latency)

        yield ChatSSEEvent(
            event_type="done",
            agent_role=AgentRole.SUMMARY,
            content=summary.answer,
            metadata={
                "summary_id": summary.summary_id,
                "confidence": summary.confidence,
                "total_latency_ms": total_latency,
                "expert_count": len(expert_outputs),
                "citations": summary.citations,
                "token_usage": summary.token_usage,
            },
        )

    async def _execute_expert_task(
        self,
        task: AgentTask,
        request: ChatRequest,
    ) -> ExpertOutput:
        """Execute a single expert task, with retry logic."""
        for attempt in range(self.MAX_RETRIES + 1):
            try:
                result = await self.expert.analyze(
                    task=task,
                    original_query=request.query,
                    knowledge_base_ids=request.knowledge_base_ids,
                )
                return result
            except Exception as e:
                if attempt < self.MAX_RETRIES:
                    logger.warning(f"Expert retry {attempt + 1}/{self.MAX_RETRIES}: {e}")
                    await asyncio.sleep(1)
                else:
                    raise

    def _fallback_summary(self, expert_outputs: list[ExpertOutput]) -> str:
        """Generate a simple fallback summary when summarizer fails."""
        if not expert_outputs:
            return "I was unable to generate an answer due to processing issues. Please try again."

        parts = []
        for eo in expert_outputs:
            if eo.confidence > 0.3:
                parts.append(f"**{eo.domain}**: {eo.analysis[:500]}")
        return "\n\n".join(parts) if parts else expert_outputs[0].analysis


# ─── Standalone execution (non-streaming) ─────────────────────────────────────

async def execute_workflow_sync(
    coordinator: CoordinatorAgent,
    request: ChatRequest,
) -> SummaryOutput:
    """
    Execute the full workflow and return the final summary (non-streaming).
    Useful for API endpoints that don't need SSE.
    """
    summary: Optional[SummaryOutput] = None
    async for event in coordinator.execute(request):
        if event.event_type == "done":
            # The content is the answer, but we need the full SummaryOutput
            pass
    return summary
