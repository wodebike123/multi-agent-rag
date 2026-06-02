"""
Planner Agent — decomposes user queries into executable sub-tasks.

The Planner is the first agent in the workflow. It:
1. Analyzes the user query for intent, scope, and complexity.
2. Decomposes complex queries into sub-questions.
3. Determines which expert domains are needed.
4. Creates a WorkflowPlan with ordered AgentTasks.
"""

from __future__ import annotations

import json
import time
from typing import Any, Optional

from loguru import logger

from app.models.schemas import (
    AgentRole,
    AgentTask,
    AgentStatus,
    WorkflowPlan,
    ChatRequest,
)
from app.monitoring.metrics import get_metrics_collector


# Planning prompt template
PLANNER_SYSTEM_PROMPT = """You are a Planner Agent in a multi-agent RAG (Retrieval-Augmented Generation) system. Your job is to decompose user queries into executable sub-tasks that will be handled by expert agents.

## Your Workflow
1. Analyze the user query for:
   - Intent: What does the user really want to know?
   - Scope: Is this a single question or a multi-faceted research task?
   - Complexity: low (single fact), medium (comparison/synthesis), high (deep research)
   - Required domains: Which knowledge areas are involved? (e.g., code, math, general, data_analysis)

2. Decompose into sub-tasks. Each sub-task should:
   - Be independently answerable
   - Map to a specific domain/expert
   - Have clear success criteria
   - Include the specific retrieval queries needed

3. Order sub-tasks logically:
   - Factual lookups first
   - Analysis/synthesis later
   - Cross-referencing last

## Output Format
Output ONLY a JSON object with this structure:
{
  "reasoning": "Brief explanation of your decomposition strategy",
  "estimated_complexity": "low|medium|high",
  "tasks": [
    {
      "description": "What this task should accomplish",
      "assigned_to": "expert",
      "domain": "general|code|math|data_analysis|document",
      "priority": 0,
      "context": {
        "sub_queries": ["specific query 1", "specific query 2"],
        "retrieval_config": {"top_k": 100, "score_threshold": 0.7},
        "expected_output": "Description of expected expert output"
      },
      "dependencies": []
    }
  ]
}
"""


class PlannerAgent:
    """
    Planner agent that decomposes user queries into structured task plans.

    Uses LLM reasoning to:
    - Understand query intent and complexity
    - Identify required expert domains
    - Generate ordered sub-task decomposition
    """

    def __init__(self, llm_service=None):
        self._llm = llm_service
        self.metrics = get_metrics_collector()
        self.role = AgentRole.PLANNER

    async def plan(self, request: ChatRequest) -> WorkflowPlan:
        """
        Generate a workflow plan from a user query.

        Args:
            request: The chat request with user query.

        Returns:
            WorkflowPlan with ordered tasks.
        """
        t0 = time.perf_counter()
        logger.info(f"Planner: analyzing query '{request.query[:100]}...'")

        if self._llm:
            plan = await self._llm_plan(request)
        else:
            plan = self._rule_plan(request)

        elapsed = (time.perf_counter() - t0) * 1000
        self.metrics.record_agent_execution(self.role.value, elapsed)

        logger.info(
            f"Planner: generated {len(plan.tasks)} tasks "
            f"(complexity: {plan.estimated_complexity}) in {elapsed:.0f}ms"
        )

        return plan

    async def _llm_plan(self, request: ChatRequest) -> WorkflowPlan:
        """LLM-based planning."""
        user_prompt = f"""User Query: {request.query}

Knowledge Bases Available: {request.knowledge_base_ids if request.knowledge_base_ids else 'default'}
Deep Research Mode: {request.enable_deep_research}
Max Experts: {request.max_experts}

Generate a task decomposition plan."""

        try:
            response = await self._llm.generate(
                system_prompt=PLANNER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=2000,
            )

            # Parse JSON
            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]

            data = json.loads(cleaned)

            # Build tasks
            tasks = []
            for i, task_data in enumerate(data.get("tasks", [])):
                tasks.append(AgentTask(
                    description=task_data["description"],
                    assigned_to=AgentRole.EXPERT,
                    context={
                        **task_data.get("context", {}),
                        "domain": task_data.get("domain", "general"),
                        "expert_name": f"expert_{task_data.get('domain', 'general')}",
                    },
                    priority=task_data.get("priority", 0),
                    dependencies=task_data.get("dependencies", []),
                ))

            # If no tasks, create default
            if not tasks:
                tasks.append(AgentTask(
                    description=f"Answer the user query: {request.query}",
                    assigned_to=AgentRole.EXPERT,
                    context={
                        "domain": "general",
                        "sub_queries": [request.query],
                        "retrieval_config": {"top_k": 100, "score_threshold": 0.7},
                    },
                    priority=0,
                ))

            return WorkflowPlan(
                original_query=request.query,
                tasks=tasks,
                reasoning=data.get("reasoning", ""),
                estimated_complexity=data.get("estimated_complexity", "medium"),
            )

        except Exception as e:
            logger.warning(f"LLM planning failed: {e}, falling back to rule-based")
            return self._rule_plan(request)

    def _rule_plan(self, request: ChatRequest) -> WorkflowPlan:
        """Rule-based planning fallback."""
        query = request.query
        query_lower = query.lower()

        # Detect domains from keywords
        domains = set()
        code_keywords = ["code", "function", "class", "bug", "error", "api", "import",
                         "python", "javascript", "typescript", "react", "node"]
        math_keywords = ["formula", "equation", "theorem", "calculate", "math",
                         "statistics", "probability", "证明"]
        data_keywords = ["data", "analysis", "chart", "trend", "statistics", "metric",
                         "compare", "table", "csv", "excel"]

        for kw in code_keywords:
            if kw in query_lower:
                domains.add("code")
                break
        for kw in math_keywords:
            if kw in query_lower:
                domains.add("math")
                break
        for kw in data_keywords:
            if kw in query_lower:
                domains.add("data_analysis")
                break
        if not domains:
            domains.add("general")

        # Create tasks
        tasks = []
        for i, domain in enumerate(domains):
            tasks.append(AgentTask(
                description=f"Analyze query from {domain} perspective: {query}",
                assigned_to=AgentRole.EXPERT,
                context={
                    "domain": domain,
                    "expert_name": f"expert_{domain}",
                    "sub_queries": [query],
                    "retrieval_config": {"top_k": 100, "score_threshold": 0.7},
                    "expected_output": f"Expert analysis from {domain} perspective",
                },
                priority=0,
                dependencies=[],
            ))

        # For deep research, add cross-reference task
        if request.enable_deep_research and len(tasks) > 1:
            tasks.append(AgentTask(
                description="Cross-reference findings across domains and identify connections",
                assigned_to=AgentRole.EXPERT,
                context={
                    "domain": "general",
                    "expert_name": "expert_cross_reference",
                    "sub_queries": ["cross-reference findings"],
                    "expected_output": "Connection analysis between domain findings",
                },
                priority=1,
                dependencies=[t.task_id for t in tasks],
            ))

        complexity = "high" if len(tasks) > 2 else ("medium" if len(tasks) > 1 else "low")

        return WorkflowPlan(
            original_query=query,
            tasks=tasks,
            reasoning=f"Rule-based decomposition: detected domains={domains}",
            estimated_complexity=complexity,
        )
