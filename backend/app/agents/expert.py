"""
Expert Agent — domain-specific analysis with retrieval-augmented reasoning.

Each Expert agent:
1. Performs retrieval (vector + keyword + graph) for its sub-queries
2. Analyzes retrieved context against the query
3. Generates a structured analysis with citations
4. Returns confidence-scored output
"""

from __future__ import annotations

import time
from typing import Any, Optional

from loguru import logger

from app.models.schemas import (
    AgentRole,
    AgentTask,
    ExpertOutput,
    RetrievalQuery,
    RetrievalSource,
    RetrievalResult,
)
from app.monitoring.metrics import get_metrics_collector


EXPERT_SYSTEM_PROMPT = """You are an Expert Agent in a multi-agent RAG system. Your role is to provide specialized, evidence-based analysis using retrieved documents.

## Guidelines
1. Base your analysis ONLY on the retrieved context provided below.
2. If the context does not contain enough information, explicitly state this limitation.
3. Cite specific sources when making claims (use [chunk_id] or page references).
4. Be thorough but concise — focus on the most relevant information.
5. Assign a confidence score (0.0-1.0) based on:
   - 1.0: Direct answer found in multiple quality sources
   - 0.7: Good evidence but some gaps
   - 0.5: Partial answer, significant gaps
   - 0.3: Very limited evidence
   - 0.0: No relevant information found

## Domain Expertise
Your current domain is: {domain}

{domain_instructions}

## Output Format
Output ONLY a JSON object:
{{
  "analysis": "Your detailed expert analysis with citations",
  "citations": ["chunk_id_1", "chunk_id_2"],
  "confidence": 0.0,
  "limitations": "Any limitations or caveats"
}}
"""

DOMAIN_INSTRUCTIONS = {
    "code": "Focus on code structure, logic, potential bugs, and best practices. Extract and explain relevant code snippets.",
    "math": "Focus on formulas, theorems, derivations, and mathematical correctness. Preserve LaTeX notation.",
    "data_analysis": "Focus on data patterns, trends, statistical significance, and actionable insights from tables/charts.",
    "general": "Provide balanced analysis of concepts, facts, and relationships in the retrieved content.",
    "document": "Focus on document structure, key sections, and relationships between document parts.",
}


class ExpertAgent:
    """
    Domain expert agent with retrieval-augmented analysis.

    Each instance can be configured for a specific domain.
    Multiple Expert agents run sequentially under the Coordinator.
    """

    def __init__(
        self,
        llm_service=None,
        embedding_service=None,
        retrieval_orchestrator=None,
    ):
        self._llm = llm_service
        self._embedding = embedding_service
        self._retrieval = retrieval_orchestrator
        self.metrics = get_metrics_collector()
        self.role = AgentRole.EXPERT

    async def analyze(
        self,
        task: AgentTask,
        original_query: str,
        knowledge_base_ids: Optional[list[str]] = None,
    ) -> ExpertOutput:
        """
        Execute expert analysis for a task.

        Steps:
        1. Retrieve relevant context (parallel triple-path)
        2. Analyze with domain-specific LLM prompt
        3. Return structured ExpertOutput

        Args:
            task: The AgentTask to execute.
            original_query: The original user query.
            knowledge_base_ids: Optional KB IDs for multi-KB retrieval.

        Returns:
            ExpertOutput with analysis, citations, and confidence.
        """
        t0 = time.perf_counter()
        domain = task.context.get("domain", "general")
        expert_name = task.context.get("expert_name", f"expert_{domain}")
        sub_queries = task.context.get("sub_queries", [original_query])

        logger.info(f"Expert [{expert_name}]: analyzing {len(sub_queries)} sub-queries")

        # ── Step 1: Retrieval ───────────────────────────────────────────
        all_results: list[RetrievalResult] = []
        for sub_query in sub_queries:
            retrieval_query = RetrievalQuery(
                query_text=sub_query,
                top_k=task.context.get("retrieval_config", {}).get("top_k", 100),
                score_threshold=task.context.get("retrieval_config", {}).get("score_threshold", 0.7),
                sources=[
                    RetrievalSource.VECTOR,
                    RetrievalSource.KEYWORD,
                    RetrievalSource.GRAPH,
                ],
                enable_rerank=True,
            )

            if self._retrieval and self._embedding:
                if knowledge_base_ids:
                    response = await self._retrieval.multi_kb_retrieve(
                        retrieval_query,
                        knowledge_base_ids,
                        self._embedding.embed_query,
                    )
                else:
                    response = await self._retrieval.retrieve(
                        retrieval_query,
                        self._embedding.embed_query,
                    )
                all_results.extend(response.results)

        # Deduplicate by chunk_id
        seen = set()
        unique_results = []
        for r in all_results:
            if r.chunk_id not in seen:
                seen.add(r.chunk_id)
                unique_results.append(r)
        all_results = unique_results

        retrieval_latency = (time.perf_counter() - t0) * 1000
        self.metrics.record_agent_execution(f"expert_{domain}_retrieval", retrieval_latency)

        # ── Step 2: LLM Analysis ────────────────────────────────────────
        t_analysis = time.perf_counter()

        if self._llm:
            analysis, citations, confidence = await self._llm_analyze(
                domain=domain,
                original_query=original_query,
                task_description=task.description,
                context_results=all_results,
            )
        else:
            # No LLM — return retrieved content directly
            analysis = self._no_llm_analysis(all_results, original_query)
            citations = [r.chunk_id for r in all_results[:5]]
            confidence = 0.5 if all_results else 0.0

        analysis_latency = (time.perf_counter() - t_analysis) * 1000
        self.metrics.record_agent_execution(f"expert_{domain}_analysis", analysis_latency)

        total_latency = (time.perf_counter() - t0) * 1000
        self.metrics.record_agent_execution(self.role.value, total_latency)

        logger.info(
            f"Expert [{expert_name}]: done in {total_latency:.0f}ms "
            f"(retrieval: {retrieval_latency:.0f}ms, analysis: {analysis_latency:.0f}ms, "
            f"confidence: {confidence:.2f})"
        )

        return ExpertOutput(
            expert_id=task.task_id,
            expert_name=expert_name,
            domain=domain,
            analysis=analysis,
            citations=citations,
            confidence=confidence,
            retrieval_results=all_results[:20],
        )

    async def _llm_analyze(
        self,
        domain: str,
        original_query: str,
        task_description: str,
        context_results: list[RetrievalResult],
    ) -> tuple[str, list[str], float]:
        """Use LLM for domain-specific analysis."""
        import json

        # Build context from retrieval results
        context_parts = []
        for i, r in enumerate(context_results[:30]):  # Top 30 chunks
            context_parts.append(
                f"[{i+1}] (chunk: {r.chunk_id}, score: {r.score:.3f}, "
                f"source: {r.source.value})\n{r.content[:1500]}"
            )
        context_text = "\n\n---\n\n".join(context_parts)

        # Build domain instructions
        domain_instructions = DOMAIN_INSTRUCTIONS.get(domain, DOMAIN_INSTRUCTIONS["general"])

        # System prompt
        system_prompt = EXPERT_SYSTEM_PROMPT.format(
            domain=domain,
            domain_instructions=domain_instructions,
        )

        user_prompt = f"""## Original User Query
{original_query}

## Your Task
{task_description}

## Retrieved Context
{context_text if context_text else 'No relevant context found in knowledge base.'}

## Instructions
Analyze the retrieved context and provide your expert analysis. If the context is insufficient, state this clearly and explain what information would be needed."""

        try:
            response = await self._llm.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.1,
                max_tokens=2048,
            )

            # Parse JSON
            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]

            data = json.loads(cleaned)
            return (
                data.get("analysis", "Analysis unavailable"),
                data.get("citations", []),
                float(data.get("confidence", 0.5)),
            )

        except Exception as e:
            logger.warning(f"Expert LLM analysis failed: {e}")
            # Fallback: extract key passages
            fallback = self._no_llm_analysis(context_results, original_query)
            citations = [r.chunk_id for r in context_results[:5]]
            return fallback, citations, 0.3

    def _no_llm_analysis(
        self,
        results: list[RetrievalResult],
        query: str,
    ) -> str:
        """Fallback analysis when no LLM is available."""
        if not results:
            return (
                f"No relevant information found for query: '{query}'. "
                "The knowledge base may not contain data related to this topic."
            )

        parts = [f"Retrieved {len(results)} relevant passages:\n"]
        for i, r in enumerate(results[:10]):
            parts.append(f"**Source {i+1}** (score: {r.score:.3f}, type: {r.source.value})")
            parts.append(f"> {r.content[:500]}")
            parts.append("")

        return "\n".join(parts)
