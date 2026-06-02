"""
Summary Agent — synthesizes expert outputs into a final answer.

The Summary agent is the last agent in the workflow. It:
1. Receives all ExpertOutput objects
2. Cross-references findings across experts
3. Resolves contradictions between experts
4. Generates a cohesive, cited final answer
5. Provides confidence scoring and reasoning steps
"""

from __future__ import annotations

import time
from typing import Any, Optional

from loguru import logger

from app.models.schemas import (
    AgentRole,
    WorkflowPlan,
    ExpertOutput,
    SummaryOutput,
)
from app.monitoring.metrics import get_metrics_collector


SUMMARY_SYSTEM_PROMPT = """You are a Summary Agent in a multi-agent RAG system. Your role is to synthesize findings from multiple expert agents into a comprehensive, accurate answer.

## Guidelines
1. Integrate all expert contributions — don't just list them.
2. Resolve contradictions: if experts disagree, explain both views and weigh evidence.
3. Structure your answer logically:
   - Direct answer first (1-2 sentences)
   - Supporting details and evidence
   - Nuances, caveats, or limitations
   - Follow-up suggestions if relevant
4. Include inline citations using [source_id] format.
5. Be honest about uncertainty — the user deserves to know confidence levels.
6. Use clear formatting: markdown for structure, code blocks for code.

## Quality Standards
- Every factual claim must be traceable to an expert contribution.
- Prefer well-cited expert findings over weakly-supported ones.
- If overall confidence is low (<0.5), explicitly warn the user.
"""


class SummaryAgent:
    """
    Summary agent that synthesizes multi-expert outputs into a final answer.

    Performs:
    - Multi-expert output aggregation
    - Contradiction detection and resolution
    - Cohesive answer generation
    - Confidence calibration
    """

    def __init__(self, llm_service=None):
        self._llm = llm_service
        self.metrics = get_metrics_collector()
        self.role = AgentRole.SUMMARY

    async def summarize(
        self,
        original_query: str,
        expert_outputs: list[ExpertOutput],
        plan: WorkflowPlan,
    ) -> SummaryOutput:
        """
        Synthesize expert outputs into a final answer.

        Args:
            original_query: The original user query.
            expert_outputs: All expert analysis results.
            plan: The original workflow plan.

        Returns:
            SummaryOutput with the final answer and metadata.
        """
        t0 = time.perf_counter()

        if not expert_outputs:
            return SummaryOutput(
                original_query=original_query,
                answer="No expert analysis was available to answer this query. Please check your knowledge base or try rephrasing.",
                confidence=0.0,
            )

        logger.info(
            f"Summary agent: synthesizing {len(expert_outputs)} expert outputs "
            f"(domains: {[e.domain for e in expert_outputs]})"
        )

        if self._llm:
            answer, reasoning, citations, confidence, token_usage = await self._llm_summarize(
                original_query, expert_outputs
            )
        else:
            answer = self._rule_summarize(expert_outputs)
            reasoning = [f"Analyzed {e.domain} domain" for e in expert_outputs]
            citations = [c for e in expert_outputs for c in e.citations]
            confidence = sum(e.confidence for e in expert_outputs) / max(len(expert_outputs), 1)
            token_usage = {}

        elapsed = (time.perf_counter() - t0) * 1000
        self.metrics.record_agent_execution(self.role.value, elapsed)

        logger.info(f"Summary agent: done in {elapsed:.0f}ms (confidence: {confidence:.2f})")

        return SummaryOutput(
            original_query=original_query,
            answer=answer,
            reasoning_steps=reasoning,
            expert_contributions=expert_outputs,
            citations=citations,
            confidence=confidence,
            token_usage=token_usage,
        )

    async def _llm_summarize(
        self,
        original_query: str,
        expert_outputs: list[ExpertOutput],
    ) -> tuple[str, list[str], list[str], float, dict]:
        """Use LLM for summary synthesis."""
        import json

        # Build expert contributions context
        expert_context_parts = []
        all_citations = []
        for i, eo in enumerate(expert_outputs):
            expert_context_parts.append(
                f"### Expert {i+1}: {eo.expert_name} (Domain: {eo.domain})\n"
                f"Confidence: {eo.confidence:.2f}\n"
                f"Citations: {eo.citations}\n\n"
                f"{eo.analysis}\n"
            )
            all_citations.extend(eo.citations)

        # Detect contradictions for the prompt
        contradiction_note = ""
        if len(expert_outputs) > 1:
            confidences = [e.confidence for e in expert_outputs]
            if max(confidences) - min(confidences) > 0.5:
                contradiction_note = (
                    "Note: There is significant confidence disparity between experts. "
                    "Consider which findings are better supported by citations."
                )

        user_prompt = f"""## Original User Query
{original_query}

## Task Complexity
{plan.estimated_complexity}

{contradiction_note}

## Expert Contributions
{''.join(expert_context_parts)}

## Instructions
Synthesize these expert findings into a comprehensive, well-structured answer.
Output ONLY a JSON object:
{{
  "answer": "Your full synthesized answer with markdown formatting and inline citations",
  "reasoning_steps": ["step 1", "step 2", "..."],
  "citations": ["citation_id_1", "..."],
  "confidence": 0.0
}}"""

        try:
            response = await self._llm.generate(
                system_prompt=SUMMARY_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.2,
                max_tokens=3072,
            )

            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]

            data = json.loads(cleaned)

            return (
                data.get("answer", "Failed to generate summary."),
                data.get("reasoning_steps", []),
                data.get("citations", all_citations),
                float(data.get("confidence", 0.5)),
                {},
            )

        except Exception as e:
            logger.warning(f"LLM summarization failed: {e}")
            return (
                self._rule_summarize(expert_outputs),
                [f"Analyzed {e.domain} domain" for e in expert_outputs],
                all_citations,
                sum(e.confidence for e in expert_outputs) / max(len(expert_outputs), 1),
                {},
            )

    def _rule_summarize(self, expert_outputs: list[ExpertOutput]) -> str:
        """Rule-based summary fallback."""
        parts = ["# Answer Synthesis\n"]

        # Sort by confidence
        sorted_experts = sorted(expert_outputs, key=lambda e: e.confidence, reverse=True)

        for i, eo in enumerate(sorted_experts):
            confidence_label = (
                "🟢 High confidence" if eo.confidence >= 0.7
                else "🟡 Medium confidence" if eo.confidence >= 0.4
                else "🔴 Low confidence"
            )
            parts.append(f"## {eo.domain.title()} Analysis ({confidence_label}: {eo.confidence:.0%})\n")
            parts.append(eo.analysis)
            parts.append(f"\n*Sources: {', '.join(eo.citations[:5])}*\n")

        # Add overall assessment
        avg_confidence = sum(e.confidence for e in expert_outputs) / max(len(expert_outputs), 1)
        parts.append(f"\n---\n**Overall confidence: {avg_confidence:.0%}**")

        if avg_confidence < 0.5:
            parts.append("\n> ⚠️ Low confidence: The knowledge base may not fully cover this topic. "
                         "Consider uploading more relevant documents or rephrasing your query.")

        return "\n".join(parts)
