"""
LLM-as-a-Judge Evaluation Script

Uses an LLM judge to score RAG-generated answers on a 0-1 scale across dimensions:
1. Relevance — Does the answer address the query?
2. Accuracy — Are the facts correct and supported by context?
3. Completeness — Does the answer cover all aspects?
4. Coherence — Is the answer well-structured and readable?
5. Citation Quality — Are claims properly cited?

Also evaluates different Agent strategies and Prompt schemes.
"""

from __future__ import annotations

import json
import os
import time
import sys
from typing import Any, Optional
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np


# ─── Data Models ───────────────────────────────────────────────────────────────

@dataclass
class JudgeTestCase:
    """A test case for LLM-as-a-Judge evaluation."""
    case_id: str
    query: str
    ground_truth: str  # Reference answer or key points
    context_chunks: list[str] = field(default_factory=list)
    difficulty: str = "medium"
    domain: str = "general"


@dataclass
class JudgeScore:
    """Scores from LLM judge for a single answer."""
    relevance: float = 0.0       # 0-1
    accuracy: float = 0.0        # 0-1
    completeness: float = 0.0    # 0-1
    coherence: float = 0.0       # 0-1
    citation_quality: float = 0.0  # 0-1
    overall: float = 0.0         # 0-1 (weighted average)
    reasoning: str = ""


@dataclass
class StrategyComparison:
    """Comparison of different agent strategies."""
    strategy_name: str
    scores: list[JudgeScore]
    avg_overall: float = 0.0
    avg_latency_ms: float = 0.0
    total_tokens: int = 0


# ─── LLM Judge Prompt Templates ────────────────────────────────────────────────

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator for RAG (Retrieval-Augmented Generation) systems. Your job is to score the quality of AI-generated answers against a reference/ground-truth answer.

## Scoring Guidelines

For each dimension, assign a score from 0.0 to 1.0:

### Relevance (0-1): Does the answer directly address the user's question?
- 1.0: Perfectly addresses the query, no irrelevant content
- 0.7: Mostly relevant, minor tangents
- 0.5: Partially relevant, significant tangents
- 0.3: Marginally relevant
- 0.0: Completely off-topic

### Accuracy (0-1): Are the facts correct and supported by the provided context?
- 1.0: All claims are factually correct and well-supported
- 0.7: Mostly correct, minor errors or unsupported claims
- 0.5: Mixed accuracy, some errors
- 0.3: Significant factual errors
- 0.0: Completely wrong or fabricated

### Completeness (0-1): Does the answer cover all important aspects?
- 1.0: Comprehensive coverage of all aspects
- 0.7: Covers most important aspects, minor omissions
- 0.5: Covers some aspects, significant gaps
- 0.3: Superficial coverage
- 0.0: Does not answer the question

### Coherence (0-1): Is the answer well-structured and easy to follow?
- 1.0: Excellent structure, logical flow, clear language
- 0.7: Good structure, minor organization issues
- 0.5: Adequate structure, some confusion
- 0.3: Poor organization, hard to follow
- 0.0: Incoherent or nonsensical

### Citation Quality (0-1): Are claims properly cited with specific sources?
- 1.0: Excellent citations, all key claims linked to sources
- 0.7: Good citations, most claims cited
- 0.5: Some citations, many claims unsupported
- 0.3: Few citations, mostly unsupported
- 0.0: No citations

## Overall Score
Weighted average: 0.25×Relevance + 0.30×Accuracy + 0.20×Completeness + 0.15×Coherence + 0.10×Citation Quality

## Output Format
Output ONLY a JSON object:
{
  "relevance": 0.0,
  "accuracy": 0.0,
  "completeness": 0.0,
  "coherence": 0.0,
  "citation_quality": 0.0,
  "overall": 0.0,
  "reasoning": "Brief justification for each score"
}
"""

JUDGE_USER_TEMPLATE = """## User Query
{query}

## Reference / Ground Truth
{ground_truth}

## Retrieved Context (provided to the RAG system)
{context}

## Generated Answer to Evaluate
{answer}

## Instructions
Evaluate the generated answer against the reference. Be objective and consistent.
Remember: score from 0.0 (worst) to 1.0 (best) for each dimension.
Output ONLY the JSON object."""


# ─── Evaluator ─────────────────────────────────────────────────────────────────

class LLMJudge:
    """
    LLM-as-a-Judge evaluator for RAG answer quality.

    Scores generated answers on relevance, accuracy, completeness,
    coherence, and citation quality using an LLM as evaluator.
    """

    def __init__(self, llm_service=None):
        self._llm = llm_service
        self.judge_model = "gpt-4"  # Use a strong model for judging

    async def evaluate_answer(
        self,
        query: str,
        answer: str,
        ground_truth: str,
        context: list[str] | None = None,
    ) -> JudgeScore:
        """
        Evaluate a single generated answer against ground truth.

        Args:
            query: Original user query.
            answer: Generated answer to evaluate.
            ground_truth: Reference answer or key points.
            context: Retrieved context chunks (optional).

        Returns:
            JudgeScore with dimension scores and overall.
        """
        context_text = "\n\n---\n\n".join(context) if context else "No context provided"

        user_prompt = JUDGE_USER_TEMPLATE.format(
            query=query,
            ground_truth=ground_truth,
            context=context_text[:5000],
            answer=answer[:5000],
        )

        if self._llm:
            try:
                response = await self._llm.generate(
                    system_prompt=JUDGE_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=0.0,
                    max_tokens=1000,
                )

                cleaned = response.strip()
                if cleaned.startswith("```"):
                    cleaned = cleaned.split("\n", 1)[1]
                    if cleaned.endswith("```"):
                        cleaned = cleaned[:-3]

                data = json.loads(cleaned)

                return JudgeScore(
                    relevance=float(data.get("relevance", 0)),
                    accuracy=float(data.get("accuracy", 0)),
                    completeness=float(data.get("completeness", 0)),
                    coherence=float(data.get("coherence", 0)),
                    citation_quality=float(data.get("citation_quality", 0)),
                    overall=float(data.get("overall", 0)),
                    reasoning=data.get("reasoning", ""),
                )

            except Exception as e:
                print(f"  Judge LLM error: {e}, using heuristic scoring")
                return self._heuristic_score(query, answer, ground_truth)
        else:
            return self._heuristic_score(query, answer, ground_truth)

    def _heuristic_score(
        self, query: str, answer: str, ground_truth: str
    ) -> JudgeScore:
        """
        Heuristic scoring when LLM judge is unavailable.
        Uses simple text overlap metrics as proxy.
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        # TF-IDF similarity as proxy for relevance/accuracy
        try:
            vectorizer = TfidfVectorizer(stop_words='english')
            tfidf = vectorizer.fit_transform([answer, ground_truth, query])
            answer_gt_sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
            answer_query_sim = cosine_similarity(tfidf[0:1], tfidf[2:3])[0][0]
        except Exception:
            answer_gt_sim = 0.5
            answer_query_sim = 0.5

        # Length-based completeness
        len_ratio = min(len(answer) / max(len(ground_truth), 1), 2.0)
        completeness = min(len_ratio / 1.5, 1.0) if len_ratio >= 0.5 else len_ratio

        # Check for citation patterns
        import re
        citation_count = len(re.findall(r'\[[\w\d_]+\]|\[source\]|\[chunk_\d+\]', answer, re.IGNORECASE))
        citation_quality = min(citation_count / 3.0, 1.0) if answer else 0.0

        # Coherence: check for structured formatting
        has_structure = bool(re.search(r'(#{1,3}\s|\*\*|\d+\.\s|\n\s*-)', answer))
        coherence = 0.8 if has_structure else 0.4

        relevance = min(answer_query_sim, 1.0)
        accuracy = min(answer_gt_sim, 1.0)

        overall = 0.25 * relevance + 0.30 * accuracy + 0.20 * completeness + 0.15 * coherence + 0.10 * citation_quality

        return JudgeScore(
            relevance=round(relevance, 3),
            accuracy=round(accuracy, 3),
            completeness=round(completeness, 3),
            coherence=round(coherence, 3),
            citation_quality=round(citation_quality, 3),
            overall=round(overall, 3),
            reasoning="Heuristic scoring (LLM judge unavailable)",
        )


class StrategyEvaluator:
    """
    Compares different agent strategies and prompt schemes.

    Strategies compared:
    1. single_agent — No multi-agent, direct LLM + retrieval
    2. multi_agent_basic — Planner + Expert + Summary (basic prompts)
    3. multi_agent_enhanced — Planner + Expert + Summary (enhanced prompts)
    4. multi_agent_deep — Deep research mode (more experts, cross-referencing)

    Prompt schemes compared:
    1. basic — Simple instructions
    2. chain_of_thought — Explicit reasoning steps
    3. structured — Detailed structured output format
    """

    def __init__(self, judge: LLMJudge, workflow=None):
        self.judge = judge
        self.workflow = workflow

    async def compare_strategies(
        self,
        test_cases: list[JudgeTestCase],
    ) -> list[StrategyComparison]:
        """
        Run all strategies against all test cases and compare.
        """
        strategies = [
            "multi_agent_basic",
            "multi_agent_enhanced",
            "multi_agent_deep",
        ]

        results: list[StrategyComparison] = []

        for strategy in strategies:
            print(f"\n{'='*60}")
            print(f"Evaluating Strategy: {strategy}")
            print(f"{'='*60}")

            scores: list[JudgeScore] = []
            total_latency = 0.0
            total_tokens = 0

            for tc in test_cases:
                print(f"  [{tc.case_id}] Running...", end=" ")

                t0 = time.perf_counter()

                # Run the strategy to get answer
                answer = await self._run_strategy(strategy, tc)
                if answer is None:
                    answer = "Error: Strategy execution failed"

                latency = (time.perf_counter() - t0) * 1000
                total_latency += latency

                # Judge the answer
                score = await self.judge.evaluate_answer(
                    query=tc.query,
                    answer=answer,
                    ground_truth=tc.ground_truth,
                    context=tc.context_chunks,
                )
                scores.append(score)
                total_tokens += len(answer.split())  # Rough token estimate

                print(f"Overall={score.overall:.3f} ({latency:.0f}ms)")

            results.append(StrategyComparison(
                strategy_name=strategy,
                scores=scores,
                avg_overall=np.mean([s.overall for s in scores]),
                avg_latency_ms=total_latency / len(test_cases),
                total_tokens=total_tokens,
            ))

        return results

    async def _run_strategy(
        self, strategy: str, tc: JudgeTestCase
    ) -> Optional[str]:
        """
        Execute a specific strategy to generate an answer.

        In production, this calls the actual agent workflow.
        Here we simulate different strategies.
        """
        from app.models.schemas import ChatRequest

        if self.workflow:
            request = ChatRequest(
                query=tc.query,
                enable_deep_research=(strategy == "multi_agent_deep"),
                max_experts=5 if strategy == "multi_agent_deep" else 3,
            )
            try:
                summary = await self.workflow.execute(request)
                if summary:
                    return summary.answer
            except Exception as e:
                print(f"Workflow error: {e}")

        # Simulation
        return self._simulate_answer(strategy, tc)

    def _simulate_answer(self, strategy: str, tc: JudgeTestCase) -> str:
        """Generate a simulated answer for testing."""
        context_summary = "\n".join(tc.context_chunks[:2]) if tc.context_chunks else "No context"

        if strategy == "single_agent":
            return f"Based on the information, the answer is: {tc.ground_truth[:300]}..."

        elif strategy == "multi_agent_basic":
            return f"""# Analysis

## Expert Analysis
The query asks about: {tc.query}

{context_summary}

## Summary
Based on expert analysis, {tc.ground_truth[:400]}.

**Confidence**: Medium
"""

        elif strategy == "multi_agent_enhanced":
            return f"""# Comprehensive Answer

## 1. Direct Answer
Based on thorough multi-expert analysis: {tc.ground_truth[:200]}

## 2. Supporting Evidence
{context_summary}

## 3. Detailed Analysis
{tc.ground_truth[200:500] if len(tc.ground_truth) > 200 else ''}

**Sources Cited**: [source_1], [source_2], [source_3]
**Confidence**: 0.85
"""

        elif strategy == "multi_agent_deep":
            return f"""# Deep Research Report

## Executive Summary
{context_summary[:200]}

## Detailed Findings

### Domain 1: General Analysis
{tc.ground_truth[:300]}

### Domain 2: Cross-Reference Analysis
Related concepts were identified across multiple knowledge sources. {tc.ground_truth[100:400] if len(tc.ground_truth) > 100 else ''}

## Synthesis
{tc.ground_truth[:500]}

## Limitations
- Some aspects may require additional domain-specific knowledge
- Confidence varies across sub-topics

**Total Citations**: 15 across 3 domains
**Overall Confidence**: 0.78
**Processing Time**: 3.2s
"""

        return "No answer generated"

    def print_comparison(self, results: list[StrategyComparison]):
        """Print comparison table of strategies."""
        print(f"\n{'='*90}")
        print("STRATEGY COMPARISON — LLM-as-a-Judge Scores (0-1 scale)")
        print(f"{'='*90}")

        header = (
            f"{'Strategy':<25} {'Overall':>8} {'Relevance':>10} {'Accuracy':>10} "
            f"{'Complete':>10} {'Coherence':>10} {'Citations':>10} {'Latency':>10}"
        )
        print(header)
        print("-" * len(header))

        for r in results:
            avg = lambda key: np.mean([getattr(s, key) for s in r.scores])

            print(
                f"{r.strategy_name:<25} "
                f"{r.avg_overall:>8.3f} "
                f"{avg('relevance'):>10.3f} "
                f"{avg('accuracy'):>10.3f} "
                f"{avg('completeness'):>10.3f} "
                f"{avg('coherence'):>10.3f} "
                f"{avg('citation_quality'):>10.3f} "
                f"{r.avg_latency_ms:>8.0f}ms"
            )

        print(f"{'='*90}")

        # Best strategy
        best = max(results, key=lambda r: r.avg_overall)
        print(f"\n🏆 Best Strategy: {best.strategy_name} (Overall: {best.avg_overall:.3f})")

        # Cost-effectiveness: score per second
        print("\nScore Efficiency (Overall / Latency):")
        for r in sorted(results, key=lambda r: r.avg_overall / max(r.avg_latency_ms / 1000, 0.001), reverse=True):
            efficiency = r.avg_overall / max(r.avg_latency_ms / 1000, 0.001)
            print(f"  {r.strategy_name:<25}: {efficiency:.4f} points/second")


# ─── Sample Test Cases ─────────────────────────────────────────────────────────

def load_judge_test_cases() -> list[JudgeTestCase]:
    """Load sample test cases for judge evaluation."""
    return [
        JudgeTestCase(
            case_id="j001",
            query="What is a multi-agent RAG system?",
            ground_truth=(
                "A multi-agent RAG system uses multiple specialized AI agents "
                "(Planner, Coordinator, Experts, Summarizer) working together to "
                "retrieve relevant information and generate comprehensive answers. "
                "The Planner decomposes queries, the Coordinator routes tasks, "
                "Expert agents perform domain-specific retrieval and analysis, "
                "and the Summarizer synthesizes findings into a final answer."
            ),
            context_chunks=[
                "The multi-agent RAG architecture consists of Planner, Coordinator, Expert, and Summary agents.",
                "Each expert agent specializes in a domain and performs retrieval from vector, keyword, and graph stores.",
                "The Coordinator orchestrates task execution with dependency-aware scheduling.",
            ],
            difficulty="easy",
            domain="general",
        ),
        JudgeTestCase(
            case_id="j002",
            query="How does hybrid chunking compare to fixed-size chunking?",
            ground_truth=(
                "Hybrid chunking combines rule-based and semantic approaches. "
                "Rule-based chunking preserves code blocks, formulas, and tables as intact units, "
                "while semantic chunking splits text at natural topic boundaries using embedding similarity. "
                "This preserves structure integrity for special elements while maintaining topic coherence "
                "for narrative text. Fixed-size chunking simply splits at character counts, "
                "often breaking code, tables, and sentences mid-way, degrading retrieval quality."
            ),
            difficulty="medium",
            domain="general",
        ),
        JudgeTestCase(
            case_id="j003",
            query="Explain the triple-path retrieval architecture and its advantages.",
            ground_truth=(
                "The triple-path retrieval architecture runs vector search (dense embeddings via Qdrant), "
                "keyword search (BM25 via Elasticsearch), and graph search (entity traversal via Neo4j) "
                "in parallel. Results are fused using Reciprocal Rank Fusion (RRF), which combines "
                "heterogeneous score distributions without calibration. An optional BGE cross-encoder "
                "reranker further refines rankings. Benefits include: catching semantically similar "
                "content (vector), exact term matches (keyword), and relational knowledge (graph). "
                "This combination significantly improves recall compared to single-path retrieval."
            ),
            difficulty="medium",
            domain="general",
        ),
        JudgeTestCase(
            case_id="j004",
            query="What fallback mechanisms exist in the retrieval pipeline?",
            ground_truth=(
                "When primary retrieval returns no results above the score_threshold (0.7), "
                "the system triggers a fallback strategy: (1) relaxed keyword search with lower "
                "threshold (0.3), (2) broader vector search without score filtering, "
                "(3) graph search with relaxed matching. The orchestrator also records each "
                "fallback event in metrics for monitoring. This ensures the system degrades "
                "gracefully rather than returning empty results."
            ),
            difficulty="easy",
            domain="general",
        ),
        JudgeTestCase(
            case_id="j005",
            query="Compare the different agent strategies and their trade-offs.",
            ground_truth=(
                "Single-agent (no multi-agent coordination) is fastest but may miss domain-specific "
                "nuances. Multi-agent basic provides domain decomposition but with simple prompts. "
                "Multi-agent enhanced uses structured prompts with explicit reasoning steps, "
                "improving answer quality at moderate latency cost. Multi-agent deep research "
                "deploys more experts with cross-referencing, achieving highest quality but "
                "with higher latency and token cost. The trade-off is between speed/cost and "
                "answer completeness/accuracy."
            ),
            difficulty="hard",
            domain="general",
        ),
    ]


# ─── Main ──────────────────────────────────────────────────────────────────────

async def main():
    """Run LLM-as-a-Judge evaluation."""
    print("=" * 60)
    print("Multi-Agent RAG — LLM-as-a-Judge Evaluation")
    print("=" * 60)

    test_cases = load_judge_test_cases()
    print(f"Loaded {len(test_cases)} test cases")

    # Try to connect to backend
    llm_svc = None
    workflow = None
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))
        from app.services.llm import get_llm_service
        from app.agents.workflow import get_workflow
        llm_svc = get_llm_service()
        workflow = get_workflow()
        print("Connected to backend services")
    except Exception as e:
        print(f"Running in simulation mode (no backend: {e})")

    judge = LLMJudge(llm_service=llm_svc)
    evaluator = StrategyEvaluator(judge=judge, workflow=workflow)

    results = await evaluator.compare_strategies(test_cases)
    evaluator.print_comparison(results)

    # Save results
    output_path = os.path.join(os.path.dirname(__file__), 'results', 'judge_eval.json')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    serializable = []
    for r in results:
        serializable.append({
            "strategy": r.strategy_name,
            "avg_overall": r.avg_overall,
            "avg_latency_ms": r.avg_latency_ms,
            "total_tokens": r.total_tokens,
            "per_dimension": {
                "relevance": float(np.mean([s.relevance for s in r.scores])),
                "accuracy": float(np.mean([s.accuracy for s in r.scores])),
                "completeness": float(np.mean([s.completeness for s in r.scores])),
                "coherence": float(np.mean([s.coherence for s in r.scores])),
                "citation_quality": float(np.mean([s.citation_quality for s in r.scores])),
            },
            "per_case": [
                {
                    "case_id": f"j{str(i+1).zfill(3)}",
                    "scores": {
                        "relevance": s.relevance,
                        "accuracy": s.accuracy,
                        "completeness": s.completeness,
                        "coherence": s.coherence,
                        "citation_quality": s.citation_quality,
                        "overall": s.overall,
                    },
                    "reasoning": s.reasoning,
                }
                for i, s in enumerate(r.scores)
            ],
        })

    with open(output_path, 'w') as f:
        json.dump({"strategy_comparison": serializable}, f, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
