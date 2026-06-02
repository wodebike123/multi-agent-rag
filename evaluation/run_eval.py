#!/usr/bin/env python
"""
End-to-End Evaluation Runner

Orchestrates the full evaluation pipeline:
1. Retrieval Evaluation → recall, precision, MRR, NDCG per strategy
2. Generation Evaluation → LLM-as-a-Judge scoring per strategy
3. Unified Report → combined metrics + recommendations

Usage:
    python evaluation/run_eval.py [--skip-retrieval] [--skip-generation]
    python evaluation/run_eval.py --quick  # Fast mode with fewer test cases
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


async def run_full_evaluation(
    skip_retrieval: bool = False,
    skip_generation: bool = False,
    quick_mode: bool = False,
):
    """
    Run the complete evaluation pipeline.

    Returns a unified evaluation report.
    """
    print("\n" + "=" * 70)
    print("   MULTI-AGENT RAG SYSTEM — FULL EVALUATION PIPELINE")
    print("=" * 70)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "quick" if quick_mode else "full",
        "retrieval_evaluation": None,
        "generation_evaluation": None,
        "unified_scores": {},
        "recommendations": [],
    }

    # ── Phase 1: Retrieval Evaluation ────────────────────────────────────
    if not skip_retrieval:
        print("\n📊 Phase 1/2: Retrieval Evaluation")
        print("-" * 40)

        try:
            from eval_retrieval import (
                RetrievalEvaluator,
                load_sample_test_cases,
            )

            test_cases = load_sample_test_cases()
            if quick_mode:
                test_cases = test_cases[:3]

            evaluator = RetrievalEvaluator(test_cases)
            results = await evaluator.evaluate_strategies()
            summary = evaluator.aggregate_results(results)

            evaluator.print_comparison(summary)

            report["retrieval_evaluation"] = {
                "num_test_cases": len(test_cases),
                "strategies_compared": list(summary.keys()),
                "summary": {
                    strategy: {
                        k: float(v) if isinstance(v, (np.floating, float)) else v
                        for k, v in metrics.items()
                    }
                    for strategy, metrics in summary.items()
                },
            }

        except ImportError as e:
            print(f"  ⚠ Retrieval eval skipped: {e}")
        except Exception as e:
            print(f"  ❌ Retrieval eval error: {e}")

    # ── Phase 2: Generation Evaluation ───────────────────────────────────
    if not skip_generation:
        print("\n📊 Phase 2/2: Generation Evaluation (LLM-as-Judge)")
        print("-" * 40)

        try:
            from eval_judge import (
                LLMJudge,
                StrategyEvaluator,
                load_judge_test_cases,
            )

            test_cases = load_judge_test_cases()
            if quick_mode:
                test_cases = test_cases[:2]

            judge = LLMJudge()
            evaluator = StrategyEvaluator(judge=judge)

            results = await evaluator.compare_strategies(test_cases)
            evaluator.print_comparison(results)

            report["generation_evaluation"] = {
                "num_test_cases": len(test_cases),
                "strategies_compared": [r.strategy_name for r in results],
                "results": [
                    {
                        "strategy": r.strategy_name,
                        "avg_overall": float(r.avg_overall),
                        "avg_latency_ms": float(r.avg_latency_ms),
                        "total_tokens": r.total_tokens,
                        "dimensions": {
                            "relevance": float(np.mean([s.relevance for s in r.scores])),
                            "accuracy": float(np.mean([s.accuracy for s in r.scores])),
                            "completeness": float(np.mean([s.completeness for s in r.scores])),
                            "coherence": float(np.mean([s.coherence for s in r.scores])),
                            "citation_quality": float(np.mean([s.citation_quality for s in r.scores])),
                        },
                    }
                    for r in results
                ],
            }

        except ImportError as e:
            print(f"  ⚠ Generation eval skipped: {e}")
        except Exception as e:
            print(f"  ❌ Generation eval error: {e}")

    # ── Phase 3: Unified Report & Recommendations ────────────────────────
    print("\n" + "=" * 70)
    print("   UNIFIED EVALUATION REPORT")
    print("=" * 70)

    # Performance summary
    ret_summary = report["retrieval_evaluation"]
    gen_summary = report["generation_evaluation"]

    if ret_summary and gen_summary:
        # Lexical + Semantic quality composite score
        best_retrieval = max(
            ret_summary["summary"].items(),
            key=lambda x: x[1].get("recall@10", 0) + x[1].get("ndcg@10", 0),
        )[0] if ret_summary["summary"] else "unknown"

        best_generation = max(
            gen_summary["results"],
            key=lambda x: x["avg_overall"],
        )["strategy"] if gen_summary["results"] else "unknown"

        print(f"\n✅ Best Retrieval Strategy: {best_retrieval}")
        print(f"✅ Best Generation Strategy: {best_generation}")

        # Recommendations
        recommendations = []

        # Check if reranker helps
        if ret_summary["summary"]:
            hybrid = ret_summary["summary"].get("hybrid", {})
            hybrid_rerank = ret_summary["summary"].get("hybrid_rerank", {})
            if hybrid_rerank.get("recall@10", 0) > hybrid.get("recall@10", 0) * 1.05:
                recommendations.append(
                    "Enable BGE reranker for production — it improves recall@10 by "
                    f"{((hybrid_rerank.get('recall@10', 0) / max(hybrid.get('recall@10', 0.001), 0.001)) - 1) * 100:.1f}%"
                )
            elif hybrid_rerank.get("recall@10", 0) < hybrid.get("recall@10", 0) * 0.98:
                recommendations.append(
                    "Consider disabling reranker for latency-sensitive use cases — "
                    "it may not significantly improve recall at current thresholds"
                )

        # Check multi-agent benefit
        if gen_summary["results"]:
            basic = next((r for r in gen_summary["results"] if "basic" in r["strategy"]), None)
            enhanced = next((r for r in gen_summary["results"] if "enhanced" in r["strategy"]), None)
            if basic and enhanced and enhanced["avg_overall"] > basic["avg_overall"] * 1.1:
                recommendations.append(
                    "Use enhanced multi-agent prompts — they improve answer quality by "
                    f"{((enhanced['avg_overall'] / max(basic['avg_overall'], 0.001)) - 1) * 100:.1f}%"
                )

            deep = next((r for r in gen_summary["results"] if "deep" in r["strategy"]), None)
            if deep and enhanced and deep["avg_overall"] > enhanced["avg_overall"]:
                recommendations.append(
                    "Deep research mode provides best quality for complex queries. "
                    "Use selectively for high-value research tasks."
                )
            elif deep:
                recommendations.append(
                    "Deep research mode may not justify its latency cost for typical queries. "
                    "Reserve for multi-faceted, complex questions."
                )

        # General recommendations
        recommendations.extend([
            "Triple-path retrieval (hybrid) outperforms any single path — always use RRF fusion for production.",
            "Monitor /health/metrics for retrieval error rate and fallback count — these indicate data quality issues.",
            "Run this evaluation weekly with new test cases to detect regression as knowledge base grows.",
        ])

        report["recommendations"] = recommendations

        print("\n📋 Recommendations:")
        for i, rec in enumerate(recommendations, 1):
            print(f"  {i}. {rec}")

    # Save unified report
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    report_path = output_dir / f"unified_report_{time.strftime('%Y%m%d_%H%M%S')}.json"

    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\n📁 Full report saved to: {report_path}")
    print("=" * 70)

    return report


# ─── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-Agent RAG System — Evaluation Runner"
    )
    parser.add_argument(
        "--skip-retrieval",
        action="store_true",
        help="Skip retrieval evaluation phase",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Skip generation evaluation phase",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode — fewer test cases for rapid iteration",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(run_full_evaluation(
        skip_retrieval=args.skip_retrieval,
        skip_generation=args.skip_generation,
        quick_mode=args.quick,
    ))
