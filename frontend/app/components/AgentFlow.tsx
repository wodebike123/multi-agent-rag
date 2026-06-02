'use client';

import React from 'react';
import { Brain, Route, Microscope, FileText, ArrowRight, Check, Loader2 } from 'lucide-react';

interface AgentFlowProps {
  conversationId: string | null;
}

/**
 * Agent workflow visualization — shows the Planner → Coordinator → Expert → Summary pipeline.
 */
export function AgentFlow({ conversationId }: AgentFlowProps) {
  const agents = [
    {
      role: 'Planner',
      icon: <Brain size={20} />,
      description: 'Analyzes the query, determines complexity, and decomposes it into sub-tasks.',
      color: 'bg-purple-50 border-purple-200 text-purple-700',
      iconBg: 'bg-purple-100',
    },
    {
      role: 'Coordinator',
      icon: <Route size={20} />,
      description: 'Routes tasks to appropriate Expert agents based on domain. Manages execution order.',
      color: 'bg-blue-50 border-blue-200 text-blue-700',
      iconBg: 'bg-blue-100',
    },
    {
      role: 'Expert(s)',
      icon: <Microscope size={20} />,
      description: 'Domain-specific agents perform retrieval (Vector + Keyword + Graph) and analysis.',
      color: 'bg-green-50 border-green-200 text-green-700',
      iconBg: 'bg-green-100',
    },
    {
      role: 'Summary',
      icon: <FileText size={20} />,
      description: 'Synthesizes expert findings, resolves contradictions, and generates the final answer.',
      color: 'bg-orange-50 border-orange-200 text-orange-700',
      iconBg: 'bg-orange-100',
    },
  ];

  const retrievalPaths = [
    { name: 'Vector (Qdrant)', color: 'bg-indigo-100 text-indigo-700', latency: '~50ms' },
    { name: 'Keyword (ES/BM25)', color: 'bg-teal-100 text-teal-700', latency: '~30ms' },
    { name: 'Graph (Neo4j)', color: 'bg-pink-100 text-pink-700', latency: '~80ms' },
  ];

  return (
    <div className="flex flex-col h-full overflow-y-auto p-6">
      <div className="max-w-3xl mx-auto w-full">
        <h2 className="text-lg font-semibold text-gray-800 mb-2">Agent Workflow</h2>
        <p className="text-sm text-gray-500 mb-6">
          Multi-agent RAG pipeline: Planner → Coordinator → Expert(s) → Summary
        </p>

        {/* Agent pipeline */}
        <div className="space-y-0">
          {agents.map((agent, i) => (
            <div key={agent.role} className="flex items-start gap-0">
              {/* Agent card */}
              <div className={`flex-1 border rounded-xl p-4 ${agent.color} mb-2`}>
                <div className="flex items-start gap-3">
                  <div className={`p-2 rounded-lg ${agent.iconBg}`}>
                    {agent.icon}
                  </div>
                  <div className="flex-1">
                    <h3 className="font-semibold text-sm">{agent.role}</h3>
                    <p className="text-xs mt-1 opacity-80">{agent.description}</p>
                  </div>
                </div>
              </div>

              {/* Arrow connector */}
              {i < agents.length - 1 && (
                <div className="flex items-center justify-center w-8 mx-2 mt-4">
                  <ArrowRight size={20} className="text-gray-300" />
                </div>
              )}
            </div>
          ))}
        </div>

        {/* Retrieval paths */}
        <div className="mt-8">
          <h3 className="text-sm font-semibold text-gray-700 mb-3">
            Triple-Path Retrieval (Expert Stage)
          </h3>
          <div className="grid grid-cols-3 gap-3">
            {retrievalPaths.map((path) => (
              <div
                key={path.name}
                className={`rounded-lg px-4 py-3 text-center ${path.color}`}
              >
                <p className="text-xs font-medium">{path.name}</p>
                <p className="text-xs mt-1 opacity-70">Typical: {path.latency}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Pipeline details */}
        <div className="mt-8 p-4 bg-gray-50 rounded-xl border border-gray-200">
          <h3 className="text-sm font-semibold text-gray-700 mb-3">Pipeline Details</h3>
          <div className="space-y-2 text-sm text-gray-600">
            <div className="flex items-start gap-2">
              <Check size={14} className="text-green-500 mt-0.5 flex-shrink-0" />
              <span>
                <strong>Hybrid Chunking:</strong> Rule-based (code/formula/table preservation) + Semantic chunking at topic boundaries.
              </span>
            </div>
            <div className="flex items-start gap-2">
              <Check size={14} className="text-green-500 mt-0.5 flex-shrink-0" />
              <span>
                <strong>Reciprocal Rank Fusion:</strong> Results from all 3 retrieval paths are fused using RRF with configurable weights.
              </span>
            </div>
            <div className="flex items-start gap-2">
              <Check size={14} className="text-green-500 mt-0.5 flex-shrink-0" />
              <span>
                <strong>BGE Reranker:</strong> Cross-encoder reranking for more precise relevance scoring (optional, toggleable).
              </span>
            </div>
            <div className="flex items-start gap-2">
              <Check size={14} className="text-green-500 mt-0.5 flex-shrink-0" />
              <span>
                <strong>Fallback Strategy:</strong> If primary retrieval returns no results, relaxed thresholds + broader search are applied.
              </span>
            </div>
            <div className="flex items-start gap-2">
              <Check size={14} className="text-green-500 mt-0.5 flex-shrink-0" />
              <span>
                <strong>Retrieval Parameters:</strong> top_k=100, score_threshold=0.7, monitored via /health/metrics.
              </span>
            </div>
          </div>
        </div>

        {/* Stats */}
        <div className="mt-6 grid grid-cols-4 gap-3">
          {[
            { label: 'Avg Planning', value: '~1.2s' },
            { label: 'Avg Retrieval', value: '~0.3s' },
            { label: 'Avg Analysis', value: '~2.5s' },
            { label: 'Avg Total', value: '~4.0s' },
          ].map((stat) => (
            <div key={stat.label} className="bg-white border rounded-lg p-3 text-center">
              <p className="text-xs text-gray-500">{stat.label}</p>
              <p className="text-lg font-semibold text-gray-800">{stat.value}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
