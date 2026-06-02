'use client';

import React from 'react';
import { Brain, Route, Microscope, FileText, ArrowRight, Check } from 'lucide-react';

interface AgentFlowProps {
  conversationId: string | null;
}

export function AgentFlow({ conversationId }: AgentFlowProps) {
  const agents = [
    {
      role: '规划器 (Planner)',
      icon: <Brain size={20} />,
      description: '分析查询意图与复杂度，将问题分解为可执行的子任务。',
      color: 'bg-purple-50 border-purple-200 text-purple-700',
      iconBg: 'bg-purple-100',
    },
    {
      role: '协调器 (Coordinator)',
      icon: <Route size={20} />,
      description: '根据领域将任务路由到对应的专家，管理执行顺序与超时重试。',
      color: 'bg-blue-50 border-blue-200 text-blue-700',
      iconBg: 'bg-blue-100',
    },
    {
      role: '专家 (Expert)',
      icon: <Microscope size={20} />,
      description: '三路并行检索（向量 + 关键词 + 图谱）后做领域分析，输出带引用的结论。',
      color: 'bg-green-50 border-green-200 text-green-700',
      iconBg: 'bg-green-100',
    },
    {
      role: '总结器 (Summary)',
      icon: <FileText size={20} />,
      description: '综合多位专家成果，处理观点冲突，生成最终答案并给出置信度。',
      color: 'bg-orange-50 border-orange-200 text-orange-700',
      iconBg: 'bg-orange-100',
    },
  ];

  const retrievalPaths = [
    { name: '向量检索 (Qdrant)', color: 'bg-indigo-100 text-indigo-700', latency: '~50ms' },
    { name: '关键词检索 (ES/BM25)', color: 'bg-teal-100 text-teal-700', latency: '~30ms' },
    { name: '图谱检索 (Neo4j)', color: 'bg-pink-100 text-pink-700', latency: '~80ms' },
  ];

  return (
    <div className="flex flex-col h-full overflow-y-auto p-6">
      <div className="max-w-3xl mx-auto w-full">
        <h2 className="text-lg font-semibold text-gray-800 mb-2">Agent 工作流</h2>
        <p className="text-sm text-gray-500 mb-6">
          多智能体 RAG 流水线：规划器 → 协调器 → 专家 → 总结器
        </p>

        {/* Agent 链路 */}
        <div className="space-y-0">
          {agents.map((agent, i) => (
            <div key={agent.role} className="flex items-start gap-0">
              <div className={`flex-1 border rounded-xl p-4 ${agent.color} mb-2`}>
                <div className="flex items-start gap-3">
                  <div className={`p-2 rounded-lg ${agent.iconBg}`}>{agent.icon}</div>
                  <div className="flex-1">
                    <h3 className="font-semibold text-sm">{agent.role}</h3>
                    <p className="text-xs mt-1 opacity-80">{agent.description}</p>
                  </div>
                </div>
              </div>

              {i < agents.length - 1 && (
                <div className="flex items-center justify-center w-8 mx-2 mt-4">
                  <ArrowRight size={20} className="text-gray-300" />
                </div>
              )}
            </div>
          ))}
        </div>

        {/* 三路检索 */}
        <div className="mt-8">
          <h3 className="text-sm font-semibold text-gray-700 mb-3">三路并行检索（专家阶段）</h3>
          <div className="grid grid-cols-3 gap-3">
            {retrievalPaths.map((path) => (
              <div key={path.name} className={`rounded-lg px-4 py-3 text-center ${path.color}`}>
                <p className="text-xs font-medium">{path.name}</p>
                <p className="text-xs mt-1 opacity-70">典型延迟: {path.latency}</p>
              </div>
            ))}
          </div>
        </div>

        {/* 流程详情 */}
        <div className="mt-8 p-4 bg-gray-50 rounded-xl border border-gray-200">
          <h3 className="text-sm font-semibold text-gray-700 mb-3">流程详情</h3>
          <div className="space-y-2 text-sm text-gray-600">
            <div className="flex items-start gap-2">
              <Check size={14} className="text-green-500 mt-0.5 flex-shrink-0" />
              <span><strong>混合分块：</strong>规则分块（保护代码/公式/表格完整性）+ 语义分块（在主题边界自然切分）。</span>
            </div>
            <div className="flex items-start gap-2">
              <Check size={14} className="text-green-500 mt-0.5 flex-shrink-0" />
              <span><strong>RRF 倒数排序融合：</strong>三种检索通道结果通过 RRF 算法统一排序，权重可配。</span>
            </div>
            <div className="flex items-start gap-2">
              <Check size={14} className="text-green-500 mt-0.5 flex-shrink-0" />
              <span><strong>BGE 重排序器：</strong>Cross-Encoder 对 Top-N 结果做二次精确排序（可开关）。</span>
            </div>
            <div className="flex items-start gap-2">
              <Check size={14} className="text-green-500 mt-0.5 flex-shrink-0" />
              <span><strong>失败回退：</strong>主检索无结果时自动放宽阈值 + 扩大搜索范围。</span>
            </div>
            <div className="flex items-start gap-2">
              <Check size={14} className="text-green-500 mt-0.5 flex-shrink-0" />
              <span><strong>检索参数：</strong>top_k=100，score_threshold=0.7，通过 /health/metrics 监控。</span>
            </div>
            <div className="flex items-start gap-2">
              <Check size={14} className="text-green-500 mt-0.5 flex-shrink-0" />
              <span><strong>LangGraph 编排：</strong>Send API 并行分发 + SQLite Checkpoint 断点续跑。</span>
            </div>
          </div>
        </div>

        {/* 估时 */}
        <div className="mt-6 grid grid-cols-4 gap-3">
          {[
            { label: '规划', value: '~1.2s' },
            { label: '检索', value: '~0.3s' },
            { label: '分析', value: '~2.5s' },
            { label: '总计', value: '~4.0s' },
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
