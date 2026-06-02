'use client';

import React, { useState, useEffect, useCallback } from 'react';
import { RefreshCw, AlertCircle, CheckCircle2, Activity } from 'lucide-react';
import { getMetrics, getHealth, MetricsSnapshot, HealthStatus } from '../lib/api';

export function MetricsPanel() {
  const [metrics, setMetrics] = useState<MetricsSnapshot | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [autoRefresh, setAutoRefresh] = useState(true);

  const fetchData = useCallback(async () => {
    try {
      const [metricsData, healthData] = await Promise.all([getMetrics(), getHealth()]);
      setMetrics(metricsData);
      setHealth(healthData);
      setError(null);
    } catch (err: any) {
      setError(err.message || '获取指标失败');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchData();
    if (autoRefresh) {
      const interval = setInterval(fetchData, 5000);
      return () => clearInterval(interval);
    }
  }, [fetchData, autoRefresh]);

  const formatMs = (ms: number) => `${ms.toFixed(0)}ms`;
  const formatPct = (rate: number) => `${(rate * 100).toFixed(2)}%`;
  const formatUptime = (s: number) => {
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    return `${h}小时 ${m}分钟`;
  };

  return (
    <div className="flex flex-col h-full overflow-y-auto p-6">
      <div className="max-w-4xl mx-auto w-full">
        {/* 顶栏 */}
        <div className="flex items-center justify-between mb-6">
          <div>
            <h2 className="text-lg font-semibold text-gray-800">系统指标</h2>
            <p className="text-sm text-gray-500">实时监控面板</p>
          </div>
          <div className="flex items-center gap-3">
            <label className="flex items-center gap-1 text-xs text-gray-500 cursor-pointer">
              <input type="checkbox" checked={autoRefresh} onChange={(e) => setAutoRefresh(e.target.checked)} className="rounded" />
              自动刷新 (5s)
            </label>
            <button onClick={fetchData} className="flex items-center gap-1 text-sm text-blue-600 hover:text-blue-700">
              <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
              刷新
            </button>
          </div>
        </div>

        {/* 错误 */}
        {error && (
          <div className="bg-red-50 text-red-700 px-4 py-3 rounded-lg text-sm mb-4 flex items-center gap-2">
            <AlertCircle size={16} />{error}
          </div>
        )}

        {/* 服务状态 */}
        {health && (
          <div className="mb-6">
            <h3 className="text-sm font-semibold text-gray-700 mb-2">服务状态</h3>
            <div className="grid grid-cols-4 gap-3">
              {Object.entries(health.services).map(([name, status]) => (
                <div key={name} className={`rounded-lg px-4 py-3 border ${
                  status === 'healthy' || status === 'green' ? 'border-green-200 bg-green-50'
                    : status === 'degraded' || status === 'yellow' ? 'border-yellow-200 bg-yellow-50'
                      : 'border-red-200 bg-red-50'
                }`}>
                  <div className="flex items-center gap-2">
                    {status === 'healthy' || status === 'green'
                      ? <CheckCircle2 size={14} className="text-green-500" />
                      : <AlertCircle size={14} className="text-red-500" />}
                    <span className="text-xs font-medium capitalize">{name}</span>
                  </div>
                  <p className="text-xs mt-1 opacity-70 capitalize">
                    {status === 'healthy' ? '正常' : status === 'degraded' ? '降级' : '异常'}
                  </p>
                </div>
              ))}
              <div className="rounded-lg px-4 py-3 border border-blue-200 bg-blue-50 col-span-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium">
                    整体状态: <span className={health.status === 'healthy' ? 'text-green-600' : 'text-red-600'}>
                      {health.status === 'healthy' ? '正常' : health.status}
                    </span>
                  </span>
                  <span className="text-xs text-gray-500">
                    运行时间: {formatUptime(health.uptime_seconds)} · v{health.version}
                  </span>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* 指标网格 */}
        {metrics && (
          <div className="space-y-6">
            {/* 检索指标 */}
            <div>
              <h3 className="text-sm font-semibold text-gray-700 mb-2 flex items-center gap-2">
                <Activity size={14} /> 检索流水线
              </h3>
              <div className="grid grid-cols-3 gap-3">
                <MetricCard label="P50 延迟" value={formatMs(metrics.retrieval_latency_p50)}
                  sub={metrics.retrieval_requests_total > 0 ? '良好' : '无数据'}
                  status={metrics.retrieval_latency_p50 < 500 ? 'good' : 'warn'} />
                <MetricCard label="P95 延迟" value={formatMs(metrics.retrieval_latency_p95)}
                  sub={`${metrics.retrieval_requests_total} 次请求`}
                  status={metrics.retrieval_latency_p95 < 2000 ? 'good' : 'warn'} />
                <MetricCard label="P99 延迟" value={formatMs(metrics.retrieval_latency_p99)}
                  sub="最差情况" status={metrics.retrieval_latency_p99 < 5000 ? 'good' : 'warn'} />
                <MetricCard label="错误率" value={formatPct(metrics.retrieval_error_rate)}
                  sub="错误数 / 总请求" status={metrics.retrieval_error_rate < 0.05 ? 'good' : 'danger'} />
                <MetricCard label="回退次数" value={metrics.fallback_triggered_count.toString()}
                  sub="宽松检索触发次数" status={metrics.fallback_triggered_count < 10 ? 'good' : 'warn'} />
                <MetricCard label="请求总量" value={metrics.retrieval_requests_total.toString()}
                  sub="启动至今" status="info" />
              </div>
            </div>

            {/* Agent 指标 */}
            <div>
              <h3 className="text-sm font-semibold text-gray-700 mb-2 flex items-center gap-2">
                <Activity size={14} /> Agent 执行
              </h3>
              <div className="grid grid-cols-3 gap-3">
                <MetricCard label="Agent P50" value={formatMs(metrics.agent_execution_time_p50)}
                  sub="中位执行时间" status={metrics.agent_execution_time_p50 < 10000 ? 'good' : 'warn'} />
                <MetricCard label="Agent P95" value={formatMs(metrics.agent_execution_time_p95)}
                  sub="第95百分位" status={metrics.agent_execution_time_p95 < 30000 ? 'good' : 'warn'} />
                <MetricCard label="超时率" value={formatPct(metrics.agent_timeout_rate)}
                  sub="超时数 / 总执行" status={metrics.agent_timeout_rate < 0.05 ? 'good' : 'danger'} />
              </div>
            </div>

            {/* LLM 指标 */}
            <div>
              <h3 className="text-sm font-semibold text-gray-700 mb-2">LLM 用量</h3>
              <div className="grid grid-cols-3 gap-3">
                <MetricCard label="Token 总量" value={metrics.llm_token_usage_total.toLocaleString()}
                  sub="累计用量" status="info" />
                <MetricCard label="LLM P50 延迟" value={formatMs(metrics.llm_latency_p50)}
                  sub="API 往返" status={metrics.llm_latency_p50 < 5000 ? 'good' : 'warn'} />
                <MetricCard label="运行时间" value={formatUptime(metrics.uptime_seconds)}
                  sub="自服务启动" status="info" />
              </div>
            </div>
          </div>
        )}

        {loading && !metrics && (
          <div className="text-center py-12">
            <RefreshCw size={24} className="animate-spin mx-auto mb-3 text-gray-400" />
            <p className="text-sm text-gray-500">加载指标中...</p>
          </div>
        )}
      </div>
    </div>
  );
}

function MetricCard({ label, value, sub, status }: {
  label: string; value: string; sub: string; status: 'good' | 'warn' | 'danger' | 'info';
}) {
  const statusColors = {
    good: 'border-green-200 bg-white',
    warn: 'border-yellow-200 bg-yellow-50',
    danger: 'border-red-200 bg-red-50',
    info: 'border-gray-200 bg-white',
  };
  const statusDots = {
    good: 'bg-green-500',
    warn: 'bg-yellow-500',
    danger: 'bg-red-500',
    info: 'bg-blue-500',
  };
  return (
    <div className={`rounded-lg border px-4 py-3 ${statusColors[status]}`}>
      <div className="flex items-center gap-2 mb-1">
        <div className={`w-2 h-2 rounded-full ${statusDots[status]}`}></div>
        <span className="text-xs text-gray-500">{label}</span>
      </div>
      <p className="text-lg font-semibold text-gray-800">{value}</p>
      <p className="text-xs text-gray-400 mt-0.5">{sub}</p>
    </div>
  );
}
