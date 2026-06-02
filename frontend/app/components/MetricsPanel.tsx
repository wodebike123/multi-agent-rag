'use client';

import React, { useState, useEffect, useCallback } from 'react';
import { RefreshCw, AlertCircle, CheckCircle2, Activity } from 'lucide-react';
import { getMetrics, getHealth, MetricsSnapshot, HealthStatus } from '../lib/api';

/**
 * Real-time metrics and health monitoring panel.
 */
export function MetricsPanel() {
  const [metrics, setMetrics] = useState<MetricsSnapshot | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [autoRefresh, setAutoRefresh] = useState(true);

  const fetchData = useCallback(async () => {
    try {
      const [metricsData, healthData] = await Promise.all([
        getMetrics(),
        getHealth(),
      ]);
      setMetrics(metricsData);
      setHealth(healthData);
      setError(null);
    } catch (err: any) {
      setError(err.message || 'Failed to fetch metrics');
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
    return `${h}h ${m}m`;
  };

  return (
    <div className="flex flex-col h-full overflow-y-auto p-6">
      <div className="max-w-4xl mx-auto w-full">
        {/* Header */}
        <div className="flex items-center justify-between mb-6">
          <div>
            <h2 className="text-lg font-semibold text-gray-800">System Metrics</h2>
            <p className="text-sm text-gray-500">Real-time monitoring dashboard</p>
          </div>
          <div className="flex items-center gap-3">
            <label className="flex items-center gap-1 text-xs text-gray-500 cursor-pointer">
              <input
                type="checkbox"
                checked={autoRefresh}
                onChange={(e) => setAutoRefresh(e.target.checked)}
                className="rounded"
              />
              Auto-refresh (5s)
            </label>
            <button
              onClick={fetchData}
              className="flex items-center gap-1 text-sm text-blue-600 hover:text-blue-700"
            >
              <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
              Refresh
            </button>
          </div>
        </div>

        {/* Error */}
        {error && (
          <div className="bg-red-50 text-red-700 px-4 py-3 rounded-lg text-sm mb-4 flex items-center gap-2">
            <AlertCircle size={16} />
            {error}
          </div>
        )}

        {/* Service Status */}
        {health && (
          <div className="mb-6">
            <h3 className="text-sm font-semibold text-gray-700 mb-2">Service Status</h3>
            <div className="grid grid-cols-4 gap-3">
              {Object.entries(health.services).map(([name, status]) => (
                <div
                  key={name}
                  className={`rounded-lg px-4 py-3 border ${
                    status === 'healthy' || status === 'green'
                      ? 'border-green-200 bg-green-50'
                      : status === 'degraded' || status === 'yellow'
                      ? 'border-yellow-200 bg-yellow-50'
                      : 'border-red-200 bg-red-50'
                  }`}
                >
                  <div className="flex items-center gap-2">
                    {status === 'healthy' || status === 'green' ? (
                      <CheckCircle2 size={14} className="text-green-500" />
                    ) : (
                      <AlertCircle size={14} className="text-red-500" />
                    )}
                    <span className="text-xs font-medium capitalize">{name}</span>
                  </div>
                  <p className="text-xs mt-1 opacity-70 capitalize">{status}</p>
                </div>
              ))}
              <div className="rounded-lg px-4 py-3 border border-blue-200 bg-blue-50 col-span-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium">
                    Overall: <span className="capitalize">{health.status}</span>
                  </span>
                  <span className="text-xs text-gray-500">
                    Uptime: {formatUptime(health.uptime_seconds)} · v{health.version}
                  </span>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Metrics Grid */}
        {metrics && (
          <div className="space-y-6">
            {/* Retrieval Metrics */}
            <div>
              <h3 className="text-sm font-semibold text-gray-700 mb-2 flex items-center gap-2">
                <Activity size={14} />
                Retrieval Pipeline
              </h3>
              <div className="grid grid-cols-3 gap-3">
                <MetricCard
                  label="P50 Latency"
                  value={formatMs(metrics.retrieval_latency_p50)}
                  sub={metrics.retrieval_requests_total > 0 ? 'Good' : 'No data'}
                  status={metrics.retrieval_latency_p50 < 500 ? 'good' : 'warn'}
                />
                <MetricCard
                  label="P95 Latency"
                  value={formatMs(metrics.retrieval_latency_p95)}
                  sub={`${metrics.retrieval_requests_total} requests`}
                  status={metrics.retrieval_latency_p95 < 2000 ? 'good' : 'warn'}
                />
                <MetricCard
                  label="P99 Latency"
                  value={formatMs(metrics.retrieval_latency_p99)}
                  sub="Worst case"
                  status={metrics.retrieval_latency_p99 < 5000 ? 'good' : 'warn'}
                />
                <MetricCard
                  label="Error Rate"
                  value={formatPct(metrics.retrieval_error_rate)}
                  sub="Total errors / requests"
                  status={metrics.retrieval_error_rate < 0.05 ? 'good' : 'danger'}
                />
                <MetricCard
                  label="Fallbacks"
                  value={metrics.fallback_triggered_count.toString()}
                  sub="Relaxed search triggered"
                  status={metrics.fallback_triggered_count < 10 ? 'good' : 'warn'}
                />
                <MetricCard
                  label="Total Requests"
                  value={metrics.retrieval_requests_total.toString()}
                  sub="Since startup"
                  status="info"
                />
              </div>
            </div>

            {/* Agent Metrics */}
            <div>
              <h3 className="text-sm font-semibold text-gray-700 mb-2 flex items-center gap-2">
                <Activity size={14} />
                Agent Execution
              </h3>
              <div className="grid grid-cols-3 gap-3">
                <MetricCard
                  label="Agent P50"
                  value={formatMs(metrics.agent_execution_time_p50)}
                  sub="Median execution time"
                  status={metrics.agent_execution_time_p50 < 10000 ? 'good' : 'warn'}
                />
                <MetricCard
                  label="Agent P95"
                  value={formatMs(metrics.agent_execution_time_p95)}
                  sub="95th percentile"
                  status={metrics.agent_execution_time_p95 < 30000 ? 'good' : 'warn'}
                />
                <MetricCard
                  label="Timeout Rate"
                  value={formatPct(metrics.agent_timeout_rate)}
                  sub="Agent timeouts / total"
                  status={metrics.agent_timeout_rate < 0.05 ? 'good' : 'danger'}
                />
              </div>
            </div>

            {/* LLM Metrics */}
            <div>
              <h3 className="text-sm font-semibold text-gray-700 mb-2">LLM Usage</h3>
              <div className="grid grid-cols-3 gap-3">
                <MetricCard
                  label="Total Tokens"
                  value={metrics.llm_token_usage_total.toLocaleString()}
                  sub="Cumulative usage"
                  status="info"
                />
                <MetricCard
                  label="LLM P50 Latency"
                  value={formatMs(metrics.llm_latency_p50)}
                  sub="API round-trip"
                  status={metrics.llm_latency_p50 < 5000 ? 'good' : 'warn'}
                />
                <MetricCard
                  label="Uptime"
                  value={formatUptime(metrics.uptime_seconds)}
                  sub="Since server start"
                  status="info"
                />
              </div>
            </div>
          </div>
        )}

        {loading && !metrics && (
          <div className="text-center py-12">
            <RefreshCw size={24} className="animate-spin mx-auto mb-3 text-gray-400" />
            <p className="text-sm text-gray-500">Loading metrics...</p>
          </div>
        )}
      </div>
    </div>
  );
}

// Metric card sub-component
function MetricCard({
  label,
  value,
  sub,
  status,
}: {
  label: string;
  value: string;
  sub: string;
  status: 'good' | 'warn' | 'danger' | 'info';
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
