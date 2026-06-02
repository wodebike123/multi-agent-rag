/**
 * 多智能体 RAG 系统 — 前端 API 客户端
 */

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export interface ChatRequest {
  query: string;
  conversation_id?: string | null;
  knowledge_base_ids?: string[];
  enable_deep_research?: boolean;
  max_experts?: number;
}

export interface DocumentUploadResponse {
  document_id: string;
  filename: string;
  format: string;
  chunk_count: number;
  status: string;
  processing_time_ms: number;
  entities_extracted: number;
  relations_extracted: number;
}

export interface MetricsSnapshot {
  retrieval_latency_p50: number;
  retrieval_latency_p95: number;
  retrieval_latency_p99: number;
  retrieval_error_rate: number;
  retrieval_requests_total: number;
  agent_execution_time_p50: number;
  agent_execution_time_p95: number;
  agent_timeout_rate: number;
  llm_token_usage_total: number;
  llm_latency_p50: number;
  fallback_triggered_count: number;
  uptime_seconds: number;
}

export interface HealthStatus {
  status: string;
  version: string;
  services: Record<string, string>;
  uptime_seconds: number;
}

/** 上传文档文件 */
export async function uploadDocument(file: File): Promise<DocumentUploadResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const response = await fetch(`${API_BASE}/api/v1/documents/upload`, {
    method: 'POST',
    body: formData,
  });
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || '上传失败');
  }
  return response.json();
}

/** 获取文档列表 */
export async function listDocuments(): Promise<any> {
  const response = await fetch(`${API_BASE}/api/v1/documents/`);
  return response.json();
}

/** 删除文档 */
export async function deleteDocument(documentId: string): Promise<void> {
  const response = await fetch(`${API_BASE}/api/v1/documents/${documentId}`, {
    method: 'DELETE',
  });
  if (!response.ok) throw new Error('删除失败');
}

/** 非流式聊天 */
export async function chat(request: ChatRequest): Promise<any> {
  const response = await fetch(`${API_BASE}/api/v1/chat/`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
  });
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || '对话失败');
  }
  return response.json();
}

/** 健康检查 */
export async function getHealth(): Promise<HealthStatus> {
  const response = await fetch(`${API_BASE}/health`);
  return response.json();
}

/** 获取指标快照 */
export async function getMetrics(): Promise<MetricsSnapshot> {
  const response = await fetch(`${API_BASE}/health/metrics`);
  return response.json();
}

/** 构建 SSE 流式 URL */
export function createSSEUrl(request: ChatRequest): string {
  return `${API_BASE}/api/v1/chat/stream`;
}

/**
 * 通过 fetch + ReadableStream 实现 SSE 流式聊天。
 *
 * @param onEvent   — 收到 SSE 事件时的回调
 * @param onError   — 出错时的回调
 * @param onComplete — 流结束时的回调
 * @returns AbortController，用于中断流
 */
export async function createChatStream(
  request: ChatRequest,
  onEvent: (event: { event_type: string; content: string; metadata: any }) => void,
  onError: (error: Error) => void,
  onComplete: () => void,
): Promise<AbortController> {
  const controller = new AbortController();

  try {
    const response = await fetch(`${API_BASE}/api/v1/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
      signal: controller.signal,
    });

    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const reader = response.body?.getReader();
    if (!reader) throw new Error('无响应体');

    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          try {
            const data = JSON.parse(line.slice(6));
            onEvent(data);
          } catch { /* 跳过无法解析的行 */ }
        }
      }
    }

    onComplete();
  } catch (error: any) {
    if (error.name !== 'AbortError') {
      onError(error);
    }
  }

  return controller;
}
