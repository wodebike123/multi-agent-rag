/**
 * API client for the Multi-Agent RAG backend.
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

/**
 * Upload a document file.
 */
export async function uploadDocument(file: File): Promise<DocumentUploadResponse> {
  const formData = new FormData();
  formData.append('file', file);

  const response = await fetch(`${API_BASE}/api/v1/documents/upload`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || 'Upload failed');
  }

  return response.json();
}

/**
 * Get documents list.
 */
export async function listDocuments(): Promise<any> {
  const response = await fetch(`${API_BASE}/api/v1/documents/`);
  return response.json();
}

/**
 * Delete a document.
 */
export async function deleteDocument(documentId: string): Promise<void> {
  const response = await fetch(`${API_BASE}/api/v1/documents/${documentId}`, {
    method: 'DELETE',
  });
  if (!response.ok) {
    throw new Error('Delete failed');
  }
}

/**
 * Non-streaming chat.
 */
export async function chat(request: ChatRequest): Promise<any> {
  const response = await fetch(`${API_BASE}/api/v1/chat/`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || 'Chat failed');
  }

  return response.json();
}

/**
 * Get health status.
 */
export async function getHealth(): Promise<HealthStatus> {
  const response = await fetch(`${API_BASE}/health`);
  return response.json();
}

/**
 * Get metrics snapshot.
 */
export async function getMetrics(): Promise<MetricsSnapshot> {
  const response = await fetch(`${API_BASE}/health/metrics`);
  return response.json();
}

/**
 * Create SSE URL for streaming chat.
 */
export function createSSEUrl(request: ChatRequest): string {
  const params = new URLSearchParams();
  // SSE via POST isn't directly supported by EventSource, so we use fetch+stream
  // The actual SSE connection uses POST with the request body
  return `${API_BASE}/api/v1/chat/stream`;
}

/**
 * Create streaming chat using fetch with ReadableStream.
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

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const reader = response.body?.getReader();
    if (!reader) {
      throw new Error('No response body');
    }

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
          } catch {
            // Skip unparseable lines
          }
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
