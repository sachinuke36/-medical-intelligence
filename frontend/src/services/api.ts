/**
 * API service for Medical Intelligence backend
 */

import type {
  QueryRequest,
  QueryResponse,
  SessionResponse,
  ConversationHistory,
  HealthResponse,
  FeedbackRequest,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_URL || '/api';

class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public data?: unknown
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new ApiError(
      errorData.message || errorData.detail || 'Request failed',
      response.status,
      errorData
    );
  }
  return response.json();
}

// =============================================================================
// Query Endpoints
// =============================================================================

export async function processQuery(request: QueryRequest): Promise<QueryResponse> {
  const response = await fetch(`${API_BASE_URL}/query`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(request),
  });

  return handleResponse<QueryResponse>(response);
}

export interface StreamStatus {
  type: 'status' | 'result' | 'error';
  stage?: string;
  message?: string;
  progress?: number;
  content?: string;
  query_id?: string;
  warnings?: string[];
  execution_time_ms?: number;
}

export async function processQueryWithStream(
  request: QueryRequest,
  onStatus: (status: StreamStatus) => void
): Promise<QueryResponse | null> {
  const response = await fetch(`${API_BASE_URL}/query/stream`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    throw new ApiError('Stream request failed', response.status);
  }

  const reader = response.body?.getReader();
  if (!reader) {
    throw new ApiError('No response body', 500);
  }

  const decoder = new TextDecoder();
  let finalResult: QueryResponse | null = null;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      const chunk = decoder.decode(value, { stream: true });
      const lines = chunk.split('\n');

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          try {
            const data = JSON.parse(line.slice(6)) as StreamStatus;
            onStatus(data);

            if (data.type === 'result') {
              finalResult = {
                query_id: data.query_id || '',
                content: data.content || '',
                query: request.query,
                drug_names: [],
                citations: [],
                warnings: data.warnings || [],
                execution_time_ms: data.execution_time_ms || 0,
                timestamp: new Date().toISOString(),
              } as QueryResponse;
            }
          } catch {
            // Ignore parse errors for incomplete chunks
          }
        }
      }
    }
  } finally {
    reader.releaseLock();
  }

  return finalResult;
}

export async function submitFeedback(feedback: FeedbackRequest): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/query/feedback`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(feedback),
  });

  return handleResponse<void>(response);
}

export async function getQueryRoutes(): Promise<Record<string, string>> {
  const response = await fetch(`${API_BASE_URL}/query/routes`);
  const data = await handleResponse<{ routes: Record<string, string> }>(response);
  return data.routes;
}

export async function getQueryExamples(): Promise<Record<string, string[]>> {
  const response = await fetch(`${API_BASE_URL}/query/examples`);
  return handleResponse<Record<string, string[]>>(response);
}

// =============================================================================
// Session Endpoints
// =============================================================================

export async function createSession(
  userId?: string,
  metadata?: Record<string, unknown>
): Promise<SessionResponse> {
  const response = await fetch(`${API_BASE_URL}/sessions`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ user_id: userId, metadata }),
  });

  return handleResponse<SessionResponse>(response);
}

export async function getSession(sessionId: string): Promise<SessionResponse> {
  const response = await fetch(`${API_BASE_URL}/sessions/${sessionId}`);
  return handleResponse<SessionResponse>(response);
}

export async function getSessionHistory(
  sessionId: string,
  maxTurns?: number
): Promise<ConversationHistory> {
  const url = new URL(`${API_BASE_URL}/sessions/${sessionId}/history`, window.location.origin);
  if (maxTurns) {
    url.searchParams.set('max_turns', maxTurns.toString());
  }

  const response = await fetch(url.toString());
  return handleResponse<ConversationHistory>(response);
}

export async function deleteSession(sessionId: string): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/sessions/${sessionId}`, {
    method: 'DELETE',
  });

  return handleResponse<void>(response);
}

export async function clearSession(sessionId: string): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/sessions/${sessionId}/clear`, {
    method: 'POST',
  });

  return handleResponse<void>(response);
}

export async function getSessionStats(
  sessionId: string
): Promise<Record<string, unknown>> {
  const response = await fetch(`${API_BASE_URL}/sessions/${sessionId}/stats`);
  return handleResponse<Record<string, unknown>>(response);
}

// =============================================================================
// Health Endpoints
// =============================================================================

export async function checkHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE_URL}/health`);
  return handleResponse<HealthResponse>(response);
}

export async function checkLiveness(): Promise<{ status: string }> {
  const response = await fetch(`${API_BASE_URL}/health/live`);
  return handleResponse<{ status: string }>(response);
}

export async function checkReadiness(): Promise<{
  status: string;
  components: Record<string, boolean>;
}> {
  const response = await fetch(`${API_BASE_URL}/health/ready`);
  return handleResponse<{ status: string; components: Record<string, boolean> }>(
    response
  );
}

// =============================================================================
// Export API Error
// =============================================================================

export { ApiError };
