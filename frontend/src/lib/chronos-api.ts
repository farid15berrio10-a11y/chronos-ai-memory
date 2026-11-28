export const API_URL =
  import.meta.env.VITE_API_URL || 'http://localhost:8000';

export interface ClockState {
  base_time?: string;
  simulated_now: string;
  days_elapsed: number;
}

export interface Health extends ClockState {
  status: string;
  mock_mode: boolean;
}

export interface ReconciliationAction {
  action: 'ADD' | 'INVALIDATE' | 'NOOP';
  new_fact: string;
  new_fact_id?: string | null;
  superseded_fact_id?: string | null;
  superseded_fact_text?: string | null;
  reason: string;
}

export interface TemporalFact {
  id: string;
  fact_text: string;
  status: 'ACTIVE' | 'SUPERSEDED';
  valid_from: string;
  valid_until: string | null;
  importance: number;
  cosine_similarity: number;
  temporal_decay: number;
  final_score: number;
}

export interface BaselineRetrievedFact {
  id: string;
  fact_text: string;
  cosine_similarity: number;
  created_at: string;
}

export interface FactRecord {
  id: string;
  fact_text: string;
  status: 'ACTIVE' | 'SUPERSEDED';
  valid_from: string;
  valid_until: string | null;
  importance: number;
  created_at: string;
}

export interface FactsResponse extends ClockState {
  active_count: number;
  superseded_count: number;
  facts: FactRecord[];
}

export interface IngestResponse {
  simulated_now: string;
  bitemporal_actions: ReconciliationAction[];
}

export interface QueryResponse extends ClockState {
  temporal_classification: {
    intent: 'PRESENT' | 'PAST';
    reason: string;
  };
  baseline: {
    answer: string;
    retrieved: BaselineRetrievedFact[];
  };
  bitemporal: {
    answer: string;
    retrieved: TemporalFact[];
  };
}

export async function apiRequest<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let detail = `Error HTTP ${response.status}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) detail = payload.detail;
    } catch {
      // Keep generic HTTP error message.
    }
    throw new Error(detail);
  }

  return (await response.json()) as T;
}

export function ingestMemory(message: string): Promise<IngestResponse> {
  return apiRequest<IngestResponse>('/ingest', {
    method: 'POST',
    body: JSON.stringify({ message }),
  });
}

export function queryMemory(question: string): Promise<QueryResponse> {
  return apiRequest<QueryResponse>('/query', {
    method: 'POST',
    body: JSON.stringify({ question }),
  });
}

export function advanceTime(days = 45): Promise<ClockState> {
  return apiRequest<ClockState>('/time/advance', {
    method: 'POST',
    body: JSON.stringify({ days }),
  });
}

export function seedDemo(): Promise<ClockState> {
  return apiRequest<ClockState>('/demo/seed', {
    method: 'POST',
  });
}

export function resetDemo(): Promise<ClockState> {
  return apiRequest<ClockState>('/demo/reset', {
    method: 'POST',
  });
}

export function formatDate(value?: string | null, withTime = false): string {
  if (!value) return '—';
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;

  return parsed.toLocaleString('es-ES', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    ...(withTime ? { hour: '2-digit', minute: '2-digit' } : {}),
  });
}

export function score(value?: number | null): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return value.toFixed(2);
}
