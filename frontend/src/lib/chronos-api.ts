export const API_URL = import.meta.env.VITE_API_URL || '/api';

const TOKEN_KEY = 'chronos_jwt_token';

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setStoredToken(token: string | null): void {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

export interface UserPublic {
  id: string;
  username: string;
  email: string;
  created_at: string;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  user: UserPublic;
}

export interface ClockState {
  base_time?: string;
  simulated_now: string;
  days_elapsed: number;
}

export interface Health {
  status: string;
  mock_mode: boolean;
  provider?: string;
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

export interface IngestResponse extends ClockState {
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

export class UnauthorizedError extends Error {
  constructor(message = 'Sesión expirada') {
    super(message);
    this.name = 'UnauthorizedError';
  }
}

export async function apiRequest<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  const token = getStoredToken();
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...((init?.headers as Record<string, string> | undefined) ?? {}),
  };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  const response = await fetch(`${API_URL}${path}`, {
    ...init,
    headers,
  });

  if (response.status === 401) {
    let detail = 'Sesión inválida o expirada.';
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) detail = payload.detail;
    } catch {
      // ignore
    }
    throw new UnauthorizedError(detail);
  }

  if (!response.ok) {
    let detail = `Error HTTP ${response.status}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) detail = payload.detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  return (await response.json()) as T;
}

export function registerUser(
  username: string,
  email: string,
  password: string,
): Promise<AuthResponse> {
  return apiRequest<AuthResponse>('/auth/register', {
    method: 'POST',
    body: JSON.stringify({ username, email, password }),
  });
}

export function loginUser(
  identifier: string,
  password: string,
): Promise<AuthResponse> {
  return apiRequest<AuthResponse>('/auth/login', {
    method: 'POST',
    body: JSON.stringify({ identifier, password }),
  });
}

export function fetchMe(): Promise<UserPublic> {
  return apiRequest<UserPublic>('/auth/me');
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

export interface ApiKeyMeta {
  has_key: boolean;
  key_preview?: string | null;
  created_at?: string | null;
}

export interface ApiKeyCreated {
  api_key: string;
  key_preview: string;
  created_at: string;
}

export interface ContextExportResponse {
  simulated_now: string;
  active_count: number;
  system_prompt: string;
}

export function getApiKeyMeta(): Promise<ApiKeyMeta> {
  return apiRequest<ApiKeyMeta>('/auth/api-key');
}

export function createOrRotateApiKey(): Promise<ApiKeyCreated> {
  return apiRequest<ApiKeyCreated>('/auth/api-key', { method: 'POST' });
}

export function exportActiveContext(): Promise<ContextExportResponse> {
  return apiRequest<ContextExportResponse>('/v1/memory/context');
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
