const defaultApiHost =
  typeof window !== 'undefined' ? window.location.hostname : 'localhost';

export const API_URL =
  import.meta.env.VITE_API_URL || `http://${defaultApiHost}:8000`;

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

export interface HealthResponse {
  status: string;
  mock_mode: boolean;
  provider: string;
}

export interface ReconciliationAction {
  action: 'ADD' | 'INVALIDATE' | 'NOOP';
  new_fact: string;
  new_fact_id?: string | null;
  superseded_fact_id?: string | null;
  superseded_fact_text?: string | null;
  reason: string;
}

export interface TemporalFactScore {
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

export interface CompareResponse {
  simulated_date: string;
  has_facts: boolean;
  is_question: boolean;
  baseline: {
    answer: string;
    added_count: number;
    retrieved: BaselineRetrievedFact[];
  };
  bitemporal: {
    answer: string;
    temporal_intent: 'PRESENT' | 'PAST';
    temporal_reason: string;
    actions: ReconciliationAction[];
    retrieved: TemporalFactScore[];
  };
}

export interface FactRecord {
  id: string;
  user_id: string;
  fact_text: string;
  status: 'ACTIVE' | 'SUPERSEDED';
  valid_from: string;
  valid_until: string | null;
  importance: number;
  created_at: string;
}

export interface MemoryFactsResponse {
  active_count: number;
  superseded_count: number;
  facts: FactRecord[];
  baseline_count: number;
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

export function compareChat(
  message: string,
  simulatedDateIso: string,
): Promise<CompareResponse> {
  return apiRequest<CompareResponse>('/chat/compare', {
    method: 'POST',
    body: JSON.stringify({ message, simulated_date: simulatedDateIso }),
  });
}

export function fetchMemoryFacts(): Promise<MemoryFactsResponse> {
  return apiRequest<MemoryFactsResponse>('/memory/facts');
}

export function resetMemory(): Promise<{ status: string; deleted_facts: number }> {
  return apiRequest<{ status: string; deleted_facts: number }>('/memory/reset', {
    method: 'POST',
  });
}

export function formatShortDate(value?: string | null): string {
  if (!value) return '—';
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;
  return parsed.toLocaleDateString('es-ES', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
  });
}

export function formatScore(value?: number | null): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return value.toFixed(2);
}
