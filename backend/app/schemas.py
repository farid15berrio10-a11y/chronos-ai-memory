from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field

FactStatus = Literal["ACTIVE", "SUPERSEDED"]
ReconcileActionType = Literal["ADD", "INVALIDATE", "NOOP"]
TemporalIntentType = Literal["PRESENT", "PAST"]


# ---------- Auth Schemas ----------

class RegisterRequest(BaseModel):
    """User registration payload (auto-logins on success)."""

    username: str = Field(..., min_length=3, max_length=32, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    """Login with either email or username + password."""

    identifier: str = Field(..., min_length=3, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)


class UserPublic(BaseModel):
    """Public user profile (never exposes password_hash)."""

    id: str
    username: str
    email: str
    created_at: datetime


class AuthResponse(BaseModel):
    """JWT access token + authenticated user profile."""

    access_token: str
    token_type: str = "bearer"
    user: UserPublic


# ---------- LLM Structured Output Schemas ----------

class ExtractedFact(BaseModel):
    """Atomic fact extracted from a user message."""

    fact_text: str = Field(..., description="Standalone atomic fact in plain text.")
    importance: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Importance score from 0.0 to 1.0.",
    )
    event_offset_days: int = Field(
        default=0,
        ge=0,
        description="Days in the past relative to simulated_date if message mentions a past offset.",
    )


class MessageAnalysis(BaseModel):
    """Single-call LLM analysis: extracts facts and/or classifies query temporal intent."""

    has_facts: bool = Field(
        ...,
        description="True if the message states new or updated facts/events to memorize.",
    )
    facts: list[ExtractedFact] = Field(default_factory=list)
    is_question: bool = Field(
        ...,
        description="True if the user is asking a question to be answered from memory.",
    )
    temporal_intent: TemporalIntentType = Field(
        default="PRESENT",
        description="PRESENT for current state queries; PAST for historical queries.",
    )
    days_ago_start: int | None = Field(
        default=None,
        ge=0,
        description="Oldest days-ago bound if PAST query mentions a timeframe.",
    )
    days_ago_end: int | None = Field(
        default=None,
        ge=0,
        description="Closest days-ago bound if PAST query mentions a timeframe.",
    )
    temporal_reason: str = Field(
        default="Consulta sobre el estado actual.",
        description="Short reason for PRESENT vs PAST classification.",
    )


class QueryIntent(BaseModel):
    """Lightweight structured output for query-only temporal classification."""

    intent: TemporalIntentType = Field(
        default="PRESENT",
        description="PRESENT for current state; PAST for historical queries.",
    )
    days_ago_start: int | None = Field(default=None, ge=0)
    days_ago_end: int | None = Field(default=None, ge=0)
    reason: str = Field(default="Consulta sobre el estado actual.")


class ReconcileDecision(BaseModel):
    """Structured output returned by the memory reconciler."""

    action: ReconcileActionType
    target_fact_id: str | None = Field(
        default=None,
        description="ID of the ACTIVE fact to mark SUPERSEDED when action is INVALIDATE.",
    )
    reason: str = Field(..., description="Short explanation of the decision.")


# ---------- Memory & API Schemas ----------

class FactRecord(BaseModel):
    """Bi-temporal fact persisted per user_id."""

    id: str
    user_id: str
    fact_text: str
    status: FactStatus
    valid_from: datetime
    valid_until: datetime | None = None
    importance: float
    created_at: datetime


class BaselineFactRecord(BaseModel):
    """Standard append-only RAG fact per user_id."""

    id: str
    user_id: str
    fact_text: str
    created_at: datetime


class ReconcileEvent(BaseModel):
    """Audit event emitted during the Write Path."""

    action: ReconcileActionType
    new_fact: str
    new_fact_id: str | None = None
    superseded_fact_id: str | None = None
    superseded_fact_text: str | None = None
    reason: str


class RetrievedFactScore(BaseModel):
    """Fact retrieved by Bi-temporal Read Path with full score breakdown."""

    id: str
    fact_text: str
    status: FactStatus
    valid_from: datetime
    valid_until: datetime | None = None
    importance: float
    cosine_similarity: float
    temporal_decay: float
    final_score: float


class BaselineRetrievedFact(BaseModel):
    """Fact retrieved by Baseline RAG."""

    id: str
    fact_text: str
    cosine_similarity: float
    created_at: datetime


class BaselineCompareResult(BaseModel):
    """Left panel response: standard vector RAG."""

    answer: str
    added_count: int = 0
    retrieved: list[BaselineRetrievedFact] = Field(default_factory=list)


class BitemporalCompareResult(BaseModel):
    """Right panel response: bi-temporal memory engine."""

    answer: str
    temporal_intent: TemporalIntentType
    temporal_reason: str
    actions: list[ReconcileEvent] = Field(default_factory=list)
    retrieved: list[RetrievedFactScore] = Field(default_factory=list)


class CompareRequest(BaseModel):
    """Unified endpoint payload from the single chat input."""

    message: str = Field(..., min_length=1, max_length=2000)
    simulated_date: datetime


class CompareResponse(BaseModel):
    """Parallel comparison returned by POST /chat/compare."""

    simulated_date: datetime
    has_facts: bool
    is_question: bool
    baseline: BaselineCompareResult
    bitemporal: BitemporalCompareResult


class MemoryFactsResponse(BaseModel):
    """User-scoped snapshot of ACTIVE and SUPERSEDED facts."""

    active_count: int
    superseded_count: int
    facts: list[FactRecord]
    baseline_count: int


class ResetResponse(BaseModel):
    """Response after resetting current user's demo memory."""

    status: str
    deleted_facts: int


class TemporalClassification(BaseModel):
    """Temporal classification summary returned to Lovable /query UI."""

    intent: TemporalIntentType
    reason: str


class IngestRequest(BaseModel):
    """Payload to ingest a user message into both memory engines."""

    message: str = Field(..., min_length=1, max_length=2000)


class IngestResponse(BaseModel):
    """Comparison output after ingesting into Baseline and Bi-temporal engines."""

    simulated_now: datetime
    days_elapsed: int
    extracted_facts: list[ExtractedFact]
    baseline_added: list[BaselineFactRecord]
    bitemporal_actions: list[ReconcileEvent]


class QueryRequest(BaseModel):
    """Payload to query both engines simultaneously."""

    question: str = Field(..., min_length=1, max_length=2000)


class QueryResponse(BaseModel):
    """Side-by-side comparison response for the Lovable split-screen UI."""

    simulated_now: datetime
    days_elapsed: int
    temporal_classification: TemporalClassification
    baseline: BaselineCompareResult
    bitemporal: BitemporalCompareResult


class TimeAdvanceRequest(BaseModel):
    """Advance the user's simulated clock forward in days."""

    days: int = Field(default=45, ge=1, le=3650)


class TimeStateResponse(BaseModel):
    """Current simulated clock state."""

    base_time: datetime
    simulated_now: datetime
    days_elapsed: int


class FactsResponse(BaseModel):
    """User-scoped facts snapshot with simulated clock for Lovable inspector."""

    simulated_now: datetime
    days_elapsed: int
    active_count: int
    superseded_count: int
    facts: list[FactRecord]
    baseline_facts: list[BaselineFactRecord]


class SeedResponse(BaseModel):
    """Response after loading the pre-built judge demo scenario."""

    simulated_now: datetime
    days_elapsed: int
    seeded_messages: list[str]
    facts_count: int


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    mock_mode: bool
    provider: str = "unconfigured"


# ---------- External AI Chat Connectors & API Keys ----------

class ApiKeyCreateResponse(BaseModel):
    """Returned once when a user creates or rotates their personal API key."""

    api_key: str
    key_preview: str
    created_at: datetime


class ApiKeyMetaResponse(BaseModel):
    """Non-sensitive metadata for an existing API key."""

    has_key: bool
    key_preview: str | None = None
    created_at: datetime | None = None


class RememberRequest(BaseModel):
    """External AI chat pushes conversation/message to memorize essential facts."""

    message: str = Field(..., min_length=1, max_length=4000)
    simulated_date: datetime | None = None


class RememberResponse(BaseModel):
    """Facts extracted and reconciled by ChronosMem."""

    simulated_now: datetime
    extracted_facts: list[ExtractedFact]
    actions: list[ReconcileEvent]


class RecallRequest(BaseModel):
    """External AI chat queries memory for relevant facts before answering."""

    question: str = Field(..., min_length=1, max_length=2000)
    simulated_date: datetime | None = None


class RecallResponse(BaseModel):
    """Relevant bi-temporal facts + ready-to-inject context block."""

    simulated_now: datetime
    temporal_intent: TemporalIntentType
    temporal_reason: str
    context_block: str
    facts: list[RetrievedFactScore]


class ContextExportResponse(BaseModel):
    """Compact system prompt snapshot of essential active facts for any AI chat."""

    simulated_now: datetime
    active_count: int
    system_prompt: str
    facts: list[FactRecord]


class ChatCompletionMessage(BaseModel):
    """OpenAI-compatible chat message."""

    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible /v1/chat/completions payload."""

    model: str = "chronos-mem"
    messages: list[ChatCompletionMessage] = Field(..., min_length=1)
    temperature: float | None = None
