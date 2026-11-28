from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field

FactStatus = Literal["ACTIVE", "SUPERSEDED"]
ReconcileActionType = Literal["ADD", "INVALIDATE", "NOOP"]
TemporalIntentType = Literal["PRESENT", "PAST"]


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
        description="Days in the past relative to now if the message explicitly references a past event.",
    )


class ExtractionResult(BaseModel):
    """Structured output returned by the atomic fact extractor."""

    facts: list[ExtractedFact] = Field(default_factory=list)


class ReconcileDecision(BaseModel):
    """Structured output returned by the memory reconciler."""

    action: ReconcileActionType
    target_fact_id: str | None = Field(
        default=None,
        description="ID of the ACTIVE fact to mark SUPERSEDED when action is INVALIDATE.",
    )
    reason: str = Field(..., description="Short explanation of the decision.")


class TemporalClassification(BaseModel):
    """Structured output classifying whether a query asks about present or past."""

    intent: TemporalIntentType
    days_ago_start: int | None = Field(
        default=None,
        ge=0,
        description="Lower bound (furthest days ago) if PAST query mentions a timeframe.",
    )
    days_ago_end: int | None = Field(
        default=None,
        ge=0,
        description="Upper bound (closest days ago) if PAST query mentions a timeframe.",
    )
    reason: str = Field(..., description="Why the query was classified as PRESENT or PAST.")


class FactRecord(BaseModel):
    """Bi-temporal fact persisted in the facts table."""

    id: str
    fact_text: str
    status: FactStatus
    valid_from: datetime
    valid_until: datetime | None = None
    importance: float
    created_at: datetime


class BaselineFactRecord(BaseModel):
    """Standard append-only RAG fact."""

    id: str
    fact_text: str
    created_at: datetime


class ReconcileEvent(BaseModel):
    """Audit event emitted during the Write Path for UI visualization."""

    action: ReconcileActionType
    new_fact: str
    new_fact_id: str | None = None
    superseded_fact_id: str | None = None
    superseded_fact_text: str | None = None
    reason: str


class IngestRequest(BaseModel):
    """Payload to ingest a user message into both memory engines."""

    message: str = Field(..., min_length=1)


class IngestResponse(BaseModel):
    """Comparison output after ingesting into Baseline and Bi-temporal engines."""

    simulated_now: datetime
    extracted_facts: list[ExtractedFact]
    baseline_added: list[BaselineFactRecord]
    bitemporal_actions: list[ReconcileEvent]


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


class BaselineEngineResult(BaseModel):
    """Left panel response: standard vector RAG."""

    answer: str
    retrieved: list[BaselineRetrievedFact]


class BitemporalEngineResult(BaseModel):
    """Right panel response: bi-temporal memory engine."""

    answer: str
    retrieved: list[RetrievedFactScore]


class QueryRequest(BaseModel):
    """Payload to query both engines simultaneously."""

    question: str = Field(..., min_length=1)


class QueryResponse(BaseModel):
    """Side-by-side comparison response for the split-screen demo."""

    simulated_now: datetime
    days_elapsed: int
    temporal_classification: TemporalClassification
    baseline: BaselineEngineResult
    bitemporal: BitemporalEngineResult


class TimeAdvanceRequest(BaseModel):
    """Advance the simulated clock forward in days."""

    days: int = Field(default=45, ge=1, le=3650)


class TimeStateResponse(BaseModel):
    """Current simulated clock state."""

    base_time: datetime
    simulated_now: datetime
    days_elapsed: int


class FactsResponse(BaseModel):
    """Full snapshot of facts for the live inspector."""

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
    simulated_now: datetime
    days_elapsed: int
