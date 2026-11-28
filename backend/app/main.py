from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.baseline import BaselineRAGService
from app.bitemporal import BitemporalMemoryService
from app.config import Settings, get_settings
from app.database import MemoryStore
from app.llm import (
    FallbackLLMProvider,
    GeminiLLMProvider,
    LLMProvider,
    MockLLMProvider,
    OpenAILLMProvider,
)
from app.schemas import (
    FactsResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SeedResponse,
    TimeAdvanceRequest,
    TimeStateResponse,
)
from app.seed import DEMO_SCENARIO_STEPS


@dataclass
class AppServices:
    """Container holding store, LLM provider, and memory engines."""

    settings: Settings
    store: MemoryStore
    llm: LLMProvider | None
    baseline: BaselineRAGService | None
    bitemporal: BitemporalMemoryService | None


def _build_services(
    settings: Settings,
    store: MemoryStore | None = None,
    llm_override: LLMProvider | None = None,
) -> AppServices:
    active_store = store or MemoryStore(db_path=settings.db_path)

    llm: LLMProvider | None = llm_override
    if llm is None:
        if settings.use_mock_llm:
            llm = MockLLMProvider()
        else:
            openai_provider = (
                OpenAILLMProvider(
                    api_key=settings.openai_api_key.strip(),
                    model=settings.openai_model,
                    embedding_model=settings.openai_embedding_model,
                )
                if settings.openai_api_key.strip()
                else None
            )
            gemini_provider = (
                GeminiLLMProvider(
                    api_key=settings.gemini_api_key.strip(),
                    model=settings.gemini_model,
                    embedding_model=settings.gemini_embedding_model,
                )
                if settings.gemini_api_key.strip()
                else None
            )

            pref = settings.llm_provider.strip().lower()
            if pref == "openai" and openai_provider is not None:
                llm = (
                    FallbackLLMProvider(openai_provider, gemini_provider)
                    if gemini_provider is not None
                    else openai_provider
                )
            elif gemini_provider is not None:
                llm = (
                    FallbackLLMProvider(gemini_provider, openai_provider)
                    if openai_provider is not None
                    else gemini_provider
                )
            else:
                llm = openai_provider

    baseline = (
        BaselineRAGService(active_store, llm, top_k=settings.top_k_retrieval)
        if llm is not None
        else None
    )
    bitemporal = (
        BitemporalMemoryService(
            active_store,
            llm,
            lambda_decay=settings.lambda_decay,
            top_k_conflicts=settings.top_k_conflicts,
            top_k_retrieval=settings.top_k_retrieval,
        )
        if llm is not None
        else None
    )

    return AppServices(
        settings=settings,
        store=active_store,
        llm=llm,
        baseline=baseline,
        bitemporal=bitemporal,
    )


def _require_llm(services: AppServices) -> tuple[LLMProvider, BaselineRAGService, BitemporalMemoryService]:
    if services.llm is None or services.baseline is None or services.bitemporal is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "GEMINI_API_KEY no configurada. Agrégala en backend/.env "
                "o activa USE_MOCK_LLM=true para pruebas locales sin API key."
            ),
        )
    return services.llm, services.baseline, services.bitemporal


def _ingest_message(services: AppServices, message: str) -> IngestResponse:
    llm, baseline, bitemporal = _require_llm(services)
    simulated_now = services.store.get_simulated_now()
    extracted = llm.extract_facts(message)
    extracted_with_embeddings = [(fact, llm.embed(fact.fact_text)) for fact in extracted]

    baseline_added = baseline.ingest_facts(
        [(fact.fact_text, emb) for fact, emb in extracted_with_embeddings],
        simulated_now=simulated_now,
    )
    bitemporal_actions = bitemporal.write_facts(
        extracted_with_embeddings=extracted_with_embeddings,
        simulated_now=simulated_now,
    )
    return IngestResponse(
        simulated_now=simulated_now,
        extracted_facts=extracted,
        baseline_added=baseline_added,
        bitemporal_actions=bitemporal_actions,
    )


def create_app(
    settings: Settings | None = None,
    store: MemoryStore | None = None,
    llm_override: LLMProvider | None = None,
) -> FastAPI:
    """Create and configure the ChronosMem FastAPI application."""
    active_settings = settings or get_settings()
    services = _build_services(active_settings, store=store, llm_override=llm_override)

    app = FastAPI(
        title="ChronosMem API",
        version="0.1.0",
        description="Bi-temporal AI memory with automatic reconciliation and exponential decay.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_services() -> AppServices:
        return services

    @app.get("/health", response_model=HealthResponse)
    def health(svc: AppServices = Depends(get_services)) -> HealthResponse:
        _, simulated_now, days_elapsed = svc.store.get_clock_state()
        return HealthResponse(
            status="ok",
            mock_mode=svc.llm.is_mock if svc.llm is not None else False,
            provider=svc.llm.provider_name if svc.llm is not None else "unconfigured",
            simulated_now=simulated_now,
            days_elapsed=days_elapsed,
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(payload: IngestRequest, svc: AppServices = Depends(get_services)) -> IngestResponse:
        return _ingest_message(svc, payload.message)

    @app.post("/query", response_model=QueryResponse)
    def query(payload: QueryRequest, svc: AppServices = Depends(get_services)) -> QueryResponse:
        llm, baseline, bitemporal = _require_llm(svc)
        _, simulated_now, days_elapsed = svc.store.get_clock_state()
        q_emb = llm.embed(payload.question)

        baseline_res = baseline.query(payload.question, q_emb, simulated_now)
        temporal_class, bitemporal_res = bitemporal.query(
            payload.question, q_emb, simulated_now
        )
        return QueryResponse(
            simulated_now=simulated_now,
            days_elapsed=days_elapsed,
            temporal_classification=temporal_class,
            baseline=baseline_res,
            bitemporal=bitemporal_res,
        )

    @app.post("/time/advance", response_model=TimeStateResponse)
    def advance_time(
        payload: TimeAdvanceRequest, svc: AppServices = Depends(get_services)
    ) -> TimeStateResponse:
        base_time, simulated_now, days_elapsed = svc.store.advance_simulated_time(payload.days)
        return TimeStateResponse(
            base_time=base_time,
            simulated_now=simulated_now,
            days_elapsed=days_elapsed,
        )

    @app.get("/facts", response_model=FactsResponse)
    def list_facts(svc: AppServices = Depends(get_services)) -> FactsResponse:
        _, simulated_now, days_elapsed = svc.store.get_clock_state()
        all_facts = svc.store.list_facts()
        baseline_facts = svc.store.list_baseline_facts()
        active_count = sum(1 for f in all_facts if f.status == "ACTIVE")
        superseded_count = sum(1 for f in all_facts if f.status == "SUPERSEDED")
        return FactsResponse(
            simulated_now=simulated_now,
            days_elapsed=days_elapsed,
            active_count=active_count,
            superseded_count=superseded_count,
            facts=all_facts,
            baseline_facts=baseline_facts,
        )

    @app.post("/demo/seed", response_model=SeedResponse)
    def seed_demo(svc: AppServices = Depends(get_services)) -> SeedResponse:
        _require_llm(svc)
        svc.store.reset_all()
        messages: list[str] = []
        for advance_days, msg in DEMO_SCENARIO_STEPS:
            if advance_days > 0:
                svc.store.advance_simulated_time(advance_days)
            _ingest_message(svc, msg)
            messages.append(msg)

        _, simulated_now, days_elapsed = svc.store.get_clock_state()
        facts_count = len(svc.store.list_facts())
        return SeedResponse(
            simulated_now=simulated_now,
            days_elapsed=days_elapsed,
            seeded_messages=messages,
            facts_count=facts_count,
        )

    @app.post("/demo/reset", response_model=TimeStateResponse)
    def reset_demo(svc: AppServices = Depends(get_services)) -> TimeStateResponse:
        base_time, simulated_now, days_elapsed = svc.store.reset_all()
        return TimeStateResponse(
            base_time=base_time,
            simulated_now=simulated_now,
            days_elapsed=days_elapsed,
        )

    return app


app = create_app()
