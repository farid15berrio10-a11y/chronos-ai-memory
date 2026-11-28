from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware

from app.auth import (
    create_access_token,
    decode_access_token,
    ensure_user_exists,
    extract_auth_credential,
    hash_password,
    verify_password,
)
from app.baseline import BaselineRAGService
from app.bitemporal import BitemporalMemoryService
from app.config import Settings, get_settings
from app.database import MemoryStore, to_utc
from app.llm import (
    FallbackLLMProvider,
    GeminiLLMProvider,
    LLMProvider,
    MockLLMProvider,
    OpenAILLMProvider,
)
from app.schemas import (
    ApiKeyCreateResponse,
    ApiKeyMetaResponse,
    AuthResponse,
    BaselineCompareResult,
    BitemporalCompareResult,
    ChatCompletionRequest,
    CompareRequest,
    CompareResponse,
    ContextExportResponse,
    ExtractedFact,
    FactsResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    LoginRequest,
    MemoryFactsResponse,
    MessageAnalysis,
    QueryRequest,
    QueryResponse,
    RecallRequest,
    RecallResponse,
    ReconcileEvent,
    RegisterRequest,
    RememberRequest,
    RememberResponse,
    ResetResponse,
    SeedResponse,
    TemporalClassification,
    TimeAdvanceRequest,
    TimeStateResponse,
    UserPublic,
)

DEMO_SCENARIO_STEPS: list[tuple[int, str, list[ExtractedFact]]] = [
    (
        0,
        "Vivo en Madrid, trabajo como Backend Dev en Empresa A y mi proyecto prioritario es Alpha.",
        [
            ExtractedFact(fact_text="Vivo en Madrid", importance=0.8),
            ExtractedFact(fact_text="Trabajo como Backend Dev en Empresa A", importance=0.9),
            ExtractedFact(fact_text="Mi proyecto prioritario es Alpha", importance=0.9),
        ],
    ),
    (
        5,
        "Me mudé a Barcelona y ahora trabajo como Tech Lead en Empresa B.",
        [
            ExtractedFact(fact_text="Me mudé a Barcelona", importance=0.9),
            ExtractedFact(fact_text="Trabajo como Tech Lead en Empresa B", importance=1.0),
        ],
    ),
]


@dataclass
class AppServices:
    """Container holding store, LLM provider, settings, and memory engines."""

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
            elif openai_provider is not None:
                llm = openai_provider
            else:
                # Zero-config fallback so judges cloning the repo can run the full demo without keys.
                llm = MockLLMProvider()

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


def _require_llm(
    services: AppServices,
) -> tuple[LLMProvider, BaselineRAGService, BitemporalMemoryService]:
    if services.llm is None or services.baseline is None or services.bitemporal is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "No hay API Key configurada. Agrega GEMINI_API_KEY o OPENAI_API_KEY "
                "en backend/.env, o activa USE_MOCK_LLM=true para pruebas locales."
            ),
        )
    return services.llm, services.baseline, services.bitemporal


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
        version="0.2.0",
        description="Multi-user bi-temporal AI memory with automatic reconciliation and exponential decay.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.get_cors_origins(),
        allow_origin_regex=(
            r"^https?://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|"
            r"172\.(1[6-9]|2\d|3[0-1])\.\d+\.\d+)(:\d+)?$"
            r"|^https://[a-z0-9-]+\.(onrender\.com|vercel\.app|trycloudflare\.com|ngrok-free\.app)$"
        ),
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    def get_services() -> AppServices:
        return services

    def get_authenticated_user(
        credential: tuple[str, str] = Depends(extract_auth_credential),
        svc: AppServices = Depends(get_services),
    ) -> UserPublic:
        kind, value = credential
        if kind == "api_key":
            return ensure_user_exists(svc.store.get_user_by_api_key(value))
        user_id = decode_access_token(value, svc.settings)
        return ensure_user_exists(svc.store.get_user_by_id(user_id))

    @app.get("/health", response_model=HealthResponse)
    def health(svc: AppServices = Depends(get_services)) -> HealthResponse:
        return HealthResponse(
            status="ok",
            mock_mode=svc.llm.is_mock if svc.llm is not None else False,
            provider=svc.llm.provider_name if svc.llm is not None else "unconfigured",
        )

    # ---------- Auth Routes ----------

    @app.post("/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
    def register(
        payload: RegisterRequest, svc: AppServices = Depends(get_services)
    ) -> AuthResponse:
        if "@" not in payload.email or "." not in payload.email.split("@")[-1]:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Ingresa un correo electrónico válido.",
            )

        username_taken, email_taken = svc.store.user_exists(
            payload.username, payload.email
        )
        if username_taken or email_taken:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="El usuario o correo electrónico ya está registrado.",
            )

        user = svc.store.create_user(
            username=payload.username,
            email=payload.email,
            password_hash=hash_password(payload.password),
        )
        token = create_access_token(user.id, user.username, svc.settings)
        return AuthResponse(access_token=token, user=user)

    @app.post("/auth/login", response_model=AuthResponse)
    def login(
        payload: LoginRequest, svc: AppServices = Depends(get_services)
    ) -> AuthResponse:
        auth_row = svc.store.get_user_auth_by_identifier(payload.identifier)
        if auth_row is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Credenciales inválidas.",
            )
        user, password_hash = auth_row
        if not verify_password(payload.password, password_hash):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Credenciales inválidas.",
            )
        token = create_access_token(user.id, user.username, svc.settings)
        return AuthResponse(access_token=token, user=user)

    @app.get("/auth/me", response_model=UserPublic)
    def me(current_user: UserPublic = Depends(get_authenticated_user)) -> UserPublic:
        return current_user

    # ---------- Dual-Engine Compare & Memory Routes (User-Isolated) ----------

    @app.post("/chat/compare", response_model=CompareResponse)
    def chat_compare(
        payload: CompareRequest,
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> CompareResponse:
        llm, baseline, bitemporal = _require_llm(svc)
        sim_date = to_utc(payload.simulated_date)
        analysis = llm.analyze_message(payload.message)

        added_count = 0
        actions: list[ReconcileEvent] = []

        if analysis.has_facts and analysis.facts:
            embeddings = llm.embed_batch([fact.fact_text for fact in analysis.facts])
            facts_with_embeddings = list(zip(analysis.facts, embeddings))
            baseline_inserted = baseline.ingest_facts(
                user_id=current_user.id,
                fact_texts_with_embeddings=[
                    (fact.fact_text, emb) for fact, emb in facts_with_embeddings
                ],
                simulated_date=sim_date,
            )
            added_count = len(baseline_inserted)
            actions = bitemporal.write_facts(
                user_id=current_user.id,
                extracted_with_embeddings=facts_with_embeddings,
                simulated_date=sim_date,
            )

        if analysis.is_question:
            q_emb = llm.embed(payload.message)
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_base = pool.submit(
                    baseline.query,
                    current_user.id,
                    payload.message,
                    q_emb,
                    sim_date,
                    added_count,
                )
                f_bitemp = pool.submit(
                    bitemporal.query,
                    current_user.id,
                    analysis,
                    payload.message,
                    q_emb,
                    sim_date,
                    actions,
                )
                baseline_res = f_base.result()
                bitemporal_res = f_bitemp.result()
        else:
            summary_actions = ", ".join(
                f"{ev.action}: {ev.new_fact}" for ev in actions
            ) or "Sin cambios."
            baseline_res = BaselineCompareResult(
                answer=(
                    f"Guardado en RAG estándar ({added_count} registro(s) añadidos sin validar conflictos)."
                ),
                added_count=added_count,
                retrieved=[],
            )
            bitemporal_res = BitemporalCompareResult(
                answer=f"Reconciliación completada — {summary_actions}",
                temporal_intent=analysis.temporal_intent,
                temporal_reason=analysis.temporal_reason,
                actions=actions,
                retrieved=[],
            )

        return CompareResponse(
            simulated_date=sim_date,
            has_facts=analysis.has_facts,
            is_question=analysis.is_question,
            baseline=baseline_res,
            bitemporal=bitemporal_res,
        )

    @app.get("/memory/facts", response_model=MemoryFactsResponse)
    def list_memory_facts(
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> MemoryFactsResponse:
        facts = svc.store.list_facts(user_id=current_user.id)
        baseline_facts = svc.store.list_baseline_facts(user_id=current_user.id)
        active_count = sum(1 for f in facts if f.status == "ACTIVE")
        superseded_count = sum(1 for f in facts if f.status == "SUPERSEDED")
        return MemoryFactsResponse(
            active_count=active_count,
            superseded_count=superseded_count,
            facts=facts,
            baseline_count=len(baseline_facts),
        )

    @app.post("/memory/reset", response_model=ResetResponse)
    def reset_memory(
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> ResetResponse:
        deleted = svc.store.reset_user_memory(user_id=current_user.id)
        return ResetResponse(status="reset", deleted_facts=deleted)

    # ---------- Lovable UI Endpoints (User-Isolated + Per-User Clock) ----------

    def _ingest_for_user(
        svc: AppServices,
        user_id: str,
        message: str,
        preextracted: list[ExtractedFact] | None = None,
    ) -> IngestResponse:
        llm, baseline, bitemporal = _require_llm(svc)
        _, simulated_now, days_elapsed = svc.store.get_user_clock(user_id)
        if preextracted is not None:
            extracted = preextracted
        else:
            analysis = llm.analyze_message(message)
            extracted = analysis.facts or [
                ExtractedFact(fact_text=message.strip(), importance=0.75)
            ]

        embeddings = llm.embed_batch([fact.fact_text for fact in extracted])
        extracted_with_embeddings = list(zip(extracted, embeddings))
        baseline_added = baseline.ingest_facts(
            user_id=user_id,
            fact_texts_with_embeddings=[
                (fact.fact_text, emb) for fact, emb in extracted_with_embeddings
            ],
            simulated_date=simulated_now,
        )
        bitemporal_actions = bitemporal.write_facts(
            user_id=user_id,
            extracted_with_embeddings=extracted_with_embeddings,
            simulated_date=simulated_now,
        )
        return IngestResponse(
            simulated_now=simulated_now,
            days_elapsed=days_elapsed,
            extracted_facts=extracted,
            baseline_added=baseline_added,
            bitemporal_actions=bitemporal_actions,
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(
        payload: IngestRequest,
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> IngestResponse:
        return _ingest_for_user(svc, current_user.id, payload.message)

    @app.post("/query", response_model=QueryResponse)
    def query(
        payload: QueryRequest,
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> QueryResponse:
        llm, baseline, bitemporal = _require_llm(svc)
        _, simulated_now, days_elapsed = svc.store.get_user_clock(current_user.id)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_intent = pool.submit(llm.classify_query_intent, payload.question)
            f_emb = pool.submit(llm.embed, payload.question)
            q_intent = f_intent.result()
            q_emb = f_emb.result()

        query_analysis = MessageAnalysis(
            has_facts=False,
            facts=[],
            is_question=True,
            temporal_intent=q_intent.intent,
            days_ago_start=q_intent.days_ago_start,
            days_ago_end=q_intent.days_ago_end,
            temporal_reason=q_intent.reason,
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_base = pool.submit(
                baseline.query,
                current_user.id,
                payload.question,
                q_emb,
                simulated_now,
            )
            f_bitemp = pool.submit(
                bitemporal.query,
                current_user.id,
                query_analysis,
                payload.question,
                q_emb,
                simulated_now,
            )
            baseline_res = f_base.result()
            bitemporal_res = f_bitemp.result()

        return QueryResponse(
            simulated_now=simulated_now,
            days_elapsed=days_elapsed,
            temporal_classification=TemporalClassification(
                intent=bitemporal_res.temporal_intent,
                reason=bitemporal_res.temporal_reason,
            ),
            baseline=baseline_res,
            bitemporal=bitemporal_res,
        )

    @app.post("/time/advance", response_model=TimeStateResponse)
    def advance_time(
        payload: TimeAdvanceRequest,
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> TimeStateResponse:
        base_time, simulated_now, days_elapsed = svc.store.advance_user_clock(
            current_user.id, payload.days
        )
        return TimeStateResponse(
            base_time=base_time,
            simulated_now=simulated_now,
            days_elapsed=days_elapsed,
        )

    @app.get("/facts", response_model=FactsResponse)
    def list_facts(
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> FactsResponse:
        _, simulated_now, days_elapsed = svc.store.get_user_clock(current_user.id)
        all_facts = svc.store.list_facts(user_id=current_user.id)
        baseline_facts = svc.store.list_baseline_facts(user_id=current_user.id)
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
    def seed_demo(
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> SeedResponse:
        _require_llm(svc)
        svc.store.reset_user_clock_and_memory(current_user.id)
        messages: list[str] = []
        for advance_days, msg, pre_facts in DEMO_SCENARIO_STEPS:
            if advance_days > 0:
                svc.store.advance_user_clock(current_user.id, advance_days)
            _ingest_for_user(svc, current_user.id, msg, preextracted=pre_facts)
            messages.append(msg)

        _, simulated_now, days_elapsed = svc.store.get_user_clock(current_user.id)
        facts_count = len(svc.store.list_facts(user_id=current_user.id))
        return SeedResponse(
            simulated_now=simulated_now,
            days_elapsed=days_elapsed,
            seeded_messages=messages,
            facts_count=facts_count,
        )

    @app.post("/demo/reset", response_model=TimeStateResponse)
    def reset_demo(
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> TimeStateResponse:
        base_time, simulated_now, days_elapsed = svc.store.reset_user_clock_and_memory(
            current_user.id
        )
        return TimeStateResponse(
            base_time=base_time,
            simulated_now=simulated_now,
            days_elapsed=days_elapsed,
        )

    # ---------- External AI Chat Connectors (API Keys, REST Hub, OpenAI Proxy, MCP) ----------

    @app.get("/auth/api-key", response_model=ApiKeyMetaResponse)
    def get_api_key_info(
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> ApiKeyMetaResponse:
        meta = svc.store.get_api_key_meta(current_user.id)
        if meta is None:
            return ApiKeyMetaResponse(has_key=False)
        preview, created_at = meta
        return ApiKeyMetaResponse(
            has_key=True, key_preview=preview, created_at=created_at
        )

    @app.post("/auth/api-key", response_model=ApiKeyCreateResponse)
    def rotate_api_key(
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> ApiKeyCreateResponse:
        raw_key, preview, created_at = svc.store.create_or_rotate_api_key(
            current_user.id
        )
        return ApiKeyCreateResponse(
            api_key=raw_key, key_preview=preview, created_at=created_at
        )

    def _recall_for_user(
        svc: AppServices,
        user_id: str,
        question: str,
        simulated_date_override=None,
    ) -> RecallResponse:
        llm, _, bitemporal = _require_llm(svc)
        _, clock_now, _ = svc.store.get_user_clock(user_id)
        sim_date = (
            to_utc(simulated_date_override)
            if simulated_date_override is not None
            else clock_now
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_intent = pool.submit(llm.classify_query_intent, question)
            f_emb = pool.submit(llm.embed, question)
            q_intent = f_intent.result()
            q_emb = f_emb.result()

        query_analysis = MessageAnalysis(
            has_facts=False,
            facts=[],
            is_question=True,
            temporal_intent=q_intent.intent,
            days_ago_start=q_intent.days_ago_start,
            days_ago_end=q_intent.days_ago_end,
            temporal_reason=q_intent.reason,
        )
        hits = bitemporal.retrieve_ranked_facts(
            user_id=user_id,
            analysis=query_analysis,
            query_embedding=q_emb,
            simulated_date=sim_date,
        )
        lines = bitemporal.format_context_lines(hits)
        context_block = (
            f"[MEMORIA BI-TEMPORAL CHRONOSMEM | Fecha: {sim_date.date()}]\n"
            + ("\n".join(f"- {line}" for line in lines) if lines else "- Sin hechos relevantes registrados.")
        )
        return RecallResponse(
            simulated_now=sim_date,
            temporal_intent=q_intent.intent,
            temporal_reason=q_intent.reason,
            context_block=context_block,
            facts=hits,
        )

    def _remember_for_user(
        svc: AppServices,
        user_id: str,
        message: str,
        simulated_date_override=None,
    ) -> RememberResponse:
        llm, baseline, bitemporal = _require_llm(svc)
        _, clock_now, _ = svc.store.get_user_clock(user_id)
        sim_date = (
            to_utc(simulated_date_override)
            if simulated_date_override is not None
            else clock_now
        )
        analysis = llm.analyze_message(message)
        if not analysis.has_facts or not analysis.facts:
            return RememberResponse(
                simulated_now=sim_date,
                extracted_facts=[],
                actions=[],
            )
        embeddings = llm.embed_batch([f.fact_text for f in analysis.facts])
        facts_with_embeddings = list(zip(analysis.facts, embeddings))
        baseline.ingest_facts(
            user_id=user_id,
            fact_texts_with_embeddings=[
                (f.fact_text, emb) for f, emb in facts_with_embeddings
            ],
            simulated_date=sim_date,
        )
        actions = bitemporal.write_facts(
            user_id=user_id,
            extracted_with_embeddings=facts_with_embeddings,
            simulated_date=sim_date,
        )
        return RememberResponse(
            simulated_now=sim_date,
            extracted_facts=analysis.facts,
            actions=actions,
        )

    @app.get("/v1/memory/context", response_model=ContextExportResponse)
    def export_active_context(
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> ContextExportResponse:
        _, simulated_now, _ = svc.store.get_user_clock(current_user.id)
        active_facts = svc.store.list_facts(user_id=current_user.id, status="ACTIVE")
        active_facts.sort(key=lambda f: f.importance, reverse=True)
        lines = [
            f"- {f.fact_text} (vigente desde {f.valid_from.date()})"
            for f in active_facts
        ]
        prompt = (
            f"Contexto personal vigente del usuario ({current_user.username}) al {simulated_now.date()} "
            "(memoria reconciliada sin contradicciones):\n"
            + ("\n".join(lines) if lines else "- Sin hechos activos registrados aún.")
        )
        return ContextExportResponse(
            simulated_now=simulated_now,
            active_count=len(active_facts),
            system_prompt=prompt,
            facts=active_facts,
        )

    @app.post("/v1/memory/remember", response_model=RememberResponse)
    def remember_external(
        payload: RememberRequest,
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> RememberResponse:
        return _remember_for_user(
            svc, current_user.id, payload.message, payload.simulated_date
        )

    @app.post("/v1/memory/recall", response_model=RecallResponse)
    def recall_external(
        payload: RecallRequest,
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> RecallResponse:
        return _recall_for_user(
            svc, current_user.id, payload.question, payload.simulated_date
        )

    @app.post("/v1/chat/completions")
    def openai_compatible_chat(
        payload: ChatCompletionRequest,
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ) -> dict:
        """OpenAI-compatible endpoint: auto-remembers facts and injects bi-temporal memory."""
        llm, _, _ = _require_llm(svc)
        user_messages = [m.content for m in payload.messages if m.role == "user"]
        last_user_msg = user_messages[-1] if user_messages else payload.messages[-1].content

        remembered = _remember_for_user(svc, current_user.id, last_user_msg)
        recalled = _recall_for_user(svc, current_user.id, last_user_msg)

        lines = [
            f"{f.fact_text} [{f.status}, desde {f.valid_from.date()}"
            + (f" hasta {f.valid_until.date()}]" if f.valid_until else " (vigente)]")
            for f in recalled.facts
        ]
        answer = llm.generate_answer(
            question=last_user_msg,
            context_facts=lines,
            mode_label="ChronosMem Connected AI",
            simulated_date_iso=recalled.simulated_now.date().isoformat(),
        )

        return {
            "id": f"chatcmpl-chronos-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "chronos_memory": {
                "simulated_now": recalled.simulated_now.isoformat(),
                "temporal_intent": recalled.temporal_intent,
                "actions": [a.model_dump(mode="json") for a in remembered.actions],
                "facts_used": [f.model_dump(mode="json") for f in recalled.facts],
            },
        }

    @app.post("/mcp")
    async def mcp_endpoint(
        request: Request,
        current_user: UserPublic = Depends(get_authenticated_user),
        svc: AppServices = Depends(get_services),
    ):
        """Streamable HTTP MCP JSON-RPC 2.0 server exposing ChronosMem tools to AI chats."""
        body = await request.json()
        req_id = body.get("id")
        method = body.get("method", "")
        params = body.get("params") or {}

        if method.startswith("notifications/") or req_id is None:
            return Response(status_code=status.HTTP_204_NO_CONTENT)

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "chronos-mem", "version": "1.0.0"},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {
                            "name": "remember_fact",
                            "description": (
                                "Extrae y reconcilia hechos esenciales del usuario en la memoria bi-temporal "
                                "(invalida contradicciones previas y conserva historial)."
                            ),
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "message": {
                                        "type": "string",
                                        "description": "Texto o mensaje del usuario con hechos a recordar.",
                                    }
                                },
                                "required": ["message"],
                            },
                        },
                        {
                            "name": "recall_memory",
                            "description": (
                                "Consulta la memoria bi-temporal del usuario (distinguiendo presente ACTIVE "
                                "vs pasado SUPERSEDED con decaimiento temporal)."
                            ),
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "question": {
                                        "type": "string",
                                        "description": "Pregunta o tema a consultar en la memoria.",
                                    }
                                },
                                "required": ["question"],
                            },
                        },
                        {
                            "name": "list_active_facts",
                            "description": "Lista todos los hechos vigentes (ACTIVE) del usuario.",
                            "inputSchema": {"type": "object", "properties": {}},
                        },
                    ]
                },
            }

        if method == "tools/call":
            tool_name = params.get("name")
            args = params.get("arguments") or {}

            if tool_name == "remember_fact":
                res = _remember_for_user(svc, current_user.id, str(args.get("message", "")))
                summary = "\n".join(
                    f"- {a.action}: {a.new_fact} ({a.reason})" for a in res.actions
                ) or "No se detectaron hechos nuevos para almacenar."
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": summary}]},
                }

            if tool_name == "recall_memory":
                res = _recall_for_user(svc, current_user.id, str(args.get("question", "")))
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": res.context_block}]},
                }

            if tool_name == "list_active_facts":
                _, sim_now, _ = svc.store.get_user_clock(current_user.id)
                active = svc.store.list_facts(user_id=current_user.id, status="ACTIVE")
                text = (
                    f"Hechos activos al {sim_now.date()}:\n"
                    + ("\n".join(f"- {f.fact_text}" for f in active) if active else "- Ninguno.")
                )
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": text}]},
                }

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    return app


app = create_app()
