from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app.config import Settings
from app.database import MemoryStore
from app.llm import FallbackLLMProvider, MockLLMProvider
from app.main import create_app


def _make_test_client() -> TestClient:
    store = MemoryStore(db_path=":memory:")
    settings = Settings(
        lambda_decay=0.03,
        use_mock_llm=True,
        jwt_secret="test-secret-for-pytest-only-32-chars",
    )
    app = create_app(settings=settings, store=store, llm_override=MockLLMProvider())
    return TestClient(app)


def _register_and_headers(client: TestClient, username: str, email: str) -> dict[str, str]:
    res = client.post(
        "/auth/register",
        json={"username": username, "email": email, "password": "password123"},
    )
    assert res.status_code == 201
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_auth_flow_and_user_isolation() -> None:
    client = _make_test_client()

    # Protected routes reject unauthenticated requests
    assert client.get("/auth/me").status_code == 401
    assert client.get("/memory/facts").status_code == 401

    # Register returns auto-login token
    headers_a = _register_and_headers(client, "alice", "alice@example.com")
    me_a = client.get("/auth/me", headers=headers_a)
    assert me_a.status_code == 200
    assert me_a.json()["username"] == "alice"

    # Duplicate email or username returns 409
    dup = client.post(
        "/auth/register",
        json={"username": "alice", "email": "alice2@example.com", "password": "password123"},
    )
    assert dup.status_code == 409

    # Wrong password returns 401
    bad_login = client.post(
        "/auth/login",
        json={"identifier": "alice@example.com", "password": "wrongpassword"},
    )
    assert bad_login.status_code == 401

    # Valid login works
    good_login = client.post(
        "/auth/login",
        json={"identifier": "alice", "password": "password123"},
    )
    assert good_login.status_code == 200
    assert good_login.json()["user"]["email"] == "alice@example.com"

    # User isolation: User A stores a fact; User B sees 0 facts
    day1 = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc).isoformat()
    client.post(
        "/chat/compare",
        headers=headers_a,
        json={"message": "Me mudo a Bogotá.", "simulated_date": day1},
    )
    headers_b = _register_and_headers(client, "bob", "bob@example.com")
    assert client.get("/memory/facts", headers=headers_a).json()["active_count"] == 1
    assert client.get("/memory/facts", headers=headers_b).json()["active_count"] == 0


def test_hackathon_quick_script_bogota_cartagena_presupuesto() -> None:
    client = _make_test_client()
    headers = _register_and_headers(client, "demo_user", "demo@example.com")

    day1 = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
    day45 = day1 + timedelta(days=44)

    # 1. Día 1
    r1 = client.post(
        "/chat/compare",
        headers=headers,
        json={
            "message": "Me mudo a Bogotá y mi presupuesto es de $5,000.",
            "simulated_date": day1.isoformat(),
        },
    )
    assert r1.status_code == 200
    assert r1.json()["has_facts"] is True
    assert len(r1.json()["bitemporal"]["actions"]) == 2

    # 2. Día 45
    r2 = client.post(
        "/chat/compare",
        headers=headers,
        json={
            "message": "Cancelé Bogotá, me quedé en Cartagena y recortaron el presupuesto a $2,000.",
            "simulated_date": day45.isoformat(),
        },
    )
    assert r2.status_code == 200
    actions = [a["action"] for a in r2.json()["bitemporal"]["actions"]]
    assert actions == ["INVALIDATE", "INVALIDATE"]

    facts_res = client.get("/memory/facts", headers=headers).json()
    assert facts_res["active_count"] == 2
    assert facts_res["superseded_count"] == 2
    assert facts_res["baseline_count"] == 4

    # 3. Q1 (Presente)
    q1 = client.post(
        "/chat/compare",
        headers=headers,
        json={
            "message": "¿Presupuesto actual y dónde estoy?",
            "simulated_date": day45.isoformat(),
        },
    )
    assert q1.status_code == 200
    data_q1 = q1.json()
    assert data_q1["bitemporal"]["temporal_intent"] == "PRESENT"
    bitemp_texts = [f["fact_text"] for f in data_q1["bitemporal"]["retrieved"]]
    base_texts = [f["fact_text"] for f in data_q1["baseline"]["retrieved"]]
    assert any("Cartagena" in t for t in bitemp_texts)
    assert any("2,000" in t for t in bitemp_texts)
    assert not any(t == "Me mudo a Bogotá" for t in bitemp_texts)
    assert not any("5,000" in t for t in bitemp_texts)
    assert any(t == "Me mudo a Bogotá" or "5,000" in t for t in base_texts)

    # 4. Q2 (Pasado)
    q2 = client.post(
        "/chat/compare",
        headers=headers,
        json={
            "message": "¿Cuánto presupuesto tenía al principio?",
            "simulated_date": day45.isoformat(),
        },
    )
    assert q2.status_code == 200
    data_q2 = q2.json()
    assert data_q2["bitemporal"]["temporal_intent"] == "PAST"
    past_texts = [f["fact_text"] for f in data_q2["bitemporal"]["retrieved"]]
    assert any("5,000" in t for t in past_texts)

    # Reset user memory cleanly
    reset_res = client.post("/memory/reset", headers=headers)
    assert reset_res.status_code == 200
    assert client.get("/memory/facts", headers=headers).json()["active_count"] == 0


def test_exponential_decay_outranks_stale_active_fact() -> None:
    from app.bitemporal import BitemporalMemoryService
    from app.schemas import MessageAnalysis

    store = MemoryStore(db_path=":memory:")
    llm = MockLLMProvider()
    service = BitemporalMemoryService(store=store, llm=llm, lambda_decay=0.03)
    user = store.create_user("decay_u", "decay@example.com", "hash")

    t0 = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
    t45 = t0 + timedelta(days=45)

    store.insert_fact(
        user_id=user.id,
        fact_text="Estoy revisando el proyecto Alpha",
        embedding=llm.embed("Estoy revisando el proyecto Alpha"),
        valid_from=t0,
        importance=0.7,
        created_at=t0,
    )
    store.insert_fact(
        user_id=user.id,
        fact_text="Estoy revisando el proyecto Beta",
        embedding=llm.embed("Estoy revisando el proyecto Beta"),
        valid_from=t45,
        importance=0.7,
        created_at=t45,
    )

    analysis = MessageAnalysis(
        has_facts=False,
        is_question=True,
        temporal_intent="PRESENT",
    )
    res = service.query(
        user_id=user.id,
        analysis=analysis,
        question="¿Qué proyecto estoy revisando?",
        query_embedding=llm.embed("¿Qué proyecto estoy revisando?"),
        simulated_date=t45,
    )
    assert len(res.retrieved) == 2
    assert "Beta" in res.retrieved[0].fact_text
    assert res.retrieved[0].temporal_decay == 1.0
    assert res.retrieved[1].temporal_decay < 0.3
    assert res.retrieved[0].final_score > res.retrieved[1].final_score


def test_fallback_provider_uses_secondary_on_generation_failure() -> None:
    class FailingPrimary(MockLLMProvider):
        provider_name = "primary"

        def analyze_message(self, message: str):
            raise RuntimeError("503 overloaded")

    secondary = MockLLMProvider()
    secondary.provider_name = "secondary"
    combo = FallbackLLMProvider(primary=FailingPrimary(), fallback=secondary)
    assert combo.provider_name == "primary+secondary"
    analysis = combo.analyze_message("Me mudo a Bogotá.")
    assert analysis.has_facts is True
    assert any("Bogotá" in f.fact_text for f in analysis.facts)


def test_zero_config_defaults_to_mock_provider_when_no_api_keys() -> None:
    store = MemoryStore(db_path=":memory:")
    settings = Settings(
        openai_api_key="",
        gemini_api_key="",
        use_mock_llm=False,
        jwt_secret="test-secret-for-pytest-only-32-chars",
    )
    app = create_app(settings=settings, store=store)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["mock_mode"] is True
    assert health.json()["provider"] == "mock"


def test_lovable_endpoints_are_user_isolated_with_per_user_clock() -> None:
    client = _make_test_client()
    assert client.get("/facts").status_code == 401
    assert client.post("/demo/seed").status_code == 401

    headers_a = _register_and_headers(client, "user_lovable_a", "a@lovable.dev")
    headers_b = _register_and_headers(client, "user_lovable_b", "b@lovable.dev")

    seed_a = client.post("/demo/seed", headers=headers_a)
    assert seed_a.status_code == 200
    assert seed_a.json()["days_elapsed"] == 5
    assert seed_a.json()["facts_count"] >= 4

    adv_a = client.post("/time/advance", headers=headers_a, json={"days": 45})
    assert adv_a.status_code == 200
    assert adv_a.json()["days_elapsed"] == 50

    # User B remains untouched at Day 0 with 0 facts
    facts_b = client.get("/facts", headers=headers_b).json()
    assert facts_b["days_elapsed"] == 0
    assert facts_b["active_count"] == 0

    # User A queries present and past cleanly
    q_present = client.post("/query", headers=headers_a, json={"question": "¿Dónde vivo ahora?"}).json()
    assert q_present["temporal_classification"]["intent"] == "PRESENT"
    assert any("Barcelona" in f["fact_text"] for f in q_present["bitemporal"]["retrieved"])

    q_past = client.post("/query", headers=headers_a, json={"question": "¿Dónde vivía hace 48 días?"}).json()
    assert q_past["temporal_classification"]["intent"] == "PAST"
    assert any("Madrid" in f["fact_text"] for f in q_past["bitemporal"]["retrieved"])

    reset_a = client.post("/demo/reset", headers=headers_a)
    assert reset_a.status_code == 200
    assert reset_a.json()["days_elapsed"] == 0


def test_exact_duplicate_skips_reconciler_llm_call() -> None:
    from app.bitemporal import BitemporalMemoryService
    from app.schemas import ExtractedFact

    class CountingLLM(MockLLMProvider):
        reconcile_calls = 0

        def reconcile_fact(self, new_fact, candidates):
            self.reconcile_calls += 1
            return super().reconcile_fact(new_fact, candidates)

    store = MemoryStore(db_path=":memory:")
    llm = CountingLLM()
    service = BitemporalMemoryService(store=store, llm=llm)
    user = store.create_user("dup_u", "dup@example.com", "hash")
    t0 = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)

    fact = ExtractedFact(fact_text="Vivo en Madrid", importance=0.8)
    emb = llm.embed(fact.fact_text)
    service.write_facts(user.id, [(fact, emb)], t0)
    assert llm.reconcile_calls == 0

    events = service.write_facts(user.id, [(fact, emb)], t0)
    assert events[0].action == "NOOP"
    assert llm.reconcile_calls == 0


def test_external_ai_connectors_api_key_openai_proxy_and_mcp() -> None:
    client = _make_test_client()
    jwt_a = _register_and_headers(client, "hub_user_a", "hub_a@example.com")
    jwt_b = _register_and_headers(client, "hub_user_b", "hub_b@example.com")

    # Generate personal API key
    meta0 = client.get("/auth/api-key", headers=jwt_a).json()
    assert meta0["has_key"] is False

    key_res = client.post("/auth/api-key", headers=jwt_a)
    assert key_res.status_code == 200
    raw_key = key_res.json()["api_key"]
    assert raw_key.startswith("cm_live_")
    api_headers = {"Authorization": f"Bearer {raw_key}"}

    # 1. REST Memory Hub (/v1/memory/remember, /recall, /context)
    rem1 = client.post(
        "/v1/memory/remember",
        headers=api_headers,
        json={"message": "Vivo en Madrid y mi presupuesto es de $5,000."},
    )
    assert rem1.status_code == 200
    assert len(rem1.json()["actions"]) == 2

    # OpenAI-compatible proxy updates memory and responds using reconciled context
    chat_res = client.post(
        "/v1/chat/completions",
        headers=api_headers,
        json={
            "model": "chronos-mem",
            "messages": [
                {"role": "user", "content": "Cancelé Bogotá, me quedé en Cartagena."}
            ],
        },
    )
    assert chat_res.status_code == 200
    body = chat_res.json()
    assert body["object"] == "chat.completion"
    assert "Cartagena" in body["choices"][0]["message"]["content"]

    # Export active context
    ctx = client.get("/v1/memory/context", headers=api_headers).json()
    assert "Cartagena" in ctx["system_prompt"]

    # User isolation: User B's JWT sees 0 facts from User A's API key
    assert client.get("/memory/facts", headers=jwt_b).json()["active_count"] == 0

    # 2. MCP JSON-RPC 2.0 endpoint (/mcp)
    init_res = client.post(
        "/mcp",
        headers={"X-API-Key": raw_key},
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
    )
    assert init_res.status_code == 200
    assert init_res.json()["result"]["serverInfo"]["name"] == "chronos-mem"

    tools_res = client.post(
        "/mcp",
        headers={"X-API-Key": raw_key},
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    )
    tool_names = [t["name"] for t in tools_res.json()["result"]["tools"]]
    assert {"remember_fact", "recall_memory", "list_active_facts"} <= set(tool_names)

    recall_mcp = client.post(
        "/mcp",
        headers={"X-API-Key": raw_key},
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "recall_memory",
                "arguments": {"question": "¿Dónde vivo ahora?"},
            },
        },
    )
    assert recall_mcp.status_code == 200
    assert "Cartagena" in recall_mcp.json()["result"]["content"][0]["text"]
