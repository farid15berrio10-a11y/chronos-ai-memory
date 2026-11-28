# ChronosMem — Memoria Bi-Temporal con Reconciliación Automática y Hub para IAs

**ChronosMem** es un motor de memoria a largo plazo y hub universal conectable a chats/agentes de IA que resuelve dos fallas críticas del RAG vectorial tradicional:

1. **Stale Memory (Datos obsoletos y contradicciones):** En lugar de acumular hechos con `INSERT`, versiona el historial (`ACTIVE` / `SUPERSEDED`) mediante un **Reconciliador con salida Pydantic estricta** (`ADD`, `INVALIDATE`, `NOOP`).
2. **Ceguera Temporal:** Clasifica consultas (`PRESENT` vs. `PAST`), filtra por ventanas de vigencia (`valid_from`, `valid_until`) y aplica re-ranking con decaimiento exponencial:
   $$\text{Score} = (0.6 \cdot \text{Similitud\_Coseno}) + (0.3 \cdot e^{-\lambda \cdot \Delta t}) + (0.1 \cdot \text{Importancia})$$

Además, permite **conectar chats y agentes de IA externos** (Claude, Cursor, Antigravity, Custom GPTs y clientes compatibles con OpenAI) para que recopilen información esencial y consulten esta memoria reconciliada vía **MCP**, **Proxy OpenAI (`/v1/chat/completions`)** o **REST (`/v1/memory/*`)**.

---

## Estructura del Proyecto

```text
chronos-ai-memory/
├── backend/
│   ├── app/
│   │   ├── auth.py         # bcrypt + JWT (HS256) + API Keys personales (cm_live_...)
│   │   ├── baseline.py     # RAG vectorial estándar (solo INSERT) para comparación
│   │   ├── bitemporal.py   # Write Path (Reconciliador) + Read Path (Decay & Tiempo)
│   │   ├── config.py       # Configuración (Gemini, OpenAI, JWT, CORS, lambda)
│   │   ├── database.py     # SQLite: users, api_keys, user_clocks, facts, baseline_facts
│   │   ├── llm.py          # Batch embeddings + caché LRU + Structured Outputs + failover
│   │   ├── main.py         # FastAPI: /auth/*, /ingest, /query, /v1/*, /mcp, /chat/compare
│   │   └── schemas.py      # Modelos Pydantic estrictos
│   ├── Dockerfile
│   └── tests/
│       └── test_bitemporal.py
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── AuthView.tsx         # Login, Registro y Acceso Rápido para Jueces
│   │   │   └── ConnectorsModal.tsx  # Generador de API Key, Contexto 1-clic, MCP & OpenAI snippets
│   │   ├── lib/chronos-api.ts       # Cliente tipado (/api proxy)
│   │   └── routes/index.tsx         # Interfaz Lovable (Pantalla dividida + Inspector en vivo)
│   ├── nginx.conf                   # Reverse proxy /api -> backend:8000 (puerto único)
│   └── Dockerfile
├── docker-compose.yml
├── start_backend.sh
└── start_frontend.sh
```

---

## Conectores para Chats de IA Externos

Desde el botón **"Conectar a IAs"** en la barra superior de la web puedes:
- **Copiar Contexto Esencial (1 clic):** Exporta un prompt compacto con los hechos vigentes (`GET /v1/memory/context`) para pegar en ChatGPT, Claude o Gemini web.
- **Generar API Key personal (`cm_live_...`):** Aislada por `user_id` (`POST /auth/api-key`).
- **MCP Server (`POST /mcp`, JSON-RPC 2.0):** Tools `remember_fact`, `recall_memory` y `list_active_facts` para Claude Desktop, Cursor y Antigravity.
- **Proxy OpenAI-Compatible (`POST /v1/chat/completions`):** Apunta `base_url` a `<HOST>/api/v1`; extrae/reconcilia hechos automáticamente e inyecta contexto bi-temporal antes de responder.
- **REST Memory Hub:** `POST /v1/memory/remember` y `POST /v1/memory/recall` para webhooks y Custom GPT Actions.

---

## Arranque Rápido

### Opción A — Docker / Podman (Listo para Jueces, Cero Configuración)
Funciona inmediatamente **sin necesidad de crear archivos `.env` ni API keys** (arranca automáticamente con `MockLLMProvider` si no detecta claves, o usa Gemini/OpenAI reales si se las pasas):

```bash
# Modo cero configuración (ideal para evaluar / jueces):
docker compose up --build

# Modo con API keys reales (Gemini / OpenAI en backend/.env):
docker compose --env-file backend/.env up --build

# Con Podman (Fedora/Linux):
podman-compose up --build
```
Abre **`http://localhost:5173`** y usa **"Acceso Rápido para Jueces (demo_juez)"** o crea una cuenta nueva. Documentación OpenAPI: `http://localhost:8000/docs`.

### Opción B — Local sin contenedores

```bash
# 1. Backend
cd backend
cp .env.example .env   # Configura GEMINI_API_KEY (u OPENAI_API_KEY)
uv sync
cd .. && ./start_backend.sh

# 2. Frontend
cd frontend
cp .env.example .env
npm install
cd .. && ./start_frontend.sh
```

---

## Pruebas Automatizadas

```bash
cd backend && uv run pytest -v
cd frontend && npm run build
```
