# ChronosMem — Memoria Bi-Temporal con Reconciliación Automática

MVP para demostrar cómo resolver **Stale Memory** (contradicciones) y **Ceguera Temporal** frente a un RAG vectorial tradicional, con aislamiento multi-usuario (`user_id`), autenticación JWT + `bcrypt` y un flujo de baja latencia/bajo consumo de tokens.

## Estructura del Proyecto

```text
chronos-ai-memory/
├── backend/
│   ├── app/
│   │   ├── auth.py         # bcrypt + JWT (HS256) y dependencia Bearer
│   │   ├── baseline.py     # RAG vectorial estándar (solo INSERT)
│   │   ├── bitemporal.py   # Reconciliador Write Path + Decay Read Path
│   │   ├── config.py       # Configuración (JWT, CORS, Gemini/OpenAI, lambda)
│   │   ├── database.py     # SQLite: users, facts (por user_id), baseline_facts
│   │   ├── llm.py          # Análisis unificado, Structured Outputs y fallback
│   │   ├── main.py         # FastAPI: /auth/*, /chat/compare, /memory/*
│   │   └── schemas.py      # Modelos Pydantic estrictos
│   └── tests/
│       └── test_bitemporal.py
├── frontend/               # React + Vite + TypeScript (tema corporativo blanco/negro/cobalto)
├── start_backend.sh
└── start_frontend.sh
```

## Endpoints Clave

- `POST /auth/register` — Registro con auto-login (retorna JWT + usuario)
- `POST /auth/login` — Inicio de sesión con `email` o `username`
- `GET /auth/me` — Perfil autenticado
- `POST /chat/compare` — Recibe `{ message, simulated_date }` y ejecuta en paralelo RAG estándar y Memoria Bi-temporal
- `GET /memory/facts` — Lista hechos `ACTIVE` y `SUPERSEDED` del usuario autenticado
- `POST /memory/reset` — Reinicia la memoria de demo del usuario autenticado

## Arranque Rápido

### Opción A — Docker / Podman (Listo para Jueces, Cero Configuración)
Funciona inmediatamente **sin necesidad de crear archivos `.env` ni API keys** (arranca en modo demo local determinista si no detecta claves, o usa Gemini/OpenAI reales si se las pasas):

```bash
# Modo cero configuración (ideal para evaluar / jueces):
docker compose up --build

# Modo con API keys reales (Gemini / OpenAI en backend/.env):
docker compose --env-file backend/.env up --build

# Con Podman (Fedora/Linux):
podman-compose up --build
# o con claves reales:
podman-compose --env-file backend/.env up --build
```
Abre `http://localhost:5173` (puedes usar el botón **"Acceso Rápido para Jueces (demo_juez)"** o crear tu cuenta). Documentación API: `http://localhost:8000/docs`.

### Opción B — Local sin contenedores

```bash
# 1. Backend
cd backend
cp .env.example .env   # Configura GEMINI_API_KEY (u OPENAI_API_KEY) y JWT_SECRET
uv sync
cd .. && ./start_backend.sh

# 2. Frontend
cd frontend
cp .env.example .env
npm install
cd .. && ./start_frontend.sh
```

## Pruebas Automatizadas

```bash
cd backend && uv run pytest -v
cd frontend && npm run build
```
