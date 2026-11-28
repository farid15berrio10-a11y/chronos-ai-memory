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

### Opción A — Docker / Podman (Todo empaquetado con dependencias)
```bash
cp backend/.env.example backend/.env
# Agrega tu GEMINI_API_KEY (u OPENAI_API_KEY) en backend/.env

# Con Docker:
docker compose up --build

# Con Podman (Fedora/Linux):
podman-compose up --build
```
Abre `http://localhost:5173` (frontend) y `http://localhost:8000/docs` (API).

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
