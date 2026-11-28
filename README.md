# ChronosMem — Memoria Bi-Temporal con Reconciliación Automática

MVP desarrollado para hackathon que resuelve **Stale Memory** (contradicciones por solo hacer `INSERT`) y **Ceguera Temporal** (búsquedas vectoriales que ignoran el paso del tiempo) mediante versionado bi-temporal (`valid_from`, `valid_until`, `ACTIVE` / `SUPERSEDED`), reconciliación con salida estructurada y decaimiento exponencial.

## Arquitectura

- **Backend (`/backend`):** Python + FastAPI + Pydantic v2 + SQLite + `numpy` + Gemini API (`google-genai`).
- **Frontend (`/frontend`):** React + Vite + TypeScript (UI generada en **Lovable**) conectada a FastAPI.

### Fórmula de Re-ranking
$$\text{Score} = (0.6 \cdot \text{Similitud\_Coseno}) + (0.3 \cdot e^{-\lambda \cdot \Delta t}) + (0.1 \cdot \text{Importancia})$$

## Arranque Rápido

### 1. Backend (Puerto `8000`)
```bash
cd backend
cp .env.example .env
# Agrega tu GEMINI_API_KEY en .env (o usa USE_MOCK_LLM=true para probar sin API key)
uv sync
cd ..
./start_backend.sh
```
Documentación interactiva: `http://localhost:8000/docs`.

### 2. Frontend (Puerto `5173`)
```bash
cd frontend
cp .env.example .env
npm install
cd ..
./start_frontend.sh
```
Abre en tu navegador: `http://localhost:5173`.

## Pruebas Automatizadas

```bash
cd backend
uv run pytest
```
