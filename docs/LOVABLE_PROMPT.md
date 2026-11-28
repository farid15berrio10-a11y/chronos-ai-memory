# Prompt Maestro para Lovable — ChronosMem UI

Copia y pega este prompt en **Lovable** después de conectar tu repositorio público de GitHub:

---

```text
Crea una aplicación web moderna, limpia y de alto contraste (tema oscuro técnico tipo Linear / Vercel) para una demo de Hackathon llamada "ChronosMem — Memoria Bi-Temporal vs. RAG Estándar".

La app se conectará a una API REST en FastAPI usando `import.meta.env.VITE_API_URL || "http://localhost:8000"`. No uses datos mock hardcodeados si la API responde; maneja estados de carga con spinners elegantes y muestra un banner si el backend no está conectado.

### 1. Barra Superior (Header & Time Machine)
- Título: "ChronosMem" + subtítulo "Memoria Bi-Temporal con Reconciliación Automática".
- Indicador de reloj simulado prominente: muestra `Día +{days_elapsed}` y la fecha `simulated_now` formateada legiblemente.
- 3 botones de acción en el header:
  1. **"+45 Días"** (botón primario destacado con ícono de reloj/avance rápido) -> llama `POST /time/advance` con `{ "days": 45 }` y actualiza el reloj y la tabla.
  2. **"Cargar Demo"** -> llama `POST /demo/seed` y recarga `/facts`.
  3. **"Reset"** -> llama `POST /demo/reset` y recarga `/facts`.

### 2. Caja de Entrada Unificada (Dual Mode: Memorizar / Preguntar)
- Un input principal arriba del split-screen con dos botones claros:
  - **"Guardar en Memoria"** (`POST /ingest` con `{ "message": input }`): envía el hecho a ambos motores y muestra debajo un pequeño toast/log con las acciones del reconciliador (`ADD` en azul, `INVALIDATE` en ámbar mostrando `superseded_fact_text -> new_fact`, `NOOP` en gris).
  - **"Preguntar a Ambos"** (`POST /query` con `{ "question": input }`): consulta ambos motores simultáneamente y muestra un badge con `temporal_classification.intent` (`PRESENT` o `PAST`) y su `reason`.
- Agrega 3 chips de preguntas rápidas clicables debajo del input:
  - `"¿Dónde vivo y trabajo ahora?"`
  - `"¿Dónde vivía hace 48 días?"`
  - `"¿Cuál es mi proyecto prioritario?"`

### 3. Pantalla Dividida 50/50 (Comparación para Jueces)
- **Panel Izquierdo — "RAG Vectorial Estándar (Solo INSERT)"** (borde rojo/ámbar sutil):
  - Muestra `baseline.answer`.
  - Lista los fragmentos recuperados (`baseline.retrieved`) con su `cosine_similarity` y `created_at`.
- **Panel Derecho — "ChronosMem Bi-Temporal (Reconciliación + Decay)"** (borde verde/esmeralda sutil):
  - Muestra `bitemporal.answer`.
  - Lista los hechos recuperados (`bitemporal.retrieved`) con badges de estado (`ACTIVE` verde / `SUPERSEDED` gris) y barras o píldoras con el desglose matemático:
    - `Final Score`
    - `Cosine (0.6)`
    - `Decay (0.3)`
    - `Importance (0.1)`

### 4. Inspector de Base de Datos en Vivo (Tabla `facts`)
- Sección inferior que llama a `GET /facts` automáticamente después de cada `/ingest`, `/demo/seed`, `/demo/reset` o `/time/advance`.
- Muestra contador: `Activos: {active_count}` | `Superados: {superseded_count}`.
- Tabla limpia con columnas: `Estado` (badge verde `ACTIVE` o gris tachado `SUPERSEDED`), `Hecho` (`fact_text`), `Vigencia` (`valid_from` -> `valid_until` o `"Vigente"`), `Importancia`.

### Contrato exacto de endpoints FastAPI:
- `GET /health` -> `{ status, mock_mode, simulated_now, days_elapsed }`
- `POST /ingest` `{ message }` -> `{ simulated_now, extracted_facts, baseline_added, bitemporal_actions: [{ action, new_fact, superseded_fact_text, reason }] }`
- `POST /query` `{ question }` -> `{ simulated_now, days_elapsed, temporal_classification: { intent, reason }, baseline: { answer, retrieved: [{ id, fact_text, cosine_similarity, created_at }] }, bitemporal: { answer, retrieved: [{ id, fact_text, status, valid_from, valid_until, importance, cosine_similarity, temporal_decay, final_score }] } }`
- `POST /time/advance` `{ days }` -> `{ base_time, simulated_now, days_elapsed }`
- `GET /facts` -> `{ simulated_now, days_elapsed, active_count, superseded_count, facts: [{ id, fact_text, status, valid_from, valid_until, importance, created_at }] }`
- `POST /demo/seed` -> `{ simulated_now, days_elapsed, seeded_messages, facts_count }`
- `POST /demo/reset` -> `{ base_time, simulated_now, days_elapsed }`
```
