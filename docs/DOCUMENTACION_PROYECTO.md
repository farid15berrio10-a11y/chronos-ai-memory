# ChronosMem — Documentación del Proyecto, Arquitectura e Impacto en la IA

## 1. Resumen Ejecutivo

**ChronosMem** es una plataforma y motor de **Memoria Bi-Temporal con Reconciliación Automática** diseñada para dotar a los agentes y chats de Inteligencia Artificial de una memoria a largo plazo precisa, auditable y consciente del paso del tiempo.

A diferencia de los sistemas RAG (*Retrieval-Augmented Generation*) convencionales —que simplemente acumulan fragmentos de texto en una base vectorial—, **ChronosMem** versiona los hechos del usuario con intervalos de validez (`valid_from` y `valid_until`), resuelve contradicciones de forma automática al momento de escribir, pondera el decaimiento temporal al momento de leer y expone esa memoria consolidada a **cualquier chat o agente de IA externo** mediante estándares abiertos (**MCP**, **Proxy compatible con OpenAI** y **REST API**).

---

## 2. Problemáticas que Aborda

Los sistemas actuales de memoria para IA basados en RAG vectorial estándar sufren cuatro limitaciones estructurales:

### A. *Stale Memory* (Memoria obsoleta y contradicciones)
* **El problema:** Los RAG tradicionales operan bajo un modelo *append-only* (`INSERT`). Si un usuario dice en enero *"Vivo en Madrid"* y en marzo *"Me mudé a Barcelona"*, ambos vectores coexisten como verdades vigentes. Al consultar *"¿Dónde vivo?"*, el LLM recibe ambos hechos y alucina, duda o responde información desactualizada.
* **Cómo lo resuelve ChronosMem:** Antes de insertar un hecho nuevo, el **Write Path** busca los hechos `ACTIVE` más cercanos y un **Reconciliador con salida estructurada Pydantic** decide entre `ADD`, `INVALIDATE` (cierra el hecho previo marcándolo como `SUPERSEDED` con `valid_until = simulated_now` sin borrarlo) o `NOOP` (evita duplicados).

### B. Ceguera Temporal
* **El problema:** La similitud coseno en bases vectoriales es ciega al tiempo: un dato de hace 6 meses recibe exactamente el mismo peso matemático que un dato ingresado hoy. Además, un RAG plano no distingue si el usuario pregunta por el **estado actual** o por un **estado histórico**.
* **Cómo lo resuelve ChronosMem:** El **Read Path** clasifica primero la intención temporal (`PRESENT` vs. `PAST`), filtra por estado y ventana de vigencia (`valid_from` / `valid_until`) y aplica un re-ranking matemático con decaimiento exponencial:
  $$\text{Score} = (0.6 \cdot \text{Similitud\_Coseno}) + (0.3 \cdot e^{-\lambda \cdot \Delta t}) + (0.1 \cdot \text{Importancia})$$

### C. Memoria Fragmentada entre Plataformas de IA
* **El problema:** El contexto que construye un usuario queda encerrado dentro de una sola aplicación (lo que sabe ChatGPT no lo sabe Claude, ni Cursor, ni un agente propio). El usuario termina repitiendo su contexto manualmente en cada chat y desperdiciando tokens.
* **Cómo lo resuelve ChronosMem:** Actúa como un **Hub de Memoria Universal** desacoplado del chat: recopila hechos esenciales una sola vez y los conecta a múltiples IAs vía **MCP (`POST /mcp`)**, **Proxy OpenAI (`POST /v1/chat/completions`)**, **API REST (`/v1/memory/*`)** o exportación directa de contexto en 1 clic.

### D. Alto Costo de Tokens y Latencia
* **El problema:** Enviar historiales completos de conversación en cada turno dispara el consumo de tokens, degrada la ventana de contexto (*lost in the middle*) y vuelve lento al agente.
* **Cómo lo resuelve ChronosMem:** Almacena únicamente **hechos atómicos**, agrupa embeddings en lote (`embed_batch`), cachea vectores en memoria (`_EmbeddingCache`), vectoriza búsquedas en NumPy (`_rank_by_cosine`) y omite llamadas LLM innecesarias en duplicados exactos o inserciones iniciales sin conflictos.

---

## 3. Cómo Funciona la Plataforma (Paso a Paso)

### 3.1. Entorno de Usuario, Seguridad y Aislamiento
* **Autenticación:** Registro con auto-login (`POST /auth/register`), inicio de sesión (`POST /auth/login`) y perfil (`GET /auth/me`), respaldados por contraseñas hasheadas con **`bcrypt`** (12 rounds) y tokens **`JWT` (`HS256`)**. Incluye un botón de **Acceso Rápido para Jueces (`demo_juez`)** para evaluación inmediata.
* **Aislamiento por `user_id`:** Cada tabla (`facts`, `baseline_facts`, `user_clocks`, `api_keys`) está aislada estrictamente por el `user_id` extraído de la credencial verificada en el servidor. Dos usuarios nunca comparten hechos ni reloj simulado.
* **API Keys Personales (`cm_live_...`):** Cada usuario puede generar o rotar su clave privada (`POST /auth/api-key`, almacenada como hash SHA-256) para conectar chats y agentes externos sin exponer su contraseña ni JWT de sesión.

### 3.2. Flujo Interno del Motor de Memoria

```mermaid
flowchart TD
    U["Mensaje / Consulta del Usuario"] --> W_OR_R{"¿Escribir o Consultar?"}

    W_OR_R -- "Guardar en Memoria (/ingest)" --> EXT["1. Extracción de Hechos Atómicos + embed_batch"]
    EXT --> SIM["2. Búsqueda Top-K ACTIVE del user_id (NumPy)"]
    SIM --> REC["3. Reconciliador Pydantic (ADD / INVALIDATE / NOOP)"]
    REC --> DB[("SQLite: tabla facts\nACTIVE / SUPERSEDED\nvalid_from / valid_until")]

    W_OR_R -- "Preguntar a Ambos (/query)" --> CLS["1. Clasificador Temporal (PRESENT / PAST) + Embed en paralelo"]
    CLS -- "PRESENT" --> ACT["Filtra status = ACTIVE"]
    CLS -- "PAST" --> HIST["Incluye SUPERSEDED + filtro valid_from/valid_until"]
    ACT --> RANK["2. Re-ranking: 0.6*Sim + 0.3*exp(-lambda*dt) + 0.1*Imp"]
    HIST --> RANK
    RANK --> ANS["3. Respuesta comparativa + desglose de Score"]
```

### 3.3. La Interfaz de Laboratorio (Pantalla Dividida)
1. **Header y Control de Sesión:** Muestra el estado de conexión con la API (`/api`), usuario activo, botón **Salir** y botón **Conectar a IAs**.
2. **Máquina del Tiempo (`Reloj Simulado`):** Muestra el día y fecha simulada por usuario, con controles **`+45 Días`** (`POST /time/advance`), **`Cargar Demo`** (`POST /demo/seed` con un escenario inicial Día 0 $\rightarrow$ Día 5) y **`Reset`** (`POST /demo/reset`). Permite demostrar en segundos el efecto del paso del tiempo sin esperar semanas reales.
3. **Compositor y Preguntas Rápidas:** Área de texto única con botones **Guardar en Memoria** y **Preguntar a Ambos**, más atajos de teclado (`Enter` para preguntar, `Ctrl+Enter` para guardar) y chips de prueba (`¿Dónde vivo y trabajo ahora?`, `¿Dónde vivía hace 48 días?`, `¿Cuál es mi proyecto prioritario?`).
4. **Comparación Lado a Lado:**
   * **Panel 01 — RAG Vectorial Estándar:** Solo ejecuta `INSERT` y recupera por similitud coseno pura, evidenciando contradicciones al recuperar hechos viejos junto a los nuevos.
   * **Panel 02 — ChronosMem Bi-Temporal:** Muestra la intención detectada (`PRESENT` / `PAST`), una respuesta limpia sin contradicciones y el desglose visual de cada hecho recuperado (`Final Score`, `Cosine (0.6)`, `Decay (0.3)` e `Importance (0.1)`).
5. **Log del Reconciliador e Inspector en Vivo (`facts`):** Muestra cada transición (`ADD`, `INVALIDATE` con el texto tachado del hecho superado, `NOOP`) y una tabla auditable en tiempo real con estado (`ACTIVE` / `SUPERSEDED`), hecho, vigencia e importancia.

### 3.4. Conectores Externos ("Conectar a IAs")
Al abrir **Conectar a IAs**, el usuario puede enlazar la memoria recopilada con herramientas externas:
* **Contexto Esencial 1-Clic (`GET /v1/memory/context`):** Genera un bloque compacto con los hechos `ACTIVE` ordenados por importancia para pegar en ChatGPT, Claude o Gemini web.
* **Servidor MCP (`POST /mcp`, JSON-RPC 2.0):** Expone las herramientas `remember_fact`, `recall_memory` y `list_active_facts` para Claude Desktop, Cursor, Antigravity o Windsurf.
* **Proxy Compatible con OpenAI (`POST /v1/chat/completions`):** Cualquier SDK o interfaz compatible con OpenAI apunta su `base_url` a `<HOST>/api/v1`; ChronosMem extrae/reconcilia hechos automáticamente de cada turno e inyecta la memoria relevante antes de responder.
* **Endpoints REST (`POST /v1/memory/remember` y `POST /v1/memory/recall`):** Para automatizaciones, webhooks o *Custom GPT Actions*.

---

## 4. Arquitectura Técnica y Resiliencia

* **Backend:** Python, FastAPI, Pydantic v2, NumPy, SQLite, `bcrypt`, `PyJWT`, `google-genai` y `openai`.
* **Frontend:** React 18, TypeScript, Vite, TanStack Query y Lucide Icons.
* **Despliegue y Accesibilidad:** Contenerización en Docker / Podman (`docker-compose.yml`) con un proxy inverso en Nginx/Vite (`/api`) para servir frontend y backend bajo un **único puerto** (`5173`), compatible con navegadores móviles, red local y túneles HTTPS.
* **Resiliencia en vivo:**
  * Uso por defecto de modelos de baja latencia (`gemini-3.5-flash-lite` y `gemini-embedding-001`) con fallback automático entre modelos y proveedores (`FallbackLLMProvider`).
  * Modo de respaldo determinista (`MockLLMProvider`) si el entorno se levanta sin claves de API, garantizando que el proyecto sea evaluable en cualquier máquina con `docker compose up --build`.

---

## 5. Cómo Ayuda Esto al Futuro de la IA Actual

1. **De chatbots amnésicos a agentes verdaderamente longitudinales:**
   Los agentes del futuro acompañarán a personas y equipos durante meses o años. Sin reconciliación bi-temporal, la memoria acumulada termina colapsando por contradicciones internas. ChronosMem establece el patrón correcto: **no borrar historia, sino cerrar vigencias**.
2. **Auditoría, trazabilidad y cumplimiento (*Compliance*):**
   En sectores regulados (salud, finanzas, legal, recursos humanos), no basta con saber qué es verdad *hoy*; es obligatorio poder responder qué era cierto *en una fecha pasada* (por ejemplo, *"¿Qué alergia o qué presupuesto estaba registrado hace 45 días?"*). El modelo `valid_from` / `valid_until` + `SUPERSEDED` habilita auditoría exacta sin pérdida de datos.
3. **Portabilidad de la identidad y fin del encierro (*No Vendor Lock-in*):**
   Al separar la memoria del modelo de lenguaje mediante protocolos abiertos (MCP + REST + Proxy OpenAI), la memoria pertenece al **usuario** y no a un proveedor único. El usuario puede cambiar de modelo o combinar herramientas (usar Cursor para programar, Claude para redactar y un agente propio para operar) compartiendo una única fuente de verdad coherente.
4. **Eficiencia económica y menor huella computacional:**
   Almacenar hechos atómicos reconciliados en lugar de re-inyectar historiales de chat completos reduce drásticamente el volumen de tokens procesados por consulta, bajando costos operativos, latencia y consumo energético de la inferencia.
