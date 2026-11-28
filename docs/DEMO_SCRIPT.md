# Guion de Demo y Pitch para Jueces (3 Minutos) — ChronosMem

## Preparación antes de subir al escenario
1. Backend corriendo (`./start_backend.sh`) y UI de Lovable abierta en pantalla completa.
2. Presionar **"Reset"** y luego **"Cargar Demo"** (deja la línea de tiempo en `Día +5`: `Madrid` y `Empresa A` ya aparecen como `SUPERSEDED`; `Barcelona`, `Empresa B` y `Alpha` aparecen como `ACTIVE`).
   * *Alternativa en vivo:* Si prefieres mostrar la reconciliación en tiempo real, presiona **"Reset"**, ingresa el mensaje 1, luego el mensaje 2 y observa cómo pasan a `SUPERSEDED`.

---

## Guion Paso a Paso (180 segundos)

### 0:00 – 0:30 | El Problema (Hook)
> *"Hoy todos los agentes con RAG vectorial sufren dos fallas silenciosas: **Stale Memory** —solo hacen INSERT, así que acumulan contradicciones y la IA responde hechos obsoletos junto con los nuevos— y **Ceguera Temporal** —para un vector, un dato de hace 3 meses pesa exactamente lo mismo que uno de hoy."*

### 0:30 – 1:15 | Demo 1: Anti-Stale Memory (Reconciliación Automática)
1. Mostrar la tabla inferior donde `Vivo en Madrid` y `Trabajo en Empresa A` están en gris (`SUPERSEDED` con `valid_until` cerrado) y `Barcelona` / `Empresa B` están en verde (`ACTIVE`).
2. Hacer clic en el chip **"¿Dónde vivo y trabajo ahora?"** $\rightarrow$ **"Preguntar a Ambos"**.
3. Señalar la pantalla dividida:
   * **Izquierda (RAG Estándar):** Recuperó Madrid, Barcelona, Empresa A y Empresa B; la respuesta mezcla o duda entre ambos.
   * **Derecha (ChronosMem):** Solo filtra `ACTIVE`, responde limpio **Barcelona y Empresa B**.

### 1:15 – 2:15 | Demo 2: Anti-Ceguera Temporal (`+45 Días` + Viaje al Pasado)
1. Hacer clic en el botón **"+45 Días"** del header (el reloj salta a `Día +50`).
2. Escribir en el input: `"Estoy probando un prototipo nuevo llamado Beta para la demo"` $\rightarrow$ **"Guardar en Memoria"** (es un hecho nuevo complementario `ADD`, sin borrar Alpha).
3. Preguntar: **"¿En qué proyecto estoy trabajando?"**
   * Mostrar en el panel derecho el desglose matemático del `Score`:
     `0.6 * Cosine + 0.3 * Decay + 0.1 * Importance`
   * El hecho viejo de `Alpha` (50 días atrás) sufrió un decaimiento exponencial a `~0.22`, mientras `Beta` (hoy) tiene `Decay = 1.00`, posicionándolo arriba.
4. Hacer clic en **"¿Dónde vivía hace 48 días?"** $\rightarrow$ **"Preguntar a Ambos"**.
   * Mostrar el badge `PAST`: el clasificador temporal habilita registros `SUPERSEDED` filtrando por `valid_from` / `valid_until` y responde **Madrid** sin alucinar.

### 2:15 – 3:00 | Cierre Técnico e Impacto
> *"No borramos historial: lo versionamos con validez bi-temporal (`valid_from`, `valid_until`). Esto permite auditoría completa, cero contradicciones en el presente y consultas exactas al pasado, usando únicamente FastAPI, Pydantic, salida estructurada en Gemini y matemática vectorial determinista."*

---

## Preguntas Frecuentes del Jurado (Respuestas Rápidas)
* **¿Por qué no simplemente hacer `DELETE` o `UPDATE` destructivo?**
  Porque perderíamos la capacidad de auditar y responder preguntas sobre el pasado (*"¿Dónde vivía hace 48 días?"*).
* **¿Cómo evitan que el LLM rompa el formato al reconciliar?**
  Usamos Pydantic `response_schema` nativo de Gemini (`ADD`, `INVALIDATE`, `NOOP`) restringido solo a los top 5 candidatos `ACTIVE` más cercanos por coseno.
* **¿Cómo se calibra la velocidad del olvido?**
  Con el parámetro `LAMBDA_DECAY` ($\lambda = 0.03$ por día: a los 45 días el peso temporal cae a $\approx 26\%$, y en producción puede variar por categoría o importancia).
