from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, TypeVar

from pydantic import BaseModel

from app.schemas import (
    ExtractedFact,
    ExtractionResult,
    FactRecord,
    ReconcileDecision,
    TemporalClassification,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMProvider(Protocol):
    """Interface implemented by OpenAI, Gemini, Fallback, and Mock providers."""

    is_mock: bool
    provider_name: str

    def embed(self, text: str) -> list[float]: ...

    def extract_facts(self, message: str) -> list[ExtractedFact]: ...

    def reconcile_fact(
        self, new_fact: str, candidates: list[FactRecord]
    ) -> ReconcileDecision: ...

    def classify_temporal_intent(self, question: str) -> TemporalClassification: ...

    def generate_answer(
        self,
        question: str,
        context_facts: list[str],
        mode_label: str,
        simulated_now_iso: str,
    ) -> str: ...


def _build_extract_prompt(message: str) -> str:
    return (
        "Extrae hechos atómicos concretos, auto-contenidos y verificables sobre el usuario "
        "a partir del siguiente mensaje. Cada hecho debe ser una oración corta en tercera persona "
        "o primera persona consistente (ej. 'El usuario vive en Barcelona'). "
        "Asigna importance entre 0.0 y 1.0 según su relevancia a largo plazo. "
        "Si el mensaje indica explícitamente un evento del pasado (ej. 'hace 10 días'), indica event_offset_days.\n\n"
        f"Mensaje del usuario:\n{message}"
    )


def _build_reconcile_prompt(new_fact: str, candidates: list[FactRecord]) -> str:
    candidates_text = "\n".join(
        f"- id={c.id} | valid_from={c.valid_from.date()} | fact={c.fact_text}"
        for c in candidates
    )
    return (
        "Eres el Reconciliador de una memoria bi-temporal. Compara el NUEVO HECHO contra los "
        "HECHOS ACTIVOS existentes y decide UNA sola acción:\n"
        "- INVALIDATE: el nuevo hecho actualiza, reemplaza o contradice a uno existente (ej. cambio de ciudad, "
        "nuevo trabajo, nueva prioridad). Debes indicar el `target_fact_id` exacto del hecho reemplazado.\n"
        "- NOOP: el nuevo hecho dice exactamente lo mismo que uno ya activo (duplicado semántico).\n"
        "- ADD: el nuevo hecho es información complementaria o sobre un tema distinto sin contradicción.\n\n"
        "Ejemplos rápidos:\n"
        "- Activo: 'Vive en Madrid' | Nuevo: 'Se mudó a Barcelona' -> INVALIDATE (target_fact_id del hecho de Madrid)\n"
        "- Activo: 'Trabaja en Empresa A' | Nuevo: 'Trabaja como Tech Lead en Empresa B' -> INVALIDATE\n"
        "- Activo: 'Vive en Madrid' | Nuevo: 'Es alérgico al maní' -> ADD\n"
        "- Activo: 'Vive en Barcelona' | Nuevo: 'El usuario reside en Barcelona' -> NOOP\n\n"
        f"NUEVO HECHO:\n{new_fact}\n\n"
        f"HECHOS ACTIVOS CANDIDATOS:\n{candidates_text}"
    )


def _build_temporal_prompt(question: str) -> str:
    return (
        "Clasifica si la pregunta del usuario consulta sobre el estado PRESENTE ('PRESENT') "
        "o sobre un estado/hecho del PASADO ('PAST').\n"
        "Ejemplos PRESENT: '¿Dónde vivo ahora?', '¿Cuál es mi proyecto prioritario?', '¿En qué trabajo?'.\n"
        "Ejemplos PAST: '¿Dónde vivía hace un mes?', '¿Cuál era mi trabajo anterior?', '¿Dónde trabajaba hace 45 días?'.\n"
        "Si es PAST y menciona una ventana temporal (ej. 'hace 45 días', 'hace un mes' -> ~30 días), "
        "estima days_ago_start (límite más antiguo) y days_ago_end (límite más cercano). "
        "Si menciona un punto exacto como 'hace 45 días', usa un rango razonable como 50 a 40 o 45 a 45.\n\n"
        f"Pregunta:\n{question}"
    )


def _build_answer_prompt(
    question: str, context_facts: list[str], mode_label: str, simulated_now_iso: str
) -> str:
    facts_block = "\n".join(f"- {f}" for f in context_facts)
    return (
        f"Eres un asistente respondiendo con el motor '{mode_label}'.\n"
        f"Fecha actual simulada: {simulated_now_iso}.\n"
        "Responde de forma directa, breve (1-3 oraciones) y fiel únicamente a los hechos recuperados. "
        "Si los hechos recuperados contienen contradicciones entre sí (por ejemplo dos ciudades o dos trabajos), "
        "refleja esa ambigüedad sin inventar cuál es el correcto.\n\n"
        f"Hechos recuperados:\n{facts_block}\n\n"
        f"Pregunta: {question}"
    )


class _StructuredProviderMixin:
    """Shared high-level bi-temporal operations built on structured + text generation."""

    is_mock = False

    def _generate_structured(self, prompt: str, schema: type[SchemaT]) -> SchemaT:
        raise NotImplementedError

    def _generate_text(self, prompt: str) -> str:
        raise NotImplementedError

    def extract_facts(self, message: str) -> list[ExtractedFact]:
        parsed = self._generate_structured(_build_extract_prompt(message), ExtractionResult)
        return parsed.facts

    def reconcile_fact(
        self, new_fact: str, candidates: list[FactRecord]
    ) -> ReconcileDecision:
        if not candidates:
            return ReconcileDecision(
                action="ADD",
                target_fact_id=None,
                reason="No hay hechos activos similares; se inserta como nuevo.",
            )
        return self._generate_structured(
            _build_reconcile_prompt(new_fact, candidates),
            ReconcileDecision,
        )

    def classify_temporal_intent(self, question: str) -> TemporalClassification:
        return self._generate_structured(
            _build_temporal_prompt(question),
            TemporalClassification,
        )

    def generate_answer(
        self,
        question: str,
        context_facts: list[str],
        mode_label: str,
        simulated_now_iso: str,
    ) -> str:
        if not context_facts:
            return f"[{mode_label}] No tengo hechos registrados relevantes para responder esa pregunta."
        prompt = _build_answer_prompt(question, context_facts, mode_label, simulated_now_iso)
        return self._generate_text(prompt).strip()


class OpenAILLMProvider(_StructuredProviderMixin):
    """OpenAI GPT API provider with strict Pydantic structured outputs."""

    provider_name = "openai"

    def __init__(self, api_key: str, model: str, embedding_model: str) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, timeout=20.0)
        self.model = model
        self.embedding_model = embedding_model

    def embed(self, text: str) -> list[float]:
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=text,
        )
        return list(response.data[0].embedding)

    def _generate_structured(self, prompt: str, schema: type[SchemaT]) -> SchemaT:
        completion = self.client.beta.chat.completions.parse(
            model=self.model,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
            response_format=schema,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise RuntimeError("OpenAI structured output returned empty parsed payload.")
        return parsed

    def _generate_text(self, prompt: str) -> str:
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return completion.choices[0].message.content or ""


class GeminiLLMProvider(_StructuredProviderMixin):
    """Google Gemini API provider with strict Pydantic structured outputs."""

    provider_name = "gemini"

    def __init__(self, api_key: str, model: str, embedding_model: str) -> None:
        from google import genai

        self.client = genai.Client(api_key=api_key, http_options={"timeout": 20000})
        self.model = model
        self.embedding_model = embedding_model

    def embed(self, text: str) -> list[float]:
        candidates = [self.embedding_model]
        for fallback in ("gemini-embedding-001", "text-embedding-004"):
            if fallback not in candidates:
                candidates.append(fallback)

        last_err: Exception | None = None
        for model_name in candidates:
            try:
                response = self.client.models.embed_content(
                    model=model_name,
                    contents=text,
                )
                self.embedding_model = model_name
                return list(response.embeddings[0].values)
            except Exception as exc:
                last_err = exc
                if "404" in str(exc) or "NOT_FOUND" in str(exc):
                    continue
                raise
        raise RuntimeError(f"No Gemini embedding model succeeded: {last_err}")

    def _generate_content(self, contents: str, config: object | None = None):
        candidates = [self.model]
        for fallback in ("gemini-3.5-flash-lite", "gemini-3.7-flash", "gemini-3.5-flash", "gemini-3.1-flash-lite"):
            if fallback not in candidates:
                candidates.append(fallback)

        last_err: Exception | None = None
        for model_name in candidates:
            try:
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                self.model = model_name
                return response
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if any(
                    code in msg
                    for code in ("404", "NOT_FOUND", "503", "UNAVAILABLE", "429", "504", "DEADLINE_EXCEEDED", "500")
                ):
                    continue
                raise
        raise RuntimeError(f"All Gemini generation models failed: {last_err}")

    def _generate_structured(self, prompt: str, schema: type[SchemaT]) -> SchemaT:
        from google.genai import types

        response = self._generate_content(
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=schema,
            ),
        )
        return schema.model_validate_json(response.text)

    def _generate_text(self, prompt: str) -> str:
        response = self._generate_content(contents=prompt)
        return response.text or ""


class FallbackLLMProvider:
    """Pins embeddings to primary provider and fails over text generation to secondary."""

    is_mock = False

    def __init__(self, primary: LLMProvider, fallback: LLMProvider) -> None:
        self.primary = primary
        self.fallback = fallback
        self.provider_name = f"{primary.provider_name}+{fallback.provider_name}"

    def embed(self, text: str) -> list[float]:
        # Keep embedding vector space consistent across all rows in SQLite.
        return self.primary.embed(text)

    def extract_facts(self, message: str) -> list[ExtractedFact]:
        try:
            return self.primary.extract_facts(message)
        except Exception:
            return self.fallback.extract_facts(message)

    def reconcile_fact(
        self, new_fact: str, candidates: list[FactRecord]
    ) -> ReconcileDecision:
        try:
            return self.primary.reconcile_fact(new_fact, candidates)
        except Exception:
            return self.fallback.reconcile_fact(new_fact, candidates)

    def classify_temporal_intent(self, question: str) -> TemporalClassification:
        try:
            return self.primary.classify_temporal_intent(question)
        except Exception:
            return self.fallback.classify_temporal_intent(question)

    def generate_answer(
        self,
        question: str,
        context_facts: list[str],
        mode_label: str,
        simulated_now_iso: str,
    ) -> str:
        try:
            return self.primary.generate_answer(
                question, context_facts, mode_label, simulated_now_iso
            )
        except Exception:
            return self.fallback.generate_answer(
                question, context_facts, mode_label, simulated_now_iso
            )


class MockLLMProvider:
    """Deterministic local provider used for tests and offline skeleton validation."""

    is_mock = True
    provider_name = "mock"

    _STOPWORDS = {
        "el", "la", "los", "las", "un", "una", "de", "del", "en", "y", "a",
        "mi", "es", "que", "por", "con", "para", "ahora", "hoy", "hace",
        "donde", "dónde", "cual", "cuál", "qué", "usuario",
    }

    _TOPIC_HINTS = {
        "ciudad": {"vivo", "vivia", "vivía", "mude", "mudé", "ciudad", "madrid", "barcelona", "bogota", "lima"},
        "trabajo": {"trabajo", "trabajaba", "empresa", "dev", "lead", "empleo", "rol", "cargo"},
        "proyecto": {"proyecto", "prioritario", "prioridad", "enfocado", "alpha", "beta", "foco"},
        "alergia": {"alergico", "alérgico", "alergia", "mani", "maní"},
    }

    def _tokenize(self, text: str) -> list[str]:
        tokens = re.findall(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ0-9]+", text.lower())
        return [t for t in tokens if t not in self._STOPWORDS]

    def embed(self, text: str) -> list[float]:
        """Create a deterministic 64-dim vector combining token hashes and topic buckets."""
        dim = 64
        vec = [0.0] * dim
        tokens = self._tokenize(text)
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = digest[0] % (dim - 8)
            vec[idx] += 1.0
        token_set = set(tokens)
        for topic_idx, (_, words) in enumerate(self._TOPIC_HINTS.items()):
            if token_set & words:
                vec[dim - 8 + topic_idx] += 3.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def extract_facts(self, message: str) -> list[ExtractedFact]:
        chunks = [
            part.strip()
            for part in re.split(r"[.;,\n]+|\s+y\s+", message)
            if part.strip()
        ]
        if not chunks:
            chunks = [message.strip()]
        facts: list[ExtractedFact] = []
        for chunk in chunks:
            lowered = chunk.lower()
            importance = 0.9 if any(k in lowered for k in ("prioritario", "prioridad", "alerg")) else 0.75
            facts.append(ExtractedFact(fact_text=chunk, importance=importance))
        return facts

    def _detect_topic(self, text: str) -> str | None:
        tokens = set(self._tokenize(text))
        for topic, words in self._TOPIC_HINTS.items():
            if tokens & words:
                return topic
        return None

    def reconcile_fact(
        self, new_fact: str, candidates: list[FactRecord]
    ) -> ReconcileDecision:
        new_tokens = set(self._tokenize(new_fact))
        new_topic = self._detect_topic(new_fact)
        for cand in candidates:
            cand_tokens = set(self._tokenize(cand.fact_text))
            if new_tokens == cand_tokens:
                return ReconcileDecision(
                    action="NOOP",
                    target_fact_id=cand.id,
                    reason="El hecho ya existe de forma equivalente.",
                )
            if new_topic is not None and new_topic == self._detect_topic(cand.fact_text):
                return ReconcileDecision(
                    action="INVALIDATE",
                    target_fact_id=cand.id,
                    reason=f"Actualización detectada sobre el tema '{new_topic}'.",
                )
        return ReconcileDecision(
            action="ADD",
            target_fact_id=None,
            reason="Hecho nuevo sin conflicto con los activos.",
        )

    def classify_temporal_intent(self, question: str) -> TemporalClassification:
        q = question.lower()
        past_markers = ("hace ", "antes", "anterior", "vivia", "vivía", "trabajaba", "era ", "pasado", "solia", "solía")
        if any(marker in q for marker in past_markers):
            match = re.search(r"hace\s+(\d+)\s+d[ií]as", q)
            if match:
                days = int(match.group(1))
                return TemporalClassification(
                    intent="PAST",
                    days_ago_start=days + 5,
                    days_ago_end=max(0, days - 5),
                    reason=f"Referencia explícita a hace ~{days} días.",
                )
            if "un mes" in q or "mes pasado" in q:
                return TemporalClassification(
                    intent="PAST",
                    days_ago_start=45,
                    days_ago_end=20,
                    reason="Referencia temporal al mes pasado.",
                )
            return TemporalClassification(
                intent="PAST",
                days_ago_start=None,
                days_ago_end=None,
                reason="Consulta en tiempo pasado sin fecha exacta.",
            )
        return TemporalClassification(
            intent="PRESENT",
            days_ago_start=None,
            days_ago_end=None,
            reason="Consulta sobre el estado actual.",
        )

    def generate_answer(
        self,
        question: str,
        context_facts: list[str],
        mode_label: str,
        simulated_now_iso: str,
    ) -> str:
        if not context_facts:
            return f"[{mode_label}] Sin hechos relevantes."
        return f"[{mode_label}] Basado en la memoria: " + " | ".join(context_facts[:3])
