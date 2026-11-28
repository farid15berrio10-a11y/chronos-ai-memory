from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, TypeVar

from pydantic import BaseModel

from app.schemas import (
    ExtractedFact,
    FactRecord,
    MessageAnalysis,
    ReconcileDecision,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMProvider(Protocol):
    """Interface implemented by Gemini, OpenAI, Fallback, and Mock providers."""

    is_mock: bool
    provider_name: str

    def embed(self, text: str) -> list[float]: ...

    def analyze_message(self, message: str) -> MessageAnalysis: ...

    def reconcile_fact(
        self, new_fact: str, candidates: list[FactRecord]
    ) -> ReconcileDecision: ...

    def generate_answer(
        self,
        question: str,
        context_facts: list[str],
        mode_label: str,
        simulated_date_iso: str,
    ) -> str: ...


def _build_analyze_prompt(message: str) -> str:
    return (
        "Analiza el mensaje del usuario en una sola pasada:\n"
        "1) `has_facts`: true si el mensaje afirma hechos/cambios sobre el usuario o su contexto "
        "(ej. mudanza, presupuesto, estado, preferencias). Si `has_facts=true`, extrae hechos atómicos breves en `facts` "
        "con `importance` (0.0-1.0).\n"
        "2) `is_question`: true si el usuario hace una pregunta que requiere respuesta desde memoria.\n"
        "3) Si `is_question=true`, clasifica `temporal_intent`:\n"
        "   - 'PRESENT': pregunta por el estado actual ('¿Presupuesto actual y dónde estoy?', '¿Dónde vivo?').\n"
        "   - 'PAST': pregunta por el pasado ('¿Cuánto presupuesto tenía al principio?', '¿Dónde vivía hace 40 días?').\n"
        "   Si menciona días/meses atrás, estima `days_ago_start` y `days_ago_end`.\n\n"
        f"Mensaje:\n{message}"
    )


def _build_reconcile_prompt(new_fact: str, candidates: list[FactRecord]) -> str:
    candidates_text = "\n".join(
        f"- id={c.id} | valid_from={c.valid_from.date()} | fact={c.fact_text}"
        for c in candidates
    )
    return (
        "Reconciliador bi-temporal. Compara NUEVO HECHO contra HECHOS ACTIVOS y elige UNA acción:\n"
        "- INVALIDATE: reemplaza/actualiza/contradice un hecho activo (indica su `target_fact_id` exacto).\n"
        "- NOOP: duplicado exacto de un hecho activo.\n"
        "- ADD: hecho nuevo sin contradicción.\n\n"
        "Ejemplos:\n"
        "- Activo 'Vive en Bogotá' vs Nuevo 'Canceló Bogotá y se quedó en Cartagena' -> INVALIDATE\n"
        "- Activo 'Presupuesto $5,000' vs Nuevo 'Recortaron presupuesto a $2,000' -> INVALIDATE\n"
        "- Activo 'Vive en Bogotá' vs Nuevo 'Presupuesto $5,000' -> ADD\n\n"
        f"NUEVO HECHO: {new_fact}\n"
        f"HECHOS ACTIVOS:\n{candidates_text}"
    )


def _build_answer_prompt(
    question: str, context_facts: list[str], mode_label: str, simulated_date_iso: str
) -> str:
    facts_block = "\n".join(f"- {f}" for f in context_facts)
    return (
        f"Motor '{mode_label}'. Fecha simulada: {simulated_date_iso}.\n"
        "Responde en 1-2 oraciones directas usando SOLO los hechos recuperados. "
        "Si hay contradicciones entre los hechos recuperados, indícalas sin adivinar.\n\n"
        f"Hechos:\n{facts_block}\n\nPregunta: {question}"
    )


class _StructuredProviderMixin:
    """Shared high-level memory pipeline built on structured + text generation."""

    is_mock = False

    def _generate_structured(self, prompt: str, schema: type[SchemaT]) -> SchemaT:
        raise NotImplementedError

    def _generate_text(self, prompt: str) -> str:
        raise NotImplementedError

    def analyze_message(self, message: str) -> MessageAnalysis:
        return self._generate_structured(
            _build_analyze_prompt(message),
            MessageAnalysis,
        )

    def reconcile_fact(
        self, new_fact: str, candidates: list[FactRecord]
    ) -> ReconcileDecision:
        if not candidates:
            return ReconcileDecision(
                action="ADD",
                target_fact_id=None,
                reason="Sin hechos activos similares; insertado como nuevo.",
            )
        return self._generate_structured(
            _build_reconcile_prompt(new_fact, candidates),
            ReconcileDecision,
        )

    def generate_answer(
        self,
        question: str,
        context_facts: list[str],
        mode_label: str,
        simulated_date_iso: str,
    ) -> str:
        if not context_facts:
            return f"[{mode_label}] Sin hechos relevantes en memoria para responder."
        prompt = _build_answer_prompt(
            question, context_facts, mode_label, simulated_date_iso
        )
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
            raise RuntimeError("OpenAI structured output returned empty payload.")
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
        for fallback in (
            "gemini-3.5-flash-lite",
            "gemini-3.7-flash",
            "gemini-3.5-flash",
            "gemini-3.1-flash-lite",
        ):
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
                    for code in (
                        "404",
                        "NOT_FOUND",
                        "503",
                        "UNAVAILABLE",
                        "429",
                        "504",
                        "DEADLINE_EXCEEDED",
                        "500",
                    )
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
    """Pins embeddings to primary provider and fails over generation to secondary."""

    is_mock = False

    def __init__(self, primary: LLMProvider, fallback: LLMProvider) -> None:
        self.primary = primary
        self.fallback = fallback
        self.provider_name = f"{primary.provider_name}+{fallback.provider_name}"

    def embed(self, text: str) -> list[float]:
        return self.primary.embed(text)

    def analyze_message(self, message: str) -> MessageAnalysis:
        try:
            return self.primary.analyze_message(message)
        except Exception:
            return self.fallback.analyze_message(message)

    def reconcile_fact(
        self, new_fact: str, candidates: list[FactRecord]
    ) -> ReconcileDecision:
        try:
            return self.primary.reconcile_fact(new_fact, candidates)
        except Exception:
            return self.fallback.reconcile_fact(new_fact, candidates)

    def generate_answer(
        self,
        question: str,
        context_facts: list[str],
        mode_label: str,
        simulated_date_iso: str,
    ) -> str:
        try:
            return self.primary.generate_answer(
                question, context_facts, mode_label, simulated_date_iso
            )
        except Exception:
            return self.fallback.generate_answer(
                question, context_facts, mode_label, simulated_date_iso
            )


class MockLLMProvider:
    """Deterministic local provider used for tests and offline validation."""

    is_mock = True
    provider_name = "mock"

    _STOPWORDS = {
        "el", "la", "los", "las", "un", "una", "de", "del", "en", "y", "a",
        "mi", "es", "que", "por", "con", "para", "ahora", "hoy", "hace",
        "donde", "dónde", "cual", "cuál", "qué", "cuanto", "cuánto",
        "estoy", "tenia", "tenía", "usuario", "actual", "me", "se",
    }

    _TOPIC_HINTS = {
        "ubicacion": {
            "mudo", "mudé", "mude", "vivo", "vivia", "vivía", "quede", "quedé",
            "cancele", "cancelé", "ciudad", "bogota", "bogotá", "cartagena",
            "madrid", "barcelona", "estoy", "ubicacion", "donde", "dónde",
        },
        "presupuesto": {
            "presupuesto", "recortaron", "dinero", "monto", "5000", "2000", "5", "2", "000",
        },
        "trabajo": {"trabajo", "trabajaba", "empresa", "dev", "lead", "empleo", "rol"},
        "proyecto": {"proyecto", "prioritario", "prioridad", "alpha", "beta"},
    }

    def _tokenize(self, text: str) -> list[str]:
        tokens = re.findall(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ0-9]+", text.lower())
        return [t for t in tokens if t not in self._STOPWORDS]

    def embed(self, text: str) -> list[float]:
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

    def analyze_message(self, message: str) -> MessageAnalysis:
        trimmed = message.strip()
        lowered = trimmed.lower()
        is_q = "?" in trimmed or "¿" in trimmed or lowered.startswith(
            ("cual", "cuál", "donde", "dónde", "cuanto", "cuánto", "que ", "qué ")
        )

        past_markers = (
            "principio", "inicial", "antes", "anterior", "tenía", "tenia",
            "vivía", "vivia", "trabajaba", "hace ", "pasado",
        )
        is_past = any(m in lowered for m in past_markers)
        days_start = None
        days_end = None
        match = re.search(r"hace\s+(\d+)\s+d[ií]as", lowered)
        if match:
            d = int(match.group(1))
            days_start = d + 5
            days_end = max(0, d - 5)

        if is_q:
            return MessageAnalysis(
                has_facts=False,
                facts=[],
                is_question=True,
                temporal_intent="PAST" if is_past else "PRESENT",
                days_ago_start=days_start,
                days_ago_end=days_end,
                temporal_reason=(
                    "Consulta histórica sobre estado previo."
                    if is_past
                    else "Consulta sobre el estado actual."
                ),
            )

        # Statement with facts (preserve numeric commas like $5,000)
        chunks = [
            part.strip()
            for part in re.split(
                r"[.;\n]+|,\s+(?=trabajo|vivo|me\s+mud|mi\s+)|\s+y\s+(?=mi\s|recort|me\s|ahora\s|trabajo\s)",
                trimmed,
            )
            if part.strip()
        ]
        if not chunks:
            chunks = [trimmed]
        facts = [
            ExtractedFact(
                fact_text=chunk,
                importance=0.9 if "presupuesto" in chunk.lower() else 0.8,
            )
            for chunk in chunks
        ]
        return MessageAnalysis(
            has_facts=True,
            facts=facts,
            is_question=False,
            temporal_intent="PRESENT",
            temporal_reason="Registro de hechos en memoria.",
        )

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
                    reason="Hecho equivalente ya activo.",
                )
            if new_topic is not None and new_topic == self._detect_topic(cand.fact_text):
                return ReconcileDecision(
                    action="INVALIDATE",
                    target_fact_id=cand.id,
                    reason=f"Actualización detectada sobre '{new_topic}'.",
                )
        return ReconcileDecision(
            action="ADD",
            target_fact_id=None,
            reason="Hecho nuevo sin contradicción.",
        )

    def generate_answer(
        self,
        question: str,
        context_facts: list[str],
        mode_label: str,
        simulated_date_iso: str,
    ) -> str:
        if not context_facts:
            return f"[{mode_label}] Sin hechos relevantes."
        return f"[{mode_label}] " + " | ".join(context_facts[:3])
