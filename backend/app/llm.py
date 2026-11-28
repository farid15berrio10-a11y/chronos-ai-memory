from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import OrderedDict
from typing import Protocol, TypeVar

from pydantic import BaseModel

from app.schemas import (
    ExtractedFact,
    FactRecord,
    MessageAnalysis,
    QueryIntent,
    ReconcileDecision,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class _EmbeddingCache:
    """Thread-safe bounded LRU cache for embeddings keyed by (provider, model, text)."""

    def __init__(self, max_size: int = 512) -> None:
        self._max_size = max_size
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[str, str, str], list[float]] = OrderedDict()

    def get(self, key: tuple[str, str, str]) -> list[float] | None:
        with self._lock:
            val = self._store.get(key)
            if val is not None:
                self._store.move_to_end(key)
            return val

    def put(self, key: tuple[str, str, str], vec: list[float]) -> None:
        with self._lock:
            self._store[key] = vec
            self._store.move_to_end(key)
            if len(self._store) > self._max_size:
                self._store.popitem(last=False)


class LLMProvider(Protocol):
    """Interface implemented by Gemini, OpenAI, Fallback, and Mock providers."""

    is_mock: bool
    provider_name: str

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...

    def analyze_message(self, message: str) -> MessageAnalysis: ...

    def classify_query_intent(self, question: str) -> QueryIntent: ...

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
        "Extrae hechos atómicos breves (`has_facts`, `facts` con `importance` 0-1) "
        "y detecta si hay pregunta (`is_question`, `temporal_intent`: PRESENT|PAST, "
        "`days_ago_start`/`days_ago_end` si menciona días/meses atrás).\n"
        f"Mensaje: {message}"
    )


def _build_query_intent_prompt(question: str) -> str:
    return (
        "Clasifica la pregunta: PRESENT (estado actual) o PAST (estado pasado). "
        "Si menciona 'hace N días', pon days_ago_start=N y days_ago_end=N (ej. 'hace 48 días' -> 48 y 48; 'hace un mes' -> 35 y 25).\n"
        f"Pregunta: {question}"
    )


def _build_reconcile_prompt(new_fact: str, candidates: list[FactRecord]) -> str:
    candidates_text = "\n".join(
        f"- id={c.id} ({c.valid_from.date()}): {c.fact_text}"
        for c in candidates
    )
    return (
        "Reconciliador bi-temporal. Elige INVALIDATE (indica `target_fact_id` si actualiza/contradice), "
        "NOOP (duplicado) o ADD (complementario).\n"
        f"NUEVO: {new_fact}\nACTIVOS:\n{candidates_text}"
    )


def _build_answer_prompt(
    question: str, context_facts: list[str], mode_label: str, simulated_date_iso: str
) -> str:
    facts_block = "\n".join(f"- {f}" for f in context_facts)
    return (
        f"Motor {mode_label} | Fecha: {simulated_date_iso}. "
        "Responde en 1-2 oraciones usando SOLO estos hechos y sus ventanas de vigencia (desde/hasta). "
        "Solo indica contradicción si dos hechos incompatibles aplican al mismo instante sin fecha de cierre:\n"
        f"{facts_block}\nPregunta: {question}"
    )


class _StructuredProviderMixin:
    """Shared high-level pipeline + cached batch embeddings."""

    is_mock = False
    provider_name: str
    embedding_model: str

    def __init__(self) -> None:
        self._embed_cache = _EmbeddingCache()

    def _embed_batch_remote(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def _generate_structured(self, prompt: str, schema: type[SchemaT]) -> SchemaT:
        raise NotImplementedError

    def _generate_text(self, prompt: str) -> str:
        raise NotImplementedError

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        results: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for idx, text in enumerate(texts):
            cached = self._embed_cache.get((self.provider_name, self.embedding_model, text))
            if cached is not None:
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(text)

        if missing_texts:
            fetched = self._embed_batch_remote(missing_texts)
            for idx, text, vec in zip(missing_indices, missing_texts, fetched):
                self._embed_cache.put((self.provider_name, self.embedding_model, text), vec)
                results[idx] = vec

        return [vec for vec in results if vec is not None]

    def analyze_message(self, message: str) -> MessageAnalysis:
        return self._generate_structured(
            _build_analyze_prompt(message),
            MessageAnalysis,
        )

    def classify_query_intent(self, question: str) -> QueryIntent:
        return self._generate_structured(
            _build_query_intent_prompt(question),
            QueryIntent,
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
        super().__init__()
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, timeout=20.0)
        self.model = model
        self.embedding_model = embedding_model

    def _embed_batch_remote(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=texts,
        )
        ordered = sorted(response.data, key=lambda item: item.index)
        return [list(item.embedding) for item in ordered]

    def _generate_structured(self, prompt: str, schema: type[SchemaT]) -> SchemaT:
        completion = self.client.beta.chat.completions.parse(
            model=self.model,
            temperature=0.0,
            max_tokens=260,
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
            temperature=0.2,
            max_tokens=160,
            messages=[{"role": "user", "content": prompt}],
        )
        return completion.choices[0].message.content or ""


class GeminiLLMProvider(_StructuredProviderMixin):
    """Google Gemini API provider tuned for low-token, low-latency Flash responses."""

    provider_name = "gemini"

    def __init__(self, api_key: str, model: str, embedding_model: str) -> None:
        super().__init__()
        from google import genai

        self.client = genai.Client(api_key=api_key, http_options={"timeout": 20000})
        self.model = model
        self.embedding_model = embedding_model
        self._supports_thinking_zero = True

    def _embed_batch_remote(self, texts: list[str]) -> list[list[float]]:
        candidates = [self.embedding_model]
        for fallback in ("gemini-embedding-001", "text-embedding-004"):
            if fallback not in candidates:
                candidates.append(fallback)

        last_err: Exception | None = None
        for model_name in candidates:
            try:
                response = self.client.models.embed_content(
                    model=model_name,
                    contents=texts,
                )
                self.embedding_model = model_name
                return [list(emb.values) for emb in response.embeddings]
            except Exception as exc:
                last_err = exc
                if "404" in str(exc) or "NOT_FOUND" in str(exc):
                    continue
                raise
        raise RuntimeError(f"No Gemini embedding model succeeded: {last_err}")

    def _build_config(
        self,
        *,
        max_output_tokens: int,
        schema: type[SchemaT] | None = None,
        use_thinking_zero: bool = True,
    ):
        from google.genai import types

        kwargs: dict[str, object] = {
            "temperature": 0.0 if schema is not None else 0.2,
            "max_output_tokens": max_output_tokens,
        }
        if schema is not None:
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_schema"] = schema
        if use_thinking_zero:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**kwargs)

    def _generate_content(
        self,
        contents: str,
        *,
        max_output_tokens: int,
        schema: type[SchemaT] | None = None,
    ):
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
        thinking_attempts = (True, False) if self._supports_thinking_zero else (False,)
        for model_name in candidates:
            for use_thinking_zero in thinking_attempts:
                try:
                    effective_max_tokens = (
                        max_output_tokens if use_thinking_zero else max(max_output_tokens, 600)
                    )
                    config = self._build_config(
                        max_output_tokens=effective_max_tokens,
                        schema=schema,
                        use_thinking_zero=use_thinking_zero,
                    )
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
                    if use_thinking_zero and (
                        "thinking" in msg.lower()
                        or "400" in msg
                        or "INVALID_ARGUMENT" in msg
                    ):
                        self._supports_thinking_zero = False
                        continue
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
                        break
                    raise
        raise RuntimeError(f"All Gemini generation models failed: {last_err}")

    def _generate_structured(self, prompt: str, schema: type[SchemaT]) -> SchemaT:
        response = self._generate_content(
            contents=prompt,
            max_output_tokens=240,
            schema=schema,
        )
        return schema.model_validate_json(response.text)

    def _generate_text(self, prompt: str) -> str:
        response = self._generate_content(
            contents=prompt,
            max_output_tokens=160,
            schema=None,
        )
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

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return self.primary.embed_batch(texts)

    def analyze_message(self, message: str) -> MessageAnalysis:
        try:
            return self.primary.analyze_message(message)
        except Exception:
            return self.fallback.analyze_message(message)

    def classify_query_intent(self, question: str) -> QueryIntent:
        try:
            return self.primary.classify_query_intent(question)
        except Exception:
            return self.fallback.classify_query_intent(question)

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

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]

    def classify_query_intent(self, question: str) -> QueryIntent:
        lowered = question.strip().lower()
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

        return QueryIntent(
            intent="PAST" if is_past else "PRESENT",
            days_ago_start=days_start,
            days_ago_end=days_end,
            reason=(
                "Consulta histórica sobre estado previo."
                if is_past
                else "Consulta sobre el estado actual."
            ),
        )

    def analyze_message(self, message: str) -> MessageAnalysis:
        trimmed = message.strip()
        lowered = trimmed.lower()
        is_q = "?" in trimmed or "¿" in trimmed or lowered.startswith(
            ("cual", "cuál", "donde", "dónde", "cuanto", "cuánto", "que ", "qué ")
        )

        if is_q:
            q_intent = self.classify_query_intent(trimmed)
            return MessageAnalysis(
                has_facts=False,
                facts=[],
                is_question=True,
                temporal_intent=q_intent.intent,
                days_ago_start=q_intent.days_ago_start,
                days_ago_end=q_intent.days_ago_end,
                temporal_reason=q_intent.reason,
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
