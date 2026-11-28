from __future__ import annotations

import math
from datetime import datetime, timedelta

from app.database import MemoryStore
from app.llm import LLMProvider
from app.schemas import (
    BitemporalCompareResult,
    ExtractedFact,
    MessageAnalysis,
    ReconcileDecision,
    ReconcileEvent,
    RetrievedFactScore,
)


class BitemporalMemoryService:
    """User-scoped bi-temporal memory engine with automatic reconciliation and decay."""

    def __init__(
        self,
        store: MemoryStore,
        llm: LLMProvider,
        lambda_decay: float = 0.03,
        top_k_conflicts: int = 5,
        top_k_retrieval: int = 5,
    ) -> None:
        self.store = store
        self.llm = llm
        self.lambda_decay = lambda_decay
        self.top_k_conflicts = top_k_conflicts
        self.top_k_retrieval = top_k_retrieval

    def compute_score(
        self,
        cosine_sim: float,
        valid_from: datetime,
        importance: float,
        reference_time: datetime | None,
    ) -> tuple[float, float]:
        """Compute (temporal_decay, final_score) = 0.6*Sim + 0.3*exp(-lambda*dt) + 0.1*Imp."""
        if reference_time is None:
            temporal_decay = 1.0
        else:
            delta_t_days = max(0.0, (reference_time - valid_from).total_seconds() / 86400.0)
            temporal_decay = math.exp(-self.lambda_decay * delta_t_days)
        final_score = (0.6 * cosine_sim) + (0.3 * temporal_decay) + (0.1 * importance)
        return temporal_decay, final_score

    def write_facts(
        self,
        user_id: str,
        extracted_with_embeddings: list[tuple[ExtractedFact, list[float]]],
        simulated_date: datetime,
    ) -> list[ReconcileEvent]:
        """Write Path: search top 3-5 ACTIVE facts for user_id + strict LLM reconciliation."""
        events: list[ReconcileEvent] = []

        for extracted, embedding in extracted_with_embeddings:
            candidates_with_sim = self.store.search_facts(
                user_id=user_id,
                query_embedding=embedding,
                status_filter="ACTIVE",
                top_k=self.top_k_conflicts,
            )
            if candidates_with_sim and candidates_with_sim[0][1] >= 0.99:
                top_fact = candidates_with_sim[0][0]
                events.append(
                    ReconcileEvent(
                        action="NOOP",
                        new_fact=extracted.fact_text,
                        superseded_fact_id=top_fact.id,
                        reason="Duplicado semántico exacto detectado por similitud vectorial (sin gasto de tokens).",
                    )
                )
                continue

            if not candidates_with_sim:
                decision = ReconcileDecision(
                    action="ADD",
                    target_fact_id=None,
                    reason="Sin hechos activos previos; insertado directamente (sin gasto de tokens).",
                )
            else:
                candidates = [fact for fact, _ in candidates_with_sim]
                decision = self.llm.reconcile_fact(extracted.fact_text, candidates)

            effective_valid_from = simulated_date - timedelta(
                days=extracted.event_offset_days
            )

            if decision.action == "NOOP":
                events.append(
                    ReconcileEvent(
                        action="NOOP",
                        new_fact=extracted.fact_text,
                        superseded_fact_id=decision.target_fact_id,
                        reason=decision.reason,
                    )
                )
                continue

            superseded_record = None
            if decision.action == "INVALIDATE" and decision.target_fact_id:
                superseded_record = self.store.supersede_fact(
                    user_id=user_id,
                    fact_id=decision.target_fact_id,
                    valid_until=simulated_date,
                )

            inserted = self.store.insert_fact(
                user_id=user_id,
                fact_text=extracted.fact_text,
                embedding=embedding,
                valid_from=effective_valid_from,
                importance=extracted.importance,
                created_at=simulated_date,
                status="ACTIVE",
                valid_until=None,
            )

            events.append(
                ReconcileEvent(
                    action="INVALIDATE" if superseded_record is not None else "ADD",
                    new_fact=inserted.fact_text,
                    new_fact_id=inserted.id,
                    superseded_fact_id=(
                        superseded_record.id if superseded_record else None
                    ),
                    superseded_fact_text=(
                        superseded_record.fact_text if superseded_record else None
                    ),
                    reason=decision.reason,
                )
            )

        return events

    def retrieve_ranked_facts(
        self,
        user_id: str,
        analysis: MessageAnalysis,
        query_embedding: list[float],
        simulated_date: datetime,
    ) -> list[RetrievedFactScore]:
        """Read Path retrieval: filtered by temporal intent and re-ranked with decay."""
        if analysis.temporal_intent == "PRESENT":
            candidates = self.store.search_facts(
                user_id=user_id,
                query_embedding=query_embedding,
                status_filter="ACTIVE",
                top_k=max(self.top_k_retrieval * 2, 10),
            )
            reference_time: datetime | None = simulated_date
        else:
            if analysis.days_ago_start is not None or analysis.days_ago_end is not None:
                start_days = analysis.days_ago_start or analysis.days_ago_end or 0
                end_days = (
                    analysis.days_ago_end
                    if analysis.days_ago_end is not None
                    else start_days
                )
                if start_days < end_days:
                    start_days, end_days = end_days, start_days
                target_start = simulated_date - timedelta(days=start_days)
                target_end = simulated_date - timedelta(days=end_days)
                candidates = self.store.search_facts(
                    user_id=user_id,
                    query_embedding=query_embedding,
                    status_filter=None,
                    target_start=target_start,
                    target_end=target_end,
                    top_k=max(self.top_k_retrieval * 2, 10),
                )
                reference_time = target_end
            else:
                candidates = self.store.search_facts(
                    user_id=user_id,
                    query_embedding=query_embedding,
                    status_filter="SUPERSEDED",
                    top_k=max(self.top_k_retrieval * 2, 10),
                )
                if not candidates:
                    candidates = self.store.search_facts(
                        user_id=user_id,
                        query_embedding=query_embedding,
                        status_filter=None,
                        top_k=max(self.top_k_retrieval * 2, 10),
                    )
                reference_time = None

        scored: list[RetrievedFactScore] = []
        for fact, cos_sim in candidates:
            decay, final_score = self.compute_score(
                cosine_sim=cos_sim,
                valid_from=fact.valid_from,
                importance=fact.importance,
                reference_time=reference_time,
            )
            scored.append(
                RetrievedFactScore(
                    id=fact.id,
                    fact_text=fact.fact_text,
                    status=fact.status,
                    valid_from=fact.valid_from,
                    valid_until=fact.valid_until,
                    importance=fact.importance,
                    cosine_similarity=round(cos_sim, 4),
                    temporal_decay=round(decay, 4),
                    final_score=round(final_score, 4),
                )
            )

        scored.sort(key=lambda item: item.final_score, reverse=True)
        return scored[: self.top_k_retrieval]

    @staticmethod
    def format_context_lines(hits: list[RetrievedFactScore]) -> list[str]:
        """Format retrieved bi-temporal hits with explicit validity windows."""
        lines: list[str] = []
        for hit in hits:
            window = (
                f"desde {hit.valid_from.date()} hasta {hit.valid_until.date()}"
                if hit.valid_until
                else f"desde {hit.valid_from.date()} (vigente)"
            )
            lines.append(f"{hit.fact_text} [{hit.status}, {window}]")
        return lines

    def query(
        self,
        user_id: str,
        analysis: MessageAnalysis,
        question: str,
        query_embedding: list[float],
        simulated_date: datetime,
        actions: list[ReconcileEvent] | None = None,
    ) -> BitemporalCompareResult:
        """Read Path + answer generation for comparison UI."""
        top_hits = self.retrieve_ranked_facts(
            user_id=user_id,
            analysis=analysis,
            query_embedding=query_embedding,
            simulated_date=simulated_date,
        )
        context_facts = self.format_context_lines(top_hits)

        answer = self.llm.generate_answer(
            question=question,
            context_facts=context_facts,
            mode_label="Memoria Bi-Temporal",
            simulated_date_iso=simulated_date.date().isoformat(),
        )
        return BitemporalCompareResult(
            answer=answer,
            temporal_intent=analysis.temporal_intent,
            temporal_reason=analysis.temporal_reason,
            actions=actions or [],
            retrieved=top_hits,
        )
