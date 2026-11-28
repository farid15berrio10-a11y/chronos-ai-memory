from __future__ import annotations

import math
from datetime import datetime, timedelta

from app.database import MemoryStore
from app.llm import LLMProvider
from app.schemas import (
    BitemporalEngineResult,
    ExtractedFact,
    ReconcileEvent,
    RetrievedFactScore,
    TemporalClassification,
)


class BitemporalMemoryService:
    """Bi-temporal memory engine with automatic reconciliation and exponential decay."""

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
        reference_time: datetime,
    ) -> tuple[float, float]:
        """Compute (temporal_decay, final_score) using the hackathon formula."""
        delta_t_days = max(0.0, (reference_time - valid_from).total_seconds() / 86400.0)
        temporal_decay = math.exp(-self.lambda_decay * delta_t_days)
        final_score = (0.6 * cosine_sim) + (0.3 * temporal_decay) + (0.1 * importance)
        return temporal_decay, final_score

    def write_facts(
        self,
        extracted_with_embeddings: list[tuple[ExtractedFact, list[float]]],
        simulated_now: datetime,
    ) -> list[ReconcileEvent]:
        """Execute Write Path: conflict search + strict LLM reconciliation."""
        events: list[ReconcileEvent] = []

        for extracted, embedding in extracted_with_embeddings:
            candidates_with_sim = self.store.search_facts(
                query_embedding=embedding,
                status_filter="ACTIVE",
                top_k=self.top_k_conflicts,
            )
            candidates = [fact for fact, _ in candidates_with_sim]
            decision = self.llm.reconcile_fact(extracted.fact_text, candidates)

            effective_valid_from = simulated_now - timedelta(days=extracted.event_offset_days)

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
                    fact_id=decision.target_fact_id,
                    valid_until=simulated_now,
                )

            inserted = self.store.insert_fact(
                fact_text=extracted.fact_text,
                embedding=embedding,
                valid_from=effective_valid_from,
                importance=extracted.importance,
                created_at=simulated_now,
                status="ACTIVE",
                valid_until=None,
            )

            events.append(
                ReconcileEvent(
                    action="INVALIDATE" if superseded_record is not None else "ADD",
                    new_fact=inserted.fact_text,
                    new_fact_id=inserted.id,
                    superseded_fact_id=superseded_record.id if superseded_record else None,
                    superseded_fact_text=superseded_record.fact_text if superseded_record else None,
                    reason=decision.reason,
                )
            )

        return events

    def query(
        self,
        question: str,
        query_embedding: list[float],
        simulated_now: datetime,
    ) -> tuple[TemporalClassification, BitemporalEngineResult]:
        """Execute Read Path: temporal classification + filtered retrieval + decay re-ranking."""
        classification = self.llm.classify_temporal_intent(question)

        if classification.intent == "PRESENT":
            candidates = self.store.search_facts(
                query_embedding=query_embedding,
                status_filter="ACTIVE",
                top_k=max(self.top_k_retrieval * 2, 10),
            )
            reference_time = simulated_now
        else:
            if classification.days_ago_start is not None or classification.days_ago_end is not None:
                start_days = classification.days_ago_start or classification.days_ago_end or 0
                end_days = classification.days_ago_end if classification.days_ago_end is not None else start_days
                if start_days < end_days:
                    start_days, end_days = end_days, start_days
                target_start = simulated_now - timedelta(days=start_days)
                target_end = simulated_now - timedelta(days=end_days)
                candidates = self.store.search_facts(
                    query_embedding=query_embedding,
                    status_filter=None,
                    target_start=target_start,
                    target_end=target_end,
                    top_k=max(self.top_k_retrieval * 2, 10),
                )
                reference_time = target_end
            else:
                candidates = self.store.search_facts(
                    query_embedding=query_embedding,
                    status_filter="SUPERSEDED",
                    top_k=max(self.top_k_retrieval * 2, 10),
                )
                if not candidates:
                    candidates = self.store.search_facts(
                        query_embedding=query_embedding,
                        status_filter=None,
                        top_k=max(self.top_k_retrieval * 2, 10),
                    )
                reference_time = simulated_now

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
        top_hits = scored[: self.top_k_retrieval]

        answer = self.llm.generate_answer(
            question=question,
            context_facts=[
                f"{hit.fact_text} (estado={hit.status}, vigente desde {hit.valid_from.date()})"
                for hit in top_hits
            ],
            mode_label="Memoria Bi-Temporal",
            simulated_now_iso=simulated_now.isoformat(),
        )
        return classification, BitemporalEngineResult(answer=answer, retrieved=top_hits)
