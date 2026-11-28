from __future__ import annotations

from datetime import datetime

from app.database import MemoryStore
from app.llm import LLMProvider
from app.schemas import (
    BaselineCompareResult,
    BaselineFactRecord,
    BaselineRetrievedFact,
)


class BaselineRAGService:
    """Standard append-only vector RAG scoped by user_id."""

    def __init__(self, store: MemoryStore, llm: LLMProvider, top_k: int = 5) -> None:
        self.store = store
        self.llm = llm
        self.top_k = top_k

    def ingest_facts(
        self,
        user_id: str,
        fact_texts_with_embeddings: list[tuple[str, list[float]]],
        simulated_date: datetime,
    ) -> list[BaselineFactRecord]:
        """Simply INSERT every incoming fact without conflict resolution."""
        inserted: list[BaselineFactRecord] = []
        for fact_text, embedding in fact_texts_with_embeddings:
            record = self.store.insert_baseline_fact(
                user_id=user_id,
                fact_text=fact_text,
                embedding=embedding,
                created_at=simulated_date,
            )
            inserted.append(record)
        return inserted

    def query(
        self,
        user_id: str,
        question: str,
        query_embedding: list[float],
        simulated_date: datetime,
        added_count: int = 0,
    ) -> BaselineCompareResult:
        """Retrieve top-k facts purely by cosine similarity ignoring time/validity."""
        hits = self.store.search_baseline_facts(
            user_id=user_id,
            query_embedding=query_embedding,
            top_k=self.top_k,
        )
        retrieved = [
            BaselineRetrievedFact(
                id=fact.id,
                fact_text=fact.fact_text,
                cosine_similarity=round(sim, 4),
                created_at=fact.created_at,
            )
            for fact, sim in hits
        ]
        answer = self.llm.generate_answer(
            question=question,
            context_facts=[item.fact_text for item in retrieved],
            mode_label="RAG Estándar",
            simulated_date_iso=simulated_date.date().isoformat(),
        )
        return BaselineCompareResult(
            answer=answer,
            added_count=added_count,
            retrieved=retrieved,
        )
