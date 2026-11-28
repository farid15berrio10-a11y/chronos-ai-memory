from __future__ import annotations

from datetime import datetime

from app.database import MemoryStore
from app.llm import LLMProvider
from app.schemas import (
    BaselineEngineResult,
    BaselineFactRecord,
    BaselineRetrievedFact,
)


class BaselineRAGService:
    """Standard append-only vector RAG used in the left demo panel."""

    def __init__(self, store: MemoryStore, llm: LLMProvider, top_k: int = 5) -> None:
        self.store = store
        self.llm = llm
        self.top_k = top_k

    def ingest_facts(
        self,
        fact_texts_with_embeddings: list[tuple[str, list[float]]],
        simulated_now: datetime,
    ) -> list[BaselineFactRecord]:
        """Simply INSERT every incoming fact without conflict checking."""
        inserted: list[BaselineFactRecord] = []
        for fact_text, embedding in fact_texts_with_embeddings:
            record = self.store.insert_baseline_fact(
                fact_text=fact_text,
                embedding=embedding,
                created_at=simulated_now,
            )
            inserted.append(record)
        return inserted

    def query(
        self, question: str, query_embedding: list[float], simulated_now: datetime
    ) -> BaselineEngineResult:
        """Retrieve top-k facts purely by cosine similarity ignoring time/validity."""
        hits = self.store.search_baseline_facts(query_embedding, top_k=self.top_k)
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
            simulated_now_iso=simulated_now.isoformat(),
        )
        return BaselineEngineResult(answer=answer, retrieved=retrieved)
