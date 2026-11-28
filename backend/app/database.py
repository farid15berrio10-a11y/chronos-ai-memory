from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

from app.schemas import BaselineFactRecord, FactRecord, FactStatus

DEFAULT_BASE_TIME = datetime(2026, 11, 27, 10, 0, 0, tzinfo=timezone.utc)


def to_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors safely."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    score = float(np.dot(a, b) / (norm_a * norm_b))
    return max(-1.0, min(1.0, score))


class MemoryStore:
    """SQLite persistence layer for bi-temporal facts, baseline facts, and simulated clock."""

    def __init__(self, db_path: str = "chronos_mem.db") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._persistent_conn: sqlite3.Connection | None = (
            sqlite3.connect(":memory:", check_same_thread=False)
            if db_path == ":memory:"
            else None
        )
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._persistent_conn is not None:
            self._persistent_conn.row_factory = sqlite3.Row
            yield self._persistent_conn
            self._persistent_conn.commit()
            return

        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS app_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS facts (
                    id TEXT PRIMARY KEY,
                    fact_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'SUPERSEDED')),
                    valid_from TEXT NOT NULL,
                    valid_until TEXT,
                    importance REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS baseline_facts (
                    id TEXT PRIMARY KEY,
                    fact_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._ensure_clock_initialized(conn)

    def _ensure_clock_initialized(self, conn: sqlite3.Connection) -> None:
        now_iso = DEFAULT_BASE_TIME.isoformat()
        conn.execute(
            "INSERT OR IGNORE INTO app_state (key, value) VALUES ('base_time', ?)",
            (now_iso,),
        )
        conn.execute(
            "INSERT OR IGNORE INTO app_state (key, value) VALUES ('simulated_now', ?)",
            (now_iso,),
        )

    def get_clock_state(self) -> tuple[datetime, datetime, int]:
        """Return (base_time, simulated_now, days_elapsed)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT key, value FROM app_state WHERE key IN ('base_time', 'simulated_now')"
            ).fetchall()
            state = {row["key"]: datetime.fromisoformat(row["value"]) for row in rows}
            base_time = to_utc(state.get("base_time", DEFAULT_BASE_TIME))
            simulated_now = to_utc(state.get("simulated_now", base_time))
            days_elapsed = max(0, int((simulated_now - base_time).total_seconds() // 86400))
            return base_time, simulated_now, days_elapsed

    def get_simulated_now(self) -> datetime:
        """Return the current simulated timestamp."""
        _, simulated_now, _ = self.get_clock_state()
        return simulated_now

    def advance_simulated_time(self, days: int) -> tuple[datetime, datetime, int]:
        """Advance the simulated clock forward by the given number of days."""
        base_time, simulated_now, _ = self.get_clock_state()
        new_now = simulated_now + timedelta(days=days)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO app_state (key, value) VALUES ('simulated_now', ?)",
                (new_now.isoformat(),),
            )
        days_elapsed = max(0, int((new_now - base_time).total_seconds() // 86400))
        return base_time, new_now, days_elapsed

    def reset_all(self) -> tuple[datetime, datetime, int]:
        """Clear all facts and reset the simulated clock back to Day 0."""
        now_iso = DEFAULT_BASE_TIME.isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM facts")
            conn.execute("DELETE FROM baseline_facts")
            conn.execute(
                "INSERT OR REPLACE INTO app_state (key, value) VALUES ('base_time', ?)",
                (now_iso,),
            )
            conn.execute(
                "INSERT OR REPLACE INTO app_state (key, value) VALUES ('simulated_now', ?)",
                (now_iso,),
            )
        return DEFAULT_BASE_TIME, DEFAULT_BASE_TIME, 0

    @staticmethod
    def _row_to_fact(row: sqlite3.Row) -> FactRecord:
        return FactRecord(
            id=row["id"],
            fact_text=row["fact_text"],
            status=row["status"],
            valid_from=to_utc(datetime.fromisoformat(row["valid_from"])),
            valid_until=(
                to_utc(datetime.fromisoformat(row["valid_until"]))
                if row["valid_until"] is not None
                else None
            ),
            importance=float(row["importance"]),
            created_at=to_utc(datetime.fromisoformat(row["created_at"])),
        )

    def insert_fact(
        self,
        fact_text: str,
        embedding: list[float],
        valid_from: datetime,
        importance: float,
        created_at: datetime,
        status: FactStatus = "ACTIVE",
        valid_until: datetime | None = None,
    ) -> FactRecord:
        """Insert a new versioned fact into the bi-temporal table."""
        fact_id = str(uuid.uuid4())[:8]
        vf = to_utc(valid_from)
        vu = to_utc(valid_until) if valid_until is not None else None
        ca = to_utc(created_at)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO facts (
                    id, fact_text, embedding_json, status, valid_from, valid_until, importance, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fact_id,
                    fact_text,
                    json.dumps(embedding),
                    status,
                    vf.isoformat(),
                    vu.isoformat() if vu is not None else None,
                    float(importance),
                    ca.isoformat(),
                ),
            )

        return FactRecord(
            id=fact_id,
            fact_text=fact_text,
            status=status,
            valid_from=vf,
            valid_until=vu,
            importance=float(importance),
            created_at=ca,
        )

    def supersede_fact(self, fact_id: str, valid_until: datetime) -> FactRecord | None:
        """Close the validity window of an existing ACTIVE fact without deleting it."""
        vu = to_utc(valid_until)
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE facts
                SET status = 'SUPERSEDED', valid_until = ?
                WHERE id = ? AND status = 'ACTIVE'
                """,
                (vu.isoformat(), fact_id),
            )
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
            return self._row_to_fact(row) if row is not None else None

    def list_facts(self, status: FactStatus | None = None) -> list[FactRecord]:
        """List all facts ordered by creation time descending."""
        with self._connect() as conn:
            if status is None:
                rows = conn.execute(
                    "SELECT * FROM facts ORDER BY created_at DESC, rowid DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM facts WHERE status = ? ORDER BY created_at DESC, rowid DESC",
                    (status,),
                ).fetchall()
            return [self._row_to_fact(r) for r in rows]

    def search_facts(
        self,
        query_embedding: list[float],
        status_filter: FactStatus | None = "ACTIVE",
        target_start: datetime | None = None,
        target_end: datetime | None = None,
        top_k: int = 5,
    ) -> list[tuple[FactRecord, float]]:
        """Retrieve top-k facts ranked by cosine similarity with optional status and temporal filters."""
        with self._connect() as conn:
            if status_filter is not None:
                rows = conn.execute(
                    "SELECT * FROM facts WHERE status = ?", (status_filter,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM facts").fetchall()

        scored: list[tuple[FactRecord, float]] = []
        t_start = to_utc(target_start) if target_start is not None else None
        t_end = to_utc(target_end) if target_end is not None else None

        for row in rows:
            fact = self._row_to_fact(row)
            if t_start is not None and t_end is not None:
                if fact.valid_from > t_end:
                    continue
                if fact.valid_until is not None and fact.valid_until <= t_start:
                    continue

            emb = json.loads(row["embedding_json"])
            sim = cosine_similarity(query_embedding, emb)
            scored.append((fact, sim))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def insert_baseline_fact(
        self, fact_text: str, embedding: list[float], created_at: datetime
    ) -> BaselineFactRecord:
        """Insert a fact into the standard append-only RAG store."""
        fact_id = f"base-{str(uuid.uuid4())[:6]}"
        ca = to_utc(created_at)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO baseline_facts (id, fact_text, embedding_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (fact_id, fact_text, json.dumps(embedding), ca.isoformat()),
            )
        return BaselineFactRecord(id=fact_id, fact_text=fact_text, created_at=ca)

    def list_baseline_facts(self) -> list[BaselineFactRecord]:
        """List all append-only baseline facts."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, fact_text, created_at FROM baseline_facts ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
        return [
            BaselineFactRecord(
                id=r["id"],
                fact_text=r["fact_text"],
                created_at=to_utc(datetime.fromisoformat(r["created_at"])),
            )
            for r in rows
        ]

    def search_baseline_facts(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[tuple[BaselineFactRecord, float]]:
        """Retrieve top-k facts from the baseline store by cosine similarity only."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM baseline_facts").fetchall()

        scored: list[tuple[BaselineFactRecord, float]] = []
        for row in rows:
            fact = BaselineFactRecord(
                id=row["id"],
                fact_text=row["fact_text"],
                created_at=to_utc(datetime.fromisoformat(row["created_at"])),
            )
            emb = json.loads(row["embedding_json"])
            sim = cosine_similarity(query_embedding, emb)
            scored.append((fact, sim))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
