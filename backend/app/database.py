from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

from app.schemas import BaselineFactRecord, FactRecord, FactStatus, UserPublic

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
    if a.shape != b.shape:
        return 0.0
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    score = float(np.dot(a, b) / (norm_a * norm_b))
    return max(-1.0, min(1.0, score))


class MemoryStore:
    """SQLite persistence layer for users, user-isolated bi-temporal facts, and baseline RAG."""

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
            # Handle clean upgrade if an older single-tenant facts table exists without user_id.
            facts_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(facts)").fetchall()
            }
            if facts_cols and "user_id" not in facts_cols:
                conn.execute("DROP TABLE IF EXISTS facts")
                conn.execute("DROP TABLE IF EXISTS baseline_facts")

            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS facts (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    fact_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'SUPERSEDED')),
                    valid_from TEXT NOT NULL,
                    valid_until TEXT,
                    importance REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_facts_user_status
                ON facts(user_id, status);

                CREATE TABLE IF NOT EXISTS baseline_facts (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    fact_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_baseline_user
                ON baseline_facts(user_id);

                CREATE TABLE IF NOT EXISTS user_clocks (
                    user_id TEXT PRIMARY KEY,
                    base_time TEXT NOT NULL,
                    simulated_now TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS api_keys (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL UNIQUE,
                    key_hash TEXT NOT NULL UNIQUE,
                    key_preview TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )

    # ---------- Per-User Simulated Clock ----------

    def get_user_clock(self, user_id: str) -> tuple[datetime, datetime, int]:
        """Return (base_time, simulated_now, days_elapsed) isolated by user_id."""
        default_iso = DEFAULT_BASE_TIME.isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO user_clocks (user_id, base_time, simulated_now) VALUES (?, ?, ?)",
                (user_id, default_iso, default_iso),
            )
            row = conn.execute(
                "SELECT base_time, simulated_now FROM user_clocks WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        base_time = to_utc(datetime.fromisoformat(row["base_time"]))
        simulated_now = to_utc(datetime.fromisoformat(row["simulated_now"]))
        days_elapsed = max(0, int((simulated_now - base_time).total_seconds() // 86400))
        return base_time, simulated_now, days_elapsed

    def advance_user_clock(self, user_id: str, days: int) -> tuple[datetime, datetime, int]:
        """Advance the user's simulated clock forward by `days`."""
        base_time, simulated_now, _ = self.get_user_clock(user_id)
        new_now = simulated_now + timedelta(days=days)
        with self._connect() as conn:
            conn.execute(
                "UPDATE user_clocks SET simulated_now = ? WHERE user_id = ?",
                (new_now.isoformat(), user_id),
            )
        days_elapsed = max(0, int((new_now - base_time).total_seconds() // 86400))
        return base_time, new_now, days_elapsed

    def reset_user_clock_and_memory(self, user_id: str) -> tuple[datetime, datetime, int]:
        """Clear user's facts and reset user's simulated clock back to Day 0."""
        default_iso = DEFAULT_BASE_TIME.isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM facts WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM baseline_facts WHERE user_id = ?", (user_id,))
            conn.execute(
                "INSERT OR REPLACE INTO user_clocks (user_id, base_time, simulated_now) VALUES (?, ?, ?)",
                (user_id, default_iso, default_iso),
            )
        return DEFAULT_BASE_TIME, DEFAULT_BASE_TIME, 0

    # ---------- Users ----------

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> UserPublic:
        return UserPublic(
            id=row["id"],
            username=row["username"],
            email=row["email"],
            created_at=to_utc(datetime.fromisoformat(row["created_at"])),
        )

    def create_user(
        self, username: str, email: str, password_hash: str
    ) -> UserPublic:
        """Persist a new user and return its public representation."""
        user_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc)
        normalized_email = email.strip().lower()
        normalized_username = username.strip()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (id, username, email, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    normalized_username,
                    normalized_email,
                    password_hash,
                    created_at.isoformat(),
                ),
            )

        return UserPublic(
            id=user_id,
            username=normalized_username,
            email=normalized_email,
            created_at=created_at,
        )

    def get_user_by_id(self, user_id: str) -> UserPublic | None:
        """Return public user record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, email, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return self._row_to_user(row) if row is not None else None

    def get_user_auth_by_identifier(
        self, identifier: str
    ) -> tuple[UserPublic, str] | None:
        """Fetch user + password_hash by email (case-insensitive) or username."""
        ident = identifier.strip()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, username, email, password_hash, created_at
                FROM users
                WHERE lower(email) = lower(?) OR lower(username) = lower(?)
                """,
                (ident, ident),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_user(row), row["password_hash"]

    def user_exists(self, username: str, email: str) -> tuple[bool, bool]:
        """Check whether username or email is already registered."""
        with self._connect() as conn:
            u_row = conn.execute(
                "SELECT 1 FROM users WHERE lower(username) = lower(?)",
                (username.strip(),),
            ).fetchone()
            e_row = conn.execute(
                "SELECT 1 FROM users WHERE lower(email) = lower(?)",
                (email.strip(),),
            ).fetchone()
        return u_row is not None, e_row is not None

    # ---------- User API Keys (External AI Chat Connectors) ----------

    def create_or_rotate_api_key(self, user_id: str) -> tuple[str, str, datetime]:
        """Generate a new personal `cm_live_...` API key (storing only SHA-256 hash)."""
        raw_key = f"cm_live_{secrets.token_urlsafe(24)}"
        key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        key_preview = f"{raw_key[:14]}...{raw_key[-4:]}"
        created_at = datetime.now(timezone.utc)
        key_id = str(uuid.uuid4())[:8]

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO api_keys (id, user_id, key_hash, key_preview, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    id = excluded.id,
                    key_hash = excluded.key_hash,
                    key_preview = excluded.key_preview,
                    created_at = excluded.created_at
                """,
                (key_id, user_id, key_hash, key_preview, created_at.isoformat()),
            )
        return raw_key, key_preview, created_at

    def get_api_key_meta(self, user_id: str) -> tuple[str, datetime] | None:
        """Return (key_preview, created_at) for user_id if a key exists."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT key_preview, created_at FROM api_keys WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if row is None:
            return None
        return row["key_preview"], to_utc(datetime.fromisoformat(row["created_at"]))

    def get_user_by_api_key(self, raw_key: str) -> UserPublic | None:
        """Resolve an external `cm_live_...` API key to its owning UserPublic."""
        key_hash = hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.username, u.email, u.created_at
                FROM api_keys k
                JOIN users u ON u.id = k.user_id
                WHERE k.key_hash = ?
                """,
                (key_hash,),
            ).fetchone()
        return self._row_to_user(row) if row is not None else None

    # ---------- Bi-temporal Facts (User-Isolated) ----------

    @staticmethod
    def _row_to_fact(row: sqlite3.Row) -> FactRecord:
        return FactRecord(
            id=row["id"],
            user_id=row["user_id"],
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
        user_id: str,
        fact_text: str,
        embedding: list[float],
        valid_from: datetime,
        importance: float,
        created_at: datetime,
        status: FactStatus = "ACTIVE",
        valid_until: datetime | None = None,
    ) -> FactRecord:
        """Insert a new versioned fact scoped to user_id."""
        fact_id = str(uuid.uuid4())[:8]
        vf = to_utc(valid_from)
        vu = to_utc(valid_until) if valid_until is not None else None
        ca = to_utc(created_at)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO facts (
                    id, user_id, fact_text, embedding_json, status,
                    valid_from, valid_until, importance, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fact_id,
                    user_id,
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
            user_id=user_id,
            fact_text=fact_text,
            status=status,
            valid_from=vf,
            valid_until=vu,
            importance=float(importance),
            created_at=ca,
        )

    def supersede_fact(
        self, user_id: str, fact_id: str, valid_until: datetime
    ) -> FactRecord | None:
        """Close the validity window of an ACTIVE fact belonging to user_id."""
        vu = to_utc(valid_until)
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE facts
                SET status = 'SUPERSEDED', valid_until = ?
                WHERE id = ? AND user_id = ? AND status = 'ACTIVE'
                """,
                (vu.isoformat(), fact_id, user_id),
            )
            row = conn.execute(
                "SELECT * FROM facts WHERE id = ? AND user_id = ?",
                (fact_id, user_id),
            ).fetchone()
            return self._row_to_fact(row) if row is not None else None

    def list_facts(
        self, user_id: str, status: FactStatus | None = None
    ) -> list[FactRecord]:
        """List facts for user_id ordered newest first."""
        with self._connect() as conn:
            if status is None:
                rows = conn.execute(
                    "SELECT * FROM facts WHERE user_id = ? ORDER BY created_at DESC, rowid DESC",
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM facts WHERE user_id = ? AND status = ? ORDER BY created_at DESC, rowid DESC",
                    (user_id, status),
                ).fetchall()
            return [self._row_to_fact(r) for r in rows]

    @staticmethod
    def _rank_by_cosine(
        items: list[tuple[object, str]],
        query_embedding: list[float],
        top_k: int,
    ) -> list[tuple[object, float]]:
        """Vectorized cosine similarity ranking via a single NumPy matrix multiply."""
        if not items:
            return []

        q = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return [(item, 0.0) for item, _ in items[:top_k]]
        q_unit = q / q_norm

        compatible_items: list[object] = []
        vectors: list[list[float]] = []
        for item, emb_json in items:
            emb = json.loads(emb_json)
            if len(emb) == len(query_embedding):
                compatible_items.append(item)
                vectors.append(emb)

        if not compatible_items:
            return []

        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1)
        sims = np.zeros(len(compatible_items), dtype=np.float32)
        valid_mask = norms > 0.0
        if np.any(valid_mask):
            sims[valid_mask] = (matrix[valid_mask] @ q_unit) / norms[valid_mask]

        top_indices = np.argsort(-sims)[:top_k]
        return [
            (compatible_items[int(idx)], max(-1.0, min(1.0, float(sims[int(idx)]))))
            for idx in top_indices
        ]

    def search_facts(
        self,
        user_id: str,
        query_embedding: list[float],
        status_filter: FactStatus | None = "ACTIVE",
        target_start: datetime | None = None,
        target_end: datetime | None = None,
        top_k: int = 5,
    ) -> list[tuple[FactRecord, float]]:
        """Retrieve top-k user facts ranked by vectorized cosine similarity."""
        with self._connect() as conn:
            if status_filter is not None:
                rows = conn.execute(
                    "SELECT * FROM facts WHERE user_id = ? AND status = ?",
                    (user_id, status_filter),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM facts WHERE user_id = ?",
                    (user_id,),
                ).fetchall()

        t_start = to_utc(target_start) if target_start is not None else None
        t_end = to_utc(target_end) if target_end is not None else None

        filtered: list[tuple[FactRecord, str]] = []
        for row in rows:
            fact = self._row_to_fact(row)
            if t_start is not None and t_end is not None:
                if fact.valid_from > t_end:
                    continue
                if fact.valid_until is not None and fact.valid_until <= t_start:
                    continue
            filtered.append((fact, row["embedding_json"]))

        return self._rank_by_cosine(filtered, query_embedding, top_k)  # type: ignore[return-value]

    # ---------- Baseline RAG Facts (User-Isolated) ----------

    def insert_baseline_fact(
        self, user_id: str, fact_text: str, embedding: list[float], created_at: datetime
    ) -> BaselineFactRecord:
        """Insert a fact into the append-only baseline store for user_id."""
        fact_id = f"base-{str(uuid.uuid4())[:6]}"
        ca = to_utc(created_at)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO baseline_facts (id, user_id, fact_text, embedding_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (fact_id, user_id, fact_text, json.dumps(embedding), ca.isoformat()),
            )
        return BaselineFactRecord(
            id=fact_id, user_id=user_id, fact_text=fact_text, created_at=ca
        )

    def list_baseline_facts(self, user_id: str) -> list[BaselineFactRecord]:
        """List all append-only baseline facts for user_id."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, user_id, fact_text, created_at FROM baseline_facts WHERE user_id = ? ORDER BY created_at DESC, rowid DESC",
                (user_id,),
            ).fetchall()
        return [
            BaselineFactRecord(
                id=r["id"],
                user_id=r["user_id"],
                fact_text=r["fact_text"],
                created_at=to_utc(datetime.fromisoformat(r["created_at"])),
            )
            for r in rows
        ]

    def search_baseline_facts(
        self, user_id: str, query_embedding: list[float], top_k: int = 5
    ) -> list[tuple[BaselineFactRecord, float]]:
        """Retrieve top-k user facts from the baseline store by vectorized cosine similarity."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM baseline_facts WHERE user_id = ?",
                (user_id,),
            ).fetchall()

        items = [
            (
                BaselineFactRecord(
                    id=row["id"],
                    user_id=row["user_id"],
                    fact_text=row["fact_text"],
                    created_at=to_utc(datetime.fromisoformat(row["created_at"])),
                ),
                row["embedding_json"],
            )
            for row in rows
        ]
        return self._rank_by_cosine(items, query_embedding, top_k)  # type: ignore[return-value]

    def reset_user_memory(self, user_id: str) -> int:
        """Delete only the given user's facts and baseline_facts."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM facts WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM baseline_facts WHERE user_id = ?", (user_id,))
            return cur.rowcount
