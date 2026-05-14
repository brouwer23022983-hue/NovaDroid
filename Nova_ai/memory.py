from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


TRAINING_ARTIFACT_SOURCE = "codex_manual_training"
TRAINING_ARTIFACT_KEY_PREFIXES = (
    "nova:night_training:",
)
TRAINING_ARTIFACT_KEY_MARKERS = (
    "night_training",
    "nachttraining",
)
TRAINING_ARTIFACT_TEXT_MARKERS = (
    "training-memory:",
    "codex_manual_training",
    "nachttraining",
    "night training",
    "night_training",
    "nacht-zelftest",
)


@dataclass(frozen=True)
class MemoryItem:
    key: str
    value: str
    source: str
    updated_at: str


@dataclass(frozen=True)
class MessageItem:
    role: str
    content: str
    created_at: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean_value(value: str) -> str:
    cleaned = value.strip().strip(" .?!,;:")
    return re.sub(r"\s+", " ", cleaned)


def _slug(value: str, max_length: int = 34) -> str:
    lowered = value.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
    return slug[:max_length].strip("-") or "notitie"


def _tokens(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.lower()))


def is_training_artifact_text(value: str) -> bool:
    lowered = value.lower()
    return any(marker in lowered for marker in TRAINING_ARTIFACT_TEXT_MARKERS)


def is_training_artifact_key(key: str) -> bool:
    lowered = key.lower()
    return lowered.startswith(TRAINING_ARTIFACT_KEY_PREFIXES) or any(
        marker in lowered for marker in TRAINING_ARTIFACT_KEY_MARKERS
    )


def is_training_artifact_memory(item: MemoryItem) -> bool:
    return (
        item.source.lower() == TRAINING_ARTIFACT_SOURCE
        or is_training_artifact_key(item.key)
        or is_training_artifact_text(item.value)
    )


class MemoryStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _db(self) -> sqlite3.Connection:
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _init_db(self) -> None:
        with self._db() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def add_message(self, role: str, content: str) -> None:
        with self._db() as db:
            db.execute(
                "INSERT INTO messages (role, content, created_at) VALUES (?, ?, ?)",
                (role, content, _now()),
            )

    def list_messages(self, limit: int = 20) -> list[MessageItem]:
        with self._db() as db:
            rows = db.execute(
                """
                SELECT role, content, created_at
                FROM messages
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            MessageItem(row["role"], row["content"], row["created_at"])
            for row in reversed(rows)
        ]

    def delete_messages_matching(
        self,
        *,
        content_like: str,
        role: str | None = None,
        limit: int = 100,
    ) -> int:
        if not content_like or limit <= 0:
            return 0

        params: list[object] = [content_like]
        role_clause = ""
        if role:
            role_clause = "AND role = ?"
            params.append(role)
        params.append(limit)

        with self._db() as db:
            cursor = db.execute(
                f"""
                DELETE FROM messages
                WHERE id IN (
                    SELECT id
                    FROM messages
                    WHERE content LIKE ?
                    {role_clause}
                    ORDER BY id ASC
                    LIMIT ?
                )
                """,
                tuple(params),
            )
            return cursor.rowcount

    def upsert_memory(self, key: str, value: str, source: str) -> MemoryItem:
        timestamp = _now()
        cleaned_key = key.strip().lower()
        cleaned_value = _clean_value(value)
        with self._db() as db:
            db.execute(
                """
                INSERT INTO memories (key, value, source, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                (cleaned_key, cleaned_value, source, timestamp, timestamp),
            )
        return MemoryItem(cleaned_key, cleaned_value, source, timestamp)

    def delete_memory(self, key: str) -> bool:
        with self._db() as db:
            cursor = db.execute("DELETE FROM memories WHERE key = ?", (key.lower(),))
            return cursor.rowcount > 0

    def list_memories(
        self,
        limit: int = 50,
        *,
        include_training_artifacts: bool = False,
    ) -> list[MemoryItem]:
        where = "" if include_training_artifacts else f"WHERE NOT ({_training_artifact_sql()})"
        with self._db() as db:
            rows = db.execute(
                f"""
                SELECT key, value, source, updated_at
                FROM memories
                {where}
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            MemoryItem(row["key"], row["value"], row["source"], row["updated_at"])
            for row in rows
        ]

    def search_memories(
        self,
        query: str,
        limit: int = 10,
        *,
        include_training_artifacts: bool = False,
    ) -> list[MemoryItem]:
        items = self.list_memories(
            limit=200,
            include_training_artifacts=include_training_artifacts,
        )
        query_tokens = _tokens(query)
        if not query_tokens:
            return items[:limit]

        scored: list[tuple[int, MemoryItem]] = []
        for item in items:
            haystack = _tokens(f"{item.key} {item.value}")
            score = _token_overlap_score(query_tokens, haystack)
            if score:
                scored.append((score, item))

        if not scored:
            return items[:limit]

        scored.sort(key=lambda pair: (pair[0], pair[1].updated_at), reverse=True)
        return [item for _, item in scored[:limit]]

    def purge_training_artifacts(self) -> int:
        with self._db() as db:
            cursor = db.execute(
                f"""
                DELETE FROM memories
                WHERE {_training_artifact_sql()}
                """
            )
            return cursor.rowcount

    def learn_from_user(self, text: str) -> list[MemoryItem]:
        learned: list[MemoryItem] = []
        normalized = _clean_value(text)
        if not normalized:
            return learned

        name = self._first_match(
            normalized,
            [
                r"\bik heet\s+(.{2,60})$",
                r"\bmijn naam is\s+(.{2,60})$",
            ],
        )
        if name:
            learned.append(self.upsert_memory("naam", name, "naamregel"))

        nickname = self._first_match(
            normalized,
            [
                r"\bnoem mij\s+(.{2,60})$",
                r"\bnoem me\s+(.{2,60})$",
            ],
        )
        if nickname:
            learned.append(self.upsert_memory("aanspreeknaam", nickname, "naamregel"))

        remember = self._first_match(
            normalized,
            [
                r"\bonthoud dat\s+(.{3,240})$",
                r"\bvergeet niet dat\s+(.{3,240})$",
            ],
        )
        if remember:
            key = f"notitie:{_slug(remember)}"
            learned.append(self.upsert_memory(key, remember, "expliciet"))

        nova_purpose = self._first_match(
            normalized,
            [
                r"\bnova(?:'s)? doel is\s+(.{3,240})$",
                r"\bnova haar doel is\s+(.{3,240})$",
                r"\bhaar doel is\s+(.{3,240})$",
                r"\bnova(?:'s)? purpose is\s+(.{3,240})$",
                r"\bhaar purpose is\s+(.{3,240})$",
            ],
        )
        if nova_purpose:
            learned.append(self.upsert_memory("nova:purpose:user", nova_purpose, "purpose"))

        preference = self._first_match(
            normalized,
            [
                r"\bik hou van\s+(.{2,120})$",
                r"\bik houd van\s+(.{2,120})$",
            ],
        )
        if preference:
            key = f"houdt_van:{_slug(preference)}"
            learned.append(self.upsert_memory(key, preference, "voorkeur"))

        personal_fact = self._match_pair(
            normalized,
            r"\bmijn ([a-z0-9 _-]{2,30}) is\s+(.{2,120})$",
        )
        if personal_fact:
            fact_key, fact_value = personal_fact
            blocked = {"naam", "vraag", "bericht", "probleem"}
            if fact_key.lower() not in blocked:
                key = f"mijn:{_slug(fact_key, 24)}"
                learned.append(
                    self.upsert_memory(key, f"{fact_key}: {fact_value}", "feit")
                )

        return learned

    @staticmethod
    def _first_match(text: str, patterns: list[str]) -> str | None:
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return _clean_value(match.group(1))
        return None

    @staticmethod
    def _match_pair(text: str, pattern: str) -> tuple[str, str] | None:
        match = re.search(pattern, text, re.IGNORECASE)
        if not match:
            return None
        return _clean_value(match.group(1)), _clean_value(match.group(2))


def _token_overlap_score(query_tokens: set[str], haystack_tokens: set[str]) -> int:
    score = 0
    for query in query_tokens:
        for token in haystack_tokens:
            if query == token:
                score += 2
                break
            if min(len(query), len(token)) >= 4 and (
                query.startswith(token) or token.startswith(query)
            ):
                score += 1
                break
    return score


def _training_artifact_sql() -> str:
    return """
    lower(source) = 'codex_manual_training'
    OR lower(key) LIKE 'nova:night_training:%'
    OR lower(key) LIKE '%night_training%'
    OR lower(key) LIKE '%nachttraining%'
    OR lower(value) LIKE 'training-memory:%'
    OR lower(value) LIKE '%codex_manual_training%'
    OR lower(value) LIKE '%nachttraining%'
    OR lower(value) LIKE '%night_training%'
    OR lower(value) LIKE '%nacht-zelftest%'
    """
