from __future__ import annotations

import json
import threading
from collections import Counter, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from .input_event_core import InputEvent


@dataclass(frozen=True)
class BusEvent:
    cursor: int
    event: InputEvent


@dataclass(frozen=True)
class PerceptionBusSnapshot:
    created_at: str
    cursor: int
    event_count: int
    source_counts: dict[str, int]
    recent_events: tuple[BusEvent, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        if not self.recent_events:
            return "PerceptionBus: geen recente events."
        sources = ", ".join(f"{key}={value}" for key, value in sorted(self.source_counts.items()))
        rows = "; ".join(item.event.summary() for item in self.recent_events[-5:])
        return f"PerceptionBus cursor={self.cursor}, events={self.event_count}, sources={sources}. Recent: {rows}"


class PerceptionBus:
    """Thread-safe event bus for Nova's sensory and internal signals."""

    def __init__(self, *, max_events: int = 512) -> None:
        self.max_events = max(1, int(max_events))
        self._events: deque[BusEvent] = deque(maxlen=self.max_events)
        self._cursor = 0
        self._lock = threading.Lock()

    def publish(self, event: InputEvent) -> int:
        with self._lock:
            self._cursor += 1
            cursor = self._cursor
            self._events.append(BusEvent(cursor=cursor, event=event))
            return cursor

    def publish_many(self, events: tuple[InputEvent, ...] | list[InputEvent]) -> int:
        cursor = 0
        for event in events:
            cursor = self.publish(event)
        return cursor

    def recent(self, *, limit: int | None = None, source: str = "") -> tuple[BusEvent, ...]:
        with self._lock:
            rows = tuple(self._events)
        if source:
            source_key = source.strip().lower()
            rows = tuple(item for item in rows if item.event.source == source_key)
        if limit is not None:
            rows = rows[-max(0, int(limit)) :]
        return rows

    def since(self, cursor: int, *, limit: int | None = None) -> tuple[BusEvent, ...]:
        with self._lock:
            rows = tuple(item for item in self._events if item.cursor > cursor)
        if limit is not None:
            rows = rows[-max(0, int(limit)) :]
        return rows

    def snapshot(self, *, limit: int = 12) -> PerceptionBusSnapshot:
        with self._lock:
            rows = tuple(self._events)
            cursor = self._cursor
        source_counts = Counter(item.event.source for item in rows)
        return PerceptionBusSnapshot(
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            cursor=cursor,
            event_count=len(rows),
            source_counts=dict(source_counts),
            recent_events=rows[-max(0, int(limit)) :],
        )
