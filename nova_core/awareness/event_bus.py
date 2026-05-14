from __future__ import annotations

from collections import deque

from .models import NovaEvent


class EventBus:
    """Small in-process event bus.

    MQTT, serial, HTTP or WebSocket adapters can publish into this later.
    """

    def __init__(self) -> None:
        self._events: deque[NovaEvent] = deque()

    def publish(self, event: NovaEvent) -> None:
        self._events.append(event)

    def drain(self, max_events: int = 50) -> list[NovaEvent]:
        drained: list[NovaEvent] = []
        for _ in range(max(0, max_events)):
            if not self._events:
                break
            drained.append(self._events.popleft())
        return drained

    def peek(self) -> NovaEvent | None:
        return self._events[0] if self._events else None

    def clear(self) -> None:
        self._events.clear()

