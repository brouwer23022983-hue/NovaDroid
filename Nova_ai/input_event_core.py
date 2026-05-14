from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class InputEvent:
    created_at: str
    source: str
    kind: str
    payload: dict[str, Any]
    confidence: float = 1.0
    salience: float = 0.0
    tags: tuple[str, ...] = ()
    enabled: bool = True

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def summary(self) -> str:
        state = "enabled" if self.enabled else "disabled"
        tags = ",".join(self.tags) if self.tags else "none"
        return (
            f"event source={self.source}, kind={self.kind}, state={state}, "
            f"confidence={self.confidence:.2f}, salience={self.salience:.2f}, tags={tags}"
        )


def build_input_event(
    *,
    source: str,
    kind: str,
    payload: dict[str, Any] | None = None,
    confidence: float = 1.0,
    salience: float = 0.0,
    tags: tuple[str, ...] = (),
    enabled: bool = True,
) -> InputEvent:
    return InputEvent(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        source=source.strip().lower() or "unknown",
        kind=kind.strip().lower() or "unknown",
        payload=dict(payload or {}),
        confidence=_clamp(confidence),
        salience=_clamp(salience),
        tags=tuple(tag.strip().lower() for tag in tags if tag.strip()),
        enabled=enabled,
    )


def _clamp(value: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0
