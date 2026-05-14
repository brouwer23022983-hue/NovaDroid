from __future__ import annotations

import json
from typing import Any

from nova_core.awareness.models import NovaEvent

from .input_event_core import InputEvent


SAFETY_TAGS = {"safety", "fall", "collision", "overcurrent", "overheat"}


def should_forward_to_awareness(event: InputEvent) -> bool:
    """Return whether a live perception event should update AwarenessCore.

    PerceptionBus remains the high-frequency live spine. AwarenessCore only gets
    compact significant events, so it does not become a raw audio/video log.
    """

    if not event.enabled:
        return False
    if event.source in {"awareness", "text"}:
        return False
    if "sensorium" in event.tags:
        return False
    if event.source == "speech" and "request" in event.tags:
        return False
    if SAFETY_TAGS.intersection(event.tags):
        return True
    if event.source == "llm_cognition":
        return True
    if event.source == "speech" and event.kind == "background_transcript":
        return _has_text(event.payload)
    return event.salience >= 0.25


def input_event_to_awareness_event(event: InputEvent) -> NovaEvent:
    payload = _compact_payload(event.payload)
    payload["input_source"] = event.source
    payload["input_kind"] = event.kind
    payload["tags"] = list(event.tags)
    payload.setdefault("summary", _payload_summary(event.payload))
    if event.source in {"speech", "hearing", "audio", "microphone"} and "text" in payload:
        payload.setdefault("detected_text", payload["text"])

    return NovaEvent.create(
        source=f"perception:{event.source}",
        type=_event_type(event),
        payload=payload,
        confidence=event.confidence,
        priority_hint=event.salience,
    )


def _event_type(event: InputEvent) -> str:
    source = event.source
    tags = set(event.tags)
    if source in {"hearing", "audio", "microphone", "speech"}:
        return "hearing_event"
    if source == "vision":
        return "vision_event"
    if source == "touch" or "touch" in tags:
        return "touch_event"
    if source in {"body", "body_input", "sensor_array", "imu", "gyro"}:
        return "body_event"
    if SAFETY_TAGS.intersection(tags):
        return "body_event"
    return "system_event"


def _compact_payload(payload: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, (int, float, bool)) or value is None:
            compact[str(key)] = value
        elif isinstance(value, str):
            compact[str(key)] = _short(" ".join(value.split()), 220)
        elif isinstance(value, (list, tuple)):
            compact[str(key)] = [_short(str(item), 80) for item in value[:8]]
        elif isinstance(value, dict):
            compact[str(key)] = {str(k): _short(str(v), 80) for k, v in list(value.items())[:8]}
        else:
            compact[str(key)] = _short(str(value), 120)
    return compact


def _payload_summary(payload: dict[str, Any]) -> str:
    for key in ("text", "raw_text", "summary", "message", "reason", "phase"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return _short(" ".join(value.split()), 220)
    try:
        return _short(json.dumps(payload, ensure_ascii=False, sort_keys=True), 220)
    except TypeError:
        return _short(str(payload), 220)


def _has_text(payload: dict[str, Any]) -> bool:
    value = payload.get("text") or payload.get("detected_text") or payload.get("summary")
    return isinstance(value, str) and bool(value.strip())


def _short(text: str, limit: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."
