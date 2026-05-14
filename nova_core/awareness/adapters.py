from __future__ import annotations

from typing import Any

from .models import NovaEvent


def receive_esp32_eye_event(payload: dict[str, Any]) -> NovaEvent:
    return NovaEvent.create(
        source="eyes_v0",
        type="vision_event",
        payload=dict(payload),
        confidence=float(payload.get("confidence", 0.80) or 0.80),
        priority_hint=float(payload.get("priority_hint", 0.0) or 0.0),
    )


def receive_esp32_ear_event(payload: dict[str, Any]) -> NovaEvent:
    normalized = dict(payload)
    if "text" in normalized and "detected_text" not in normalized:
        normalized["detected_text"] = normalized["text"]
    return NovaEvent.create(
        source="ears_v1",
        type="hearing_event",
        payload=normalized,
        confidence=float(normalized.get("confidence", 0.75) or 0.75),
        priority_hint=float(normalized.get("priority_hint", 0.0) or 0.0),
    )


def receive_body_sensor_event(payload: dict[str, Any]) -> NovaEvent:
    event_type = str(payload.get("event_type", "body_event"))
    if event_type not in {"body_event", "touch_event", "breath_state", "motor_state"}:
        event_type = "body_event"
    return NovaEvent.create(
        source=str(payload.get("source", "body_sensors")),
        type=event_type,
        payload=dict(payload),
        confidence=float(payload.get("confidence", 0.80) or 0.80),
        priority_hint=float(payload.get("priority_hint", 0.0) or 0.0),
    )


def receive_user_message(text: str, speaker: str = "Abel") -> NovaEvent:
    return NovaEvent.create(
        source="user",
        type="user_message",
        payload={"text": text, "speaker": speaker},
        confidence=1.0,
        priority_hint=0.0,
    )

