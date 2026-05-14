from __future__ import annotations

from collections import Counter
from typing import Any

from .models import AwarenessState


def reflect(state: AwarenessState) -> list[dict[str, Any]]:
    """Generate suggestions. This function never executes actions."""

    suggestions: list[dict[str, Any]] = []
    modules = state.module_state
    salience = float(modules["SALT"]["salience_score"])
    load = float(modules["SALT"]["cognitive_load"])
    conflict = float(modules["AEGIS"]["conflict_load"])
    rupture = float(modules["CARE"]["rupture_probability"])

    if state.mode == "reality":
        hardware = state.world_state.get("hardware", {})
        if _status_offline(hardware, "eyes_v0") or state.world_state.get("eyes_v0") == "offline":
            suggestions.append({"type": "check_sensor", "target": "eyes_v0", "priority": 0.55})
        if _status_offline(hardware, "ears_v1") or state.world_state.get("ears_v1") == "offline":
            suggestions.append({"type": "check_sensor", "target": "ears_v1", "priority": 0.60})

    recent_user = _recent_high_salience_user_event(state)
    if recent_user:
        suggestions.append(
            {
                "type": "speak",
                "priority": round(min(0.95, max(salience, float(recent_user.get("salience_score", 0.0) or 0.0))), 3),
                "text": "Ik heb je gehoord. Ik verwerk dit lokaal.",
            }
        )

    important_types = [
        str(item.get("type", ""))
        for item in state.recent_events[-8:]
        if float(item.get("salience_score", 0.0) or 0.0) >= 0.55
    ]
    repeated = [event_type for event_type, count in Counter(important_types).items() if count >= 2]
    if repeated:
        suggestions.append(
            {
                "type": "save_memory_candidate",
                "priority": 0.62,
                "reason": f"repeated important events: {', '.join(repeated)}",
            }
        )

    if load >= 0.70 or state.load >= 0.75:
        suggestions.append({"type": "wait", "priority": 0.70, "reason": "high load, regulate before action"})

    if conflict >= 0.55 or rupture >= 0.55:
        suggestions.append(
            {
                "type": "ask_clarifying_question",
                "priority": 0.76,
                "reason": "conflict or rupture probability high; repair path first",
            }
        )

    if not suggestions:
        suggestions.append({"type": "wait", "priority": 0.20, "reason": "low salience"})

    return sorted(suggestions, key=lambda item: float(item.get("priority", 0.0)), reverse=True)[:5]


def _status_offline(hardware: object, key: str) -> bool:
    if not isinstance(hardware, dict):
        return False
    node = hardware.get(key)
    if not isinstance(node, dict):
        return False
    return str(node.get("status", "")).lower() in {"offline", "missing", "error"}


def _recent_high_salience_user_event(state: AwarenessState) -> dict[str, Any] | None:
    for event in reversed(state.recent_events[-5:]):
        if event.get("type") != "user_message":
            continue
        if float(event.get("salience_score", 0.0) or 0.0) >= 0.45:
            return event
    return None
