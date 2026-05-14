from __future__ import annotations

from typing import Any

from .models import AwarenessState, NovaEvent, clamp01


def score_event(event: NovaEvent, state: AwarenessState) -> dict[str, float | str]:
    """Score an event for urgency, relevance, novelty and processing load."""

    urgency = 0.10
    relevance = 0.20
    novelty = 0.25
    load = 0.20
    reason = "baseline"

    if event.type == "user_message":
        urgency = 0.28
        relevance = 0.92
        novelty = _novelty_from_focus(event, state)
        load = 0.35
        reason = "direct user message"
    elif event.type == "error_event":
        urgency = 0.95
        relevance = 0.80
        novelty = 0.70
        load = 0.80
        reason = "error requires attention"
    elif event.type == "hearing_event":
        text = _payload_text(event.payload)
        if "nova" in text.lower() or "abel" in text.lower():
            relevance = 0.88
            urgency = 0.35
            reason = "hearing event mentions Nova/Abel"
        else:
            relevance = 0.38
            urgency = 0.18
            reason = "background hearing event"
        novelty = 0.45
        load = 0.28
    elif event.type == "vision_event":
        if bool(event.payload.get("person_detected")):
            relevance = 0.70
            urgency = 0.30
            novelty = 0.55
            reason = "person detected"
        else:
            relevance = 0.32
            urgency = 0.12
            novelty = 0.35
            reason = "vision update"
        load = 0.30
    elif event.type == "touch_event":
        confidence = event.confidence
        has_region = bool(event.payload.get("contact_region"))
        relevance = 0.35 + (0.35 * confidence if has_region else 0.15 * confidence)
        urgency = 0.25 if has_region else 0.12
        novelty = 0.45
        load = 0.35
        reason = "touch is relevant but remains gated by AEGIS/CARE"
    elif event.type == "body_event":
        urgency = 0.55 if event.payload.get("unsafe") else 0.20
        relevance = 0.55 if event.payload.get("unsafe") else 0.35
        novelty = 0.35
        load = 0.40
        reason = "body state update"
    elif event.type == "reflection_tick":
        urgency = 0.05
        relevance = 0.18
        novelty = 0.12
        load = 0.10
        reason = "low urgency reflection tick"
    elif event.type in {"breath_state", "motor_state", "system_event"}:
        urgency = 0.20
        relevance = 0.40
        novelty = 0.30
        load = 0.25
        reason = f"{event.type} update"

    confidence_factor = 0.45 + (event.confidence * 0.55)
    base_score = (urgency * 0.36) + (relevance * 0.42) + (novelty * 0.14) + (event.priority_hint * 0.08)
    score = clamp01(base_score * confidence_factor)
    if event.priority_hint:
        score = min(0.95, max(score, event.priority_hint * 0.85))

    return {
        "score": clamp01(score),
        "urgency": clamp01(urgency),
        "relevance": clamp01(relevance),
        "novelty": clamp01(novelty),
        "load": clamp01(load),
        "reason": reason,
    }


def _payload_text(payload: dict[str, Any]) -> str:
    for key in ("text", "detected_text", "transcript", "message"):
        value = payload.get(key)
        if isinstance(value, str):
            return value
    return " ".join(str(value) for value in payload.values() if isinstance(value, str))


def _novelty_from_focus(event: NovaEvent, state: AwarenessState) -> float:
    text = _payload_text(event.payload).lower()
    focus = (state.current_focus or "").lower()
    if not text or not focus:
        return 0.45
    return 0.20 if focus in text else 0.55

