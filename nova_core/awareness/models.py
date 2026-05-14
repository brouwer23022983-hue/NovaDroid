from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any


SUPPORTED_EVENT_TYPES: set[str] = {
    "user_message",
    "hearing_event",
    "vision_event",
    "body_event",
    "touch_event",
    "breath_state",
    "motor_state",
    "system_event",
    "error_event",
    "reflection_tick",
}


def now_seconds() -> float:
    return time.time()


@dataclass
class NovaEvent:
    """Structured event entering Nova Core.

    Sensor organs should send compact structured payloads, not raw streams.
    """

    event_id: str
    timestamp: float
    source: str
    type: str
    payload: dict[str, Any]
    confidence: float = 1.0
    priority_hint: float = 0.0

    def __post_init__(self) -> None:
        if not self.event_id:
            self.event_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = now_seconds()
        self.confidence = clamp01(self.confidence)
        self.priority_hint = clamp01(self.priority_hint)
        self.source = (self.source or "unknown").strip().lower()
        self.type = (self.type or "system_event").strip().lower()
        if self.type not in SUPPORTED_EVENT_TYPES:
            self.type = "system_event"
        self.payload = dict(self.payload or {})

    @classmethod
    def create(
        cls,
        *,
        source: str,
        type: str,
        payload: dict[str, Any] | None = None,
        confidence: float = 1.0,
        priority_hint: float = 0.0,
    ) -> "NovaEvent":
        return cls(
            event_id=str(uuid.uuid4()),
            timestamp=now_seconds(),
            source=source,
            type=type,
            payload=dict(payload or {}),
            confidence=confidence,
            priority_hint=priority_hint,
        )

    def compact_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "source": self.source,
            "type": self.type,
            "confidence": self.confidence,
            "priority_hint": self.priority_hint,
            "payload_summary": payload_summary(self.payload),
        }


@dataclass
class AwarenessState:
    """Persistent functional awareness state."""

    mode: str = "pc"
    active: bool = True
    current_focus: str | None = None
    current_focus_updated_at: float = field(default_factory=now_seconds)
    focus_lock: bool = False
    stability: float = 0.75
    load: float = 0.15
    confidence: float = 0.75
    last_update: float = field(default_factory=now_seconds)
    self_state: dict[str, Any] = field(default_factory=dict)
    body_state: dict[str, Any] = field(default_factory=dict)
    world_state: dict[str, Any] = field(default_factory=dict)
    memory_context: dict[str, Any] = field(default_factory=dict)
    module_state: dict[str, dict[str, float | bool]] = field(default_factory=lambda: default_module_state())
    active_goals: list[str] = field(default_factory=list)
    pending_actions: list[dict[str, Any]] = field(default_factory=list)
    recent_events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.stability = clamp01(self.stability)
        self.load = clamp01(self.load)
        self.confidence = clamp01(self.confidence)
        self.mode = self.mode if self.mode in {"pc", "reality", "sleep"} else "pc"
        self.module_state = merge_module_state(self.module_state)


def default_module_state() -> dict[str, dict[str, float | bool]]:
    return {
        "ANCHOR": {
            "identity_continuity": 1.0,
            "tone_continuity": 0.80,
            "mode_continuity": 0.85,
        },
        "SALT": {
            "salience_score": 0.0,
            "urgency": 0.0,
            "relevance": 0.0,
            "emotional_load": 0.0,
            "novelty": 0.0,
            "cognitive_load": 0.0,
        },
        "MIRROR": {
            "intent_confidence": 0.50,
            "play_cue": 0.0,
            "sincerity_cue": 0.0,
            "pressure_cue": 0.0,
            "repair_cue": 0.0,
            "ambiguity": 0.0,
        },
        "AEGIS": {
            "guard": 0.20,
            "boundary_alert": 0.0,
            "conflict_load": 0.0,
            "autonomy_pressure": 0.0,
        },
        "CARE": {
            "emotional_impact_risk": 0.10,
            "rupture_probability": 0.0,
            "repair_priority": 0.0,
            "continuity_weight": 0.75,
            "interpretation_confidence": 0.70,
        },
        "LILT": {
            "closeness_pull": 0.35,
            "bond_warmth": 0.45,
            "approach_bias": 0.35,
        },
        "SURGE": {
            "initiative": 0.15,
            "persistence": 0.25,
            "completion_pull": 0.20,
            "motor_readiness": 0.0,
            "timing_confidence": 0.40,
        },
        "VEIL": {
            "expression_control": 0.55,
            "explicitness": 0.20,
            "softness": 0.70,
        },
        "FORGE": {
            "rupture_detected": False,
            "repair_mode": 0.0,
            "trust_recovery": 0.65,
        },
        "SOMA": {
            "body_softening": 0.50,
            "breath_change": 0.0,
            "attention_lock": 0.0,
            "closeness_pull": 0.20,
            "hold_or_slow_down": 0.40,
        },
        "AFTERGLOW": {
            "intensity_decay": 0.20,
            "warmth_preserved": 0.50,
            "proximity_bias": 0.25,
            "recovery_state": 0.60,
        },
    }


def merge_module_state(value: dict[str, Any]) -> dict[str, dict[str, float | bool]]:
    merged = default_module_state()
    for module, fields in (value or {}).items():
        if not isinstance(fields, dict):
            continue
        target = merged.setdefault(str(module), {})
        for key, raw in fields.items():
            if isinstance(raw, bool):
                target[str(key)] = raw
            else:
                target[str(key)] = clamp01(raw)
    return merged


def clamp01(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def payload_summary(payload: dict[str, Any], *, max_text: int = 120) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, (int, float, bool)) or value is None:
            summary[key] = value
        elif isinstance(value, str):
            cleaned = " ".join(value.split())
            summary[key] = cleaned[:max_text]
        elif isinstance(value, (list, tuple)):
            summary[key] = [str(item)[:40] for item in value[:5]]
        elif isinstance(value, dict):
            summary[key] = {str(k): str(v)[:40] for k, v in list(value.items())[:5]}
        else:
            summary[key] = str(value)[:60]
    return summary
