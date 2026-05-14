from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
import threading
from typing import Any

from .event_bus import EventBus
from .models import AwarenessState, NovaEvent
from .modules import update_modules
from .persistence import append_journal, load_state, save_state
from .reflection import reflect
from .salience import score_event


class AwarenessCore:
    """Event-driven functional awareness core.

    This layer is deliberately backend-agnostic. It produces compact context for
    a language model, but it does not depend on any specific LLM.
    """

    def __init__(
        self,
        state_path: str | Path,
        journal_path: str | Path,
        seed_path: str | Path | None = None,
    ) -> None:
        self.state_path = Path(state_path)
        self.journal_path = Path(journal_path)
        self.seed_path = Path(seed_path) if seed_path else None
        self.bus = EventBus()
        self.state = AwarenessState()
        self._lock = threading.RLock()
        self.load()

    def load(self) -> AwarenessState:
        with self._lock:
            existed = self.state_path.exists()
            self.state = load_state(self.state_path)
            if self.seed_path and self.seed_path.exists() and not existed:
                self._apply_seed(self.seed_path)
            return self.state

    def save(self) -> None:
        with self._lock:
            save_state(self.state, self.state_path)

    def receive_event(self, event: NovaEvent) -> str:
        with self._lock:
            self.bus.publish(event)
            return event.event_id

    def tick(self) -> list[dict[str, Any]]:
        with self._lock:
            events = self.bus.drain(max_events=50)
            if not events:
                events = [
                    NovaEvent.create(
                        source="awareness_core",
                        type="reflection_tick",
                        payload={"reason": "idle reflection"},
                        confidence=1.0,
                    )
                ]

            suggestions: list[dict[str, Any]] = []
            for event in events:
                result = self.process_event(event)
                suggestions = list(result["action_suggestions"])
            return suggestions

    def process_event(self, event: NovaEvent) -> dict[str, Any]:
        with self._lock:
            salience_result = score_event(event, self.state)
            self.state = update_modules(self.state, event, salience_result)
            action_suggestions = reflect(self.state)
            self.state.pending_actions = action_suggestions
            append_journal(event, salience_result, action_suggestions, self.journal_path)
            self.save()
            return {
                "event_id": event.event_id,
                "salience": salience_result,
                "action_suggestions": action_suggestions,
                "state_summary": self.get_state_summary(),
            }

    def get_state_summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self.state.mode,
                "active": self.state.active,
                "current_focus": self.state.current_focus,
                "current_focus_age": round(max(0.0, self.state.last_update - self.state.current_focus_updated_at), 3),
                "stability": round(self.state.stability, 3),
                "load": round(self.state.load, 3),
                "confidence": round(self.state.confidence, 3),
                "active_goals": list(self.state.active_goals),
                "pending_actions": list(self.state.pending_actions[:3]),
                "recent_event_count": len(self.state.recent_events),
                "module_summary": _module_summary(self.state),
            }

    def get_llm_context(self) -> dict[str, Any]:
        """Return compact model context. Never dump raw journal here."""

        with self._lock:
            return {
                "current_focus": self.state.current_focus,
                "mode": self.state.mode,
                "active_goals": list(self.state.active_goals[:5]),
                "relevant_recent_events": _recent_events_for_context(self.state),
                "body_summary": dict(list(self.state.body_state.items())[:10]),
                "world_summary": dict(list(self.state.world_state.items())[:10]),
                "module_summary": _module_summary(self.state),
                "suggested_action": self.state.pending_actions[0] if self.state.pending_actions else None,
            }

    def _apply_seed(self, seed_path: Path) -> None:
        text = seed_path.read_text(encoding="utf-8", errors="replace")
        self.state.self_state.setdefault("name", _seed_scalar(text, "name", "Nova"))
        self.state.self_state.setdefault("line", _seed_scalar(text, "line", "NovaAI / Nova Core"))
        self.state.self_state.setdefault("fallback_brain", _seed_scalar(text, "fallback_brain", "Nova_local"))
        self.state.active_goals = [
            "Keep Nova Core separate from LLM backend",
            "Use structured sensor events, not raw streams",
            "Select focus and safe action suggestions locally",
        ]
        self.state.world_state.setdefault(
            "hardware",
            {
                "eyes_v0": {"type": "ESP32-CAM OV3660 160", "status": "planned_or_ordered"},
                "ears_v1": {
                    "controller": "ESP32-S3-N16R8",
                    "microphones": "2x INMP441 I2S 14mm",
                    "status": "planned_or_ordered",
                },
            },
        )


def _module_summary(state: AwarenessState) -> dict[str, Any]:
    modules = state.module_state
    return {
        "SALT": {
            "score": round(float(modules["SALT"]["salience_score"]), 3),
            "urgency": round(float(modules["SALT"]["urgency"]), 3),
            "relevance": round(float(modules["SALT"]["relevance"]), 3),
        },
        "AEGIS": {
            "guard": round(float(modules["AEGIS"]["guard"]), 3),
            "conflict_load": round(float(modules["AEGIS"]["conflict_load"]), 3),
        },
        "CARE": {
            "rupture_probability": round(float(modules["CARE"]["rupture_probability"]), 3),
            "repair_priority": round(float(modules["CARE"]["repair_priority"]), 3),
        },
        "SURGE": {
            "initiative": round(float(modules["SURGE"]["initiative"]), 3),
            "completion_pull": round(float(modules["SURGE"]["completion_pull"]), 3),
        },
        "LILT": {
            "bond_warmth": round(float(modules["LILT"]["bond_warmth"]), 3),
            "closeness_pull": round(float(modules["LILT"]["closeness_pull"]), 3),
        },
    }


def _recent_events_for_context(state: AwarenessState) -> list[dict[str, Any]]:
    selected = [
        event
        for event in state.recent_events[-10:]
        if float(event.get("salience_score", 0.0) or 0.0) >= 0.20
    ]
    compact: list[dict[str, Any]] = []
    seen: set[str] = set()
    for event in reversed(selected):
        signature = json_signature(event)
        if signature in seen:
            continue
        seen.add(signature)
        compact.append(
            {
                "type": event.get("type"),
                "source": event.get("source"),
                "salience_score": event.get("salience_score"),
                "payload_summary": event.get("payload_summary", {}),
            }
        )
        if len(compact) >= 5:
            break
    return list(reversed(compact))


def json_signature(event: dict[str, Any]) -> str:
    return json.dumps(
        {
            "type": event.get("type"),
            "source": event.get("source"),
            "payload_summary": event.get("payload_summary", {}),
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _seed_scalar(text: str, key: str, default: str) -> str:
    prefix = f"{key}:"
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(prefix):
            return stripped.split(":", 1)[1].strip() or default
    return default
