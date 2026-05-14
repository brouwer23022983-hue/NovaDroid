from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class AwarenessPulse:
    created_at: str
    mode: str
    vision_summary: str
    hearing_summary: str
    body_summary: str
    workspace_summary: str
    changes_since_last_pulse: tuple[str, ...]
    should_wake_llm: bool
    reasoning_mode: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))

    def context_text(self) -> str:
        changes = ", ".join(self.changes_since_last_pulse) if self.changes_since_last_pulse else "geen"
        return (
            f"AwarenessPulse mode={self.mode}, reasoning_mode={self.reasoning_mode}, "
            f"should_wake_llm={'ja' if self.should_wake_llm else 'nee'}. "
            f"Vision: {self.vision_summary}. Hearing: {self.hearing_summary}. "
            f"Body: {self.body_summary}. Workspace: {self.workspace_summary}. "
            f"Changes: {changes}."
        )


def build_awareness_pulse(
    *,
    sensorium_snapshot: object,
    workspace_snapshot: object | None,
    direct_feed_text: str,
    recent_cognition_text: str = "",
) -> AwarenessPulse:
    modalities = list(getattr(sensorium_snapshot, "modalities", ()) or ())
    vision_summary = _modality_summary(modalities, "vision", fallback="vision onbekend")
    hearing_summary = _modality_summary(modalities, "hearing", fallback="hearing onbekend")
    body_summary = _body_summary(sensorium_snapshot, modalities)
    workspace_summary = _short(_context_text(workspace_snapshot) or "workspace nog leeg", 220)
    changes = _changes(sensorium_snapshot, workspace_snapshot, direct_feed_text)
    should_wake = _should_wake_llm(changes, direct_feed_text, workspace_snapshot)
    return AwarenessPulse(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        mode="live_presence",
        vision_summary=_short(vision_summary, 180),
        hearing_summary=_short(hearing_summary, 180),
        body_summary=_short(body_summary, 180),
        workspace_summary=workspace_summary,
        changes_since_last_pulse=tuple(changes[:8]),
        should_wake_llm=should_wake,
        reasoning_mode=_reasoning_mode(should_wake, direct_feed_text, recent_cognition_text),
    )


def _modality_summary(modalities: list[object], key: str, *, fallback: str) -> str:
    for item in modalities:
        if str(getattr(item, "key", "")) == key:
            status = str(getattr(item, "status", "unknown"))
            summary = str(getattr(item, "summary", "")).strip()
            return f"{status}: {summary}" if summary else status
    return fallback


def _body_summary(sensorium_snapshot: object, modalities: list[object]) -> str:
    mode = str(getattr(sensorium_snapshot, "mode", "unknown"))
    parts = [f"sensorium={mode}"]
    for key in ("body", "movement", "touch", "proximity"):
        value = _modality_summary(modalities, key, fallback="")
        if value:
            parts.append(f"{key}={value}")
    return "; ".join(parts)


def _changes(sensorium_snapshot: object, workspace_snapshot: object | None, direct_feed_text: str) -> list[str]:
    text = f"{_context_text(sensorium_snapshot)} {direct_feed_text} {_context_text(workspace_snapshot)}".lower()
    changes: list[str] = []
    markers = (
        ("speech", ("speech", "spraak", "transcript", "voice/transcript")),
        ("hearing_active", ("sound_observation", "speech_like", "recording", "hearing")),
        ("vision_active", ("vision", "camera", "face_1", "person", "persoon")),
        ("motion", ("motion", "beweging")),
        ("safety", ("safe_stop", "critical", "unsafe", "blocked")),
        ("project_focus", ("project", "code", "bestand")),
        ("user_input", ("type/user_input", "nieuwe boodschap", "jij>")),
    )
    for name, needles in markers:
        if any(needle in text for needle in needles):
            changes.append(name)
    return changes


def _should_wake_llm(changes: list[str], direct_feed_text: str, workspace_snapshot: object | None) -> bool:
    if {"speech", "user_input", "safety", "project_focus"} & set(changes):
        return True
    workspace_mode = str(getattr(workspace_snapshot, "mode", ""))
    if workspace_mode in {"user_focus", "protective_focus"}:
        return True
    return "requires_response" in direct_feed_text.lower()


def _reasoning_mode(should_wake: bool, direct_feed_text: str, recent_cognition_text: str) -> str:
    text = f"{direct_feed_text} {recent_cognition_text}".lower()
    if not should_wake:
        return "observe"
    if any(marker in text for marker in ("stop", "safe_stop", "critical", "unsafe")):
        return "protective"
    if any(marker in text for marker in ("vraag", "?", "transcript", "type/user_input")):
        return "respond"
    return "interpret"


def _context_text(value: Any) -> str:
    context = getattr(value, "context_text", None)
    if callable(context):
        try:
            return str(context())
        except Exception:
            return ""
    return str(value or "")


def _short(text: str, limit: int) -> str:
    cleaned = " ".join(str(text).strip().split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."
