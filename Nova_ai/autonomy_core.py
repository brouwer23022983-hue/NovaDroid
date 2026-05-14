from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Iterable

from .config import Settings
from .memory import MemoryItem


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _short(text: str, limit: int = 160) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


@dataclass(frozen=True)
class AutonomyCandidate:
    action: str
    score: float
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class AutonomyDecision:
    created_at: str
    trigger: str
    mode: str
    selected_action: str
    initiative: float
    confidence: float
    focus: str
    should_emit: bool
    reason: str
    purpose_keys: tuple[str, ...]
    candidates: tuple[AutonomyCandidate, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        options = ", ".join(f"{item.action}={item.score:.2f}" for item in self.candidates[:4])
        return (
            f"AutonomyCore mode={self.mode}, action={self.selected_action}, "
            f"initiative={self.initiative:.2f}, confidence={self.confidence:.2f}, "
            f"focus={self.focus}. Reason={self.reason}. Candidates: {options}."
        )


class AutonomyCore:
    """Logical autonomy permission layer.

    This layer does not run Nova. It exposes memory-derived permission, live
    context and pressure state so the LLM-cognition layer can make the actual
    active choice.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.path = settings.autonomy_path
        self._lock = threading.RLock()
        self._tick_index = 0
        self.latest_decision: AutonomyDecision | None = None

    def evaluate(
        self,
        *,
        trigger: str,
        memories: Iterable[MemoryItem],
        drive_snapshot: object | None = None,
        workspace_snapshot: object | None = None,
        sensorium_snapshot: object | None = None,
        recent_cognition: str = "",
    ) -> AutonomyDecision:
        with self._lock:
            if not self.settings.autonomy_enabled:
                decision = _disabled_decision(trigger)
                self.latest_decision = decision
                return decision

            self._tick_index += 1
            memory_items = tuple(memories)
            purpose_items = _purpose_memories(memory_items)
            pressures = _pressures(drive_snapshot)
            workspace_text = _workspace_text(workspace_snapshot)
            sensorium_text = _sensorium_text(sensorium_snapshot)
            live_focus = _extract_live_focus(workspace_text) or _extract_live_focus(sensorium_text)
            memory_focus = _memory_focus(purpose_items)
            initiative = _permission_pressure(pressures, purpose_items, live_focus, recent_cognition)
            should_emit = bool(purpose_items or live_focus or recent_cognition.strip())
            selected_action = "reasoning_permission" if should_emit else "wait"
            mode = "llm_permission_context" if should_emit else "quiet_context"
            focus = _short(
                " | ".join(item for item in (memory_focus, f"live={live_focus}" if live_focus else "") if item)
                or "geen actuele autonomie-context",
                240,
            )
            candidates = (
                _candidate(
                    "llm_reasoning_permission",
                    initiative,
                    "memory/live context voor LLM-cortex",
                    focus,
                ),
                _candidate("wait", max(0.0, 1.0 - initiative), "geen eigen opdrachtlaag"),
            )

            decision = AutonomyDecision(
                created_at=_now(),
                trigger=trigger,
                mode=mode,
                selected_action=selected_action,
                initiative=round(initiative, 3),
                confidence=round(initiative, 3),
                focus=focus,
                should_emit=should_emit,
                reason=_permission_reason(pressures, should_emit),
                purpose_keys=tuple(item.key for item in purpose_items[:6]),
                candidates=tuple(candidates),
            )
            self.latest_decision = decision
            self._append_decision(decision)
            return decision

    def status_text(self) -> str:
        state = "aan" if self.settings.autonomy_enabled else "uit"
        latest = self.latest_decision.selected_action if self.latest_decision else "geen"
        return (
            f"autonomy={state}, mode=permission_context, latest={latest}, "
            f"geen_eigen_loop, choice=llm_cortex, path={self.path}"
        )

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"read", "latest", "context"}:
            if self.latest_decision:
                return self.latest_decision.context_text()
            rows = self._read_rows()
            if rows:
                return _short(json.dumps(rows[-1], ensure_ascii=False), 600)
            return self.status_text()
        if command in {"json", "snapshot"}:
            if self.latest_decision:
                return self.latest_decision.to_json()
            rows = self._read_rows()
            return json.dumps(rows[-1] if rows else {}, ensure_ascii=False, indent=2)
        return "Onbekend autonomy commando. Gebruik: status, read, json."

    def _append_decision(self, decision: AutonomyDecision) -> None:
        rows = self._read_rows()
        rows.append(asdict(decision))
        rows = rows[-max(1, self.settings.autonomy_max_entries) :]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        if text:
            text += "\n"
        self.path.write_text(text, encoding="utf-8")

    def _read_rows(self) -> list[dict[str, object]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, object]] = []
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
        except (OSError, json.JSONDecodeError):
            return []
        return rows


def build_autonomy_core(settings: Settings) -> AutonomyCore:
    return AutonomyCore(settings=settings)


def _disabled_decision(trigger: str) -> AutonomyDecision:
    return AutonomyDecision(
        created_at=_now(),
        trigger=trigger,
        mode="disabled",
        selected_action="wait",
        initiative=0.0,
        confidence=0.0,
        focus="autonomie staat uit",
        should_emit=False,
        reason="disabled",
        purpose_keys=(),
        candidates=(),
    )


def _pressures(snapshot: object | None) -> dict[str, float]:
    raw = getattr(snapshot, "pressures", {}) if snapshot is not None else {}
    if not isinstance(raw, dict):
        return {}
    values: dict[str, float] = {}
    for key, value in raw.items():
        try:
            values[str(key)] = _clamp(float(value))
        except (TypeError, ValueError):
            continue
    return values


def _workspace_text(snapshot: object | None) -> str:
    if snapshot is None:
        return ""
    context = getattr(snapshot, "context_text", None)
    if callable(context):
        return _short(context(), 900)
    return _short(str(snapshot), 900)


def _sensorium_text(snapshot: object | None) -> str:
    if snapshot is None:
        return ""
    context = getattr(snapshot, "context_text", None)
    if callable(context):
        return _short(context(), 700)
    return _short(str(snapshot), 700)


def _purpose_memories(memories: tuple[MemoryItem, ...]) -> tuple[MemoryItem, ...]:
    markers = (
        "purpose",
        "drive",
        "self_direction",
        "open_loop",
        "autonomy",
        "permission",
        "permissie",
        "keuze",
        "reasoning",
        "llm_choice",
        "zelfrichting",
        "geheugen",
        "memory",
    )
    selected = []
    for item in memories:
        text = f"{item.key} {item.value}".lower()
        if any(marker in text for marker in markers):
            selected.append(item)
    return tuple(selected[:12])


def _memory_focus(purpose_items: tuple[MemoryItem, ...]) -> str:
    if not purpose_items:
        return ""
    item = purpose_items[0]
    return _short(f"{item.key}: {item.value}", 170)


def _permission_pressure(
    pressures: dict[str, float],
    purpose_items: tuple[MemoryItem, ...],
    live_focus: str,
    recent_cognition: str,
) -> float:
    learning = pressures.get("learning_continuity", 0.30)
    curiosity = pressures.get("curiosity_orientation", 0.30)
    coherence = pressures.get("coherence_autonomy", 0.30)
    connection = pressures.get("connection_attunement", 0.28)
    signal = 0.16
    if purpose_items:
        signal += 0.24
    if live_focus:
        signal += 0.18
    if recent_cognition.strip():
        signal += 0.10
    signal += learning * 0.14 + curiosity * 0.10 + coherence * 0.10 + connection * 0.10
    return _clamp(signal)


def _permission_reason(pressures: dict[str, float], should_emit: bool) -> str:
    dominant = "geen druk"
    if pressures:
        key, value = max(pressures.items(), key=lambda item: (item[1], item[0]))
        dominant = f"{key}={value:.2f}"
    state = "available" if should_emit else "empty"
    return f"{state}; dominant={dominant}; permission-context only, LLM kiest zelf"


def _score_candidates(
    *,
    pressures: dict[str, float],
    purpose_items: tuple[MemoryItem, ...],
    workspace_text: str,
    sensorium_text: str,
    recent_cognition: str,
) -> list[AutonomyCandidate]:
    workspace_lower = workspace_text.lower()
    sensorium_lower = sensorium_text.lower()
    cognition_lower = recent_cognition.lower()
    learning = pressures.get("learning_continuity", 0.30)
    curiosity = pressures.get("curiosity_orientation", 0.30)
    coherence = pressures.get("coherence_autonomy", 0.30)
    connection = pressures.get("connection_attunement", 0.28)
    safety = pressures.get("safety_integrity", 0.18)
    rest = pressures.get("rest_recovery", 0.18)

    candidates = [
        _candidate(
            "wait",
            0.18 + (safety * 0.36) + (rest * 0.25),
            "veiligheid/rust remt initiatief",
        ),
    ]
    for item in purpose_items:
        text = f"{item.key} {item.value}".lower()
        score = 0.12 + (learning * 0.22) + (coherence * 0.18) + (curiosity * 0.14) + (connection * 0.10)
        if _contains_any(text, ("mag", "permissie", "permission", "keuze", "reasoning", "llm")):
            score += 0.18
        if _contains_any(text, ("live feed", "vision", "camera", "zien", "observeert")) and _contains_any(
            workspace_lower + " " + sensorium_lower,
            ("vision", "camera", "person", "face"),
        ):
            score += 0.14
        if _contains_any(text, ("memory", "geheugen", "purpose")):
            score += 0.10
        if _contains_any(text, ("project", "code", "core", "open loop", "verbeter")) and _contains_any(
            workspace_lower + " " + cognition_lower,
            ("project", "code", "system", "file", "context"),
        ):
            score += 0.12
        if _contains_any(text, ("abel", "aanspreekt", "roepen", "spreken")) and _contains_any(
            workspace_lower + " " + sensorium_lower + " " + cognition_lower,
            ("abel", "person", "face", "speech", "voice"),
        ):
            score += 0.14
        candidates.append(
            _candidate(
                f"memory:{item.key}",
                score,
                f"memory={item.key}",
                _short(item.value, 120),
            )
        )
    return sorted(candidates, key=lambda item: (-item.score, item.action))


def _candidate(action: str, score: float, *evidence: str) -> AutonomyCandidate:
    return AutonomyCandidate(
        action=action,
        score=round(_clamp(score), 3),
        evidence=tuple(item for item in evidence if item),
    )


def _contains_any(text: str, markers: tuple[str, ...]) -> float:
    return 1.0 if any(marker in text for marker in markers) else 0.0


def _initiative_from(candidate: AutonomyCandidate, pressures: dict[str, float]) -> float:
    safety = pressures.get("safety_integrity", 0.18)
    rest = pressures.get("rest_recovery", 0.18)
    inhibition = max(0.0, safety - 0.62) * 0.28 + max(0.0, rest - 0.70) * 0.22
    return _clamp(candidate.score - inhibition)


def _focus_line(
    candidate: AutonomyCandidate,
    purpose_items: tuple[MemoryItem, ...],
    workspace_text: str,
    sensorium_text: str,
) -> str:
    if candidate.action.startswith("memory:"):
        key = candidate.action.removeprefix("memory:")
        for item in purpose_items:
            if item.key == key:
                live = _extract_live_focus(workspace_text) or _extract_live_focus(sensorium_text)
                suffix = f" Actuele feed: {live}" if live else ""
                return _short(f"{item.key}: {item.value}.{suffix}", 240)
    return "wachten zonder willekeurige actie"


def _extract_live_focus(text: str) -> str:
    for marker in ("person_candidate", "face", "vision", "camera", "speech", "hearing"):
        match = re.search(rf".{{0,45}}{re.escape(marker)}.{{0,85}}", text, re.IGNORECASE)
        if match:
            return match.group(0)
    return ""


def _reason(candidate: AutonomyCandidate, pressures: dict[str, float], should_emit: bool) -> str:
    evidence = ", ".join(candidate.evidence) if candidate.evidence else "score uit drive/workspace/memory"
    emitted = "emit" if should_emit else "hold"
    dominant = "geen druk"
    if pressures:
        key, value = max(pressures.items(), key=lambda item: (item[1], item[0]))
        dominant = f"{key}={value:.2f}"
    return f"{evidence}; dominant={dominant}; {emitted}; permission-only, LLM kiest"
