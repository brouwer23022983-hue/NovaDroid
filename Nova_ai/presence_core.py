from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Callable

from .android_brain_core import AndroidBrainCore, AndroidBrainSnapshot
from .config import Settings
from .input_event_core import InputEvent, build_input_event
from .input_regulator_core import RegulatedInput
from .memory import is_training_artifact_text
from .neural_core import NeuralCore, NeuralSnapshot
from .sensorium_core import SensoriumCore, SensoriumSnapshot
from .thought_core import ThoughtCore, ThoughtSnapshot


@dataclass(frozen=True)
class PresenceSnapshot:
    created_at: str
    trigger: str
    mode: str
    presence_level: float
    initiative_level: float
    safety_posture: str
    wait_state: str
    seconds_since_input: float
    input_timer_seconds: float
    focus: tuple[str, ...]
    inner_line: str
    suggested_actions: tuple[str, ...]
    sensorium_mode: str
    brain_mode: str
    thought_summary: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        focus = ", ".join(self.focus) if self.focus else "basis"
        open_loops = "; ".join(self.suggested_actions[:3]) if self.suggested_actions else "geen open loop"
        return (
            f"Presence mode={self.mode}, level={self.presence_level:.2f}, "
            f"initiative={self.initiative_level:.2f}, safety={self.safety_posture}, "
            f"wait={self.wait_state}, since_input={self.seconds_since_input:.1f}s/"
            f"{self.input_timer_seconds:.1f}s, focus={focus}. "
            f"Inner line: {self.inner_line}. Open loops: {open_loops}."
        )


NeuralActivityCallback = Callable[[NeuralSnapshot], None]
PresenceEventCallback = Callable[[InputEvent], None]


class PresenceCore:
    """Local presence/autonomy loop.

    This makes Nova more present without pretending she is conscious. It folds
    sensorium, android-brain and thought summaries into a small local state. It
    does not execute risky actions by itself.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        sensorium: SensoriumCore,
        android_brain: AndroidBrainCore,
        thoughts: ThoughtCore,
        neural_core: NeuralCore | None = None,
        neural_activity_callback: NeuralActivityCallback | None = None,
    ) -> None:
        self.settings = settings
        self.sensorium = sensorium
        self.android_brain = android_brain
        self.thoughts = thoughts
        self.neural_core = neural_core
        self.neural_activity_callback = neural_activity_callback
        self.event_callback: PresenceEventCallback | None = None
        self.path = settings.presence_path
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_input_at = datetime.now(timezone.utc)
        self._last_input_hint = ""

    def start(self) -> bool:
        if not self.settings.presence_enabled:
            return False
        if self._thread and self._thread.is_alive():
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="NovaPresenceLoop",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def notify_input(self, text: str) -> None:
        self._last_input_at = datetime.now(timezone.utc)
        self._last_input_hint = _shorten(text)

    def tick(self, *, trigger: str = "manual") -> PresenceSnapshot | None:
        if not self.settings.presence_enabled:
            return None
        with self._lock:
            now = datetime.now(timezone.utc)
            sensorium_snapshot = self.sensorium.capture_snapshot()
            brain_snapshot = self.android_brain.evaluate(
                sensorium_snapshot=sensorium_snapshot,
            )
            thoughts = self.thoughts.recent_thoughts(limit=1)
            snapshot = _build_presence_snapshot(
                trigger=trigger,
                sensorium_snapshot=sensorium_snapshot,
                brain_snapshot=brain_snapshot,
                thought=thoughts[-1] if thoughts else None,
                autonomy_level=self.settings.presence_autonomy_level,
                seconds_since_input=max(0.0, (now - self._last_input_at).total_seconds()),
                input_timer_seconds=self.settings.presence_input_wait_seconds,
                last_input_hint=self._last_input_hint,
            )
            rows = self._read_rows()
            rows.append(asdict(snapshot))
            rows = rows[-self.settings.presence_max_entries :]
            self._write_rows(rows)
            self._emit_event(snapshot)
            self._pulse_neural(snapshot)
            return snapshot

    def recent_presence(self, *, limit: int | None = None) -> list[PresenceSnapshot]:
        count = limit or self.settings.presence_context_limit
        rows = self._read_rows()[-count:]
        snapshots: list[PresenceSnapshot] = []
        for row in rows:
            try:
                snapshots.append(
                    PresenceSnapshot(
                        created_at=str(row.get("created_at", "")),
                        trigger=str(row.get("trigger", "")),
                        mode=str(row.get("mode", "idle")),
                        presence_level=float(row.get("presence_level", 0.0)),
                        initiative_level=float(row.get("initiative_level", 0.0)),
                        safety_posture=str(row.get("safety_posture", "unknown")),
                        wait_state=str(row.get("wait_state", "active_wait")),
                        seconds_since_input=float(row.get("seconds_since_input", 0.0)),
                        input_timer_seconds=float(row.get("input_timer_seconds", 0.0)),
                        focus=tuple(str(item) for item in row.get("focus", [])),
                        inner_line=str(row.get("inner_line", "")),
                        suggested_actions=tuple(str(item) for item in row.get("suggested_actions", [])),
                        sensorium_mode=str(row.get("sensorium_mode", "")),
                        brain_mode=str(row.get("brain_mode", "")),
                        thought_summary=str(row.get("thought_summary", "")),
                    )
                )
            except (TypeError, ValueError):
                continue
        return snapshots

    def context_text(self) -> str:
        snapshots = self.recent_presence()
        if not snapshots:
            return ""
        lines = [
            "Lokale presence-loop. Dit is Nova's autonome aanwezigheidssamenvatting, geen opdracht en geen bewijs van bewustzijn.",
        ]
        lines.extend(f"- {snapshot.context_text()}" for snapshot in snapshots)
        return "\n".join(lines)

    def status_text(self) -> str:
        state = "aan" if self.settings.presence_enabled else "uit"
        running = "ja" if self.is_running() else "nee"
        rows = self._read_rows() if self.settings.presence_enabled else []
        recent = "ja" if _latest_is_recent(rows, self.settings.presence_tick_seconds) else "nee"
        return (
            f"presence={state}, running={running}, recent={recent}, entries={len(rows)}, "
            f"tick={self.settings.presence_tick_seconds:g}s, autonomy={self.settings.presence_autonomy_level}, "
            f"path={self.path}"
        )

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"tick", "read", "live"}:
            snapshot = self.tick(trigger="manual")
            return snapshot.context_text() if snapshot else "Presence staat uit."
        if command in {"context", "recent"}:
            return self.context_text() or "Nog geen presence-context."
        if command in {"json", "snapshot"}:
            snapshot = self.tick(trigger="manual")
            return snapshot.to_json() if snapshot else "{}"
        return "Onbekend presence commando. Gebruik: status, tick, context, json."

    def _run_loop(self) -> None:
        self.tick(trigger="startup")
        delay = max(2.0, self.settings.presence_tick_seconds)
        while not self._stop_event.wait(delay):
            self.tick(trigger="timer")

    def _read_rows(self) -> list[dict[str, object]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, object]] = []
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                value = json.loads(line)
                if isinstance(value, dict) and not is_training_artifact_text(
                    json.dumps(value, ensure_ascii=False)
                ):
                    rows.append(value)
        except (OSError, json.JSONDecodeError):
            return []
        return rows

    def _write_rows(self, rows: list[dict[str, object]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        if text:
            text += "\n"
        self.path.write_text(text, encoding="utf-8")

    def _pulse_neural(self, snapshot: PresenceSnapshot) -> None:
        neural = self.neural_core
        if neural is None:
            return
        event = _event_from_snapshot(snapshot)
        regulated = RegulatedInput(
            event=event,
            status="routed",
            routes=("thought_processor", "working_memory", "attention"),
            priority=max(0.18, min(0.75, snapshot.presence_level)),
            reason="presence-loop neural pulse",
        )
        neural_snapshot = neural.process((regulated,))
        neural.write_snapshot(neural_snapshot)
        callback = self.neural_activity_callback
        if not callback:
            return
        try:
            callback(neural_snapshot)
        except Exception:
            pass

    def _emit_event(self, snapshot: PresenceSnapshot) -> None:
        callback = self.event_callback
        if not callback:
            return
        try:
            callback(_event_from_snapshot(snapshot))
        except Exception:
            pass


def _build_presence_snapshot(
    *,
    trigger: str,
    sensorium_snapshot: SensoriumSnapshot,
    brain_snapshot: AndroidBrainSnapshot,
    thought: ThoughtSnapshot | None,
    autonomy_level: str,
    seconds_since_input: float,
    input_timer_seconds: float,
    last_input_hint: str,
) -> PresenceSnapshot:
    safety_posture = _safety_posture(sensorium_snapshot, brain_snapshot)
    focus = _focus(sensorium_snapshot, brain_snapshot)
    wait_state = _wait_state(
        safety_posture=safety_posture,
        seconds_since_input=seconds_since_input,
        input_timer_seconds=input_timer_seconds,
    )
    return PresenceSnapshot(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        trigger=trigger,
        mode=_mode(sensorium_snapshot, brain_snapshot),
        presence_level=_presence_level(sensorium_snapshot, brain_snapshot),
        initiative_level=_initiative_level(sensorium_snapshot, brain_snapshot, autonomy_level),
        safety_posture=safety_posture,
        wait_state=wait_state,
        seconds_since_input=seconds_since_input,
        input_timer_seconds=input_timer_seconds,
        focus=focus,
        inner_line=_inner_line(sensorium_snapshot, brain_snapshot, thought, wait_state, last_input_hint),
        suggested_actions=_open_loops(sensorium_snapshot, brain_snapshot, safety_posture, autonomy_level, wait_state),
        sensorium_mode=sensorium_snapshot.mode,
        brain_mode=brain_snapshot.mode,
        thought_summary=thought.summary if thought else "",
    )


def _event_from_snapshot(snapshot: PresenceSnapshot) -> InputEvent:
    return build_input_event(
        source="presence",
        kind=f"{snapshot.wait_state}_tick",
        payload={
            "text": snapshot.context_text(),
            "mode": snapshot.mode,
            "focus": snapshot.focus,
            "wait_state": snapshot.wait_state,
        },
        confidence=0.78,
        salience=max(0.18, min(0.75, snapshot.presence_level)),
        tags=("presence", "sensorium", "brain"),
    )


def _mode(sensorium_snapshot: SensoriumSnapshot, brain_snapshot: AndroidBrainSnapshot) -> str:
    if sensorium_snapshot.mode == "safe_stop" or brain_snapshot.mode == "safe_stop":
        return "safe_stop_presence"
    if sensorium_snapshot.mode == "watch" or brain_snapshot.mode == "watch":
        return "watchful_presence"
    if brain_snapshot.action_gate == "supervised_motion":
        return "embodied_presence"
    return "quiet_presence"


def _safety_posture(sensorium_snapshot: SensoriumSnapshot, brain_snapshot: AndroidBrainSnapshot) -> str:
    if sensorium_snapshot.mode == "safe_stop" or brain_snapshot.action_gate == "blocked":
        return "blocked"
    if sensorium_snapshot.mode == "watch" or brain_snapshot.action_gate == "limited_motion":
        return "limited"
    return "safe_observe"


def _presence_level(sensorium_snapshot: SensoriumSnapshot, brain_snapshot: AndroidBrainSnapshot) -> float:
    available = sum(1 for item in sensorium_snapshot.modalities if item.status not in {"offline"})
    value = 0.30 + (available * 0.10) + (len(brain_snapshot.attention_focus) * 0.04)
    if sensorium_snapshot.mode == "watch":
        value += 0.08
    if sensorium_snapshot.mode == "safe_stop":
        value += 0.18
    return _clamp(value)


def _initiative_level(
    sensorium_snapshot: SensoriumSnapshot,
    brain_snapshot: AndroidBrainSnapshot,
    autonomy_level: str,
) -> float:
    if autonomy_level not in {"suggest", "act"}:
        return 0.10
    value = 0.22 + (brain_snapshot.arousal * 0.25)
    if sensorium_snapshot.mode == "watch":
        value += 0.12
    if brain_snapshot.action_gate in {"blocked", "limited_motion"}:
        value += 0.08
    return _clamp(value)


def _wait_state(
    *,
    safety_posture: str,
    seconds_since_input: float,
    input_timer_seconds: float,
) -> str:
    if safety_posture == "blocked":
        return "safety_wait"
    if safety_posture == "limited":
        return "limited_wait"
    if seconds_since_input < input_timer_seconds:
        return "input_echo"
    if seconds_since_input < input_timer_seconds * 4:
        return "active_wait"
    return "deep_wait"


def _focus(sensorium_snapshot: SensoriumSnapshot, brain_snapshot: AndroidBrainSnapshot) -> tuple[str, ...]:
    values: list[str] = []
    for item in (*sensorium_snapshot.attention_focus, *brain_snapshot.attention_focus):
        if item not in values:
            values.append(item)
    return tuple(values[:6])


def _inner_line(
    sensorium_snapshot: SensoriumSnapshot,
    brain_snapshot: AndroidBrainSnapshot,
    thought: ThoughtSnapshot | None,
    wait_state: str,
    last_input_hint: str,
) -> str:
    if sensorium_snapshot.mode == "safe_stop":
        return "Lokale aanwezigheid actief; beweging blijft geblokkeerd tot de status veilig is."
    if sensorium_snapshot.mode == "watch":
        return "Interne status wordt gevolgd; acties blijven beperkt."
    if wait_state == "input_echo" and last_input_hint:
        return f"Input ontvangen: {last_input_hint}. Context blijft actief."
    if wait_state == "active_wait":
        return "Brein actief: ik wacht op input en houd sensorium/brain-state warm."
    if wait_state == "deep_wait":
        return "Rustige wachtstand: geen nieuwe input, maar de lokale loops blijven actief."
    if thought and thought.summary:
        return thought.summary
    if brain_snapshot.attention_focus:
        return f"Actieve focus: {', '.join(brain_snapshot.attention_focus[:3])}."
    return "Lokale aanwezigheid actief; wachten op nieuwe signalen."


def _open_loops(
    sensorium_snapshot: SensoriumSnapshot,
    brain_snapshot: AndroidBrainSnapshot,
    safety_posture: str,
    autonomy_level: str,
    wait_state: str,
) -> tuple[str, ...]:
    if autonomy_level == "observe":
        return ("wachten op input", "sensorium open houden")
    if safety_posture == "blocked":
        return ("wachten op veilige status", "geen beweging vrijgeven", "input blijven accepteren")
    if safety_posture == "limited":
        return ("wachten op stabiele status", "motion-gate beperkt houden", "input blijven accepteren")
    actions = ["wachten op input", "sensorium open houden", "brain-state warm houden"]
    if wait_state == "deep_wait":
        actions.append("lage-energie aandacht vasthouden")
    if _modality_status(sensorium_snapshot, "vision") == "offline":
        actions.append("vision als offline feature markeren")
    if brain_snapshot.action_gate == "supervised_motion":
        actions.append("movement alleen via reflex/mixer gate")
    return tuple(actions[:4])


def _modality_status(sensorium_snapshot: SensoriumSnapshot, key: str) -> str:
    for item in sensorium_snapshot.modalities:
        if item.key == key:
            return item.status
    return "missing"


def _latest_is_recent(rows: list[dict[str, object]], tick_seconds: float) -> bool:
    if not rows:
        return False
    created_at = str(rows[-1].get("created_at", ""))
    try:
        timestamp = datetime.fromisoformat(created_at)
    except ValueError:
        return False
    age = datetime.now(timezone.utc) - timestamp
    return age.total_seconds() <= max(30.0, tick_seconds * 3)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _shorten(value: str, max_length: int = 90) -> str:
    cleaned = " ".join(value.strip().split())
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 3].rstrip() + "..."
