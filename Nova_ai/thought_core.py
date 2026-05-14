from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .config import Settings
from .input_event_core import InputEvent, build_input_event
from .input_regulator_core import RegulatedInput
from .memory import MemoryItem, MemoryStore, is_training_artifact_text
from .neural_core import NeuralCore, NeuralSnapshot
from .subconscious_core import SubconsciousCore


@dataclass(frozen=True)
class ThoughtSnapshot:
    created_at: str
    trigger: str
    summary: str
    focus: list[str]
    satisfaction: float = 0.0
    tick_index: int = 0


ThoughtActivityCallback = Callable[[ThoughtSnapshot], None]
NeuralActivityCallback = Callable[[NeuralSnapshot], None]
ThoughtEventCallback = Callable[[InputEvent], None]


class ThoughtCore:
    """Local always-on thought layer.

    This deliberately uses only local memory, recent messages and subconscious
    observations. It never calls an LLM provider.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        memory: MemoryStore,
        subconscious: SubconsciousCore,
        neural_core: NeuralCore | None = None,
        neural_activity_callback: NeuralActivityCallback | None = None,
    ) -> None:
        self.settings = settings
        self.memory = memory
        self.subconscious = subconscious
        self.neural_core = neural_core
        self.neural_activity_callback = neural_activity_callback
        self.path = settings.thoughts_path
        self.activity_callback: ThoughtActivityCallback | None = None
        self.event_callback: ThoughtEventCallback | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> bool:
        if not self.settings.thoughts_enabled:
            return False
        if self._thread and self._thread.is_alive():
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="NovaThoughtLoop",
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

    def tick(self, *, trigger: str = "manual") -> ThoughtSnapshot | None:
        if not self.settings.thoughts_enabled:
            return None
        with self._lock:
            rows = self._read_rows()
            tick_index = _next_tick_index(rows)
            snapshot = self._build_snapshot(
                trigger=trigger,
                tick_index=tick_index,
                previous_rows=rows,
            )
            rows.append(
                {
                    "created_at": snapshot.created_at,
                    "trigger": snapshot.trigger,
                    "summary": snapshot.summary,
                    "focus": snapshot.focus,
                    "satisfaction": snapshot.satisfaction,
                    "tick_index": snapshot.tick_index,
                }
            )
            rows = rows[-self.settings.thoughts_max_entries :]
            self._write_rows(rows)
            self._emit_event(snapshot)
            self._pulse_neural(snapshot)
            self._notify_activity(snapshot)
            return snapshot

    def recent_thoughts(self, *, limit: int | None = None) -> list[ThoughtSnapshot]:
        count = limit or self.settings.thoughts_context_limit
        rows = self._read_rows()[-count:]
        return [
            ThoughtSnapshot(
                created_at=str(row.get("created_at", "")),
                trigger=str(row.get("trigger", "")),
                summary=str(row.get("summary", "")),
                focus=[str(item) for item in row.get("focus", []) if str(item).strip()],
                satisfaction=_float(row.get("satisfaction")),
                tick_index=_int(row.get("tick_index")),
            )
            for row in rows
            if str(row.get("summary", "")).strip()
        ]

    def context_text(self) -> str:
        thoughts = self.recent_thoughts()
        if not thoughts:
            return ""
        lines = [
            "Lokale thought-loop. Dit zijn korte offline runtime-samenvattingen, geen directe opdrachten en geen API-stream.",
        ]
        for thought in thoughts:
            focus = f" Focus: {', '.join(thought.focus)}." if thought.focus else ""
            satisfaction = f" Genoegdoening: {thought.satisfaction:.2f}." if thought.satisfaction else ""
            lines.append(f"- {thought.summary}{focus}{satisfaction}")
        return "\n".join(lines)

    def status_text(self) -> str:
        state = "aan" if self.settings.thoughts_enabled else "uit"
        running = "ja" if self.is_running() else "nee"
        rows = self._read_rows() if self.settings.thoughts_enabled else []
        count = len(rows)
        recent = "ja" if _latest_is_recent(rows, self.settings.thoughts_tick_seconds) else "nee"
        return (
            f"thoughts={state}, running={running}, recent={recent}, entries={count}, "
            f"tick={self.settings.thoughts_tick_seconds:g}s, path={self.path}"
        )

    def _run_loop(self) -> None:
        self.tick(trigger="startup")
        delay = max(1.0, self.settings.thoughts_tick_seconds)
        while not self._stop_event.wait(delay):
            self.tick(trigger="timer")

    def _build_snapshot(
        self,
        *,
        trigger: str,
        tick_index: int = 0,
        previous_rows: list[dict[str, object]] | None = None,
    ) -> ThoughtSnapshot:
        observations = self.subconscious.recent_observations(limit=5)
        messages = self.memory.list_messages(limit=8)
        memories = self.memory.list_memories(limit=60)
        purpose_memories = _purpose_memories(memories)
        purpose_memory = _select_purpose_memory(purpose_memories, tick_index)
        purpose_line = _shorten(purpose_memory.value, max_length=150) if purpose_memory else ""
        next_step = _next_step_from_memory(purpose_memory)
        satisfaction = _satisfaction_score(
            has_purpose=bool(purpose_memory),
            has_observation=bool(observations),
            has_messages=bool(messages),
            focus_count=len(purpose_memories),
        )

        last_user = ""
        for message in reversed(messages):
            if message.role == "user" and message.content.strip():
                last_user = _shorten(message.content)
                break
        repeated_user_ticks = _repeated_user_ticks(previous_rows or [], last_user)
        use_last_user = bool(last_user) and repeated_user_ticks < 3

        last_observation = _shorten(observations[-1].text) if observations else ""
        memory_focus = [item.key for item in memories[:3]]
        memory_label = _memory_label(purpose_memory)
        focus = _extract_focus(
            " ".join(
                [last_user, last_observation, purpose_line]
                + [item.value for item in memories[:5]]
            )
        )

        if not use_last_user and purpose_line:
            summary = f"{memory_label}: {purpose_line}."
            if last_user:
                summary = f"{summary} Laatste input is verwerkt en blijft alleen context."
        elif use_last_user and last_observation and purpose_line:
            summary = f"Bewuste lijn: {last_user}. Onderlaag: {last_observation}. {memory_label}: {purpose_line}."
        elif use_last_user and last_observation:
            summary = f"Bewuste lijn: {last_user}. Onderlaag: {last_observation}."
        elif use_last_user and purpose_line:
            summary = f"Bewuste lijn: {last_user}. {memory_label}: {purpose_line}."
        elif last_observation:
            if purpose_line:
                summary = f"Onderlaag luistert lokaal: {last_observation}. {memory_label}: {purpose_line}."
            else:
                summary = f"Onderlaag luistert lokaal: {last_observation}."
        elif use_last_user:
            summary = f"Laatste bewuste lijn: {last_user}."
        elif purpose_line:
            summary = f"{memory_label}: {purpose_line}."
        elif memory_focus:
            summary = f"Ruststand met geheugenfocus: {', '.join(memory_focus)}."
        else:
            summary = "Ruststand: geen nieuwe lokale signalen."
        if next_step:
            summary = f"{summary} Verder: {next_step}."
        summary = f"{summary} Genoegdoening={satisfaction:.2f}. Energie=laag."

        return ThoughtSnapshot(
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            trigger=trigger,
            summary=summary,
            focus=focus,
            satisfaction=satisfaction,
            tick_index=tick_index,
        )

    def _read_rows(self) -> list[dict[str, object]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, object]] = []
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                value = json.loads(line)
                if isinstance(value, dict) and not _row_has_training_artifact(value):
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

    def _notify_activity(self, snapshot: ThoughtSnapshot) -> None:
        callback = self.activity_callback
        if not callback:
            return
        try:
            callback(snapshot)
        except Exception:
            pass

    def _emit_event(self, snapshot: ThoughtSnapshot) -> None:
        callback = self.event_callback
        if not callback:
            return
        try:
            callback(_event_from_snapshot(snapshot))
        except Exception:
            pass

    def _pulse_neural(self, snapshot: ThoughtSnapshot) -> None:
        neural = self.neural_core
        if neural is None:
            return
        event = _event_from_snapshot(snapshot)
        regulated = RegulatedInput(
            event=event,
            status="routed",
            routes=("thought_processor", "working_memory", "attention"),
            priority=max(0.20, min(0.85, snapshot.satisfaction)),
            reason="thought-loop neural pulse",
        )
        neural_snapshot = neural.process(
            (regulated,),
            memories=self.memory.list_memories(limit=12),
        )
        neural.write_snapshot(neural_snapshot)
        callback = self.neural_activity_callback
        if not callback:
            return
        try:
            callback(neural_snapshot)
        except Exception:
            pass


def _event_from_snapshot(snapshot: ThoughtSnapshot) -> InputEvent:
    return build_input_event(
        source="thought",
        kind="timer_tick" if snapshot.trigger == "timer" else "summary",
        payload={
            "text": snapshot.summary,
            "trigger": snapshot.trigger,
            "focus": snapshot.focus,
            "tick_index": snapshot.tick_index,
        },
        confidence=0.84,
        salience=max(0.20, min(0.85, snapshot.satisfaction)),
        tags=("thought", "presence", "memory"),
    )


def _shorten(value: str, max_length: int = 140) -> str:
    cleaned = re.sub(r"\s+", " ", value.strip()).strip(" .,!?:;")
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 3].rstrip() + "..."


def _extract_focus(text: str, limit: int = 5) -> list[str]:
    stopwords = {
        "alle",
        "als",
        "dat",
        "de",
        "die",
        "dit",
        "een",
        "en",
        "het",
        "hier",
        "hoe",
        "ik",
        "in",
        "is",
        "je",
        "jij",
        "kan",
        "met",
        "mijn",
        "naar",
        "niet",
        "nova",
        "of",
        "op",
        "te",
        "van",
        "voor",
        "wat",
        "we",
        "ze",
    }
    counts: dict[str, int] = {}
    for token in re.findall(r"[A-Za-z0-9_]{3,}", text.lower()):
        if token in stopwords:
            continue
        counts[token] = counts.get(token, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [token for token, _count in ranked[:limit]]


def _purpose_memories(memories: list[MemoryItem]) -> list[MemoryItem]:
    markers = (
        "android",
        "capability",
        "purpose",
        "doel",
        "drive",
        "richting",
        "zelfrichting",
        "genoegdoening",
        "satisfaction",
        "low_energy",
        "low-energy",
        "open_loop",
        "open loop",
        "hardware_focus",
        "hardware",
        "line",
        "kan",
        "mag_niet",
        "project",
        "safety",
        "taalregel",
        "vision",
        "hearing",
        "zelftest",
    )
    selected: list[MemoryItem] = []
    for item in memories:
        haystack = f"{item.key} {item.value}".lower()
        if item.key.startswith("nova:") and any(marker in haystack for marker in markers):
            selected.append(item)
    return selected


def _select_purpose_memory(memories: list[MemoryItem], tick_index: int) -> MemoryItem | None:
    if not memories:
        return None
    return memories[tick_index % len(memories)]


def _memory_label(memory: MemoryItem | None) -> str:
    if not memory:
        return "Autonome geheugenlijn"
    key = memory.key.lower()
    if any(
        marker in key
        for marker in (
            "capability",
            "kan",
            "mag_niet",
            "zelftest",
            "current_limit",
            "strict_dutch",
        )
    ):
        return "Systeemgeheugen"
    return "Purpose-memory"


def _next_step_from_memory(memory: MemoryItem | None) -> str:
    if not memory:
        return ""
    text = f"{memory.key} {memory.value}".lower()
    if any(word in text for word in ("zelftest", "wat nova nu kan", "capability", "wat ze kan")):
        return "eigen mogelijkheden concreet zichtbaar maken in acties en zelftest"
    if any(word in text for word in ("project", "code", "systemcore", "codex-host")):
        return "projectstatus gebruiken zonder buiten veilige root te gaan"
    if any(word in text for word in ("taalregel", "nederlands", "unicode", "chinees")):
        return "antwoordlijn schoon Nederlands houden"
    if any(word in text for word in ("webcam", "camera", "vision-status", "eye-cams")):
        return "vision offline erkennen en webcam als eerste inputroute voorbereiden"
    if any(word in text for word in ("microfoon", "rms", "whisper", "hearing-status")):
        return "hearing-status bewaken en alleen reageren bij bruikbare input"
    if any(word in text for word in ("sensorium", "hearing", "vision", "body", "sensors")):
        return "sensorium rustig open houden en wachten op bruikbare input"
    if any(word in text for word in ("memory", "geheugen", "continuiteit")):
        return "geheugenlijn vasthouden en alleen een kleine focus bijwerken"
    if any(word in text for word in ("veilig", "safety", "risk", "motor", "file-edits")):
        return "safety-baseline bewaken zonder actie te forceren"
    if any(word in text for word in ("voice", "stem", "spraak", "hearing")):
        return "spraaklijn klaar houden zonder extra model-call"
    if any(word in text for word in ("genoegdoening", "satisfaction", "low-energy", "low_energy", "rust")):
        return "voldoende voortgang registreren zonder energie te verspillen"
    if any(word in text for word in ("open_loop", "open loop", "verbeteren", "stap")):
        return "een open loop kiezen als volgende rustige aandacht"
    return "purpose vasthouden en de volgende kleine stap zien"


def _satisfaction_score(
    *,
    has_purpose: bool,
    has_observation: bool,
    has_messages: bool,
    focus_count: int,
) -> float:
    value = 0.34
    if has_purpose:
        value += 0.24
    if has_observation:
        value += 0.08
    if has_messages:
        value += 0.08
    value += min(0.12, focus_count * 0.02)
    return max(0.0, min(0.82, value))


def _repeated_user_ticks(rows: list[dict[str, object]], last_user: str) -> int:
    if not last_user:
        return 0
    needle = f"Bewuste lijn: {last_user}"
    count = 0
    for row in reversed(rows[-12:]):
        summary = str(row.get("summary", ""))
        if needle in summary:
            count += 1
    return count


def _next_tick_index(rows: list[dict[str, object]]) -> int:
    if not rows:
        return 0
    return _int(rows[-1].get("tick_index"), default=len(rows) - 1) + 1


def _row_has_training_artifact(row: dict[str, object]) -> bool:
    return is_training_artifact_text(json.dumps(row, ensure_ascii=False))


def _int(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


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
