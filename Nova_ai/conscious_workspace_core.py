from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Callable

from .config import Settings
from .input_event_core import InputEvent
from .perception_bus import BusEvent, PerceptionBus


@dataclass(frozen=True)
class WorkspaceFocusItem:
    source: str
    kind: str
    score: float
    confidence: float
    salience: float
    summary: str
    tags: tuple[str, ...]


@dataclass(frozen=True)
class ConsciousWorkspaceSnapshot:
    created_at: str
    trigger: str
    mode: str
    bus_cursor: int
    input_count: int
    selected_count: int
    inhibited_count: int
    focus: tuple[str, ...]
    focus_items: tuple[WorkspaceFocusItem, ...]
    inhibited_items: tuple[WorkspaceFocusItem, ...]
    summary: str
    action_hint: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        focus = ", ".join(self.focus) if self.focus else "basis"
        items = "; ".join(f"{item.source}/{item.kind}:{item.score:.2f}" for item in self.focus_items[:5])
        if not items:
            items = "geen geselecteerde signalen"
        return (
            f"ConsciousWorkspace mode={self.mode}, focus={focus}, "
            f"selected={self.selected_count}, inhibited={self.inhibited_count}. "
            f"{self.summary} Action hint: {self.action_hint}. Items: {items}."
        )


WorkspaceActivityCallback = Callable[[ConsciousWorkspaceSnapshot], None]


class ConsciousWorkspaceCore:
    """Large local filter that selects what reaches Nova's active workspace."""

    def __init__(self, *, settings: Settings, bus: PerceptionBus) -> None:
        self.settings = settings
        self.bus = bus
        self.activity_callback: WorkspaceActivityCallback | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_snapshot: ConsciousWorkspaceSnapshot | None = None
        self._last_activity_signature = ""
        self._last_activity_at = 0.0

    def start(self) -> bool:
        if not self.settings.conscious_workspace_enabled:
            return False
        if self._thread and self._thread.is_alive():
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="NovaConsciousWorkspace",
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

    def tick(self, *, trigger: str = "manual") -> ConsciousWorkspaceSnapshot | None:
        if not self.settings.conscious_workspace_enabled:
            return None
        events = self.bus.recent(limit=max(16, self.settings.conscious_workspace_max_events))
        snapshot = _build_snapshot(
            events=events,
            trigger=trigger,
            salience_threshold=self.settings.conscious_workspace_salience_threshold,
            max_focus=self.settings.conscious_workspace_max_focus,
        )
        with self._lock:
            self._last_snapshot = snapshot
        self.write_snapshot(snapshot)
        self._notify_activity(snapshot)
        return snapshot

    def latest_snapshot(self) -> ConsciousWorkspaceSnapshot | None:
        with self._lock:
            return self._last_snapshot

    def context_text(self) -> str:
        snapshot = self.latest_snapshot()
        if snapshot is None:
            return "ConsciousWorkspace: nog geen snapshot."
        return snapshot.context_text()

    def status_text(self) -> str:
        state = "aan" if self.settings.conscious_workspace_enabled else "uit"
        running = "ja" if self.is_running() else "nee"
        snapshot = self.latest_snapshot()
        selected = snapshot.selected_count if snapshot else 0
        inhibited = snapshot.inhibited_count if snapshot else 0
        return (
            f"workspace={state}, running={running}, selected={selected}, inhibited={inhibited}, "
            f"tick={self.settings.conscious_workspace_tick_seconds:g}s, "
            f"path={self.settings.conscious_workspace_state_path}"
        )

    def write_snapshot(self, snapshot: ConsciousWorkspaceSnapshot | None = None) -> str:
        selected = snapshot or self.latest_snapshot()
        if selected is None:
            selected = self.tick(trigger="write")
        if selected is None:
            return "ConsciousWorkspace staat uit."
        path = self.settings.conscious_workspace_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(selected.to_json() + "\n", encoding="utf-8")
        return f"ConsciousWorkspace-state geschreven: {path}"

    def _run_loop(self) -> None:
        self.tick(trigger="startup")
        delay = max(0.05, self.settings.conscious_workspace_tick_seconds)
        while not self._stop_event.wait(delay):
            self.tick(trigger="timer")

    def _notify_activity(self, snapshot: ConsciousWorkspaceSnapshot) -> None:
        callback = self.activity_callback
        if callback is None:
            return
        signature = ",".join(f"{item.source}/{item.kind}" for item in snapshot.focus_items[:4])
        now = time.monotonic()
        if now - self._last_activity_at < 4.0 and snapshot.mode not in {"protective_focus", "user_focus"}:
            return
        if signature == self._last_activity_signature and now - self._last_activity_at < 4.0:
            return
        self._last_activity_signature = signature
        self._last_activity_at = now
        try:
            callback(snapshot)
        except Exception:
            pass


def _build_snapshot(
    *,
    events: tuple[BusEvent, ...],
    trigger: str,
    salience_threshold: float,
    max_focus: int,
) -> ConsciousWorkspaceSnapshot:
    scored = [_focus_item(item.event) for item in events if item.event.enabled]
    threshold = max(0.0, min(1.0, float(salience_threshold)))
    selected = [item for item in scored if item.score >= threshold]
    inhibited = [item for item in scored if item.score < threshold]
    selected = _latest_unique(selected)
    selected = sorted(selected, key=lambda item: (-item.score, item.source, item.kind))[: max(1, max_focus)]
    inhibited = sorted(inhibited, key=lambda item: (-item.score, item.source, item.kind))[:8]
    focus = _focus_from_items(selected)
    mode = _mode_from_items(selected)
    bus_cursor = events[-1].cursor if events else 0
    summary = _summary(selected, inhibited)
    action_hint = _action_hint(selected)
    return ConsciousWorkspaceSnapshot(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        trigger=trigger,
        mode=mode,
        bus_cursor=bus_cursor,
        input_count=len(events),
        selected_count=len(selected),
        inhibited_count=max(0, len(scored) - len(selected)),
        focus=focus,
        focus_items=tuple(selected),
        inhibited_items=tuple(inhibited),
        summary=summary,
        action_hint=action_hint,
    )


def _focus_item(event: InputEvent) -> WorkspaceFocusItem:
    score = (event.salience * 0.72) + (event.confidence * 0.22)
    tags = set(event.tags)
    payload_text = _payload_summary(event)
    if tags & {"safety", "fall", "collision", "overcurrent", "overheat"}:
        score += 0.35
    if tags & {"request", "stop", "project", "code"}:
        score += 0.20
    if event.source in {"speech", "text"}:
        score += 0.18
    if event.source in {"vision", "hearing", "body", "sensor_array"}:
        score += 0.05
    if event.source == "hearing" and tags & {"speech_like", "recording"}:
        score += 0.18
    if event.source == "speech" and tags & {"request", "speech"}:
        score += 0.12
    if any(marker in payload_text.lower() for marker in ("face", "gezicht", "persoon", "person", "hand")):
        score += 0.12
    if any(marker in payload_text.lower() for marker in ("error", "fout", "unsafe", "critical", "safe_stop")):
        score += 0.25
    return WorkspaceFocusItem(
        source=event.source,
        kind=event.kind,
        score=round(max(0.0, min(1.0, score)), 3),
        confidence=event.confidence,
        salience=event.salience,
        summary=payload_text,
        tags=event.tags,
    )


def _latest_unique(items: list[WorkspaceFocusItem]) -> list[WorkspaceFocusItem]:
    latest: dict[tuple[str, str], WorkspaceFocusItem] = {}
    for item in items:
        latest[(item.source, item.kind)] = item
    return list(latest.values())


def _focus_from_items(items: list[WorkspaceFocusItem]) -> tuple[str, ...]:
    focus: list[str] = []
    for item in items:
        for value in (item.source, *item.tags):
            if value and value not in focus:
                focus.append(value)
            if len(focus) >= 8:
                return tuple(focus)
    return tuple(focus)


def _mode_from_items(items: list[WorkspaceFocusItem]) -> str:
    if not items:
        return "quiet_filter"
    if any("safety" in item.tags for item in items):
        return "protective_focus"
    if any(item.source in {"speech", "text"} and "request" in item.tags for item in items):
        return "user_focus"
    if any(item.source == "vision" for item in items):
        return "sensor_focus"
    return "active_filter"


def _summary(selected: list[WorkspaceFocusItem], inhibited: list[WorkspaceFocusItem]) -> str:
    if not selected:
        return "Filter houdt ruis buiten actieve aandacht."
    top = selected[0]
    return (
        f"Filter selecteert {top.source}/{top.kind} als hoofdinhoud "
        f"en remt {len(inhibited)} lage-prioriteit signalen."
    )


def _action_hint(selected: list[WorkspaceFocusItem]) -> str:
    if not selected:
        return "wachten"
    if any("safety" in item.tags or item.score >= 0.90 for item in selected):
        return "veiligheid eerst, geen ruwe hardware-actie"
    if any(item.source in {"speech", "text"} and "request" in item.tags for item in selected):
        return "antwoord voorbereiden"
    if any(item.source == "vision" for item in selected):
        return "visuele context vasthouden"
    if any(item.source == "hearing" for item in selected):
        return "spraak/audio blijven volgen"
    return "context warm houden"


def _payload_summary(event: InputEvent) -> str:
    payload = event.payload
    for key in ("text", "raw_text", "summary", "message", "reason"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return _short(value, 220)
    try:
        return _short(json.dumps(payload, ensure_ascii=False, sort_keys=True), 220)
    except TypeError:
        return _short(str(payload), 220)


def _short(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def build_conscious_workspace_core(settings: Settings, bus: PerceptionBus) -> ConsciousWorkspaceCore:
    return ConsciousWorkspaceCore(settings=settings, bus=bus)
