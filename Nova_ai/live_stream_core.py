from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings


_ALLOWED_INTENTS: dict[str, set[str]] = {
    "vision": {"focus_search", "track", "scan", "stabilize"},
    "hearing": {"listen_focus", "transcribe", "direction_focus"},
    "memory": {"trace", "consolidate", "recall"},
    "attention": {"focus", "release", "shift"},
    "body": {"pose_intent", "rest_state", "neutral"},
    "movement": {"pose_intent", "stop", "hold"},
    "speech": {"say", "prepare"},
    "safety": {"stop", "limit_motion", "safe_state"},
}
_MOTION_TARGETS = {"body", "movement"}
_MOTION_GATES = {"supervised_motion", "limited_motion"}


@dataclass(frozen=True)
class LiveSignal:
    id: str
    created_at: str
    source: str
    kind: str
    priority: float
    confidence: float
    payload: dict[str, Any]
    ttl_seconds: float
    tags: tuple[str, ...] = ()

    def is_expired(self, *, now: datetime | None = None) -> bool:
        if self.ttl_seconds <= 0:
            return False
        selected_now = now or datetime.now(timezone.utc)
        created = _parse_time(self.created_at)
        return (selected_now - created).total_seconds() > self.ttl_seconds

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary_text(self) -> str:
        tags = ",".join(self.tags) if self.tags else "none"
        return (
            f"signal {self.source}.{self.kind} p={self.priority:.2f} "
            f"c={self.confidence:.2f} tags={tags}"
        )


@dataclass(frozen=True)
class CoreIntent:
    id: str
    created_at: str
    target: str
    action: str
    priority: float
    confidence: float
    payload: dict[str, Any]
    requires_gate: bool
    gate: str
    status: str
    reason: str
    source_signal_id: str = ""
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary_text(self) -> str:
        reason = f" reason={self.reason}" if self.reason else ""
        return (
            f"intent {self.target}.{self.action} status={self.status} "
            f"gate={self.gate or 'none'} p={self.priority:.2f}{reason}"
        )


@dataclass(frozen=True)
class LiveStreamSnapshot:
    created_at: str
    mode: str
    signal_count: int
    intent_count: int
    active_focus: tuple[str, ...]
    recent_signals: tuple[LiveSignal, ...]
    recent_intents: tuple[CoreIntent, ...]
    notes: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        if self.mode == "disabled":
            return "LiveStreamBus: uitgeschakeld."
        focus = ",".join(self.active_focus) if self.active_focus else "basis"
        signal_rows = "; ".join(signal.summary_text() for signal in self.recent_signals[-4:])
        intent_rows = "; ".join(intent.summary_text() for intent in self.recent_intents[-4:])
        if not signal_rows:
            signal_rows = "geen recente signalen"
        if not intent_rows:
            intent_rows = "geen recente intents"
        return (
            f"LiveStreamBus mode={self.mode}, signals={self.signal_count}, "
            f"intents={self.intent_count}, focus={focus}. "
            f"Signals: {signal_rows}. Intents: {intent_rows}."
        )


class LiveStreamBus:
    """Continuous bidirectional state bus between sensor streams and safe core intents."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        state_path: Path | None = None,
        max_signals: int = 256,
        max_intents: int = 128,
        intent_threshold: float = 0.58,
    ) -> None:
        self.enabled = bool(enabled)
        self.state_path = state_path
        self.max_signals = max(1, int(max_signals))
        self.max_intents = max(1, int(max_intents))
        self.intent_threshold = _clamp(intent_threshold)
        self._signals: deque[LiveSignal] = deque(maxlen=self.max_signals)
        self._intents: deque[CoreIntent] = deque(maxlen=self.max_intents)
        self._cursor = 0
        self._lock = threading.RLock()

    def publish_signal(
        self,
        *,
        source: str,
        kind: str,
        payload: dict[str, Any] | None = None,
        priority: float = 0.1,
        confidence: float = 1.0,
        ttl_seconds: float = 30.0,
        tags: tuple[str, ...] = (),
    ) -> LiveSignal:
        signal = LiveSignal(
            id=self._next_id("sig"),
            created_at=_now(),
            source=_key(source, fallback="unknown"),
            kind=_key(kind, fallback="event"),
            priority=_clamp(priority),
            confidence=_clamp(confidence),
            payload=_safe_payload(payload or {}),
            ttl_seconds=max(0.0, float(ttl_seconds)),
            tags=_tags(tags),
        )
        if not self.enabled:
            return signal
        with self._lock:
            self._prune_locked()
            self._signals.append(signal)
        return signal

    def publish_intent(
        self,
        *,
        target: str,
        action: str,
        payload: dict[str, Any] | None = None,
        priority: float = 0.1,
        confidence: float = 1.0,
        requires_gate: bool = False,
        gate: str = "",
        source_signal_id: str = "",
        tags: tuple[str, ...] = (),
    ) -> CoreIntent:
        target_key = _key(target, fallback="unknown")
        action_key = _key(action, fallback="unknown")
        gate_key = _key(gate, fallback="")
        status, reason = self._validate_intent(
            target=target_key,
            action=action_key,
            requires_gate=bool(requires_gate),
            gate=gate_key,
        )
        intent = CoreIntent(
            id=self._next_id("intent"),
            created_at=_now(),
            target=target_key,
            action=action_key,
            priority=_clamp(priority),
            confidence=_clamp(confidence),
            payload=_safe_payload(payload or {}),
            requires_gate=bool(requires_gate),
            gate=gate_key,
            status=status,
            reason=reason,
            source_signal_id=str(source_signal_id or ""),
            tags=_tags(tags),
        )
        if not self.enabled:
            return intent
        with self._lock:
            self._prune_locked()
            self._intents.append(intent)
        return intent

    def snapshot(self, *, signal_limit: int = 12, intent_limit: int = 12) -> LiveStreamSnapshot:
        if not self.enabled:
            return LiveStreamSnapshot(
                created_at=_now(),
                mode="disabled",
                signal_count=0,
                intent_count=0,
                active_focus=(),
                recent_signals=(),
                recent_intents=(),
            )
        with self._lock:
            self._prune_locked()
            signals = tuple(self._signals)
            intents = tuple(self._intents)
        return LiveStreamSnapshot(
            created_at=_now(),
            mode="active",
            signal_count=len(signals),
            intent_count=len(intents),
            active_focus=_active_focus(signals, intents),
            recent_signals=signals[-max(0, int(signal_limit)) :],
            recent_intents=intents[-max(0, int(intent_limit)) :],
        )

    def context_text(self, *, signal_limit: int = 8, intent_limit: int = 8) -> str:
        return self.snapshot(signal_limit=signal_limit, intent_limit=intent_limit).context_text()

    def write_state(self, path: Path | None = None) -> str:
        target = path or self.state_path
        if target is None:
            return ""
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.snapshot().to_json() + "\n", encoding="utf-8")
        return f"LiveStream-state geschreven: {target}"

    def _validate_intent(
        self,
        *,
        target: str,
        action: str,
        requires_gate: bool,
        gate: str,
    ) -> tuple[str, str]:
        allowed_actions = _ALLOWED_INTENTS.get(target)
        if not allowed_actions or action not in allowed_actions:
            return "rejected", "onbekende intent target/action"
        if target == "safety":
            return "accepted", ""
        if target in _MOTION_TARGETS and action == "pose_intent":
            if requires_gate and gate not in _MOTION_GATES:
                return "blocked", "motion-gate ontbreekt of is te streng"
        return "accepted", ""

    def _next_id(self, prefix: str) -> str:
        with self._lock:
            self._cursor += 1
            return f"{prefix}_{self._cursor:08d}"

    def _prune_locked(self) -> None:
        now = datetime.now(timezone.utc)
        self._signals = deque(
            (signal for signal in self._signals if not signal.is_expired(now=now)),
            maxlen=self.max_signals,
        )


def build_live_stream_bus(settings: Settings) -> LiveStreamBus:
    return LiveStreamBus(
        enabled=settings.live_stream_enabled,
        state_path=settings.live_stream_state_path,
        max_signals=settings.live_stream_max_signals,
        max_intents=settings.live_stream_max_intents,
        intent_threshold=settings.live_stream_intent_threshold,
    )


def _active_focus(signals: tuple[LiveSignal, ...], intents: tuple[CoreIntent, ...]) -> tuple[str, ...]:
    focus: list[str] = []
    for signal in signals[-12:]:
        if signal.priority < 0.35:
            continue
        focus.extend(tag for tag in signal.tags if tag not in {"live", "stream", "perception"})
        if signal.source not in focus:
            focus.append(signal.source)
    for intent in intents[-8:]:
        if intent.status != "accepted":
            continue
        focus.append(intent.target)
    return tuple(dict.fromkeys(item for item in focus if item))[:8]


def _safe_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {str(key): _safe_value(value) for key, value in payload.items()}


def _safe_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe_value(item) for item in value]
    return str(value)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_time(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return datetime.now(timezone.utc)


def _clamp(value: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _key(value: str, *, fallback: str) -> str:
    cleaned = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return cleaned or fallback


def _tags(tags: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(_key(tag, fallback="") for tag in tags if _key(tag, fallback=""))
