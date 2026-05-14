from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .body_runtime_core import BodyRuntimeSnapshot
from .config import Settings


@dataclass(frozen=True)
class ReflexOutput:
    created_at: str
    mode: str
    motion_allowed: bool
    motor_enable: bool
    max_speed_percent: int
    actions: tuple[str, ...]
    reason: str
    source_events: tuple[str, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


class ReflexCore:
    """Converts body runtime state into safe low-level intent.

    This layer does not move hardware. It writes a motor-safe intent that future
    mixers/drivers can consume below the behavior layer.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings

    def status_text(self) -> str:
        return (
            f"reflex_core=aan, output_path={self.settings.reflex_output_path}, "
            f"default_max_speed={self.settings.robot_max_speed_percent}%"
        )

    def evaluate(self, snapshot: BodyRuntimeSnapshot) -> ReflexOutput:
        critical = tuple(event for event in snapshot.safety_events if event.severity == "critical")
        watch = tuple(event for event in snapshot.safety_events if event.severity == "watch")
        source_events = tuple(event.key for event in snapshot.safety_events)

        if critical:
            return ReflexOutput(
                created_at=_now(),
                mode="safe_stop",
                motion_allowed=False,
                motor_enable=False,
                max_speed_percent=0,
                actions=(
                    "motor_disable",
                    "zero_motion_output",
                    "neutral_rest_state",
                    "require_human_check",
                ),
                reason=", ".join(event.key for event in critical),
                source_events=source_events,
            )

        if watch or snapshot.mode == "watch":
            return ReflexOutput(
                created_at=_now(),
                mode="limited",
                motion_allowed=True,
                motor_enable=True,
                max_speed_percent=min(15, self.settings.robot_max_speed_percent),
                actions=(
                    "speed_limit",
                    "avoid_nonessential_motion",
                    "prefer_rest_or_charge_path",
                ),
                reason=", ".join(event.key for event in watch) or "homeostasis_watch",
                source_events=source_events,
            )

        return ReflexOutput(
            created_at=_now(),
            mode="nominal",
            motion_allowed=True,
            motor_enable=True,
            max_speed_percent=self.settings.robot_max_speed_percent,
            actions=("normal_safety_limits",),
            reason="body_runtime_nominal",
            source_events=source_events,
        )

    def write_output(self, output: ReflexOutput) -> str:
        path = self.settings.reflex_output_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output.to_json() + "\n", encoding="utf-8")
        return f"Reflex output geschreven: {path}"


def build_reflex_core(settings: Settings) -> ReflexCore:
    return ReflexCore(settings=settings)


def reflex_output_text(output: ReflexOutput) -> str:
    return (
        f"mode={output.mode}, motion_allowed={str(output.motion_allowed).lower()}, "
        f"motor_enable={str(output.motor_enable).lower()}, "
        f"max_speed={output.max_speed_percent}%, reason={output.reason}"
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
