from __future__ import annotations

import json
import shlex
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .config import Settings
from .reflex_core import ReflexOutput


@dataclass(frozen=True)
class VirtualMuscleIntent:
    control: str
    activation: float
    source: str = "manual"


@dataclass(frozen=True)
class ControlWeight:
    control: str
    weight_percent: float


@dataclass(frozen=True)
class ActuatorMapEntry:
    actuator: str
    zone: str
    driver_channel: str
    weights: tuple[ControlWeight, ...]
    min_percent: float = -100.0
    max_percent: float = 100.0
    neutral_percent: float = 0.0
    safety_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActuatorTarget:
    actuator: str
    zone: str
    driver_channel: str
    target_percent: float
    command_percent: float
    enabled: bool
    reason: str
    source_controls: tuple[str, ...]


@dataclass(frozen=True)
class MotionMixerPlan:
    created_at: str
    mode: str
    reflex_mode: str
    max_command_percent: int
    intents: tuple[VirtualMuscleIntent, ...]
    targets: tuple[ActuatorTarget, ...]
    notes: tuple[str, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        active = [target for target in self.targets if abs(target.command_percent) > 0.01]
        enabled = sum(1 for target in self.targets if target.enabled)
        return (
            f"motion_mixer={self.mode}, reflex={self.reflex_mode}, "
            f"intents={len(self.intents)}, targets={len(self.targets)}, "
            f"enabled={enabled}, active={len(active)}, max_command={self.max_command_percent}%"
        )


class MotionMixerCore:
    """Maps virtual muscles to safe actuator targets.

    This is still above real drivers. It produces a deterministic actuator-target
    contract that hardware drivers may consume only after the reflex gate allows it.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        actuator_map: tuple[ActuatorMapEntry, ...] | None = None,
    ) -> None:
        self.settings = settings
        self.actuator_map = actuator_map or DEFAULT_ACTUATOR_MAP

    def status_text(self) -> str:
        controls = sorted({weight.control for entry in self.actuator_map for weight in entry.weights})
        return (
            f"motion_mixer=aan, actuators={len(self.actuator_map)}, "
            f"virtual_controls={len(controls)}, output_path={self.settings.motion_output_path}"
        )

    def map_text(self) -> str:
        lines = [self.status_text(), "Actuator map:"]
        for entry in self.actuator_map:
            controls = ", ".join(f"{item.control}:{item.weight_percent:g}" for item in entry.weights)
            lines.append(
                f"- {entry.actuator}: zone={entry.zone}, channel={entry.driver_channel}, "
                f"limits={entry.min_percent:g}..{entry.max_percent:g}, controls={controls}"
            )
        return "\n".join(lines)

    def mix(
        self,
        intents: Iterable[VirtualMuscleIntent],
        reflex_output: ReflexOutput,
    ) -> MotionMixerPlan:
        normalized = tuple(_normalize_intents(intents))
        intent_values = _intent_values(normalized)
        safety_limit = max(0, min(100, int(reflex_output.max_speed_percent)))
        enabled = bool(reflex_output.motion_allowed and reflex_output.motor_enable and safety_limit > 0)
        targets: list[ActuatorTarget] = []

        for entry in self.actuator_map:
            controls = tuple(weight.control for weight in entry.weights)
            raw_target = sum(intent_values.get(weight.control, 0.0) * weight.weight_percent for weight in entry.weights)
            target_percent = _clamp(raw_target, entry.min_percent, entry.max_percent)
            active_controls = tuple(control for control in controls if abs(intent_values.get(control, 0.0)) > 0.001)

            if not enabled:
                command_percent = entry.neutral_percent
                reason = "reflex_safe_stop_neutral"
            else:
                command_percent = _clamp(target_percent, -safety_limit, safety_limit)
                reason = "reflex_limited" if abs(command_percent - target_percent) > 0.001 else "mapped"

            targets.append(
                ActuatorTarget(
                    actuator=entry.actuator,
                    zone=entry.zone,
                    driver_channel=entry.driver_channel,
                    target_percent=round(target_percent, 3),
                    command_percent=round(command_percent, 3),
                    enabled=enabled,
                    reason=reason,
                    source_controls=active_controls,
                )
            )

        unknown_controls = tuple(sorted(control for control in intent_values if control not in _known_controls(self.actuator_map)))
        notes = _plan_notes(reflex_output=reflex_output, unknown_controls=unknown_controls)
        return MotionMixerPlan(
            created_at=_now(),
            mode="blocked" if not enabled else reflex_output.mode,
            reflex_mode=reflex_output.mode,
            max_command_percent=safety_limit,
            intents=normalized,
            targets=tuple(targets),
            notes=notes,
        )

    def demo_intents(self) -> tuple[VirtualMuscleIntent, ...]:
        return (
            VirtualMuscleIntent("jaw_open", 0.35, "demo"),
            VirtualMuscleIntent("lip_wide", 0.20, "demo"),
            VirtualMuscleIntent("smile_left", 0.22, "demo"),
            VirtualMuscleIntent("smile_right", 0.22, "demo"),
            VirtualMuscleIntent("head_yaw", 0.18, "demo"),
            VirtualMuscleIntent("neck_tone", 0.12, "demo"),
        )

    def write_plan(self, plan: MotionMixerPlan) -> str:
        path = self.settings.motion_output_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(plan.to_json() + "\n", encoding="utf-8")
        return f"Motion mixer output geschreven: {path}"


def build_motion_mixer_core(settings: Settings) -> MotionMixerCore:
    return MotionMixerCore(settings=settings)


def parse_virtual_muscle_intents(text: str, *, source: str = "cli") -> tuple[VirtualMuscleIntent, ...]:
    cleaned = text.replace(",", " ").strip()
    if not cleaned:
        return ()

    intents: list[VirtualMuscleIntent] = []
    for token in shlex.split(cleaned):
        if "=" in token:
            name, value = token.split("=", 1)
        elif ":" in token:
            name, value = token.split(":", 1)
        else:
            continue
        name = _normalize_control(name)
        if not name:
            continue
        try:
            activation = float(value)
        except ValueError:
            continue
        intents.append(VirtualMuscleIntent(name, activation, source))
    return tuple(intents)


def motion_plan_text(plan: MotionMixerPlan) -> str:
    lines = [plan.context_text()]
    active = [target for target in plan.targets if abs(target.command_percent) > 0.01]
    for target in active[:8]:
        controls = ",".join(target.source_controls) or "-"
        lines.append(
            f"- {target.actuator}: command={target.command_percent:g}%, "
            f"target={target.target_percent:g}%, controls={controls}, reason={target.reason}"
        )
    if plan.notes:
        lines.extend(f"note={note}" for note in plan.notes)
    return "\n".join(lines)


DEFAULT_ACTUATOR_MAP: tuple[ActuatorMapEntry, ...] = (
    ActuatorMapEntry(
        actuator="face_jaw_tendon",
        zone="head_face",
        driver_channel="face_bus:jaw",
        weights=(ControlWeight("jaw_open", 70), ControlWeight("lip_press", -12)),
        min_percent=-10,
        max_percent=80,
        safety_notes=("mechanical jaw stop required", "no hard coupling to head_pitch"),
    ),
    ActuatorMapEntry(
        actuator="mouth_corner_left_tendon",
        zone="head_face",
        driver_channel="face_bus:mouth_l",
        weights=(
            ControlWeight("smile_left", 48),
            ControlWeight("lip_wide", 22),
            ControlWeight("lip_round", -16),
        ),
        min_percent=-45,
        max_percent=75,
    ),
    ActuatorMapEntry(
        actuator="mouth_corner_right_tendon",
        zone="head_face",
        driver_channel="face_bus:mouth_r",
        weights=(
            ControlWeight("smile_right", 48),
            ControlWeight("lip_wide", 22),
            ControlWeight("lip_round", -16),
        ),
        min_percent=-45,
        max_percent=75,
    ),
    ActuatorMapEntry(
        actuator="upper_lip_shape_tendon",
        zone="head_face",
        driver_channel="face_bus:upper_lip",
        weights=(
            ControlWeight("lip_round", 46),
            ControlWeight("lip_press", 24),
            ControlWeight("lip_wide", -14),
        ),
        min_percent=-35,
        max_percent=70,
    ),
    ActuatorMapEntry(
        actuator="eyelid_pair_tendon",
        zone="head_face",
        driver_channel="face_bus:eyelids",
        weights=(ControlWeight("blink", 72), ControlWeight("eyelid_soft", 28)),
        min_percent=0,
        max_percent=90,
        safety_notes=("low-force eyelid mechanics only",),
    ),
    ActuatorMapEntry(
        actuator="brow_left_tendon",
        zone="head_face",
        driver_channel="face_bus:brow_l",
        weights=(ControlWeight("brow_left", 44), ControlWeight("cheek_raise_left", -10)),
        min_percent=-35,
        max_percent=60,
    ),
    ActuatorMapEntry(
        actuator="brow_right_tendon",
        zone="head_face",
        driver_channel="face_bus:brow_r",
        weights=(ControlWeight("brow_right", 44), ControlWeight("cheek_raise_right", -10)),
        min_percent=-35,
        max_percent=60,
    ),
    ActuatorMapEntry(
        actuator="neck_yaw_tendon_pair",
        zone="neck",
        driver_channel="neck_bus:yaw",
        weights=(ControlWeight("head_yaw", 60), ControlWeight("neck_tone", 8)),
        min_percent=-60,
        max_percent=60,
        safety_notes=("remote tendon preferred", "mechanical stops required"),
    ),
    ActuatorMapEntry(
        actuator="neck_pitch_tendon_pair",
        zone="neck",
        driver_channel="neck_bus:pitch",
        weights=(ControlWeight("head_pitch", 56), ControlWeight("neck_tone", 10)),
        min_percent=-55,
        max_percent=55,
        safety_notes=("keep jaw_open logically separate from head_pitch",),
    ),
    ActuatorMapEntry(
        actuator="neck_roll_tendon_pair",
        zone="neck",
        driver_channel="neck_bus:roll",
        weights=(ControlWeight("head_roll", 50), ControlWeight("neck_tone", 8)),
        min_percent=-50,
        max_percent=50,
    ),
    ActuatorMapEntry(
        actuator="upper_spine_tendon_zone",
        zone="spine_core",
        driver_channel="spine_bus:upper",
        weights=(ControlWeight("upper_spine_tone", 36), ControlWeight("posture_hold", 24), ControlWeight("rest_pose", -20)),
        min_percent=-40,
        max_percent=50,
        safety_notes=("software limits plus mechanical stops",),
    ),
    ActuatorMapEntry(
        actuator="lower_spine_tendon_zone",
        zone="spine_core",
        driver_channel="spine_bus:lower",
        weights=(ControlWeight("lower_spine_tone", 34), ControlWeight("posture_hold", 22), ControlWeight("rest_pose", -18)),
        min_percent=-40,
        max_percent=50,
        safety_notes=("support rig required before powered body motion",),
    ),
)


def _normalize_intents(intents: Iterable[VirtualMuscleIntent]) -> Iterable[VirtualMuscleIntent]:
    for intent in intents:
        control = _normalize_control(intent.control)
        if not control:
            continue
        yield VirtualMuscleIntent(
            control=control,
            activation=_clamp(float(intent.activation), -1.0, 1.0),
            source=intent.source or "manual",
        )


def _intent_values(intents: Iterable[VirtualMuscleIntent]) -> dict[str, float]:
    values: dict[str, float] = {}
    for intent in intents:
        values[intent.control] = _clamp(values.get(intent.control, 0.0) + intent.activation, -1.0, 1.0)
    return values


def _known_controls(actuator_map: Iterable[ActuatorMapEntry]) -> set[str]:
    return {weight.control for entry in actuator_map for weight in entry.weights}


def _plan_notes(*, reflex_output: ReflexOutput, unknown_controls: tuple[str, ...]) -> tuple[str, ...]:
    notes: list[str] = []
    if not reflex_output.motion_allowed or not reflex_output.motor_enable:
        notes.append("reflex gate blocked motion; all actuator commands returned to neutral")
    elif reflex_output.mode == "limited":
        notes.append("reflex gate limited command output")
    if unknown_controls:
        notes.append(f"unknown virtual controls ignored: {', '.join(unknown_controls)}")
    return tuple(notes)


def _normalize_control(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
