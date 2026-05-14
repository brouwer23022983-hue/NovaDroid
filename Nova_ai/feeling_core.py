from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Iterable

from .body_profile_core import BodyProfileSnapshot, build_body_profile_core
from .body_runtime_core import RuntimeSignal
from .config import Settings


@dataclass(frozen=True)
class FeelingPatchState:
    key: str
    zone: str
    contact: bool
    pressure: float
    surface_temp_c: float
    confidence: float
    nerve_paths: tuple[str, ...]
    status: str


@dataclass(frozen=True)
class FeelingSnapshot:
    created_at: str
    mode: str
    comfort: float
    discomfort: float
    contact_interest: float
    self_boundary: str
    patches: tuple[FeelingPatchState, ...]
    selected_posture: str
    notes: tuple[str, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        active = [patch for patch in self.patches if patch.contact or patch.pressure > 0.05]
        active_text = ",".join(f"{patch.key}:{patch.status}" for patch in active[:5]) or "geen contact"
        return (
            f"FeelingCore mode={self.mode}, comfort={self.comfort:.2f}, "
            f"discomfort={self.discomfort:.2f}, contact_interest={self.contact_interest:.2f}, "
            f"self_boundary={self.self_boundary}, posture={self.selected_posture}, patches={active_text}."
        )


class FeelingCore:
    """Local feeling layer for body touch, comfort and boundary state.

    It turns coarse sensor values into internal feeling context. It does not
    create sexual behavior and it never drives actuators directly.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.body_profile = build_body_profile_core(settings)

    def process(
        self,
        signals: Iterable[RuntimeSignal],
        *,
        body_profile: BodyProfileSnapshot | None = None,
    ) -> FeelingSnapshot:
        values = _values(signals)
        profile = body_profile or self.body_profile.snapshot()
        patches = tuple(_patch_state(patch, values) for patch in profile.sensitive_tactile_patches)

        generic_contact = _boolish(values.get("touch_contact")) or any(patch.contact for patch in patches)
        pressure = max(
            _number(values.get("pressure_level")),
            *(patch.pressure for patch in patches),
            0.0,
        )
        surface_temp = max(
            _number(values.get("surface_temp"), -1.0),
            *(patch.surface_temp_c for patch in patches if patch.surface_temp_c >= 0.0),
            -1.0,
        )
        leak = _boolish(values.get("leak_detected")) or _boolish(values.get("fluid_detected"))
        overheat = _number(values.get("actuator_temp")) >= 75.0 or surface_temp >= 48.0
        limit = _boolish(values.get("limit_switch"))
        fall_risk = _number(values.get("fall_risk"))

        discomfort = _clamp(
            max(
                pressure if pressure >= 0.70 else pressure * 0.35,
                0.82 if leak else 0.0,
                0.88 if overheat else 0.0,
                0.90 if limit else 0.0,
                fall_risk if fall_risk >= 0.45 else 0.0,
            )
        )
        gentle_contact = generic_contact and 0.05 <= pressure <= 0.45 and not leak and not overheat
        temp_comfort = 0.12 if 26.0 <= surface_temp <= 38.0 else 0.0
        comfort = _clamp(0.34 + (0.28 if gentle_contact else 0.0) + temp_comfort - discomfort * 0.45)
        contact_interest = _clamp((0.40 if generic_contact else 0.0) + min(pressure, 0.45) * 0.65 - discomfort * 0.40)
        self_boundary = _self_boundary(discomfort=discomfort, contact_interest=contact_interest)
        mode = _mode(generic_contact=generic_contact, discomfort=discomfort, contact_interest=contact_interest)
        selected_posture = _posture(mode=mode, self_boundary=self_boundary)

        notes = (
            "FeelingCore is input/context only; no direct actuator output.",
            "Sensitive patch values are coarse contact/pressure/temp, not raw intimate logs.",
            "Model may use this as feeling context; hardware safety still blocks unsafe motion.",
        )
        return FeelingSnapshot(
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            mode=mode,
            comfort=comfort,
            discomfort=discomfort,
            contact_interest=contact_interest,
            self_boundary=self_boundary,
            patches=patches,
            selected_posture=selected_posture,
            notes=notes,
        )

    def status_text(self) -> str:
        snapshot = self.process(())
        return f"{snapshot.context_text()} state_path={self.settings.feeling_state_path}"

    def write_snapshot(self, snapshot: FeelingSnapshot | None = None) -> str:
        selected = snapshot or self.process(())
        path = self.settings.feeling_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(selected.to_json() + "\n", encoding="utf-8")
        return f"Feeling-state geschreven: {path}"

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"read", "tick", "live"}:
            return self.process(()).context_text()
        if command in {"json", "snapshot"}:
            return self.process(()).to_json()
        if command in {"write", "save", "opslaan"}:
            return self.write_snapshot()
        return "Onbekend feeling commando. Gebruik: status, read, json, write."


def build_feeling_core(settings: Settings) -> FeelingCore:
    return FeelingCore(settings=settings)


def _patch_state(patch: object, values: dict[str, object]) -> FeelingPatchState:
    key = str(getattr(patch, "key", "") or "")
    signals = tuple(str(item) for item in getattr(patch, "signal_names", ()) or ())
    contact_name = next((name for name in signals if name.endswith("_contact") or "touch_contact" in name), "")
    pressure_name = next((name for name in signals if "pressure" in name), "")
    temp_name = next((name for name in signals if "temp" in name), "")
    contact = _boolish(values.get(contact_name))
    pressure = _clamp(_number(values.get(pressure_name)))
    surface_temp = _number(values.get(temp_name), -1.0)
    status = "active" if contact or pressure > 0.05 else "quiet"
    if pressure >= 0.70 or surface_temp >= 48.0:
        status = "watch"
    return FeelingPatchState(
        key=key,
        zone=str(getattr(patch, "protected_zone", "") or ""),
        contact=contact,
        pressure=pressure,
        surface_temp_c=surface_temp,
        confidence=0.74 if contact or pressure > 0.0 or surface_temp >= 0.0 else 0.20,
        nerve_paths=tuple(str(item) for item in getattr(patch, "nerve_paths", ()) or ()),
        status=status,
    )


def _values(signals: Iterable[RuntimeSignal]) -> dict[str, object]:
    return {signal.name.lower(): signal.value for signal in signals}


def _self_boundary(*, discomfort: float, contact_interest: float) -> str:
    if discomfort >= 0.75:
        return "closed"
    if discomfort >= 0.40:
        return "guarded"
    if contact_interest >= 0.35:
        return "receptive"
    return "neutral"


def _mode(*, generic_contact: bool, discomfort: float, contact_interest: float) -> str:
    if discomfort >= 0.75:
        return "overload"
    if discomfort >= 0.40:
        return "guarded"
    if generic_contact or contact_interest >= 0.35:
        return "felt_contact"
    return "quiet"


def _posture(*, mode: str, self_boundary: str) -> str:
    if self_boundary == "closed":
        return "withdraw_or_stop"
    if self_boundary == "guarded":
        return "slow_down_and_check"
    if mode == "felt_contact":
        return "notice_and_choose"
    return "available"


def _number(value: object, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _boolish(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "ja", "on", "aan", "detected"}
    return False


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
