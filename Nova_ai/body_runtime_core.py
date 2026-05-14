from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .config import Settings
from .human_function_core import HUMAN_FUNCTIONS, HumanFunctionPlan


@dataclass(frozen=True)
class RuntimeSignal:
    name: str
    value: float | str | bool
    unit: str
    source: str
    confidence: float = 1.0


@dataclass(frozen=True)
class SafetyEvent:
    key: str
    severity: str
    reason: str
    recommended_action: str


@dataclass(frozen=True)
class FunctionRuntimeState:
    key: str
    nova_core: str
    nova_module: str
    lifecycle: str
    runtime_status: str
    risk_level: float
    confidence: float
    sensors: tuple[str, ...]
    actuators: tuple[str, ...]
    outputs: tuple[str, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class BodyRuntimeSnapshot:
    created_at: str
    mode: str
    homeostasis_score: float
    states: tuple[FunctionRuntimeState, ...]
    safety_events: tuple[SafetyEvent, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


class BodyRuntimeCore:
    """Whole-body runtime scaffold for Nova's human-function replicas.

    This is a complete software contract for all mapped human functions. Real
    hardware drivers can feed RuntimeSignal values into this layer later.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.functions = HUMAN_FUNCTIONS

    def status_text(self) -> str:
        snapshot = self.evaluate([])
        critical = sum(1 for event in snapshot.safety_events if event.severity == "critical")
        watch = sum(1 for state in snapshot.states if state.runtime_status == "watch")
        return (
            f"body_runtime=aan, mode={snapshot.mode}, functions={len(snapshot.states)}, "
            f"homeostasis={snapshot.homeostasis_score:.2f}, watch={watch}, "
            f"critical_events={critical}, state_path={self.settings.body_runtime_state_path}"
        )

    def evaluate(self, signals: Iterable[RuntimeSignal]) -> BodyRuntimeSnapshot:
        signal_list = tuple(signals)
        safety_events = _safety_events_from_signals(signal_list)
        signal_risk = _risk_by_function(signal_list, safety_events)
        states = tuple(
            _state_from_function(function, signal_risk.get(function.key, 0.0))
            for function in self.functions
        )
        homeostasis_score = _homeostasis_score(states, safety_events)
        mode = _mode_from_events(safety_events, homeostasis_score)
        return BodyRuntimeSnapshot(
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            mode=mode,
            homeostasis_score=homeostasis_score,
            states=states,
            safety_events=tuple(safety_events),
        )

    def demo_snapshot(self) -> BodyRuntimeSnapshot:
        return self.evaluate(
            [
                RuntimeSignal("battery_soc", 62, "%", "simulated_bms"),
                RuntimeSignal("actuator_temp", 42, "C", "simulated_thermal"),
                RuntimeSignal("rail_current", 1.2, "A", "simulated_current"),
                RuntimeSignal("collision_margin", 45, "cm", "simulated_tof"),
                RuntimeSignal("fall_risk", 0.08, "ratio", "simulated_imu"),
            ]
        )

    def fault_demo_snapshot(self) -> BodyRuntimeSnapshot:
        return self.evaluate(
            [
                RuntimeSignal("battery_soc", 9, "%", "simulated_bms"),
                RuntimeSignal("actuator_temp", 82, "C", "simulated_thermal"),
                RuntimeSignal("rail_current", 8.5, "A", "simulated_current"),
                RuntimeSignal("limit_switch", True, "bool", "simulated_endstop"),
            ]
        )

    def write_snapshot(self, snapshot: BodyRuntimeSnapshot | None = None) -> str:
        selected = snapshot or self.demo_snapshot()
        path = self.settings.body_runtime_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(selected.to_json() + "\n", encoding="utf-8")
        return f"Body runtime-state geschreven: {path}"

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"demo", "tick"}:
            return _snapshot_text(self.demo_snapshot())
        if command in {"fault-demo", "fault", "veiligheid"}:
            return _snapshot_text(self.fault_demo_snapshot())
        if command in {"json", "snapshot"}:
            return self.demo_snapshot().to_json()
        if command in {"write", "save", "opslaan"}:
            return self.write_snapshot()
        if command.startswith("detail "):
            return self.detail_text(command.split(" ", 1)[1])
        return "Onbekend body-commando. Gebruik: status, demo, fault-demo, json, write, detail <functie>."

    def detail_text(self, key: str) -> str:
        wanted = key.strip().lower()
        snapshot = self.evaluate([])
        for state in snapshot.states:
            if state.key == wanted or state.nova_core.lower() == wanted:
                return "\n".join(
                    [
                        state.key,
                        f"core: {state.nova_core}",
                        f"module: {state.nova_module}",
                        f"lifecycle: {state.lifecycle}",
                        f"runtime_status: {state.runtime_status}",
                        f"risk_level: {state.risk_level:.2f}",
                        f"confidence: {state.confidence:.2f}",
                        "sensors:",
                        *[f"- {value}" for value in state.sensors],
                        "actuators:",
                        *[f"- {value}" for value in state.actuators],
                        "outputs:",
                        *[f"- {value}" for value in state.outputs],
                    ]
                )
        return "Onbekende body-functie. Gebruik bijvoorbeeld: pain_reflex, homeostasis, vision, motor."


def build_body_runtime_core(settings: Settings) -> BodyRuntimeCore:
    return BodyRuntimeCore(settings=settings)


def _state_from_function(function: HumanFunctionPlan, signal_risk: float) -> FunctionRuntimeState:
    base_risk = {
        "existing": 0.05,
        "partial": 0.18,
        "planned": 0.30,
    }.get(function.status, 0.35)
    confidence = {
        "existing": 0.82,
        "partial": 0.45,
        "planned": 0.18,
    }.get(function.status, 0.10)
    risk = _clamp(max(base_risk, signal_risk))
    runtime_status = "nominal"
    if function.status == "planned":
        runtime_status = "planned"
    if function.status == "partial":
        runtime_status = "partial"
    if risk >= 0.75:
        runtime_status = "critical"
    elif risk >= 0.45:
        runtime_status = "watch"

    return FunctionRuntimeState(
        key=function.key,
        nova_core=function.nova_core,
        nova_module=function.nova_module,
        lifecycle=function.status,
        runtime_status=runtime_status,
        risk_level=risk,
        confidence=confidence,
        sensors=function.sensor_replicas,
        actuators=function.actuator_replicas,
        outputs=function.data_outputs,
        notes=function.safety_notes,
    )


def _safety_events_from_signals(signals: Iterable[RuntimeSignal]) -> list[SafetyEvent]:
    values = {signal.name.lower(): signal.value for signal in signals}
    events: list[SafetyEvent] = []

    if _number(values.get("rail_current")) >= 7.0:
        events.append(
            SafetyEvent(
                "overcurrent",
                "critical",
                "rail_current boven veilige grens",
                "motor_disable + noodstop controleren",
            )
        )
    if _number(values.get("actuator_temp")) >= 75.0:
        events.append(
            SafetyEvent(
                "overheat",
                "critical",
                "actuator_temp boven veilige grens",
                "power_derating + koeling + beweging stoppen",
            )
        )
    if "battery_soc" in values and _number(values.get("battery_soc")) <= 12.0:
        events.append(
            SafetyEvent(
                "low_battery",
                "watch",
                "battery_soc laag",
                "charge_request + lage-energie mode",
            )
        )
    if _number(values.get("collision_margin")) and _number(values.get("collision_margin")) < 12.0:
        events.append(
            SafetyEvent(
                "collision_margin",
                "critical",
                "object te dichtbij bewegend deel",
                "motion_slowdown of stop",
            )
        )
    if _number(values.get("fall_risk")) >= 0.70:
        events.append(
            SafetyEvent(
                "fall_risk",
                "critical",
                "IMU/body state wijst op valrisico",
                "naar rest state en motoren veilig",
            )
        )
    if bool(values.get("limit_switch")):
        events.append(
            SafetyEvent(
                "endstop",
                "critical",
                "limit switch/eindstop geraakt",
                "motor_disable voor betrokken joint",
            )
        )
    if bool(values.get("leak_detected")):
        events.append(
            SafetyEvent(
                "leak",
                "critical",
                "vocht/lekkage bij elektronica",
                "power cut behalve veilige controller",
            )
        )
    if bool(values.get("body_input_error")):
        events.append(
            SafetyEvent(
                "body_input_error",
                "watch",
                "body input driver gaf geen betrouwbare meting",
                "input-driver controleren en alleen lage-risico beweging toestaan",
            )
        )
    return events


def _risk_by_function(
    signals: Iterable[RuntimeSignal],
    safety_events: Iterable[SafetyEvent],
) -> dict[str, float]:
    risks: dict[str, float] = {}
    for event in safety_events:
        risk = 0.9 if event.severity == "critical" else 0.55
        for key in _event_function_keys(event.key):
            risks[key] = max(risks.get(key, 0.0), risk)

    for signal in signals:
        name = signal.name.lower()
        if name in {"runtime_load", "cpu_load"} and _number(signal.value) >= 0.85:
            risks["homeostasis"] = max(risks.get("homeostasis", 0.0), 0.50)
            risks["sleep_maintenance"] = max(risks.get("sleep_maintenance", 0.0), 0.45)
        if name == "security_alert" and bool(signal.value):
            risks["immune_security"] = max(risks.get("immune_security", 0.0), 0.80)
    return risks


def _event_function_keys(event_key: str) -> tuple[str, ...]:
    mapping = {
        "overcurrent": ("pain_reflex", "power_metabolism", "circulation", "motor"),
        "overheat": ("pain_reflex", "thermoception", "homeostasis", "respiration_cooling"),
        "low_battery": ("power_metabolism", "homeostasis", "interoception"),
        "collision_margin": ("pain_reflex", "proximity", "motor"),
        "fall_risk": ("balance", "motor", "pain_reflex"),
        "endstop": ("pain_reflex", "proprioception", "motor"),
        "leak": ("skin_barrier", "immune_security", "power_metabolism"),
        "body_input_error": ("interoception", "homeostasis", "immune_security"),
    }
    return mapping.get(event_key, ("pain_reflex",))


def _homeostasis_score(
    states: Iterable[FunctionRuntimeState],
    events: Iterable[SafetyEvent],
) -> float:
    risk = max((state.risk_level for state in states), default=0.0)
    critical_count = sum(1 for event in events if event.severity == "critical")
    watch_count = sum(1 for event in events if event.severity == "watch")
    score = 1.0 - risk - (critical_count * 0.08) - (watch_count * 0.03)
    return _clamp(score)


def _mode_from_events(events: Iterable[SafetyEvent], homeostasis_score: float) -> str:
    severities = {event.severity for event in events}
    if "critical" in severities:
        return "safe_stop"
    if homeostasis_score < 0.55 or "watch" in severities:
        return "watch"
    return "nominal"


def _snapshot_text(snapshot: BodyRuntimeSnapshot) -> str:
    critical = [event for event in snapshot.safety_events if event.severity == "critical"]
    watch = [state for state in snapshot.states if state.runtime_status == "watch"]
    lines = [
        f"mode={snapshot.mode}, homeostasis={snapshot.homeostasis_score:.2f}, "
        f"states={len(snapshot.states)}, events={len(snapshot.safety_events)}"
    ]
    if critical:
        lines.append("critical:")
        lines.extend(f"- {event.key}: {event.reason} -> {event.recommended_action}" for event in critical)
    if watch:
        lines.append("watch:")
        lines.extend(f"- {state.key}: risk={state.risk_level:.2f}" for state in watch[:8])
    return "\n".join(lines)


def _number(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))
