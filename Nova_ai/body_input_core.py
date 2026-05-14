from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .body_runtime_core import RuntimeSignal
from .config import Settings


@dataclass(frozen=True)
class BodyInputSample:
    created_at: str
    driver: str
    signals: tuple[RuntimeSignal, ...]
    errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


class BodyInputDriver(Protocol):
    name: str

    def read(self) -> BodyInputSample:
        ...


class SimulatedBodyInputDriver:
    name = "simulated"

    def read(self) -> BodyInputSample:
        return BodyInputSample(
            created_at=_now(),
            driver=self.name,
            signals=nominal_body_signals(),
        )


class JsonBodyInputDriver:
    name = "json"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def read(self) -> BodyInputSample:
        if not self.path.exists():
            return _error_sample(self.name, f"body input bestand ontbreekt: {self.path}")

        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return _error_sample(self.name, f"body input kon niet gelezen worden: {exc}")

        try:
            signals = _signals_from_json(data, source=f"json:{self.path}")
        except (TypeError, ValueError) as exc:
            return _error_sample(self.name, f"body input formaat ongeldig: {exc}")

        return BodyInputSample(
            created_at=_now(),
            driver=self.name,
            signals=signals,
        )


class OffBodyInputDriver:
    name = "off"

    def read(self) -> BodyInputSample:
        return BodyInputSample(created_at=_now(), driver=self.name, signals=())


class BodyInputCore:
    """Hardware-ready input layer for body/runtime measurements.

    Real sensor drivers should produce RuntimeSignal values here. The body runtime
    stays independent from the concrete BMS, current, thermal, IMU, ToF or endstop
    hardware.
    """

    def __init__(self, *, settings: Settings, driver: BodyInputDriver) -> None:
        self.settings = settings
        self.driver = driver

    def read_sample(self) -> BodyInputSample:
        return self.driver.read()

    def status_text(self) -> str:
        sample = self.read_sample()
        state = "ok" if sample.ok else "error"
        return (
            f"body_input=aan, driver={self.driver.name}, state={state}, "
            f"signals={len(sample.signals)}, input_path={self.settings.body_input_state_path}"
        )

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"read", "tick"}:
            return body_input_sample_text(self.read_sample())
        if command in {"json", "snapshot"}:
            return self.read_sample().to_json()
        if command in {"template", "write-template", "init"}:
            return self.write_template(fault=False)
        if command in {"fault-template", "fault"}:
            return self.write_template(fault=True)
        return "Onbekend body-input commando. Gebruik: status, read, json, template, fault-template."

    def write_template(self, *, fault: bool = False) -> str:
        path = self.settings.body_input_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        signals = fault_body_signals() if fault else nominal_body_signals()
        data = {
            "created_at": _now(),
            "note": "Testbestand voor NOVA_BODY_INPUT_DRIVER=json.",
            "signals": [asdict(signal) for signal in signals],
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        kind = "fault-template" if fault else "template"
        return f"Body input {kind} geschreven: {path}"


def build_body_input_core(settings: Settings) -> BodyInputCore:
    driver_name = settings.body_input_driver.strip().lower()
    if driver_name == "json":
        driver: BodyInputDriver = JsonBodyInputDriver(settings.body_input_state_path)
    elif driver_name in {"off", "none", "uit"}:
        driver = OffBodyInputDriver()
    else:
        driver = SimulatedBodyInputDriver()
    return BodyInputCore(settings=settings, driver=driver)


def _signals_from_json(data: object, *, source: str) -> tuple[RuntimeSignal, ...]:
    if not isinstance(data, dict):
        raise TypeError("root moet een object zijn")

    raw_signals = data.get("signals")
    if isinstance(raw_signals, list):
        return tuple(_signal_from_item(item, source=source) for item in raw_signals)

    ignored = {"created_at", "note", "driver", "source"}
    signals: list[RuntimeSignal] = []
    for name, value in data.items():
        if name in ignored:
            continue
        if isinstance(value, (str, int, float, bool)):
            signals.append(RuntimeSignal(str(name), value, _unit_for(str(name)), source))
    return tuple(signals)


def signals_from_json_data(data: object, *, source: str) -> tuple[RuntimeSignal, ...]:
    return _signals_from_json(data, source=source)


def _signal_from_item(item: object, *, source: str) -> RuntimeSignal:
    if not isinstance(item, dict):
        raise TypeError("signals items moeten objecten zijn")
    name = str(item.get("name", "")).strip()
    if not name:
        raise ValueError("signal mist name")
    value = item.get("value")
    if not isinstance(value, (str, int, float, bool)):
        raise ValueError(f"signal {name} heeft ongeldige value")
    return RuntimeSignal(
        name=name,
        value=value,
        unit=str(item.get("unit") or _unit_for(name)),
        source=str(item.get("source") or source),
        confidence=_confidence(item.get("confidence")),
    )


def _error_sample(driver: str, message: str) -> BodyInputSample:
    return BodyInputSample(
        created_at=_now(),
        driver=driver,
        signals=(RuntimeSignal("body_input_error", True, "bool", driver, confidence=1.0),),
        errors=(message,),
    )


def body_input_sample_text(sample: BodyInputSample) -> str:
    parts = [
        f"driver={sample.driver}",
        f"signals={len(sample.signals)}",
        "state=ok" if sample.ok else "state=error",
    ]
    if sample.errors:
        parts.extend(f"error={error}" for error in sample.errors)
    for signal in sample.signals[:8]:
        parts.append(f"{signal.name}={signal.value}{signal.unit}")
    return ", ".join(parts)


def nominal_body_signals() -> tuple[RuntimeSignal, ...]:
    return (
        RuntimeSignal("battery_soc", 62, "%", "simulated_bms"),
        RuntimeSignal("actuator_temp", 42, "C", "simulated_thermal"),
        RuntimeSignal("surface_temp", 22, "C", "simulated_skin"),
        RuntimeSignal("rail_current", 1.2, "A", "simulated_current"),
        RuntimeSignal("collision_margin", 45, "cm", "simulated_tof"),
        RuntimeSignal("fall_risk", 0.08, "ratio", "simulated_imu"),
        RuntimeSignal("limit_switch", False, "bool", "simulated_endstop"),
        RuntimeSignal("touch_contact", False, "bool", "simulated_skin"),
        RuntimeSignal("pressure_level", 0.0, "ratio", "simulated_skin"),
        RuntimeSignal("leak_detected", False, "bool", "simulated_skin"),
        RuntimeSignal("voc_index", 40, "index", "simulated_air"),
        RuntimeSignal("co2_ppm", 550, "ppm", "simulated_air"),
        RuntimeSignal("humidity", 48, "%", "simulated_air"),
        RuntimeSignal("fluid_detected", False, "bool", "simulated_fluid"),
    )


def fault_body_signals() -> tuple[RuntimeSignal, ...]:
    return (
        RuntimeSignal("battery_soc", 9, "%", "simulated_bms"),
        RuntimeSignal("actuator_temp", 82, "C", "simulated_thermal"),
        RuntimeSignal("surface_temp", 48, "C", "simulated_skin"),
        RuntimeSignal("rail_current", 8.5, "A", "simulated_current"),
        RuntimeSignal("collision_margin", 8, "cm", "simulated_tof"),
        RuntimeSignal("fall_risk", 0.80, "ratio", "simulated_imu"),
        RuntimeSignal("limit_switch", True, "bool", "simulated_endstop"),
        RuntimeSignal("touch_contact", True, "bool", "simulated_skin"),
        RuntimeSignal("pressure_level", 0.82, "ratio", "simulated_skin"),
        RuntimeSignal("leak_detected", True, "bool", "simulated_skin"),
        RuntimeSignal("voc_index", 160, "index", "simulated_air"),
        RuntimeSignal("co2_ppm", 1350, "ppm", "simulated_air"),
        RuntimeSignal("humidity", 82, "%", "simulated_air"),
        RuntimeSignal("fluid_detected", True, "bool", "simulated_fluid"),
    )


def _unit_for(name: str) -> str:
    units = {
        "battery_soc": "%",
        "actuator_temp": "C",
        "surface_temp": "C",
        "rail_current": "A",
        "collision_margin": "cm",
        "fall_risk": "ratio",
        "limit_switch": "bool",
        "touch_contact": "bool",
        "pressure_level": "ratio",
        "leak_detected": "bool",
        "voc_index": "index",
        "co2_ppm": "ppm",
        "humidity": "%",
        "fluid_detected": "bool",
        "conductivity_us": "uS",
        "ph": "pH",
        "runtime_load": "ratio",
        "cpu_load": "ratio",
        "security_alert": "bool",
        "body_input_error": "bool",
    }
    return units.get(name.lower(), "value")


def _confidence(value: object) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 1.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
