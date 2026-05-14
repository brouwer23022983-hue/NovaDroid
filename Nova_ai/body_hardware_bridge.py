from __future__ import annotations

import ctypes
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone

from .body_input_core import (
    BodyInputSample,
    RuntimeSignal,
    body_input_sample_text,
    nominal_body_signals,
    signals_from_json_data,
)
from .body_runtime_core import BodyRuntimeSnapshot
from .config import Settings
from .reflex_core import ReflexOutput


class BodyHardwareBridge:
    """Collects hardware measurements and writes Nova's body-input file.

    Drivers should stay below this layer. The output is always the same JSON
    body-input contract, so BodyRuntimeCore does not care where the data came from.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings

    def status_text(self) -> str:
        return (
            f"body_bridge=aan, driver={self.settings.body_bridge_driver}, "
            f"output={self.settings.body_input_state_path}, "
            f"serial_port={self.settings.body_bridge_serial_port or '-'}, "
            f"baud={self.settings.body_bridge_serial_baud}"
        )

    def read_sample(self) -> BodyInputSample:
        driver = self.settings.body_bridge_driver.strip().lower()
        if driver in {"serial", "serial_json", "uart"}:
            return _read_serial_json_sample(self.settings)
        if driver in {"windows_power", "pc_power", "battery"}:
            return _read_windows_power_sample()
        if driver in {"off", "none", "uit"}:
            return BodyInputSample(created_at=_now(), driver="off", signals=())
        return BodyInputSample(
            created_at=_now(),
            driver="simulated",
            signals=nominal_body_signals(),
        )

    def write_sample(self, sample: BodyInputSample | None = None) -> str:
        selected = sample or self.read_sample()
        path = self.settings.body_input_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "created_at": selected.created_at,
            "driver": selected.driver,
            "errors": list(selected.errors),
            "signals": [asdict(signal) for signal in selected.signals],
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return f"Body hardware sample geschreven: {path}"

    def protocol_text(self) -> str:
        return (
            "Serial JSON protocol: stuur 1 JSON object per regel, bijvoorbeeld "
            '{"battery_soc":62,"rail_current":1.2,"actuator_temp":42,'
            '"limit_switch":false,"collision_margin":45,"fall_risk":0.08,'
            '"leak_detected":false}'
        )

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"read", "sample", "tick"}:
            return body_input_sample_text(self.read_sample())
        if command in {"json", "snapshot"}:
            return self.read_sample().to_json()
        if command in {"write", "save", "opslaan"}:
            return self.write_sample()
        if command in {"protocol", "serial-protocol"}:
            return self.protocol_text()
        return "Onbekend body-bridge commando. Gebruik: status, read, json, write, protocol."


def build_body_hardware_bridge(settings: Settings) -> BodyHardwareBridge:
    return BodyHardwareBridge(settings=settings)


def bridge_pipeline_text(
    *,
    bridge: BodyHardwareBridge,
    snapshot: BodyRuntimeSnapshot,
    output: ReflexOutput,
) -> str:
    critical = sum(1 for event in snapshot.safety_events if event.severity == "critical")
    watch = sum(1 for event in snapshot.safety_events if event.severity == "watch")
    return (
        f"bridge={bridge.settings.body_bridge_driver}, "
        f"body={snapshot.mode}, homeostasis={snapshot.homeostasis_score:.2f}, "
        f"critical={critical}, watch={watch}, "
        f"reflex={output.mode}, motor_enable={str(output.motor_enable).lower()}"
    )


def _read_serial_json_sample(settings: Settings) -> BodyInputSample:
    port = settings.body_bridge_serial_port.strip()
    if not port:
        return _error_sample(
            "serial_json",
            "NOVA_BODY_BRIDGE_SERIAL_PORT ontbreekt, bijvoorbeeld COM5",
        )

    try:
        import serial  # type: ignore[import-not-found]
    except ImportError:
        return _error_sample(
            "serial_json",
            "pyserial ontbreekt. Run: .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt",
        )

    try:
        with serial.Serial(  # type: ignore[attr-defined]
            port=port,
            baudrate=settings.body_bridge_serial_baud,
            timeout=settings.body_bridge_timeout_seconds,
        ) as connection:
            deadline = time.monotonic() + settings.body_bridge_timeout_seconds
            while time.monotonic() < deadline:
                raw = connection.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    return sample_from_serial_json_line(line, source=f"serial:{port}")
    except Exception as exc:
        return _error_sample("serial_json", f"serial read fout op {port}: {exc}")

    return _error_sample("serial_json", f"geen JSON regel ontvangen op {port}")


def sample_from_serial_json_line(line: str, *, source: str = "serial") -> BodyInputSample:
    try:
        data = json.loads(line)
    except json.JSONDecodeError as exc:
        return _error_sample("serial_json", f"ongeldige JSON regel: {exc}")

    try:
        signals = signals_from_json_data(data, source=source)
    except (TypeError, ValueError) as exc:
        return _error_sample("serial_json", f"ongeldig body-signal formaat: {exc}")

    return BodyInputSample(
        created_at=_now(),
        driver="serial_json",
        signals=signals,
    )


def _read_windows_power_sample() -> BodyInputSample:
    class _SystemPowerStatus(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_byte),
            ("BatteryFlag", ctypes.c_byte),
            ("BatteryLifePercent", ctypes.c_byte),
            ("SystemStatusFlag", ctypes.c_byte),
            ("BatteryLifeTime", ctypes.c_ulong),
            ("BatteryFullLifeTime", ctypes.c_ulong),
        ]

    status = _SystemPowerStatus()
    try:
        ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))  # type: ignore[attr-defined]
    except Exception as exc:
        return _error_sample("windows_power", f"Windows power status niet beschikbaar: {exc}")

    if not ok or status.BatteryLifePercent == 255:
        return _error_sample("windows_power", "geen bruikbare Windows batterijmeting")

    return BodyInputSample(
        created_at=_now(),
        driver="windows_power",
        signals=(
            RuntimeSignal("battery_soc", int(status.BatteryLifePercent), "%", "windows_power"),
        ),
    )


def _error_sample(driver: str, message: str) -> BodyInputSample:
    return BodyInputSample(
        created_at=_now(),
        driver=driver,
        signals=(RuntimeSignal("body_input_error", True, "bool", driver),),
        errors=(message,),
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
