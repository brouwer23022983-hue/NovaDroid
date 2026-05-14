from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from .body_runtime_core import RuntimeSignal
from .config import Settings
from .input_event_core import InputEvent, build_input_event


@dataclass(frozen=True)
class SensorNode:
    key: str
    zone: str
    sensor_type: str = "imu"
    axes: tuple[str, ...] = ("yaw", "pitch", "roll", "gyro_x", "gyro_y", "gyro_z")


@dataclass(frozen=True)
class SensorArraySnapshot:
    created_at: str
    enabled: bool
    driver: str
    nodes: tuple[SensorNode, ...]
    signals: tuple[RuntimeSignal, ...]
    notes: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        state = "enabled" if self.enabled else "disabled"
        return (
            f"sensor_array={state}, driver={self.driver}, nodes={len(self.nodes)}, "
            f"signals={len(self.signals)}"
        )

    def to_event(self) -> InputEvent:
        return build_input_event(
            source="sensor_array",
            kind="body_pose",
            payload={
                "driver": self.driver,
                "nodes": [node.key for node in self.nodes],
                "signals": [asdict(signal) for signal in self.signals],
                "notes": list(self.notes),
            },
            confidence=0.0 if not self.enabled else 0.65,
            salience=0.0,
            tags=("body", "imu"),
            enabled=self.enabled,
        )


class SensorArrayProcessor:
    """Future IMU/gyro array processor.

    Default is intentionally disabled because Nova has no physical sensor array yet.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.nodes = DEFAULT_SENSOR_NODES

    def capture(self) -> SensorArraySnapshot:
        enabled = self.settings.sensor_array_enabled
        driver = self.settings.sensor_array_driver.strip().lower()
        if not enabled or driver in {"", "off", "none", "uit"}:
            return SensorArraySnapshot(
                created_at=_now(),
                enabled=False,
                driver=driver or "off",
                nodes=self.nodes,
                signals=(),
                notes=("sensor-array staat uit; geen hardware aangesloten",),
            )
        if driver == "json":
            return self._capture_json()
        return SensorArraySnapshot(
            created_at=_now(),
            enabled=False,
            driver=driver,
            nodes=self.nodes,
            signals=(),
            notes=(f"onbekende sensor-array driver: {driver}",),
        )

    def status_text(self) -> str:
        snapshot = self.capture()
        return (
            f"{snapshot.context_text()}, state_path={self.settings.sensor_array_state_path}, "
            "hardware=not_required"
        )

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"read", "tick", "live"}:
            return self.capture().context_text()
        if command in {"json", "snapshot"}:
            return self.capture().to_json()
        if command in {"template", "write-template", "init"}:
            return self.write_template()
        return "Onbekend sensor-array commando. Gebruik: status, read, json, template."

    def write_template(self) -> str:
        path = self.settings.sensor_array_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "created_at": _now(),
            "note": "Template voor NOVA_SENSOR_ARRAY_DRIVER=json. Laat disabled zolang er geen hardware is.",
            "nodes": [
                {
                    "key": node.key,
                    "zone": node.zone,
                    "yaw": 0.0,
                    "pitch": 0.0,
                    "roll": 0.0,
                    "gyro_x": 0.0,
                    "gyro_y": 0.0,
                    "gyro_z": 0.0,
                    "confidence": 0.5,
                }
                for node in self.nodes
            ],
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return f"Sensor-array template geschreven: {path}"

    def _capture_json(self) -> SensorArraySnapshot:
        path = self.settings.sensor_array_state_path
        if not path.exists():
            return SensorArraySnapshot(
                created_at=_now(),
                enabled=False,
                driver="json",
                nodes=self.nodes,
                signals=(),
                notes=(f"sensor-array bestand ontbreekt: {path}",),
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            signals = _signals_from_json(data)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            return SensorArraySnapshot(
                created_at=_now(),
                enabled=False,
                driver="json",
                nodes=self.nodes,
                signals=(),
                notes=(f"sensor-array json ongeldig: {exc}",),
            )
        return SensorArraySnapshot(
            created_at=_now(),
            enabled=True,
            driver="json",
            nodes=self.nodes,
            signals=tuple(signals),
        )


def build_sensor_array_processor(settings: Settings) -> SensorArrayProcessor:
    return SensorArrayProcessor(settings=settings)


DEFAULT_SENSOR_NODES: tuple[SensorNode, ...] = (
    SensorNode("head_top", "head"),
    SensorNode("neck_upper", "neck"),
    SensorNode("neck_lower", "neck"),
    SensorNode("chest", "torso"),
    SensorNode("abdomen", "torso"),
    SensorNode("pelvis", "hip"),
    SensorNode("left_upper_arm", "left_arm"),
    SensorNode("left_forearm", "left_arm"),
    SensorNode("left_hand", "left_arm"),
    SensorNode("right_upper_arm", "right_arm"),
    SensorNode("right_forearm", "right_arm"),
    SensorNode("right_hand", "right_arm"),
    SensorNode("left_thigh", "left_leg"),
    SensorNode("left_shin", "left_leg"),
    SensorNode("left_foot", "left_leg"),
    SensorNode("right_thigh", "right_leg"),
    SensorNode("right_shin", "right_leg"),
    SensorNode("right_foot", "right_leg"),
)


def _signals_from_json(data: object) -> tuple[RuntimeSignal, ...]:
    if not isinstance(data, dict):
        raise TypeError("root moet een object zijn")
    raw_nodes = data.get("nodes")
    if not isinstance(raw_nodes, list):
        return ()

    known = {node.key for node in DEFAULT_SENSOR_NODES}
    signals: list[RuntimeSignal] = []
    for item in raw_nodes:
        if not isinstance(item, dict):
            raise TypeError("node moet een object zijn")
        key = str(item.get("key", "")).strip().lower()
        if key not in known:
            continue
        confidence = _confidence(item.get("confidence"))
        for axis in ("yaw", "pitch", "roll", "gyro_x", "gyro_y", "gyro_z"):
            value = item.get(axis)
            if isinstance(value, (int, float)):
                signals.append(
                    RuntimeSignal(
                        name=f"{key}_{axis}",
                        value=float(value),
                        unit="deg" if axis in {"yaw", "pitch", "roll"} else "deg_s",
                        source="sensor_array_json",
                        confidence=confidence,
                    )
                )
    return tuple(signals)


def _confidence(value: object) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 1.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
