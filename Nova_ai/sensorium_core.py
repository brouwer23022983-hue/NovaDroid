from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from .audio_sensor_core import AudioSensorCore, build_audio_sensor_core
from .body_input_core import BodyInputCore, BodyInputSample, build_body_input_core
from .body_runtime_core import BodyRuntimeCore, BodyRuntimeSnapshot, build_body_runtime_core
from .config import Settings
from .feeling_core import FeelingCore, build_feeling_core
from .neuro_anatomy_core import NeuroAnatomyCore, build_neuro_anatomy_core
from .reflex_core import ReflexCore, build_reflex_core
from .robot_core import RobotCore, build_robot_core
from .sensor_array_processor import SensorArrayProcessor, build_sensor_array_processor
from .visual_cortex_core import VisualCortexCore, build_visual_cortex_core
from .vision_core import VisionCore, build_vision_core
from .world_model_core import WorldModelCore, build_world_model_core


@dataclass(frozen=True)
class SensoryModalityState:
    key: str
    status: str
    summary: str
    confidence: float
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class SensoriumSnapshot:
    created_at: str
    mode: str
    attention_focus: tuple[str, ...]
    modalities: tuple[SensoryModalityState, ...]
    memory_packet: tuple[str, ...]
    notes: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        focus = ", ".join(self.attention_focus) if self.attention_focus else "basis"
        rows = "; ".join(f"{item.key}={item.status}" for item in self.modalities)
        packet = " | ".join(self.memory_packet[:4]) if self.memory_packet else "geen multimodale packet"
        return f"Sensorium mode={self.mode}, focus={focus}. Modaliteiten: {rows}. Packet: {packet}."


class SensoriumCore:
    """Digital sensorium for Nova's android brain.

    Human memory does not simply convert everything to text. For Nova the practical
    equivalent is a multimodal feature packet: vision/hearing features plus
    machine proxies for touch, proximity, temperature, air/fluid sensing,
    interoception and movement, with raw media kept out by default.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        vision: VisionCore,
        hearing: AudioSensorCore,
        body_input: BodyInputCore,
        body: BodyRuntimeCore,
        reflex: ReflexCore,
        feeling: FeelingCore,
        sensor_array: SensorArrayProcessor,
        visual_cortex: VisualCortexCore,
        world_model: WorldModelCore,
        neuro_anatomy: NeuroAnatomyCore,
        robot: RobotCore | None,
        robot_error: str = "",
    ) -> None:
        self.settings = settings
        self.vision = vision
        self.hearing = hearing
        self.body_input = body_input
        self.body = body
        self.reflex = reflex
        self.feeling = feeling
        self.sensor_array = sensor_array
        self.visual_cortex = visual_cortex
        self.world_model = world_model
        self.neuro_anatomy = neuro_anatomy
        self.robot = robot
        self.robot_error = robot_error

    def status_text(self) -> str:
        snapshot = self.capture_snapshot()
        return (
            f"sensorium=aan, mode={snapshot.mode}, focus={','.join(snapshot.attention_focus) or 'basis'}, "
            f"modalities={len(snapshot.modalities)}, state_path={self.settings.sensorium_state_path}"
        )

    def capture_snapshot(self) -> SensoriumSnapshot:
        notes: list[str] = []
        modalities: list[SensoryModalityState] = []

        vision_frame = self.vision.capture_frame()
        visual_cortex_snapshot = self.visual_cortex.analyze_frame(vision_frame)
        world_model_snapshot = self.world_model.update_from_vision(
            vision_frame,
            visual_cortex_snapshot,
        )
        sample = self.body_input.read_sample()
        body_snapshot = self.body.evaluate(sample.signals)
        reflex_output = self.reflex.evaluate(body_snapshot)
        feeling_snapshot = self.feeling.process(sample.signals)
        body_values = _body_signal_values(sample)
        sensor_array_snapshot = self.sensor_array.capture()

        modalities.append(
            SensoryModalityState(
                key="vision",
                status="available" if vision_frame.available else "offline",
                summary=(
                    f"{vision_frame.context_text()} | "
                    f"{visual_cortex_snapshot.context_text()} | "
                    f"{world_model_snapshot.context_text()}"
                ),
                confidence=0.80 if vision_frame.available else 0.15,
                outputs=(
                    "objects",
                    "faces",
                    "hands",
                    "attention_targets",
                    "scene_summary",
                    "visual_cortex",
                    "world_model",
                    "dorsal_stream",
                    "ventral_stream",
                ),
            )
        )
        modalities.append(
            SensoryModalityState(
                key="world_model",
                status=_world_model_status(world_model_snapshot),
                summary=world_model_snapshot.context_text(),
                confidence=0.76 if world_model_snapshot.available else 0.12,
                outputs=(
                    "depth_state",
                    "segmentation_layers",
                    "occupancy_zones",
                    "object_tracks",
                    "planning_hints",
                ),
            )
        )

        modalities.append(_hearing_state(self.hearing))
        modalities.append(_movement_state(self.robot, self.robot_error))
        modalities.append(_sensor_array_state(sensor_array_snapshot))
        modalities.append(
            SensoryModalityState(
                key="body",
                status=body_snapshot.mode,
                summary=(
                    f"body={body_snapshot.mode}, homeostasis={body_snapshot.homeostasis_score:.2f}, "
                    f"reflex={reflex_output.mode}, motor_enable={str(reflex_output.motor_enable).lower()}"
                ),
                confidence=0.85 if sample.ok else 0.35,
                outputs=("homeostasis_score", "safety_events", "reflex_output", "body_runtime"),
            )
        )
        modalities.append(_touch_state(body_values))
        modalities.append(_feeling_state(feeling_snapshot))
        modalities.append(_proximity_state(body_values))
        modalities.append(_thermoception_state(body_values))
        modalities.append(_chemical_state(body_values))
        modalities.append(_taste_proxy_state(body_values))
        modalities.append(_interoception_state(body_values, body_snapshot))
        if not sample.ok:
            notes.extend(sample.errors)

        mode = _mode_from_modalities(modalities)
        focus = _attention_focus(modalities)
        return SensoriumSnapshot(
            created_at=_now(),
            mode=mode,
            attention_focus=focus,
            modalities=tuple(modalities),
            memory_packet=_memory_packet(modalities) + self.neuro_anatomy.sensorimotor_packet(),
            notes=tuple(notes),
        )

    def write_snapshot(self, snapshot: SensoriumSnapshot | None = None) -> str:
        selected = snapshot or self.capture_snapshot()
        path = self.settings.sensorium_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(selected.to_json() + "\n", encoding="utf-8")
        return f"Sensorium-state geschreven: {path}"

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"read", "live", "tick"}:
            return self.capture_snapshot().context_text()
        if command in {"json", "snapshot"}:
            return self.capture_snapshot().to_json()
        if command in {"write", "save", "opslaan"}:
            return self.write_snapshot()
        return "Onbekend sensorium commando. Gebruik: status, read, json, write."


def build_sensorium_core(settings: Settings) -> SensoriumCore:
    robot: RobotCore | None = None
    robot_error = ""
    try:
        robot = build_robot_core(settings)
    except Exception as exc:  # pragma: no cover - real robot drivers vary
        robot_error = str(exc)

    return SensoriumCore(
        settings=settings,
        vision=build_vision_core(settings),
        hearing=build_audio_sensor_core(settings),
        body_input=build_body_input_core(settings),
        body=build_body_runtime_core(settings),
        reflex=build_reflex_core(settings),
        feeling=build_feeling_core(settings),
        sensor_array=build_sensor_array_processor(settings),
        visual_cortex=build_visual_cortex_core(settings),
        world_model=build_world_model_core(settings),
        neuro_anatomy=build_neuro_anatomy_core(settings),
        robot=robot,
        robot_error=robot_error,
    )


def _hearing_state(hearing: AudioSensorCore) -> SensoryModalityState:
    try:
        config = hearing.load_config()
    except Exception as exc:
        return SensoryModalityState(
            key="hearing",
            status="error",
            summary=f"hearing error: {exc}",
            confidence=0.20,
            outputs=("audio_error",),
        )
    if not config:
        return SensoryModalityState(
            key="hearing",
            status="offline",
            summary="geen microfoon/oorconfig actief",
            confidence=0.20,
            outputs=("wake_word", "transcript", "audio_energy"),
        )
    return SensoryModalityState(
        key="hearing",
        status="configured",
        summary=(
            f"hearing={config.mode}, left_channel={config.left.channel}, "
            f"right_channel={config.right.channel}, device={config.device_name}"
        ),
        confidence=0.75,
        outputs=("wake_word", "transcript", "audio_energy", "direction_hint"),
    )


def _movement_state(robot: RobotCore | None, error: str) -> SensoryModalityState:
    if error:
        return SensoryModalityState(
            key="movement",
            status="error",
            summary=f"robot core error: {error}",
            confidence=0.25,
            outputs=("robot_error",),
        )
    if not robot:
        return SensoryModalityState(
            key="movement",
            status="offline",
            summary="geen robot-core beschikbaar",
            confidence=0.20,
            outputs=("motion_state",),
        )
    state = robot.state
    status = "active" if state.left_motor or state.right_motor else "safe"
    return SensoryModalityState(
        key="movement",
        status=status,
        summary=(
            f"movement driver={robot.driver.name}, armed={str(state.armed).lower()}, "
            f"mode={state.mode}, left={state.left_motor}%, right={state.right_motor}%"
        ),
        confidence=0.80,
        outputs=("motion_state", "motor_frame", "pose_intent"),
    )


def _sensor_array_state(snapshot: object) -> SensoryModalityState:
    enabled = bool(snapshot.enabled)
    status = "configured" if enabled else "disabled"
    confidence = 0.70 if enabled else 0.05
    return SensoryModalityState(
        key="sensor_array",
        status=status,
        summary=snapshot.context_text(),
        confidence=confidence,
        outputs=("head_pose", "neck_pose", "spine_pose", "limb_pose", "balance"),
    )


def _world_model_status(snapshot: object) -> str:
    mode = str(snapshot.mode)
    if mode == "offline":
        return "offline"
    if mode == "occupied_near_field":
        return "near"
    if mode in {"planning_ready", "tracking", "scene_context"}:
        return "available"
    return "standby"


def _body_signal_values(sample: BodyInputSample) -> dict[str, float | str | bool]:
    return {signal.name.lower(): signal.value for signal in sample.signals}


def _touch_state(values: dict[str, float | str | bool]) -> SensoryModalityState:
    pressure = max(_number(values.get("pressure_level")), _number(values.get("touch_pressure")))
    zone = str(values.get("touch_zone") or values.get("contact_zone") or "unknown")
    contact = (
        _boolish(values.get("touch_contact"))
        or _boolish(values.get("contact"))
        or _boolish(values.get("limit_switch"))
        or pressure > 0.05
    )
    if contact:
        status = "detected"
        summary = f"touch contact zone={zone}, pressure={pressure:.2f}"
        confidence = 0.72
    elif _has_any_signal(values, "touch_contact", "pressure_level", "touch_pressure", "limit_switch"):
        status = "clear"
        summary = "touch open, geen contact gedetecteerd"
        confidence = 0.58
    else:
        status = "standby"
        summary = "touch proxy standby; geen huid/druk-sensor gekoppeld"
        confidence = 0.25
    return SensoryModalityState(
        key="touch",
        status=status,
        summary=summary,
        confidence=confidence,
        outputs=("touch_contact", "pressure_level", "touch_zone", "pinch_hint"),
    )


def _feeling_state(snapshot: object) -> SensoryModalityState:
    mode = str(getattr(snapshot, "mode", "quiet") or "quiet")
    confidence = 0.78 if mode != "quiet" else 0.45
    status = {
        "overload": "critical",
        "guarded": "watch",
        "felt_contact": "felt",
        "quiet": "quiet",
    }.get(mode, mode)
    context_text = getattr(snapshot, "context_text", None)
    summary = context_text() if callable(context_text) else str(snapshot)
    return SensoryModalityState(
        key="feeling",
        status=status,
        summary=summary,
        confidence=confidence,
        outputs=(
            "comfort",
            "discomfort",
            "contact_interest",
            "self_boundary",
            "selected_posture",
            "sensitive_tactile_patches",
        ),
    )


def _proximity_state(values: dict[str, float | str | bool]) -> SensoryModalityState:
    margin = _first_number(values, "collision_margin", "proximity_cm", "tof_cm", default=-1.0)
    if margin < 0:
        return SensoryModalityState(
            key="proximity",
            status="standby",
            summary="proximity proxy standby; geen afstandssensor gekoppeld",
            confidence=0.25,
            outputs=("near_object", "zone_distance", "collision_margin"),
        )
    if margin < 12.0:
        status = "critical"
    elif margin < 40.0:
        status = "near"
    else:
        status = "clear"
    return SensoryModalityState(
        key="proximity",
        status=status,
        summary=f"proximity margin={margin:.1f}cm",
        confidence=0.70,
        outputs=("near_object", "zone_distance", "collision_margin"),
    )


def _thermoception_state(values: dict[str, float | str | bool]) -> SensoryModalityState:
    actuator_temp = _first_number(values, "actuator_temp", "motor_temp", default=-1.0)
    surface_temp = _first_number(values, "surface_temp", "skin_temp", "ambient_temp", default=-1.0)
    highest = max(actuator_temp, surface_temp)
    if highest < 0:
        return SensoryModalityState(
            key="thermoception",
            status="standby",
            summary="thermal proxy standby; geen temperatuurmeting gekoppeld",
            confidence=0.25,
            outputs=("surface_temp", "actuator_temp", "overheat_risk"),
        )
    if actuator_temp >= 75.0:
        status = "hot"
    elif highest >= 55.0:
        status = "warm"
    else:
        status = "nominal"
    return SensoryModalityState(
        key="thermoception",
        status=status,
        summary=f"thermal actuator={_format_number(actuator_temp)}C, surface={_format_number(surface_temp)}C",
        confidence=0.76,
        outputs=("surface_temp", "actuator_temp", "thermal_presence", "overheat_risk"),
    )


def _chemical_state(values: dict[str, float | str | bool]) -> SensoryModalityState:
    leak = _boolish(values.get("leak_detected"))
    voc = _first_number(values, "voc_index", "air_voc", default=-1.0)
    co2 = _first_number(values, "co2_ppm", default=-1.0)
    humidity = _first_number(values, "humidity", "relative_humidity", default=-1.0)
    has_air = leak or voc >= 0 or co2 >= 0 or humidity >= 0
    if leak:
        status = "detected"
    elif voc >= 100.0 or co2 >= 1200.0:
        status = "watch"
    elif has_air:
        status = "nominal"
    else:
        status = "standby"
    if not has_air:
        summary = "air/geur-proxy standby; geen chemische sensor gekoppeld"
        confidence = 0.25
    else:
        summary = (
            f"air/geur-proxy voc={_format_number(voc)}, co2={_format_number(co2)}ppm, "
            f"humidity={_format_number(humidity)}%, leak={str(leak).lower()}"
        )
        confidence = 0.62
    return SensoryModalityState(
        key="chemical",
        status=status,
        summary=summary,
        confidence=confidence,
        outputs=("voc_index", "co2_ppm", "humidity", "leak_detected"),
    )


def _taste_proxy_state(values: dict[str, float | str | bool]) -> SensoryModalityState:
    fluid = _boolish(values.get("fluid_detected")) or _boolish(values.get("leak_detected"))
    conductivity = _first_number(values, "conductivity_us", "conductivity", default=-1.0)
    ph = _first_number(values, "ph", default=-1.0)
    has_fluid_probe = fluid or conductivity >= 0 or ph >= 0 or "fluid_detected" in values
    if fluid:
        status = "detected"
    elif has_fluid_probe:
        status = "clear"
    else:
        status = "standby"
    if not has_fluid_probe:
        summary = "smaak/vloeistof-proxy standby; geen vloeistofsensor gekoppeld"
        confidence = 0.20
    else:
        summary = (
            "smaak/vloeistof-proxy biologisch=nee, "
            f"fluid={str(fluid).lower()}, conductivity={_format_number(conductivity)}, ph={_format_number(ph)}"
        )
        confidence = 0.48
    return SensoryModalityState(
        key="taste_proxy",
        status=status,
        summary=summary,
        confidence=confidence,
        outputs=("fluid_detected", "conductivity_us", "ph", "sample_contact"),
    )


def _interoception_state(
    values: dict[str, float | str | bool],
    body_snapshot: BodyRuntimeSnapshot,
) -> SensoryModalityState:
    battery = _first_number(values, "battery_soc", default=-1.0)
    current = _first_number(values, "rail_current", default=-1.0)
    fall_risk = _first_number(values, "fall_risk", default=-1.0)
    status = "watch" if body_snapshot.mode in {"watch", "safe_stop"} else "nominal"
    return SensoryModalityState(
        key="interoception",
        status=status,
        summary=(
            f"interoception body={body_snapshot.mode}, battery={_format_number(battery)}%, "
            f"current={_format_number(current)}A, fall_risk={_format_number(fall_risk)}"
        ),
        confidence=0.78 if values else 0.30,
        outputs=("battery_soc", "rail_current", "fall_risk", "homeostasis_score"),
    )


def _mode_from_modalities(modalities: list[SensoryModalityState]) -> str:
    statuses = {item.status for item in modalities}
    body = next((item for item in modalities if item.key == "body"), None)
    if body and body.status == "safe_stop":
        return "safe_stop"
    if statuses & {"error", "watch", "critical", "hot"} or (body and body.status == "watch"):
        return "watch"
    return "nominal"


def _attention_focus(modalities: list[SensoryModalityState]) -> tuple[str, ...]:
    focus: list[str] = []
    for key in (
        "body",
        "proximity",
        "touch",
        "feeling",
        "thermoception",
        "chemical",
        "taste_proxy",
        "movement",
        "vision",
        "world_model",
        "hearing",
        "interoception",
    ):
        item = next((modality for modality in modalities if modality.key == key), None)
        if not item:
            continue
        if item.status in {
            "safe_stop",
            "watch",
            "critical",
            "hot",
            "near",
            "detected",
            "felt",
            "active",
            "available",
            "configured",
            "error",
        }:
            focus.append(item.key)
    return tuple(focus[:6])


def _memory_packet(modalities: list[SensoryModalityState]) -> tuple[str, ...]:
    packet = []
    for item in modalities:
        if item.status in {"offline"}:
            continue
        packet.append(f"{item.key}: {item.summary}")
    return tuple(packet)


def _has_any_signal(values: dict[str, float | str | bool], *keys: str) -> bool:
    return any(key in values for key in keys)


def _first_number(
    values: dict[str, float | str | bool],
    *keys: str,
    default: float = 0.0,
) -> float:
    for key in keys:
        if key in values:
            return _number(values.get(key), default)
    return default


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


def _format_number(value: float) -> str:
    if value < 0:
        return "n/a"
    if value.is_integer():
        return str(int(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
