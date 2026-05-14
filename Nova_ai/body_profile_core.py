from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings


@dataclass(frozen=True)
class BodyDimension:
    key: str
    value: float | str
    unit: str
    source: str = "seller_global_specs"


@dataclass(frozen=True)
class BodyZoneProfile:
    key: str
    role: str
    hardware_status: str
    nerve_paths: tuple[str, ...]
    virtual_controls: tuple[str, ...]
    sensor_mounts: tuple[str, ...]
    actuator_notes: tuple[str, ...]
    safety_notes: tuple[str, ...]


@dataclass(frozen=True)
class ProtectedZoneProfile:
    key: str
    label: str
    listed_depth_cm: float | None
    policy: str
    notes: tuple[str, ...]


@dataclass(frozen=True)
class SensitiveTactilePatchProfile:
    key: str
    protected_zone: str
    purpose: str
    sensor_types: tuple[str, ...]
    signal_names: tuple[str, ...]
    nerve_paths: tuple[str, ...]
    connection_notes: tuple[str, ...]
    safety_limits: tuple[str, ...]
    storage_policy: str
    default_enabled: bool = False


@dataclass(frozen=True)
class BodyProfileSnapshot:
    created_at: str
    profile_id: str
    status: str
    brand: str
    material: str
    skeleton: str
    dimensions: tuple[BodyDimension, ...]
    zones: tuple[BodyZoneProfile, ...]
    protected_zones: tuple[ProtectedZoneProfile, ...]
    sensitive_tactile_patches: tuple[SensitiveTactilePatchProfile, ...]
    integration_notes: tuple[str, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        dims = {item.key: item for item in self.dimensions}
        height = _dimension_text(dims.get("height"))
        weight = _dimension_text(dims.get("weight"))
        return (
            f"body_profile={self.profile_id}, status={self.status}, brand={self.brand}, "
            f"material={self.material}, skeleton={self.skeleton}, height={height}, "
            f"weight={weight}, zones={len(self.zones)}, protected_zones={len(self.protected_zones)}, "
            f"sensitive_patches={len(self.sensitive_tactile_patches)}."
        )


class BodyProfileCore:
    """Candidate physical shell profile for Nova.

    This is a hardware-planning map only. Protected zones are explicitly marked
    as no-control/no-sensor-default so behavior code cannot treat them as active
    actuator targets.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings

    def snapshot(self) -> BodyProfileSnapshot:
        return BodyProfileSnapshot(
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            profile_id="nova_body_candidate_el_doll_158cm",
            status="candidate_not_ordered",
            brand="EL doll",
            material="Standaard TPE",
            skeleton="Standaard skelet van de nieuwste generatie",
            dimensions=BODY_CANDIDATE_DIMENSIONS,
            zones=BODY_CANDIDATE_ZONES,
            protected_zones=BODY_CANDIDATE_PROTECTED_ZONES,
            sensitive_tactile_patches=BODY_CANDIDATE_SENSITIVE_TACTILE_PATCHES,
            integration_notes=BODY_CANDIDATE_INTEGRATION_NOTES,
        )

    def status_text(self) -> str:
        snapshot = self.snapshot()
        return f"{snapshot.context_text()} state_path={self.settings.body_profile_path}"

    def plan_text(self) -> str:
        snapshot = self.snapshot()
        lines = [
            snapshot.context_text(),
            "Hardware zones:",
        ]
        for zone in snapshot.zones:
            lines.append(
                f"- {zone.key}: {zone.role} | controls={len(zone.virtual_controls)} | "
                f"sensors={len(zone.sensor_mounts)} | status={zone.hardware_status}"
            )
        lines.append("Protected zones:")
        for zone in snapshot.protected_zones:
            depth = "unknown" if zone.listed_depth_cm is None else f"{zone.listed_depth_cm:g}cm"
            lines.append(f"- {zone.key}: {zone.label}, depth={depth}, policy={zone.policy}")
        lines.append("Sensitive tactile patch concepts:")
        for patch in snapshot.sensitive_tactile_patches:
            enabled = "hardware_aanwezig" if patch.default_enabled else "hardware_niet_aanwezig"
            lines.append(
                f"- {patch.key}: zone={patch.protected_zone}, sensors={','.join(patch.sensor_types)}, "
                f"{enabled}, storage={patch.storage_policy}"
            )
        return "\n".join(lines)

    def detail_text(self, key: str) -> str:
        wanted = key.strip().lower().replace(" ", "_").replace("-", "_")
        snapshot = self.snapshot()
        for zone in snapshot.zones:
            if wanted == zone.key:
                return "\n".join(
                    [
                        zone.key,
                        f"role: {zone.role}",
                        f"hardware_status: {zone.hardware_status}",
                        "nerve_paths:",
                        *[f"- {value}" for value in zone.nerve_paths],
                        "virtual_controls:",
                        *[f"- {value}" for value in zone.virtual_controls],
                        "sensor_mounts:",
                        *[f"- {value}" for value in zone.sensor_mounts],
                        "actuator_notes:",
                        *[f"- {value}" for value in zone.actuator_notes],
                        "safety_notes:",
                        *[f"- {value}" for value in zone.safety_notes],
                    ]
                )
        for zone in snapshot.protected_zones:
            if wanted == zone.key:
                depth = "unknown" if zone.listed_depth_cm is None else f"{zone.listed_depth_cm:g}cm"
                return "\n".join(
                    [
                        zone.key,
                        f"label: {zone.label}",
                        f"listed_depth: {depth}",
                        f"policy: {zone.policy}",
                        "notes:",
                        *[f"- {value}" for value in zone.notes],
                    ]
                )
        for patch in snapshot.sensitive_tactile_patches:
            if wanted == patch.key:
                return "\n".join(
                    [
                        patch.key,
                        f"protected_zone: {patch.protected_zone}",
                        f"purpose: {patch.purpose}",
                        f"hardware_present_default: {str(patch.default_enabled).lower()}",
                        f"storage_policy: {patch.storage_policy}",
                        "sensor_types:",
                        *[f"- {value}" for value in patch.sensor_types],
                        "signal_names:",
                        *[f"- {value}" for value in patch.signal_names],
                        "nerve_paths:",
                        *[f"- {value}" for value in patch.nerve_paths],
                        "connection_notes:",
                        *[f"- {value}" for value in patch.connection_notes],
                        "safety_limits:",
                        *[f"- {value}" for value in patch.safety_limits],
                    ]
                )
        return (
            "Onbekende body-profile zone. Gebruik bijvoorbeeld: head_face, neck, "
            "torso, spine_core, pelvis_hips, left_arm, left_leg, feet, "
            "front_pelvic_tactile_patch."
        )

    def to_json(self) -> str:
        return self.snapshot().to_json()

    def write_snapshot(self, path: Path | None = None) -> str:
        target = path or self.settings.body_profile_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json() + "\n", encoding="utf-8")
        return f"Body-profile geschreven: {target}"

    def handle_console_command(self, text: str) -> str:
        command = text.strip()
        lowered = command.lower()
        if lowered in {"", "status"}:
            return self.status_text()
        if lowered in {"plan", "map", "zones", "lijst", "list"}:
            return self.plan_text()
        if lowered in {"json", "snapshot"}:
            return self.to_json()
        if lowered in {"write", "save", "opslaan"}:
            return self.write_snapshot()
        if lowered.startswith("detail "):
            return self.detail_text(command.split(" ", 1)[1])
        return self.detail_text(command)


def build_body_profile_core(settings: Settings) -> BodyProfileCore:
    return BodyProfileCore(settings=settings)


BODY_CANDIDATE_DIMENSIONS: tuple[BodyDimension, ...] = (
    BodyDimension("height", 158, "cm"),
    BodyDimension("bust_circumference", 71, "cm"),
    BodyDimension("waist_circumference", 49, "cm"),
    BodyDimension("hip_circumference", 80, "cm"),
    BodyDimension("weight", 34, "kg"),
    BodyDimension("chest_profile", "standaard", "text"),
    BodyDimension("foot_profile", "staand_premium", "text"),
    BodyDimension("clothing", "niet_inbegrepen", "text"),
    BodyDimension("skin_tone", "gebruind", "text"),
)

BODY_CANDIDATE_ZONES: tuple[BodyZoneProfile, ...] = (
    BodyZoneProfile(
        key="head_face",
        role="identity, vision, voice expression and facial emotion mechanics",
        hardware_status="future_fit_after_shell_measurement",
        nerve_paths=("brain", "cranial_sensor_bundle_future"),
        virtual_controls=(
            "jaw_open",
            "lip_press",
            "lip_round",
            "lip_wide",
            "smile_left",
            "smile_right",
            "cheek_raise_left",
            "cheek_raise_right",
            "brow_left",
            "brow_right",
            "blink",
            "eyelid_soft",
        ),
        sensor_mounts=("camera_eye_left", "camera_eye_right", "microphone_array", "face_tendon_tension"),
        actuator_notes=(
            "use tendon/cable mixer for mouth and expression",
            "keep actuators serviceable and outside soft skin where possible",
        ),
        safety_notes=("mechanical stops for jaw/eyelids", "no high-force actuators near eyes"),
    ),
    BodyZoneProfile(
        key="neck",
        role="head pose, expression posture and protected cable route",
        hardware_status="future_fit_after_neck_measurement",
        nerve_paths=("spinal_cord", "thoracic_nerves"),
        virtual_controls=("head_yaw", "head_pitch", "head_roll", "neck_tone"),
        sensor_mounts=("neck_upper_imu", "neck_lower_imu", "cable_tension"),
        actuator_notes=("prefer remote tendons/cables over heavy neck motors",),
        safety_notes=("mechanical stops", "return-to-neutral compliance", "current limits"),
    ),
    BodyZoneProfile(
        key="torso",
        role="core electronics, battery placement, cooling, speakers and sensor hub",
        hardware_status="candidate_space_unknown",
        nerve_paths=("thoracic_nerves", "lumbar_nerves"),
        virtual_controls=("chest_tone", "abdomen_tone", "breathing_motion_proxy"),
        sensor_mounts=("chest_imu", "abdomen_imu", "surface_temp", "internal_temp", "battery_soc"),
        actuator_notes=("keep heavy parts close to torso centerline",),
        safety_notes=("fuse battery rails", "vent heat away from TPE", "strain relief on cables"),
    ),
    BodyZoneProfile(
        key="spine_core",
        role="main nervous/cable bus and posture backbone",
        hardware_status="future_spine_design",
        nerve_paths=("spinal_cord", "thoracic_nerves", "lumbar_nerves", "sacral_nerves"),
        virtual_controls=("upper_spine_tone", "lower_spine_tone", "posture_hold", "rest_pose"),
        sensor_mounts=("spine_zone_imu", "load_cell_future", "limit_switches"),
        actuator_notes=("use zones instead of controlling every vertebra", "prefer tendon/cable-driven compliance"),
        safety_notes=("mechanical stops", "software limits", "emergency power cut"),
    ),
    BodyZoneProfile(
        key="pelvis_hips",
        role="balance base, leg routing and center-of-mass control",
        hardware_status="candidate_space_unknown",
        nerve_paths=("lumbar_nerves", "sacral_nerves", "sciatic_nerve"),
        virtual_controls=("hip_left", "hip_right", "pelvis_tone", "stance_shift"),
        sensor_mounts=("pelvis_imu", "hip_load", "seat_pressure_optional"),
        actuator_notes=("hip motion must stay supervised by balance/safety gates",),
        safety_notes=("34kg body requires support rig before powered walking tests",),
    ),
    BodyZoneProfile(
        key="left_arm",
        role="gesture, touch feedback and future manipulation",
        hardware_status="future_fit_after_arm_measurement",
        nerve_paths=("median_nerve", "ulnar_nerve", "radial_nerve"),
        virtual_controls=("shoulder_left", "elbow_left", "wrist_left", "hand_left_open_close"),
        sensor_mounts=("left_upper_arm_imu", "left_forearm_imu", "left_hand_touch"),
        actuator_notes=("hand gestures need tendon mixer, not one motor per emotion",),
        safety_notes=("torque/current limits", "finger pinch protection"),
    ),
    BodyZoneProfile(
        key="right_arm",
        role="gesture, touch feedback and future manipulation",
        hardware_status="future_fit_after_arm_measurement",
        nerve_paths=("median_nerve", "ulnar_nerve", "radial_nerve"),
        virtual_controls=("shoulder_right", "elbow_right", "wrist_right", "hand_right_open_close"),
        sensor_mounts=("right_upper_arm_imu", "right_forearm_imu", "right_hand_touch"),
        actuator_notes=("hand gestures need tendon mixer, not one motor per emotion",),
        safety_notes=("torque/current limits", "finger pinch protection"),
    ),
    BodyZoneProfile(
        key="left_leg",
        role="stance, balance feedback and future locomotion support",
        hardware_status="standing_feet_only_for_static_tests",
        nerve_paths=("sciatic_nerve", "saphenous_nerve", "tibial_nerve"),
        virtual_controls=("hip_left", "knee_left", "ankle_left", "toe_balance_left"),
        sensor_mounts=("left_thigh_imu", "left_shin_imu", "left_foot_pressure"),
        actuator_notes=("start with static stance/support rig before dynamic motion",),
        safety_notes=("standing feet are not proof of walking stability", "fall-risk gate required"),
    ),
    BodyZoneProfile(
        key="right_leg",
        role="stance, balance feedback and future locomotion support",
        hardware_status="standing_feet_only_for_static_tests",
        nerve_paths=("sciatic_nerve", "saphenous_nerve", "tibial_nerve"),
        virtual_controls=("hip_right", "knee_right", "ankle_right", "toe_balance_right"),
        sensor_mounts=("right_thigh_imu", "right_shin_imu", "right_foot_pressure"),
        actuator_notes=("start with static stance/support rig before dynamic motion",),
        safety_notes=("standing feet are not proof of walking stability", "fall-risk gate required"),
    ),
    BodyZoneProfile(
        key="feet",
        role="static stance, pressure sensing and support contact",
        hardware_status="standing_premium_candidate",
        nerve_paths=("tibial_nerve", "saphenous_nerve"),
        virtual_controls=("foot_pressure_left", "foot_pressure_right", "stance_width", "balance_shift"),
        sensor_mounts=("heel_pressure", "toe_pressure", "sole_contact", "floor_contact"),
        actuator_notes=("treat feet as feedback first; powered ankle later only behind safety gate",),
        safety_notes=("use external stand during early tests", "protect toes/sole from overload"),
    ),
    BodyZoneProfile(
        key="skin_shell",
        role="soft TPE covering, touch surface and thermal constraint",
        hardware_status="material_known_measurements_pending",
        nerve_paths=("touch_proxy", "thermoception"),
        virtual_controls=("touch_contact", "surface_temp", "skin_pressure"),
        sensor_mounts=("distributed_touch_future", "surface_temp_sensors"),
        actuator_notes=("avoid embedded heat sources close to TPE",),
        safety_notes=("TPE can tear; avoid sharp brackets", "keep service openings planned"),
    ),
)

BODY_CANDIDATE_PROTECTED_ZONES: tuple[ProtectedZoneProfile, ...] = (
    ProtectedZoneProfile(
        key="mouth_opening",
        label="mouth cavity",
        listed_depth_cm=13,
        policy="protected_optional_tactile_no_fluid_no_actuator_default_off",
        notes=(
            "usable for jaw/speech geometry and optional contact sensing only",
            "do not route liquids or unsafe mechanisms here",
            "no powered stimulation hardware",
        ),
    ),
    ProtectedZoneProfile(
        key="front_pelvic_opening",
        label="front pelvic opening",
        listed_depth_cm=18,
        policy="protected_optional_tactile_no_actuator_default_off",
        notes=(
            "not an actuator target",
            "optional abstract touch/pressure sensing; FeelingCore computes self_boundary from signals",
            "avoid permanent internal electronics here until physical fit and cleaning plan are proven",
        ),
    ),
    ProtectedZoneProfile(
        key="rear_pelvic_opening",
        label="rear pelvic opening",
        listed_depth_cm=17,
        policy="protected_optional_tactile_no_actuator_default_off",
        notes=(
            "not an actuator target",
            "optional abstract touch/pressure sensing; FeelingCore computes self_boundary from signals",
            "avoid permanent internal electronics here until physical fit and cleaning plan are proven",
        ),
    ),
)

BODY_CANDIDATE_SENSITIVE_TACTILE_PATCHES: tuple[SensitiveTactilePatchProfile, ...] = (
    SensitiveTactilePatchProfile(
        key="mouth_tactile_patch",
        protected_zone="mouth_opening",
        purpose="jaw/mouth contact awareness for speech mechanics and safe contact detection",
        sensor_types=("soft_fsr", "capacitive_touch", "surface_temp"),
        signal_names=("mouth_contact", "mouth_pressure_level", "mouth_surface_temp"),
        nerve_paths=("brain", "cranial_sensor_bundle_future"),
        connection_notes=(
            "run as low-voltage signal wires to a local ADC/microcontroller",
            "use removable sealed patch or protected perimeter mount",
            "send only normalized contact/pressure/temp to BodyInputCore",
        ),
        safety_limits=(
            "default disabled",
            "no heaters",
            "no powered stimulation",
            "rounded strain-relieved wiring",
            "easy disconnect for maintenance",
        ),
        storage_policy="abstract_signal_only_no_raw_intimate_log",
    ),
    SensitiveTactilePatchProfile(
        key="front_pelvic_tactile_patch",
        protected_zone="front_pelvic_opening",
        purpose="protected touch/pressure awareness as an abstract body signal",
        sensor_types=("soft_fsr", "velostat_pressure_matrix", "capacitive_touch", "surface_temp"),
        signal_names=(
            "front_pelvic_touch_contact",
            "front_pelvic_pressure_level",
            "front_pelvic_surface_temp",
        ),
        nerve_paths=("pudendal_nerve", "sacral_nerves", "spinal_cord"),
        connection_notes=(
            "treat wires as signal lines, not power lines",
            "route through pelvis strain relief to torso microcontroller",
            "use ADC or I2C capacitive controller behind an isolated low-voltage rail",
            "publish only coarse values to BodyInputCore and SensoriumCore",
        ),
        safety_limits=(
            "hardware absent until installed and tested",
            "FeelingCore self_boundary must stay receptive/neutral for non-protective context",
            "no motors or active actuators in this zone",
            "no sharp edges, exposed copper, heat sources or high voltage",
            "current-limited 3.3V or 5V sensor electronics only",
            "removable/cleanable patch before any permanent installation",
        ),
        storage_policy="abstract_signal_only_no_raw_intimate_log",
    ),
    SensitiveTactilePatchProfile(
        key="rear_pelvic_tactile_patch",
        protected_zone="rear_pelvic_opening",
        purpose="protected pressure/contact awareness as an abstract body signal",
        sensor_types=("soft_fsr", "velostat_pressure_matrix", "capacitive_touch", "surface_temp"),
        signal_names=(
            "rear_pelvic_touch_contact",
            "rear_pelvic_pressure_level",
            "rear_pelvic_surface_temp",
        ),
        nerve_paths=("pudendal_nerve", "sacral_nerves", "spinal_cord"),
        connection_notes=(
            "route through pelvis strain relief to torso microcontroller",
            "keep patch removable and sealed",
            "publish only coarse values to BodyInputCore and SensoriumCore",
        ),
        safety_limits=(
            "hardware absent until installed and tested",
            "FeelingCore self_boundary must stay receptive/neutral for non-protective context",
            "no motors or active actuators in this zone",
            "no sharp edges, exposed copper, heat sources or high voltage",
            "current-limited 3.3V or 5V sensor electronics only",
            "removable/cleanable patch before any permanent installation",
        ),
        storage_policy="abstract_signal_only_no_raw_intimate_log",
    ),
    SensitiveTactilePatchProfile(
        key="pelvic_guard_tactile_bus",
        protected_zone="pelvis_hips",
        purpose="central pelvis tactile bus, consent-state and safety guard for protected patches",
        sensor_types=("consent_mode_state", "disconnect_detect", "leak_detect", "surface_temp"),
        signal_names=("protected_tactile_enabled", "patch_connected", "fluid_detected", "pelvis_surface_temp"),
        nerve_paths=("sacral_nerves", "spinal_cord", "hypothalamus"),
        connection_notes=(
            "one microcontroller can aggregate protected patch signals into coarse body signals",
            "gates must block output when self_boundary is closed/guarded or patch fault is detected",
            "do not send protected patch values to LLM unless summarized and relevant",
        ),
        safety_limits=(
            "hardware kill/disconnect path",
            "fused low-voltage rail",
            "moisture/leak fault forces protected_tactile_enabled=false",
            "no autonomous activation",
        ),
        storage_policy="state_only_no_session_detail",
    ),
)

BODY_CANDIDATE_INTEGRATION_NOTES: tuple[str, ...] = (
    "Candidate body is not ordered yet; all fit/clearance numbers remain provisional.",
    "34kg body means support rig and emergency power cut are mandatory before powered motion.",
    "Use virtual muscles -> tendon/cable mixer -> actuator map -> driver -> physical actuator.",
    "Protected tactile patches may exist, but default off, abstract-only, no actuators and no raw intimate logs.",
    "Do not hard-code servo IDs, COM ports, calibration or final body dimensions.",
    "TPE shell needs rounded brackets, strain relief, heat isolation and accessible maintenance routes.",
)


def _dimension_text(item: BodyDimension | None) -> str:
    if not item:
        return "unknown"
    return f"{item.value}{item.unit}"
