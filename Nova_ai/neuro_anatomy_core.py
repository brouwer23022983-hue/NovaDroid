from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings


@dataclass(frozen=True)
class BrainRegionMap:
    key: str
    image_label: str
    system_layer: str
    primary_role: str
    input_channels: tuple[str, ...]
    output_channels: tuple[str, ...]
    connected_to: tuple[str, ...]
    runtime_core: str
    status: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class NervePathMap:
    key: str
    image_label: str
    body_zone: str
    sensory_channels: tuple[str, ...]
    motor_channels: tuple[str, ...]
    connected_segments: tuple[str, ...]
    runtime_core: str
    status: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProtectiveStructureMap:
    key: str
    image_label: str
    protects: tuple[str, ...]
    practical_role: str
    runtime_core: str
    status: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class SignalLoopPhase:
    key: str
    phase: str
    anatomy: tuple[str, ...]
    nova_layer: str
    purpose: str
    example_lego_step: str


@dataclass(frozen=True)
class NeuroAnatomySnapshot:
    created_at: str
    protective_structures: tuple[ProtectiveStructureMap, ...]
    brain_regions: tuple[BrainRegionMap, ...]
    nerve_paths: tuple[NervePathMap, ...]
    signal_loop: tuple[SignalLoopPhase, ...]
    input_roots: tuple[str, ...]
    processing_roots: tuple[str, ...]
    output_roots: tuple[str, ...]
    notes: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self, *, max_lines: int = 40) -> str:
        lines = [
            (
                f"NeuroAnatomy protective={len(self.protective_structures)}, "
                f"brain_regions={len(self.brain_regions)}, nerve_paths={len(self.nerve_paths)}, "
                f"loop_phases={len(self.signal_loop)}."
            ),
            f"Input roots: {', '.join(self.input_roots)}",
            f"Processing roots: {', '.join(self.processing_roots)}",
            f"Output roots: {', '.join(self.output_roots)}",
            "Protection map:",
        ]
        remaining = max(0, max_lines - len(lines))
        for item in self.protective_structures[:remaining]:
            lines.append(
                f"- {item.key} ({item.image_label}): protects={','.join(item.protects)} | "
                f"{item.runtime_core} | status={item.status}"
            )

        if len(lines) < max_lines:
            lines.append(f"Signal loop: {' -> '.join(phase.key for phase in self.signal_loop)}")
        if len(lines) < max_lines:
            lines.append("Brain image map:")
        remaining = max(0, max_lines - len(lines))
        for region in self.brain_regions[:remaining]:
            lines.append(
                f"- {region.key} ({region.image_label}): {region.system_layer} | "
                f"{region.runtime_core} | status={region.status}"
            )

        used = len(lines)
        if used < max_lines:
            lines.append("Body nerve image map:")
            remaining = max(0, max_lines - len(lines))
            for nerve in self.nerve_paths[:remaining]:
                lines.append(
                    f"- {nerve.key} ({nerve.image_label}): {nerve.body_zone} | "
                    f"{nerve.runtime_core} | status={nerve.status}"
                )

        if (
            len(self.protective_structures)
            + len(self.brain_regions)
            + len(self.nerve_paths)
            + len(self.signal_loop)
            + 6
            > max_lines
        ):
            lines.append("...")
        return "\n".join(lines[:max_lines])


class NeuroAnatomyCore:
    """Static body/brain anatomy map for Nova.

    This maps the supplied brain and nervous-system images to Nova software
    layers. It does not decide behavior by itself; runtime flow should be wired
    after the input/process/output rules are defined.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.protective_structures = PROTECTIVE_STRUCTURES_FROM_EXPLANATION
        self.brain_regions = BRAIN_REGIONS_FROM_IMAGES
        self.nerve_paths = NERVE_PATHS_FROM_IMAGES
        self.signal_loop = SIGNAL_LOOP_FROM_EXPLANATION

    def snapshot(self) -> NeuroAnatomySnapshot:
        return NeuroAnatomySnapshot(
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            protective_structures=self.protective_structures,
            brain_regions=self.brain_regions,
            nerve_paths=self.nerve_paths,
            signal_loop=self.signal_loop,
            input_roots=INPUT_ROOTS,
            processing_roots=PROCESSING_ROOTS,
            output_roots=OUTPUT_ROOTS,
            notes=(
                "Gebouwd uit de aangeleverde brain/body anatomy images plus Abel's loop-uitleg.",
                "Deze laag is mapping/schema; gedrag blijft via processors en output-gates lopen.",
            ),
        )

    def status_text(self) -> str:
        return (
            f"neuro_anatomy=aan, protective={len(self.protective_structures)}, "
            f"brain_regions={len(self.brain_regions)}, nerve_paths={len(self.nerve_paths)}, "
            f"loop_phases={len(self.signal_loop)}, state_path={self.settings.neuro_anatomy_state_path}"
        )

    def context_text(self, *, max_lines: int = 40) -> str:
        return self.snapshot().context_text(max_lines=max_lines)

    def sensorimotor_packet(self) -> tuple[str, ...]:
        nerves = ", ".join(nerve.key for nerve in self.nerve_paths)
        regions = ", ".join(
            region.key
            for region in self.brain_regions
            if region.key
            in {
                "thalamus",
                "cerebral_cortex",
                "hippocampus",
                "amygdala",
                "cerebellum",
                "brain_stem",
            }
        )
        return (
            f"neuro_anatomy: mapped brain roots={regions}",
            f"body_nerve_map: {nerves}",
            f"signal_loop: {self.signal_loop_summary()}",
        )

    def signal_loop_summary(self) -> str:
        return " -> ".join(phase.key for phase in self.signal_loop)

    def signal_loop_text(self) -> str:
        lines = [
            "Neuro signal-loop uit de twee schema's:",
            f"route: {self.signal_loop_summary()}",
        ]
        for phase in self.signal_loop:
            lines.append(
                f"- {phase.key}: {phase.phase} | anatomy={','.join(phase.anatomy)} | "
                f"layer={phase.nova_layer} | {phase.example_lego_step}"
            )
        return "\n".join(lines)

    def detail_text(self, key: str) -> str:
        wanted = _normalize(key)
        for item in self.protective_structures:
            if wanted in _aliases(item.key, item.image_label, item.runtime_core, item.aliases):
                return "\n".join(
                    [
                        item.key,
                        f"image_label: {item.image_label}",
                        f"runtime_core: {item.runtime_core}",
                        f"status: {item.status}",
                        f"practical_role: {item.practical_role}",
                        "protects:",
                        *[f"- {value}" for value in item.protects],
                    ]
                )

        for region in self.brain_regions:
            if wanted in _aliases(region.key, region.image_label, region.runtime_core, region.system_layer, region.aliases):
                return "\n".join(
                    [
                        region.key,
                        f"image_label: {region.image_label}",
                        f"system_layer: {region.system_layer}",
                        f"primary_role: {region.primary_role}",
                        f"runtime_core: {region.runtime_core}",
                        f"status: {region.status}",
                        "input_channels:",
                        *[f"- {value}" for value in region.input_channels],
                        "output_channels:",
                        *[f"- {value}" for value in region.output_channels],
                        "connected_to:",
                        *[f"- {value}" for value in region.connected_to],
                    ]
                )

        for nerve in self.nerve_paths:
            if wanted in _aliases(nerve.key, nerve.image_label, nerve.runtime_core, nerve.body_zone, nerve.aliases):
                return "\n".join(
                    [
                        nerve.key,
                        f"image_label: {nerve.image_label}",
                        f"body_zone: {nerve.body_zone}",
                        f"runtime_core: {nerve.runtime_core}",
                        f"status: {nerve.status}",
                        "sensory_channels:",
                        *[f"- {value}" for value in nerve.sensory_channels],
                        "motor_channels:",
                        *[f"- {value}" for value in nerve.motor_channels],
                        "connected_segments:",
                        *[f"- {value}" for value in nerve.connected_segments],
                    ]
                )
        for phase in self.signal_loop:
            if wanted in _aliases(phase.key, phase.phase, phase.nova_layer, phase.anatomy):
                return "\n".join(
                    [
                        phase.key,
                        f"phase: {phase.phase}",
                        f"nova_layer: {phase.nova_layer}",
                        f"purpose: {phase.purpose}",
                        f"example_lego_step: {phase.example_lego_step}",
                        "anatomy:",
                        *[f"- {value}" for value in phase.anatomy],
                    ]
                )
        return ""

    def to_json(self) -> str:
        return self.snapshot().to_json()

    def write_snapshot(self, path: Path | None = None) -> str:
        target = path or self.settings.neuro_anatomy_state_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json() + "\n", encoding="utf-8")
        return f"Neuro-anatomy map geschreven: {target}"

    def handle_console_command(self, text: str) -> str:
        command = text.strip()
        lowered = command.lower()
        if lowered in {"", "status"}:
            return self.status_text()
        if lowered in {"map", "plan", "architecture", "architectuur"}:
            return self.context_text()
        if lowered in {"loop", "signal", "signal-loop", "lego"}:
            return self.signal_loop_text()
        if lowered in {"json", "snapshot"}:
            return self.to_json()
        if lowered in {"write", "save", "opslaan"}:
            return self.write_snapshot()
        if lowered.startswith("detail "):
            detail = self.detail_text(command.split(" ", 1)[1])
            return detail or _unknown_text()
        detail = self.detail_text(command)
        return detail or _unknown_text()


def build_neuro_anatomy_core(settings: Settings) -> NeuroAnatomyCore:
    return NeuroAnatomyCore(settings=settings)


INPUT_ROOTS: tuple[str, ...] = (
    "vision",
    "hearing",
    "touch",
    "proximity",
    "body_runtime",
    "interoception",
    "future_sensor_array",
)

PROCESSING_ROOTS: tuple[str, ...] = (
    "thalamus",
    "cerebral_cortex",
    "hippocampus",
    "amygdala",
    "cerebellum",
    "brain_stem",
)

OUTPUT_ROOTS: tuple[str, ...] = (
    "voice_output",
    "virtual_muscles",
    "motion_intent",
    "safe_stop",
    "future_actuator_bus",
)

PROTECTIVE_STRUCTURES_FROM_EXPLANATION: tuple[ProtectiveStructureMap, ...] = (
    ProtectiveStructureMap(
        key="skull_meninges",
        image_label="Skull & Meninges",
        protects=("cerebrum", "cerebral_cortex", "thalamus", "brain_stem"),
        practical_role="physical enclosure, shock isolation and cable strain relief for the head electronics",
        runtime_core="future HeadShellSafetyMap",
        status="planned",
        aliases=("skull", "meninges", "schedel", "hersenvliezen"),
    ),
    ProtectiveStructureMap(
        key="vertebrae_spinal_shell",
        image_label="Vertebrae / spinal protection",
        protects=("spinal_cord", "thoracic_nerves", "lumbar_nerves", "sacral_nerves"),
        practical_role="mechanical spine shell with stops, compliance and protected cable routing",
        runtime_core="future SpineSafetyMap",
        status="planned",
        aliases=("vertebra", "vertebrae", "wervels", "rugbescherming"),
    ),
)

SIGNAL_LOOP_FROM_EXPLANATION: tuple[SignalLoopPhase, ...] = (
    SignalLoopPhase(
        key="input_receptor",
        phase="Input",
        anatomy=("tibial_nerve", "skin_touch_pressure", "future_foot_sensor"),
        nova_layer="sensor processors",
        purpose="detect new external or internal signal without storing raw streams by default",
        example_lego_step="foot sensor/tibial path marks sharp pressure as pain-like event",
    ),
    SignalLoopPhase(
        key="nerve_transport",
        phase="Transport",
        anatomy=("tibial_nerve", "sciatic_nerve", "spinal_cord"),
        nova_layer="body nerve map + input bus",
        purpose="move body signal from local limb zone toward central processing",
        example_lego_step="signal travels from foot path through sciatic path to spinal cord",
    ),
    SignalLoopPhase(
        key="spinal_reflex_branch",
        phase="Fast local branch",
        anatomy=("spinal_cord", "medulla", "brain_stem"),
        nova_layer="ReflexCore + BodyRuntimeCore",
        purpose="allow fast protective action before slow reasoning if hardware safety needs it",
        example_lego_step="withdraw-foot intent may be gated locally before full explanation exists",
    ),
    SignalLoopPhase(
        key="brainstem_arrival",
        phase="Arrival",
        anatomy=("medulla", "pons", "midbrain", "brain_stem"),
        nova_layer="runtime backbone",
        purpose="stabilize arousal, safety and body-state handoff into the brain map",
        example_lego_step="signal reaches automatic-pilot layer and raises alert level",
    ),
    SignalLoopPhase(
        key="thalamus_router",
        phase="Routing",
        anatomy=("thalamus",),
        nova_layer="SensoriumCore + InputRegulatorCore",
        purpose="route signal to visual/hearing/touch/body/language processing based on source",
        example_lego_step="thalamus route marks the event as touch/pain-like body input",
    ),
    SignalLoopPhase(
        key="cortex_processing",
        phase="Processing",
        anatomy=("cerebral_cortex", "cerebrum"),
        nova_layer="CognitiveCore + NovaBrain + provider adapter",
        purpose="turn routed context into conscious interpretation, plan and speakable answer",
        example_lego_step="cortex layer interprets: sharp foot contact happened",
    ),
    SignalLoopPhase(
        key="memory_value",
        phase="Memory and value",
        anatomy=("amygdala", "hippocampus", "hypothalamus"),
        nova_layer="ModuleCore + MemoryStore + BodyRuntimeCore",
        purpose="mark danger/importance, bind lesson to memory and adjust homeostasis/rest pressure",
        example_lego_step="amygdala raises urgency; hippocampus stores: avoid this spot barefoot",
    ),
    SignalLoopPhase(
        key="coordination",
        phase="Coordination",
        anatomy=("cerebellum", "midbrain", "spinal_cord"),
        nova_layer="future MotionPredictorCore + MotionMixer",
        purpose="keep balance and smooth motion when an action is selected",
        example_lego_step="cerebellum route keeps posture while foot withdraws",
    ),
    SignalLoopPhase(
        key="output_action",
        phase="Output",
        anatomy=("cerebral_cortex", "cerebellum", "spinal_cord", "motor_nerves"),
        nova_layer="output gates -> virtual muscles -> hardware drivers",
        purpose="emit voice/memory/motor intent through gated outputs, never raw actuator control",
        example_lego_step="voice may say 'au' and motion gate sends safe withdraw intent",
    ),
)

BRAIN_REGIONS_FROM_IMAGES: tuple[BrainRegionMap, ...] = (
    BrainRegionMap(
        key="cerebrum",
        image_label="Cerebrum",
        system_layer="large-scale association container",
        primary_role="overall high-level integration across cortex, memory and voluntary control",
        input_channels=("thalamus", "hippocampus", "amygdala", "corpus_callosum"),
        output_channels=("cerebral_cortex", "motor_intent", "language_context"),
        connected_to=("cerebral_cortex", "corpus_callosum", "thalamus"),
        runtime_core="AndroidBrainCore + CognitiveCore",
        status="mapped",
    ),
    BrainRegionMap(
        key="cerebral_cortex",
        image_label="Cerebral cortex",
        system_layer="conscious workspace and association cortex",
        primary_role="combine perception, language, planning, reasoning and project context",
        input_channels=("sensorium_packet", "memory_context", "llm_adapter_context"),
        output_channels=("spoken_answer", "plan", "tool_intent", "self_check"),
        connected_to=("thalamus", "hippocampus", "amygdala", "basal_ganglia_proxy"),
        runtime_core="NovaBrain + CognitiveCore + provider adapter",
        status="existing_partial",
        aliases=("cortex", "workspace", "cortical_workspace"),
    ),
    BrainRegionMap(
        key="thalamus",
        image_label="Thalamus",
        system_layer="sensory relay and attention router",
        primary_role="route incoming hearing, vision, touch and body state before higher processing",
        input_channels=("vision_features", "hearing_features", "touch_features", "body_state"),
        output_channels=("attention_focus", "context_packet", "wake_or_ignore"),
        connected_to=("cerebral_cortex", "amygdala", "hippocampus"),
        runtime_core="SensoriumCore + InputRegulatorCore",
        status="existing_partial",
        aliases=("relay", "attention_router"),
    ),
    BrainRegionMap(
        key="corpus_callosum",
        image_label="Corpus Callosum",
        system_layer="cross-module integration bus",
        primary_role="share context between left/right or specialized processing domains",
        input_channels=("language_context", "vision_context", "body_schema"),
        output_channels=("merged_context", "conflict_flags"),
        connected_to=("cerebrum", "cerebral_cortex"),
        runtime_core="PerceptionBus + ConsciousWorkspace",
        status="planned",
        aliases=("callosum", "integration_bus"),
    ),
    BrainRegionMap(
        key="pineal_gland",
        image_label="Pineal Gland",
        system_layer="circadian rhythm placeholder",
        primary_role="time, day/night and sleep-pressure modulation",
        input_channels=("clock", "light_level_future", "sleep_state"),
        output_channels=("sleep_pressure", "maintenance_hint"),
        connected_to=("hypothalamus", "sleep_maintenance"),
        runtime_core="SleepCore + future CircadianCore",
        status="planned",
        aliases=("pineal", "circadian"),
    ),
    BrainRegionMap(
        key="midbrain",
        image_label="Midbrain",
        system_layer="orienting and reflex bridge",
        primary_role="fast orienting reactions for visual/audio salience and posture",
        input_channels=("visual_motion", "audio_salience", "body_alert"),
        output_channels=("head_orient_hint", "attention_boost", "reflex_hint"),
        connected_to=("brain_stem", "thalamus", "cerebellum"),
        runtime_core="ReflexCore + future OrientingCore",
        status="planned",
    ),
    BrainRegionMap(
        key="hippocampus",
        image_label="Hippocampus",
        system_layer="episodic memory index",
        primary_role="bind recent events, project context and learned patterns into retrievable memory",
        input_channels=("chat_turns", "sensorium_packet", "project_notes", "learning_candidates"),
        output_channels=("relevant_memories", "continuity_context", "pattern_index"),
        connected_to=("cerebral_cortex", "amygdala", "hypothalamus"),
        runtime_core="MemoryStore + ThoughtCore + ContinuityCore",
        status="existing",
        aliases=("memory", "memory_index"),
    ),
    BrainRegionMap(
        key="cerebellum",
        image_label="Cerebellum",
        system_layer="coordination and prediction",
        primary_role="smooth timing, balance, motor prediction and calibration",
        input_channels=("imu", "encoders_future", "motion_target", "prediction_error"),
        output_channels=("smoothed_motion", "balance_correction", "calibration_hint"),
        connected_to=("midbrain", "brain_stem", "motor_intent"),
        runtime_core="future MotionPredictorCore + MotionMixer",
        status="planned",
        aliases=("coordination", "balance"),
    ),
    BrainRegionMap(
        key="brain_stem",
        image_label="Brain Stem",
        system_layer="runtime backbone and safety base",
        primary_role="keep core loop, arousal and hard safety alive below model latency",
        input_channels=("body_faults", "watchdog", "power_state", "sensorium_mode"),
        output_channels=("safe_stop", "arousal_hint", "runtime_heartbeat"),
        connected_to=("medulla", "pons", "midbrain", "spinal_cord"),
        runtime_core="ReflexCore + BodyRuntimeCore",
        status="existing_partial",
        aliases=("brainstem", "stem"),
    ),
    BrainRegionMap(
        key="medulla",
        image_label="Medulla",
        system_layer="low-level autonomic safety",
        primary_role="emergency stop, thermal/current protection and low-level survival gates",
        input_channels=("overcurrent", "overheat", "fall_risk", "limit_switch"),
        output_channels=("motor_disable", "safe_stop", "cooldown_request"),
        connected_to=("brain_stem", "spinal_cord"),
        runtime_core="ReflexCore",
        status="existing_partial",
    ),
    BrainRegionMap(
        key="pons",
        image_label="Pons",
        system_layer="bridge for sleep, voice and motor timing",
        primary_role="bridge breathing/voice timing analogs, sleep transitions and motor handoff",
        input_channels=("voice_state", "sleep_state", "motor_timing"),
        output_channels=("turn_timing", "sleep_transition", "motor_bridge_hint"),
        connected_to=("brain_stem", "cerebellum", "cerebral_cortex"),
        runtime_core="VoiceCore + SleepCore + future MotorBridge",
        status="planned",
    ),
    BrainRegionMap(
        key="amygdala",
        image_label="Amygdala",
        system_layer="salience and value",
        primary_role="mark urgency, danger, correction, novelty and social relevance",
        input_channels=("danger_words", "hardware_fault", "correction", "novelty", "tone"),
        output_channels=("guard_level", "attention_boost", "repair_priority"),
        connected_to=("hippocampus", "thalamus", "hypothalamus", "cerebral_cortex"),
        runtime_core="ModuleCore + CognitiveCore value layer",
        status="existing",
        aliases=("salience", "value"),
    ),
    BrainRegionMap(
        key="pituitary_gland",
        image_label="Pituitary gland",
        system_layer="slow control output analog",
        primary_role="convert homeostasis decisions into slow system configuration changes",
        input_channels=("hypothalamus_homeostasis", "sleep_pressure", "load_state"),
        output_channels=("cooling_request", "charge_request", "energy_profile"),
        connected_to=("hypothalamus",),
        runtime_core="future EndocrineControlCore",
        status="planned",
        aliases=("pituitary", "slow_control"),
    ),
    BrainRegionMap(
        key="hypothalamus",
        image_label="Hypothalamus",
        system_layer="homeostasis and drive regulation",
        primary_role="balance energy, heat, rest, load, discomfort proxies and maintenance pressure",
        input_channels=("battery_soc", "temperature", "rail_current", "sleep_pressure", "body_load"),
        output_channels=("rest_mode", "cooldown", "charge_request", "homeostasis_score"),
        connected_to=("pituitary_gland", "amygdala", "hippocampus", "brain_stem"),
        runtime_core="BodyRuntimeCore + SleepCore + future HomeostasisCore",
        status="existing_partial",
        aliases=("homeostasis",),
    ),
)

NERVE_PATHS_FROM_IMAGES: tuple[NervePathMap, ...] = (
    NervePathMap(
        key="brain",
        image_label="Brain",
        body_zone="head/control center",
        sensory_channels=("all_processed_senses",),
        motor_channels=("all_high_level_intents",),
        connected_segments=("spinal_cord", "cranial_sensors_future"),
        runtime_core="AndroidBrainCore + NeuroAnatomyCore",
        status="mapped",
    ),
    NervePathMap(
        key="spinal_cord",
        image_label="Spinal Cord",
        body_zone="central body bus",
        sensory_channels=("body_state", "touch", "proprioception", "interoception"),
        motor_channels=("posture", "limb_intent", "safe_stop"),
        connected_segments=("brain_stem", "thoracic_nerves", "lumbar_nerves", "sacral_nerves"),
        runtime_core="BodyRuntimeCore + future SpinalBus",
        status="planned",
        aliases=("spine", "backbone", "ruggegraat"),
    ),
    NervePathMap(
        key="median_nerve",
        image_label="Median Nerve",
        body_zone="forearm/hand grip and palm feedback",
        sensory_channels=("palm_touch", "finger_pressure", "grip_feedback"),
        motor_channels=("thumb_index_middle_finger_intent", "grip_close_open"),
        connected_segments=("left_arm", "right_arm", "hand"),
        runtime_core="future HandSensorMap + VirtualMuscleMixer",
        status="planned",
    ),
    NervePathMap(
        key="thoracic_nerves",
        image_label="Thoracic Nerves",
        body_zone="chest/rib/upper torso",
        sensory_channels=("torso_pressure", "breathing_cooling_proxy", "upper_spine_pose"),
        motor_channels=("torso_tone", "upper_spine_pose", "chest_panel_control"),
        connected_segments=("spinal_cord", "neck", "upper_torso"),
        runtime_core="SensorArrayProcessor + BodyRuntimeCore",
        status="planned",
    ),
    NervePathMap(
        key="lumbar_nerves",
        image_label="Lumbar Nerves",
        body_zone="lower back/hips",
        sensory_channels=("hip_pose", "lower_spine_load", "balance_shift"),
        motor_channels=("hip_intent", "lower_spine_tone", "posture_recovery"),
        connected_segments=("spinal_cord", "hips", "legs"),
        runtime_core="SensorArrayProcessor + MotionMixer",
        status="planned",
    ),
    NervePathMap(
        key="ulnar_nerve",
        image_label="Ulnar Nerve",
        body_zone="forearm/little-finger side of hand",
        sensory_channels=("outer_hand_touch", "ring_little_finger_pressure"),
        motor_channels=("ring_little_finger_intent", "hand_shape_support"),
        connected_segments=("forearm", "hand"),
        runtime_core="future HandSensorMap + VirtualMuscleMixer",
        status="planned",
    ),
    NervePathMap(
        key="radial_nerve",
        image_label="Radial Nerve",
        body_zone="upper arm/forearm extension",
        sensory_channels=("back_of_hand_touch", "elbow_wrist_extension_feedback"),
        motor_channels=("elbow_extend", "wrist_extend", "finger_extend"),
        connected_segments=("upper_arm", "forearm", "hand"),
        runtime_core="future ArmSensorMap + MotionMixer",
        status="planned",
    ),
    NervePathMap(
        key="pudendal_nerve",
        image_label="Pudendal Nerve",
        body_zone="pelvic base/sit-contact proxy",
        sensory_channels=("seat_pressure", "pelvis_contact", "lower_body_comfort_proxy"),
        motor_channels=("pelvis_stability",),
        connected_segments=("sacral_nerves", "pelvis"),
        runtime_core="future PelvisSensorMap",
        status="planned",
        aliases=("pudental_nerve", "Pudental Nerve"),
    ),
    NervePathMap(
        key="sacral_nerves",
        image_label="Sacral Nerves",
        body_zone="pelvis/back of legs",
        sensory_channels=("pelvis_pose", "rear_leg_feedback", "sit_stand_contact"),
        motor_channels=("pelvis_posture", "leg_stability"),
        connected_segments=("spinal_cord", "pudendal_nerve", "sciatic_nerve"),
        runtime_core="SensorArrayProcessor + future PelvisController",
        status="planned",
    ),
    NervePathMap(
        key="sciatic_nerve",
        image_label="Sciatic Nerve",
        body_zone="back of legs",
        sensory_channels=("leg_load", "knee_ankle_feedback", "rear_leg_contact"),
        motor_channels=("hip_extend", "knee_bend", "ankle_support"),
        connected_segments=("sacral_nerves", "upper_leg", "lower_leg", "foot"),
        runtime_core="future LegSensorMap + MotionMixer",
        status="planned",
    ),
    NervePathMap(
        key="saphenous_nerve",
        image_label="Saphenous Nerve",
        body_zone="inner leg/knee/ankle touch",
        sensory_channels=("inner_leg_touch", "knee_contact", "ankle_contact"),
        motor_channels=("protect_inner_leg",),
        connected_segments=("leg", "knee", "ankle"),
        runtime_core="future LegTouchMap",
        status="planned",
    ),
    NervePathMap(
        key="tibial_nerve",
        image_label="Tibial Nerve",
        body_zone="lower leg/foot sole",
        sensory_channels=("foot_pressure", "sole_contact", "toe_load"),
        motor_channels=("ankle_push", "toe_balance", "foot_stability"),
        connected_segments=("lower_leg", "ankle", "foot"),
        runtime_core="future FootSensorMap + BalanceCore",
        status="planned",
    ),
)


def _aliases(*values: object) -> set[str]:
    aliases: set[str] = set()
    for value in values:
        if isinstance(value, tuple):
            aliases.update(_normalize(item) for item in value)
        else:
            aliases.add(_normalize(value))
    return {item for item in aliases if item}


def _normalize(value: object) -> str:
    return str(value or "").strip().lower().replace(" ", "_").replace("-", "_")


def _unknown_text() -> str:
    return (
        "Onbekende neuro-anatomy key. Gebruik bijvoorbeeld: cerebral_cortex, "
        "thalamus, hippocampus, brain_stem, spinal_cord, median_nerve, "
        "sciatic_nerve, skull_meninges of loop."
    )
