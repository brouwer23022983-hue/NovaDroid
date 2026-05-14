from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Iterable

from .body_runtime_core import BodyRuntimeSnapshot
from .config import Settings
from .module_core import ModuleSnapshot
from .neuro_anatomy_core import NeuroAnatomyCore, build_neuro_anatomy_core
from .reflex_core import ReflexOutput
from .sensorium_core import SensoriumSnapshot


@dataclass(frozen=True)
class BrainRegionPlan:
    key: str
    human_reference: str
    android_role: str
    nova_core: str
    loop_layer: str
    latency_budget_ms: int
    implementation_status: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    hard_rule: str


@dataclass(frozen=True)
class BrainRegionState:
    key: str
    human_reference: str
    nova_core: str
    loop_layer: str
    runtime_status: str
    activation: float
    latency_budget_ms: int
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    hard_rule: str


@dataclass(frozen=True)
class AndroidBrainSnapshot:
    created_at: str
    mode: str
    action_gate: str
    attention_focus: tuple[str, ...]
    arousal: float
    inhibition: float
    sensorium_summary: str
    regions: tuple[BrainRegionState, ...]
    notes: tuple[str, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        active = [region for region in self.regions if region.activation >= 0.50]
        active_text = ", ".join(f"{region.key}:{region.activation:.2f}" for region in active[:6])
        if not active_text:
            active_text = "basis"
        focus = ", ".join(self.attention_focus) if self.attention_focus else "basis"
        return (
            f"AndroidBrain mode={self.mode}, action_gate={self.action_gate}, "
            f"arousal={self.arousal:.2f}, inhibition={self.inhibition:.2f}. "
            f"Focus={focus}. Sensorium={self.sensorium_summary or 'geen packet'}. "
            f"Actief={active_text}."
        )


class AndroidBrainCore:
    """Brain-inspired control map for an android.

    This is not a biological brain simulation. It is a practical runtime map:
    fast local safety below, routing/action selection in the middle, language and
    planning above. Hardware-critical paths must stay outside the LLM.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.regions = ANDROID_BRAIN_REGIONS
        self.anatomy: NeuroAnatomyCore = build_neuro_anatomy_core(settings)

    def status_text(self) -> str:
        existing = sum(1 for region in self.regions if region.implementation_status == "existing")
        partial = sum(1 for region in self.regions if region.implementation_status == "partial")
        planned = sum(1 for region in self.regions if region.implementation_status == "planned")
        anatomy = self.anatomy.snapshot()
        return (
            f"android_brain=aan, regions={len(self.regions)}, existing={existing}, "
            f"partial={partial}, planned={planned}, anatomy_regions={len(anatomy.brain_regions)}, "
            f"nerve_paths={len(anatomy.nerve_paths)}, state_path={self.settings.android_brain_state_path}"
        )

    def architecture_text(self) -> str:
        lines = [
            self.status_text(),
            "Aangeleverde anatomie -> Nova kaart:",
            self.anatomy.context_text(max_lines=32),
            "",
            "Brein-analoog -> Nova android lagen:",
        ]
        for region in self.regions:
            lines.append(
                f"- {region.key}: {region.nova_core} | {region.loop_layer} | "
                f"{region.latency_budget_ms}ms | status={region.implementation_status}"
            )
        return "\n".join(lines)

    def detail_text(self, key: str) -> str:
        wanted = key.strip().lower()
        for region in self.regions:
            aliases = {region.key.lower(), region.human_reference.lower(), region.nova_core.lower()}
            if wanted in aliases:
                return "\n".join(
                    [
                        region.key,
                        f"human_reference: {region.human_reference}",
                        f"android_role: {region.android_role}",
                        f"nova_core: {region.nova_core}",
                        f"loop_layer: {region.loop_layer}",
                        f"latency_budget_ms: {region.latency_budget_ms}",
                        f"status: {region.implementation_status}",
                        "inputs:",
                        *[f"- {value}" for value in region.inputs],
                        "outputs:",
                        *[f"- {value}" for value in region.outputs],
                        f"hard_rule: {region.hard_rule}",
                    ]
                )
        anatomy_detail = self.anatomy.detail_text(key)
        if anatomy_detail:
            return anatomy_detail
        return "Onbekende brain-regio. Gebruik bijvoorbeeld: brainstem, thalamus, basal_ganglia, cerebellum, prefrontal."

    def evaluate(
        self,
        *,
        user_text: str = "",
        module_snapshot: ModuleSnapshot | None = None,
        sensorium_snapshot: SensoriumSnapshot | None = None,
        body_snapshot: BodyRuntimeSnapshot | None = None,
        reflex_output: ReflexOutput | None = None,
    ) -> AndroidBrainSnapshot:
        cues = _cue_set(user_text, module_snapshot)
        activations = _base_activations(self.regions)
        notes: list[str] = []
        anatomy = self.anatomy.snapshot()
        notes.append(
            f"Anatomiekaart actief: brain_regions={len(anatomy.brain_regions)}, nerve_paths={len(anatomy.nerve_paths)}."
        )

        _apply_text_cues(activations, cues)
        _apply_sensorium(activations, sensorium_snapshot)
        arousal = _arousal_from(module_snapshot, body_snapshot, cues)
        inhibition = _inhibition_from(module_snapshot, body_snapshot, reflex_output, cues)

        mode = "idle"
        action_gate = "cognitive_only"
        if body_snapshot and body_snapshot.mode == "safe_stop":
            mode = "safe_stop"
            action_gate = "blocked"
            notes.append("Reflexlaag blokkeert beweging voor hardwareveiligheid.")
            _boost(activations, ("brainstem", "hypothalamus", "amygdala", "basal_ganglia"), 0.92)
        elif sensorium_snapshot and sensorium_snapshot.mode == "safe_stop":
            mode = "safe_stop"
            action_gate = "blocked"
            notes.append("Sensorium meldt safe_stop.")
            _boost(activations, ("brainstem", "hypothalamus", "basal_ganglia"), 0.90)
        elif reflex_output and reflex_output.mode == "limited":
            mode = "watch"
            action_gate = "limited_motion"
            notes.append("Motion blijft gelimiteerd tot runtime weer nominaal is.")
            _boost(activations, ("brainstem", "hypothalamus", "basal_ganglia"), 0.72)
        elif sensorium_snapshot and sensorium_snapshot.mode == "watch":
            mode = "watch"
            action_gate = "limited_motion"
            notes.append("Sensorium vraagt beperkte actie tot inputs betrouwbaar zijn.")
            _boost(activations, ("thalamus", "hypothalamus", "basal_ganglia"), 0.70)
        elif reflex_output and reflex_output.mode == "nominal" and "hardware" in cues:
            mode = "embodied_ready"
            action_gate = "supervised_motion"
            notes.append("Hardware-intent mag alleen via mixer/driver en reflex-gate.")
            _boost(activations, ("basal_ganglia", "cerebellum", "motor_cortex"), 0.68)
        elif sensorium_snapshot and _has_modality(sensorium_snapshot, "movement", {"active"}):
            mode = "embodied_ready"
            action_gate = "supervised_motion"
            _boost(activations, ("basal_ganglia", "cerebellum", "motor_cortex"), 0.66)
        elif "project" in cues or "reasoning" in cues:
            mode = "focused_cognition"
            action_gate = "cognitive_only"
            _boost(activations, ("prefrontal_cortex", "hippocampus", "cortical_workspace", "drive_value_system"), 0.70)
        elif "speech" in cues:
            mode = "dialogue"
            action_gate = "voice_only" if self.settings.voice_only else "cognitive_only"
            _boost(activations, ("language_network", "thalamus", "hippocampus", "drive_value_system"), 0.66)
        elif body_snapshot and body_snapshot.mode == "nominal":
            mode = "nominal"
            action_gate = "cognitive_only"

        if body_snapshot and body_snapshot.mode == "watch":
            mode = "watch"
            action_gate = "limited_motion"
            _boost(activations, ("hypothalamus", "brainstem", "basal_ganglia"), 0.72)

        regions = tuple(
            _state_from_plan(region, activations[region.key], body_snapshot)
            for region in self.regions
        )
        return AndroidBrainSnapshot(
            created_at=_now(),
            mode=mode,
            action_gate=action_gate,
            attention_focus=_attention_focus(regions),
            arousal=arousal,
            inhibition=inhibition,
            sensorium_summary=sensorium_snapshot.context_text() if sensorium_snapshot else "",
            regions=regions,
            notes=tuple(notes),
        )

    def write_snapshot(self, snapshot: AndroidBrainSnapshot | None = None) -> str:
        selected = snapshot or self.evaluate()
        path = self.settings.android_brain_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(selected.to_json() + "\n", encoding="utf-8")
        return f"Android brain-state geschreven: {path}"

    def handle_console_command(self, text: str) -> str:
        command = text.strip()
        lowered = command.lower()
        if lowered in {"", "status", "plan", "list", "lijst"}:
            return self.architecture_text()
        if lowered in {"json", "snapshot"}:
            return self.evaluate().to_json()
        if lowered in {"write", "save", "opslaan"}:
            return self.write_snapshot()
        if lowered.startswith("detail "):
            return self.detail_text(command.split(" ", 1)[1])
        return self.detail_text(command)


def build_android_brain_core(settings: Settings) -> AndroidBrainCore:
    return AndroidBrainCore(settings=settings)


ANDROID_BRAIN_REGIONS: tuple[BrainRegionPlan, ...] = (
    BrainRegionPlan(
        key="brainstem",
        human_reference="brainstem/reticular formation",
        android_role="vitale reflexen, arousal, watchdog en harde safety gate",
        nova_core="ReflexCore + BodyRuntimeCore",
        loop_layer="local_hard_realtime",
        latency_budget_ms=20,
        implementation_status="partial",
        inputs=("overcurrent", "overheat", "limit_switch", "fall_risk", "body_input_error"),
        outputs=("safe_stop", "motor_disable", "watchdog_state", "arousal_hint"),
        hard_rule="Nooit wachten op LLM of cloud voor safety.",
    ),
    BrainRegionPlan(
        key="hypothalamus",
        human_reference="hypothalamus/homeostasis",
        android_role="energie, temperatuur, belasting, rust/charge/cooldown keuze",
        nova_core="BodyRuntimeCore + future HomeostasisCore",
        loop_layer="local_control_loop",
        latency_budget_ms=250,
        implementation_status="partial",
        inputs=("battery_soc", "rail_current", "actuator_temp", "runtime_load"),
        outputs=("homeostasis_score", "rest_mode", "charge_request", "cooling_request"),
        hard_rule="Homeostase is control-loop; taalmodel mag alleen uitleggen.",
    ),
    BrainRegionPlan(
        key="drive_value_system",
        human_reference="hypothalamus/amygdala/hippocampus/prefrontal value loops",
        android_role="interne druk/waarde uit sensorium, geheugen, homeostase en coherentie",
        nova_core="DriveValueCore",
        loop_layer="value_modulator",
        latency_budget_ms=250,
        implementation_status="existing",
        inputs=("sensorium_packet", "memory_context", "module_state", "awareness_state"),
        outputs=("drive_pressures", "initiative_pressure", "arousal_bias", "inhibition_bias"),
        hard_rule="Geen voorgeschreven doelen of acties; alleen druk/waarde voor cognition/provider.",
    ),
    BrainRegionPlan(
        key="thalamus",
        human_reference="thalamus sensory relay",
        android_role="sensor-router en aandachtspoort voor audio, vision, touch en body-state",
        nova_core="future AttentionRouterCore + Sensor cores",
        loop_layer="local_router",
        latency_budget_ms=100,
        implementation_status="planned",
        inputs=("speech", "vision", "touch", "proximity", "body_runtime"),
        outputs=("attention_focus", "context_packet", "wake_or_ignore"),
        hard_rule="Alleen relevante sensorcontext naar LLM sturen.",
    ),
    BrainRegionPlan(
        key="basal_ganglia",
        human_reference="basal ganglia action selection",
        android_role="actie kiezen, starten/stoppen, intenties remmen of vrijgeven",
        nova_core="ReflexCore + future ActionSelectionCore",
        loop_layer="local_action_gate",
        latency_budget_ms=80,
        implementation_status="planned",
        inputs=("goal_salience", "reflex_output", "permissions", "motor_plan"),
        outputs=("selected_action", "inhibit_action", "motion_gate"),
        hard_rule="Geen high-level actie direct naar raw actuator.",
    ),
    BrainRegionPlan(
        key="cerebellum",
        human_reference="cerebellum coordination",
        android_role="bewegingsvoorspelling, smoothing, timing en foutcorrectie",
        nova_core="future MotionPredictorCore",
        loop_layer="local_motor_control",
        latency_budget_ms=20,
        implementation_status="planned",
        inputs=("imu", "encoders", "tendon_load", "motion_target"),
        outputs=("smoothed_motion", "balance_correction", "prediction_error"),
        hard_rule="Motorcorrectie blijft lokaal en begrensd.",
    ),
    BrainRegionPlan(
        key="motor_cortex",
        human_reference="motor cortex/premotor cortex",
        android_role="vrijwillige bewegingsintentie en sequenties als abstract plan",
        nova_core="ManipulationCore + MotionMixerCore",
        loop_layer="behavior_intent",
        latency_budget_ms=300,
        implementation_status="partial",
        inputs=("task_goal", "body_map", "object_state", "permissions"),
        outputs=("pose_target", "virtual_muscle_intent", "manipulation_plan"),
        hard_rule="Output is intent, geen pin/servo command.",
    ),
    BrainRegionPlan(
        key="cortical_workspace",
        human_reference="cerebral cortex association areas",
        android_role="perceptie combineren, reasoning, projectcontext en werkgeheugen",
        nova_core="NovaBrain + ModuleCore + provider",
        loop_layer="deliberative",
        latency_budget_ms=3000,
        implementation_status="existing",
        inputs=("project_context", "memory", "sensor_summary", "user_text"),
        outputs=("answer", "plan", "tool_intent", "self_check"),
        hard_rule="Langzaam; mag geen realtime safety dragen.",
    ),
    BrainRegionPlan(
        key="prefrontal_cortex",
        human_reference="prefrontal executive control",
        android_role="doelen, taakvolgorde, remming, beleid en zelfcorrectie",
        nova_core="NovaBrain + SystemCore policy",
        loop_layer="executive",
        latency_budget_ms=1500,
        implementation_status="partial",
        inputs=("task_goal", "risk_state", "project_policy", "memory"),
        outputs=("priority", "next_step", "ask_or_act", "policy_check"),
        hard_rule="Project-write en hardware-acties blijven policy-gated.",
    ),
    BrainRegionPlan(
        key="hippocampus",
        human_reference="hippocampus memory consolidation",
        android_role="episode/context index, voorkeuren, projectcontinuiteit",
        nova_core="MemoryStore + ThoughtCore + ContinuityCore",
        loop_layer="memory_index",
        latency_budget_ms=500,
        implementation_status="existing",
        inputs=("chat_turns", "observations", "project_notes", "curated_seed"),
        outputs=("relevant_memories", "continuity_context", "learning_candidates"),
        hard_rule="Geen secrets of raw gevoelige data als geheugen opslaan.",
    ),
    BrainRegionPlan(
        key="amygdala",
        human_reference="amygdala salience/threat",
        android_role="salience, gevaar, conflict, sociale correctie en prioriteit",
        nova_core="ModuleCore AEGIS/SALT/CARE",
        loop_layer="salience_modulator",
        latency_budget_ms=120,
        implementation_status="existing",
        inputs=("danger_words", "hardware_fault", "correction", "tone"),
        outputs=("guard_level", "repair_priority", "attention_boost"),
        hard_rule="Warmte of nabijheid is niet automatisch gevaar.",
    ),
    BrainRegionPlan(
        key="language_network",
        human_reference="language cortex",
        android_role="spraak begrijpen, antwoord vormen, voice-only discipline",
        nova_core="SpeechInputCore + VoiceCore + NovaBrain",
        loop_layer="dialogue",
        latency_budget_ms=2000,
        implementation_status="existing",
        inputs=("microphone_transcript", "chat_input", "memory", "state_context"),
        outputs=("spoken_answer", "turn_taking", "intent_summary"),
        hard_rule="Voice-only betekent spreken, niet debugtekst dumpen.",
    ),
    BrainRegionPlan(
        key="sleep_maintenance",
        human_reference="sleep/consolidation",
        android_role="lage-energie onderhoud, memory compaction, cooling en backups",
        nova_core="ThoughtCore + future SleepMaintenanceCore",
        loop_layer="maintenance",
        latency_budget_ms=10_000,
        implementation_status="partial",
        inputs=("idle_time", "battery_soc", "temperature", "memory_logs"),
        outputs=("maintenance_report", "memory_summary", "cooldown_state"),
        hard_rule="Onderhoud mag geen motoren bewegen zonder safe state.",
    ),
)


def _state_from_plan(
    plan: BrainRegionPlan,
    activation: float,
    body_snapshot: BodyRuntimeSnapshot | None,
) -> BrainRegionState:
    runtime_status = plan.implementation_status
    if body_snapshot and body_snapshot.mode == "safe_stop" and plan.key in {"brainstem", "basal_ganglia"}:
        runtime_status = "critical"
    elif body_snapshot and body_snapshot.mode == "watch" and plan.key in {"hypothalamus", "brainstem"}:
        runtime_status = "watch"
    elif activation >= 0.70:
        runtime_status = "active"
    return BrainRegionState(
        key=plan.key,
        human_reference=plan.human_reference,
        nova_core=plan.nova_core,
        loop_layer=plan.loop_layer,
        runtime_status=runtime_status,
        activation=_clamp(activation),
        latency_budget_ms=plan.latency_budget_ms,
        inputs=plan.inputs,
        outputs=plan.outputs,
        hard_rule=plan.hard_rule,
    )


def _cue_set(user_text: str, module_snapshot: ModuleSnapshot | None) -> set[str]:
    text = user_text.lower()
    cues = set(module_snapshot.cues if module_snapshot else ())
    normalized: set[str] = set()
    for cue in cues:
        if "project" in cue or "code" in cue:
            normalized.add("project")
        if "hardware" in cue or "body" in cue or "sensor" in cue:
            normalized.add("hardware")
        if "safety" in cue or "frictie" in cue:
            normalized.add("threat")
        if "warmte" in cue:
            normalized.add("social")
    if any(word in text for word in ("code", "core", "project", "bestand", "script", "repo")):
        normalized.add("project")
    if any(
        word in text
        for word in (
            "hardware",
            "motor",
            "servo",
            "sensor",
            "spine",
            "nek",
            "camera",
            "microfoon",
            "robot",
            "movement",
            "beweging",
            "vision",
            "zien",
            "hearing",
            "horen",
        )
    ):
        normalized.add("hardware")
    if any(word in text for word in ("stop", "gevaar", "veilig", "noodstop", "overcurrent", "hitte")):
        normalized.add("threat")
    if any(word in text for word in ("geheugen", "onthoud", "memory", "leren")):
        normalized.add("memory")
    if any(word in text for word in ("praat", "stem", "voice", "luister", "spraak", "hearing", "horen", "microfoon")):
        normalized.add("speech")
    if any(word in text for word in ("denk", "redeneer", "reasoning", "brein", "brain")):
        normalized.add("reasoning")
    return normalized


def _base_activations(regions: Iterable[BrainRegionPlan]) -> dict[str, float]:
    base = {"existing": 0.32, "partial": 0.24, "planned": 0.16}
    return {region.key: base.get(region.implementation_status, 0.12) for region in regions}


def _apply_text_cues(activations: dict[str, float], cues: set[str]) -> None:
    if "project" in cues:
        _boost(activations, ("prefrontal_cortex", "hippocampus", "cortical_workspace", "drive_value_system"), 0.66)
    if "hardware" in cues:
        _boost(activations, ("thalamus", "basal_ganglia", "cerebellum", "motor_cortex", "brainstem", "drive_value_system"), 0.58)
    if "threat" in cues:
        _boost(activations, ("brainstem", "amygdala", "basal_ganglia", "hypothalamus", "drive_value_system"), 0.80)
    if "memory" in cues:
        _boost(activations, ("hippocampus", "sleep_maintenance", "prefrontal_cortex", "drive_value_system"), 0.62)
    if "speech" in cues:
        _boost(activations, ("language_network", "thalamus", "cortical_workspace", "drive_value_system"), 0.62)
    if "reasoning" in cues:
        _boost(activations, ("prefrontal_cortex", "cortical_workspace", "basal_ganglia", "drive_value_system"), 0.64)


def _apply_sensorium(
    activations: dict[str, float],
    sensorium_snapshot: SensoriumSnapshot | None,
) -> None:
    if not sensorium_snapshot:
        return
    if _has_modality(sensorium_snapshot, "vision", {"available"}):
        _boost(activations, ("thalamus", "cortical_workspace", "drive_value_system"), 0.56)
    if _has_modality(sensorium_snapshot, "hearing", {"configured"}):
        _boost(activations, ("thalamus", "language_network", "drive_value_system"), 0.58)
    if _has_modality(sensorium_snapshot, "movement", {"active"}):
        _boost(activations, ("basal_ganglia", "cerebellum", "motor_cortex"), 0.66)
    if _has_modality(sensorium_snapshot, "touch", {"detected"}):
        _boost(activations, ("thalamus", "amygdala", "cortical_workspace"), 0.60)
    if _has_modality(sensorium_snapshot, "feeling", {"felt", "watch", "critical"}):
        _boost(activations, ("thalamus", "amygdala", "hypothalamus", "cortical_workspace"), 0.62)
    if _has_modality(sensorium_snapshot, "proximity", {"near", "critical"}):
        _boost(activations, ("thalamus", "basal_ganglia", "brainstem"), 0.66)
    if _has_modality(sensorium_snapshot, "thermoception", {"warm", "hot"}):
        _boost(activations, ("hypothalamus", "brainstem"), 0.66)
    if _has_modality(sensorium_snapshot, "chemical", {"watch", "detected"}):
        _boost(activations, ("thalamus", "amygdala", "hypothalamus"), 0.62)
    if _has_modality(sensorium_snapshot, "taste_proxy", {"detected"}):
        _boost(activations, ("thalamus", "hypothalamus"), 0.56)
    if _has_modality(sensorium_snapshot, "interoception", {"watch"}):
        _boost(activations, ("brainstem", "hypothalamus", "drive_value_system"), 0.70)
    if _has_modality(sensorium_snapshot, "body", {"watch", "safe_stop"}):
        _boost(activations, ("brainstem", "hypothalamus", "basal_ganglia"), 0.72)


def _has_modality(
    sensorium_snapshot: SensoriumSnapshot,
    key: str,
    statuses: set[str],
) -> bool:
    return any(
        modality.key == key and modality.status in statuses
        for modality in sensorium_snapshot.modalities
    )


def _boost(values: dict[str, float], keys: Iterable[str], target: float) -> None:
    for key in keys:
        values[key] = max(values.get(key, 0.0), target)


def _arousal_from(
    module_snapshot: ModuleSnapshot | None,
    body_snapshot: BodyRuntimeSnapshot | None,
    cues: set[str],
) -> float:
    value = 0.26
    if module_snapshot:
        value += module_snapshot.state.get("goal_salience", 0.0) * 0.24
        value += module_snapshot.state.get("guard", 0.0) * 0.18
    if "threat" in cues:
        value += 0.25
    if body_snapshot and body_snapshot.mode == "safe_stop":
        value += 0.35
    elif body_snapshot and body_snapshot.mode == "watch":
        value += 0.18
    return _clamp(value)


def _inhibition_from(
    module_snapshot: ModuleSnapshot | None,
    body_snapshot: BodyRuntimeSnapshot | None,
    reflex_output: ReflexOutput | None,
    cues: set[str],
) -> float:
    value = 0.20
    if module_snapshot:
        value += module_snapshot.state.get("inhibition", 0.0) * 0.35
        value += module_snapshot.state.get("guard", 0.0) * 0.20
    if "threat" in cues:
        value += 0.18
    if body_snapshot and body_snapshot.mode == "safe_stop":
        value = max(value, 0.92)
    elif reflex_output and reflex_output.mode == "limited":
        value = max(value, 0.64)
    return _clamp(value)


def _attention_focus(regions: Iterable[BrainRegionState]) -> tuple[str, ...]:
    ranked = sorted(regions, key=lambda region: (-region.activation, region.key))
    return tuple(region.key for region in ranked if region.activation >= 0.50)[:5]


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
