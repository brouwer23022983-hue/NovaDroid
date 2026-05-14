from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Iterable

from .config import Settings
from .input_event_core import InputEvent, build_input_event
from .input_regulator_core import RegulatedInput


@dataclass(frozen=True)
class NeuroRegionState:
    key: str
    role: str
    activation: float
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class SignalLaneState:
    key: str
    role: str
    activation: float
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    gate: str


@dataclass(frozen=True)
class NeuroBrainSnapshot:
    created_at: str
    mode: str
    signal_path: tuple[str, ...]
    parallel_lanes: tuple[SignalLaneState, ...]
    sensory_relay: tuple[NeuroRegionState, ...]
    cortical_processing: tuple[NeuroRegionState, ...]
    memory_affect: tuple[NeuroRegionState, ...]
    action_selection: tuple[NeuroRegionState, ...]
    output_gates: tuple[str, ...]
    notes: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        active = _top_regions(
            tuple(self.sensory_relay)
            + tuple(self.cortical_processing)
            + tuple(self.memory_affect)
            + tuple(self.action_selection)
        )
        gates = ", ".join(self.output_gates) if self.output_gates else "geen output"
        path = " -> ".join(self.signal_path) if self.signal_path else "geen route"
        lane_text = _top_lanes(self.parallel_lanes)
        return (
            f"NeuroBrain mode={self.mode}, path={path}, lanes={lane_text}, "
            f"active={active}, gates={gates}."
        )


class NeuroBrainCore:
    """Brain-like software routing layer for Nova.

    This is a practical architecture inspired by human pathways:
    receptor/processors -> relay/gating -> primary cortex -> association and
    memory/affect -> action selection -> safe output gates.
    It is not a claim of biological consciousness.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings

    def process(
        self,
        regulated_inputs: Iterable[RegulatedInput],
        *,
        sensorium_mode: str = "",
        project_context_enabled: bool = False,
        project_context_broad: bool = False,
    ) -> NeuroBrainSnapshot:
        inputs = tuple(regulated_inputs)
        active_routes = _route_set(inputs)
        active_sources = _source_set(inputs)
        active_source_set = set(active_sources)
        max_priority = max((item.priority for item in inputs), default=0.0)
        has_safety = any(item.action_gate == "local_safety" or "safety" in item.routes for item in inputs)
        has_body = bool(active_routes & {"body_runtime", "sensorium", "sensor_array_processor"})
        has_brain = "brain" in active_routes

        sensory_relay = (
            _region(
                "brainstem_reticular_reflex",
                "arousal, reflex, local safety before model",
                0.90 if has_safety else max(0.18, max_priority * 0.45),
                active_sources,
                ("reflex", "thalamus", "body_runtime"),
                ("safety-first",) if has_safety else (),
            ),
            _region(
                "thalamus_relay",
                "sensory relay and gain control",
                max(0.22, max_priority),
                active_sources,
                ("primary_cortices", "association_cortex"),
                ("routes regulated before model",),
            ),
        )

        cortical_processing = (
            _region(
                "primary_visual_cortex",
                "vision features",
                _activation(active_sources, {"vision"}, max_priority),
                ("vision_processor",),
                ("association_cortex",),
            ),
            _region(
                "primary_auditory_cortex",
                "hearing and speech features",
                _activation(active_sources, {"hearing", "speech", "audio", "microphone"}, max_priority),
                ("hearing_processor", "speech_processor"),
                ("language_network", "association_cortex"),
            ),
            _region(
                "somatosensory_vestibular_cortex",
                "body, touch, posture and balance",
                0.70 if has_body else 0.12,
                ("body_processor", "sensor_array_processor"),
                ("body_schema", "cerebellum", "association_cortex"),
            ),
            _region(
                "association_cortex_workspace",
                "multimodal integration and working context",
                max(0.25, max_priority, 0.68 if has_brain else 0.0),
                tuple(sorted(active_routes)),
                ("prefrontal_cortex", "hippocampus", "basal_ganglia"),
            ),
            _region(
                "language_network",
                "spoken/typed language organization",
                0.75 if active_source_set & {"speech", "text"} else 0.18,
                ("speech_processor", "text_input_processor"),
                ("prefrontal_cortex", "response_gate"),
            ),
        )

        memory_affect = (
            _region(
                "hippocampus_memory_index",
                "bind recent input to local memory",
                0.70 if has_brain or "working_memory" in active_routes else 0.25,
                ("working_memory", "memory"),
                ("context", "sleep_consolidation"),
            ),
            _region(
                "amygdala_salience",
                "salience, safety and affect weighting",
                0.82 if has_safety else max(0.18, max_priority * 0.65),
                active_sources,
                ("attention", "guard"),
            ),
            _region(
                "hypothalamus_homeostasis",
                "energy, body state and rest pressure",
                0.55 if sensorium_mode in {"watch", "critical"} else 0.22,
                ("body_runtime",),
                ("sleep", "cooldown", "body_runtime"),
            ),
        )

        action_selection = (
            _region(
                "prefrontal_cortex",
                "goal context, planning and inhibition",
                0.78 if has_brain else max(0.22, max_priority * 0.55),
                ("association_cortex", "memory", "attention"),
                ("basal_ganglia", "language_network"),
                ("project_context=all",) if project_context_broad else (("project_context=focus",) if project_context_enabled else ()),
            ),
            _region(
                "basal_ganglia_action_gate",
                "select or suppress possible actions",
                0.70 if has_brain or has_safety else 0.28,
                ("prefrontal_cortex", "limbic_salience"),
                ("motor_gate", "response_gate", "system_gate"),
            ),
            _region(
                "cerebellum_predictive_calibration",
                "timing, calibration and body prediction",
                0.64 if has_body else 0.16,
                ("body_schema", "motor_copy"),
                ("motion_mixer", "error_correction"),
            ),
            _region(
                "motor_cortex_intent",
                "high-level movement intent only",
                0.48 if has_body and not has_safety else 0.10,
                ("basal_ganglia", "cerebellum"),
                ("robot_core_intent",),
                ("no raw pins",),
            ),
        )

        gates = _output_gates(inputs, project_context_enabled=project_context_enabled)
        mode = _mode(has_safety=has_safety, has_brain=has_brain, has_body=has_body, max_priority=max_priority)
        parallel_lanes = _parallel_signal_lanes(
            active_sources=active_sources,
            active_routes=active_routes,
            has_safety=has_safety,
            has_body=has_body,
            has_brain=has_brain,
            max_priority=max_priority,
            sensorium_mode=sensorium_mode,
            output_gates=gates,
        )
        signal_path = _active_signal_path(parallel_lanes)
        notes = (
            "LLM is only a swappable language/reasoning adapter.",
            "Local reflex/body gates stay below model latency.",
            "All signal lanes exist every tick; activation and output gates decide what is dominant.",
        )
        return NeuroBrainSnapshot(
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            mode=mode,
            signal_path=signal_path,
            parallel_lanes=parallel_lanes,
            sensory_relay=sensory_relay,
            cortical_processing=cortical_processing,
            memory_affect=memory_affect,
            action_selection=action_selection,
            output_gates=gates,
            notes=notes,
        )

    def write_snapshot(self, snapshot: NeuroBrainSnapshot) -> str:
        path = self.settings.neuro_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(snapshot.to_json() + "\n", encoding="utf-8")
        return f"Neuro brain-state geschreven: {path}"

    def status_text(self) -> str:
        state = "aan" if self.settings.neuro_brain_enabled else "uit"
        return f"neuro_brain={state}, state_path={self.settings.neuro_state_path}"

    def architecture_text(self) -> str:
        return "\n".join(
            [
                "Nova neuro-brain architectuur:",
                "1. protection: skull/meninges en vertebrae beschermen brain/spinal bus fysiek",
                "2. parallel lanes: input, nerve/bus, spinal reflex, brainstem, thalamus, cortex, memory/value, coordination, output lopen tegelijk",
                "3. processors/receptors: text, speech, hearing, vision, body, sensor_array, thought",
                "4. nerve/bus transport: limb/body signalen lopen via nerve map naar spinal cord",
                "5. spinal/brainstem: reflex, safety en arousal lokaal, niet via LLM",
                "6. thalamus_relay: signalen ordenen en gain/priority zetten",
                "7. primary cortices: visual, auditory/language, somatosensory/vestibular",
                "8. association workspace: multimodale context en working memory",
                "9. hippocampus/amygdala/hypothalamus: memory, salience, homeostasis",
                "10. prefrontal + basal ganglia + cerebellum: plan, selecteer, kalibreer",
                "11. output gates: response, memory, project, body, reflex; nooit raw hardware direct",
            ]
        )

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"map", "plan", "architecture", "architectuur"}:
            return self.architecture_text()
        if command in {"demo", "live", "tick", "read"}:
            event = build_input_event(
                source="text",
                kind="typed_request",
                payload={"text": "demo"},
                confidence=0.96,
                salience=0.62,
                tags=("request",),
            )
            regulated = RegulatedInput(
                event=event,
                status="routed",
                routes=("text_input_processor", "attention", "working_memory", "brain"),
                priority=0.62,
                reason="demo",
            )
            return self.process((regulated,)).context_text()
        if command in {"json", "snapshot"}:
            event = build_input_event(source="body", kind="runtime", payload={}, tags=("body",))
            regulated = RegulatedInput(
                event=event,
                status="routed",
                routes=("body_processor", "body_runtime", "sensorium"),
                priority=0.35,
                reason="demo",
                action_gate="body_runtime_only",
            )
            return self.process((regulated,)).to_json()
        return "Onbekend neuro commando. Gebruik: status, map, demo, json."


def build_neuro_brain_core(settings: Settings) -> NeuroBrainCore:
    return NeuroBrainCore(settings=settings)


def _region(
    key: str,
    role: str,
    activation: float,
    inputs: Iterable[str],
    outputs: Iterable[str],
    notes: Iterable[str] = (),
) -> NeuroRegionState:
    return NeuroRegionState(
        key=key,
        role=role,
        activation=_clamp(activation),
        inputs=tuple(str(item) for item in inputs if str(item).strip()),
        outputs=tuple(str(item) for item in outputs if str(item).strip()),
        notes=tuple(str(item) for item in notes if str(item).strip()),
    )


def _route_set(inputs: tuple[RegulatedInput, ...]) -> set[str]:
    routes: set[str] = set()
    for item in inputs:
        routes.update(item.routes)
    return routes


def _source_set(inputs: tuple[RegulatedInput, ...]) -> tuple[str, ...]:
    return tuple(sorted({item.event.source for item in inputs if item.event.source}))


def _activation(active_sources: Iterable[str], wanted: set[str], priority: float) -> float:
    return max(0.12, priority) if set(active_sources) & wanted else 0.08


def _output_gates(
    inputs: tuple[RegulatedInput, ...],
    *,
    project_context_enabled: bool,
) -> tuple[str, ...]:
    routes = _route_set(inputs)
    gates: list[str] = []
    if "brain" in routes:
        gates.append("response_gate")
    if "working_memory" in routes:
        gates.append("memory_gate")
    if project_context_enabled or "project_context" in routes:
        gates.append("project_gate")
    if "body_runtime" in routes:
        gates.append("body_runtime_gate")
    if "reflex" in routes or "safety" in routes:
        gates.append("reflex_gate")
    return tuple(dict.fromkeys(gates))


def _parallel_signal_lanes(
    *,
    active_sources: tuple[str, ...],
    active_routes: set[str],
    has_safety: bool,
    has_body: bool,
    has_brain: bool,
    max_priority: float,
    sensorium_mode: str,
    output_gates: tuple[str, ...],
) -> tuple[SignalLaneState, ...]:
    source_set = set(active_sources)
    has_sensory = bool(source_set & {"vision", "hearing", "speech", "audio", "microphone", "text", "thought", "body"})
    body_like = has_body or bool(active_routes & {"body_runtime", "sensorium", "sensor_array_processor"})
    watch_state = sensorium_mode in {"watch", "critical", "safe_stop"}
    has_output = bool(output_gates)
    return (
        _lane(
            "input_receptor",
            "all receptors/processors are listening",
            max(0.10, max_priority if has_sensory or body_like else 0.12),
            active_sources or ("idle",),
            ("nerve_transport", "thalamus_router"),
            "open",
        ),
        _lane(
            "nerve_transport",
            "body/limb signals move over nerve map and input bus",
            _max_if(0.12, (has_safety, 0.88), (body_like, 0.72), (has_sensory, 0.22)),
            ("body_processor", "nerve_map", "sensorium"),
            ("spinal_reflex_branch", "brainstem_arrival"),
            "open",
        ),
        _lane(
            "spinal_reflex_branch",
            "fast local protective branch stays awake beside cognition",
            _max_if(0.14, (has_safety, 0.95), (body_like and watch_state, 0.52), (body_like, 0.38)),
            ("spinal_cord", "body_runtime", "reflex"),
            ("safe_stop", "body_runtime_gate", "brainstem_arrival"),
            "local_safety" if has_safety else "standby",
        ),
        _lane(
            "brainstem_arrival",
            "runtime backbone keeps arousal and body handoff alive",
            _max_if(0.20, (has_safety, 0.90), (body_like, 0.58), (has_sensory, max_priority * 0.50)),
            ("medulla", "pons", "midbrain", "watchdog"),
            ("thalamus_router", "arousal_hint"),
            "local_runtime",
        ),
        _lane(
            "thalamus_router",
            "routes every useful signal toward the right processor",
            max(0.22, max_priority),
            active_sources or ("background",),
            ("primary_cortices", "attention_focus", "context_packet"),
            "attention_gate",
        ),
        _lane(
            "cortex_processing",
            "slow conscious interpretation and planning lane",
            _max_if(0.18, (has_brain, 0.78), (has_sensory, max(0.46, max_priority * 0.85)), (body_like, 0.54)),
            tuple(sorted(active_routes)) or ("background_context",),
            ("plan", "spoken_answer", "self_check"),
            "cognitive_gate",
        ),
        _lane(
            "memory_value",
            "hippocampus/amygdala/hypothalamus bind relevance, learning and body value",
            _max_if(
                0.18,
                ("working_memory" in active_routes, 0.68),
                (has_brain, 0.66),
                (has_safety, 0.72),
                (body_like, 0.58),
                (has_sensory, max_priority * 0.60),
            ),
            ("memory", "salience", "homeostasis"),
            ("continuity_context", "guard", "rest_pressure"),
            "memory_value_gate",
        ),
        _lane(
            "coordination",
            "cerebellum/midbrain balance and timing lane",
            _max_if(0.16, (body_like, 0.66), (has_safety, 0.54), (has_sensory, 0.24)),
            ("body_schema", "motion_copy", "balance"),
            ("motion_mixer", "error_correction", "posture_hint"),
            "motion_gate",
        ),
        _lane(
            "output_action",
            "only gated outputs leave the brain map",
            _max_if(0.18, (has_output, 0.70), (has_safety, 0.82), (body_like, 0.52)),
            output_gates or ("none",),
            ("voice_output", "memory_write", "body_runtime", "system_gate"),
            ",".join(output_gates) if output_gates else "closed",
        ),
    )


def _active_signal_path(lanes: tuple[SignalLaneState, ...]) -> tuple[str, ...]:
    active = [lane.key for lane in lanes if lane.activation >= 0.35]
    if active:
        return tuple(active)
    return tuple(lane.key for lane in lanes if lane.key in {"input_receptor", "thalamus_router"})


def _lane(
    key: str,
    role: str,
    activation: float,
    inputs: Iterable[str],
    outputs: Iterable[str],
    gate: str,
) -> SignalLaneState:
    return SignalLaneState(
        key=key,
        role=role,
        activation=_clamp(activation),
        inputs=tuple(str(item) for item in inputs if str(item).strip()),
        outputs=tuple(str(item) for item in outputs if str(item).strip()),
        gate=gate,
    )


def _max_if(default: float, *pairs: tuple[bool, float]) -> float:
    value = default
    for condition, candidate in pairs:
        if condition:
            value = max(value, candidate)
    return value


def _mode(*, has_safety: bool, has_brain: bool, has_body: bool, max_priority: float) -> str:
    if has_safety:
        return "protective_reflex"
    if has_brain and has_body:
        return "embodied_cognition"
    if has_brain:
        return "focused_cognition"
    if has_body:
        return "body_monitoring"
    if max_priority > 0.0:
        return "background_processing"
    return "idle"


def _top_regions(regions: tuple[NeuroRegionState, ...], *, limit: int = 5) -> str:
    selected = sorted(regions, key=lambda item: item.activation, reverse=True)[:limit]
    return ",".join(f"{item.key}:{item.activation:.2f}" for item in selected)


def _top_lanes(lanes: tuple[SignalLaneState, ...], *, limit: int = 5) -> str:
    selected = sorted(lanes, key=lambda item: item.activation, reverse=True)[:limit]
    return ",".join(f"{item.key}:{item.activation:.2f}" for item in selected)


def _clamp(value: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0
