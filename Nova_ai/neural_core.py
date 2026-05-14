from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .config import Settings
from .input_event_core import build_input_event
from .input_regulator_core import RegulatedInput
from .memory import MemoryItem, is_training_artifact_memory, is_training_artifact_text


@dataclass(frozen=True)
class NeuralNeuronState:
    key: str
    label: str
    kind: str
    activation: float
    threshold: float
    tags: tuple[str, ...]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class NeuralSynapseState:
    source: str
    target: str
    weight: float
    uses: int
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ActionPotential:
    created_at: str
    source: str
    target: str
    strength: float
    gate: str


@dataclass(frozen=True)
class NeuralSnapshot:
    created_at: str
    mode: str
    neuron_count: int
    synapse_count: int
    fired_count: int
    average_activation: float
    active_neurons: tuple[NeuralNeuronState, ...]
    action_potentials: tuple[ActionPotential, ...]
    new_neurons: tuple[str, ...]
    strengthened_synapses: tuple[str, ...]
    output_gates: tuple[str, ...]
    notes: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        active = ", ".join(f"{item.key}:{item.activation:.2f}" for item in self.active_neurons[:6])
        if not active:
            active = "geen actieve neuronen"
        gates = ", ".join(self.output_gates) if self.output_gates else "geen output"
        return (
            f"NeuralCore mode={self.mode}, neurons={self.neuron_count}, synapses={self.synapse_count}, "
            f"fired={self.fired_count}, avg={self.average_activation:.2f}, active={active}, gates={gates}."
        )


class NeuralCore:
    """Small local plastic neural layer.

    This is Nova's trainable software tissue: nodes, synapses, action potentials,
    decay and Hebbian reinforcement. It does not replace the LLM; it gives the
    core local associative state that can grow over time.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.path = settings.neural_state_path
        self._lock = threading.RLock()
        self._neurons: dict[str, NeuralNeuronState] = {}
        self._synapses: dict[tuple[str, str], NeuralSynapseState] = {}
        self._state_sanitized_on_load = False
        if not self._load_state():
            self._seed_network()

    def process(
        self,
        regulated_inputs: Iterable[RegulatedInput],
        *,
        memories: Iterable[MemoryItem] = (),
    ) -> NeuralSnapshot:
        with self._lock:
            if not self.settings.neural_core_enabled:
                return NeuralSnapshot(
                    created_at=_now(),
                    mode="disabled",
                    neuron_count=len(self._neurons),
                    synapse_count=len(self._synapses),
                    fired_count=0,
                    average_activation=0.0,
                    active_neurons=(),
                    action_potentials=(),
                    new_neurons=(),
                    strengthened_synapses=(),
                    output_gates=(),
                    notes=("neural core disabled",),
                )

            inputs = tuple(regulated_inputs)
            new_neurons: list[str] = []
            strengthened: list[str] = []

            for item in inputs:
                self._stimulate_input(item, new_neurons=new_neurons, strengthened=strengthened)

            for memory in tuple(memories)[:10]:
                self._bind_memory(memory, new_neurons=new_neurons, strengthened=strengthened)

            potentials = self._propagate(strengthened=strengthened)
            active = self._active_neurons()
            snapshot = NeuralSnapshot(
                created_at=_now(),
                mode=_mode(inputs=inputs, potentials=potentials, new_neurons=new_neurons),
                neuron_count=len(self._neurons),
                synapse_count=len(self._synapses),
                fired_count=len(potentials),
                average_activation=_average_activation(self._neurons.values()),
                active_neurons=active,
                action_potentials=tuple(potentials[:30]),
                new_neurons=tuple(dict.fromkeys(new_neurons)),
                strengthened_synapses=tuple(dict.fromkeys(strengthened))[:30],
                output_gates=_output_gates(potentials),
                notes=(
                    "Software-neurons grow from repeated input, tags and memory keys.",
                    "Action potentials are local activation events, not raw motor commands.",
                ),
            )
            self._decay()
            return snapshot

    def write_snapshot(self, snapshot: NeuralSnapshot) -> str:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "updated_at": _now(),
                "last_snapshot": asdict(snapshot),
                "neurons": [asdict(item) for item in sorted(self._neurons.values(), key=lambda item: item.key)],
                "synapses": [asdict(item) for item in sorted(self._synapses.values(), key=lambda item: (item.source, item.target))],
            }
            self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return f"Neural network-state geschreven: {self.path}"

    def purge_training_artifacts(self) -> int:
        with self._lock:
            removed = self._drop_training_artifacts()
            should_write = bool(removed or self._state_sanitized_on_load)
            if not should_write:
                return 0
            snapshot = NeuralSnapshot(
                created_at=_now(),
                mode="sanitized",
                neuron_count=len(self._neurons),
                synapse_count=len(self._synapses),
                fired_count=0,
                average_activation=_average_activation(self._neurons.values()),
                active_neurons=self._active_neurons(),
                action_potentials=(),
                new_neurons=(),
                strengthened_synapses=(),
                output_gates=(),
                notes=(f"{removed} training/runtime-artifact neural entries verwijderd.",),
            )
            self.write_snapshot(snapshot)
            self._state_sanitized_on_load = False
            return removed

    def status_text(self) -> str:
        with self._lock:
            state = "aan" if self.settings.neural_core_enabled else "uit"
            return (
                f"neural_core={state}, neurons={len(self._neurons)}, synapses={len(self._synapses)}, "
                f"learning_rate={self.settings.neural_learning_rate:g}, decay={self.settings.neural_decay:g}, "
                f"state_path={self.path}"
            )

    def latest_context_text(self) -> str:
        if not self.path.exists():
            return self.status_text()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            snapshot = data.get("last_snapshot", {})
        except (OSError, json.JSONDecodeError):
            return self.status_text()
        if not isinstance(snapshot, dict):
            return self.status_text()
        mode = str(snapshot.get("mode", "unknown"))
        fired = int(snapshot.get("fired_count", 0) or 0)
        neurons = int(snapshot.get("neuron_count", len(self._neurons)) or 0)
        synapses = int(snapshot.get("synapse_count", len(self._synapses)) or 0)
        gates = snapshot.get("output_gates", [])
        gate_text = ",".join(str(item) for item in gates) if isinstance(gates, list) and gates else "geen output"
        return f"NeuralCore last mode={mode}, neurons={neurons}, synapses={synapses}, fired={fired}, gates={gate_text}."

    def architecture_text(self) -> str:
        return "\n".join(
            [
                "Nova neural core:",
                "1. receptors: text, speech, hearing, vision, body, thought, memory",
                "2. primary cortex nodes: language, auditory, visual, somatosensory",
                "3. workspace: multimodal association",
                "4. hippocampus/amygdala/prefrontal nodes: memory, salience, planning",
                "5. basal ganglia gates: response, memory, project, body-intent",
                "6. plasticity: new concept-neurons plus Hebbian synapse strengthening",
                "7. decay: activation fades so stale signals do not stay dominant",
            ]
        )

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"map", "plan", "architecture", "architectuur"}:
            return self.architecture_text()
        if command in {"read", "latest", "last"}:
            return self.latest_context_text()
        if command in {"demo", "tick", "live"}:
            event = build_input_event(
                source="text",
                kind="typed_request",
                payload={"text": "Nova neural demo leert taal actie geheugen"},
                confidence=0.95,
                salience=0.65,
                tags=("request", "neural", "memory"),
            )
            regulated = RegulatedInput(
                event=event,
                status="routed",
                routes=("text_input_processor", "attention", "working_memory", "brain"),
                priority=0.65,
                reason="neural demo",
            )
            snapshot = self.process((regulated,))
            self.write_snapshot(snapshot)
            return snapshot.context_text()
        if command in {"json", "snapshot"}:
            event = build_input_event(source="thought", kind="summary", payload={"text": "neural snapshot"})
            regulated = RegulatedInput(
                event=event,
                status="routed",
                routes=("thought_processor", "working_memory"),
                priority=0.35,
                reason="neural snapshot",
            )
            snapshot = self.process((regulated,))
            self.write_snapshot(snapshot)
            return snapshot.to_json()
        return "Onbekend neural commando. Gebruik: status, map, demo, json, read."

    def _seed_network(self) -> None:
        for key, label, kind, threshold, tags in _SEED_NEURONS:
            self._ensure_neuron(key, label=label, kind=kind, threshold=threshold, tags=tags)
        for source, target, weight in _SEED_SYNAPSES:
            self._ensure_synapse(source, target, weight=weight)

    def _stimulate_input(
        self,
        item: RegulatedInput,
        *,
        new_neurons: list[str],
        strengthened: list[str],
    ) -> None:
        event = item.event
        source_node = f"receptor:{event.source}"
        if self._ensure_neuron(
            source_node,
            label=f"{event.source} receptor",
            kind="receptor",
            threshold=0.30,
            tags=(event.source,),
        ):
            new_neurons.append(source_node)
        stimulus = max(item.priority, event.salience, event.confidence * 0.35)
        self._add_activation(source_node, stimulus)

        route_targets = _route_targets(item.routes)
        for target in route_targets:
            self._ensure_synapse(source_node, target, weight=0.42)
            self._add_activation(target, stimulus * 0.18)

        for tag in event.tags[:8]:
            concept = _concept_key(tag)
            if self._ensure_concept(concept, label=tag, tags=("tag", tag)):
                new_neurons.append(concept)
            self._connect_concept(source_node, concept, strengthened=strengthened)
            self._add_activation(concept, stimulus * 0.65)

        for token in _extract_tokens(_event_text(event))[:8]:
            concept = _concept_key(token)
            if self._ensure_concept(concept, label=token, tags=("token",)):
                new_neurons.append(concept)
            self._connect_concept(source_node, concept, strengthened=strengthened)
            self._add_activation(concept, stimulus * 0.55)

        if item.action_gate == "local_safety":
            self._add_activation("limbic:amygdala", 0.70)
            self._add_activation("gate:reflex", 0.80)
        elif "brain" in item.routes:
            self._add_activation("cortex:prefrontal", 0.48)
            self._add_activation("gate:response", 0.35)

    def _bind_memory(
        self,
        memory: MemoryItem,
        *,
        new_neurons: list[str],
        strengthened: list[str],
    ) -> None:
        if is_training_artifact_memory(memory):
            return
        key = _memory_key(memory.key)
        if self._ensure_concept(key, label=memory.key, tags=("memory", memory.source)):
            new_neurons.append(key)
        self._ensure_synapse("memory:hippocampus", key, weight=0.45)
        self._ensure_synapse(key, "cortex:prefrontal", weight=0.35)
        self._add_activation(key, 0.18)
        for token in _extract_tokens(f"{memory.key} {memory.value}")[:4]:
            concept = _concept_key(token)
            if self._ensure_concept(concept, label=token, tags=("memory_token",)):
                new_neurons.append(concept)
            self._ensure_synapse(key, concept, weight=0.30)
            self._strengthen(key, concept, strengthened=strengthened)

    def _connect_concept(self, source_node: str, concept: str, *, strengthened: list[str]) -> None:
        for target, weight in (
            (concept, 0.42),
            ("workspace:association", 0.34),
            ("memory:hippocampus", 0.28),
        ):
            self._ensure_synapse(source_node, target, weight=weight)
            self._strengthen(source_node, target, strengthened=strengthened)
        self._ensure_synapse(concept, "workspace:association", weight=0.34)
        self._ensure_synapse(concept, "memory:hippocampus", weight=0.24)
        self._strengthen(concept, "workspace:association", strengthened=strengthened)

    def _propagate(self, *, strengthened: list[str]) -> list[ActionPotential]:
        potentials: list[ActionPotential] = []
        for _step in range(3):
            increments: dict[str, float] = {}
            for synapse in tuple(self._synapses.values()):
                source = self._neurons.get(synapse.source)
                target = self._neurons.get(synapse.target)
                if not source or not target or source.activation < source.threshold:
                    continue
                strength = source.activation * synapse.weight
                if strength < 0.10:
                    continue
                increments[synapse.target] = increments.get(synapse.target, 0.0) + strength * 0.46
                potentials.append(
                    ActionPotential(
                        created_at=_now(),
                        source=synapse.source,
                        target=synapse.target,
                        strength=_clamp(strength),
                        gate=_gate_for(synapse.target),
                    )
                )
                if target.activation >= target.threshold * 0.60:
                    self._strengthen(synapse.source, synapse.target, strengthened=strengthened)

            if not increments:
                break
            for target, value in increments.items():
                self._add_activation(target, value)
        return sorted(potentials, key=lambda item: item.strength, reverse=True)

    def _active_neurons(self) -> tuple[NeuralNeuronState, ...]:
        active = [item for item in self._neurons.values() if item.activation >= 0.08]
        return tuple(sorted(active, key=lambda item: (-item.activation, item.key))[:24])

    def _decay(self) -> None:
        decay = _clamp(self.settings.neural_decay)
        for key, neuron in tuple(self._neurons.items()):
            self._neurons[key] = replace(
                neuron,
                activation=_clamp(neuron.activation * decay),
                updated_at=_now(),
            )

    def _add_activation(self, key: str, value: float) -> None:
        neuron = self._neurons.get(key)
        if not neuron:
            return
        self._neurons[key] = replace(
            neuron,
            activation=_clamp(neuron.activation + value),
            updated_at=_now(),
        )

    def _ensure_concept(self, key: str, *, label: str, tags: tuple[str, ...]) -> bool:
        if key in self._neurons:
            return False
        if key.startswith("concept:") and _concept_count(self._neurons) >= self.settings.neural_max_concepts:
            return False
        return self._ensure_neuron(
            key,
            label=label,
            kind="concept",
            threshold=0.44,
            tags=tags,
        )

    def _ensure_neuron(
        self,
        key: str,
        *,
        label: str,
        kind: str,
        threshold: float,
        tags: tuple[str, ...] = (),
        activation: float = 0.0,
    ) -> bool:
        if key in self._neurons:
            return False
        timestamp = _now()
        self._neurons[key] = NeuralNeuronState(
            key=key,
            label=label,
            kind=kind,
            activation=_clamp(activation),
            threshold=max(0.05, min(0.95, float(threshold))),
            tags=tuple(tag for tag in tags if tag),
            created_at=timestamp,
            updated_at=timestamp,
        )
        return True

    def _ensure_synapse(self, source: str, target: str, *, weight: float) -> bool:
        if source not in self._neurons or target not in self._neurons:
            return False
        key = (source, target)
        if key in self._synapses:
            return False
        timestamp = _now()
        self._synapses[key] = NeuralSynapseState(
            source=source,
            target=target,
            weight=_clamp(weight),
            uses=0,
            created_at=timestamp,
            updated_at=timestamp,
        )
        return True

    def _strengthen(self, source: str, target: str, *, strengthened: list[str]) -> None:
        synapse = self._synapses.get((source, target))
        if not synapse:
            return
        source_activation = self._neurons.get(source).activation if self._neurons.get(source) else 0.0
        target_activation = self._neurons.get(target).activation if self._neurons.get(target) else 0.0
        delta = self.settings.neural_learning_rate * max(0.12, min(source_activation, target_activation, 1.0))
        self._synapses[(source, target)] = replace(
            synapse,
            weight=max(0.01, min(1.0, synapse.weight + delta)),
            uses=synapse.uses + 1,
            updated_at=_now(),
        )
        strengthened.append(f"{source}->{target}")

    def _load_state(self) -> bool:
        if not self.path.exists():
            return False
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(data, dict):
            return False
        neurons = data.get("neurons", [])
        synapses = data.get("synapses", [])
        if not isinstance(neurons, list) or not isinstance(synapses, list):
            return False
        try:
            for row in neurons:
                if not isinstance(row, dict):
                    continue
                state = NeuralNeuronState(
                    key=str(row["key"]),
                    label=str(row.get("label", row["key"])),
                    kind=str(row.get("kind", "concept")),
                    activation=_clamp(float(row.get("activation", 0.0))),
                    threshold=max(0.05, min(0.95, float(row.get("threshold", 0.44)))),
                    tags=tuple(str(tag) for tag in row.get("tags", []) if str(tag).strip()),
                    created_at=str(row.get("created_at", _now())),
                    updated_at=str(row.get("updated_at", _now())),
                )
                self._neurons[state.key] = state
            for row in synapses:
                if not isinstance(row, dict):
                    continue
                state = NeuralSynapseState(
                    source=str(row["source"]),
                    target=str(row["target"]),
                    weight=_clamp(float(row.get("weight", 0.1))),
                    uses=int(row.get("uses", 0) or 0),
                    created_at=str(row.get("created_at", _now())),
                    updated_at=str(row.get("updated_at", _now())),
                )
                if state.source in self._neurons and state.target in self._neurons:
                    self._synapses[(state.source, state.target)] = state
        except (KeyError, TypeError, ValueError):
            self._neurons.clear()
            self._synapses.clear()
            return False
        self._state_sanitized_on_load = self._drop_training_artifacts() > 0
        return bool(self._neurons)

    def _drop_training_artifacts(self) -> int:
        artifact_keys = {
            key
            for key, neuron in self._neurons.items()
            if _is_training_artifact_neuron(neuron) or _is_runtime_noise_neuron(neuron)
        }
        if not artifact_keys:
            return 0
        for key in artifact_keys:
            self._neurons.pop(key, None)
        before_synapses = len(self._synapses)
        self._synapses = {
            key: synapse
            for key, synapse in self._synapses.items()
            if synapse.source not in artifact_keys
            and synapse.target not in artifact_keys
            and not is_training_artifact_text(f"{synapse.source} {synapse.target}")
        }
        return len(artifact_keys) + before_synapses - len(self._synapses)


def build_neural_core(settings: Settings) -> NeuralCore:
    return NeuralCore(settings=settings)


_SEED_NEURONS: tuple[tuple[str, str, str, float, tuple[str, ...]], ...] = (
    ("receptor:text", "typed text receptor", "receptor", 0.30, ("text",)),
    ("receptor:speech", "spoken language receptor", "receptor", 0.30, ("speech",)),
    ("receptor:hearing", "ambient hearing receptor", "receptor", 0.34, ("hearing",)),
    ("receptor:vision", "vision receptor", "receptor", 0.34, ("vision",)),
    ("receptor:body", "body receptor", "receptor", 0.34, ("body",)),
    ("receptor:thought", "thought receptor", "receptor", 0.34, ("thought",)),
    ("receptor:memory", "memory receptor", "receptor", 0.34, ("memory",)),
    ("cortex:language", "language cortex", "cortex", 0.42, ("language",)),
    ("cortex:auditory", "auditory cortex", "cortex", 0.42, ("audio",)),
    ("cortex:visual", "visual cortex", "cortex", 0.42, ("vision",)),
    ("cortex:somatosensory", "somatosensory cortex", "cortex", 0.42, ("body",)),
    ("workspace:association", "association workspace", "workspace", 0.45, ("workspace",)),
    ("memory:hippocampus", "hippocampus memory index", "memory", 0.40, ("memory",)),
    ("limbic:amygdala", "amygdala salience", "limbic", 0.40, ("salience", "safety")),
    ("cortex:prefrontal", "prefrontal planning", "cortex", 0.46, ("planning",)),
    ("gate:basal_ganglia", "basal ganglia action gate", "gate", 0.44, ("selection",)),
    ("gate:response", "speech response gate", "gate", 0.50, ("speech",)),
    ("gate:memory", "memory write gate", "gate", 0.48, ("memory",)),
    ("gate:project", "project inspection gate", "gate", 0.50, ("project",)),
    ("gate:body", "body intent gate", "gate", 0.56, ("body",)),
    ("gate:reflex", "reflex safety gate", "gate", 0.36, ("safety",)),
)


_SEED_SYNAPSES: tuple[tuple[str, str, float], ...] = (
    ("receptor:text", "cortex:language", 0.55),
    ("receptor:speech", "cortex:language", 0.54),
    ("receptor:hearing", "cortex:auditory", 0.48),
    ("receptor:vision", "cortex:visual", 0.48),
    ("receptor:body", "cortex:somatosensory", 0.50),
    ("receptor:thought", "workspace:association", 0.42),
    ("receptor:memory", "memory:hippocampus", 0.45),
    ("cortex:language", "workspace:association", 0.48),
    ("cortex:auditory", "workspace:association", 0.42),
    ("cortex:visual", "workspace:association", 0.42),
    ("cortex:somatosensory", "workspace:association", 0.42),
    ("workspace:association", "memory:hippocampus", 0.38),
    ("workspace:association", "limbic:amygdala", 0.30),
    ("workspace:association", "cortex:prefrontal", 0.48),
    ("memory:hippocampus", "cortex:prefrontal", 0.36),
    ("limbic:amygdala", "gate:basal_ganglia", 0.46),
    ("cortex:prefrontal", "gate:basal_ganglia", 0.50),
    ("gate:basal_ganglia", "gate:response", 0.46),
    ("gate:basal_ganglia", "gate:memory", 0.38),
    ("gate:basal_ganglia", "gate:project", 0.32),
    ("gate:basal_ganglia", "gate:body", 0.28),
    ("limbic:amygdala", "gate:reflex", 0.65),
)


def _route_targets(routes: Iterable[str]) -> tuple[str, ...]:
    route_set = set(routes)
    targets: list[str] = []
    if route_set & {"text_input_processor", "speech_processor"}:
        targets.append("cortex:language")
    if route_set & {"hearing_processor"}:
        targets.append("cortex:auditory")
    if route_set & {"vision_processor"}:
        targets.append("cortex:visual")
    if route_set & {"body_processor", "body_runtime", "sensor_array_processor"}:
        targets.append("cortex:somatosensory")
    if route_set & {"working_memory", "memory"}:
        targets.append("memory:hippocampus")
    if route_set & {"attention", "brain"}:
        targets.append("workspace:association")
    if route_set & {"project_context"}:
        targets.append("gate:project")
    if route_set & {"safety", "reflex"}:
        targets.extend(("limbic:amygdala", "gate:reflex"))
    return tuple(dict.fromkeys(targets))


def _event_text(event: object) -> str:
    payload = getattr(event, "payload", {})
    if not isinstance(payload, dict):
        return ""
    for key in ("text", "transcript", "summary", "message"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return " ".join(str(value) for value in payload.values() if isinstance(value, (str, int, float)))


def _extract_tokens(text: str) -> list[str]:
    stopwords = {
        "als",
        "dat",
        "een",
        "het",
        "hoe",
        "jij",
        "kan",
        "met",
        "niet",
        "nova",
        "wat",
        "voor",
        "naar",
        "mijn",
        "haar",
        "zijn",
        "the",
        "and",
        "you",
    }
    seen: dict[str, None] = {}
    for token in re.findall(r"[A-Za-z0-9_]{3,}", text.lower()):
        if token in stopwords:
            continue
        if not re.search(r"[a-z]", token):
            continue
        seen[token[:48]] = None
    return list(seen)


def _concept_key(value: str) -> str:
    return f"concept:{_safe_key(value)}"


def _memory_key(value: str) -> str:
    return f"memory:{_safe_key(value)}"


def _is_training_artifact_neuron(neuron: NeuralNeuronState) -> bool:
    haystack = " ".join(
        (
            neuron.key,
            neuron.label,
            " ".join(neuron.tags),
        )
    )
    return is_training_artifact_text(haystack) or "codex_manual_training" in haystack.lower()


def _is_runtime_noise_neuron(neuron: NeuralNeuronState) -> bool:
    if not neuron.key.startswith("concept:"):
        return False
    label = neuron.label.strip().lower()
    if label and not re.search(r"[a-z]", label):
        return True
    key_value = neuron.key.removeprefix("concept:").strip().lower()
    return bool(key_value and not re.search(r"[a-z]", key_value))


def _safe_key(value: str) -> str:
    key = re.sub(r"[^a-z0-9_:-]+", "_", value.lower()).strip("_")
    return key[:64] or "unknown"


def _concept_count(neurons: dict[str, NeuralNeuronState]) -> int:
    return sum(1 for key in neurons if key.startswith("concept:"))


def _output_gates(potentials: Iterable[ActionPotential]) -> tuple[str, ...]:
    gates = [item.target for item in potentials if item.target.startswith("gate:")]
    return tuple(dict.fromkeys(gates))


def _gate_for(target: str) -> str:
    if target == "gate:reflex":
        return "local_safety"
    if target == "gate:body":
        return "body_runtime_only"
    if target.startswith("gate:"):
        return "cognitive_gate"
    return "internal"


def _mode(
    *,
    inputs: tuple[RegulatedInput, ...],
    potentials: tuple[ActionPotential, ...] | list[ActionPotential],
    new_neurons: list[str],
) -> str:
    if any(item.action_gate == "local_safety" for item in inputs):
        return "protective_reflex"
    if new_neurons:
        return "plastic_learning"
    if potentials:
        return "active_network"
    return "idle_decay"


def _average_activation(neurons: Iterable[NeuralNeuronState]) -> float:
    values = [item.activation for item in neurons]
    if not values:
        return 0.0
    return sum(values) / len(values)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clamp(value: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0
