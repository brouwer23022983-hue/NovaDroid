from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from .attention_core import AttentionDecision
from .config import Settings
from .memory import MemoryItem
from .module_core import ModuleSnapshot


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _short(text: str, limit: int = 180) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


@dataclass(frozen=True)
class CognitiveRegionState:
    key: str
    role: str
    activation: float
    summary: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class CognitiveSnapshot:
    created_at: str
    mode: str
    working_memory: CognitiveRegionState
    long_term_memory: CognitiveRegionState
    prefrontal_cortex: CognitiveRegionState
    attention: CognitiveRegionState
    sensorium: CognitiveRegionState
    emotion_value: CognitiveRegionState
    basal_ganglia: CognitiveRegionState
    language_network: CognitiveRegionState
    selected_action: str
    confidence: float
    weights: dict[str, float]
    notes: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        rows = (
            f"werkgeheugen={self.working_memory.summary}",
            f"langetermijn={self.long_term_memory.summary}",
            f"prefrontaal={self.prefrontal_cortex.summary}",
            f"aandacht={self.attention.summary}",
            f"sensoriek={self.sensorium.summary}",
            f"waarde={self.emotion_value.summary}",
            f"basal_ganglia={self.basal_ganglia.summary}",
            f"taalnetwerk={self.language_network.summary}",
        )
        return (
            f"CognitiveCore mode={self.mode}, actie={self.selected_action}, "
            f"confidence={self.confidence:.2f}. " + " | ".join(rows)
        )


@dataclass(frozen=True)
class CognitiveTrainingExample:
    prompt: str
    answer: str = ""
    source: str = "unknown"
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class CognitiveTrainingReport:
    created_at: str
    examples_seen: int
    weights_path: str
    training_log_path: str
    weights: dict[str, float]
    strongest_updates: tuple[str, ...]

    def summary_text(self) -> str:
        updates = ", ".join(self.strongest_updates[:8]) if self.strongest_updates else "geen updates"
        return (
            f"cognitive-training examples={self.examples_seen}, "
            f"weights={self.weights_path}, updates={updates}"
        )


DEFAULT_WEIGHTS: dict[str, float] = {
    "working_memory_hold": 0.62,
    "long_term_memory_gain": 0.58,
    "prefrontal_planning": 0.64,
    "prefrontal_inhibition": 0.68,
    "attention_user_goal": 0.72,
    "attention_sensorium_gain": 0.55,
    "emotion_value_salience": 0.57,
    "basal_action_select": 0.61,
    "basal_action_block": 0.66,
    "language_directness": 0.70,
    "language_warmth": 0.52,
    "reasoning_depth": 0.58,
    "project_autonomy": 0.60,
}


class CognitiveCore:
    """Practical cognitive bridge between Nova's modules and the answer adapter.

    This is not a biological brain simulation. It is a small local control layer
    that maps the requested brain-like functions to explicit software state:
    working memory, long-term memory, prefrontal planning/inhibition, attention,
    sensorium, value, basal-ganglia action gating and language organization.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.weights_path = settings.cognitive_weights_path
        self.state_path = settings.cognitive_state_path
        self.training_log_path = settings.cognitive_training_log_path
        self._lock = threading.RLock()
        self.weights = _load_weights(self.weights_path)
        self.latest_snapshot: CognitiveSnapshot | None = None

    def process(
        self,
        *,
        user_text: str,
        memories: Iterable[MemoryItem],
        module_snapshot: ModuleSnapshot,
        sensorium_snapshot: object,
        android_brain_snapshot: object,
        attention_decision: AttentionDecision,
        neuro_snapshot: object | None = None,
        neural_snapshot: object | None = None,
    ) -> CognitiveSnapshot:
        with self._lock:
            if not self.settings.cognitive_core_enabled:
                snapshot = _disabled_snapshot(self.weights)
                self.latest_snapshot = snapshot
                return snapshot

            memory_items = tuple(memories)
            module_state = module_snapshot.state
            sensorium_mode = str(getattr(sensorium_snapshot, "mode", "unknown") or "unknown")
            modalities = tuple(getattr(sensorium_snapshot, "modalities", ()) or ())
            sensor_focus = tuple(getattr(sensorium_snapshot, "attention_focus", ()) or ())
            android_mode = str(getattr(android_brain_snapshot, "mode", "") or "")
            neuro_mode = str(getattr(neuro_snapshot, "mode", "") or "")
            neural_mode = str(getattr(neural_snapshot, "mode", "") or "")

            intent = _intent_label(user_text)
            working_items = _working_memory_items(
                user_text=user_text,
                intent=intent,
                memories=memory_items,
                module_snapshot=module_snapshot,
                sensorium_mode=sensorium_mode,
                attention_decision=attention_decision,
            )
            memory_summary = _memory_summary(memory_items)
            sensory_summary = _sensorium_summary(sensorium_mode, sensor_focus, modalities)
            value_summary = _value_summary(module_state, sensorium_mode)
            plan = _prefrontal_plan(
                user_text=user_text,
                intent=intent,
                module_snapshot=module_snapshot,
                attention_decision=attention_decision,
                sensorium_mode=sensorium_mode,
            )
            selected_action = _select_action(
                user_text=user_text,
                intent=intent,
                module_snapshot=module_snapshot,
                sensorium_mode=sensorium_mode,
                attention_decision=attention_decision,
            )

            focus_activation = _clamp(
                (attention_decision.project_salience * self.weights["attention_user_goal"])
                + (len(memory_items[:6]) / 12.0 * self.weights["long_term_memory_gain"])
                + (_sensorium_gain(sensorium_mode, modalities) * self.weights["attention_sensorium_gain"])
            )
            guard = float(module_state.get("guard", 0.0))
            inhibition = float(module_state.get("inhibition", 0.0))
            goal_salience = float(module_state.get("goal_salience", 0.0))
            language_directness = _language_directness(user_text, selected_action, self.weights)

            snapshot = CognitiveSnapshot(
                created_at=_now(),
                mode=_mode(selected_action, guard, focus_activation),
                working_memory=CognitiveRegionState(
                    key="working_memory",
                    role="houdt tijdelijk vast waar Nova nu mee bezig is",
                    activation=_clamp(0.35 + (len(working_items) * 0.08) + goal_salience * 0.35),
                    summary="; ".join(working_items[: self.settings.cognitive_max_working_items]),
                    inputs=("user_text", "attention", "module_state", "recent_memory"),
                    outputs=("prefrontal_cortex", "language_network"),
                ),
                long_term_memory=CognitiveRegionState(
                    key="long_term_memory",
                    role="ervaringen, woorden, kennis en patronen",
                    activation=_clamp(0.18 + (len(memory_items) * 0.055) * self.weights["long_term_memory_gain"]),
                    summary=memory_summary,
                    inputs=("memory_store", "teacher_lessons", "neural_core"),
                    outputs=("working_memory", "prefrontal_cortex", "language_network"),
                ),
                prefrontal_cortex=CognitiveRegionState(
                    key="prefrontal_cortex",
                    role="plannen, remmen, kiezen en vergelijken",
                    activation=_clamp(
                        0.25
                        + goal_salience * self.weights["prefrontal_planning"]
                        + max(guard, inhibition) * self.weights["prefrontal_inhibition"]
                    ),
                    summary=plan,
                    inputs=("working_memory", "attention", "value", "project_context"),
                    outputs=("basal_ganglia", "language_network", "system_gate"),
                ),
                attention=CognitiveRegionState(
                    key="attention",
                    role="kiest welke input of geheugenstukken prioriteit krijgen",
                    activation=focus_activation,
                    summary=attention_decision.context_text(),
                    inputs=("user_goal", "sensorium", "memory", "module_salience"),
                    outputs=("working_memory", "prefrontal_cortex"),
                ),
                sensorium=CognitiveRegionState(
                    key="sensorium",
                    role="zien, horen, voelen en lichaamssignalen als feature-pakket",
                    activation=_clamp(0.22 + _sensorium_gain(sensorium_mode, modalities)),
                    summary=sensory_summary,
                    inputs=("vision", "hearing", "body", "sensor_array", "world_model"),
                    outputs=("attention", "working_memory", "android_brain"),
                ),
                emotion_value=CognitiveRegionState(
                    key="emotion_value",
                    role="waardeert belangrijk, gevaarlijk, wenselijk of urgent",
                    activation=_clamp(
                        float(module_state.get("repair_priority", 0.0)) * 0.35
                        + goal_salience * 0.35
                        + guard * 0.25
                        + self.weights["emotion_value_salience"] * 0.20
                    ),
                    summary=value_summary,
                    inputs=("module_core", "sensorium", "memory"),
                    outputs=("attention", "basal_ganglia", "prefrontal_cortex"),
                ),
                basal_ganglia=CognitiveRegionState(
                    key="basal_ganglia",
                    role="selecteert of blokkeert acties en gedachten",
                    activation=_clamp(
                        0.25
                        + self.weights["basal_action_select"] * 0.35
                        + max(guard, inhibition) * self.weights["basal_action_block"]
                    ),
                    summary=f"selectie={selected_action}, guard={guard:.2f}, inhibition={inhibition:.2f}",
                    inputs=("prefrontal_cortex", "value", "sensorium"),
                    outputs=("speak_gate", "project_gate", "motor_gate", "wait_gate"),
                ),
                language_network=CognitiveRegionState(
                    key="language_network",
                    role="maakt gedachten verwoordbaar in spreekbaar Nederlands",
                    activation=_clamp(0.30 + language_directness * 0.40 + self.weights["language_warmth"] * 0.18),
                    summary=_language_summary(language_directness, self.weights, selected_action),
                    inputs=("working_memory", "prefrontal_cortex", "long_term_memory"),
                    outputs=("speech_text", "voice_output"),
                ),
                selected_action=selected_action,
                confidence=_clamp(
                    0.35
                    + focus_activation * 0.22
                    + language_directness * 0.20
                    + (0.15 if memory_items else 0.0)
                    + (0.08 if android_mode or neuro_mode or neural_mode else 0.0)
                ),
                weights=dict(self.weights),
                notes=(
                    "CognitiveCore routes state; het is geen LLM-gewichtentraining.",
                    f"android={android_mode or 'n/a'}, neuro={neuro_mode or 'n/a'}, neural={neural_mode or 'n/a'}",
                ),
            )
            self.latest_snapshot = snapshot
            return snapshot

    def write_snapshot(self, snapshot: CognitiveSnapshot | None = None) -> str:
        with self._lock:
            selected = snapshot or self.latest_snapshot
            if selected is None:
                selected = _disabled_snapshot(self.weights)
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(selected.to_json() + "\n", encoding="utf-8")
            return f"Cognitive state geschreven: {self.state_path}"

    def train_from_examples(
        self,
        examples: Iterable[CognitiveTrainingExample | Mapping[str, Any]],
    ) -> CognitiveTrainingReport:
        with self._lock:
            deltas: dict[str, float] = {}
            count = 0
            rate = _clamp(self.settings.cognitive_learning_rate, 0.001, 0.5)
            self.training_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.training_log_path.open("a", encoding="utf-8") as log:
                for raw in examples:
                    example = _coerce_training_example(raw)
                    if not example.prompt.strip() and not example.answer.strip():
                        continue
                    signals = _training_signals(example)
                    if not signals:
                        continue
                    count += 1
                    for key, target in signals.items():
                        old = self.weights.get(key, DEFAULT_WEIGHTS.get(key, 0.5))
                        new = _clamp(old + ((target - old) * rate))
                        self.weights[key] = new
                        deltas[key] = deltas.get(key, 0.0) + abs(new - old)
                    log.write(
                        json.dumps(
                            {
                                "created_at": _now(),
                                "source": example.source,
                                "tags": list(example.tags),
                                "signals": signals,
                                "prompt": _short(example.prompt, 300),
                                "answer": _short(example.answer, 300),
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )

            _write_weights(self.weights_path, self.weights)
            strongest = tuple(
                f"{key}={self.weights[key]:.3f}"
                for key, _delta in sorted(deltas.items(), key=lambda item: item[1], reverse=True)
            )
            return CognitiveTrainingReport(
                created_at=_now(),
                examples_seen=count,
                weights_path=str(self.weights_path),
                training_log_path=str(self.training_log_path),
                weights=dict(self.weights),
                strongest_updates=strongest,
            )

    def status_text(self) -> str:
        state = "aan" if self.settings.cognitive_core_enabled else "uit"
        return (
            f"cognitive_core={state}, weights={self.weights_path}, "
            f"state={self.state_path}, training_log={self.training_log_path}"
        )

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"weights", "gewicht", "gewichten"}:
            return ", ".join(f"{key}={value:.3f}" for key, value in sorted(self.weights.items()))
        if command in {"read", "latest", "state"}:
            if self.latest_snapshot:
                return self.latest_snapshot.context_text()
            if self.state_path.exists():
                try:
                    payload = json.loads(self.state_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    return self.status_text()
                mode = str(payload.get("mode", "unknown")) if isinstance(payload, dict) else "unknown"
                action = str(payload.get("selected_action", "unknown")) if isinstance(payload, dict) else "unknown"
                return f"CognitiveCore state mode={mode}, actie={action}, path={self.state_path}"
            return self.status_text()
        if command in {"write", "save", "opslaan"}:
            return self.write_snapshot()
        return "Onbekend cognitive commando. Gebruik: status, read, weights, write."


def build_cognitive_core(settings: Settings) -> CognitiveCore:
    return CognitiveCore(settings=settings)


def _disabled_snapshot(weights: dict[str, float]) -> CognitiveSnapshot:
    region = CognitiveRegionState(
        key="disabled",
        role="uitgeschakeld",
        activation=0.0,
        summary="uit",
        inputs=(),
        outputs=(),
    )
    return CognitiveSnapshot(
        created_at=_now(),
        mode="disabled",
        working_memory=region,
        long_term_memory=region,
        prefrontal_cortex=region,
        attention=region,
        sensorium=region,
        emotion_value=region,
        basal_ganglia=region,
        language_network=region,
        selected_action="wait",
        confidence=0.0,
        weights=dict(weights),
        notes=("cognitive core disabled",),
    )


def _load_weights(path: object) -> dict[str, float]:
    weights = dict(DEFAULT_WEIGHTS)
    try:
        raw = json.loads(getattr(path, "read_text")(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, AttributeError):
        return weights
    if isinstance(raw, dict) and isinstance(raw.get("weights"), dict):
        raw = raw["weights"]
    if not isinstance(raw, dict):
        return weights
    for key, value in raw.items():
        if key in weights:
            try:
                weights[key] = _clamp(float(value))
            except (TypeError, ValueError):
                continue
    return weights


def _write_weights(path: object, weights: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"updated_at": _now(), "weights": weights}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _intent_label(text: str) -> str:
    lowered = text.lower()
    if _has_any(lowered, ("stop", "noodstop", "gevaar", "veilig")):
        return "safety"
    if _has_any(lowered, ("code", "bestand", "project", "script", "repo", "patch", "aanpassen", "bouwen")):
        return "project"
    if _has_any(lowered, ("camera", "zien", "vision", "microfoon", "horen", "sensor", "voelen")):
        return "sensorium"
    if _has_any(lowered, ("waarom", "leg uit", "denk", "redeneer", "reasoning", "begrijp")):
        return "reasoning"
    if text.strip().endswith("?") or re.search(r"\b(wat|hoe|waarom|kan|kun)\b", lowered):
        return "question"
    return "dialogue"


def _working_memory_items(
    *,
    user_text: str,
    intent: str,
    memories: tuple[MemoryItem, ...],
    module_snapshot: ModuleSnapshot,
    sensorium_mode: str,
    attention_decision: AttentionDecision,
) -> tuple[str, ...]:
    items = [
        f"doel={intent}",
        f"input={_short(user_text, 90)}",
        f"sensorium={sensorium_mode}",
        f"projectcontext={'alles' if attention_decision.project_broad else ('aan' if attention_decision.project_context else 'uit')}",
    ]
    if module_snapshot.active_modules:
        items.append("modules=" + ",".join(module_snapshot.active_modules[:5]))
    for memory in memories[:4]:
        items.append(f"geheugen:{memory.key}={_short(memory.value, 60)}")
    return tuple(items)


def _memory_summary(memories: tuple[MemoryItem, ...]) -> str:
    if not memories:
        return "geen relevante herinneringen"
    keys = ", ".join(item.key for item in memories[:5])
    return f"{len(memories)} relevant, top={keys}"


def _sensorium_summary(sensorium_mode: str, focus: tuple[str, ...], modalities: tuple[object, ...]) -> str:
    active = []
    for item in modalities:
        key = str(getattr(item, "key", "unknown"))
        status = str(getattr(item, "status", "unknown"))
        if status not in {"offline", "disabled", "off", "unknown"}:
            active.append(f"{key}:{status}")
    active_text = ", ".join(active[:6]) if active else "geen actieve modality"
    focus_text = ",".join(focus[:5]) if focus else "basis"
    return f"mode={sensorium_mode}, focus={focus_text}, actief={active_text}"


def _value_summary(module_state: Mapping[str, float], sensorium_mode: str) -> str:
    goal = float(module_state.get("goal_salience", 0.0))
    guard = float(module_state.get("guard", 0.0))
    repair = float(module_state.get("repair_priority", 0.0))
    valence = float(module_state.get("valence", 0.0))
    urgency = max(guard, repair, 0.7 if sensorium_mode in {"watch", "critical", "safe_stop"} else 0.0)
    return f"goal={goal:.2f}, guard={guard:.2f}, repair={repair:.2f}, valence={valence:.2f}, urgentie={urgency:.2f}"


def _prefrontal_plan(
    *,
    user_text: str,
    intent: str,
    module_snapshot: ModuleSnapshot,
    attention_decision: AttentionDecision,
    sensorium_mode: str,
) -> str:
    del user_text
    guard = float(module_snapshot.state.get("guard", 0.0))
    if intent == "safety" or sensorium_mode in {"critical", "safe_stop"} or guard >= 0.72:
        return "rem eerst, check veiligheid, antwoord kort"
    if intent == "project" and attention_decision.project_broad:
        return "projectbreed inspecteren, kleine wijziging kiezen, testbaar houden"
    if intent == "project":
        return "relevante bestanden gebruiken, concrete diagnose of patch geven"
    if intent == "sensorium":
        return "sensorstatus vergelijken met vraag, geen waarneming verzinnen"
    if intent == "reasoning":
        return "vraag splitsen, geheugen koppelen, conclusie kort verwoorden"
    return "bedoeling bepalen, relevante herinnering pakken, kort antwoorden"


def _select_action(
    *,
    user_text: str,
    intent: str,
    module_snapshot: ModuleSnapshot,
    sensorium_mode: str,
    attention_decision: AttentionDecision,
) -> str:
    stripped = user_text.strip()
    guard = float(module_snapshot.state.get("guard", 0.0))
    inhibition = float(module_snapshot.state.get("inhibition", 0.0))
    if not stripped:
        return "wait"
    if intent == "safety" or sensorium_mode in {"critical", "safe_stop"} or max(guard, inhibition) >= 0.78:
        return "safe_hold"
    if intent == "project" and attention_decision.project_context:
        return "project_inspect_or_patch"
    if intent == "sensorium":
        return "sense_then_speak"
    return "speak"


def _sensorium_gain(sensorium_mode: str, modalities: tuple[object, ...]) -> float:
    gain = 0.0
    if sensorium_mode in {"watch", "critical", "safe_stop"}:
        gain += 0.45
    elif sensorium_mode and sensorium_mode != "unknown":
        gain += 0.20
    for item in modalities[:12]:
        status = str(getattr(item, "status", "")).lower()
        if status in {"available", "configured", "active", "watch", "detected", "near"}:
            gain += 0.045
    return _clamp(gain)


def _language_directness(user_text: str, selected_action: str, weights: Mapping[str, float]) -> float:
    direct = float(weights.get("language_directness", DEFAULT_WEIGHTS["language_directness"]))
    if selected_action in {"safe_hold", "project_inspect_or_patch", "sense_then_speak"}:
        direct += 0.12
    if len(user_text) < 80:
        direct += 0.06
    if _has_any(user_text.lower(), ("kort", "direct", "niet zeuren", "voice", "spraak")):
        direct += 0.12
    return _clamp(direct)


def _language_summary(directness: float, weights: Mapping[str, float], selected_action: str) -> str:
    warmth = float(weights.get("language_warmth", DEFAULT_WEIGHTS["language_warmth"]))
    reasoning = float(weights.get("reasoning_depth", DEFAULT_WEIGHTS["reasoning_depth"]))
    return (
        f"direct={directness:.2f}, warm={warmth:.2f}, reasoning={reasoning:.2f}, "
        f"vorm={'kort-spreekbaar' if selected_action != 'project_inspect_or_patch' else 'technisch-kort'}"
    )


def _mode(selected_action: str, guard: float, focus: float) -> str:
    if selected_action == "safe_hold" or guard >= 0.75:
        return "guarded_reasoning"
    if focus >= 0.70:
        return "focused_reasoning"
    if selected_action == "wait":
        return "waiting"
    return "active_reasoning"


def _training_signals(example: CognitiveTrainingExample) -> dict[str, float]:
    text = f"{example.prompt}\n{example.answer}".lower()
    tags = set(example.tags)
    signals: dict[str, float] = {}
    if _has_any(text, ("waarom", "leg uit", "analyseer", "beredeneer", "stap", "strategie", "plan")) or "reasoning" in tags:
        signals["prefrontal_planning"] = 0.82
        signals["reasoning_depth"] = 0.78
        signals["working_memory_hold"] = 0.74
    if _has_any(text, ("herinner", "geheugen", "ervaring", "kennis", "patroon", "context")):
        signals["long_term_memory_gain"] = 0.78
        signals["working_memory_hold"] = max(signals.get("working_memory_hold", 0.0), 0.72)
    if _has_any(text, ("camera", "zien", "hoor", "microfoon", "sensor", "lichaam", "voel", "vision")):
        signals["attention_sensorium_gain"] = 0.76
    if _has_any(text, ("belangrijk", "gevaar", "urgent", "wenselijk", "waarde", "veilig", "stop")):
        signals["emotion_value_salience"] = 0.78
        signals["prefrontal_inhibition"] = 0.80
        signals["basal_action_block"] = 0.78
    if _has_any(text, ("code", "project", "bestand", "script", "repo", "patch", "test")):
        signals["project_autonomy"] = 0.78
        signals["basal_action_select"] = 0.74
    if _has_any(text, ("kort", "direct", "vloeiend", "spreekbaar", "nederlands", "antwoord")) or "conversation" in tags:
        signals["language_directness"] = 0.82
        signals["language_warmth"] = 0.58
    if not signals and _looks_dutch(text):
        signals["language_directness"] = 0.66
        signals["attention_user_goal"] = 0.68
    return signals


def _coerce_training_example(raw: CognitiveTrainingExample | Mapping[str, Any]) -> CognitiveTrainingExample:
    if isinstance(raw, CognitiveTrainingExample):
        return raw
    prompt = str(raw.get("prompt") or raw.get("user_text") or raw.get("instruction") or "")
    answer = str(raw.get("answer") or raw.get("nova_answer") or raw.get("output") or "")
    source = str(raw.get("source") or raw.get("repo") or "unknown")
    raw_tags = raw.get("tags") or ()
    if isinstance(raw_tags, str):
        tags = (raw_tags,)
    else:
        tags = tuple(str(item) for item in raw_tags)
    return CognitiveTrainingExample(prompt=prompt, answer=answer, source=source, tags=tags)


def _has_any(text: str, words: tuple[str, ...]) -> bool:
    return any(word in text for word in words)


def _looks_dutch(text: str) -> bool:
    tokens = set(re.findall(r"[a-zA-ZÀ-ÿ]+", text.lower()))
    markers = {"de", "het", "een", "ik", "jij", "je", "dat", "niet", "voor", "met", "zijn", "kan"}
    return len(tokens & markers) >= 3
