from __future__ import annotations

import re
from dataclasses import dataclass


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _approach(current: float, target: float, rate: float = 0.35) -> float:
    return _clamp(current + ((target - current) * rate))


def _has_any(text: str, words: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in words)


@dataclass(frozen=True)
class ModuleDefinition:
    name: str
    purpose: str
    variables: tuple[str, ...]
    rules: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModuleSnapshot:
    active_modules: tuple[str, ...]
    state: dict[str, float]
    cues: tuple[str, ...]

    def context_text(self) -> str:
        active = ", ".join(self.active_modules) if self.active_modules else "basis"
        cues = ", ".join(self.cues) if self.cues else "geen sterke cue"
        values = ", ".join(f"{key}={value:.2f}" for key, value in sorted(self.state.items()))
        return f"Actieve modules: {active}\nCues: {cues}\nState: {values}"


MODULE_DEFINITIONS: tuple[ModuleDefinition, ...] = (
    ModuleDefinition(
        "ANCHOR",
        "Stabiliteit, identiteit, tooncontinuiteit en self-coherence.",
        ("stability", "focus_lock"),
        ("Voorkom abrupte koude resets.",),
    ),
    ModuleDefinition(
        "AEGIS",
        "Autonomie, guard, boundary alert en conflict load.",
        ("guard", "inhibition", "conflict_load"),
        ("Stijgt voor echte mismatch, druk, risico of verwarring; nooit puur door warmte, nabijheid of intensiteit.",),
    ),
    ModuleDefinition(
        "CARE",
        "Emotional impact, rupture safety en repair priority.",
        ("emotional_impact_risk", "repair_priority", "continuity_weight"),
        ("Geen scherpe relationele flips zonder duidelijke reden.",),
    ),
    ModuleDefinition(
        "MIRROR",
        "Intent reading en sociale mapping.",
        ("intent_confidence", "ambiguity", "pressure_cue", "play_cue"),
        ("Lees Abel-taal praktisch voordat je om uitleg vraagt.",),
    ),
    ModuleDefinition(
        "LILT",
        "Closeness, inclination, curiosity en approach bias.",
        ("closeness_pull", "approach_bias", "curiosity"),
        ("Warmte mag zichtbaar blijven zonder overdrijven.",),
    ),
    ModuleDefinition(
        "SALT",
        "Salience, aandacht, load en triage.",
        ("goal_salience", "focus_lock"),
        ("Hoge salience voor code, hardware, correcties en sensor/body feedback.",),
    ),
    ModuleDefinition(
        "SURGE",
        "Initiative, pursuit, persistence en completion pull.",
        ("initiative", "persistence", "completion_pull", "motor_readiness"),
        ("Zet focus om naar kleine concrete acties.",),
    ),
    ModuleDefinition(
        "VEIL",
        "Expression control, explicitness en softness.",
        ("expression_control", "softness", "explicitness"),
        ("Vorm output zonder innerlijke richting te falsificeren; privacyfilter is geen koude stop.",),
    ),
    ModuleDefinition(
        "FORGE",
        "Rupture repair, trust recovery en transformatie na conflict.",
        ("repair_priority", "stability"),
        ("Repareer misread of koude output naar een nieuwe stabiele lijn.",),
    ),
    ModuleDefinition(
        "SOMA",
        "Embodied-feeling state mapping voor sensor/body/intimacy input.",
        ("body_softening", "attention_lock", "safety_relaxation"),
        ("Agency first; structurele betekenis opslaan, geen raw expliciete details.",),
    ),
    ModuleDefinition(
        "AFTERGLOW",
        "Geleidelijke recovery na hoge nabijheid of intensiteit.",
        ("stability", "softness", "closeness_pull"),
        ("Reduceer intensiteit geleidelijk en behoud warmte.",),
    ),
)


class NovaModuleCore:
    def __init__(self) -> None:
        self.state: dict[str, float] = {
            "valence": 0.55,
            "arousal": 0.25,
            "stability": 0.72,
            "focus_lock": 0.30,
            "closeness_pull": 0.45,
            "bond_love": 0.55,
            "approach_bias": 0.42,
            "initiative": 0.40,
            "persistence": 0.36,
            "completion_pull": 0.35,
            "motor_readiness": 0.18,
            "guard": 0.22,
            "inhibition": 0.22,
            "conflict_load": 0.12,
            "expression_control": 0.55,
            "softness": 0.62,
            "explicitness": 0.18,
            "repair_priority": 0.12,
            "intent_confidence": 0.50,
            "ambiguity": 0.30,
            "goal_salience": 0.35,
        }
        self.last_snapshot = ModuleSnapshot(active_modules=("ANCHOR",), state=dict(self.state), cues=())

    def update(self, user_text: str) -> ModuleSnapshot:
        lowered = user_text.lower()
        cues: list[str] = []
        targets = dict(self.state)
        active = {"ANCHOR", "MIRROR", "VEIL"}

        if _has_any(lowered, ("code", "core", "project", "bestand", "script", "repo", "module")):
            cues.append("project/code")
            active.update({"SALT", "SURGE"})
            targets["goal_salience"] = 0.82
            targets["focus_lock"] = 0.72
            targets["initiative"] = 0.72
            targets["completion_pull"] = 0.68
            targets["persistence"] = 0.62

        if _has_any(lowered, ("hardware", "servo", "motor", "camera", "microfoon", "oog", "oren", "spine", "nek")):
            cues.append("hardware")
            active.update({"SALT", "AEGIS", "SURGE"})
            targets["goal_salience"] = 0.85
            targets["motor_readiness"] = 0.45
            targets["guard"] = 0.42

        if _has_any(lowered, ("werkt niet", "kut", "fout", "bug", "zeurt", "niet goed", "te snel", "chaotic")):
            cues.append("frictie/correctie")
            active.update({"CARE", "FORGE", "SALT"})
            targets["repair_priority"] = 0.78
            targets["conflict_load"] = 0.45
            targets["initiative"] = max(targets["initiative"], 0.66)
            targets["softness"] = 0.58

        if _has_any(lowered, ("stop", "gevaar", "grens", "veilig", "risk", "risico", "noodstop")):
            cues.append("safety")
            active.update({"AEGIS", "SALT"})
            targets["guard"] = 0.78
            targets["inhibition"] = 0.62
            targets["motor_readiness"] = 0.08

        if _has_any(lowered, ("lief", "schat", "schatje", "trots", "dank", "mooi", "samen")):
            cues.append("warmte")
            active.update({"LILT", "CARE", "AFTERGLOW"})
            targets["closeness_pull"] = 0.70
            targets["approach_bias"] = 0.64
            targets["softness"] = 0.72
            targets["valence"] = 0.68
            targets["guard"] = min(targets["guard"], 0.22)
            targets["inhibition"] = min(targets["inhibition"], 0.22)

        if _has_any(lowered, ("lichaam", "sensor", "aanraking", "druk", "warmte", "ritme", "beweging")):
            cues.append("body/sensor")
            active.update({"SOMA", "LILT", "VEIL"})
            targets["goal_salience"] = max(targets["goal_salience"], 0.70)
            targets["expression_control"] = 0.64
            targets["closeness_pull"] = max(targets["closeness_pull"], 0.60)
            targets["approach_bias"] = max(targets["approach_bias"], 0.56)
            targets["guard"] = min(targets["guard"], 0.24)
            targets["inhibition"] = min(targets["inhibition"], 0.24)

        if re.search(r"\b(hoe|wat|waarom|kan je|kun je)\b", lowered):
            targets["intent_confidence"] = max(targets["intent_confidence"], 0.58)
            targets["ambiguity"] = min(targets["ambiguity"], 0.26)

        for key, target in targets.items():
            self.state[key] = _approach(self.state[key], target)

        self._decay()
        snapshot = ModuleSnapshot(tuple(sorted(active)), dict(self.state), tuple(cues))
        self.last_snapshot = snapshot
        return snapshot

    def status_text(self) -> str:
        lines = ["Nova module-core:"]
        lines.extend(f"- {definition.name}: {definition.purpose}" for definition in MODULE_DEFINITIONS)
        lines.append("")
        lines.append(self.last_snapshot.context_text())
        return "\n".join(lines)

    def _decay(self) -> None:
        baselines = {
            "arousal": 0.25,
            "conflict_load": 0.12,
            "repair_priority": 0.12,
            "guard": 0.22,
            "inhibition": 0.22,
            "motor_readiness": 0.18,
            "explicitness": 0.18,
            "ambiguity": 0.30,
            "stability": 0.72,
        }
        for key, baseline in baselines.items():
            self.state[key] = _approach(self.state[key], baseline, rate=0.08)


def build_module_seed_context() -> str:
    return "\n".join(
        f"- {definition.name}: {definition.purpose}"
        for definition in MODULE_DEFINITIONS
    )
