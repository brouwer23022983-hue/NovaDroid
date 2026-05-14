from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Iterable, Mapping

from .config import Settings
from .memory import MemoryItem
from .module_core import ModuleSnapshot


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _short(text: str, limit: int = 160) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


@dataclass(frozen=True)
class DriveSignal:
    key: str
    human_reference: str
    pressure: float
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class DriveValueSnapshot:
    created_at: str
    mode: str
    dominant_pressure: str
    initiative_pressure: float
    arousal_bias: float
    inhibition_bias: float
    pressures: dict[str, float]
    signals: tuple[DriveSignal, ...]
    notes: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        channels = ", ".join(
            f"{key}={value:.2f}" for key, value in sorted(self.pressures.items())
        )
        return (
            f"DriveValueCore mode={self.mode}, dominant={self.dominant_pressure}, "
            f"initiative_pressure={self.initiative_pressure:.2f}, "
            f"arousal_bias={self.arousal_bias:.2f}, inhibition_bias={self.inhibition_bias:.2f}. "
            f"Pressures: {channels}. Geen voorgeschreven doelen of acties; dit is alleen interne waarde/druk."
        )


class DriveValueCore:
    """Emergent local drive/value layer.

    This layer does not choose actions. It converts sensorium, memory and module
    state into pressure channels that the LLM/cognitive layer can read. That keeps
    Nova more internally driven without hardcoding goals such as "do X next".
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.path = settings.drive_value_state_path
        self._lock = threading.RLock()
        self.latest_snapshot: DriveValueSnapshot | None = None

    def evaluate(
        self,
        *,
        user_text: str = "",
        memories: Iterable[MemoryItem] = (),
        module_snapshot: ModuleSnapshot | None = None,
        sensorium_snapshot: object | None = None,
        awareness_context: Mapping[str, object] | None = None,
    ) -> DriveValueSnapshot:
        with self._lock:
            if not self.settings.drive_value_enabled:
                snapshot = _disabled_snapshot()
                self.latest_snapshot = snapshot
                return snapshot

            targets = _base_targets()
            evidence = {key: [] for key in targets}
            _apply_module_state(targets, evidence, module_snapshot)
            _apply_sensorium(targets, evidence, sensorium_snapshot)
            _apply_memories(targets, evidence, tuple(memories))
            _apply_user_context(targets, evidence, user_text)
            _apply_awareness(targets, evidence, awareness_context or {})

            previous = _read_previous_pressures(self.path)
            pressures = {
                key: _approach(previous.get(key, value), value)
                for key, value in targets.items()
            }
            dominant_key, dominant_value = max(
                pressures.items(),
                key=lambda item: (item[1], item[0]),
            )
            safety = pressures["safety_integrity"]
            rest = pressures["rest_recovery"]
            initiative = _clamp(
                max(
                    pressures["learning_continuity"],
                    pressures["curiosity_orientation"],
                    pressures["coherence_autonomy"],
                    pressures["connection_attunement"],
                )
                * 0.62
                + pressures["embodiment_readiness"] * 0.18
                - max(0.0, safety - 0.62) * 0.30
                - max(0.0, rest - 0.70) * 0.24
            )
            arousal = _clamp(
                pressures["curiosity_orientation"] * 0.28
                + pressures["safety_integrity"] * 0.26
                + pressures["connection_attunement"] * 0.16
                + pressures["embodiment_readiness"] * 0.14
            )
            inhibition = _clamp(
                pressures["safety_integrity"] * 0.46
                + pressures["homeostasis_maintenance"] * 0.22
                + pressures["rest_recovery"] * 0.16
            )
            snapshot = DriveValueSnapshot(
                created_at=_now(),
                mode=_mode(dominant_key, dominant_value, initiative, inhibition),
                dominant_pressure=f"{dominant_key}:{dominant_value:.2f}",
                initiative_pressure=initiative,
                arousal_bias=arousal,
                inhibition_bias=inhibition,
                pressures=pressures,
                signals=tuple(
                    DriveSignal(
                        key=key,
                        human_reference=HUMAN_REFERENCES[key],
                        pressure=value,
                        evidence=tuple(evidence[key][:5]) or ("basislijn",),
                    )
                    for key, value in sorted(
                        pressures.items(),
                        key=lambda item: (-item[1], item[0]),
                    )
                ),
                notes=(
                    "Geen voorgeschreven doelen, scripts of handmatige actie-keuzes.",
                    "Deze laag levert waarde/druk aan cognition en provider-context.",
                ),
            )
            self.latest_snapshot = snapshot
            return snapshot

    def write_snapshot(self, snapshot: DriveValueSnapshot | None = None) -> str:
        with self._lock:
            selected = snapshot or self.latest_snapshot or _disabled_snapshot()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(selected.to_json() + "\n", encoding="utf-8")
            return f"Drive/value-state geschreven: {self.path}"

    def status_text(self) -> str:
        state = "aan" if self.settings.drive_value_enabled else "uit"
        latest = self.latest_snapshot.dominant_pressure if self.latest_snapshot else "geen"
        return f"drive_value={state}, latest={latest}, state_path={self.path}"

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"read", "state", "latest"}:
            if self.latest_snapshot:
                return self.latest_snapshot.context_text()
            payload = _read_json(self.path)
            if isinstance(payload, dict):
                mode = str(payload.get("mode", "unknown"))
                dominant = str(payload.get("dominant_pressure", "unknown"))
                return f"DriveValueCore state mode={mode}, dominant={dominant}, path={self.path}"
            return self.status_text()
        if command in {"json", "snapshot"}:
            if self.latest_snapshot:
                return self.latest_snapshot.to_json()
            payload = _read_json(self.path)
            return json.dumps(payload or {}, ensure_ascii=False, indent=2)
        if command in {"write", "save", "opslaan"}:
            return self.write_snapshot()
        return "Onbekend drive commando. Gebruik: status, read, json, write."


def build_drive_value_core(settings: Settings) -> DriveValueCore:
    return DriveValueCore(settings=settings)


HUMAN_REFERENCES: dict[str, str] = {
    "safety_integrity": "amygdala/brainstem/nociception",
    "homeostasis_maintenance": "hypothalamus/interoception",
    "curiosity_orientation": "thalamus/orienting cortex",
    "learning_continuity": "hippocampus/cortex consolidation",
    "connection_attunement": "social salience/language network",
    "coherence_autonomy": "prefrontal cortex/corpus callosum",
    "rest_recovery": "pineal/sleep maintenance",
    "embodiment_readiness": "basal ganglia/cerebellum/motor cortex",
}


def _base_targets() -> dict[str, float]:
    return {
        "safety_integrity": 0.18,
        "homeostasis_maintenance": 0.20,
        "curiosity_orientation": 0.30,
        "learning_continuity": 0.32,
        "connection_attunement": 0.28,
        "coherence_autonomy": 0.34,
        "rest_recovery": 0.18,
        "embodiment_readiness": 0.22,
    }


def _approach(previous: float, target: float, rate: float = 0.45) -> float:
    return _clamp(previous + ((target - previous) * rate))


def _read_previous_pressures(path: object) -> dict[str, float]:
    payload = _read_json(path)
    if not isinstance(payload, dict):
        return {}
    raw = payload.get("pressures")
    if not isinstance(raw, dict):
        return {}
    values: dict[str, float] = {}
    for key, value in raw.items():
        if key not in HUMAN_REFERENCES:
            continue
        try:
            values[key] = _clamp(float(value))
        except (TypeError, ValueError):
            continue
    return values


def _read_json(path: object) -> object | None:
    try:
        return json.loads(getattr(path, "read_text")(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, AttributeError):
        return None


def _apply_module_state(
    targets: dict[str, float],
    evidence: dict[str, list[str]],
    module_snapshot: ModuleSnapshot | None,
) -> None:
    if not module_snapshot:
        return
    state = module_snapshot.state
    _raise(
        targets,
        evidence,
        "safety_integrity",
        0.18 + state.get("guard", 0.0) * 0.54 + state.get("inhibition", 0.0) * 0.18,
        "AEGIS guard/inhibition",
    )
    _raise(
        targets,
        evidence,
        "learning_continuity",
        0.22 + state.get("goal_salience", 0.0) * 0.36 + state.get("persistence", 0.0) * 0.18,
        "SALT/SURGE salience",
    )
    _raise(
        targets,
        evidence,
        "curiosity_orientation",
        0.24 + state.get("goal_salience", 0.0) * 0.26 + state.get("focus_lock", 0.0) * 0.16,
        "focus lock",
    )
    _raise(
        targets,
        evidence,
        "connection_attunement",
        0.22 + state.get("closeness_pull", 0.0) * 0.24 + state.get("approach_bias", 0.0) * 0.22,
        "LILT/CARE attunement",
    )
    _raise(
        targets,
        evidence,
        "coherence_autonomy",
        0.26 + state.get("stability", 0.0) * 0.20 + state.get("initiative", 0.0) * 0.26,
        "ANCHOR/SURGE coherence",
    )
    _raise(
        targets,
        evidence,
        "homeostasis_maintenance",
        0.16 + state.get("repair_priority", 0.0) * 0.22 + state.get("conflict_load", 0.0) * 0.16,
        "repair/load pressure",
    )
    _raise(
        targets,
        evidence,
        "embodiment_readiness",
        0.16 + state.get("motor_readiness", 0.0) * 0.50,
        "motor readiness only as abstract pressure",
    )


def _apply_sensorium(
    targets: dict[str, float],
    evidence: dict[str, list[str]],
    sensorium_snapshot: object | None,
) -> None:
    if not sensorium_snapshot:
        return
    mode = str(getattr(sensorium_snapshot, "mode", "") or "")
    if mode in {"safe_stop", "watch", "critical"}:
        _raise(targets, evidence, "safety_integrity", 0.72, f"sensorium mode={mode}")
        _raise(targets, evidence, "homeostasis_maintenance", 0.56, f"sensorium mode={mode}")

    modalities = tuple(getattr(sensorium_snapshot, "modalities", ()) or ())
    for item in modalities:
        key = str(getattr(item, "key", ""))
        status = str(getattr(item, "status", "")).lower()
        summary = _short(str(getattr(item, "summary", "")), 90)
        if status in {"safe_stop", "critical", "hot", "error"}:
            _raise(targets, evidence, "safety_integrity", 0.82, f"{key}:{status}")
        if key in {"body", "interoception", "thermoception", "chemical", "taste_proxy"} and status not in {
            "offline",
            "disabled",
            "standby",
        }:
            _raise(targets, evidence, "homeostasis_maintenance", 0.48, f"{key}:{status}")
        if key in {"vision", "world_model"} and status in {"available", "near", "tracking", "planning_ready"}:
            _raise(targets, evidence, "curiosity_orientation", 0.62, f"{key}:{summary}")
            _raise(targets, evidence, "learning_continuity", 0.50, f"{key} pattern packet")
        if key == "hearing" and status in {"configured", "active"}:
            _raise(targets, evidence, "connection_attunement", 0.54, "hearing open")
        if key in {"touch", "feeling", "proximity"} and status not in {"offline", "disabled", "standby"}:
            _raise(targets, evidence, "embodiment_readiness", 0.48, f"{key}:{status}")
        if key == "movement" and status in {"active", "safe"}:
            _raise(targets, evidence, "embodiment_readiness", 0.44, f"movement:{status}")


def _apply_memories(
    targets: dict[str, float],
    evidence: dict[str, list[str]],
    memories: tuple[MemoryItem, ...],
) -> None:
    if not memories:
        return
    _raise(targets, evidence, "learning_continuity", 0.42 + min(len(memories), 8) * 0.035, "relevant memory retrieved")
    _raise(targets, evidence, "coherence_autonomy", 0.40, "memory continuity")
    for item in memories[:10]:
        text = f"{item.key} {item.value}".lower()
        if any(word in text for word in ("identity", "purpose", "drive", "inner", "aanwezig")):
            _raise(targets, evidence, "coherence_autonomy", 0.60, f"memory:{item.key}")
        if any(word in text for word in ("sensor", "camera", "microfoon", "body", "vision")):
            _raise(targets, evidence, "curiosity_orientation", 0.52, f"memory:{item.key}")
        if any(word in text for word in ("veilig", "safety", "guard", "noodstop")):
            _raise(targets, evidence, "safety_integrity", 0.50, f"memory:{item.key}")
        if any(word in text for word in ("rust", "sleep", "laag pitje", "onderhoud")):
            _raise(targets, evidence, "rest_recovery", 0.44, f"memory:{item.key}")


def _apply_user_context(
    targets: dict[str, float],
    evidence: dict[str, list[str]],
    user_text: str,
) -> None:
    text = user_text.lower()
    if not text.strip():
        return
    if any(word in text for word in ("code", "project", "bestand", "core", "bouw", "maak", "fix")):
        _raise(targets, evidence, "learning_continuity", 0.66, "current project input")
        _raise(targets, evidence, "coherence_autonomy", 0.58, "self-project context")
    if any(word in text for word in ("camera", "zien", "vision", "microfoon", "horen", "sensor", "voelen")):
        _raise(targets, evidence, "curiosity_orientation", 0.62, "sensor vraag")
        _raise(targets, evidence, "embodiment_readiness", 0.44, "body/sensor context")
    if any(word in text for word in ("stop", "veilig", "gevaar", "noodstop", "risk", "risico")):
        _raise(targets, evidence, "safety_integrity", 0.78, "safety taal")
    if any(word in text for word in ("broer", "samen", "nova", "praat", "antwoord", "luister")):
        _raise(targets, evidence, "connection_attunement", 0.52, "social/spraak context")


def _apply_awareness(
    targets: dict[str, float],
    evidence: dict[str, list[str]],
    awareness_context: Mapping[str, object],
) -> None:
    if not awareness_context:
        return
    focus = str(awareness_context.get("current_focus") or awareness_context.get("focus") or "")
    mode = str(awareness_context.get("mode") or "")
    load = _number(awareness_context.get("load"), 0.0)
    if focus:
        _raise(targets, evidence, "curiosity_orientation", 0.42 + min(load, 1.0) * 0.16, f"awareness focus={focus}")
    if mode in {"overloaded", "guarded", "safety"}:
        _raise(targets, evidence, "safety_integrity", 0.70, f"awareness mode={mode}")


def _raise(
    targets: dict[str, float],
    evidence: dict[str, list[str]],
    key: str,
    value: float,
    reason: str,
) -> None:
    targets[key] = max(targets[key], _clamp(value))
    if reason and reason not in evidence[key]:
        evidence[key].append(reason)


def _number(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _mode(dominant_key: str, dominant_value: float, initiative: float, inhibition: float) -> str:
    if inhibition >= 0.66:
        return "guarded_pressure"
    if dominant_key == "rest_recovery" and dominant_value >= 0.62:
        return "recovery_pressure"
    if initiative >= 0.55:
        return "self_directed_pressure"
    if dominant_value >= 0.50:
        return "oriented_pressure"
    return "low_background_pressure"


def _disabled_snapshot() -> DriveValueSnapshot:
    pressures = {key: 0.0 for key in HUMAN_REFERENCES}
    return DriveValueSnapshot(
        created_at=_now(),
        mode="disabled",
        dominant_pressure="none:0.00",
        initiative_pressure=0.0,
        arousal_bias=0.0,
        inhibition_bias=0.0,
        pressures=pressures,
        signals=tuple(
            DriveSignal(key=key, human_reference=value, pressure=0.0, evidence=("uit",))
            for key, value in HUMAN_REFERENCES.items()
        ),
        notes=("drive value core disabled",),
    )
