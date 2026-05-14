from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .memory import MemoryStore, MessageItem


@dataclass(frozen=True)
class SleepSnapshot:
    created_at: str
    trigger: str
    state: str
    cycle_index: int
    energy_level: float
    consolidated_messages: int
    cleaned_messages: int
    focus: tuple[str, ...]
    summary: str
    layer_count: int = 0
    dream_frame_count: int = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        focus = ", ".join(self.focus) if self.focus else "basis"
        return (
            f"Sleep state={self.state}, cycle={self.cycle_index}, "
            f"energy={self.energy_level:.2f}, consolidated={self.consolidated_messages}, "
            f"cleaned={self.cleaned_messages}, layers={self.layer_count}, "
            f"dream_frames={self.dream_frame_count}, focus={focus}. {self.summary}"
        )


@dataclass(frozen=True)
class SleepLayer:
    key: str
    status: str
    salience: float
    retained: bool
    summary: str


@dataclass(frozen=True)
class SleepExperience:
    key: str
    created_at: str
    cycle_index: int
    state: str
    senses: dict[str, str]
    retained_layers: tuple[str, ...]
    filtered_layers: tuple[str, ...]
    summary: str

    def memory_value(self) -> str:
        sense_text = "; ".join(f"{key}={value}" for key, value in self.senses.items() if value)
        filtered = ",".join(self.filtered_layers) or "geen"
        return (
            f"sleep_experience cycle={self.cycle_index}; state={self.state}; "
            f"{sense_text}; filtered={filtered}; summary={self.summary}"
        )


@dataclass(frozen=True)
class DreamFrame:
    created_at: str
    frame_index: int
    phase: str
    visualized_scene: str
    synthetic_eye_input: dict[str, object]
    brain_packet: dict[str, object]
    linked_senses: dict[str, str]


@dataclass(frozen=True)
class SleepDream:
    key: str
    created_at: str
    cycle_index: int
    state: str
    enabled: bool
    frames: tuple[DreamFrame, ...]
    summary: str
    raw_media_storage: bool = False
    hardware_output: bool = False

    def memory_value(self) -> str:
        frame_text = " | ".join(
            f"{frame.phase}: {frame.visualized_scene}" for frame in self.frames[:4]
        )
        return (
            f"sleep_dream cycle={self.cycle_index}; state={self.state}; "
            f"frames={len(self.frames)}; synthetic_eye_input=true; raw_media=false; "
            f"hardware_output=false; {frame_text}; summary={self.summary}"
        )


class SleepCore:
    """Low-power local memory maintenance.

    Sleep mode never calls an LLM provider. It only consolidates recent message
    history into stable memory keys, writes status files, and removes known
    generated test noise.
    """

    def __init__(self, *, settings: Settings, memory: MemoryStore) -> None:
        self.settings = settings
        self.memory = memory
        self.state_path = settings.sleep_state_path
        self.log_path = settings.sleep_log_path
        self.layers_state_path = settings.sleep_layers_state_path
        self.dream_state_path = settings.sleep_dream_state_path
        self.eye_state_path = settings.eye_state_path
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def enter(self, *, reason: str = "") -> SleepSnapshot:
        active = bool(self.settings.sleep_enabled)
        self._write_eye_state(sleeping=active, reason=reason or "sleep requested")
        self._write_state(
            active=active,
            reason=reason or "sleep requested",
            last_summary="Slaapstand gestart." if active else "SleepCore staat uit.",
        )
        snapshot = self.tick(trigger="enter")
        if active:
            self.start()
        return snapshot

    def wake(self, *, reason: str = "") -> SleepSnapshot:
        self.stop()
        self._write_eye_state(sleeping=False, reason=reason or "wake requested")
        state = self._read_state()
        cycle_index = _int(state.get("cycle_index"))
        summary = "Nova is wakker; normale thought en presence loops mogen weer draaien."
        snapshot = SleepSnapshot(
            created_at=_now(),
            trigger="wake",
            state="awake",
            cycle_index=cycle_index,
            energy_level=0.45,
            consolidated_messages=0,
            cleaned_messages=0,
            focus=("wake", "normal_runtime"),
            summary=summary,
            layer_count=0,
        )
        self._write_state(
            active=False,
            reason=reason or "wake requested",
            last_summary=summary,
            cycle_index=cycle_index,
        )
        self.memory.upsert_memory(
            "nova:sleep:mode",
            "Slaapstand uit; normale runtime is weer actief.",
            "sleep_core",
        )
        self._append_log(snapshot)
        return snapshot

    def start(self) -> bool:
        if not self.settings.sleep_enabled or not self.is_sleeping():
            return False
        if self._thread and self._thread.is_alive():
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="NovaSleepLoop",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def is_sleeping(self) -> bool:
        return bool(self._read_state().get("active", False))

    def tick(self, *, trigger: str = "manual") -> SleepSnapshot:
        if not self.settings.sleep_enabled:
            snapshot = SleepSnapshot(
                created_at=_now(),
                trigger=trigger,
                state="disabled",
                cycle_index=0,
                energy_level=0.0,
                consolidated_messages=0,
                cleaned_messages=0,
                focus=("disabled",),
                summary="SleepCore staat uit via configuratie.",
            )
            self._append_log(snapshot)
            return snapshot

        with self._lock:
            state = self._read_state()
            cycle_index = _int(state.get("cycle_index")) + 1
            active = bool(state.get("active", False))
            messages = self.memory.list_messages(limit=self.settings.sleep_message_limit)
            memories = self.memory.list_memories(limit=50)
            cleaned_messages = self._cleanup_generated_noise()
            self.memory.purge_training_artifacts()
            focus = _focus_from_memory(memories)
            layers = _build_sleep_layers(self.settings, messages=messages, memories=memories)
            summary = _build_sleep_summary(
                messages=messages,
                focus=focus,
                active=active,
                layers=layers,
            )
            self.memory.upsert_memory(
                "nova:sleep:latest_summary",
                summary,
                "sleep_core",
            )
            self.memory.upsert_memory(
                "nova:sleep:last_cycle",
                (
                    f"cycle={cycle_index}; state={'sleeping' if active else 'awake'}; "
                    f"recent_messages={len(messages)}; cleaned_messages={cleaned_messages}"
                ),
                "sleep_core",
            )
            experience = _build_sleep_experience(
                cycle_index=cycle_index,
                active=active,
                layers=layers,
                messages=messages,
            )
            dream = _build_sleep_dream(
                experience,
                enabled=self.settings.sleep_dream_enabled,
                active=active,
                max_frames=self.settings.sleep_dream_max_frames,
            )
            self.memory.upsert_memory(
                "nova:experience:sleep:latest",
                experience.memory_value(),
                "sleep_experience",
            )
            self.memory.upsert_memory(
                "nova:dream:latest",
                dream.memory_value(),
                "sleep_dream",
            )
            if active:
                self.memory.upsert_memory(
                    "nova:sleep:mode",
                    "Slaapstand actief: lage lokale onderhoudscycli, geen model-call.",
                    "sleep_core",
                )
                self.memory.upsert_memory(
                    f"nova:experience:sleep:{cycle_index:06d}",
                    experience.memory_value(),
                    "sleep_experience",
                )
                self.memory.upsert_memory(
                    f"nova:dream:{cycle_index:06d}",
                    dream.memory_value(),
                    "sleep_dream",
                )
            snapshot = SleepSnapshot(
                created_at=_now(),
                trigger=trigger,
                state="sleeping" if active else "awake",
                cycle_index=cycle_index,
                energy_level=0.16 if active else 0.42,
                consolidated_messages=len(messages),
                cleaned_messages=cleaned_messages,
                focus=focus,
                summary=summary,
                layer_count=len(layers),
                dream_frame_count=len(dream.frames),
            )
            self._write_state(
                active=active,
                reason=str(state.get("reason", "")),
                last_summary=summary,
                cycle_index=cycle_index,
            )
            self._write_layers_state(
                active=active,
                trigger=trigger,
                cycle_index=cycle_index,
                layers=layers,
                experience=experience,
                dream=dream,
            )
            self._write_dream_state(dream)
            self._append_log(snapshot)
            return snapshot

    def context_text(self) -> str:
        state = self._read_state()
        summary = str(state.get("last_summary", "")).strip()
        if not summary:
            return "SleepCore heeft nog geen consolidatie gedraaid."
        mode = "slaapstand actief" if state.get("active") else "wakker"
        return f"SleepCore {mode}: {summary}"

    def status_text(self) -> str:
        state = self._read_state()
        active = "aan" if state.get("active") else "uit"
        running = "ja" if self.is_running() else "nee"
        cycle_index = _int(state.get("cycle_index"))
        updated = str(state.get("updated_at", "nooit"))
        return (
            f"sleep={active}, running={running}, cycle={cycle_index}, "
            f"tick={self.settings.sleep_tick_seconds:g}s, updated={updated}, "
            f"state={self.state_path}, log={self.log_path}"
        )

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"start", "on", "aan", "sleep", "slaap", "slapen"}:
            return self.enter(reason="console").context_text()
        if command in {"stop", "off", "uit", "wake", "wakker"}:
            return self.wake(reason="console").context_text()
        if command in {"tick", "read", "live", "maintenance", "onderhoud"}:
            return self.tick(trigger="manual").context_text()
        if command in {"context", "summary", "samenvatting"}:
            return self.context_text()
        if command in {"json", "snapshot"}:
            return self.tick(trigger="manual").to_json()
        return "Onbekend sleep commando. Gebruik: status, start, stop, tick, context, json."

    def _cleanup_generated_noise(self) -> int:
        return self.memory.delete_messages_matching(
            content_like="Nova, nacht-zelftest kort:%",
            role="user",
            limit=200,
        )

    def _run_loop(self) -> None:
        delay = max(10.0, self.settings.sleep_tick_seconds)
        while not self._stop_event.wait(delay):
            if not self.is_sleeping():
                return
            self.tick(trigger="timer")

    def _read_state(self) -> dict[str, object]:
        if not self.state_path.exists():
            return {}
        try:
            value = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}

    def _write_state(
        self,
        *,
        active: bool,
        reason: str,
        last_summary: str,
        cycle_index: int | None = None,
    ) -> None:
        current = self._read_state()
        value = {
            "active": active,
            "reason": reason,
            "cycle_index": _int(current.get("cycle_index")) if cycle_index is None else cycle_index,
            "last_summary": last_summary,
            "updated_at": _now(),
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _write_eye_state(self, *, sleeping: bool, reason: str) -> None:
        mode = "sleep_dark" if sleeping else "awake_soft"
        value = {
            "created_at": _now(),
            "mode": mode,
            "sleeping": sleeping,
            "reason": reason,
            "software_only": True,
            "virtual_controls": {
                "eye_brightness": 0.0 if sleeping else 0.35,
                "screen_brightness": 0.0 if sleeping else 0.35,
                "eyelid_soft": 1.0 if sleeping else 0.15,
                "blink": 0.0,
                "pupil_open": 0.0 if sleeping else 0.5,
                "retinal_gain": 0.0 if sleeping else 1.0,
            },
            "hardware_intent": {
                "target": "eyes",
                "action": "dark" if sleeping else "wake_soft",
                "direct_actuator_control": False,
                "requires_driver": "future_eye_or_avatar_adapter",
            },
        }
        self.eye_state_path.parent.mkdir(parents=True, exist_ok=True)
        self.eye_state_path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _write_layers_state(
        self,
        *,
        active: bool,
        trigger: str,
        cycle_index: int,
        layers: list[SleepLayer],
        experience: SleepExperience,
        dream: SleepDream,
    ) -> None:
        value = {
            "created_at": _now(),
            "active": active,
            "trigger": trigger,
            "cycle_index": cycle_index,
            "experience": asdict(experience),
            "dream_key": dream.key,
            "dream_frame_count": len(dream.frames),
            "retained_layers": [layer.key for layer in layers if layer.retained],
            "filtered_layers": [layer.key for layer in layers if not layer.retained],
            "layers": [asdict(layer) for layer in layers],
            "note": (
                "Sleep replay verwerkt compacte dag/sensorium-features als een gekoppelde ervaring. "
                "Geen raw audio/video, geen LLM-call en geen directe hardware-acties."
            ),
        }
        self.layers_state_path.parent.mkdir(parents=True, exist_ok=True)
        self.layers_state_path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _write_dream_state(self, dream: SleepDream) -> None:
        self.dream_state_path.parent.mkdir(parents=True, exist_ok=True)
        self.dream_state_path.write_text(
            json.dumps(asdict(dream), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _append_log(self, snapshot: SleepSnapshot) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        rows = _read_jsonl(self.log_path)
        rows.append(asdict(snapshot))
        rows = rows[-self.settings.sleep_max_log_entries :]
        text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        if text:
            text += "\n"
        self.log_path.write_text(text, encoding="utf-8")


def _build_sleep_summary(
    *,
    messages: list[MessageItem],
    focus: tuple[str, ...],
    active: bool,
    layers: list[SleepLayer],
) -> str:
    last_user = _last_message(messages, "user")
    last_assistant = _last_message(messages, "assistant")
    mode = "Slaapconsolidatie" if active else "Onderhoudsconsolidatie"
    retained = [layer.key for layer in layers if layer.retained]
    filtered = [layer.key for layer in layers if not layer.retained]
    parts = [
        f"{mode}: {len(messages)} recente gesprekregels op volgorde gezet",
    ]
    if last_user:
        parts.append(f"laatste gebruiker: {_shorten(last_user)}")
    if last_assistant:
        parts.append(f"laatste antwoord: {_shorten(last_assistant)}")
    if focus:
        parts.append(f"geheugenfocus: {', '.join(focus[:5])}")
    if retained:
        parts.append(f"lagen verwerkt: {', '.join(retained[:7])}")
    if filtered:
        parts.append(f"ruis gefilterd: {', '.join(filtered[:5])}")
    parts.append("model-call uit; energie laag; normale herinneringen blijven bewaard")
    return "; ".join(parts)


def _build_sleep_layers(
    settings: Settings,
    *,
    messages: list[MessageItem],
    memories: list[object],
) -> list[SleepLayer]:
    sensorium = _read_json(settings.sensorium_state_path)
    modalities = _modalities_by_key(sensorium)
    vision_live = _read_json(settings.vision_live_state_path)
    visual_cortex = _read_json(settings.visual_cortex_state_path)
    world_model = _read_json(settings.world_model_state_path)
    live_stream = _read_json(settings.live_stream_state_path)

    layers = [
        _vision_sleep_layer(modalities, vision_live, visual_cortex, world_model),
        _simple_modality_layer("hearing", "hearing", modalities),
        _body_sleep_layer(modalities),
        _simple_modality_layer("feeling", "feeling", modalities),
        _chemical_sleep_layer(modalities),
        _memory_sleep_layer(messages, memories),
        _live_stream_sleep_layer(live_stream),
    ]
    return layers


def _build_sleep_experience(
    *,
    cycle_index: int,
    active: bool,
    layers: list[SleepLayer],
    messages: list[MessageItem],
) -> SleepExperience:
    by_key = {layer.key: layer for layer in layers}
    vision = by_key.get("vision")
    hearing = by_key.get("hearing")
    feeling = by_key.get("feeling")
    chemical = by_key.get("chemical")
    body = by_key.get("body")
    memory = by_key.get("memory")
    live_stream = by_key.get("live_stream")
    senses = {
        "vision": _sense_value(vision),
        "hearing": _sense_value(hearing),
        "feel": _sense_value(feeling),
        "smell": _sense_value(chemical),
        "body": _sense_value(body),
        "memory": _sense_value(memory),
        "context": _sense_value(live_stream),
    }
    retained = tuple(layer.key for layer in layers if layer.retained)
    filtered = tuple(layer.key for layer in layers if not layer.retained)
    last_user = _last_message(messages, "user")
    summary = _join_parts(
        "Gekoppelde slaapervaring",
        f"vision+hearing+feel+smell horen bij dezelfde context",
        f"laatste_user={_shorten(last_user, 80) if last_user else 'geen'}",
        f"retained={','.join(retained) or 'geen'}",
        f"filtered={','.join(filtered) or 'geen'}",
    )
    return SleepExperience(
        key=f"nova:experience:sleep:{cycle_index:06d}",
        created_at=_now(),
        cycle_index=cycle_index,
        state="sleeping" if active else "awake",
        senses=senses,
        retained_layers=retained,
        filtered_layers=filtered,
        summary=summary,
    )


def _sense_value(layer: SleepLayer | None) -> str:
    if layer is None:
        return "missing"
    marker = "retained" if layer.retained else "filtered"
    return _shorten(f"{layer.status}/{marker}: {layer.summary}", 220)


def _build_sleep_dream(
    experience: SleepExperience,
    *,
    enabled: bool,
    active: bool,
    max_frames: int,
) -> SleepDream:
    state = "dreaming" if enabled and active else "inactive"
    frames: list[DreamFrame] = []
    if enabled and active:
        phases = (
            ("visual_replay", ("vision",)),
            ("cross_modal_binding", ("vision", "hearing", "feel", "smell")),
            ("body_context_filter", ("body", "context")),
            ("memory_consolidation", ("vision", "hearing", "feel", "smell", "body", "memory", "context")),
        )
        for index, (phase, sense_keys) in enumerate(phases[: max(1, int(max_frames))], start=1):
            linked = {
                key: experience.senses.get(key, "")
                for key in sense_keys
                if experience.senses.get(key)
            }
            frames.append(
                DreamFrame(
                    created_at=_now(),
                    frame_index=index,
                    phase=phase,
                    visualized_scene=_dream_scene_text(phase, experience, linked),
                    synthetic_eye_input=_synthetic_eye_input(phase, experience),
                    brain_packet=_dream_brain_packet(phase, experience),
                    linked_senses=linked,
                )
            )
    summary = (
        "Droomlaag visualiseert sleep-experience als interne eye-input naar visual cortex en memory."
        if frames
        else "Droomlaag niet actief."
    )
    return SleepDream(
        key=f"nova:dream:{experience.cycle_index:06d}",
        created_at=_now(),
        cycle_index=experience.cycle_index,
        state=state,
        enabled=enabled,
        frames=tuple(frames),
        summary=summary,
    )


def _synthetic_eye_input(phase: str, experience: SleepExperience) -> dict[str, object]:
    vision = experience.senses.get("vision", "")
    return {
        "source": "sleep_dream",
        "packet_type": "synthetic_eye_input",
        "camera_active": False,
        "eyes_dark": True,
        "raw_pixels": False,
        "phase": phase,
        "objects": _extract_csv_field(vision, "objects"),
        "faces": _extract_csv_field(vision, "faces"),
        "attention_targets": _extract_csv_field(vision, "focus"),
        "scene": _shorten(vision, 180),
        "internal_brightness": 0.08,
        "internal_contrast": 0.42,
        "retinal_gain": 0.0,
        "note": "Mentale visualisatie; geen camera frame en geen raw video.",
    }


def _dream_brain_packet(phase: str, experience: SleepExperience) -> dict[str, object]:
    return {
        "target_layers": ("retina_proxy", "visual_cortex", "world_model", "hippocampus", "memory"),
        "phase": phase,
        "mode": "internal_replay",
        "action_gate": "no_motor_output",
        "hardware_output": False,
        "cycle_index": experience.cycle_index,
        "retained_layers": experience.retained_layers,
        "filtered_layers": experience.filtered_layers,
        "memory_intent": "bind_cross_modal_experience",
    }


def _dream_scene_text(
    phase: str,
    experience: SleepExperience,
    linked_senses: dict[str, str],
) -> str:
    if phase == "visual_replay":
        return _shorten(f"Nova ziet intern opnieuw: {experience.senses.get('vision', 'geen vision')}", 240)
    if phase == "cross_modal_binding":
        return _shorten(
            " + ".join(
                f"{key}:{value}" for key, value in linked_senses.items()
            ),
            260,
        )
    if phase == "body_context_filter":
        return _shorten(
            f"body/context filter: {experience.senses.get('body', '')}; {experience.senses.get('context', '')}",
            240,
        )
    return _shorten(f"memory binding: {experience.summary}", 240)


def _extract_csv_field(text: str, key: str) -> list[str]:
    match = re.search(rf"\b{re.escape(key)}=([^;]+)", text)
    if not match:
        return []
    value = match.group(1)
    value = value.split("...", 1)[0]
    return [item.strip() for item in value.split(",") if item.strip() and item.strip() != "geen"][:8]


def _vision_sleep_layer(
    modalities: dict[str, dict[str, object]],
    vision_live: dict[str, object],
    visual_cortex: dict[str, object],
    world_model: dict[str, object],
) -> SleepLayer:
    vision = modalities.get("vision", {})
    last_frame = vision_live.get("last_frame") if isinstance(vision_live.get("last_frame"), dict) else {}
    eye_light = vision_live.get("eye_light") if isinstance(vision_live.get("eye_light"), dict) else {}
    faces = _string_list(last_frame.get("faces"))
    attention = _string_list(last_frame.get("attention_targets"))
    objects = _string_list(last_frame.get("objects"))
    cortex_targets = _string_list(visual_cortex.get("attention_targets"))
    planning = _string_list(world_model.get("planning_hints"))
    available = bool(vision_live.get("available")) or str(vision.get("status", "")) == "available"
    salience = 0.72 if faces else 0.42 if available else 0.12
    status = "available" if available else str(vision.get("status", "offline") or "offline")
    summary = _join_parts(
        "vision",
        status,
        f"pattern={vision_live.get('active_pattern_label') or vision_live.get('active_pattern_id') or 'geen'}",
        f"faces={','.join(faces[:3]) or 'geen'}",
        f"focus={','.join(attention[:4] or cortex_targets[:4]) or 'basis'}",
        f"objects={','.join(objects[:5]) or 'geen'}",
        f"eye={eye_light.get('condition', 'unknown')}",
        f"world={world_model.get('mode', 'unknown')}",
        f"planning={','.join(planning[:3]) or 'geen'}",
    )
    return SleepLayer("vision", status, salience, _retain_layer(status, salience), summary)


def _simple_modality_layer(
    key: str,
    label: str,
    modalities: dict[str, dict[str, object]],
) -> SleepLayer:
    item = modalities.get(key, {})
    status = str(item.get("status", "missing") or "missing")
    salience = _status_salience(status)
    summary = _join_parts(label, status, _shorten(str(item.get("summary", "")), 130))
    return SleepLayer(label, status, salience, _retain_layer(status, salience), summary)


def _body_sleep_layer(modalities: dict[str, dict[str, object]]) -> SleepLayer:
    keys = ("body", "movement", "touch", "proximity", "thermoception", "interoception")
    parts = []
    salience = 0.0
    status = "nominal"
    for key in keys:
        item = modalities.get(key, {})
        item_status = str(item.get("status", "missing") or "missing")
        salience = max(salience, _status_salience(item_status))
        if item_status in {"safe_stop", "critical", "hot", "error", "watch", "detected", "near"}:
            status = item_status
        parts.append(f"{key}={item_status}")
    summary = "body " + ", ".join(parts)
    return SleepLayer("body", status, salience, _retain_layer(status, salience), summary)


def _chemical_sleep_layer(modalities: dict[str, dict[str, object]]) -> SleepLayer:
    chemical = modalities.get("chemical", {})
    taste = modalities.get("taste_proxy", {})
    status = str(chemical.get("status", "missing") or "missing")
    taste_status = str(taste.get("status", "missing") or "missing")
    salience = max(_status_salience(status), _status_salience(taste_status))
    summary = _join_parts(
        "chemical/smell",
        status,
        _shorten(str(chemical.get("summary", "")), 120),
        f"taste_proxy={taste_status}",
    )
    return SleepLayer("chemical", status, salience, _retain_layer(status, salience), summary)


def _memory_sleep_layer(messages: list[MessageItem], memories: list[object]) -> SleepLayer:
    last_user = _last_message(messages, "user")
    focus = _focus_from_memory(memories)
    summary = _join_parts(
        "memory",
        "consolidating",
        f"messages={len(messages)}",
        f"focus={','.join(focus[:5]) or 'basis'}",
        f"last_user={_shorten(last_user, 70) if last_user else 'geen'}",
    )
    return SleepLayer("memory", "consolidating", 0.66 if messages else 0.36, True, summary)


def _live_stream_sleep_layer(live_stream: dict[str, object]) -> SleepLayer:
    focus = _string_list(live_stream.get("active_focus"))
    signal_count = _int(live_stream.get("signal_count"))
    intent_count = _int(live_stream.get("intent_count"))
    status = str(live_stream.get("mode", "missing") or "missing")
    salience = 0.48 if focus else 0.18
    summary = _join_parts(
        "live_stream",
        status,
        f"signals={signal_count}",
        f"intents={intent_count}",
        f"focus={','.join(focus[:6]) or 'basis'}",
    )
    return SleepLayer("live_stream", status, salience, _retain_layer(status, salience), summary)


def _read_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _modalities_by_key(sensorium: dict[str, object]) -> dict[str, dict[str, object]]:
    raw = sensorium.get("modalities")
    if not isinstance(raw, list):
        return {}
    result: dict[str, dict[str, object]] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key", "")).strip()
        if key:
            result[key] = item
    return result


def _string_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, tuple):
        return [str(item) for item in value if str(item).strip()]
    return []


def _status_salience(status: str) -> float:
    lowered = status.lower()
    if lowered in {"safe_stop", "critical", "hot", "error"}:
        return 0.95
    if lowered in {"watch", "detected", "felt", "near"}:
        return 0.72
    if lowered in {"available", "active", "configured", "consolidating"}:
        return 0.52
    if lowered in {"nominal", "safe", "clear", "quiet"}:
        return 0.20
    if lowered in {"offline", "missing", "disabled", "standby"}:
        return 0.08
    return 0.24


def _retain_layer(status: str, salience: float) -> bool:
    lowered = status.lower()
    if lowered in {"offline", "missing", "disabled", "standby", "clear", "quiet"} and salience < 0.35:
        return False
    return salience >= 0.35 or lowered in {"watch", "detected", "felt", "near", "critical", "hot", "error"}


def _join_parts(*parts: object) -> str:
    return "; ".join(str(part).strip() for part in parts if str(part).strip())


def _last_message(messages: list[MessageItem], role: str) -> str:
    for message in reversed(messages):
        if message.role == role and message.content.strip():
            return message.content
    return ""


def _focus_from_memory(memories: object) -> tuple[str, ...]:
    values: list[str] = []
    for item in memories:
        key = str(getattr(item, "key", "")).strip()
        if not key.startswith("nova:"):
            continue
        if key in {"nova:sleep:latest_summary", "nova:sleep:last_cycle"}:
            continue
        label = key.removeprefix("nova:")
        if label and label not in values:
            values.append(label)
    return tuple(values[:6])


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
    except (OSError, json.JSONDecodeError):
        return []
    return rows


def _shorten(value: str, max_length: int = 90) -> str:
    cleaned = re.sub(r"\s+", " ", value.strip()).strip(" .,!?:;")
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 3].rstrip() + "..."


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _int(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
