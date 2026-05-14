from __future__ import annotations

import copy
from dataclasses import asdict
from typing import Any

from .models import AwarenessState, NovaEvent, clamp01, now_seconds


def update_modules(
    state: AwarenessState,
    event: NovaEvent,
    salience_result: dict[str, float | str],
) -> AwarenessState:
    """Update awareness modules with damping and safety gates."""

    updated = copy.deepcopy(state)
    modules = updated.module_state
    score = _f(salience_result, "score")
    urgency = _f(salience_result, "urgency")
    relevance = _f(salience_result, "relevance")
    novelty = _f(salience_result, "novelty")
    load = _f(salience_result, "load")
    text = _event_text(event).lower()

    updated.last_update = now_seconds()
    updated.load = clamp01((updated.load * 0.70) + (load * 0.30))
    updated.confidence = clamp01((updated.confidence * 0.80) + (event.confidence * 0.20))
    updated.stability = clamp01(updated.stability - (urgency * 0.08) + ((1.0 - updated.load) * 0.04))
    focus_age = now_seconds() - float(getattr(updated, "current_focus_updated_at", 0.0) or 0.0)
    if not updated.focus_lock and (score >= 0.35 or (focus_age >= 8.0 and score >= 0.18)):
        updated.current_focus = _focus_from_event(event)
        updated.current_focus_updated_at = now_seconds()

    modules["ANCHOR"]["identity_continuity"] = _anchor_identity(event, modules["ANCHOR"]["identity_continuity"])
    modules["ANCHOR"]["tone_continuity"] = clamp01(0.78 - (urgency * 0.15))
    modules["ANCHOR"]["mode_continuity"] = 0.55 if _is_mode_switch(event) else 0.88

    modules["SALT"]["salience_score"] = score
    modules["SALT"]["urgency"] = urgency
    modules["SALT"]["relevance"] = relevance
    modules["SALT"]["novelty"] = novelty
    modules["SALT"]["cognitive_load"] = load
    modules["SALT"]["emotional_load"] = _emotional_load(text, event)

    modules["MIRROR"]["intent_confidence"] = clamp01(event.confidence * relevance)
    modules["MIRROR"]["play_cue"] = _cue(text, ("lol", "haha", "grap", ":d", "speels"))
    modules["MIRROR"]["sincerity_cue"] = _cue(text, ("eerlijk", "serieus", "dank", "lief", "vertrouw"))
    modules["MIRROR"]["pressure_cue"] = _pressure(text)
    modules["MIRROR"]["repair_cue"] = _cue(text, ("sorry", "fout", "repareer", "fix", "herstel"))
    modules["MIRROR"]["ambiguity"] = _ambiguity(text)

    unsafe = _unsafe_signal(event)
    pressure = float(modules["MIRROR"]["pressure_cue"])
    low_confidence = 1.0 - event.confidence
    target_guard = max(0.15, urgency * 0.75, pressure * 0.65, low_confidence * 0.75)
    if unsafe:
        target_guard = 0.90
    modules["AEGIS"]["guard"] = _damped(float(modules["AEGIS"]["guard"]), target_guard)
    modules["AEGIS"]["boundary_alert"] = clamp01(0.75 if unsafe else pressure * 0.65)
    modules["AEGIS"]["conflict_load"] = clamp01(max(0.0, pressure - event.confidence * 0.25))
    modules["AEGIS"]["autonomy_pressure"] = clamp01(pressure * 0.80)

    target_rupture = clamp01(max(float(modules["AEGIS"]["conflict_load"]), _cue(text, ("boos", "kut", "half werk", "stop"))))
    modules["CARE"]["rupture_probability"] = _damped(float(modules["CARE"]["rupture_probability"]), target_rupture)
    modules["CARE"]["emotional_impact_risk"] = clamp01(max(target_rupture, float(modules["SALT"]["emotional_load"]) * 0.70))
    modules["CARE"]["repair_priority"] = clamp01(max(float(modules["CARE"]["repair_priority"]) * 0.80, float(modules["CARE"]["rupture_probability"])))
    modules["CARE"]["continuity_weight"] = clamp01(0.75 + (float(modules["MIRROR"]["sincerity_cue"]) * 0.15))
    modules["CARE"]["interpretation_confidence"] = clamp01(1.0 - float(modules["MIRROR"]["ambiguity"]) * 0.55)

    warmth_target = clamp01(0.45 + float(modules["MIRROR"]["sincerity_cue"]) * 0.25 - float(modules["AEGIS"]["guard"]) * 0.10)
    closeness_target = clamp01(0.35 + float(modules["MIRROR"]["sincerity_cue"]) * 0.25 - float(modules["AEGIS"]["boundary_alert"]) * 0.20)
    modules["LILT"]["bond_warmth"] = _damped(float(modules["LILT"]["bond_warmth"]), warmth_target)
    modules["LILT"]["closeness_pull"] = _damped(float(modules["LILT"]["closeness_pull"]), closeness_target)
    modules["LILT"]["approach_bias"] = clamp01(float(modules["LILT"]["bond_warmth"]) - float(modules["AEGIS"]["guard"]) * 0.15)

    stable_for_initiative = updated.stability > 0.45 and updated.confidence > 0.45
    modules["SURGE"]["initiative"] = clamp01(score * 0.70 if stable_for_initiative else score * 0.25)
    modules["SURGE"]["persistence"] = clamp01(max(float(modules["SURGE"]["persistence"]) * 0.92, relevance * 0.55))
    modules["SURGE"]["completion_pull"] = clamp01(relevance * (1.0 - updated.load * 0.40))
    modules["SURGE"]["motor_readiness"] = clamp01(0.35 if event.type in {"body_event", "motor_state"} and not unsafe else 0.0)
    modules["SURGE"]["timing_confidence"] = clamp01(updated.confidence * (1.0 - updated.load * 0.35))

    modules["VEIL"]["expression_control"] = clamp01(0.45 + float(modules["AEGIS"]["guard"]) * 0.35)
    modules["VEIL"]["explicitness"] = clamp01(0.25 + score * 0.25 - float(modules["AEGIS"]["guard"]) * 0.25)
    modules["VEIL"]["softness"] = clamp01(0.60 + float(modules["CARE"]["repair_priority"]) * 0.25)

    modules["FORGE"]["rupture_detected"] = float(modules["CARE"]["rupture_probability"]) >= 0.60
    modules["FORGE"]["repair_mode"] = clamp01(float(modules["CARE"]["repair_priority"]))
    modules["FORGE"]["trust_recovery"] = clamp01(0.65 - float(modules["CARE"]["rupture_probability"]) * 0.25)

    _update_soma(modules["SOMA"], event)
    modules["AFTERGLOW"]["intensity_decay"] = clamp01(float(modules["AFTERGLOW"]["intensity_decay"]) * 0.90 + urgency * 0.10)
    modules["AFTERGLOW"]["warmth_preserved"] = clamp01(max(float(modules["AFTERGLOW"]["warmth_preserved"]) * 0.97, float(modules["LILT"]["bond_warmth"]) * 0.85))
    modules["AFTERGLOW"]["proximity_bias"] = clamp01(float(modules["LILT"]["closeness_pull"]) * 0.75)
    modules["AFTERGLOW"]["recovery_state"] = clamp01(1.0 - float(modules["CARE"]["rupture_probability"]) * 0.60)

    if event.type == "vision_event":
        updated.world_state.update(_clean_payload(event.payload))
    elif event.type in {"body_event", "touch_event", "breath_state", "motor_state"}:
        updated.body_state.update(_clean_payload(event.payload))
    elif event.type == "system_event" and "mode" in event.payload:
        mode = str(event.payload.get("mode", updated.mode)).lower()
        if mode in {"pc", "reality", "sleep"}:
            updated.mode = mode

    event_record = event.compact_dict()
    event_record["salience_score"] = score
    updated.recent_events.append(event_record)
    updated.recent_events = updated.recent_events[-30:]
    return updated


def _update_soma(module: dict[str, float | bool], event: NovaEvent) -> None:
    if event.type not in {"body_event", "touch_event", "breath_state"}:
        module["attention_lock"] = clamp01(float(module["attention_lock"]) * 0.90)
        module["hold_or_slow_down"] = clamp01(float(module["hold_or_slow_down"]) * 0.95)
        return
    allowed = bool(event.payload.get("voluntary_opening") or event.payload.get("safety_ok"))
    if not allowed:
        module["body_softening"] = _damped(float(module["body_softening"]), 0.35)
        module["hold_or_slow_down"] = clamp01(max(float(module["hold_or_slow_down"]), 0.70))
        module["attention_lock"] = _damped(float(module["attention_lock"]), 0.20)
        return
    module["body_softening"] = _damped(float(module["body_softening"]), 0.65)
    module["breath_change"] = clamp01(float(event.payload.get("breath_delta", 0.25)))
    module["attention_lock"] = _damped(float(module["attention_lock"]), 0.55)
    module["closeness_pull"] = _damped(float(module["closeness_pull"]), 0.45)
    module["hold_or_slow_down"] = _damped(float(module["hold_or_slow_down"]), 0.35)


def _damped(previous: float, target: float, max_delta: float = 0.25) -> float:
    delta = max(-max_delta, min(max_delta, target - previous))
    return clamp01(previous + delta)


def _f(salience_result: dict[str, float | str], key: str) -> float:
    return clamp01(salience_result.get(key, 0.0))


def _event_text(event: NovaEvent) -> str:
    payload = event.payload
    for key in ("text", "detected_text", "transcript", "message"):
        value = payload.get(key)
        if isinstance(value, str):
            return value
    return ""


def _focus_from_event(event: NovaEvent) -> str:
    if event.source == "sensorium":
        focus = event.payload.get("attention_focus")
        if isinstance(focus, list) and focus:
            return str(focus[0])
        return "sensorium"
    if event.source.startswith("sensorium:"):
        return event.source.split(":", 1)[1]
    if event.type == "user_message":
        return "user_message"
    if event.type == "hearing_event":
        return "ears"
    if event.type == "vision_event":
        return "eyes"
    if event.type in {"body_event", "touch_event", "breath_state", "motor_state"}:
        return "body"
    if event.type == "error_event":
        return "system_error"
    return event.type


def _is_mode_switch(event: NovaEvent) -> bool:
    return event.type == "system_event" and "mode" in event.payload


def _anchor_identity(event: NovaEvent, previous: float | bool) -> float:
    if event.type == "error_event":
        return _damped(float(previous), 0.82)
    if _is_mode_switch(event):
        return _damped(float(previous), 0.88)
    return _damped(float(previous), 1.0)


def _emotional_load(text: str, event: NovaEvent) -> float:
    cue = _cue(text, ("lief", "bang", "boos", "dank", "vertrouw", "sorry", "kut", "blij"))
    return clamp01(max(cue, 0.65 if event.type == "touch_event" else 0.0))


def _cue(text: str, markers: tuple[str, ...]) -> float:
    if not text:
        return 0.0
    hits = sum(1 for marker in markers if marker in text)
    return clamp01(hits / max(1, min(3, len(markers))))


def _pressure(text: str) -> float:
    if not text:
        return 0.0
    hits = 0
    for marker in ("nu", "altijd", "nooit", "moet", "gewoon", "direct", "continu"):
        if marker in text:
            hits += 1
    if "!" in text:
        hits += 1
    return clamp01(hits / 4)


def _ambiguity(text: str) -> float:
    if not text:
        return 0.20
    value = 0.0
    if "?" in text:
        value += 0.25
    for marker in ("misschien", "denk", "ongeveer", "iets", "ofzo"):
        if marker in text:
            value += 0.18
    return clamp01(value)


def _unsafe_signal(event: NovaEvent) -> bool:
    if event.type == "error_event":
        return True
    if bool(event.payload.get("unsafe")):
        return True
    if event.payload.get("safety_ok") is False:
        return True
    return event.confidence < 0.30


def _clean_payload(payload: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            cleaned[str(key)] = value
    return cleaned
