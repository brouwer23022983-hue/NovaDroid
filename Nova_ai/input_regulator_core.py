from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from .config import Settings
from .input_event_core import InputEvent, build_input_event


@dataclass(frozen=True)
class RegulatedInput:
    event: InputEvent
    status: str
    routes: tuple[str, ...]
    priority: float
    reason: str
    action_gate: str = "cognitive_only"

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        routes = ",".join(self.routes) if self.routes else "none"
        return (
            f"input_regulator status={self.status}, source={self.event.source}, kind={self.event.kind}, "
            f"routes={routes}, priority={self.priority:.2f}, gate={self.action_gate}, reason={self.reason}"
        )


class InputRegulatorCore:
    """Routes raw input events to the right local layer.

    This is regulation, not behavior scripting. It does not answer, move motors,
    edit files or call a model.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings

    def process(self, event: InputEvent) -> RegulatedInput:
        if not self.settings.input_regulator_enabled:
            return RegulatedInput(
                event=event,
                status="disabled",
                routes=(),
                priority=0.0,
                reason="input regulator staat uit",
            )
        if not event.enabled:
            return RegulatedInput(
                event=event,
                status="ignored",
                routes=(),
                priority=0.0,
                reason="bron staat uit",
            )

        routes = _routes_for(event)
        priority = _priority_for(event, routes)
        gate = _gate_for(event, routes)
        status = "routed" if routes else "ignored"
        reason = "signaal gerouteerd" if routes else "geen bruikbare route"
        return RegulatedInput(
            event=event,
            status=status,
            routes=routes,
            priority=priority,
            reason=reason,
            action_gate=gate,
        )

    def status_text(self) -> str:
        state = "aan" if self.settings.input_regulator_enabled else "uit"
        return f"input_regulator={state}, routes=text/hearing/speech/vision/sensor_array/thought/body"

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"demo", "tick"}:
            event = build_input_event(
                source="speech",
                kind="transcript",
                payload={"text": "demo"},
                confidence=0.80,
                salience=0.45,
                tags=("request",),
            )
            return self.process(event).context_text()
        if command in {"json", "snapshot"}:
            event = build_input_event(source="thought", kind="tick", payload={"demo": True})
            return self.process(event).to_json()
        return "Onbekend input-regulator commando. Gebruik: status, demo, json."


def build_input_regulator_core(settings: Settings) -> InputRegulatorCore:
    return InputRegulatorCore(settings=settings)


def _routes_for(event: InputEvent) -> tuple[str, ...]:
    routes: list[str] = []
    source = event.source
    kind = event.kind
    tags = set(event.tags)

    if source == "text":
        routes.extend(("text_input_processor", "attention", "working_memory", "brain"))
    elif source in {"hearing", "audio", "microphone"}:
        routes.extend(("hearing_processor", "subconscious", "attention"))
        if kind in {"transcript", "speech", "wake_request"}:
            routes.append("speech_processor")
    elif source == "speech":
        routes.extend(("speech_processor", "attention", "working_memory"))
        if kind in {"wake_request", "user_request", "stop_command"} or "request" in tags:
            routes.append("brain")
        elif kind == "background_transcript":
            routes.append("subconscious")
    elif source == "vision":
        routes.extend(("vision_processor", "sensorium", "attention"))
    elif source in {"sensor_array", "imu", "gyro"}:
        routes.extend(("sensor_array_processor", "body_runtime", "sensorium"))
    elif source in {"body", "body_input"}:
        routes.extend(("body_processor", "body_runtime", "sensorium"))
    elif source == "thought":
        routes.extend(("thought_processor", "working_memory"))
    elif source == "memory":
        routes.extend(("memory", "working_memory"))

    if event.salience >= 0.70 and "working_memory" not in routes:
        routes.append("working_memory")
    if tags & {"safety", "fall", "collision", "overcurrent", "overheat"}:
        routes.extend(("safety", "reflex"))
    if tags & {"code", "project"}:
        routes.extend(("attention", "project_context"))

    return tuple(dict.fromkeys(routes))


def _priority_for(event: InputEvent, routes: tuple[str, ...]) -> float:
    priority = max(event.salience, event.confidence * 0.35)
    if "safety" in routes or "reflex" in routes:
        priority = max(priority, 0.90)
    if "brain" in routes:
        priority = max(priority, 0.55)
    return max(0.0, min(1.0, priority))


def _gate_for(event: InputEvent, routes: tuple[str, ...]) -> str:
    if "safety" in routes or "reflex" in routes:
        return "local_safety"
    if event.source in {"sensor_array", "imu", "gyro", "body", "body_input"}:
        return "body_runtime_only"
    return "cognitive_only"
