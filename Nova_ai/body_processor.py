from __future__ import annotations

from dataclasses import asdict

from .body_input_core import BodyInputCore, build_body_input_core
from .body_runtime_core import BodyRuntimeCore, build_body_runtime_core
from .config import Settings
from .input_event_core import InputEvent, build_input_event
from .reflex_core import ReflexCore, build_reflex_core


class BodyProcessor:
    """Regulates body-input samples into body-runtime events."""

    def __init__(
        self,
        *,
        settings: Settings,
        body_input: BodyInputCore | None = None,
        body: BodyRuntimeCore | None = None,
        reflex: ReflexCore | None = None,
    ) -> None:
        self.settings = settings
        self.body_input = body_input or build_body_input_core(settings)
        self.body = body or build_body_runtime_core(settings)
        self.reflex = reflex or build_reflex_core(settings)

    def capture_event(self) -> InputEvent:
        sample = self.body_input.read_sample()
        snapshot = self.body.evaluate(sample.signals)
        reflex_output = self.reflex.evaluate(snapshot)
        critical = sum(1 for event in snapshot.safety_events if event.severity == "critical")
        watch = sum(1 for event in snapshot.safety_events if event.severity == "watch")

        tags = ["body"]
        salience = 0.20
        if sample.errors:
            tags.append("error")
            salience = max(salience, 0.55)
        if critical:
            tags.extend(("safety", "critical"))
            salience = 0.95
        elif watch:
            tags.extend(("safety", "watch"))
            salience = max(salience, 0.65)

        payload = {
            "sample": {
                "driver": sample.driver,
                "signals": [asdict(signal) for signal in sample.signals],
                "errors": list(sample.errors),
            },
            "runtime": {
                "mode": snapshot.mode,
                "homeostasis_score": snapshot.homeostasis_score,
                "safety_events": [asdict(event) for event in snapshot.safety_events],
            },
            "reflex": {
                "mode": reflex_output.mode,
                "motor_enable": reflex_output.motor_enable,
            },
        }
        return build_input_event(
            source="body",
            kind="runtime",
            payload=payload,
            confidence=0.80 if sample.ok else 0.35,
            salience=salience,
            tags=tuple(tags),
        )

    def status_text(self) -> str:
        event = self.capture_event()
        mode = event.payload.get("runtime", {}).get("mode", "unknown")
        return f"body_processor=aan, mode={mode}, gate=body_runtime"


def build_body_processor(settings: Settings) -> BodyProcessor:
    return BodyProcessor(settings=settings)
