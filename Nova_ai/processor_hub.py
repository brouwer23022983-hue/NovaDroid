from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from .body_processor import BodyProcessor, build_body_processor
from .config import Settings
from .hearing_processor import HearingProcessor, build_hearing_processor
from .input_regulator_core import InputRegulatorCore, RegulatedInput, build_input_regulator_core
from .sensor_array_processor import SensorArrayProcessor, build_sensor_array_processor
from .speech_processor import SpeechProcessor, build_speech_processor
from .thought_processor import ThoughtProcessor, build_thought_processor
from .text_input_processor import TextInputProcessor, build_text_input_processor
from .vision_processor import VisionProcessor, build_vision_processor


@dataclass(frozen=True)
class ProcessorHubSnapshot:
    created_at: str
    regulated_inputs: tuple[RegulatedInput, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        if not self.regulated_inputs:
            return "processors: geen inputs"
        return "\n".join(item.context_text() for item in self.regulated_inputs)


class ProcessorHub:
    """Status/snapshot facade for separate processors.

    This is only an overview layer. It does not replace the individual
    processors and it does not decide Nova's behavior.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        regulator: InputRegulatorCore | None = None,
        hearing: HearingProcessor | None = None,
        speech: SpeechProcessor | None = None,
        vision: VisionProcessor | None = None,
        body: BodyProcessor | None = None,
        sensor_array: SensorArrayProcessor | None = None,
        thought: ThoughtProcessor | None = None,
        text: TextInputProcessor | None = None,
    ) -> None:
        self.settings = settings
        self.regulator = regulator or build_input_regulator_core(settings)
        self.hearing = hearing or build_hearing_processor(settings)
        self.speech = speech or build_speech_processor(settings)
        self.vision = vision or build_vision_processor(settings)
        self.body = body or build_body_processor(settings)
        self.sensor_array = sensor_array or build_sensor_array_processor(settings)
        self.thought = thought or build_thought_processor(settings)
        self.text = text or build_text_input_processor(settings)

    def capture_snapshot(self) -> ProcessorHubSnapshot:
        events = [
            self.hearing.capture_event(),
            self.vision.capture_event(),
            self.body.capture_event(),
            self.sensor_array.capture().to_event(),
            self.thought.process_summary(summary="processor heartbeat", focus=("processors",)),
            self.text.process_text("processor heartbeat").event,
        ]
        return ProcessorHubSnapshot(
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            regulated_inputs=tuple(self.regulator.process(event) for event in events),
        )

    def status_text(self) -> str:
        return "\n".join(
            [
                "processors=aan",
                self.regulator.status_text(),
                self.hearing.status_text(),
                self.speech.status_text(),
                self.vision.status_text(),
                self.body.status_text(),
                self.sensor_array.status_text(),
                self.thought.status_text(),
                self.text.status_text(),
            ]
        )

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"live", "read", "tick", "snapshot"}:
            return self.capture_snapshot().context_text()
        if command in {"json"}:
            return self.capture_snapshot().to_json()
        if command.startswith("speech "):
            result = self.speech.process_text(text.split(" ", 1)[1])
            return self.regulator.process(result.event).context_text()
        return "Onbekend processor commando. Gebruik: status, live, json, speech <tekst>."


def build_processor_hub(settings: Settings) -> ProcessorHub:
    return ProcessorHub(settings=settings)
