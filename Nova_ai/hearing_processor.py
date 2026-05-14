from __future__ import annotations

from .audio_sensor_core import AudioSensorCore, build_audio_sensor_core
from .config import Settings
from .input_event_core import InputEvent, build_input_event


class HearingProcessor:
    """Regulates microphone/ear configuration into hearing events.

    It does not record audio and does not transcribe speech. That stays in the
    speech layer.
    """

    def __init__(self, *, settings: Settings, hearing: AudioSensorCore | None = None) -> None:
        self.settings = settings
        self.hearing = hearing or build_audio_sensor_core(settings)

    def capture_event(self) -> InputEvent:
        try:
            config = self.hearing.load_config()
        except Exception as exc:
            return build_input_event(
                source="hearing",
                kind="error",
                payload={"message": str(exc)},
                confidence=0.20,
                salience=0.35,
                tags=("error", "audio"),
            )

        if not config:
            return build_input_event(
                source="hearing",
                kind="configuration",
                payload={
                    "status": "offline",
                    "config_path": str(self.settings.audio_ears_config_path),
                },
                confidence=0.10,
                salience=0.0,
                tags=("offline", "audio"),
                enabled=False,
            )

        return build_input_event(
            source="hearing",
            kind="configuration",
            payload={
                "status": "configured",
                "mode": config.mode,
                "device_name": config.device_name,
                "expected_channels": config.expected_channels,
                "left_channel": config.left.channel,
                "right_channel": config.right.channel,
            },
            confidence=0.75,
            salience=0.20,
            tags=("configured", "audio"),
        )

    def status_text(self) -> str:
        event = self.capture_event()
        state = event.payload.get("status", event.kind)
        return f"hearing_processor={state}, enabled={str(event.enabled).lower()}, source=audio_sensor_core"


def build_hearing_processor(settings: Settings) -> HearingProcessor:
    return HearingProcessor(settings=settings)
