from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .input_event_core import InputEvent, build_input_event
from .speech_input_core import filter_talk_request, should_stop_talk_mode


@dataclass(frozen=True)
class SpeechProcessorResult:
    event: InputEvent
    should_answer: bool
    text: str
    reason: str


class SpeechProcessor:
    """Regulates transcript text before it can reach the brain/model."""

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings

    def process_text(self, text: str) -> SpeechProcessorResult:
        raw = " ".join(text.strip().split())
        if not raw:
            event = build_input_event(
                source="speech",
                kind="empty",
                payload={"text": ""},
                confidence=0.0,
                salience=0.0,
                tags=("empty",),
                enabled=False,
            )
            return SpeechProcessorResult(event=event, should_answer=False, text="", reason="leeg")

        if should_stop_talk_mode(raw):
            event = build_input_event(
                source="speech",
                kind="stop_command",
                payload={"raw_text": raw, "text": raw},
                confidence=0.95,
                salience=0.85,
                tags=("request", "stop"),
            )
            return SpeechProcessorResult(event=event, should_answer=False, text=raw, reason="stop")

        gate = filter_talk_request(
            raw,
            wake_words=self.settings.talk_wake_words,
            require_wake_word=self.settings.talk_require_wake_word,
            min_request_chars=self.settings.talk_min_request_chars,
        )
        if gate.should_answer:
            event = build_input_event(
                source="speech",
                kind="wake_request",
                payload={"raw_text": raw, "text": gate.text},
                confidence=0.82,
                salience=0.65,
                tags=("request",),
            )
            return SpeechProcessorResult(
                event=event,
                should_answer=True,
                text=gate.text,
                reason="wake-request",
            )

        event = build_input_event(
            source="speech",
            kind="background_transcript",
            payload={"raw_text": raw, "reason": gate.reason},
            confidence=0.55,
            salience=0.15,
            tags=("background",),
        )
        return SpeechProcessorResult(
            event=event,
            should_answer=False,
            text=raw,
            reason=gate.reason,
        )

    def status_text(self) -> str:
        wake = self.settings.talk_wake_words if self.settings.talk_require_wake_word else "uit"
        return f"speech_processor=aan, wake_word={wake}, min_chars={self.settings.talk_min_request_chars}"


def build_speech_processor(settings: Settings) -> SpeechProcessor:
    return SpeechProcessor(settings=settings)
