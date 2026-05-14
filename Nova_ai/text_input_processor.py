from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .input_event_core import InputEvent, build_input_event


@dataclass(frozen=True)
class TextInputProcessorResult:
    event: InputEvent
    text: str
    reason: str


class TextInputProcessor:
    """Regulates already-clean typed text.

    Typing is not hearing: there is no microphone, no STT and no acoustic
    uncertainty. It still needs the same routing contract as speech.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings

    def process_text(self, text: str) -> TextInputProcessorResult:
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            event = build_input_event(
                source="text",
                kind="empty",
                payload={"text": ""},
                confidence=0.0,
                salience=0.0,
                tags=("empty",),
                enabled=False,
            )
            return TextInputProcessorResult(event=event, text="", reason="leeg")

        tags = ["typed", "request"]
        lowered = cleaned.lower()
        if any(word in lowered for word in ("code", "project", "bestand", "script", "core", "upgrade")):
            tags.extend(("project", "code"))
        if any(word in lowered for word in ("stop", "gevaar", "veilig", "noodstop", "fout")):
            tags.append("safety")

        salience = 0.62 if "request" in tags else 0.30
        if "project" in tags:
            salience = max(salience, 0.70)
        if "safety" in tags:
            salience = max(salience, 0.85)

        event = build_input_event(
            source="text",
            kind="typed_request",
            payload={"text": cleaned},
            confidence=0.96,
            salience=salience,
            tags=tuple(tags),
        )
        return TextInputProcessorResult(event=event, text=cleaned, reason="typed")

    def status_text(self) -> str:
        return "text_input_processor=aan, source=typing, gate=input_regulator"


def build_text_input_processor(settings: Settings) -> TextInputProcessor:
    return TextInputProcessor(settings=settings)
