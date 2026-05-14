from __future__ import annotations

from .config import Settings
from .input_event_core import InputEvent, build_input_event
from .thought_core import ThoughtSnapshot


class ThoughtProcessor:
    """Regulates local thought summaries into low-cost working-memory events."""

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings

    def process_snapshot(self, snapshot: ThoughtSnapshot | None) -> InputEvent:
        if snapshot is None:
            return build_input_event(
                source="thought",
                kind="disabled",
                payload={},
                confidence=0.0,
                salience=0.0,
                tags=("offline",),
                enabled=False,
            )
        return self.process_summary(
            summary=snapshot.summary,
            focus=tuple(snapshot.focus),
            satisfaction=snapshot.satisfaction,
            tick_index=snapshot.tick_index,
        )

    def process_summary(
        self,
        *,
        summary: str,
        focus: tuple[str, ...] = (),
        satisfaction: float = 0.0,
        tick_index: int = 0,
    ) -> InputEvent:
        salience = 0.18
        lowered = summary.lower()
        if any(word in lowered for word in ("fout", "veilig", "project", "code", "sensor", "hearing")):
            salience = 0.35
        return build_input_event(
            source="thought",
            kind="summary",
            payload={
                "summary": summary,
                "focus": list(focus),
                "satisfaction": satisfaction,
                "tick_index": tick_index,
            },
            confidence=0.65,
            salience=salience,
            tags=("thought",),
        )

    def status_text(self) -> str:
        state = "aan" if self.settings.thoughts_enabled else "uit"
        return f"thought_processor={state}, source=thought_core"


def build_thought_processor(settings: Settings) -> ThoughtProcessor:
    return ThoughtProcessor(settings=settings)
