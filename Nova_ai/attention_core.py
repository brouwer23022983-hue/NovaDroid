from __future__ import annotations

from dataclasses import dataclass

from .memory import MemoryItem
from .module_core import ModuleSnapshot
from .project_context import broad_project_signal, project_language_signal


@dataclass(frozen=True)
class AttentionDecision:
    project_context: bool
    project_broad: bool
    project_salience: float
    broad_salience: float
    reasons: tuple[str, ...]

    def context_text(self) -> str:
        state = "aan" if self.project_context else "uit"
        scope = "alles" if self.project_broad else "focus"
        reasons = ", ".join(self.reasons) if self.reasons else "rust"
        return (
            f"projectcontext={state}, scope={scope}, "
            f"project_salience={self.project_salience:.2f}, "
            f"broad_salience={self.broad_salience:.2f}, redenen={reasons}"
        )


class AttentionCore:
    """Small local attention state.

    This layer does not choose scripted actions. It keeps a decaying focus value
    from language, module-state and memory, then exposes context to the model.
    """

    PROJECT_THRESHOLD = 0.50
    BROAD_THRESHOLD = 0.60

    def __init__(self) -> None:
        self.project_salience = 0.0
        self.broad_salience = 0.0

    def evaluate(
        self,
        *,
        user_text: str,
        module_snapshot: ModuleSnapshot,
        memories: list[MemoryItem],
    ) -> AttentionDecision:
        language = project_language_signal(user_text)
        broad_language = broad_project_signal(user_text)
        module = _module_project_signal(module_snapshot)
        memory = _memory_project_signal(memories)

        decayed_project = self.project_salience * 0.68
        decayed_broad = self.broad_salience * 0.74
        combined = min(1.0, language + (module * 0.28) + (memory * 0.18))

        self.project_salience = max(decayed_project, language, module, combined)
        self.broad_salience = max(decayed_broad, broad_language)
        if self.project_salience < self.PROJECT_THRESHOLD:
            self.broad_salience = min(self.broad_salience, self.project_salience)

        reasons: list[str] = []
        if language >= 0.50:
            reasons.append("taal")
        if module >= 0.50:
            reasons.append("modulefocus")
        if memory >= 0.25:
            reasons.append("geheugen")
        if decayed_project >= self.PROJECT_THRESHOLD:
            reasons.append("recente-focus")
        if self.broad_salience >= self.BROAD_THRESHOLD:
            reasons.append("breed")

        return AttentionDecision(
            project_context=self.project_salience >= self.PROJECT_THRESHOLD,
            project_broad=(
                self.project_salience >= self.PROJECT_THRESHOLD
                and self.broad_salience >= self.BROAD_THRESHOLD
            ),
            project_salience=self.project_salience,
            broad_salience=self.broad_salience,
            reasons=tuple(reasons),
        )


def _module_project_signal(snapshot: ModuleSnapshot) -> float:
    cues = " ".join(snapshot.cues).lower()
    if "project" in cues or "code" in cues:
        return 0.56
    if snapshot.state.get("goal_salience", 0.0) >= 0.70 and snapshot.state.get("focus_lock", 0.0) >= 0.55:
        return 0.42
    return 0.0


def _memory_project_signal(memories: list[MemoryItem]) -> float:
    strongest = 0.0
    for item in memories[:12]:
        text = f"{item.key} {item.value}".lower()
        if "self_code" in text or "projectcontext" in text or "systemcore" in text:
            strongest = max(strongest, 0.40)
        elif "project" in text or "code" in text or "core" in text:
            strongest = max(strongest, 0.28)
    return strongest
