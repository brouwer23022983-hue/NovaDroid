from __future__ import annotations

import unittest

from Nova_ai.attention_core import AttentionCore
from Nova_ai.memory import MemoryItem
from Nova_ai.module_core import ModuleSnapshot


def _snapshot(*cues: str) -> ModuleSnapshot:
    return ModuleSnapshot(
        active_modules=("ANCHOR",),
        state={"goal_salience": 0.35, "focus_lock": 0.30},
        cues=cues,
    )


class AttentionCoreTests(unittest.TestCase):
    def test_neutral_text_does_not_open_project_context(self) -> None:
        attention = AttentionCore()

        decision = attention.evaluate(
            user_text="hoe gaat het",
            module_snapshot=_snapshot(),
            memories=[],
        )

        self.assertFalse(decision.project_context)
        self.assertFalse(decision.project_broad)

    def test_project_focus_continues_without_followup_command_list(self) -> None:
        attention = AttentionCore()

        first = attention.evaluate(
            user_text="kijk je hele project na, elk bestand",
            module_snapshot=_snapshot("project/code"),
            memories=[],
        )
        second = attention.evaluate(
            user_text="wat heb je gevonden",
            module_snapshot=_snapshot(),
            memories=[],
        )

        self.assertTrue(first.project_context)
        self.assertTrue(first.project_broad)
        self.assertTrue(second.project_context)
        self.assertTrue(second.project_broad)
        self.assertIn("recente-focus", second.reasons)

    def test_memory_adds_background_without_forcing_context(self) -> None:
        attention = AttentionCore()
        memory = MemoryItem(
            key="nova:self_code_access",
            value="Nova kan projectcontext gebruiken om eigen code veilig te bekijken.",
            source="test",
            updated_at="2026-05-07T00:00:00+00:00",
        )

        decision = attention.evaluate(
            user_text="bekijk jezelf even rustig",
            module_snapshot=_snapshot(),
            memories=[memory],
        )

        self.assertGreater(decision.project_salience, 0.0)
        self.assertFalse(decision.project_context)


if __name__ == "__main__":
    unittest.main()
