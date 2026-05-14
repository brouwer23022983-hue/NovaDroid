from __future__ import annotations

import unittest

from Nova_ai.config import Settings
from Nova_ai.manipulation_core import ManipulationCore
from Nova_ai.providers import MockProvider


class StaticProvider:
    def __init__(self, text: str) -> None:
        self.text = text

    def generate(self, *, instructions: str, user_input: str, settings: Settings) -> str:
        return self.text


class ManipulationCoreTests(unittest.TestCase):
    def test_local_pick_plan(self) -> None:
        core = ManipulationCore(settings=Settings(), provider=MockProvider())

        plan = core.plan("pak de beker")

        self.assertEqual(plan.steps[0].action, "move_hand")
        self.assertEqual(plan.steps[1].action, "grasp_object")
        self.assertEqual(plan.steps[2].action, "detach_from_plane")

    def test_local_unclear_plan_asks_question(self) -> None:
        core = ManipulationCore(settings=Settings(), provider=MockProvider())

        plan = core.plan("doe dat ding")

        self.assertEqual(plan.steps[0].action, "ask_clarification")
        self.assertTrue(plan.question)

    def test_model_plan_rejects_non_object_json(self) -> None:
        core = ManipulationCore(
            settings=Settings(provider="local_server"),
            provider=StaticProvider("[]"),
        )

        plan = core.plan("pak de beker")

        self.assertEqual(plan.steps[0].action, "ask_clarification")
        self.assertTrue(plan.question)

    def test_model_plan_rejects_invalid_steps_shape(self) -> None:
        core = ManipulationCore(
            settings=Settings(provider="local_server"),
            provider=StaticProvider('{"steps": null}'),
        )

        plan = core.plan("pak de beker")

        self.assertEqual(plan.steps[0].action, "ask_clarification")
        self.assertTrue(plan.question)


if __name__ == "__main__":
    unittest.main()
