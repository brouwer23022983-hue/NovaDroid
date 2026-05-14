from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from Nova_ai.autonomy_core import AutonomyCore
from Nova_ai.config import Settings
from Nova_ai.memory import MemoryItem


class _Drive:
    pressures = {
        "coherence_autonomy": 0.90,
        "learning_continuity": 0.62,
        "curiosity_orientation": 0.35,
        "connection_attunement": 0.30,
        "safety_integrity": 0.18,
        "rest_recovery": 0.14,
    }


class _ConnectionDrive:
    pressures = {
        "coherence_autonomy": 0.28,
        "learning_continuity": 0.25,
        "curiosity_orientation": 0.32,
        "connection_attunement": 0.92,
        "safety_integrity": 0.16,
        "rest_recovery": 0.12,
    }


class _Workspace:
    def __init__(self, text: str) -> None:
        self.text = text

    def context_text(self) -> str:
        return self.text


class AutonomyCoreTests(unittest.TestCase):
    def test_project_memory_exposes_permission_not_command(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            core = AutonomyCore(
                settings=Settings(
                    autonomy_path=Path(temp_dir) / "autonomy.jsonl",
                    autonomy_cooldown_seconds=0,
                )
            )
            decision = core.evaluate(
                trigger="test",
                memories=[
                    MemoryItem(
                        "nova:open_loop",
                        "Open loop: code, project en autonomy verbeteren",
                        "test",
                        "now",
                    )
                ],
                drive_snapshot=_Drive(),
                workspace_snapshot=_Workspace("project code focus"),
            )

            self.assertEqual(decision.selected_action, "reasoning_permission")
            self.assertTrue(decision.should_emit)
            self.assertIn("nova:open_loop", decision.focus)
            self.assertIn("LLM kiest", decision.reason)

    def test_person_or_speech_focus_still_uses_memory_permission(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            core = AutonomyCore(
                settings=Settings(
                    autonomy_path=Path(temp_dir) / "autonomy.jsonl",
                    autonomy_cooldown_seconds=0,
                )
            )
            first = core.evaluate(
                trigger="test",
                memories=[
                    MemoryItem(
                        "nova:autonomy_permission",
                        "Nova mag via LLM reasoning Abel aanspreken als live feed of spraak daar logisch om vraagt",
                        "test",
                        "now",
                    )
                ],
                drive_snapshot=_ConnectionDrive(),
                workspace_snapshot=_Workspace("vision person_candidate face_1 speech"),
            )
            second = core.evaluate(
                trigger="test",
                memories=[
                    MemoryItem(
                        "nova:autonomy_permission",
                        "Nova mag via LLM reasoning Abel aanspreken als live feed of spraak daar logisch om vraagt",
                        "test",
                        "now",
                    )
                ],
                drive_snapshot=_ConnectionDrive(),
                workspace_snapshot=_Workspace("vision person_candidate face_1 speech"),
            )

            self.assertEqual(first.selected_action, "reasoning_permission")
            self.assertEqual(second.selected_action, "reasoning_permission")
            self.assertEqual(first.focus, second.focus)
            self.assertIn("nova:autonomy_permission", first.focus)

    def test_zero_cooldown_emits_repeated_logical_intention(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            core = AutonomyCore(
                settings=Settings(
                    autonomy_path=Path(temp_dir) / "autonomy.jsonl",
                    autonomy_cooldown_seconds=0,
                )
            )

            first = core.evaluate(
                trigger="test",
                memories=[
                    MemoryItem(
                        "nova:autonomy_permission",
                        "Nova mag via LLM reasoning kiezen of ze Abel aanspreekt",
                        "test",
                        "now",
                    )
                ],
                drive_snapshot=_ConnectionDrive(),
                workspace_snapshot=_Workspace("vision person_candidate face_1 speech"),
            )
            second = core.evaluate(
                trigger="test",
                memories=[
                    MemoryItem(
                        "nova:autonomy_permission",
                        "Nova mag via LLM reasoning kiezen of ze Abel aanspreekt",
                        "test",
                        "now",
                    )
                ],
                drive_snapshot=_ConnectionDrive(),
                workspace_snapshot=_Workspace("vision person_candidate face_1 speech"),
            )

            self.assertTrue(first.should_emit)
            self.assertTrue(second.should_emit)


if __name__ == "__main__":
    unittest.main()
