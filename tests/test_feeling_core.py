from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.body_runtime_core import RuntimeSignal
from Nova_ai.config import Settings
from Nova_ai.feeling_core import build_feeling_core


class FeelingCoreTests(unittest.TestCase):
    def test_quiet_state_has_all_sensitive_patches_without_contact(self) -> None:
        core = build_feeling_core(Settings())

        snapshot = core.process(())

        self.assertEqual(snapshot.mode, "quiet")
        self.assertEqual(len(snapshot.patches), 4)
        self.assertEqual(snapshot.self_boundary, "neutral")

    def test_gentle_touch_becomes_felt_contact_context(self) -> None:
        core = build_feeling_core(Settings())

        snapshot = core.process(
            (
                RuntimeSignal("touch_contact", True, "bool", "test"),
                RuntimeSignal("pressure_level", 0.20, "ratio", "test"),
                RuntimeSignal("surface_temp", 32.0, "C", "test"),
            )
        )

        self.assertEqual(snapshot.mode, "felt_contact")
        self.assertEqual(snapshot.self_boundary, "receptive")
        self.assertGreater(snapshot.comfort, snapshot.discomfort)
        self.assertIn("no direct actuator output", snapshot.notes[0])

    def test_sensitive_patch_signals_are_abstract_feeling_context(self) -> None:
        core = build_feeling_core(Settings())

        snapshot = core.process(
            (
                RuntimeSignal("front_pelvic_touch_contact", True, "bool", "test_patch"),
                RuntimeSignal("front_pelvic_pressure_level", 0.22, "ratio", "test_patch"),
                RuntimeSignal("front_pelvic_surface_temp", 33.0, "C", "test_patch"),
            )
        )

        patches = {patch.key: patch for patch in snapshot.patches}
        self.assertEqual(snapshot.mode, "felt_contact")
        self.assertTrue(patches["front_pelvic_tactile_patch"].contact)
        self.assertEqual(snapshot.selected_posture, "notice_and_choose")

    def test_overload_closes_boundary(self) -> None:
        core = build_feeling_core(Settings())

        snapshot = core.process(
            (
                RuntimeSignal("pressure_level", 0.95, "ratio", "test"),
                RuntimeSignal("limit_switch", True, "bool", "test"),
            )
        )

        self.assertEqual(snapshot.mode, "overload")
        self.assertEqual(snapshot.self_boundary, "closed")
        self.assertEqual(snapshot.selected_posture, "withdraw_or_stop")

    def test_write_snapshot_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "feeling.json"
            core = build_feeling_core(Settings(feeling_state_path=path))

            message = core.write_snapshot()

            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn(str(path), message)
            self.assertIn("comfort", data)
            self.assertIn("patches", data)


if __name__ == "__main__":
    unittest.main()
