from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.drive_value_core import build_drive_value_core
from Nova_ai.memory import MemoryItem
from Nova_ai.module_core import ModuleSnapshot
from Nova_ai.sensorium_core import SensoriumSnapshot, SensoryModalityState


class DriveValueCoreTests(unittest.TestCase):
    def test_evaluates_pressure_without_scripted_actions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            core = build_drive_value_core(
                Settings(drive_value_state_path=root / "drive.json")
            )

            snapshot = core.evaluate(
                user_text="bouw Nova haar project core verder",
                memories=[
                    MemoryItem(
                        key="nova:inner_drive",
                        value="sensorium open houden en coherentie bewaren",
                        source="test",
                        updated_at="now",
                    )
                ],
                module_snapshot=ModuleSnapshot(
                    active_modules=("ANCHOR", "SALT", "SURGE"),
                    state={
                        "goal_salience": 0.82,
                        "initiative": 0.72,
                        "stability": 0.70,
                        "guard": 0.20,
                        "inhibition": 0.20,
                    },
                    cues=("project/code",),
                ),
            )

            self.assertGreater(snapshot.pressures["learning_continuity"], 0.45)
            self.assertGreater(snapshot.initiative_pressure, 0.35)
            self.assertFalse(hasattr(snapshot, "selected_action"))
            self.assertIn("Geen voorgeschreven doelen of acties", snapshot.context_text())

    def test_sensorium_watch_raises_safety_and_homeostasis(self) -> None:
        core = build_drive_value_core(Settings())
        sensorium = SensoriumSnapshot(
            created_at="now",
            mode="watch",
            attention_focus=("body",),
            modalities=(
                SensoryModalityState(
                    key="interoception",
                    status="watch",
                    summary="battery=12%, current=3A",
                    confidence=0.8,
                    outputs=("battery_soc",),
                ),
            ),
            memory_packet=(),
        )

        snapshot = core.evaluate(sensorium_snapshot=sensorium)

        self.assertGreaterEqual(snapshot.pressures["safety_integrity"], 0.40)
        self.assertGreaterEqual(snapshot.pressures["homeostasis_maintenance"], 0.35)

    def test_write_snapshot_persists_json_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "drive.json"
            core = build_drive_value_core(Settings(drive_value_state_path=path))
            snapshot = core.evaluate(user_text="Nova luister even naar de sensorium state")

            message = core.write_snapshot(snapshot)
            payload = json.loads(path.read_text(encoding="utf-8"))

            self.assertIn(str(path), message)
            self.assertEqual(payload["mode"], snapshot.mode)
            self.assertIn("curiosity_orientation", payload["pressures"])


if __name__ == "__main__":
    unittest.main()
