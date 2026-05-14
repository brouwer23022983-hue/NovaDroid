from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.body_runtime_core import BodyRuntimeCore, RuntimeSignal
from Nova_ai.config import Settings
from Nova_ai.human_function_core import HUMAN_FUNCTIONS


class BodyRuntimeCoreTests(unittest.TestCase):
    def test_baseline_snapshot_covers_all_human_functions(self) -> None:
        core = BodyRuntimeCore(settings=Settings())

        snapshot = core.evaluate([])

        self.assertEqual(len(snapshot.states), len(HUMAN_FUNCTIONS))
        self.assertEqual(snapshot.mode, "nominal")
        self.assertGreater(snapshot.homeostasis_score, 0.5)

    def test_fault_signals_trigger_complete_safety_chain(self) -> None:
        core = BodyRuntimeCore(settings=Settings())

        snapshot = core.evaluate(
            [
                RuntimeSignal("rail_current", 8.5, "A", "test"),
                RuntimeSignal("actuator_temp", 82, "C", "test"),
                RuntimeSignal("limit_switch", True, "bool", "test"),
            ]
        )

        keys = {event.key for event in snapshot.safety_events}
        states = {state.key: state for state in snapshot.states}
        self.assertEqual(snapshot.mode, "safe_stop")
        self.assertIn("overcurrent", keys)
        self.assertIn("overheat", keys)
        self.assertIn("endstop", keys)
        self.assertEqual(states["pain_reflex"].runtime_status, "critical")
        self.assertEqual(states["motor"].runtime_status, "critical")

    def test_low_battery_switches_to_watch(self) -> None:
        core = BodyRuntimeCore(settings=Settings())

        snapshot = core.evaluate([RuntimeSignal("battery_soc", 8, "%", "test")])

        states = {state.key: state for state in snapshot.states}
        self.assertEqual(snapshot.mode, "watch")
        self.assertEqual(states["power_metabolism"].runtime_status, "watch")

    def test_body_input_error_switches_homeostasis_to_watch(self) -> None:
        core = BodyRuntimeCore(settings=Settings())

        snapshot = core.evaluate([RuntimeSignal("body_input_error", True, "bool", "test")])

        states = {state.key: state for state in snapshot.states}
        self.assertEqual(snapshot.mode, "watch")
        self.assertEqual(states["homeostasis"].runtime_status, "watch")

    def test_write_snapshot_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "body.json"
            core = BodyRuntimeCore(settings=Settings(body_runtime_state_path=path))

            message = core.write_snapshot()

            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn(str(path), message)
            self.assertIn("states", data)
            self.assertIn("homeostasis_score", data)

    def test_detail_text_returns_runtime_contract(self) -> None:
        core = BodyRuntimeCore(settings=Settings())

        detail = core.detail_text("homeostasis")

        self.assertIn("HomeostasisCore", detail)
        self.assertIn("risk_level", detail)


if __name__ == "__main__":
    unittest.main()
