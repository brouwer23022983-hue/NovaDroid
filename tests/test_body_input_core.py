from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.body_input_core import BodyInputCore, JsonBodyInputDriver, SimulatedBodyInputDriver
from Nova_ai.config import Settings


class BodyInputCoreTests(unittest.TestCase):
    def test_simulated_driver_returns_nominal_hardware_signals(self) -> None:
        core = BodyInputCore(settings=Settings(), driver=SimulatedBodyInputDriver())

        sample = core.read_sample()

        names = {signal.name for signal in sample.signals}
        self.assertTrue(sample.ok)
        self.assertIn("battery_soc", names)
        self.assertIn("rail_current", names)
        self.assertIn("actuator_temp", names)
        self.assertIn("limit_switch", names)

    def test_json_driver_accepts_flat_signal_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "body_input.json"
            path.write_text(
                json.dumps({"battery_soc": 44, "rail_current": 2.5, "limit_switch": False}),
                encoding="utf-8",
            )
            core = BodyInputCore(
                settings=Settings(body_input_state_path=path),
                driver=JsonBodyInputDriver(path),
            )

            sample = core.read_sample()

        values = {signal.name: signal.value for signal in sample.signals}
        self.assertTrue(sample.ok)
        self.assertEqual(values["battery_soc"], 44)
        self.assertEqual(values["rail_current"], 2.5)

    def test_json_driver_missing_file_becomes_runtime_error_signal(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "missing.json"
            core = BodyInputCore(
                settings=Settings(body_input_state_path=path),
                driver=JsonBodyInputDriver(path),
            )

            sample = core.read_sample()

        self.assertFalse(sample.ok)
        self.assertEqual(sample.signals[0].name, "body_input_error")

    def test_write_template_creates_json_signal_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "body_input.json"
            core = BodyInputCore(
                settings=Settings(body_input_state_path=path),
                driver=SimulatedBodyInputDriver(),
            )

            message = core.write_template(fault=True)

            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn(str(path), message)
            self.assertIn("signals", data)
            self.assertGreaterEqual(len(data["signals"]), 5)


if __name__ == "__main__":
    unittest.main()
