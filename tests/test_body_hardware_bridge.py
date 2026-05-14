from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.body_hardware_bridge import BodyHardwareBridge, sample_from_serial_json_line
from Nova_ai.body_runtime_core import BodyRuntimeCore
from Nova_ai.config import Settings
from Nova_ai.reflex_core import ReflexCore


class BodyHardwareBridgeTests(unittest.TestCase):
    def test_simulated_bridge_writes_body_input_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "body_input.json"
            settings = Settings(body_input_state_path=path)
            bridge = BodyHardwareBridge(settings=settings)

            message = bridge.write_sample()

            data = json.loads(path.read_text(encoding="utf-8"))
            names = {item["name"] for item in data["signals"]}
            self.assertIn(str(path), message)
            self.assertIn("battery_soc", names)
            self.assertIn("rail_current", names)
            self.assertIn("actuator_temp", names)

    def test_serial_json_line_becomes_body_input_sample(self) -> None:
        sample = sample_from_serial_json_line(
            '{"battery_soc":54,"rail_current":1.7,"actuator_temp":39,"limit_switch":false}',
            source="serial:COM7",
        )

        values = {signal.name: signal.value for signal in sample.signals}
        self.assertTrue(sample.ok)
        self.assertEqual(values["battery_soc"], 54)
        self.assertEqual(values["rail_current"], 1.7)
        self.assertEqual(values["limit_switch"], False)

    def test_serial_driver_without_port_returns_error_signal(self) -> None:
        settings = Settings(body_bridge_driver="serial_json", body_bridge_serial_port="")
        bridge = BodyHardwareBridge(settings=settings)

        sample = bridge.read_sample()

        self.assertFalse(sample.ok)
        self.assertEqual(sample.signals[0].name, "body_input_error")

    def test_bridge_pipeline_fault_error_forces_reflex_limited(self) -> None:
        settings = Settings(body_bridge_driver="serial_json", body_bridge_serial_port="")
        bridge = BodyHardwareBridge(settings=settings)
        body = BodyRuntimeCore(settings=settings)
        reflex = ReflexCore(settings=settings)

        snapshot = body.evaluate(bridge.read_sample().signals)
        output = reflex.evaluate(snapshot)

        self.assertEqual(snapshot.mode, "watch")
        self.assertEqual(output.mode, "limited")
        self.assertTrue(output.motion_allowed)


if __name__ == "__main__":
    unittest.main()
