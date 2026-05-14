from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.body_runtime_core import BodyRuntimeCore
from Nova_ai.config import Settings
from Nova_ai.reflex_core import ReflexCore


class ReflexCoreTests(unittest.TestCase):
    def test_nominal_snapshot_allows_motion_with_configured_limit(self) -> None:
        settings = Settings(robot_max_speed_percent=35)
        body = BodyRuntimeCore(settings=settings)
        reflex = ReflexCore(settings=settings)

        output = reflex.evaluate(body.demo_snapshot())

        self.assertEqual(output.mode, "nominal")
        self.assertTrue(output.motion_allowed)
        self.assertTrue(output.motor_enable)
        self.assertEqual(output.max_speed_percent, 35)

    def test_fault_snapshot_disables_motion(self) -> None:
        settings = Settings(robot_max_speed_percent=35)
        body = BodyRuntimeCore(settings=settings)
        reflex = ReflexCore(settings=settings)

        output = reflex.evaluate(body.fault_demo_snapshot())

        self.assertEqual(output.mode, "safe_stop")
        self.assertFalse(output.motion_allowed)
        self.assertFalse(output.motor_enable)
        self.assertEqual(output.max_speed_percent, 0)
        self.assertIn("motor_disable", output.actions)

    def test_write_output_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "reflex.json"
            settings = Settings(reflex_output_path=path)
            body = BodyRuntimeCore(settings=settings)
            reflex = ReflexCore(settings=settings)

            message = reflex.write_output(reflex.evaluate(body.demo_snapshot()))

            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn(str(path), message)
            self.assertEqual(data["mode"], "nominal")


if __name__ == "__main__":
    unittest.main()
