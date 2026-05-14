from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from Nova_ai.robot_core import MotorFrame, RobotCore, SafetyLimits, SimulatedMotorDriver


class FailingMotorDriver:
    name = "failing"

    def apply(self, frame: MotorFrame) -> None:
        raise RuntimeError("driver offline")


class RobotCoreTests(unittest.TestCase):
    def make_core(self, *, motion_enabled: bool = True) -> tuple[RobotCore, SimulatedMotorDriver]:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        driver = SimulatedMotorDriver()
        core = RobotCore(
            state_path=Path(temp_dir.name) / "robot_state.json",
            driver=driver,
            safety=SafetyLimits(
                motion_enabled=motion_enabled,
                max_speed_percent=40,
            ),
        )
        return core, driver

    def test_blocks_motion_until_armed(self) -> None:
        core, driver = self.make_core()

        result = core.handle_console_command("forward 20")

        self.assertFalse(result.ok)
        self.assertEqual(driver.frames, [])

    def test_applies_clamped_motor_frame(self) -> None:
        core, driver = self.make_core()

        core.handle_console_command("arm")
        result = core.handle_console_command("forward 80")

        self.assertTrue(result.ok)
        self.assertEqual(driver.frames[-1].left_percent, 40)
        self.assertEqual(driver.frames[-1].right_percent, 40)

    def test_stop_always_sets_outputs_to_zero(self) -> None:
        core, driver = self.make_core()

        result = core.handle_console_command("stop")

        self.assertTrue(result.ok)
        self.assertEqual(driver.frames[-1].left_percent, 0)
        self.assertEqual(driver.frames[-1].right_percent, 0)

    def test_arm_requires_motion_enabled(self) -> None:
        core, _ = self.make_core(motion_enabled=False)

        result = core.handle_console_command("arm")

        self.assertFalse(result.ok)
        self.assertFalse(result.state.armed)

    def test_driver_failure_returns_safe_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            core = RobotCore(
                state_path=Path(temp_dir) / "robot_state.json",
                driver=FailingMotorDriver(),
                safety=SafetyLimits(motion_enabled=True, max_speed_percent=40),
            )

            self.assertTrue(core.handle_console_command("arm").ok)
            result = core.handle_console_command("forward 20")

            self.assertFalse(result.ok)
            self.assertFalse(result.state.armed)
            self.assertEqual(result.state.mode, "driver_error")

    def test_corrupt_state_file_falls_back_to_safe_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "robot_state.json"
            state_path.write_text('{"armed": true, "left_motor": "hard"}', encoding="utf-8")

            core = RobotCore(
                state_path=state_path,
                driver=SimulatedMotorDriver(),
                safety=SafetyLimits(motion_enabled=True, max_speed_percent=40),
            )

            self.assertFalse(core.state.armed)
            self.assertEqual(core.state.left_motor, 0)


if __name__ == "__main__":
    unittest.main()
