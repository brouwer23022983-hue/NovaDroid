from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.body_runtime_core import BodyRuntimeCore, RuntimeSignal
from Nova_ai.config import Settings
from Nova_ai.motion_mixer_core import (
    MotionMixerCore,
    VirtualMuscleIntent,
    parse_virtual_muscle_intents,
)
from Nova_ai.reflex_core import ReflexCore


class MotionMixerCoreTests(unittest.TestCase):
    def test_nominal_reflex_maps_virtual_muscles_to_limited_actuator_commands(self) -> None:
        settings = Settings(robot_max_speed_percent=30)
        body = BodyRuntimeCore(settings=settings)
        reflex = ReflexCore(settings=settings)
        mixer = MotionMixerCore(settings=settings)

        plan = mixer.mix(
            [
                VirtualMuscleIntent("jaw_open", 1.0, "test"),
                VirtualMuscleIntent("smile_left", 0.5, "test"),
            ],
            reflex.evaluate(body.demo_snapshot()),
        )

        targets = {target.actuator: target for target in plan.targets}
        self.assertEqual(plan.mode, "nominal")
        self.assertEqual(targets["face_jaw_tendon"].target_percent, 70)
        self.assertEqual(targets["face_jaw_tendon"].command_percent, 30)
        self.assertTrue(targets["face_jaw_tendon"].enabled)
        self.assertIn("jaw_open", targets["face_jaw_tendon"].source_controls)
        self.assertEqual(targets["mouth_corner_left_tendon"].command_percent, 24)

    def test_watch_reflex_keeps_motion_allowed_but_caps_commands(self) -> None:
        settings = Settings(robot_max_speed_percent=40)
        body = BodyRuntimeCore(settings=settings)
        reflex = ReflexCore(settings=settings)
        mixer = MotionMixerCore(settings=settings)
        snapshot = body.evaluate([RuntimeSignal("body_input_error", True, "bool", "test")])

        plan = mixer.mix([VirtualMuscleIntent("head_yaw", 1.0, "test")], reflex.evaluate(snapshot))

        targets = {target.actuator: target for target in plan.targets}
        self.assertEqual(plan.mode, "limited")
        self.assertEqual(plan.max_command_percent, 15)
        self.assertEqual(targets["neck_yaw_tendon_pair"].command_percent, 15)
        self.assertIn("reflex gate limited command output", plan.notes)

    def test_safe_stop_reflex_returns_all_actuators_to_neutral(self) -> None:
        settings = Settings(robot_max_speed_percent=40)
        body = BodyRuntimeCore(settings=settings)
        reflex = ReflexCore(settings=settings)
        mixer = MotionMixerCore(settings=settings)

        plan = mixer.mix(
            [VirtualMuscleIntent("jaw_open", 1.0, "test")],
            reflex.evaluate(body.fault_demo_snapshot()),
        )

        self.assertEqual(plan.mode, "blocked")
        self.assertTrue(all(not target.enabled for target in plan.targets))
        self.assertTrue(all(target.command_percent == 0 for target in plan.targets))
        self.assertIn("reflex gate blocked motion; all actuator commands returned to neutral", plan.notes)

    def test_unknown_virtual_controls_are_ignored_and_reported(self) -> None:
        settings = Settings(robot_max_speed_percent=40)
        body = BodyRuntimeCore(settings=settings)
        reflex = ReflexCore(settings=settings)
        mixer = MotionMixerCore(settings=settings)

        plan = mixer.mix(
            [VirtualMuscleIntent("unknown_servo_emotion", 1.0, "test")],
            reflex.evaluate(body.demo_snapshot()),
        )

        self.assertTrue(all(target.command_percent == 0 for target in plan.targets))
        self.assertIn("unknown virtual controls ignored: unknown_servo_emotion", plan.notes)

    def test_parse_virtual_muscle_intents_accepts_cli_pairs(self) -> None:
        intents = parse_virtual_muscle_intents("jaw_open=0.5 smile-left:0.25 bad nope=x")

        values = {intent.control: intent.activation for intent in intents}
        self.assertEqual(values["jaw_open"], 0.5)
        self.assertEqual(values["smile_left"], 0.25)
        self.assertNotIn("bad", values)

    def test_write_plan_writes_json_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "motion.json"
            settings = Settings(robot_max_speed_percent=30, motion_output_path=path)
            body = BodyRuntimeCore(settings=settings)
            reflex = ReflexCore(settings=settings)
            mixer = MotionMixerCore(settings=settings)
            plan = mixer.mix([VirtualMuscleIntent("jaw_open", 0.5, "test")], reflex.evaluate(body.demo_snapshot()))

            message = mixer.write_plan(plan)

            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn(str(path), message)
            self.assertEqual(data["mode"], "nominal")
            self.assertIn("targets", data)


if __name__ == "__main__":
    unittest.main()
