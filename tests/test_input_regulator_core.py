from __future__ import annotations

import unittest

from Nova_ai.config import Settings
from Nova_ai.input_event_core import build_input_event
from Nova_ai.input_regulator_core import build_input_regulator_core


class InputRegulatorCoreTests(unittest.TestCase):
    def test_text_event_routes_directly_to_brain(self) -> None:
        regulator = build_input_regulator_core(Settings())
        event = build_input_event(
            source="text",
            kind="typed_request",
            payload={"text": "Nova kijk mee"},
            confidence=0.96,
            salience=0.62,
            tags=("request",),
        )

        result = regulator.process(event)

        self.assertIn("text_input_processor", result.routes)
        self.assertIn("brain", result.routes)
        self.assertEqual(result.action_gate, "cognitive_only")

    def test_speech_event_routes_to_brain_without_motor_gate(self) -> None:
        regulator = build_input_regulator_core(Settings())
        event = build_input_event(
            source="speech",
            kind="wake_request",
            payload={"text": "Nova kijk mee"},
            confidence=0.85,
            salience=0.50,
            tags=("request",),
        )

        result = regulator.process(event)

        self.assertEqual(result.status, "routed")
        self.assertIn("speech_processor", result.routes)
        self.assertIn("brain", result.routes)
        self.assertEqual(result.action_gate, "cognitive_only")

    def test_background_speech_routes_to_subconscious_without_brain(self) -> None:
        regulator = build_input_regulator_core(Settings())
        event = build_input_event(
            source="speech",
            kind="background_transcript",
            payload={"text": "achtergrond"},
            confidence=0.55,
            salience=0.15,
            tags=("background",),
        )

        result = regulator.process(event)

        self.assertIn("speech_processor", result.routes)
        self.assertIn("subconscious", result.routes)
        self.assertNotIn("brain", result.routes)

    def test_sensor_array_routes_to_body_runtime_only(self) -> None:
        regulator = build_input_regulator_core(Settings())
        event = build_input_event(
            source="sensor_array",
            kind="body_pose",
            payload={"signals": []},
            confidence=0.70,
            salience=0.30,
        )

        result = regulator.process(event)

        self.assertIn("sensor_array_processor", result.routes)
        self.assertIn("body_runtime", result.routes)
        self.assertEqual(result.action_gate, "body_runtime_only")
        self.assertNotIn("brain", result.routes)

    def test_disabled_source_is_ignored(self) -> None:
        regulator = build_input_regulator_core(Settings())
        event = build_input_event(
            source="sensor_array",
            kind="body_pose",
            enabled=False,
        )

        result = regulator.process(event)

        self.assertEqual(result.status, "ignored")
        self.assertEqual(result.routes, ())


if __name__ == "__main__":
    unittest.main()
