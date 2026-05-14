from __future__ import annotations

import unittest

from Nova_ai.awareness_bridge import input_event_to_awareness_event, should_forward_to_awareness
from Nova_ai.input_event_core import build_input_event


class AwarenessBridgeTests(unittest.TestCase):
    def test_forwards_llm_cognition_as_compact_system_event(self) -> None:
        event = build_input_event(
            source="llm_cognition",
            kind="cognitive_pulse",
            payload={"text": "focus=hearing\nlearning=spraakroute volgen", "duration_seconds": 0.12},
            confidence=0.74,
            salience=0.52,
            tags=("llm", "cognition", "workspace"),
        )

        self.assertTrue(should_forward_to_awareness(event))
        awareness_event = input_event_to_awareness_event(event)

        self.assertEqual(awareness_event.type, "system_event")
        self.assertEqual(awareness_event.source, "perception:llm_cognition")
        self.assertEqual(awareness_event.payload["input_kind"], "cognitive_pulse")
        self.assertIn("spraakroute", awareness_event.payload["text"])

    def test_skips_text_and_sensorium_duplicates(self) -> None:
        text_event = build_input_event(source="text", kind="typed_request", payload={"text": "hoi"}, salience=0.9)
        sensorium_event = build_input_event(
            source="vision",
            kind="available",
            payload={"summary": "persoon gezien"},
            salience=0.8,
            tags=("sensorium", "vision"),
        )

        self.assertFalse(should_forward_to_awareness(text_event))
        self.assertFalse(should_forward_to_awareness(sensorium_event))

    def test_maps_background_speech_to_hearing_event(self) -> None:
        event = build_input_event(
            source="speech",
            kind="background_transcript",
            payload={"text": "achtergrond stem"},
            confidence=0.70,
            salience=0.12,
            tags=("speech", "background"),
        )

        self.assertTrue(should_forward_to_awareness(event))
        awareness_event = input_event_to_awareness_event(event)

        self.assertEqual(awareness_event.type, "hearing_event")
        self.assertEqual(awareness_event.payload["detected_text"], "achtergrond stem")

    def test_safety_tag_forwards_low_salience_body_event(self) -> None:
        event = build_input_event(
            source="body",
            kind="temperature",
            payload={"surface_temp": 80},
            confidence=0.80,
            salience=0.05,
            tags=("safety", "overheat"),
        )

        self.assertTrue(should_forward_to_awareness(event))
        awareness_event = input_event_to_awareness_event(event)

        self.assertEqual(awareness_event.type, "body_event")
        self.assertEqual(awareness_event.priority_hint, 0.05)


if __name__ == "__main__":
    unittest.main()
