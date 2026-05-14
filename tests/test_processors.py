from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.body_processor import build_body_processor
from Nova_ai.config import Settings
from Nova_ai.hearing_processor import build_hearing_processor
from Nova_ai.processor_hub import build_processor_hub
from Nova_ai.speech_processor import build_speech_processor
from Nova_ai.thought_processor import build_thought_processor
from Nova_ai.vision_processor import build_vision_processor


class ProcessorTests(unittest.TestCase):
    def test_hearing_processor_is_disabled_without_ear_config(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            processor = build_hearing_processor(
                Settings(audio_ears_config_path=Path(temp_dir) / "ears.json")
            )

            event = processor.capture_event()

        self.assertEqual(event.source, "hearing")
        self.assertFalse(event.enabled)
        self.assertEqual(event.payload["status"], "offline")

    def test_speech_processor_separates_wake_request_from_background(self) -> None:
        processor = build_speech_processor(Settings(talk_require_wake_word=True))

        request = processor.process_text("Nova kijk even mee")
        background = processor.process_text("geluid op de achtergrond")

        self.assertTrue(request.should_answer)
        self.assertEqual(request.event.kind, "wake_request")
        self.assertFalse(background.should_answer)
        self.assertEqual(background.event.kind, "background_transcript")

    def test_vision_processor_uses_json_frame_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "vision.json"
            path.write_text(
                json.dumps(
                    {
                        "driver": "json",
                        "available": True,
                        "scene": "werkbank",
                        "objects": ["camera"],
                        "faces": [],
                        "hands": ["hand_left"],
                        "motion": "stable",
                        "attention_targets": ["camera"],
                    }
                ),
                encoding="utf-8",
            )
            processor = build_vision_processor(
                Settings(
                    vision_driver="json",
                    vision_state_path=path,
                    visual_cortex_state_path=Path(temp_dir) / "visual_cortex.json",
                    world_model_state_path=Path(temp_dir) / "world_model.json",
                )
            )

            event = processor.capture_event()

        self.assertEqual(event.source, "vision")
        self.assertTrue(event.enabled)
        self.assertEqual(event.kind, "scene")
        self.assertIn("visual_cortex", event.payload)
        self.assertIn("world_model", event.payload)
        self.assertIn("v1", event.tags)
        self.assertIn("occupancy", event.tags)
        self.assertGreaterEqual(event.salience, 0.50)

    def test_body_processor_produces_body_runtime_event(self) -> None:
        processor = build_body_processor(Settings())

        event = processor.capture_event()

        self.assertEqual(event.source, "body")
        self.assertEqual(event.kind, "runtime")
        self.assertIn("runtime", event.payload)
        self.assertIn("body", event.tags)

    def test_thought_processor_outputs_working_memory_event(self) -> None:
        processor = build_thought_processor(Settings())

        event = processor.process_summary(summary="Project rustig bewaken", focus=("project",))

        self.assertEqual(event.source, "thought")
        self.assertEqual(event.kind, "summary")
        self.assertGreater(event.salience, 0.0)

    def test_processor_hub_shows_separate_processors(self) -> None:
        hub = build_processor_hub(Settings())

        status = hub.status_text()
        snapshot = hub.capture_snapshot()

        self.assertIn("hearing_processor", status)
        self.assertIn("speech_processor", status)
        self.assertIn("vision_processor", status)
        self.assertIn("body_processor", status)
        self.assertIn("sensor_array", status)
        self.assertIn("thought_processor", status)
        self.assertIn("text_input_processor", status)
        self.assertGreaterEqual(len(snapshot.regulated_inputs), 5)


if __name__ == "__main__":
    unittest.main()
