from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.memory import MemoryStore
from Nova_ai.sleep_core import SleepCore


class SleepCoreTests(unittest.TestCase):
    def test_sleep_enter_consolidates_memory_and_cleans_known_test_noise(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                sleep_state_path=root / "sleep.json",
                sleep_log_path=root / "sleep.jsonl",
                sleep_layers_state_path=root / "sleep_layers.json",
                sleep_dream_state_path=root / "sleep_dream.json",
                eye_state_path=root / "eye_state.json",
                sensorium_state_path=root / "sensorium.json",
                vision_live_state_path=root / "vision_live.json",
                visual_cortex_state_path=root / "visual_cortex.json",
                world_model_state_path=root / "world_model.json",
                sleep_tick_seconds=600,
            )
            settings.sensorium_state_path.write_text(
                json.dumps(
                    {
                        "mode": "nominal",
                        "attention_focus": ["vision", "hearing"],
                        "modalities": [
                            {"key": "vision", "status": "available", "summary": "face_1 zichtbaar"},
                            {"key": "hearing", "status": "configured", "summary": "mic klaar"},
                            {"key": "feeling", "status": "quiet", "summary": "rustig"},
                            {"key": "chemical", "status": "nominal", "summary": "lucht normaal"},
                            {"key": "taste_proxy", "status": "clear", "summary": "geen fluid"},
                            {"key": "body", "status": "nominal", "summary": "body ok"},
                            {"key": "movement", "status": "safe", "summary": "safe"},
                            {"key": "touch", "status": "clear", "summary": "geen contact"},
                            {"key": "proximity", "status": "clear", "summary": "vrij"},
                            {"key": "thermoception", "status": "nominal", "summary": "temp ok"},
                            {"key": "interoception", "status": "nominal", "summary": "battery ok"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            settings.vision_live_state_path.write_text(
                json.dumps(
                    {
                        "available": True,
                        "active_pattern_label": "visual_pattern_035",
                        "eye_light": {"condition": "normal_light"},
                        "last_frame": {
                            "faces": ["face_1"],
                            "attention_targets": ["face_1"],
                            "objects": ["camera_frame", "lit_scene"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            settings.visual_cortex_state_path.write_text(
                json.dumps({"attention_targets": ["visual_pattern_035", "face_1"]}),
                encoding="utf-8",
            )
            settings.world_model_state_path.write_text(
                json.dumps({"mode": "occupied_near_field", "planning_hints": ["social_attention"]}),
                encoding="utf-8",
            )
            memory = MemoryStore(settings.memory_path)
            memory.add_message("user", "Nova, nacht-zelftest kort: ping")
            memory.add_message("user", "Nova ga slapen")
            memory.add_message("assistant", "Ik ga in slaapstand.")
            memory.upsert_memory("nova:purpose", "Lokale android core bouwen", "test")
            sleep = SleepCore(settings=settings, memory=memory)

            try:
                snapshot = sleep.enter(reason="test")
            finally:
                sleep.stop()

            self.assertEqual(snapshot.state, "sleeping")
            self.assertEqual(snapshot.cleaned_messages, 1)
            self.assertTrue(settings.sleep_state_path.exists())
            self.assertTrue(settings.sleep_log_path.exists())
            self.assertTrue(settings.sleep_layers_state_path.exists())
            self.assertTrue(settings.sleep_dream_state_path.exists())
            self.assertTrue(settings.eye_state_path.exists())
            eye = json.loads(settings.eye_state_path.read_text(encoding="utf-8"))
            layers = json.loads(settings.sleep_layers_state_path.read_text(encoding="utf-8"))
            dream = json.loads(settings.sleep_dream_state_path.read_text(encoding="utf-8"))
            self.assertEqual(eye["mode"], "sleep_dark")
            self.assertEqual(eye["virtual_controls"]["eye_brightness"], 0.0)
            self.assertIn("vision", layers["retained_layers"])
            self.assertIn("chemical", layers["filtered_layers"])
            self.assertIn("experience", layers)
            self.assertEqual(layers["dream_key"], dream["key"])
            self.assertEqual(layers["dream_frame_count"], len(dream["frames"]))
            self.assertEqual(dream["state"], "dreaming")
            self.assertGreaterEqual(len(dream["frames"]), 3)
            first_frame = dream["frames"][0]
            self.assertEqual(first_frame["synthetic_eye_input"]["source"], "sleep_dream")
            self.assertFalse(first_frame["synthetic_eye_input"]["camera_active"])
            self.assertFalse(first_frame["synthetic_eye_input"]["raw_pixels"])
            self.assertFalse(first_frame["brain_packet"]["hardware_output"])
            self.assertIn("visual_cortex", first_frame["brain_packet"]["target_layers"])
            self.assertEqual(layers["experience"]["senses"]["vision"].split(":", 1)[0], "available/retained")
            self.assertIn("hearing", layers["experience"]["senses"])
            self.assertIn("feel", layers["experience"]["senses"])
            self.assertIn("smell", layers["experience"]["senses"])
            values = {item.key: item.value for item in memory.list_memories(limit=20)}
            self.assertIn("nova:sleep:latest_summary", values)
            self.assertIn("nova:experience:sleep:latest", values)
            self.assertIn("nova:dream:latest", values)
            self.assertTrue(any(key.startswith("nova:dream:") for key in values))
            self.assertTrue(any(key.startswith("nova:experience:sleep:") for key in values))
            self.assertIn("vision=", values["nova:experience:sleep:latest"])
            self.assertIn("hearing=", values["nova:experience:sleep:latest"])
            self.assertIn("feel=", values["nova:experience:sleep:latest"])
            self.assertIn("smell=", values["nova:experience:sleep:latest"])
            self.assertIn("synthetic_eye_input=true", values["nova:dream:latest"])
            self.assertNotIn("nova:night_training:active", values)
            self.assertIn("Nova ga slapen", values["nova:sleep:latest_summary"])
            remaining = [item.content for item in memory.list_messages(limit=10)]
            self.assertNotIn("Nova, nacht-zelftest kort: ping", remaining)
            self.assertIn("Nova ga slapen", remaining)

    def test_wake_turns_sleep_state_off(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                sleep_state_path=root / "sleep.json",
                sleep_log_path=root / "sleep.jsonl",
                eye_state_path=root / "eye_state.json",
            )
            sleep = SleepCore(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
            )

            sleep.enter(reason="test")
            snapshot = sleep.wake(reason="test")

            self.assertEqual(snapshot.state, "awake")
            self.assertFalse(sleep.is_sleeping())
            self.assertIn("sleep=uit", sleep.status_text())
            eye = json.loads(settings.eye_state_path.read_text(encoding="utf-8"))
            self.assertEqual(eye["mode"], "awake_soft")
            self.assertGreater(eye["virtual_controls"]["eye_brightness"], 0.0)


if __name__ == "__main__":
    unittest.main()
