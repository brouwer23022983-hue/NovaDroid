from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.voice_app import (
    _compact_neural_activity,
    _is_reasoning_activity_source,
    _local_app_command,
    _neural_activity_mode,
    _parse_project_files_activity,
    _parse_system_audit_line,
    _preview_fps_text,
    _route_chatroom_text,
    _should_append_reasoning_activity,
)


class VoiceAppProjectStatusTests(unittest.TestCase):
    def test_parse_project_files_activity(self) -> None:
        message = json.dumps(
            {
                "action": "inspect",
                "files": ["Nova_ai/brain.py", "Nova_ai\\voice_app.py"],
            }
        )

        action, files = _parse_project_files_activity(message)

        self.assertEqual(action, "inspect")
        self.assertEqual(files, ["Nova_ai/brain.py", "Nova_ai/voice_app.py"])

    def test_compact_neural_activity_removes_active_concept_dump(self) -> None:
        message = (
            "NeuralCore mode=active_network, neurons=299, synapses=795, "
            "fired=473, avg=0.39, active=concept:abel:1.00, concept:brain:1.00"
        )

        compact = _compact_neural_activity(message)

        self.assertEqual(
            compact,
            "mode=active_network, neurons=299, synapses=795, fired=473, avg=0.39",
        )
        self.assertEqual(_neural_activity_mode(compact), "active_network")

    def test_parse_system_audit_candidate_and_saved_lines(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            target = root / "Nova_ai" / "brain.py"
            target.parent.mkdir()
            target.write_text("pass\n", encoding="utf-8")

            edit_status, edit_path = _parse_system_audit_line(
                f"[2026-05-06T12:00:00] write-tested candidate {target}",
                root_path=root,
            )
            saved_status, saved_path = _parse_system_audit_line(
                f"[2026-05-06T12:00:01] write-tested implemented {target}",
                root_path=root,
            )

        self.assertEqual((edit_status, edit_path), ("edit", "Nova_ai/brain.py"))
        self.assertEqual((saved_status, saved_path), ("saved", "Nova_ai/brain.py"))

    def test_parse_system_audit_failed_line(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            target = root / "Nova_ai" / "brain.py"
            target.parent.mkdir()
            target.write_text("pass\n", encoding="utf-8")

            status, rel_path = _parse_system_audit_line(
                f"[2026-05-06T12:00:00] write-tested rollback {target}: tests faalden",
                root_path=root,
            )

        self.assertEqual((status, rel_path), ("failed", "Nova_ai/brain.py"))

    def test_route_chatroom_text(self) -> None:
        self.assertEqual(_route_chatroom_text("teacher: oefen rustiger praten"), ("nova", "teacher: oefen rustiger praten"))
        self.assertEqual(_route_chatroom_text("docent help Nova"), ("nova", "docent help Nova"))
        self.assertEqual(_route_chatroom_text("nova: kun je me zien"), ("nova", "kun je me zien"))
        self.assertEqual(_route_chatroom_text("gewoon naar Nova"), ("nova", "gewoon naar Nova"))

    def test_local_app_command_routes_vision_live(self) -> None:
        self.assertEqual(_local_app_command("/vision-live"), ("vision-live", "status"))
        self.assertEqual(_local_app_command("/vision-live label monitor"), ("vision-live", "label monitor"))
        self.assertEqual(_local_app_command("/vision live patterns"), ("vision-live", "patterns"))
        self.assertIsNone(_local_app_command("nova kijk eens"))

    def test_preview_fps_text_shows_fixed_target_and_camera_read(self) -> None:
        self.assertEqual(
            _preview_fps_text({"target_fps": 30.0, "camera_read_fps": 25.04}),
            "fixed=30.0fps cam=25.0fps",
        )
        self.assertEqual(_preview_fps_text({"fps": 24.6}), "fps=24.6")

    def test_reasoning_activity_source_filter(self) -> None:
        self.assertTrue(_is_reasoning_activity_source("reasoning-feed"))
        self.assertTrue(_is_reasoning_activity_source("llm-cognition"))
        self.assertFalse(_is_reasoning_activity_source("vision"))
        self.assertFalse(_is_reasoning_activity_source("sensorium"))
        self.assertFalse(_is_reasoning_activity_source("hearing"))
        self.assertFalse(_is_reasoning_activity_source("live"))
        self.assertFalse(_is_reasoning_activity_source("input"))
        self.assertFalse(_is_reasoning_activity_source("answer"))

    def test_reasoning_activity_hides_raw_sensor_feed(self) -> None:
        self.assertFalse(
            _should_append_reasoning_activity(
                "reasoning-feed",
                "live_feed/sensorium_timer: mode=nominal, focus=vision",
            )
        )
        self.assertFalse(
            _should_append_reasoning_activity(
                "reasoning-feed",
                "live_feed/vision: vision pattern=visual_pattern_001, faces=geen",
            )
        )
        self.assertTrue(
            _should_append_reasoning_activity(
                "reasoning-feed",
                "live_feed/vision: vision pattern=visual_pattern_001, faces=face_1",
            )
        )
        self.assertTrue(
            _should_append_reasoning_activity(
                "reasoning-feed",
                "voice/transcript: nova ben je wakker",
            )
        )


if __name__ == "__main__":
    unittest.main()
