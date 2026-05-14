from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except Exception:  # pragma: no cover - optional local OpenCV dependency
    cv2 = None
    np = None

from Nova_ai.config import Settings
from Nova_ai.eye_signal_core import AutonomousEyeCore


@unittest.skipIf(cv2 is None or np is None, "OpenCV/numpy ontbreken")
class EyeSignalCoreTests(unittest.TestCase):
    def test_eye_signal_learns_patterns_without_raw_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                eye_state_path=root / "eye_state.json",
                eye_pattern_memory_path=root / "eye_patterns.json",
                vision_max_patterns=8,
            )
            core = AutonomousEyeCore(settings=settings)
            frame = np.full((120, 160, 3), 35, dtype=np.uint8)
            cv2.rectangle(frame, (70, 35), (105, 75), (230, 230, 230), -1)

            snapshot = core.process_frame(cv2, frame, frame_count=1, hints=("object_candidate_center",))
            core.write_state_if_due(snapshot, force=True)

            state = json.loads(settings.eye_state_path.read_text(encoding="utf-8"))
            patterns = json.loads(settings.eye_pattern_memory_path.read_text(encoding="utf-8"))

        self.assertEqual(snapshot.event_kind, "new_pattern")
        self.assertTrue(snapshot.emit_activity)
        self.assertEqual(snapshot.pixel_signal_count, 120 * 160)
        self.assertFalse(state["raw_frame_storage"])
        self.assertFalse(state["retina"]["raw_pixels"])
        self.assertEqual(state["retina"]["grid_size"], [6, 4])
        self.assertEqual(state["visual_brain"]["active_pattern_id"], snapshot.active_pattern_id)
        self.assertFalse(patterns["raw_frame_storage"])
        self.assertEqual(patterns["patterns"][0]["id"], snapshot.active_pattern_id)

    def test_eye_signal_detects_motion_as_retina_change(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                eye_state_path=root / "eye_state.json",
                eye_pattern_memory_path=root / "eye_patterns.json",
                vision_max_patterns=8,
            )
            core = AutonomousEyeCore(settings=settings)
            first = np.full((120, 160, 3), 35, dtype=np.uint8)
            second = first.copy()
            cv2.rectangle(second, (15, 40), (55, 80), (240, 240, 240), -1)

            core.process_frame(cv2, first, frame_count=1)
            snapshot = core.process_frame(cv2, second, frame_count=2)

        self.assertGreater(snapshot.motion_energy, 0.0)
        self.assertIn(snapshot.event_kind, {"new_pattern", "novelty", "motion", "focus_shift"})


if __name__ == "__main__":
    unittest.main()
