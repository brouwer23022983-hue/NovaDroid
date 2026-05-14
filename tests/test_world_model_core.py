from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.vision_core import VisionFrame
from Nova_ai.visual_cortex_core import build_visual_cortex_core
from Nova_ai.world_model_core import build_world_model_core


class WorldModelCoreTests(unittest.TestCase):
    def test_world_model_builds_depth_occupancy_and_planning_hints(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(world_model_state_path=Path(temp_dir) / "world.json")
            frame = VisionFrame(
                created_at="2026-05-07T00:00:00+00:00",
                driver="json",
                available=True,
                scene="werkbank",
                objects=("robot_frame", "laptop"),
                faces=("abel_face",),
                hands=("hand_left",),
                motion="hand_move",
                attention_targets=("robot_frame",),
            )
            cortex = build_visual_cortex_core(settings).analyze_frame(frame)
            world = build_world_model_core(settings).update_from_vision(frame, cortex)

            data = json.loads(settings.world_model_state_path.read_text(encoding="utf-8"))

        self.assertEqual(world.mode, "occupied_near_field")
        self.assertEqual(world.depth_state, "monocular_attention_estimate")
        self.assertIn("hand_masks", world.segmentation_layers)
        self.assertIn("near_object_slow_motion", world.planning_hints)
        self.assertIn("tracks", data)

    def test_world_model_offline_without_camera_frame(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(world_model_state_path=Path(temp_dir) / "world.json")
            frame = VisionFrame(
                created_at="2026-05-07T00:00:00+00:00",
                driver="simulated",
                available=False,
                scene="",
                objects=(),
                faces=(),
                hands=(),
                motion="",
                attention_targets=(),
                errors=("geen camera",),
            )
            cortex = build_visual_cortex_core(settings).analyze_frame(frame)
            world = build_world_model_core(settings).update_from_vision(frame, cortex)

        self.assertFalse(world.available)
        self.assertEqual(world.mode, "offline")
        self.assertEqual(world.depth_state, "unavailable")


if __name__ == "__main__":
    unittest.main()
