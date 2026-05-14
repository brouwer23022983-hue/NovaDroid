from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Nova_ai.config import Settings
from Nova_ai.vision_core import VisionCore, VisionFrame, _apply_camera_orientation
from Nova_ai.vision_live_core import VisionLiveCore


class VisionCoreTests(unittest.TestCase):
    def test_camera_orientation_flip_can_be_disabled(self) -> None:
        class FakeCv2:
            @staticmethod
            def flip(frame: object, mode: int) -> tuple[object, int]:
                return frame, mode

        frame = object()

        self.assertIs(
            _apply_camera_orientation(
                FakeCv2(),
                frame,
                Settings(vision_camera_flip_horizontal=False),
            ),
            frame,
        )

    def test_camera_orientation_flips_horizontally_by_default(self) -> None:
        class FakeCv2:
            @staticmethod
            def flip(frame: object, mode: int) -> tuple[object, int]:
                return frame, mode

        frame = object()

        self.assertEqual(
            _apply_camera_orientation(FakeCv2(), frame, Settings()),
            (frame, 1),
        )

    def test_simulated_vision_is_offline_without_camera_driver(self) -> None:
        core = VisionCore(settings=Settings())

        frame = core.capture_frame()

        self.assertFalse(frame.available)
        self.assertEqual(frame.driver, "simulated")
        self.assertIn("geen vision-driver", frame.errors[0])

    def test_json_vision_frame_reads_structured_features(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "vision.json"
            path.write_text(
                json.dumps(
                    {
                        "available": True,
                        "scene": "werkbank",
                        "objects": ["robot_frame", "laptop"],
                        "hands": ["hand_left"],
                        "attention_targets": ["robot_frame"],
                        "motion": "stable",
                        "frame_width": 640,
                        "frame_height": 480,
                        "brightness": 120.5,
                        "contrast": 33.2,
                    }
                ),
                encoding="utf-8",
            )
            core = VisionCore(settings=Settings(vision_driver="json", vision_state_path=path))

            frame = core.capture_frame()

        self.assertTrue(frame.available)
        self.assertIn("robot_frame", frame.objects)
        self.assertIn("robot_frame", frame.attention_targets)
        self.assertEqual(frame.frame_width, 640)
        self.assertEqual(frame.frame_height, 480)
        self.assertEqual(frame.brightness, 120.5)

    def test_opencv_vision_reports_missing_dependency_cleanly(self) -> None:
        core = VisionCore(settings=Settings(vision_driver="opencv"))

        with patch("Nova_ai.vision_core._load_cv2", side_effect=ModuleNotFoundError("cv2")):
            frame = core.capture_frame()

        self.assertFalse(frame.available)
        self.assertEqual(frame.driver, "opencv")
        self.assertIn("OpenCV ontbreekt", frame.errors[0])

    def test_camera_detect_reports_missing_dependency_cleanly(self) -> None:
        core = VisionCore(settings=Settings(vision_driver="opencv"))

        with patch("Nova_ai.vision_core._load_cv2", side_effect=ModuleNotFoundError("cv2")):
            text = core.handle_console_command("detect")

        self.assertIn("OpenCV ontbreekt", text)

    def test_visual_cortex_builds_dorsal_and_ventral_packets(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "vision.json"
            cortex_path = root / "visual_cortex.json"
            path.write_text(
                json.dumps(
                    {
                        "available": True,
                        "scene": "werkbank",
                        "objects": ["robot_frame", "laptop"],
                        "hands": ["hand_left"],
                        "attention_targets": ["robot_frame"],
                        "motion": "hand_move",
                    }
                ),
                encoding="utf-8",
            )
            core = VisionCore(
                settings=Settings(
                    vision_driver="json",
                    vision_state_path=path,
                    visual_cortex_state_path=cortex_path,
                )
            )

            text = core.handle_console_command("cortex")
            data = json.loads(cortex_path.read_text(encoding="utf-8"))

        self.assertIn("VisualCortex", text)
        self.assertEqual(data["mode"], "dorsal_motion_focus")
        self.assertIn("targets=robot_frame", data["dorsal_packet"])
        self.assertIn("objects=robot_frame,laptop", data["ventral_packet"])

    def test_write_template_creates_json_frame(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "vision.json"
            core = VisionCore(settings=Settings(vision_state_path=path))

            message = core.write_template()

            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn(str(path), message)
            self.assertTrue(data["available"])
            self.assertIn("objects", data)

    def test_live_vision_state_is_used_without_opening_new_capture(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "live.json"
            path.write_text(
                json.dumps(
                    {
                        "available": True,
                        "running": True,
                        "last_frame": {
                            "available": True,
                            "scene": "live camera stream",
                            "objects": ["visual_pattern_001", "lit_scene"],
                            "faces": [],
                            "hands": [],
                            "attention_targets": ["camera_center"],
                            "motion": "stable",
                            "frame_width": 640,
                            "frame_height": 480,
                            "brightness": 121.0,
                            "contrast": 32.0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            core = VisionCore(
                settings=Settings(
                    vision_driver="opencv",
                    vision_live_enabled=True,
                    vision_live_state_path=path,
                )
            )

            with patch("Nova_ai.vision_core._capture_opencv_frame") as capture:
                frame = core.capture_frame()

        capture.assert_not_called()
        self.assertTrue(frame.available)
        self.assertEqual(frame.driver, "opencv-live")
        self.assertIn("visual_pattern_001", frame.objects)

    def test_live_vision_learns_reusable_visual_patterns(self) -> None:
        features = {
            "brightness": 0.50,
            "contrast": 0.25,
            "edge_density": 0.12,
            "blue_mean": 0.40,
            "green_mean": 0.42,
            "red_mean": 0.44,
            "face_presence": 0.0,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            core = VisionLiveCore(
                settings=Settings(
                    vision_pattern_memory_path=root / "patterns.json",
                    vision_live_state_path=root / "live.json",
                    vision_pattern_match_threshold=0.20,
                )
            )

            first = core.learn_features(features, ("lit_scene",))
            second = core.learn_features({**features, "brightness": 0.51}, ("visual_edges",))
            third = core.learn_features({**features, "brightness": 0.05, "red_mean": 0.90}, ("low_light",))
            core._write_patterns_if_due(force=True)

            data = json.loads((root / "patterns.json").read_text(encoding="utf-8"))

        self.assertEqual(first.id, second.id)
        self.assertNotEqual(first.id, third.id)
        self.assertFalse(data["raw_frame_storage"])
        self.assertEqual(len(data["patterns"]), 2)
        self.assertIn("visual_edges", data["patterns"][0]["hints"])

    def test_live_state_to_frame_includes_active_pattern_label(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "live.json"
            path.write_text(
                json.dumps(
                    {
                        "available": True,
                        "active_pattern_id": "visual_pattern_001",
                        "active_pattern_label": "monitor",
                        "last_frame": {
                            "available": True,
                            "scene": "live camera stream",
                            "objects": ["camera_frame", "lit_scene"],
                            "faces": [],
                            "hands": [],
                            "attention_targets": ["camera_center"],
                            "motion": "stable",
                        },
                    }
                ),
                encoding="utf-8",
            )

            from Nova_ai.vision_live_core import live_state_to_frame

            frame = live_state_to_frame(Settings(vision_live_state_path=path))

        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.objects[0], "monitor")
        self.assertIn("camera_frame", frame.objects)

    def test_live_state_to_frame_includes_compact_preview_objects(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "live.json"
            path.write_text(
                json.dumps(
                    {
                        "available": True,
                        "active_pattern_id": "visual_pattern_001",
                        "active_pattern_label": "monitor",
                        "last_preview_objects": [
                            {
                                "id": "obj_01",
                                "label": "person_candidate",
                                "kind": "person_candidate",
                                "source": "person",
                                "pixels": 7300,
                                "parts": 3,
                                "bbox": [210, 150, 180, 240],
                            }
                        ],
                        "last_frame": {
                            "available": True,
                            "scene": "live camera stream",
                            "objects": ["camera_frame", "lit_scene"],
                            "faces": [],
                            "hands": [],
                            "attention_targets": ["camera_center"],
                            "motion": "stable",
                        },
                    }
                ),
                encoding="utf-8",
            )

            from Nova_ai.vision_live_core import live_state_to_frame

            frame = live_state_to_frame(Settings(vision_live_state_path=path))

        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertIn("person_candidate", frame.objects)
        self.assertIn("person_candidate", frame.attention_targets)

    def test_live_state_to_frame_ignores_stopped_stale_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "live.json"
            path.write_text(
                json.dumps(
                    {
                        "created_at": "2026-05-14T11:03:00+00:00",
                        "available": True,
                        "running": False,
                        "last_frame": {
                            "created_at": "2026-05-12T13:16:05+00:00",
                            "available": True,
                            "scene": "live camera stream",
                            "objects": ["visual_pattern_006", "lit_scene"],
                            "faces": [],
                            "hands": [],
                            "attention_targets": ["camera_center"],
                            "motion": "stable",
                        },
                    }
                ),
                encoding="utf-8",
            )

            from Nova_ai.vision_live_core import live_state_to_frame

            core = VisionLiveCore(settings=Settings(vision_live_state_path=path))
            frame = live_state_to_frame(Settings(vision_live_state_path=path))
            latest = core.latest_frame()

        self.assertIsNone(frame)
        self.assertFalse(latest.available)
        self.assertEqual(latest.objects, ())
        self.assertIn("niet actief", latest.errors[-1])

    def test_can_label_active_visual_pattern(self) -> None:
        features = {
            "brightness": 0.50,
            "contrast": 0.25,
            "edge_density": 0.12,
            "blue_mean": 0.40,
            "green_mean": 0.42,
            "red_mean": 0.44,
            "face_presence": 0.0,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            core = VisionLiveCore(
                settings=Settings(
                    vision_pattern_memory_path=root / "patterns.json",
                    vision_live_state_path=root / "live.json",
                )
            )
            pattern = core.learn_features(features, ("camera_frame",))
            core._write_state(
                running=True,
                available=True,
                frame_count=1,
                fps=1.0,
                active_pattern=pattern,
                vision_frame=None,
                features=features,
                errors=(),
            )

            result = core.label_active_pattern("mijn monitor")
            data = json.loads((root / "patterns.json").read_text(encoding="utf-8"))
            state = json.loads((root / "live.json").read_text(encoding="utf-8"))

        self.assertIn("mijn monitor", result)
        self.assertEqual(data["patterns"][0]["label"], "mijn monitor")
        self.assertEqual(state["active_pattern_label"], "mijn monitor")

    def test_live_preview_groups_body_segments_into_person_candidate(self) -> None:
        from Nova_ai.vision_live_core import _merge_regions

        regions = (
            {
                "box": (250, 220, 140, 170),
                "pixels": 4200,
                "contour": ((250, 220), (390, 220), (390, 390), (250, 390)),
                "source": "motion",
            },
            {
                "box": (280, 150, 90, 85),
                "pixels": 1800,
                "contour": ((280, 150), (370, 150), (370, 235), (280, 235)),
                "source": "edge",
            },
            {
                "box": (210, 255, 55, 135),
                "pixels": 1300,
                "contour": ((210, 255), (265, 255), (265, 390), (210, 390)),
                "source": "motion",
            },
        )

        merged = _merge_regions(regions, frame_width=640, frame_height=480)

        self.assertEqual(merged[0]["source"], "person")
        self.assertEqual(merged[0]["parts"], 3)
        self.assertGreater(merged[0]["pixels"], 7000)
        self.assertLessEqual(len(merged), 1)

    def test_live_preview_can_group_static_pixel_regions_into_person_candidate(self) -> None:
        from Nova_ai.vision_live_core import _merge_regions

        regions = (
            {
                "box": (260, 160, 90, 100),
                "pixels": 3600,
                "contour": ((260, 160), (350, 160), (350, 260), (260, 260)),
                "source": "pixel",
            },
            {
                "box": (225, 250, 160, 150),
                "pixels": 6200,
                "contour": ((225, 250), (385, 250), (385, 400), (225, 400)),
                "source": "pixel",
            },
        )

        merged = _merge_regions(regions, frame_width=640, frame_height=480)

        self.assertEqual(merged[0]["source"], "person")
        self.assertEqual(merged[0]["parts"], 2)
        self.assertGreater(merged[0]["pixels"], 9000)

    def test_single_static_body_region_can_be_person_candidate(self) -> None:
        from Nova_ai.vision_live_core import _person_candidate_from_regions

        person = _person_candidate_from_regions(
            [
                {
                    "box": (260, 120, 120, 230),
                    "pixels": 18000,
                    "contour": ((260, 120), (380, 120), (380, 350), (260, 350)),
                    "source": "pixel",
                }
            ],
            frame_width=640,
            frame_height=480,
        )

        self.assertIsNotNone(person)
        assert person is not None
        self.assertEqual(person["source"], "person")
        self.assertEqual(person["parts"], 1)
        self.assertIn("pose_box", person)

    def test_tiny_motion_clusters_do_not_become_person_candidate(self) -> None:
        from Nova_ai.vision_live_core import _person_candidate_from_regions

        person = _person_candidate_from_regions(
            [
                {"box": (167, 134, 10, 8), "pixels": 119, "source": "motion"},
                {"box": (182, 148, 7, 7), "pixels": 117, "source": "motion"},
                {"box": (178, 142, 12, 16), "pixels": 90, "source": "edge"},
            ],
            frame_width=320,
            frame_height=240,
        )

        self.assertIsNone(person)

    def test_small_static_object_region_does_not_become_person_candidate(self) -> None:
        from Nova_ai.vision_live_core import _merge_regions

        regions = (
            {
                "box": (25, 95, 50, 45),
                "pixels": 2100,
                "contour": ((25, 95), (75, 95), (75, 140), (25, 140)),
                "source": "pixel",
            },
        )

        merged = _merge_regions(regions, frame_width=320, frame_height=240)

        self.assertEqual(merged[0]["source"], "pixel")

    def test_top_left_curtain_like_cluster_does_not_become_person_candidate(self) -> None:
        from Nova_ai.vision_live_core import _person_candidate_from_regions

        person = _person_candidate_from_regions(
            [
                {
                    "box": (0, 0, 128, 260),
                    "pixels": 5200,
                    "contour": ((0, 0), (128, 0), (128, 260), (0, 260)),
                    "source": "pixel",
                },
                {
                    "box": (36, 45, 70, 95),
                    "pixels": 460,
                    "contour": ((36, 45), (106, 45), (106, 140), (36, 140)),
                    "source": "edge",
                },
                {
                    "box": (20, 90, 78, 150),
                    "pixels": 390,
                    "contour": ((20, 90), (98, 90), (98, 240), (20, 240)),
                    "source": "motion",
                },
            ],
            frame_width=320,
            frame_height=360,
        )

        self.assertIsNone(person)

    def test_side_visible_body_can_still_be_person_candidate(self) -> None:
        from Nova_ai.vision_live_core import _person_candidate_from_regions

        person = _person_candidate_from_regions(
            [
                {
                    "box": (238, 92, 82, 180),
                    "pixels": 9000,
                    "contour": ((238, 92), (320, 92), (320, 272), (238, 272)),
                    "source": "pixel",
                },
                {
                    "box": (242, 112, 60, 70),
                    "pixels": 1500,
                    "contour": ((242, 112), (302, 112), (302, 182), (242, 182)),
                    "source": "edge",
                },
            ],
            frame_width=320,
            frame_height=360,
        )

        self.assertIsNotNone(person)

    def test_person_candidate_pose_box_stays_nearer_body_core(self) -> None:
        from Nova_ai.vision_live_core import _person_candidate_from_regions

        person = _person_candidate_from_regions(
            [
                {
                    "box": (260, 180, 95, 190),
                    "pixels": 7600,
                    "contour": ((260, 180), (355, 180), (355, 370), (260, 370)),
                    "source": "pixel",
                },
                {
                    "box": (278, 112, 58, 60),
                    "pixels": 1500,
                    "contour": ((278, 112), (336, 112), (336, 172), (278, 172)),
                    "source": "edge",
                },
                {
                    "box": (130, 208, 110, 35),
                    "pixels": 1200,
                    "contour": ((130, 208), (240, 208), (240, 243), (130, 243)),
                    "source": "motion",
                },
            ],
            frame_width=640,
            frame_height=480,
        )

        self.assertIsNotNone(person)
        assert person is not None
        person_box = person["box"]
        pose_box = person["pose_box"]
        person_center = person_box[0] + person_box[2] / 2.0
        pose_center = pose_box[0] + pose_box[2] / 2.0

        self.assertLess(pose_box[2], person_box[2])
        self.assertLess(abs(pose_center - 307.5), abs(person_center - 307.5))

    def test_person_candidate_can_build_simple_skeleton(self) -> None:
        from Nova_ai.vision_live_core import _skeleton_from_person_box

        skeleton = _skeleton_from_person_box(
            (210, 150, 180, 240),
            frame_width=640,
            frame_height=480,
        )

        keypoints = skeleton["keypoints"]
        self.assertIn("head", keypoints)
        self.assertIn("neck", keypoints)
        self.assertIn("left_wrist", keypoints)
        self.assertIn("right_ankle", keypoints)
        self.assertIn(("head", "neck"), skeleton["segments"])
        self.assertGreater(skeleton["confidence"], 0.0)

    def test_live_frame_delay_can_use_fixed_24ms_interval(self) -> None:
        from Nova_ai.vision_live_core import _target_frame_delay

        self.assertAlmostEqual(
            _target_frame_delay(fps=24.0, fallback_interval=0.024),
            0.024,
            places=4,
        )

    def test_live_frame_delay_uses_camera_fps_when_interval_is_slower(self) -> None:
        from Nova_ai.vision_live_core import _target_frame_delay

        self.assertAlmostEqual(
            _target_frame_delay(fps=24.0, fallback_interval=0.2),
            1.0 / 24.0,
            places=4,
        )

    def test_live_activity_signature_ignores_pattern_id_flip(self) -> None:
        from Nova_ai.vision_live_core import VisualPattern, _activity_signature

        frame = VisionFrame(
            created_at="now",
            driver="opencv",
            available=True,
            scene="test",
            objects=("camera_frame", "lit_scene"),
            faces=("face_1",),
            hands=(),
            attention_targets=("face_1",),
            motion="stable",
            brightness=155.0,
            contrast=55.0,
        )
        first = VisualPattern(
            id="visual_pattern_001",
            label="visual_pattern_001",
            created_at="now",
            updated_at="now",
            seen_count=1,
            vector=(),
            hints=(),
        )
        second = VisualPattern(
            id="visual_pattern_035",
            label="visual_pattern_035",
            created_at="now",
            updated_at="now",
            seen_count=99,
            vector=(),
            hints=(),
        )

        self.assertEqual(_activity_signature(first, frame), _activity_signature(second, frame))

    def test_live_activity_signature_buckets_generic_eye_regions(self) -> None:
        from Nova_ai.vision_live_core import VisualPattern, _activity_signature

        pattern = VisualPattern(
            id="visual_pattern_001",
            label="visual_pattern_001",
            created_at="now",
            updated_at="now",
            seen_count=1,
            vector=(),
            hints=(),
        )
        base = {
            "created_at": "now",
            "driver": "opencv",
            "available": True,
            "scene": "test",
            "faces": (),
            "hands": (),
            "motion": "stable",
            "brightness": 155.0,
            "contrast": 55.0,
        }
        first = VisionFrame(
            **base,
            objects=("eye_pattern_003", "object_candidate_upper", "edge_region_left", "camera_frame"),
            attention_targets=("eye_focus_center", "object_candidate_upper"),
        )
        second = VisionFrame(
            **base,
            objects=("eye_pattern_004", "person_candidate", "edge_region_right", "camera_frame"),
            attention_targets=("eye_focus_center", "person_candidate"),
        )

        self.assertEqual(_activity_signature(pattern, first), _activity_signature(pattern, second))

    def test_live_activity_signature_buckets_visual_pattern_labels(self) -> None:
        from Nova_ai.vision_live_core import VisualPattern, _activity_signature

        pattern = VisualPattern(
            id="visual_pattern_001",
            label="visual_pattern_001",
            created_at="now",
            updated_at="now",
            seen_count=1,
            vector=(),
            hints=(),
        )
        base = {
            "created_at": "now",
            "driver": "opencv",
            "available": True,
            "scene": "test",
            "faces": (),
            "hands": (),
            "attention_targets": ("eye_focus_center",),
            "motion": "stable",
            "brightness": 155.0,
            "contrast": 55.0,
        }
        first = VisionFrame(**base, objects=("visual_pattern_004", "camera_frame", "lit_scene"))
        second = VisionFrame(**base, objects=("visual_pattern_016", "camera_frame", "lit_scene"))

        self.assertEqual(_activity_signature(pattern, first), _activity_signature(pattern, second))

    def test_live_preview_rebuilds_overlay_objects_for_current_frame(self) -> None:
        from Nova_ai.vision_live_core import VisualPattern

        core = VisionLiveCore(settings=Settings())
        core._preview_objects = (
            {
                "id": "old",
                "label": "person_skeleton",
                "kind": "person_skeleton",
                "source": "skeleton",
                "box": (10, 10, 80, 160),
                "color": "#30d5a8",
                "bgr": (168, 213, 48),
                "skeleton": {},
            },
        )
        frame = VisionFrame(
            created_at="now",
            driver="opencv",
            available=True,
            scene="test",
            objects=(),
            faces=(),
            hands=(),
            attention_targets=(),
            motion="stable",
        )
        pattern = VisualPattern(
            id="visual_pattern_001",
            label="visual_pattern_001",
            created_at="now",
            updated_at="now",
            seen_count=1,
            vector=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            hints=(),
        )

        with patch(
            "Nova_ai.vision_live_core._preview_images_from_frame",
            return_value=(b"normal", b"overlay", [], object()),
        ) as build_preview:
            core._update_preview(object(), object(), frame, pattern, refresh_objects=False)

        self.assertIsNone(build_preview.call_args.kwargs["objects"])
        self.assertFalse(build_preview.call_args.kwargs["skeleton_enabled"])

    def test_live_preview_exposes_person_and_generic_region_objects(self) -> None:
        from Nova_ai.vision_live_core import VisualPattern, _preview_objects

        class FakeFrame:
            shape = (240, 320, 3)

        frame = VisionFrame(
            created_at="now",
            driver="opencv",
            available=True,
            scene="test",
            objects=(),
            faces=(),
            hands=(),
            attention_targets=(),
            motion="stable",
        )
        pattern = VisualPattern(
            id="visual_pattern_001",
            label="visual_pattern_001",
            created_at="now",
            updated_at="now",
            seen_count=1,
            vector=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            hints=(),
        )
        regions = [
            {"box": (10, 10, 30, 30), "pixels": 900, "source": "pixel"},
            {
                "box": (120, 40, 90, 170),
                "pose_box": (128, 40, 74, 170),
                "pixels": 12000,
                "source": "person",
                "parts": 2,
            },
            {"box": (220, 20, 20, 20), "pixels": 400, "source": "motion"},
        ]

        with patch("Nova_ai.vision_live_core._candidate_regions", return_value=regions):
            objects = _preview_objects(
                object(),
                FakeFrame(),
                frame,
                pattern,
                motion_reference=None,
                current_gray=None,
            )

        labels = [item["label"] for item in objects]
        self.assertEqual(
            labels,
            ["object_candidate_left", "person_candidate", "person_skeleton", "motion_region_right"],
        )

        with patch("Nova_ai.vision_live_core._candidate_regions", return_value=regions):
            objects_without_skeleton = _preview_objects(
                object(),
                FakeFrame(),
                frame,
                pattern,
                motion_reference=None,
                current_gray=None,
                include_skeleton=False,
            )

        self.assertEqual(
            [item["label"] for item in objects_without_skeleton],
            ["object_candidate_left", "person_candidate", "motion_region_right"],
        )

    def test_live_preview_keeps_pattern_rows_when_skeleton_overlay_disabled(self) -> None:
        from Nova_ai.vision_live_core import VisualPattern, _recognition_preview_objects

        frame = VisionFrame(
            created_at="now",
            driver="opencv",
            available=True,
            scene="test",
            objects=("camera_frame", "resolution_640x480", "lit_scene", "visual_edges"),
            faces=("face_1",),
            hands=(),
            attention_targets=("face_1",),
            motion="stable",
        )
        pattern = VisualPattern(
            id="visual_pattern_035",
            label="visual_pattern_035",
            created_at="now",
            updated_at="now",
            seen_count=10,
            vector=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            hints=(),
        )

        objects = _recognition_preview_objects(frame, pattern)
        labels = [item["label"] for item in objects]

        self.assertEqual(labels[:2], ["visual_pattern_035", "face_1"])
        self.assertIn("lit_scene", labels)
        self.assertIn("visual_edges", labels)
        self.assertNotIn("camera_frame", labels)
        self.assertNotIn("resolution_640x480", labels)
        self.assertTrue(all(item["box"] == () for item in objects))

    def test_live_preview_downranks_top_border_pixel_strips(self) -> None:
        from Nova_ai.vision_live_core import _merge_regions

        regions = (
            {
                "box": (276, 0, 44, 168),
                "pixels": 5000,
                "contour": ((276, 0), (320, 0), (320, 168), (276, 168)),
                "source": "pixel",
            },
            {
                "box": (185, 190, 42, 54),
                "pixels": 360,
                "contour": ((185, 190), (227, 190), (227, 244), (185, 244)),
                "source": "edge",
            },
        )

        merged = _merge_regions(regions, frame_width=640, frame_height=480)

        self.assertEqual(merged[0]["source"], "edge")

    def test_live_state_persists_compact_preview_objects_without_raw_pixels(self) -> None:
        features = {
            "brightness": 0.50,
            "contrast": 0.25,
            "edge_density": 0.12,
            "blue_mean": 0.40,
            "green_mean": 0.42,
            "red_mean": 0.44,
            "face_presence": 0.0,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            core = VisionLiveCore(
                settings=Settings(
                    vision_pattern_memory_path=root / "patterns.json",
                    vision_live_state_path=root / "live.json",
                )
            )
            pattern = core.learn_features(features, ("camera_frame",))
            core._preview_objects = (
                {
                    "id": "obj_01",
                    "label": "person_candidate",
                    "kind": "person_candidate",
                    "source": "person",
                    "pixels": 7300,
                    "parts": 3,
                    "box": (210, 150, 180, 240),
                    "contour": ((210, 150), (390, 150), (390, 390), (210, 390)),
                },
                {
                    "id": "skel_01",
                    "label": "person_skeleton",
                    "kind": "person_skeleton",
                    "source": "skeleton",
                    "pixels": 7300,
                    "parts": 3,
                    "box": (210, 150, 180, 240),
                    "skeleton": {
                        "keypoints": {
                            "head": (300, 179),
                            "neck": (300, 212),
                            "pelvis": (300, 299),
                        },
                        "segments": (("head", "neck"), ("neck", "pelvis")),
                        "head_radius": 12,
                        "confidence": 0.56,
                    },
                },
            )

            core._write_state(
                running=True,
                available=True,
                frame_count=1,
                fps=1.0,
                active_pattern=pattern,
                vision_frame=None,
                features=features,
                errors=(),
            )
            state = json.loads((root / "live.json").read_text(encoding="utf-8"))

        self.assertFalse(state["raw_frame_storage"])
        self.assertEqual(state["last_preview_objects"][0]["label"], "person_candidate")
        self.assertEqual(state["last_preview_objects"][0]["pixels"], 7300)
        self.assertNotIn("contour", state["last_preview_objects"][0])
        self.assertEqual(state["last_preview_objects"][1]["label"], "person_skeleton")
        self.assertIn("head", state["last_preview_objects"][1]["skeleton"]["keypoints"])
        self.assertNotIn("contour", state["last_preview_objects"][1])

    def test_eye_light_state_tracks_pupil_and_retinal_gain(self) -> None:
        from Nova_ai.vision_live_core import _eye_light_state_from_features, _retinal_thresholds_from_gray

        low = _eye_light_state_from_features({"brightness": 0.10, "contrast": 0.20})
        bright = _eye_light_state_from_features({"brightness": 0.90, "contrast": 0.40})

        self.assertEqual(low["condition"], "low_light")
        self.assertEqual(bright["condition"], "overbright")
        self.assertGreater(low["pupil_open"], bright["pupil_open"])
        self.assertGreater(low["retinal_gain"], bright["retinal_gain"])

        class FakeGray:
            def __init__(self, mean: float, std: float) -> None:
                self._mean = mean
                self._std = std

            def mean(self) -> float:
                return self._mean

            def std(self) -> float:
                return self._std

        dark_thresholds = _retinal_thresholds_from_gray(FakeGray(30.0, 20.0))
        bright_thresholds = _retinal_thresholds_from_gray(FakeGray(230.0, 20.0))

        self.assertLess(dark_thresholds["saturation"], bright_thresholds["saturation"])
        self.assertLess(dark_thresholds["contrast"], bright_thresholds["contrast"])
        self.assertLess(dark_thresholds["bright"], bright_thresholds["bright"])


if __name__ == "__main__":
    unittest.main()
