from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.sensor_array_processor import DEFAULT_SENSOR_NODES, build_sensor_array_processor


class SensorArrayProcessorTests(unittest.TestCase):
    def test_default_sensor_array_is_disabled_without_hardware(self) -> None:
        processor = build_sensor_array_processor(Settings())

        snapshot = processor.capture()
        event = snapshot.to_event()

        self.assertFalse(snapshot.enabled)
        self.assertEqual(snapshot.driver, "off")
        self.assertEqual(len(snapshot.nodes), 18)
        self.assertEqual(snapshot.signals, ())
        self.assertFalse(event.enabled)

    def test_default_nodes_match_planned_body_layout(self) -> None:
        keys = {node.key for node in DEFAULT_SENSOR_NODES}

        self.assertIn("head_top", keys)
        self.assertIn("neck_upper", keys)
        self.assertIn("neck_lower", keys)
        self.assertIn("chest", keys)
        self.assertIn("abdomen", keys)
        self.assertIn("pelvis", keys)
        self.assertIn("left_upper_arm", keys)
        self.assertIn("left_forearm", keys)
        self.assertIn("left_hand", keys)
        self.assertIn("right_thigh", keys)
        self.assertIn("right_shin", keys)
        self.assertIn("right_foot", keys)

    def test_json_driver_reads_enabled_sensor_values_when_configured(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sensor_array.json"
            path.write_text(
                json.dumps(
                    {
                        "nodes": [
                            {
                                "key": "head_top",
                                "yaw": 1.0,
                                "pitch": 2.0,
                                "roll": 3.0,
                                "gyro_x": 0.1,
                                "gyro_y": 0.2,
                                "gyro_z": 0.3,
                                "confidence": 0.8,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            processor = build_sensor_array_processor(
                Settings(
                    sensor_array_enabled=True,
                    sensor_array_driver="json",
                    sensor_array_state_path=path,
                )
            )

            snapshot = processor.capture()

        self.assertTrue(snapshot.enabled)
        self.assertEqual(len(snapshot.signals), 6)
        self.assertEqual(snapshot.signals[0].name, "head_top_yaw")


if __name__ == "__main__":
    unittest.main()
