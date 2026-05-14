from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.sensorium_core import SensoriumCore, build_sensorium_core


class SensoriumCoreTests(unittest.TestCase):
    def test_sensorium_contains_vision_hearing_movement_and_body(self) -> None:
        core = build_sensorium_core(Settings())

        snapshot = core.capture_snapshot()

        keys = {item.key for item in snapshot.modalities}
        self.assertEqual(snapshot.mode, "nominal")
        self.assertIn("vision", keys)
        self.assertIn("world_model", keys)
        self.assertIn("hearing", keys)
        self.assertIn("movement", keys)
        self.assertIn("sensor_array", keys)
        self.assertIn("body", keys)
        self.assertIn("touch", keys)
        self.assertIn("feeling", keys)
        self.assertIn("proximity", keys)
        self.assertIn("thermoception", keys)
        self.assertIn("chemical", keys)
        self.assertIn("taste_proxy", keys)
        self.assertIn("interoception", keys)
        self.assertTrue(any("body_nerve_map" in item for item in snapshot.memory_packet))

    def test_sensorium_writes_multimodal_state_without_raw_media(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sensorium.json"
            core = build_sensorium_core(Settings(sensorium_state_path=path))

            message = core.write_snapshot()

            text = path.read_text(encoding="utf-8")
            self.assertIn(str(path), message)
            self.assertIn("memory_packet", text)
            self.assertNotIn("raw_audio", text)
            self.assertNotIn("raw_frame", text)

    def test_sensorium_status_text_is_stable(self) -> None:
        core: SensoriumCore = build_sensorium_core(Settings())

        status = core.status_text()

        self.assertIn("sensorium=aan", status)
        self.assertIn("modalities=13", status)

    def test_body_signals_feed_machine_sense_proxies(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "body_input.json"
            path.write_text(
                json.dumps(
                    {
                        "battery_soc": 61,
                        "rail_current": 1.1,
                        "fall_risk": 0.05,
                        "touch_contact": True,
                        "pressure_level": 0.42,
                        "collision_margin": 30,
                        "actuator_temp": 58,
                        "surface_temp": 29,
                        "voc_index": 150,
                        "co2_ppm": 700,
                        "humidity": 55,
                        "fluid_detected": True,
                    }
                ),
                encoding="utf-8",
            )
            core = build_sensorium_core(
                Settings(body_input_driver="json", body_input_state_path=path)
            )

            snapshot = core.capture_snapshot()

        states = {item.key: item.status for item in snapshot.modalities}
        self.assertEqual(states["touch"], "detected")
        self.assertEqual(states["proximity"], "near")
        self.assertEqual(states["thermoception"], "warm")
        self.assertEqual(states["chemical"], "watch")
        self.assertEqual(states["taste_proxy"], "detected")
        self.assertIn("touch", snapshot.attention_focus)


if __name__ == "__main__":
    unittest.main()
