from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.human_sensor_core import HumanSensorCore, SENSOR_REPLICAS, senses_by_priority


class HumanSensorCoreTests(unittest.TestCase):
    def test_sensor_map_contains_core_human_senses(self) -> None:
        senses = {item.sense for item in SENSOR_REPLICAS}

        self.assertIn("hearing", senses)
        self.assertIn("vision", senses)
        self.assertIn("vestibular", senses)
        self.assertIn("touch", senses)
        self.assertIn("proprioception", senses)
        self.assertIn("pain", senses)

    def test_plan_text_prioritizes_existing_ears_and_safety(self) -> None:
        core = HumanSensorCore(settings=Settings())

        text = core.plan_text()

        self.assertIn("bestaande_drivers=1", text)
        self.assertIn("hearing", text)
        self.assertIn("pain", text)

    def test_detail_text_returns_specific_sensor(self) -> None:
        core = HumanSensorCore(settings=Settings())

        text = core.detail_text("air")

        self.assertIn("BME688", text)
        self.assertIn("geen echte neus", text)

    def test_write_map_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sensor_map.json"
            core = HumanSensorCore(settings=Settings(sensor_map_path=path))

            message = core.write_map()

            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn(str(path), message)
            self.assertGreaterEqual(len(data), 8)

    def test_senses_by_priority(self) -> None:
        order = senses_by_priority(SENSOR_REPLICAS)

        self.assertEqual(order[0], "hearing")
        self.assertIn("vision", order[:4])


if __name__ == "__main__":
    unittest.main()
