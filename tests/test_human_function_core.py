from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.human_function_core import (
    HUMAN_FUNCTIONS,
    HumanFunctionCore,
    feasible_function_keys,
)


class HumanFunctionCoreTests(unittest.TestCase):
    def test_function_map_covers_major_human_function_groups(self) -> None:
        keys = {item.key for item in HUMAN_FUNCTIONS}

        self.assertIn("vision", keys)
        self.assertIn("hearing", keys)
        self.assertIn("balance", keys)
        self.assertIn("proprioception", keys)
        self.assertIn("pain_reflex", keys)
        self.assertIn("homeostasis", keys)
        self.assertIn("drive_value", keys)
        self.assertIn("power_metabolism", keys)
        self.assertIn("immune_security", keys)
        self.assertIn("sleep_maintenance", keys)

    def test_status_counts_existing_partial_and_planned(self) -> None:
        core = HumanFunctionCore(settings=Settings())

        text = core.status_text()

        self.assertIn("human_functions=", text)
        self.assertIn("existing=", text)
        self.assertIn("partial=", text)
        self.assertIn("planned=", text)

    def test_detail_returns_core_and_safety(self) -> None:
        core = HumanFunctionCore(settings=Settings())

        text = core.detail_text("power_metabolism")

        self.assertIn("PowerMetabolismCore", text)
        self.assertIn("USB-C PD", text)

    def test_write_map_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "functions.json"
            core = HumanFunctionCore(settings=Settings(human_function_map_path=path))

            message = core.write_map()

            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn(str(path), message)
            self.assertGreaterEqual(len(data), 20)

    def test_feasible_function_keys_include_robot_analogs(self) -> None:
        keys = feasible_function_keys(HUMAN_FUNCTIONS)

        self.assertIn("reproduction_continuity", keys)
        self.assertIn("immune_security", keys)


if __name__ == "__main__":
    unittest.main()
