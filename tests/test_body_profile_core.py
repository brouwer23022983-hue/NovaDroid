from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.body_profile_core import build_body_profile_core
from Nova_ai.config import Settings


class BodyProfileCoreTests(unittest.TestCase):
    def test_candidate_profile_contains_supplied_global_specs(self) -> None:
        core = build_body_profile_core(Settings())

        snapshot = core.snapshot()

        dimensions = {item.key: item for item in snapshot.dimensions}
        self.assertEqual(snapshot.brand, "EL doll")
        self.assertEqual(snapshot.material, "Standaard TPE")
        self.assertEqual(dimensions["height"].value, 158)
        self.assertEqual(dimensions["weight"].value, 34)
        self.assertEqual(dimensions["bust_circumference"].value, 71)
        self.assertEqual(dimensions["waist_circumference"].value, 49)
        self.assertEqual(dimensions["hip_circumference"].value, 80)

    def test_face_body_and_protected_zones_are_separate(self) -> None:
        core = build_body_profile_core(Settings())

        snapshot = core.snapshot()
        zones = {zone.key: zone for zone in snapshot.zones}
        protected = {zone.key: zone for zone in snapshot.protected_zones}

        self.assertIn("head_face", zones)
        self.assertIn("smile_left", zones["head_face"].virtual_controls)
        self.assertIn("feet", zones)
        self.assertIn("front_pelvic_opening", protected)
        self.assertEqual(protected["front_pelvic_opening"].policy, "protected_optional_tactile_no_actuator_default_off")
        self.assertEqual(len(snapshot.sensitive_tactile_patches), 4)

    def test_plan_and_detail_are_hardware_oriented(self) -> None:
        core = build_body_profile_core(Settings())

        plan = core.plan_text()
        face = core.detail_text("head_face")
        protected = core.detail_text("front_pelvic_opening")
        patch = core.detail_text("front_pelvic_tactile_patch")

        self.assertIn("Hardware zones", plan)
        self.assertIn("jaw_open", face)
        self.assertIn("tendon/cable mixer", face)
        self.assertIn("not an actuator target", protected)
        self.assertIn("abstract body signal", patch)

    def test_write_snapshot_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "body_profile.json"
            core = build_body_profile_core(Settings(body_profile_path=path))

            message = core.write_snapshot()

            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn(str(path), message)
            self.assertIn("dimensions", data)
            self.assertIn("protected_zones", data)
            self.assertIn("sensitive_tactile_patches", data)


if __name__ == "__main__":
    unittest.main()
