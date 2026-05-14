from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.neuro_anatomy_core import build_neuro_anatomy_core


class NeuroAnatomyCoreTests(unittest.TestCase):
    def test_snapshot_contains_supplied_brain_and_body_labels(self) -> None:
        core = build_neuro_anatomy_core(Settings())

        snapshot = core.snapshot()

        brain_labels = {region.image_label for region in snapshot.brain_regions}
        nerve_labels = {nerve.image_label for nerve in snapshot.nerve_paths}
        protection_labels = {item.image_label for item in snapshot.protective_structures}
        self.assertIn("Cerebral cortex", brain_labels)
        self.assertIn("Thalamus", brain_labels)
        self.assertIn("Brain Stem", brain_labels)
        self.assertIn("Hippocampus", brain_labels)
        self.assertIn("Skull & Meninges", protection_labels)
        self.assertIn("Spinal Cord", nerve_labels)
        self.assertIn("Median Nerve", nerve_labels)
        self.assertIn("Radial Nerve", nerve_labels)
        self.assertIn("Sciatic Nerve", nerve_labels)
        self.assertIn("thalamus_router", {phase.key for phase in snapshot.signal_loop})

    def test_context_and_detail_cover_anatomy_routes(self) -> None:
        core = build_neuro_anatomy_core(Settings())

        context = core.context_text(max_lines=50)
        protection = core.detail_text("skull_meninges")
        thalamus = core.detail_text("thalamus")
        spinal = core.detail_text("spinal_cord")
        loop = core.handle_console_command("loop")

        self.assertIn("Cerebral cortex", context)
        self.assertIn("Body nerve image map", context)
        self.assertIn("shock isolation", protection)
        self.assertIn("sensory relay", thalamus)
        self.assertIn("central body bus", spinal)
        self.assertIn("input_receptor -> nerve_transport", loop)

    def test_sensorimotor_packet_is_compact_and_text_only(self) -> None:
        core = build_neuro_anatomy_core(Settings())

        packet = core.sensorimotor_packet()

        self.assertEqual(len(packet), 3)
        self.assertIn("thalamus", packet[0])
        self.assertIn("spinal_cord", packet[1])
        self.assertIn("signal_loop", packet[2])
        self.assertNotIn("raw_frame", " ".join(packet))
        self.assertNotIn("raw_audio", " ".join(packet))

    def test_write_snapshot_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "neuro_anatomy.json"
            core = build_neuro_anatomy_core(Settings(neuro_anatomy_state_path=path))

            message = core.write_snapshot()

            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn(str(path), message)
            self.assertIn("protective_structures", data)
            self.assertIn("brain_regions", data)
            self.assertIn("nerve_paths", data)
            self.assertIn("signal_loop", data)


if __name__ == "__main__":
    unittest.main()
