from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.subconscious_core import SubconsciousCore


class SubconsciousCoreTests(unittest.TestCase):
    def test_adds_and_reads_recent_observations(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(
                subconscious_path=Path(temp_dir) / "subconscious.jsonl",
                audio_pattern_memory_path=Path(temp_dir) / "audio_patterns.json",
                subconscious_context_limit=2,
                subconscious_min_chars=3,
            )
            core = SubconsciousCore(settings=settings)

            self.assertTrue(core.add_observation("achtergrond zin", source="test"))

            observations = core.recent_observations()
            self.assertEqual(observations[0].text, "achtergrond zin")
            self.assertIn("achtergrond zin", core.context_text())

    def test_ignores_short_or_disabled_observations(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(
                subconscious_path=Path(temp_dir) / "subconscious.jsonl",
                audio_pattern_memory_path=Path(temp_dir) / "audio_patterns.json",
                subconscious_audio_enabled=False,
            )
            core = SubconsciousCore(settings=settings)

            self.assertFalse(core.add_observation("dit wordt niet opgeslagen"))
            self.assertEqual(core.recent_observations(), [])

    def test_keeps_configured_max_observations(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(
                subconscious_path=Path(temp_dir) / "subconscious.jsonl",
                audio_pattern_memory_path=Path(temp_dir) / "audio_patterns.json",
                subconscious_max_observations=2,
                subconscious_context_limit=5,
                subconscious_min_chars=1,
            )
            core = SubconsciousCore(settings=settings)

            core.add_observation("een")
            core.add_observation("twee")
            core.add_observation("drie")

            observations = core.recent_observations(limit=5)
            self.assertEqual([item.text for item in observations], ["twee", "drie"])

    def test_blocks_stale_self_capability_denials(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(
                subconscious_path=Path(temp_dir) / "subconscious.jsonl",
                audio_pattern_memory_path=Path(temp_dir) / "audio_patterns.json",
                subconscious_min_chars=3,
            )
            core = SubconsciousCore(settings=settings)

            self.assertFalse(core.add_observation("maar ik kan het niet", source="test"))
            self.assertEqual(core.recent_observations(), [])

    def test_known_audio_pattern_is_recognized_without_new_observation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                subconscious_path=root / "subconscious.jsonl",
                audio_pattern_memory_path=root / "audio_patterns.json",
                subconscious_min_chars=3,
            )
            core = SubconsciousCore(settings=settings)

            self.assertTrue(core.add_observation("achtergrond ventilator geluid", source="test"))
            self.assertFalse(core.add_observation("achtergrond ventilator geluid", source="test"))

            observations = core.recent_observations(limit=5)
            patterns = core.audio_patterns.recent_patterns(limit=5)
            self.assertEqual([item.text for item in observations], ["achtergrond ventilator geluid"])
            self.assertEqual(len(patterns), 1)
            self.assertEqual(patterns[0].seen_count, 2)


if __name__ == "__main__":
    unittest.main()
