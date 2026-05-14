from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.audio_pattern_core import AudioPatternCore
from Nova_ai.config import Settings


class AudioPatternCoreTests(unittest.TestCase):
    def test_learns_new_pattern_and_recognizes_known_pattern(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(
                audio_pattern_memory_path=Path(temp_dir) / "audio_patterns.json",
                audio_pattern_match_threshold=0.70,
                subconscious_min_chars=3,
            )
            core = AudioPatternCore(settings=settings)

            first = core.observe_text("ventilator geluid op achtergrond", source="mic")
            second = core.observe_text("ventilator geluid op achtergrond", source="mic")

            self.assertEqual(first.status, "new")
            self.assertEqual(second.status, "known")
            self.assertIsNotNone(second.pattern)
            assert second.pattern is not None
            self.assertEqual(second.pattern.seen_count, 2)
            data = json.loads(settings.audio_pattern_memory_path.read_text(encoding="utf-8"))
            self.assertFalse(data["raw_audio_storage"])

    def test_different_pattern_is_stored_as_new(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(
                audio_pattern_memory_path=Path(temp_dir) / "audio_patterns.json",
                audio_pattern_match_threshold=0.70,
                subconscious_min_chars=3,
            )
            core = AudioPatternCore(settings=settings)

            first = core.observe_text("ventilator geluid op achtergrond", source="mic")
            second = core.observe_text("iemand zegt hallo nova", source="mic")

            self.assertEqual(first.status, "new")
            self.assertEqual(second.status, "new")
            self.assertEqual(len(core.recent_patterns(limit=5)), 2)

    def test_disabled_memory_does_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "audio_patterns.json"
            settings = Settings(
                audio_pattern_memory_enabled=False,
                audio_pattern_memory_path=path,
            )
            core = AudioPatternCore(settings=settings)

            result = core.observe_text("dit wordt niet opgeslagen", source="mic")

            self.assertEqual(result.status, "disabled")
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
