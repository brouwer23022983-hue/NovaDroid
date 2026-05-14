from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.memory import MemoryStore
from Nova_ai.neural_core import build_neural_core
from Nova_ai.subconscious_core import SubconsciousCore
from Nova_ai.thought_core import ThoughtCore


class ThoughtCoreTests(unittest.TestCase):
    def test_tick_writes_local_thought_without_provider(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                subconscious_path=root / "subconscious.jsonl",
                audio_pattern_memory_path=root / "audio_patterns.json",
                thoughts_path=root / "thoughts.jsonl",
                subconscious_min_chars=3,
            )
            memory = MemoryStore(settings.memory_path)
            memory.add_message("user", "Nova, onthoud deze lokale test")
            subconscious = SubconsciousCore(settings=settings)
            subconscious.add_observation("geluid in de kamer", source="test")
            thoughts = ThoughtCore(
                settings=settings,
                memory=memory,
                subconscious=subconscious,
            )

            snapshot = thoughts.tick(trigger="test")

            self.assertIsNotNone(snapshot)
            self.assertTrue(settings.thoughts_path.exists())
            self.assertIn("Onderlaag", thoughts.context_text())
            self.assertIn("lokale test", thoughts.context_text())

    def test_disabled_thoughts_do_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                thoughts_path=root / "thoughts.jsonl",
                thoughts_enabled=False,
            )
            thoughts = ThoughtCore(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                subconscious=SubconsciousCore(settings=settings),
            )

            self.assertIsNone(thoughts.tick(trigger="test"))
            self.assertFalse(settings.thoughts_path.exists())

    def test_tick_emits_activity_callback(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                subconscious_path=root / "subconscious.jsonl",
                thoughts_path=root / "thoughts.jsonl",
            )
            thoughts = ThoughtCore(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                subconscious=SubconsciousCore(settings=settings),
            )
            seen = []
            thoughts.activity_callback = lambda snapshot: seen.append(snapshot)

            thoughts.tick(trigger="test")

        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].trigger, "test")

    def test_tick_pulses_neural_core(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                subconscious_path=root / "subconscious.jsonl",
                thoughts_path=root / "thoughts.jsonl",
                neural_state_path=root / "neural.json",
            )
            memory = MemoryStore(settings.memory_path)
            memory.upsert_memory("nova:purpose", "Purpose: lokale brain core bouwen", "test")
            neural = build_neural_core(settings)
            neural_snapshots = []
            thoughts = ThoughtCore(
                settings=settings,
                memory=memory,
                subconscious=SubconsciousCore(settings=settings),
                neural_core=neural,
                neural_activity_callback=lambda snapshot: neural_snapshots.append(snapshot),
            )

            thoughts.tick(trigger="timer")

            self.assertTrue(settings.neural_state_path.exists())
            self.assertEqual(len(neural_snapshots), 1)
            self.assertGreater(neural_snapshots[0].fired_count, 0)

    def test_idle_tick_uses_purpose_memory_as_drive(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                subconscious_path=root / "subconscious.jsonl",
                thoughts_path=root / "thoughts.jsonl",
            )
            memory = MemoryStore(settings.memory_path)
            memory.upsert_memory(
                "nova:purpose",
                "Purpose: Abel helpen een veilige lokale robot core bouwen",
                "test",
            )
            thoughts = ThoughtCore(
                settings=settings,
                memory=memory,
                subconscious=SubconsciousCore(settings=settings),
            )

            snapshot = thoughts.tick(trigger="idle")

        self.assertIsNotNone(snapshot)
        assert snapshot is not None
        self.assertIn("Purpose-memory", snapshot.summary)
        self.assertIn("robot core", snapshot.summary)
        self.assertIn("Genoegdoening=", snapshot.summary)
        self.assertGreater(snapshot.satisfaction, 0.5)

    def test_purpose_memory_keeps_moving_after_max_entries_cap(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                subconscious_path=root / "subconscious.jsonl",
                thoughts_path=root / "thoughts.jsonl",
                thoughts_max_entries=2,
            )
            memory = MemoryStore(settings.memory_path)
            memory.upsert_memory("nova:purpose", "Purpose: lokale robot core bouwen", "test")
            memory.upsert_memory("nova:open_loop", "Open loop: voice en vision verbeteren", "test")
            memory.upsert_memory(
                "nova:satisfaction",
                "Genoegdoening-proxy: kleine voortgang is voldoende",
                "test",
            )
            thoughts = ThoughtCore(
                settings=settings,
                memory=memory,
                subconscious=SubconsciousCore(settings=settings),
            )

            snapshots = [thoughts.tick(trigger="timer") for _ in range(5)]

        summaries = [snapshot.summary for snapshot in snapshots if snapshot is not None]
        indexes = [snapshot.tick_index for snapshot in snapshots if snapshot is not None]
        self.assertGreater(len(set(summaries)), 1)
        self.assertEqual(indexes, [0, 1, 2, 3, 4])

    def test_training_memory_is_not_used_as_thought_drive(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                subconscious_path=root / "subconscious.jsonl",
                thoughts_path=root / "thoughts.jsonl",
            )
            memory = MemoryStore(settings.memory_path)
            memory.add_message("user", "Nova, ontdek wat je allemaal kan")
            memory.upsert_memory(
                "nova:kan:zelftest",
                "Wat Nova nu kan: Nederlands spreken, lokaal model gebruiken en sensorium lezen",
                "codex_manual_training",
            )
            thoughts = ThoughtCore(
                settings=settings,
                memory=memory,
                subconscious=SubconsciousCore(settings=settings),
            )

            snapshots = [thoughts.tick(trigger="timer") for _ in range(5)]

        last = snapshots[-1]
        assert last is not None
        self.assertNotIn("Systeemgeheugen", last.summary)
        self.assertNotIn("Wat Nova nu kan", last.summary)
        self.assertNotIn("lokaal model gebruiken", last.summary)
        self.assertNotIn("Bewuste lijn: Nova, ontdek wat je allemaal kan", last.summary)


if __name__ == "__main__":
    unittest.main()
