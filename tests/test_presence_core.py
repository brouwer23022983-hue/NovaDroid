from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from Nova_ai.android_brain_core import AndroidBrainCore
from Nova_ai.config import Settings
from Nova_ai.memory import MemoryStore
from Nova_ai.neural_core import build_neural_core
from Nova_ai.presence_core import PresenceCore
from Nova_ai.sensorium_core import build_sensorium_core
from Nova_ai.subconscious_core import SubconsciousCore
from Nova_ai.thought_core import ThoughtCore


class PresenceCoreTests(unittest.TestCase):
    def make_presence(self, root: Path, **overrides: object) -> PresenceCore:
        settings = Settings(
            memory_path=root / "memory.sqlite3",
            thoughts_path=root / "thoughts.jsonl",
            presence_path=root / "presence.jsonl",
            presence_tick_seconds=2,
            **overrides,
        )
        memory = MemoryStore(settings.memory_path)
        thoughts = ThoughtCore(
            settings=settings,
            memory=memory,
            subconscious=SubconsciousCore(settings=settings),
        )
        return PresenceCore(
            settings=settings,
            sensorium=build_sensorium_core(settings),
            android_brain=AndroidBrainCore(settings=settings),
            thoughts=thoughts,
        )

    def test_tick_writes_presence_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            presence = self.make_presence(root)

            snapshot = presence.tick(trigger="test")

            self.assertIsNotNone(snapshot)
            self.assertTrue(presence.settings.presence_path.exists())
            self.assertIn("Presence mode=", presence.context_text())
            self.assertIn(snapshot.wait_state, {"input_echo", "active_wait"})
            self.assertIn("wachten op input", snapshot.suggested_actions)

    def test_notify_input_resets_active_wait_timer(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            presence = self.make_presence(root)

            presence.notify_input("Nova, luister even")
            snapshot = presence.tick(trigger="input")

            self.assertEqual(snapshot.wait_state, "input_echo")
            self.assertLess(snapshot.seconds_since_input, snapshot.input_timer_seconds)
            self.assertIn("Input ontvangen", snapshot.inner_line)

    def test_wait_timer_switches_to_active_wait(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            presence = self.make_presence(root, presence_input_wait_seconds=0.01)
            time.sleep(0.03)

            snapshot = presence.tick(trigger="timer")

            self.assertIn(snapshot.wait_state, {"active_wait", "deep_wait"})
            self.assertTrue(
                "Brein actief" in snapshot.inner_line
                or "wachtstand" in snapshot.inner_line
            )

    def test_disabled_presence_does_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            presence = self.make_presence(root, presence_enabled=False)

            self.assertIsNone(presence.tick(trigger="test"))
            self.assertFalse(presence.settings.presence_path.exists())

    def test_presence_loop_starts_and_stops(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            presence = self.make_presence(root)

            self.assertTrue(presence.start())
            time.sleep(0.1)
            self.assertTrue(presence.is_running())
            presence.stop()
            self.assertFalse(presence.is_running())

    def test_tick_pulses_neural_core(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                thoughts_path=root / "thoughts.jsonl",
                presence_path=root / "presence.jsonl",
                neural_state_path=root / "neural.json",
            )
            memory = MemoryStore(settings.memory_path)
            neural = build_neural_core(settings)
            neural_snapshots = []
            thoughts = ThoughtCore(
                settings=settings,
                memory=memory,
                subconscious=SubconsciousCore(settings=settings),
                neural_core=neural,
                neural_activity_callback=lambda snapshot: neural_snapshots.append(snapshot),
            )
            presence = PresenceCore(
                settings=settings,
                sensorium=build_sensorium_core(settings),
                android_brain=AndroidBrainCore(settings=settings),
                thoughts=thoughts,
                neural_core=neural,
                neural_activity_callback=lambda snapshot: neural_snapshots.append(snapshot),
            )

            snapshot = presence.tick(trigger="timer")

            self.assertIsNotNone(snapshot)
            self.assertTrue(settings.neural_state_path.exists())
            self.assertEqual(len(neural_snapshots), 1)
            self.assertGreater(neural_snapshots[0].fired_count, 0)


if __name__ == "__main__":
    unittest.main()
