from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.live_stream_core import LiveStreamBus, build_live_stream_bus


class LiveStreamCoreTests(unittest.TestCase):
    def test_bus_records_signal_and_context(self) -> None:
        bus = LiveStreamBus(max_signals=4, max_intents=4)

        signal = bus.publish_signal(
            source="vision",
            kind="observe",
            payload={"object": "person_candidate"},
            priority=0.7,
            tags=("vision", "live"),
        )

        snapshot = bus.snapshot()
        self.assertEqual(snapshot.signal_count, 1)
        self.assertEqual(snapshot.recent_signals[0].id, signal.id)
        self.assertIn("vision.observe", snapshot.context_text())
        self.assertIn("vision", snapshot.active_focus)

    def test_motion_intent_is_blocked_without_motion_gate(self) -> None:
        bus = LiveStreamBus()

        intent = bus.publish_intent(
            target="body",
            action="pose_intent",
            payload={"pose": "lean_forward"},
            priority=0.8,
            requires_gate=True,
            gate="cognitive_only",
        )

        self.assertEqual(intent.status, "blocked")
        self.assertIn("motion-gate", intent.reason)

    def test_motion_intent_is_accepted_with_motion_gate(self) -> None:
        bus = LiveStreamBus()

        intent = bus.publish_intent(
            target="movement",
            action="pose_intent",
            payload={"pose": "head_yaw_left"},
            priority=0.8,
            requires_gate=True,
            gate="supervised_motion",
        )

        self.assertEqual(intent.status, "accepted")

    def test_safety_stop_is_always_accepted(self) -> None:
        bus = LiveStreamBus()

        intent = bus.publish_intent(
            target="safety",
            action="stop",
            priority=1.0,
            gate="blocked",
        )

        self.assertEqual(intent.status, "accepted")

    def test_write_state_uses_settings_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "live_stream.json"
            bus = build_live_stream_bus(Settings(live_stream_state_path=path))
            bus.publish_signal(source="sensorium", kind="snapshot", payload={"mode": "nominal"})

            message = bus.write_state()

            self.assertIn(str(path), message)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["mode"], "active")
            self.assertEqual(data["signal_count"], 1)


if __name__ == "__main__":
    unittest.main()
