from __future__ import annotations

import unittest

from Nova_ai.input_event_core import build_input_event
from Nova_ai.perception_bus import PerceptionBus


class PerceptionBusTests(unittest.TestCase):
    def test_publish_keeps_recent_events_thread_safe_contract(self) -> None:
        bus = PerceptionBus(max_events=2)

        first = bus.publish(build_input_event(source="vision", kind="scene"))
        second = bus.publish(build_input_event(source="hearing", kind="rms"))
        third = bus.publish(build_input_event(source="text", kind="typed_request"))

        recent = bus.recent()
        snapshot = bus.snapshot()

        self.assertEqual((first, second, third), (1, 2, 3))
        self.assertEqual([item.cursor for item in recent], [2, 3])
        self.assertEqual(snapshot.cursor, 3)
        self.assertEqual(snapshot.event_count, 2)
        self.assertEqual(snapshot.source_counts["text"], 1)

    def test_since_returns_events_after_cursor(self) -> None:
        bus = PerceptionBus(max_events=8)
        bus.publish(build_input_event(source="vision", kind="scene"))
        cursor = bus.publish(build_input_event(source="hearing", kind="waiting"))
        bus.publish(build_input_event(source="speech", kind="transcript"))

        rows = bus.since(cursor)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].event.source, "speech")


if __name__ == "__main__":
    unittest.main()
