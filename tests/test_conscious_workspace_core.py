from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.conscious_workspace_core import ConsciousWorkspaceCore
from Nova_ai.input_event_core import build_input_event
from Nova_ai.perception_bus import PerceptionBus


class ConsciousWorkspaceCoreTests(unittest.TestCase):
    def test_tick_filters_salient_events_into_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                conscious_workspace_state_path=root / "workspace.json",
                conscious_workspace_salience_threshold=0.25,
            )
            bus = PerceptionBus(max_events=16)
            bus.publish(
                build_input_event(
                    source="vision",
                    kind="low_change",
                    payload={"summary": "stabiel beeld"},
                    confidence=0.50,
                    salience=0.02,
                    tags=("vision",),
                )
            )
            bus.publish(
                build_input_event(
                    source="speech",
                    kind="wake_request",
                    payload={"text": "Nova, luister even"},
                    confidence=0.88,
                    salience=0.70,
                    tags=("request", "speech"),
                )
            )
            core = ConsciousWorkspaceCore(settings=settings, bus=bus)

            snapshot = core.tick(trigger="test")

            self.assertIsNotNone(snapshot)
            assert snapshot is not None
            self.assertEqual(snapshot.mode, "user_focus")
            self.assertEqual(snapshot.focus_items[0].source, "speech")
            self.assertGreater(snapshot.inhibited_count, 0)
            self.assertTrue(settings.conscious_workspace_state_path.exists())
            data = json.loads(settings.conscious_workspace_state_path.read_text(encoding="utf-8"))
            self.assertEqual(data["mode"], "user_focus")

    def test_loop_starts_and_stops(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                conscious_workspace_state_path=root / "workspace.json",
                conscious_workspace_tick_seconds=0.05,
            )
            bus = PerceptionBus(max_events=16)
            core = ConsciousWorkspaceCore(settings=settings, bus=bus)

            self.assertTrue(core.start())
            time.sleep(0.12)
            self.assertTrue(core.is_running())
            core.stop()

            self.assertFalse(core.is_running())
            self.assertTrue(settings.conscious_workspace_state_path.exists())


if __name__ == "__main__":
    unittest.main()
