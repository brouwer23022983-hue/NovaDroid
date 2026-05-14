from __future__ import annotations

import unittest
from types import SimpleNamespace

from Nova_ai.awareness_pulse_core import build_awareness_pulse


class AwarenessPulseCoreTests(unittest.TestCase):
    def test_pulse_wakes_reasoning_for_speech_and_visible_person(self) -> None:
        sensorium = SimpleNamespace(
            mode="nominal",
            modalities=(
                SimpleNamespace(key="vision", status="available", summary="face_1 person_candidate zichtbaar"),
                SimpleNamespace(key="hearing", status="active", summary="speech_like dichtbij"),
                SimpleNamespace(key="body", status="nominal", summary="veilig"),
            ),
            context_text=lambda: "vision available face_1 hearing speech_like body nominal",
        )
        workspace = SimpleNamespace(
            mode="user_focus",
            context_text=lambda: "speech/transcript geselecteerd",
        )

        pulse = build_awareness_pulse(
            sensorium_snapshot=sensorium,
            workspace_snapshot=workspace,
            direct_feed_text="voice/transcript: Abel stelt een vraag",
        )

        self.assertTrue(pulse.should_wake_llm)
        self.assertEqual(pulse.reasoning_mode, "respond")
        self.assertIn("speech", pulse.changes_since_last_pulse)
        self.assertIn("vision_active", pulse.changes_since_last_pulse)

    def test_quiet_pulse_stays_observe_mode(self) -> None:
        sensorium = SimpleNamespace(
            mode="nominal",
            modalities=(
                SimpleNamespace(key="vision", status="available", summary="stabiel beeld"),
                SimpleNamespace(key="hearing", status="configured", summary="stilte"),
                SimpleNamespace(key="body", status="nominal", summary="veilig"),
            ),
            context_text=lambda: "sensorium nominal",
        )

        pulse = build_awareness_pulse(
            sensorium_snapshot=sensorium,
            workspace_snapshot=None,
            direct_feed_text="Geen directe live feed-events.",
        )

        self.assertFalse(pulse.should_wake_llm)
        self.assertEqual(pulse.reasoning_mode, "observe")


if __name__ == "__main__":
    unittest.main()
