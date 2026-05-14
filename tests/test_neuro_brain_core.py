from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.input_event_core import build_input_event
from Nova_ai.input_regulator_core import RegulatedInput, build_input_regulator_core
from Nova_ai.neuro_brain_core import build_neuro_brain_core


class NeuroBrainCoreTests(unittest.TestCase):
    def test_text_request_activates_language_and_response_gate(self) -> None:
        settings = Settings()
        regulator = build_input_regulator_core(settings)
        neuro = build_neuro_brain_core(settings)
        event = build_input_event(
            source="text",
            kind="typed_request",
            payload={"text": "Nova kijk mee"},
            confidence=0.96,
            salience=0.62,
            tags=("request",),
        )

        snapshot = neuro.process((regulator.process(event),))

        self.assertEqual(snapshot.mode, "focused_cognition")
        self.assertEqual(snapshot.signal_path[0], "input_receptor")
        self.assertIn("thalamus_router", snapshot.signal_path)
        self.assertEqual(len(snapshot.parallel_lanes), 9)
        self.assertIn("nerve_transport", {lane.key for lane in snapshot.parallel_lanes})
        self.assertIn("response_gate", snapshot.output_gates)
        regions = {region.key: region for region in snapshot.cortical_processing}
        self.assertGreaterEqual(regions["language_network"].activation, 0.70)

    def test_safety_input_uses_protective_reflex_mode(self) -> None:
        neuro = build_neuro_brain_core(Settings())
        event = build_input_event(
            source="body",
            kind="runtime",
            payload={},
            confidence=0.90,
            salience=0.90,
            tags=("safety", "overcurrent"),
        )
        regulated = RegulatedInput(
            event=event,
            status="routed",
            routes=("body_processor", "body_runtime", "safety", "reflex"),
            priority=0.95,
            reason="test",
            action_gate="local_safety",
        )

        snapshot = neuro.process((regulated,))

        self.assertEqual(snapshot.mode, "protective_reflex")
        self.assertIn("spinal_reflex_branch", snapshot.signal_path)
        self.assertIn("reflex_gate", snapshot.output_gates)
        lanes = {lane.key: lane for lane in snapshot.parallel_lanes}
        self.assertGreaterEqual(lanes["spinal_reflex_branch"].activation, 0.90)
        self.assertGreaterEqual(lanes["cortex_processing"].activation, 0.35)
        relay = {region.key: region for region in snapshot.sensory_relay}
        self.assertGreaterEqual(relay["brainstem_reticular_reflex"].activation, 0.90)

    def test_body_pain_like_input_uses_full_nerve_to_brain_loop(self) -> None:
        neuro = build_neuro_brain_core(Settings())
        event = build_input_event(
            source="body",
            kind="foot_pressure",
            payload={"zone": "foot", "nerve": "tibial_nerve"},
            confidence=0.88,
            salience=0.76,
            tags=("touch", "pain_like", "foot"),
        )
        regulated = RegulatedInput(
            event=event,
            status="routed",
            routes=("body_processor", "body_runtime", "sensorium", "brain"),
            priority=0.76,
            reason="test",
            action_gate="body_runtime_only",
        )

        snapshot = neuro.process((regulated,), sensorium_mode="watch")

        self.assertEqual(snapshot.mode, "embodied_cognition")
        self.assertEqual(
            snapshot.signal_path,
            (
                "input_receptor",
                "nerve_transport",
                "spinal_reflex_branch",
                "brainstem_arrival",
                "thalamus_router",
                "cortex_processing",
                "memory_value",
                "coordination",
                "output_action",
            ),
        )
        self.assertIn("body_runtime_gate", snapshot.output_gates)

    def test_neuro_snapshot_writes_state_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "neuro.json"
            neuro = build_neuro_brain_core(Settings(neuro_state_path=path))
            event = build_input_event(source="thought", kind="summary", payload={})
            regulated = RegulatedInput(
                event=event,
                status="routed",
                routes=("thought_processor", "working_memory"),
                priority=0.25,
                reason="test",
            )
            snapshot = neuro.process((regulated,))

            message = neuro.write_snapshot(snapshot)
            exists = path.exists()

        self.assertIn(str(path), message)
        self.assertTrue(exists)


if __name__ == "__main__":
    unittest.main()
