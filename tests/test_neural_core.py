from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.input_event_core import build_input_event
from Nova_ai.input_regulator_core import RegulatedInput, build_input_regulator_core
from Nova_ai.memory import MemoryItem
from Nova_ai.neural_core import build_neural_core


class NeuralCoreTests(unittest.TestCase):
    def test_text_input_creates_concepts_and_action_potentials(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(neural_state_path=Path(temp_dir) / "neural.json")
            regulator = build_input_regulator_core(settings)
            neural = build_neural_core(settings)
            event = build_input_event(
                source="text",
                kind="typed_request",
                payload={"text": "Nova leert nieuwe taal actie geheugen"},
                confidence=0.96,
                salience=0.65,
                tags=("request",),
            )

            snapshot = neural.process((regulator.process(event),))

        self.assertEqual(snapshot.mode, "plastic_learning")
        self.assertGreater(snapshot.neuron_count, 20)
        self.assertGreater(snapshot.synapse_count, 22)
        self.assertGreater(snapshot.fired_count, 0)
        self.assertIn("concept:leert", snapshot.new_neurons)
        self.assertIn("gate:basal_ganglia", snapshot.output_gates)

    def test_repeated_input_strengthens_synapse_weights(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(
                neural_state_path=Path(temp_dir) / "neural.json",
                neural_learning_rate=0.10,
            )
            regulator = build_input_regulator_core(settings)
            neural = build_neural_core(settings)
            event = build_input_event(
                source="text",
                kind="typed_request",
                payload={"text": "Nova inspecteert project code"},
                confidence=0.95,
                salience=0.70,
                tags=("project", "code"),
            )
            regulated = regulator.process(event)
            before = neural._synapses[("receptor:text", "cortex:language")].weight

            neural.process((regulated,))
            neural.process((regulated,))
            after = neural._synapses[("receptor:text", "cortex:language")].weight

        self.assertGreater(after, before)

    def test_safety_input_uses_reflex_gate(self) -> None:
        neural = build_neural_core(Settings())
        event = build_input_event(
            source="body",
            kind="runtime",
            payload={},
            confidence=0.90,
            salience=0.95,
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

        snapshot = neural.process((regulated,))

        self.assertEqual(snapshot.mode, "protective_reflex")
        self.assertIn("gate:reflex", snapshot.output_gates)

    def test_write_snapshot_persists_network_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "neural.json"
            neural = build_neural_core(Settings(neural_state_path=path))
            event = build_input_event(source="thought", kind="summary", payload={"text": "rustige gedachte"})
            regulated = RegulatedInput(
                event=event,
                status="routed",
                routes=("thought_processor", "working_memory"),
                priority=0.35,
                reason="test",
            )
            snapshot = neural.process((regulated,))

            message = neural.write_snapshot(snapshot)
            data = json.loads(path.read_text(encoding="utf-8"))

        self.assertIn(str(path), message)
        self.assertIn("last_snapshot", data)
        self.assertGreater(len(data["neurons"]), 0)
        self.assertGreater(len(data["synapses"]), 0)

    def test_training_memory_does_not_create_neural_nodes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            neural = build_neural_core(Settings(neural_state_path=Path(temp_dir) / "neural.json"))
            snapshot = neural.process(
                (),
                memories=(
                    MemoryItem(
                        "nova:night_training:can_do",
                        "Nachttraining capability-les",
                        "codex_manual_training",
                        "2026-05-07T00:00:00+00:00",
                    ),
                ),
            )

        keys = {item.key for item in snapshot.active_neurons} | set(snapshot.new_neurons)

        self.assertFalse(any("night_training" in key for key in keys))
        self.assertFalse(any("nachttraining" in key for key in keys))

    def test_numeric_runtime_values_do_not_create_concepts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(neural_state_path=Path(temp_dir) / "neural.json")
            regulator = build_input_regulator_core(settings)
            neural = build_neural_core(settings)
            event = build_input_event(
                source="thought",
                kind="summary",
                payload={"text": "mic rms 0.00000 fired 375 spraak actief"},
                confidence=0.80,
                salience=0.35,
                tags=("thought",),
            )

            snapshot = neural.process((regulator.process(event),))

        keys = set(snapshot.new_neurons)

        self.assertNotIn("concept:00000", keys)
        self.assertNotIn("concept:375", keys)
        self.assertIn("concept:spraak", keys)

    def test_purge_runtime_artifacts_writes_sanitized_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "neural.json"
            path.write_text(
                json.dumps(
                    {
                        "neurons": [
                            {
                                "key": "concept:00000",
                                "label": "00000",
                                "kind": "concept",
                                "activation": 1.0,
                                "threshold": 0.44,
                                "tags": ["token"],
                                "created_at": "2026-05-07T00:00:00+00:00",
                                "updated_at": "2026-05-07T00:00:00+00:00",
                            },
                            {
                                "key": "concept:spraak",
                                "label": "spraak",
                                "kind": "concept",
                                "activation": 0.4,
                                "threshold": 0.44,
                                "tags": ["token"],
                                "created_at": "2026-05-07T00:00:00+00:00",
                                "updated_at": "2026-05-07T00:00:00+00:00",
                            },
                        ],
                        "synapses": [],
                    }
                ),
                encoding="utf-8",
            )
            neural = build_neural_core(Settings(neural_state_path=path))

            removed = neural.purge_training_artifacts()
            data = json.loads(path.read_text(encoding="utf-8"))

        self.assertIsInstance(removed, int)
        self.assertGreaterEqual(removed, 0)
        self.assertNotIn("concept:00000", {row["key"] for row in data["neurons"]})
        self.assertIn("concept:spraak", {row["key"] for row in data["neurons"]})


if __name__ == "__main__":
    unittest.main()
