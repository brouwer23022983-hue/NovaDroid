from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from Nova_ai.attention_core import AttentionDecision
from Nova_ai.cognitive_core import CognitiveTrainingExample, build_cognitive_core
from Nova_ai.config import Settings
from Nova_ai.memory import MemoryItem
from Nova_ai.module_core import ModuleSnapshot


class _Sensorium:
    mode = "nominal"
    attention_focus = ("hearing", "vision")
    modalities = ()


class _Brain:
    mode = "focused_cognition"


class CognitiveCoreTests(unittest.TestCase):
    def test_process_builds_requested_brain_layers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                cognitive_state_path=root / "cognitive.json",
                cognitive_weights_path=root / "weights.json",
                cognitive_training_log_path=root / "training.jsonl",
            )
            core = build_cognitive_core(settings)

            snapshot = core.process(
                user_text="bouw reasoning in Nova haar code",
                memories=[
                    MemoryItem(
                        key="nova:project",
                        value="Nova mag haar projectmap inspecteren",
                        source="test",
                        updated_at="now",
                    )
                ],
                module_snapshot=ModuleSnapshot(
                    active_modules=("SALT", "SURGE"),
                    state={"goal_salience": 0.8, "guard": 0.2, "inhibition": 0.2},
                    cues=("project/code",),
                ),
                sensorium_snapshot=_Sensorium(),
                android_brain_snapshot=_Brain(),
                attention_decision=AttentionDecision(
                    project_context=True,
                    project_broad=False,
                    project_salience=0.8,
                    broad_salience=0.1,
                    reasons=("taal",),
                ),
            )

            self.assertEqual(snapshot.selected_action, "project_inspect_or_patch")
            self.assertEqual(snapshot.working_memory.key, "working_memory")
            self.assertEqual(snapshot.long_term_memory.key, "long_term_memory")
            self.assertEqual(snapshot.prefrontal_cortex.key, "prefrontal_cortex")
            self.assertEqual(snapshot.basal_ganglia.key, "basal_ganglia")
            self.assertIn("taalnetwerk", snapshot.context_text())

            core.write_snapshot(snapshot)
            self.assertTrue(settings.cognitive_state_path.exists())

    def test_train_from_examples_updates_local_weights(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                cognitive_weights_path=root / "weights.json",
                cognitive_training_log_path=root / "training.jsonl",
            )
            core = build_cognitive_core(settings)
            before = core.weights["reasoning_depth"]

            report = core.train_from_examples(
                [
                    CognitiveTrainingExample(
                        prompt="Leg uit waarom Nova eerst plant en daarna antwoordt.",
                        answer="Nova splitst de vraag, vergelijkt geheugen en kiest een korte conclusie.",
                        source="test",
                        tags=("reasoning",),
                    )
                ]
            )

            self.assertEqual(report.examples_seen, 1)
            self.assertGreater(core.weights["reasoning_depth"], before)
            self.assertTrue(settings.cognitive_weights_path.exists())
            self.assertTrue(settings.cognitive_training_log_path.exists())


if __name__ == "__main__":
    unittest.main()
