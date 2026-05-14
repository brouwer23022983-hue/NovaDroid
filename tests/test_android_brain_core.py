from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.android_brain_core import ANDROID_BRAIN_REGIONS, AndroidBrainCore
from Nova_ai.body_runtime_core import BodyRuntimeCore
from Nova_ai.config import Settings
from Nova_ai.module_core import NovaModuleCore
from Nova_ai.reflex_core import ReflexCore
from Nova_ai.sensorium_core import SensoryModalityState, SensoriumSnapshot


class AndroidBrainCoreTests(unittest.TestCase):
    def test_architecture_contains_core_brain_analogues(self) -> None:
        keys = {region.key for region in ANDROID_BRAIN_REGIONS}

        for key in {"brainstem", "thalamus", "basal_ganglia", "cerebellum", "prefrontal_cortex", "hippocampus"}:
            self.assertIn(key, keys)

    def test_architecture_includes_supplied_anatomy_map(self) -> None:
        core = AndroidBrainCore(settings=Settings())

        text = core.architecture_text()

        self.assertIn("Cerebral cortex", text)
        self.assertIn("Spinal Cord", text)
        self.assertIn("nerve_paths=12", text)

    def test_project_reasoning_activates_prefrontal_and_workspace(self) -> None:
        settings = Settings()
        core = AndroidBrainCore(settings=settings)
        modules = NovaModuleCore()
        module_snapshot = modules.update("kijk de core code na en boots het brein na")

        snapshot = core.evaluate(
            user_text="kijk de core code na en boots het brein na",
            module_snapshot=module_snapshot,
        )

        states = {region.key: region for region in snapshot.regions}
        self.assertEqual(snapshot.action_gate, "cognitive_only")
        self.assertIn("prefrontal_cortex", snapshot.attention_focus)
        self.assertGreaterEqual(states["cortical_workspace"].activation, 0.64)

    def test_safe_stop_blocks_action_gate(self) -> None:
        settings = Settings()
        body = BodyRuntimeCore(settings=settings)
        reflex = ReflexCore(settings=settings)
        core = AndroidBrainCore(settings=settings)
        body_snapshot = body.fault_demo_snapshot()
        reflex_output = reflex.evaluate(body_snapshot)

        snapshot = core.evaluate(
            body_snapshot=body_snapshot,
            reflex_output=reflex_output,
        )

        states = {region.key: region for region in snapshot.regions}
        self.assertEqual(snapshot.mode, "safe_stop")
        self.assertEqual(snapshot.action_gate, "blocked")
        self.assertEqual(states["brainstem"].runtime_status, "critical")
        self.assertGreaterEqual(snapshot.inhibition, 0.90)

    def test_hardware_text_with_nominal_body_uses_supervised_motion_gate(self) -> None:
        settings = Settings()
        body = BodyRuntimeCore(settings=settings)
        reflex = ReflexCore(settings=settings)
        modules = NovaModuleCore()
        core = AndroidBrainCore(settings=settings)
        body_snapshot = body.demo_snapshot()
        reflex_output = reflex.evaluate(body_snapshot)
        module_snapshot = modules.update("test de hardware motor sensor laag")

        snapshot = core.evaluate(
            user_text="test de hardware motor sensor laag",
            module_snapshot=module_snapshot,
            body_snapshot=body_snapshot,
            reflex_output=reflex_output,
        )

        self.assertEqual(snapshot.action_gate, "supervised_motion")
        self.assertIn("basal_ganglia", snapshot.attention_focus)

    def test_sensorium_vision_and_hearing_boost_thalamus(self) -> None:
        core = AndroidBrainCore(settings=Settings())
        sensorium = SensoriumSnapshot(
            created_at="now",
            mode="nominal",
            attention_focus=("vision", "hearing"),
            modalities=(
                SensoryModalityState("vision", "available", "vision ok", 0.8, ("objects",)),
                SensoryModalityState("hearing", "configured", "hearing ok", 0.7, ("transcript",)),
            ),
            memory_packet=("vision: vision ok", "hearing: hearing ok"),
        )

        snapshot = core.evaluate(sensorium_snapshot=sensorium)
        states = {region.key: region for region in snapshot.regions}

        self.assertGreaterEqual(states["thalamus"].activation, 0.58)
        self.assertIn("Sensorium mode=nominal", snapshot.context_text())

    def test_sensorium_touch_proximity_and_chemistry_boost_android_brain(self) -> None:
        core = AndroidBrainCore(settings=Settings())
        sensorium = SensoriumSnapshot(
            created_at="now",
            mode="watch",
            attention_focus=("proximity", "touch", "chemical"),
            modalities=(
                SensoryModalityState("touch", "detected", "touch ok", 0.8, ("pressure",)),
                SensoryModalityState("proximity", "near", "near ok", 0.7, ("distance",)),
                SensoryModalityState("thermoception", "warm", "warm ok", 0.7, ("temp",)),
                SensoryModalityState("chemical", "watch", "air watch", 0.6, ("voc",)),
                SensoryModalityState("interoception", "watch", "body watch", 0.7, ("battery",)),
            ),
            memory_packet=("touch: touch ok", "chemical: air watch"),
        )

        snapshot = core.evaluate(sensorium_snapshot=sensorium)
        states = {region.key: region for region in snapshot.regions}

        self.assertEqual(snapshot.mode, "watch")
        self.assertGreaterEqual(states["brainstem"].activation, 0.70)
        self.assertGreaterEqual(states["hypothalamus"].activation, 0.70)
        self.assertGreaterEqual(states["thalamus"].activation, 0.66)

    def test_english_robot_movement_words_trigger_supervised_motion(self) -> None:
        settings = Settings()
        body = BodyRuntimeCore(settings=settings)
        reflex = ReflexCore(settings=settings)
        core = AndroidBrainCore(settings=settings)
        body_snapshot = body.demo_snapshot()

        snapshot = core.evaluate(
            user_text="connect vision hearing movement robot",
            body_snapshot=body_snapshot,
            reflex_output=reflex.evaluate(body_snapshot),
        )

        self.assertEqual(snapshot.action_gate, "supervised_motion")

    def test_write_snapshot_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "android_brain.json"
            core = AndroidBrainCore(settings=Settings(android_brain_state_path=path))

            message = core.write_snapshot(core.evaluate(user_text="praat met mij"))

            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn(str(path), message)
            self.assertIn("regions", data)
            self.assertIn("action_gate", data)


if __name__ == "__main__":
    unittest.main()
