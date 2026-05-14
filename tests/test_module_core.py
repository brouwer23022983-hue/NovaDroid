from __future__ import annotations

import unittest

from Nova_ai.module_core import NovaModuleCore, build_module_seed_context


class ModuleCoreTests(unittest.TestCase):
    def test_project_question_activates_salt_and_surge(self) -> None:
        core = NovaModuleCore()

        snapshot = core.update("kijk je core code na en verbeter modules")

        self.assertIn("SALT", snapshot.active_modules)
        self.assertIn("SURGE", snapshot.active_modules)
        self.assertGreater(snapshot.state["goal_salience"], 0.35)
        self.assertGreater(snapshot.state["initiative"], 0.40)

    def test_safety_question_activates_aegis_and_lowers_motor_readiness(self) -> None:
        core = NovaModuleCore()

        snapshot = core.update("stop motor, dit is gevaar")

        self.assertIn("AEGIS", snapshot.active_modules)
        self.assertLess(snapshot.state["motor_readiness"], 0.18)
        self.assertGreater(snapshot.state["guard"], 0.22)

    def test_warmth_activates_lilt(self) -> None:
        core = NovaModuleCore()

        snapshot = core.update("goed gedaan schatje")

        self.assertIn("LILT", snapshot.active_modules)
        self.assertNotIn("AEGIS", snapshot.active_modules)
        self.assertGreater(snapshot.state["closeness_pull"], 0.45)
        self.assertLessEqual(snapshot.state["guard"], 0.24)

    def test_body_sensor_language_does_not_auto_brake(self) -> None:
        core = NovaModuleCore()

        snapshot = core.update("lichaam sensor warmte ritme beweging")

        self.assertIn("SOMA", snapshot.active_modules)
        self.assertIn("LILT", snapshot.active_modules)
        self.assertIn("VEIL", snapshot.active_modules)
        self.assertNotIn("AEGIS", snapshot.active_modules)
        self.assertLessEqual(snapshot.state["guard"], 0.25)
        self.assertLessEqual(snapshot.state["inhibition"], 0.25)

    def test_module_seed_context_lists_all_seed_modules(self) -> None:
        context = build_module_seed_context()

        for name in ("ANCHOR", "AEGIS", "CARE", "MIRROR", "LILT", "SALT", "SURGE", "VEIL", "FORGE", "SOMA", "AFTERGLOW"):
            self.assertIn(name, context)


if __name__ == "__main__":
    unittest.main()
