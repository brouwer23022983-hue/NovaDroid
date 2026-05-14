from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.llm_introspection_core import build_llm_introspection_core


class LLMIntrospectionCoreTests(unittest.TestCase):
    def test_local_server_profile_describes_black_box_contract(self) -> None:
        core = build_llm_introspection_core(
            Settings(
                provider="local_server",
                local_prompt_format="chatml",
                local_context_tokens=2048,
                max_output_tokens=96,
            )
        )

        profile = core.profile()

        self.assertEqual(profile.provider, "local_server")
        self.assertEqual(profile.prompt_format, "chatml")
        self.assertFalse(profile.hidden_reasoning_access)
        self.assertIn("ConsciousWorkspace", core.context_text())

    def test_openai_profile_uses_openai_model_name(self) -> None:
        core = build_llm_introspection_core(Settings(provider="openai", openai_model="gpt-5.2"))

        profile = core.profile()

        self.assertEqual(profile.model, "gpt-5.2")
        self.assertEqual(profile.prompt_format, "responses-api")

    def test_behavior_report_detects_cognition_leaks_and_memory_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "llm_cognition.jsonl"
            rows = [
                {
                    "duration_seconds": 12.0,
                    "text": "focus=vision\nlearning=Abel zit op een stoel\naction_hint=wait",
                },
                {
                    "duration_seconds": 30.0,
                    "text": "Here's a thinking process:\n1. Analyze user input",
                },
            ]
            path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                encoding="utf-8",
            )
            core = build_llm_introspection_core(
                Settings(provider="local_server", llm_cognition_path=path)
            )

            report = core.behavior_report()

            self.assertEqual(report.entries, 2)
            self.assertEqual(report.chain_of_thought_leaks, 1)
            self.assertEqual(report.memory_candidates, 1)
            self.assertIn("chain-of-thought", report.context_text())


if __name__ == "__main__":
    unittest.main()
