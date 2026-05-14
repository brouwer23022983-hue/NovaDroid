from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.project_context import (
    build_project_context,
    build_project_overview,
    is_broad_project_request,
    list_safe_project_files,
    read_requested_project_file_excerpt,
    read_safe_project_file,
    selected_project_files,
    should_include_project_context,
)


class ProjectContextTests(unittest.TestCase):
    def test_only_triggers_for_project_questions(self) -> None:
        self.assertFalse(should_include_project_context("hoe gaat het"))
        self.assertTrue(should_include_project_context("kan je je lokale code inzien"))
        self.assertTrue(should_include_project_context("noba api ziet geen code"))
        self.assertTrue(should_include_project_context("kijk je d code na en vertel me wat je ziet"))
        self.assertTrue(should_include_project_context("probeer eens een upgrade uit te voeren"))
        self.assertTrue(is_broad_project_request("kijk je hele project even na, elk bestand"))
        self.assertTrue(is_broad_project_request("bekijk al je code en zoek verbeteringen"))
        self.assertTrue(is_broad_project_request("kijk kort naar je eigen projectstatus"))

    def test_context_includes_safe_code_and_excludes_env(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            (package / "brain.py").write_text("class NovaBrain: pass\n", encoding="utf-8")
            (root / ".env").write_text("OPENAI_API_KEY=secret\n", encoding="utf-8")
            settings = Settings(system_root_path=root)

            context = build_project_context(settings, "kan je je lokale code inzien")

            self.assertIn("Nova_ai/brain.py", context)
            self.assertIn("class NovaBrain", context)
            self.assertNotIn("OPENAI_API_KEY", context)
            self.assertNotIn("secret", context)

    def test_voice_question_selects_voice_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            (package / "brain.py").write_text("def brain_marker():\n    return 'brain'\n", encoding="utf-8")
            (package / "voice_app.py").write_text("class NovaVoiceApp:\n    pass\n", encoding="utf-8")
            (package / "voice_core.py").write_text("class VoiceCore:\n    pass\n", encoding="utf-8")
            (package / "speech_input_core.py").write_text("def listen_once():\n    return 'spraak'\n", encoding="utf-8")
            settings = Settings(system_root_path=root)

            context = build_project_context(settings, "lees je code voor de voice app")

            self.assertIn("Nova_ai/voice_app.py", context)
            self.assertIn("Nova_ai/voice_core.py", context)
            self.assertIn("Nova_ai/speech_input_core.py", context)
            self.assertIn("Actuele code-inspectie:", context)
            self.assertIn("classes=NovaVoiceApp", context)
            self.assertIn("functies=listen_once", context)
            self.assertEqual(
                selected_project_files(settings, "lees je code voor de voice app")[:3],
                [
                    "Nova_ai/voice_app.py",
                    "Nova_ai/voice_core.py",
                    "Nova_ai/speech_input_core.py",
                ],
            )
            self.assertLess(
                context.index("--- Nova_ai/voice_app.py ---"),
                context.index("Projectbestanden:"),
            )

    def test_system_access_phrasing_triggers_project_context(self) -> None:
        self.assertTrue(
            should_include_project_context(
                "ik heb jou de mogelijkheid gegeven om jou systeem in te zien"
            )
        )

    def test_broad_project_request_indexes_and_marks_all_safe_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            (package / "brain.py").write_text("class NovaBrain: pass\n", encoding="utf-8")
            (package / "voice_app.py").write_text("class NovaVoiceApp: pass\n", encoding="utf-8")
            (root / "README.md").write_text("# readme\n", encoding="utf-8")
            (root / ".env").write_text("SECRET=nee\n", encoding="utf-8")
            settings = Settings(system_root_path=root)

            context = build_project_context(settings, "kijk je hele project na, elk bestand")
            files = selected_project_files(settings, "bekijk al je code en zoek verbeteringen")

            self.assertIn("Projectbrede index:", context)
            self.assertIn("Alle 3 veilige projectbestanden", context)
            self.assertEqual(files, ["Nova_ai/brain.py", "Nova_ai/voice_app.py", "README.md"])
            self.assertNotIn(".env", files)

    def test_project_status_is_broad_but_can_stay_compact(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            for index in range(12):
                (package / f"module_{index}.py").write_text(
                    ("def marker():\n    return 'x'\n" * 80),
                    encoding="utf-8",
                )
            settings = Settings(system_root_path=root)

            files = selected_project_files(settings, "kijk kort naar je eigen projectstatus", broad=True)
            context = build_project_context(
                settings,
                "kijk kort naar je eigen projectstatus",
                broad=True,
                include_file_contents=False,
                max_context_chars=2_500,
                max_index_files=5,
            )

            self.assertEqual(len(files), 12)
            self.assertIn("Projectbrede index:", context)
            self.assertIn("extra veilige projectbestanden", context)
            self.assertNotIn("--- Nova_ai/module_0.py ---", context)
            self.assertLessEqual(len(context), 2_540)

    def test_safe_project_file_list_and_read_exclude_env(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "README.md").write_text("nova readme\n", encoding="utf-8")
            (root / ".env").write_text("SECRET=nee\n", encoding="utf-8")
            settings = Settings(system_root_path=root)

            files = list_safe_project_files(settings)

            self.assertEqual(files, ["README.md"])
            self.assertEqual(read_safe_project_file(settings, "README.md"), "nova readme\n")
            self.assertIn("niet veilig", read_safe_project_file(settings, ".env"))

    def test_exact_file_excerpt_reads_real_lines(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            (package / "sleep_core.py").write_text(
                "\n".join(
                    [
                        "from __future__ import annotations",
                        "",
                        "import json",
                        "import re",
                        "import threading",
                        "from dataclasses import asdict, dataclass",
                        "from datetime import datetime, timezone",
                        "from pathlib import Path",
                        "",
                        "from .config import Settings",
                        "from .memory import MemoryStore",
                    ]
                ),
                encoding="utf-8",
            )
            settings = Settings(system_root_path=root)

            excerpt = read_requested_project_file_excerpt(
                settings,
                "vertel mij wat staat er in sleep_core.py, noem de eerste 10 regels",
            )

            self.assertIsNotNone(excerpt)
            assert excerpt is not None
            self.assertEqual(excerpt.rel_path, "Nova_ai/sleep_core.py")
            self.assertEqual(excerpt.line_count, 10)
            self.assertIn("from __future__ import annotations", excerpt.text)
            self.assertIn("from .config import Settings", excerpt.text)
            self.assertNotIn("MemoryStore", excerpt.text)

    def test_project_overview_is_always_safe_and_mentions_write_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "README.md").write_text("nova readme\n", encoding="utf-8")
            (root / ".env").write_text("SECRET=nee\n", encoding="utf-8")
            settings = Settings(system_root_path=root, system_project_write=True)

            overview = build_project_overview(settings)

            self.assertIn("Project-write: aan", overview)
            self.assertIn("README.md", overview)
            self.assertNotIn("SECRET", overview)
            self.assertNotIn("- .env", overview)

    def test_training_launchers_are_not_part_of_nova_project_context(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "README.md").write_text("nova readme\n", encoding="utf-8")
            (root / "Start-NovaFullTraining.ps1").write_text("training\n", encoding="utf-8")
            (root / "requirements-training.txt").write_text("torch\n", encoding="utf-8")
            training = root / "training"
            training.mkdir()
            (training / "night_memory_training.py").write_text("pass\n", encoding="utf-8")
            settings = Settings(system_root_path=root)

            files = list_safe_project_files(settings)
            overview = build_project_overview(settings)

            self.assertEqual(files, ["README.md"])
            self.assertIn("README.md", overview)
            self.assertNotIn("Start-NovaFullTraining.ps1", overview)
            self.assertNotIn("requirements-training.txt", overview)
            self.assertNotIn("night_memory_training.py", overview)


if __name__ == "__main__":
    unittest.main()
