from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from Nova_ai.system_core import SystemCore


class SystemCoreTests(unittest.TestCase):
    def make_core(self) -> tuple[SystemCore, Path]:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name)
        return SystemCore(root_path=root, notes_path="data/notes.log"), root

    def test_lists_root(self) -> None:
        core, root = self.make_core()
        (root / "hello.txt").write_text("hoi", encoding="utf-8")

        result = core.handle_console_command("ls")

        self.assertTrue(result.ok)
        self.assertIn("hello.txt", result.message)

    def test_reads_text_file(self) -> None:
        core, root = self.make_core()
        (root / "hello.txt").write_text("hoi", encoding="utf-8")

        result = core.handle_console_command("read hello.txt")

        self.assertTrue(result.ok)
        self.assertEqual(result.message, "hoi")

    def test_context_text_is_read_only_llm_context(self) -> None:
        core, root = self.make_core()
        (root / "hello.txt").write_text("hoi", encoding="utf-8")

        context = core.context_text()

        self.assertIn("SystemCore read-context", context)
        self.assertIn("project_write=off", context)
        self.assertIn("allowed_tools=status,pwd,ls,read,note,validate", context)
        self.assertIn("file:hello.txt", context)
        self.assertNotIn("write-tested", context)

    def test_blocks_outside_root(self) -> None:
        core, _ = self.make_core()

        result = core.handle_console_command("read ../secret.txt")

        self.assertFalse(result.ok)

    def test_writes_note_inside_root(self) -> None:
        core, root = self.make_core()

        result = core.handle_console_command("note testregel")

        self.assertTrue(result.ok)
        self.assertIn("testregel", (root / "data" / "notes.log").read_text(encoding="utf-8"))

    def test_write_requires_project_write(self) -> None:
        core, _ = self.make_core()

        result = core.handle_console_command("write live.txt -- test")

        self.assertFalse(result.ok)

    def test_project_write_and_backup(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            target = root / "live.txt"
            target.write_text("oud", encoding="utf-8")
            core = SystemCore(
                root_path=root,
                notes_path="data/notes.log",
                project_write=True,
                audit_path="data/audit.log",
            )

            result = core.handle_console_command("write live.txt -- nieuw")

            self.assertTrue(result.ok)
            self.assertEqual(target.read_text(encoding="utf-8"), "nieuw")
            self.assertTrue((root / "data" / "audit.log").exists())
            self.assertTrue(list((root / "data" / "backups").iterdir()))

    def test_project_write_blocks_protected_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            core = SystemCore(
                root_path=root,
                notes_path="data/notes.log",
                project_write=True,
            )

            env_result = core.handle_console_command("write .env -- SECRET=nee")
            data_result = core.handle_console_command("write data/raw.txt -- nee")
            binary_result = core.handle_console_command("write model.bin -- nee")

            self.assertFalse(env_result.ok)
            self.assertFalse(data_result.ok)
            self.assertFalse(binary_result.ok)
            self.assertFalse((root / ".env").exists())
            self.assertFalse((root / "data" / "raw.txt").exists())
            self.assertFalse((root / "model.bin").exists())

    def test_project_write_still_blocks_outside_root(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            core = SystemCore(
                root_path=root,
                notes_path="data/notes.log",
                project_write=True,
            )

            result = core.handle_console_command("write ../outside.txt -- nee")

            self.assertFalse(result.ok)
            self.assertFalse((root.parent / "outside.txt").exists())

    def test_project_write_can_make_directory(self) -> None:
        core, root = self.make_core()
        core.project_write = True

        result = core.handle_console_command("mkdir modules/live")

        self.assertTrue(result.ok)
        self.assertTrue((root / "modules" / "live").is_dir())

    def test_append_adds_line_break_when_file_has_no_trailing_newline(self) -> None:
        core, root = self.make_core()
        core.project_write = True
        target = root / "live.txt"
        target.write_text("eerste", encoding="utf-8")

        result = core.handle_console_command("append live.txt -- tweede")

        self.assertTrue(result.ok)
        self.assertEqual(target.read_text(encoding="utf-8"), "eerste\ntweede\n")

    def test_write_tested_runs_validation_before_keep(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            target = root / "live.py"
            target.write_text("print('old')\n", encoding="utf-8")
            check = root / "check.py"
            check.write_text(
                "from pathlib import Path\n"
                "assert Path('live.py').read_text(encoding='utf-8') == \"print('new')\"\n",
                encoding="utf-8",
            )
            core = SystemCore(
                root_path=root,
                notes_path="data/notes.log",
                project_write=True,
                test_command=f'"{sys.executable}" check.py',
            )

            result = core.handle_console_command("write-tested live.py -- print('new')\n")

            self.assertTrue(result.ok)
            self.assertIn("build/test groen", result.message)
            self.assertEqual(target.read_text(encoding="utf-8"), "print('new')")

    def test_write_tested_rolls_back_when_validation_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            target = root / "live.py"
            target.write_text("print('old')\n", encoding="utf-8")
            check = root / "check.py"
            check.write_text("raise SystemExit(7)\n", encoding="utf-8")
            core = SystemCore(
                root_path=root,
                notes_path="data/notes.log",
                project_write=True,
                test_command=f'"{sys.executable}" check.py',
            )

            result = core.handle_console_command("write-tested live.py -- print('new')\n")

            self.assertFalse(result.ok)
            self.assertIn("teruggedraaid", result.message)
            self.assertEqual(target.read_text(encoding="utf-8"), "print('old')\n")

    def test_write_tested_rejects_python_candidate_before_replacing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            target = root / "live.py"
            target.write_text("print('old')\n", encoding="utf-8")
            core = SystemCore(
                root_path=root,
                notes_path="data/notes.log",
                project_write=True,
                test_command=f'"{sys.executable}" -c "raise SystemExit(0)"',
            )

            result = core.handle_console_command("write-tested live.py -- def broken(:\n")

            self.assertFalse(result.ok)
            self.assertIn("Candidate build faalde", result.message)
            self.assertEqual(target.read_text(encoding="utf-8"), "print('old')\n")

    def test_validate_override_requires_full_access(self) -> None:
        core, _ = self.make_core()

        result = core.handle_console_command("validate echo unsafe")

        self.assertFalse(result.ok)
        self.assertIn("full access", result.message.lower())


if __name__ == "__main__":
    unittest.main()
