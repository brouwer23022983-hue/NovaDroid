from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from Nova_ai.code_ops_core import CodeOpsCore


class CodeOpsCoreTests(unittest.TestCase):
    def make_core(self) -> tuple[CodeOpsCore, Path]:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name)
        core = CodeOpsCore(
            root_path=root,
            test_command=f'"{sys.executable}" -m pytest -q',
            test_timeout_seconds=30,
        )
        return core, root

    def test_status(self) -> None:
        core, _ = self.make_core()
        result = core.handle_console_command("status")
        self.assertTrue(result.ok)
        self.assertIn("commands=status,inspect,plan,patch,test,report", result.message)

    def test_inspect_file(self) -> None:
        core, root = self.make_core()
        (root / "module.py").write_text("print('ok')\n", encoding="utf-8")
        result = core.handle_console_command("inspect module.py")
        self.assertTrue(result.ok)
        self.assertIn("file=module.py", result.message)

    def test_patch_rejects_env(self) -> None:
        core, root = self.make_core()
        result = core.handle_console_command("patch .env -- SECRET=1")
        self.assertFalse(result.ok)
        self.assertFalse((root / ".env").exists())

    def test_patch_and_report(self) -> None:
        core, root = self.make_core()
        result = core.handle_console_command("patch Nova_ai/new_file.py -- print('x')\n")
        self.assertTrue(result.ok)
        self.assertTrue((root / "Nova_ai" / "new_file.py").exists())

        report = core.handle_console_command("report")
        self.assertTrue(report.ok)
        self.assertIn("last_patch", report.message)

    def test_test_command_allowlist(self) -> None:
        core, _ = self.make_core()
        blocked = core.handle_console_command("test cmd /c dir")
        self.assertFalse(blocked.ok)

    def test_test_command_runs_python(self) -> None:
        core, _ = self.make_core()
        result = core.handle_console_command(f'test "{sys.executable}" -c "print(123)"')
        self.assertTrue(result.ok)
        self.assertIn("123", result.message)

    def test_patch_python_syntax_error_rolls_back_empty_file(self) -> None:
        core, root = self.make_core()
        target = root / "Nova_ai" / "empty.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")

        result = core.handle_console_command("patch Nova_ai/empty.py -- def broken(:\n")

        self.assertFalse(result.ok)
        self.assertTrue(target.exists())
        self.assertEqual(target.read_text(encoding="utf-8"), "")


if __name__ == "__main__":
    unittest.main()
