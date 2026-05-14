from __future__ import annotations

import json
import py_compile
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


ALLOWED_PATCH_EXTENSIONS = {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".ps1"}
BLOCKED_NAMES = {".env", ".env.example"}
BLOCKED_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "models", "tools", "voices"}
ALLOWED_TEST_COMMANDS = ("python", "python.exe", "pytest", "ruff")


@dataclass(frozen=True)
class CodeOpsResult:
    ok: bool
    message: str


class CodeOpsCore:
    def __init__(
        self,
        *,
        root_path: str | Path,
        audit_path: str | Path = "data/nova_codeops_audit.log",
        report_path: str | Path = "data/nova_codeops_report.json",
        test_command: str = "",
        test_timeout_seconds: int = 180,
    ) -> None:
        self.root_path = Path(root_path).resolve()
        self.audit_path = Path(audit_path)
        self.report_path = Path(report_path)
        self.test_command = test_command.strip() or f"{sys.executable} -m pytest -q"
        self.test_timeout_seconds = max(10, int(test_timeout_seconds))

    def status_text(self) -> str:
        return (
            f"codeops root={self.root_path}, "
            f"test_command={self.test_command}, "
            "commands=status,inspect,plan,patch,test,report"
        )

    def handle_console_command(self, text: str) -> CodeOpsResult:
        command, _, rest = text.strip().partition(" ")
        command = (command or "status").lower()
        rest = rest.strip()

        if command == "status":
            return self._result(True, self.status_text())
        if command in {"inspect", "scan"}:
            return self._inspect(rest or ".")
        if command == "plan":
            if not rest:
                return self._result(False, "Gebruik: codeops plan <doel>")
            return self._plan(rest)
        if command == "patch":
            return self._patch(rest)
        if command == "test":
            return self._run_test(rest)
        if command == "report":
            return self._report()
        if command in {"help", "hulp"}:
            return self._result(
                True,
                "Gebruik: status, inspect [pad], plan <doel>, patch <pad> -- <tekst>, test [cmd], report",
            )
        return self._result(False, "Onbekend codeops commando.")

    def _inspect(self, raw_path: str) -> CodeOpsResult:
        target = self._resolve_path(raw_path, require_exists=True)
        if target is None:
            return self._result(False, "Pad bestaat niet of valt buiten projectroot.")
        if target.is_file():
            return self._inspect_file(target)
        entries: list[str] = []
        for child in sorted(target.iterdir(), key=lambda path: (not path.is_dir(), path.name.lower()))[:60]:
            if self._is_blocked(child):
                continue
            kind = "dir" if child.is_dir() else "file"
            entries.append(f"{kind}:{child.name}")
        return self._result(True, "\n".join(entries) if entries else "Geen zichtbare entries.")

    def _inspect_file(self, target: Path) -> CodeOpsResult:
        if self._is_blocked(target):
            return self._result(False, "Bestand is beschermd.")
        if target.stat().st_size > 30_000:
            return self._result(False, "Bestand te groot (>30KB) voor inspect.")
        stat = target.stat()
        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return self._result(False, "Bestand lijkt geen UTF-8 tekst.")
        header = (
            f"file={target.relative_to(self.root_path)}, abs={target}, "
            f"bytes={stat.st_size}, mtime={datetime.fromtimestamp(stat.st_mtime).isoformat(timespec='seconds')}, "
            f"chars={len(text)}"
        )
        snippet = text[:1500]
        return self._result(True, f"{header}\n{snippet}")

    def _plan(self, goal: str) -> CodeOpsResult:
        plan = {
            "goal": goal,
            "steps": [
                "inspect target module",
                "prepare minimal patch",
                "run smallest relevant test",
                "report diff and risk",
            ],
            "mode": "suggest",
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._write_report({"last_plan": plan})
        self._audit(f"plan {goal}")
        return self._result(True, json.dumps(plan, ensure_ascii=False, indent=2))

    def _patch(self, rest: str) -> CodeOpsResult:
        raw_path, sep, content = rest.partition(" -- ")
        if not sep or not raw_path.strip():
            return self._result(False, "Gebruik: codeops patch <pad> -- <tekst>")
        target = self._resolve_path(raw_path.strip(), require_exists=False)
        if target is None:
            return self._result(False, "Pad valt buiten projectroot.")
        if self._is_blocked(target):
            return self._result(False, "Pad is beschermd voor codeops patch.")
        if target.suffix.lower() not in ALLOWED_PATCH_EXTENSIONS:
            return self._result(False, "Bestandsextensie niet toegestaan.")

        old_text = ""
        old_exists = target.exists()
        if old_exists:
            try:
                old_text = target.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                return self._result(False, "Bestaand bestand lijkt geen UTF-8 tekst.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

        if target.suffix.lower() == ".py":
            try:
                py_compile.compile(str(target), doraise=True)
            except py_compile.PyCompileError as exc:
                if old_exists:
                    target.write_text(old_text, encoding="utf-8")
                else:
                    target.unlink(missing_ok=True)
                return self._result(False, f"Patch teruggedraaid: Python syntax fout: {exc}")

        self._audit(f"patch {target.relative_to(self.root_path)}")
        self._write_report(
            {
                "last_patch": {
                    "path": str(target.relative_to(self.root_path)),
                    "size": len(content),
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                }
            }
        )
        return self._result(True, f"Patch toegepast: {target.relative_to(self.root_path)}")

    def _run_test(self, rest: str) -> CodeOpsResult:
        command = (rest or self.test_command).strip()
        if not self._allowed_test_command(command):
            return self._result(False, "Testcommando niet toegestaan.")
        self._audit(f"test {command}")
        try:
            completed = subprocess.run(
                command,
                cwd=self.root_path,
                shell=True,
                capture_output=True,
                text=True,
                timeout=self.test_timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return self._result(False, f"Test timeout na {self.test_timeout_seconds}s")
        output = "\n".join(part for part in (completed.stdout.strip(), completed.stderr.strip()) if part)[:20_000]
        payload = {
            "last_test": {
                "ok": completed.returncode == 0,
                "command": command,
                "exit_code": completed.returncode,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
        }
        self._write_report(payload)
        if not output:
            output = f"exit_code={completed.returncode}"
        return self._result(completed.returncode == 0, output)

    def _report(self) -> CodeOpsResult:
        target = self._resolve_path(str(self.report_path), require_exists=False)
        if target is None or not target.exists():
            return self._result(True, "Geen codeops report aanwezig.")
        return self._result(True, target.read_text(encoding="utf-8"))

    def _write_report(self, patch: dict[str, object]) -> None:
        target = self._resolve_path(str(self.report_path), require_exists=False)
        if target is None:
            target = self.root_path / "data" / "nova_codeops_report.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {}
        if target.exists():
            try:
                payload = json.loads(target.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                payload = {}
        payload.update(patch)
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _audit(self, entry: str) -> None:
        target = self._resolve_path(str(self.audit_path), require_exists=False)
        if target is None:
            target = self.root_path / "data" / "nova_codeops_audit.log"
        target.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().isoformat(timespec="seconds")
        with target.open("a", encoding="utf-8") as handle:
            handle.write(f"[{timestamp}] {entry}\n")

    def _resolve_path(self, raw_path: str, *, require_exists: bool) -> Path | None:
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = self.root_path / candidate
        candidate = candidate.resolve()
        try:
            candidate.relative_to(self.root_path)
        except ValueError:
            return None
        if require_exists and not candidate.exists():
            return None
        return candidate

    @staticmethod
    def _allowed_test_command(command: str) -> bool:
        try:
            parts = shlex.split(command)
        except ValueError:
            return False
        if not parts:
            return False
        first = Path(parts[0]).name.lower()
        if first in ALLOWED_TEST_COMMANDS:
            return True
        if first == "git" and len(parts) >= 2 and parts[1].lower() == "diff":
            return True
        return False

    def _is_blocked(self, path: Path) -> bool:
        try:
            rel = path.relative_to(self.root_path)
        except ValueError:
            return True
        if any(part.lower() in BLOCKED_DIRS for part in rel.parts):
            return True
        if rel.name.lower() in BLOCKED_NAMES or rel.name.lower().startswith(".env"):
            return True
        return False

    @staticmethod
    def _result(ok: bool, message: str) -> CodeOpsResult:
        return CodeOpsResult(ok=ok, message=message)


def build_code_ops_core(settings: object) -> CodeOpsCore:
    return CodeOpsCore(
        root_path=settings.system_root_path,
        audit_path="data/nova_codeops_audit.log",
        report_path="data/nova_codeops_report.json",
        test_command=settings.system_test_command or f"{sys.executable} -m pytest -q",
        test_timeout_seconds=settings.system_test_timeout_seconds,
    )
