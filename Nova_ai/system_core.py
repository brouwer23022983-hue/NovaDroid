from __future__ import annotations

import json
import platform
import py_compile
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .config import Settings


ALLOWED_PROJECT_EXTENSIONS = {".py", ".ps1", ".md", ".txt", ".json", ".toml", ".yml", ".yaml"}
PROTECTED_DIRS = {
    ".git",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "data",
    "models",
    "tools",
    "training",
    "voices",
}
PROTECTED_NAMES = {".env", ".env.example", "requirements-training.txt", "stdout"}
PROTECTED_FILE_PATTERNS = (
    re.compile(r"^(start|stop|check|pause|resume|clear)-nova.*training.*\.ps1$", re.IGNORECASE),
)


@dataclass(frozen=True)
class SystemCommandResult:
    ok: bool
    message: str


class SystemCore:
    def __init__(
        self,
        *,
        root_path: str | Path,
        notes_path: str | Path,
        full_access: bool = False,
        project_write: bool = False,
        audit_path: str | Path = "data/nova_system_audit.log",
        test_command: str = "",
        test_timeout_seconds: int = 180,
    ) -> None:
        self.root_path = Path(root_path).resolve()
        self.notes_path = Path(notes_path)
        self.full_access = full_access
        self.project_write = project_write
        self.audit_path = Path(audit_path)
        self.test_command = test_command.strip()
        self.test_timeout_seconds = test_timeout_seconds

    def status_text(self) -> str:
        test_command = self.test_command or f"{sys.executable} -m pytest"
        return (
            f"os={platform.system()} {platform.release()}, "
            f"python={sys.version.split()[0]}, "
            f"cwd={Path.cwd()}, root={self.root_path}, "
            f"project_write={'on' if self.project_write else 'off'}, "
            f"full_access={'on' if self.full_access else 'off'}, "
            f"test_command={test_command}"
        )

    def context_text(self, *, max_entries: int = 24) -> str:
        """Compact read-only context for the LLM adapter."""
        entries: list[str] = []
        try:
            for child in sorted(self.root_path.iterdir(), key=lambda path: (not path.is_dir(), path.name.lower())):
                if len(entries) >= max_entries:
                    break
                if child.name.lower() in PROTECTED_NAMES:
                    continue
                kind = "dir" if child.is_dir() else "file"
                entries.append(f"{kind}:{child.name}")
        except OSError as exc:
            entries.append(f"list_error:{exc.__class__.__name__}")

        allowed = ["status", "pwd", "ls", "read", "note", "validate"]
        if self.project_write or self.full_access:
            allowed.extend(["write-tested", "append-tested", "mkdir"])
        if self.full_access:
            allowed.append("shell")
        return (
            "SystemCore read-context: "
            f"root={self.root_path}, project_write={'on' if self.project_write else 'off'}, "
            f"full_access={'on' if self.full_access else 'off'}, "
            f"allowed_tools={','.join(allowed)}, "
            f"root_entries={'; '.join(entries) if entries else 'leeg'}"
        )

    def handle_console_command(self, text: str) -> SystemCommandResult:
        command, _, rest = text.strip().partition(" ")
        command = command.lower()
        rest = rest.strip()

        if not command or command == "status":
            return self._result(True, self.status_text())
        if command in {"help", "hulp"}:
            return self._result(
                True,
                "Gebruik: status, pwd, ls [pad], read <pad>, note <tekst>. "
                "Project write: write-tested <pad> -- <tekst>, append-tested <pad> -- <tekst>, "
                "write <pad> -- <tekst>, append <pad> -- <tekst>, mkdir <pad>, validate. "
                "Full access: shell <cmd>.",
            )
        if command == "pwd":
            return self._result(True, str(self.root_path))
        if command in {"ls", "dir"}:
            return self._list_path(rest or ".")
        if command in {"read", "cat"}:
            if not rest:
                return self._result(False, "Geef een bestand op, bijvoorbeeld: /system read README.md")
            return self._read_file(rest)
        if command == "note":
            if not rest:
                return self._result(False, "Geef tekst op voor de notitie.")
            return self._append_note(rest)
        if command == "shell":
            return self._run_shell(rest)
        if command == "validate":
            if rest and not self.full_access:
                return self._result(False, "Validate-command override vereist full access. Gebruik zonder argumenten.")
            return self._run_project_validation(rest)
        if command == "write-tested":
            return self._write_file(rest, append=False, tested=True)
        if command == "append-tested":
            return self._write_file(rest, append=True, tested=True)
        if command == "write":
            return self._write_file(rest, append=False, tested=False)
        if command == "append":
            return self._write_file(rest, append=True, tested=False)
        if command == "mkdir":
            return self._make_directory(rest)

        return self._result(
            False,
            "Onbekend systeemcommando. Gebruik: status, pwd, ls, read, note, shell, validate, write-tested, append-tested, write, append, mkdir.",
        )

    def _list_path(self, raw_path: str) -> SystemCommandResult:
        target = self._safe_existing_path(raw_path)
        if target is None:
            return self._result(False, "Pad bestaat niet of valt buiten NOVA_SYSTEM_ROOT.")
        if not target.is_dir():
            return self._result(False, f"Geen directory: {target.relative_to(self.root_path)}")

        lines: list[str] = []
        for child in sorted(target.iterdir(), key=lambda path: (not path.is_dir(), path.name.lower()))[:80]:
            kind = "dir " if child.is_dir() else "file"
            size = "" if child.is_dir() else f" {child.stat().st_size}b"
            lines.append(f"{kind} {child.name}{size}")

        return self._result(True, "\n".join(lines) if lines else "Directory is leeg.")

    def _read_file(self, raw_path: str) -> SystemCommandResult:
        target = self._safe_existing_path(raw_path)
        if target is None:
            return self._result(False, "Bestand bestaat niet of valt buiten NOVA_SYSTEM_ROOT.")
        if not target.is_file():
            return self._result(False, f"Geen bestand: {target.relative_to(self.root_path)}")
        if self._blocked_project_path(target):
            return self._result(False, "Bestand is beschermd of geen toegestane tekst/code binnen Nova's projectlaag.")
        if target.stat().st_size > 20_000:
            return self._result(False, "Bestand is groter dan 20 KB; lees kleinere stukken via een aparte tool.")

        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return self._result(False, "Bestand lijkt geen UTF-8 tekstbestand.")

        return self._result(True, text)

    def _append_note(self, note: str) -> SystemCommandResult:
        target = self._safe_notes_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().isoformat(timespec="seconds")
        with target.open("a", encoding="utf-8") as handle:
            handle.write(f"[{timestamp}] {note}\n")
        return self._result(True, f"Notitie opgeslagen in {target.relative_to(self.root_path)}")

    def _run_shell(self, command: str) -> SystemCommandResult:
        if not self.full_access:
            return self._result(False, "Full access staat uit. Zet NOVA_SYSTEM_FULL_ACCESS=true.")
        if not command:
            return self._result(False, "Geef een shellcommando op.")

        self._audit(f"shell {command}")
        try:
            completed = subprocess.run(
                command,
                cwd=self.root_path,
                shell=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
        except subprocess.TimeoutExpired:
            return self._result(False, "Shellcommando afgebroken na 60 seconden.")
        output = "\n".join(
            part for part in [completed.stdout.strip(), completed.stderr.strip()] if part
        )
        if not output:
            output = f"exit_code={completed.returncode}"
        return self._result(completed.returncode == 0, output[:20_000])

    def _write_file(self, rest: str, *, append: bool, tested: bool) -> SystemCommandResult:
        if not self._can_write_project():
            return self._result(
                False,
                "Project write staat uit. Zet NOVA_SYSTEM_PROJECT_WRITE=true voor schrijven binnen NOVA_SYSTEM_ROOT.",
            )

        raw_path, separator, content = rest.partition(" -- ")
        if not separator or not raw_path.strip():
            return self._result(False, "Gebruik: write <pad> -- <tekst> of append <pad> -- <tekst>.")

        target = self._resolve_path(raw_path.strip(), require_exists=False)
        if target is None:
            return self._result(False, "Pad valt buiten NOVA_SYSTEM_ROOT.")
        if self._blocked_project_path(target):
            return self._result(False, "Pad is beschermd of geen toegestane tekst/code binnen Nova's projectlaag.")
        if tested:
            return self._write_file_tested(target=target, content=content, append=append)

        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.is_file():
            backup = self._backup_file(target)
        else:
            backup = None

        mode = "a" if append else "w"
        with target.open(mode, encoding="utf-8") as handle:
            if append and target.exists() and target.stat().st_size > 0:
                with target.open("rb") as existing:
                    existing.seek(-1, 2)
                    if existing.read(1) != b"\n":
                        handle.write("\n")
            handle.write(content)
            if append and content and not content.endswith("\n"):
                handle.write("\n")

        action = "append" if append else "write"
        self._audit(f"{action} {target}")
        backup_text = f" Backup: {backup}" if backup else ""
        return self._result(True, f"{action} uitgevoerd: {target}.{backup_text}")

    def _write_file_tested(self, *, target: Path, content: str, append: bool) -> SystemCommandResult:
        old_text = ""
        old_exists = target.exists()
        backup = None
        if old_exists:
            if not target.is_file():
                return self._result(False, f"Geen bestand: {target.relative_to(self.root_path)}")
            try:
                old_text = target.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                return self._result(False, "Bestaand bestand lijkt geen UTF-8 tekstbestand.")

        new_text = self._merged_content(old_text, content, append=append)
        candidate = self._candidate_path(target)
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_text(new_text, encoding="utf-8")
        action = "append-tested" if append else "write-tested"
        self._audit(f"{action} candidate {target}")

        candidate_result = self._validate_candidate(candidate, target)
        if not candidate_result.ok:
            candidate.unlink(missing_ok=True)
            self._audit(f"candidate-failed {target}: {candidate_result.message}")
            return candidate_result

        target.parent.mkdir(parents=True, exist_ok=True)
        if old_exists:
            backup = self._backup_file(target)
        candidate.replace(target)
        self._audit(f"{action} implemented {target}")

        validation = self._run_project_validation("")
        if not validation.ok:
            if old_exists:
                target.write_text(old_text, encoding="utf-8")
            elif target.exists():
                target.unlink()
            self._audit(f"{action} rollback {target}: {validation.message[:300]}")
            backup_text = f" Backup: {backup}" if backup else ""
            return self._result(
                False,
                (
                    f"{action} teruggedraaid: tests/build faalden voor {target.relative_to(self.root_path)}."
                    f"{backup_text}\n{validation.message}"
                ),
            )

        backup_text = f" Backup: {backup}" if backup else ""
        return self._result(
            True,
            (
                f"{action} geslaagd: build/test groen, implementatie actief: "
                f"{target.relative_to(self.root_path)}.{backup_text}"
            ),
        )

    def _make_directory(self, raw_path: str) -> SystemCommandResult:
        if not self._can_write_project():
            return self._result(
                False,
                "Project write staat uit. Zet NOVA_SYSTEM_PROJECT_WRITE=true voor schrijven binnen NOVA_SYSTEM_ROOT.",
            )
        if not raw_path:
            return self._result(False, "Geef een directorypad op.")

        target = self._resolve_path(raw_path, require_exists=False)
        if target is None:
            return self._result(False, "Pad valt buiten NOVA_SYSTEM_ROOT.")
        if self._blocked_project_directory(target):
            return self._result(False, "Directorypad is beschermd binnen Nova's projectlaag.")
        target.mkdir(parents=True, exist_ok=True)
        self._audit(f"mkdir {target}")
        return self._result(True, f"Directory klaar: {target}")

    def _run_project_validation(self, command_override: str = "") -> SystemCommandResult:
        command = command_override.strip() or self.test_command or f'"{sys.executable}" -m pytest'
        try:
            completed = subprocess.run(
                command,
                cwd=self.root_path,
                shell=True,
                capture_output=True,
                text=True,
                timeout=max(1, self.test_timeout_seconds),
            )
        except subprocess.TimeoutExpired:
            return self._result(False, f"Validatie timeout na {self.test_timeout_seconds} seconden: {command}")
        output = _command_output(completed)
        self._audit(f"validate exit={completed.returncode} {command}")
        if completed.returncode != 0:
            return self._result(False, f"Validatie faalde exit={completed.returncode}: {command}\n{output}")
        return self._result(True, f"Validatie groen: {command}\n{output}")

    def _safe_existing_path(self, raw_path: str) -> Path | None:
        candidate = self._resolve_path(raw_path, require_exists=True)
        if candidate is None or not candidate.exists():
            return None
        return candidate

    def _safe_notes_path(self) -> Path:
        candidate = (self.root_path / self.notes_path).resolve()
        if not self._inside_root(candidate):
            return self.root_path / "data" / "nova_system_notes.log"
        return candidate

    def _inside_root(self, path: Path) -> bool:
        try:
            path.relative_to(self.root_path)
            return True
        except ValueError:
            return False

    def _can_write_project(self) -> bool:
        return self.project_write or self.full_access

    def _resolve_path(self, raw_path: str, *, require_exists: bool) -> Path | None:
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = self.root_path / candidate
        candidate = candidate.resolve()

        if not self._inside_root(candidate):
            return None
        if require_exists and not candidate.exists():
            return None
        return candidate

    def _blocked_project_path(self, target: Path) -> bool:
        try:
            rel = target.relative_to(self.root_path)
        except ValueError:
            return True
        parts = {part.lower() for part in rel.parts}
        if parts & PROTECTED_DIRS:
            return True
        name = rel.name.lower()
        if name in PROTECTED_NAMES or name.startswith(".env"):
            return True
        if any(pattern.match(rel.name) for pattern in PROTECTED_FILE_PATTERNS):
            return True
        return target.suffix.lower() not in ALLOWED_PROJECT_EXTENSIONS

    def _blocked_project_directory(self, target: Path) -> bool:
        try:
            rel = target.relative_to(self.root_path)
        except ValueError:
            return True
        parts = {part.lower() for part in rel.parts}
        if parts & PROTECTED_DIRS:
            return True
        name = rel.name.lower()
        return name in PROTECTED_NAMES or name.startswith(".env")

    def _candidate_path(self, target: Path) -> Path:
        rel = target.relative_to(self.root_path)
        safe_name = str(rel).replace("\\", "__").replace("/", "__")
        return self.root_path / "data" / "staged_edits" / f"{safe_name}.candidate"

    def _validate_candidate(self, candidate: Path, target: Path) -> SystemCommandResult:
        suffix = target.suffix.lower()
        try:
            if suffix == ".py":
                py_compile.compile(str(candidate), doraise=True)
            elif suffix == ".json":
                json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, py_compile.PyCompileError, json.JSONDecodeError) as exc:
            return self._result(
                False,
                f"Candidate build faalde voor {target.relative_to(self.root_path)}: {exc}",
            )
        return self._result(True, "Candidate build groen.")

    @staticmethod
    def _merged_content(old_text: str, content: str, *, append: bool) -> str:
        if not append:
            return content
        merged = old_text
        if merged and not merged.endswith("\n"):
            merged += "\n"
        merged += content
        if content and not content.endswith("\n"):
            merged += "\n"
        return merged

    def _backup_file(self, target: Path) -> Path:
        backup_root = self.root_path / "data" / "backups"
        backup_root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = str(target).replace(":", "").replace("\\", "_").replace("/", "_")
        backup_path = backup_root / f"{timestamp}_{safe_name}.bak"
        shutil.copy2(target, backup_path)
        return backup_path

    def _audit(self, entry: str) -> None:
        target = self._resolve_path(str(self.audit_path), require_exists=False)
        if target is None:
            target = self.root_path / "data" / "nova_system_audit.log"
        target.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().isoformat(timespec="seconds")
        with target.open("a", encoding="utf-8") as handle:
            handle.write(f"[{timestamp}] {entry}\n")

    @staticmethod
    def _result(ok: bool, message: str) -> SystemCommandResult:
        return SystemCommandResult(ok=ok, message=message)


def build_system_core(settings: Settings) -> SystemCore:
    return SystemCore(
        root_path=settings.system_root_path,
        notes_path=settings.system_notes_path,
        full_access=settings.system_full_access,
        project_write=settings.system_project_write,
        audit_path=settings.system_audit_path,
        test_command=settings.system_test_command,
        test_timeout_seconds=settings.system_test_timeout_seconds,
    )


def _command_output(completed: subprocess.CompletedProcess[str]) -> str:
    output = "\n".join(
        part for part in [completed.stdout.strip(), completed.stderr.strip()] if part
    )
    if not output:
        output = f"exit_code={completed.returncode}"
    return output[:20_000]
