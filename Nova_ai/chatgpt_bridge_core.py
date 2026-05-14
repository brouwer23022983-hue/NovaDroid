from __future__ import annotations

import json
import re
import subprocess
import time
import webbrowser
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from .config import Settings
from .memory import MemoryStore


CHATGPT_BRIDGE_SOURCE = "chatgpt_bridge"
CHATGPT_BRIDGE_PERMISSION_KEY = "nova:permission:chatgpt_bridge"
CHATGPT_BRIDGE_PROTOCOL_KEY = "nova:protocol:chatgpt_bridge"


@dataclass(frozen=True)
class ChatGPTBridgeTicket:
    created_at: str
    status: str
    question: str
    formatted_question: str
    url: str
    reason: str
    context: str
    wait_seconds: float
    answer_ready_after: str
    clipboard: str
    browser: str
    error: str = ""

    def context_text(self) -> str:
        manual_note = ""
        if self.status == "pending_manual_send" and self.clipboard == "copied":
            manual_note = ", manual_step=plak_clipboard_en_verzend"
        return (
            f"ChatGPTBridge status={self.status}, wait={self.wait_seconds:g}s, "
            f"clipboard={self.clipboard}, browser={self.browser}, reason={self.reason}{manual_note}"
        )


class ChatGPTBridgeCore:
    """Manual Chrome bridge for asking Nova's ChatGPT tab when local learning stalls.

    It prepares the exact question payload and opens/copies it when configured.
    It does not scrape ChatGPT's web UI or read private browser content.
    """

    def __init__(self, *, settings: Settings, memory: MemoryStore) -> None:
        self.settings = settings
        self.memory = memory
        self.state_path = settings.chatgpt_bridge_state_path

    def status_text(self) -> str:
        state = "aan" if self.settings.chatgpt_bridge_enabled else "uit"
        drive = "aan" if self._permission_active() else "ontbreekt"
        latest = self._read_state().get("latest", {})
        status = latest.get("status", "geen") if isinstance(latest, dict) else "geen"
        return (
            f"chatgpt_bridge={state}, driver={self.settings.chatgpt_bridge_driver}, "
            f"permission_memory={drive}, latest={status}, "
            f"wait={self.settings.chatgpt_bridge_min_wait_seconds:g}s, path={self.state_path}"
        )

    def format_question(self, question: str) -> str:
        prefix = self.settings.chatgpt_bridge_prefix.strip() or "Ik ben Nova core, en ik heb een vraag."
        clean_question = _clean_text(question, self.settings.chatgpt_bridge_max_context_chars)
        return f"{prefix}\n\n{clean_question}".strip()

    def prepare_question(
        self,
        question: str,
        *,
        reason: str,
        context: str = "",
        auto_open: bool | None = None,
        auto_clipboard: bool | None = None,
    ) -> ChatGPTBridgeTicket:
        if not self.settings.chatgpt_bridge_enabled:
            ticket = self._ticket(
                status="disabled",
                question=question,
                reason="settings disabled",
                context=context,
            )
            self._write_state(ticket)
            return ticket
        if not self._permission_active():
            ticket = self._ticket(
                status="disabled",
                question=question,
                reason="permission memory missing",
                context=context,
            )
            self._write_state(ticket)
            return ticket

        clipboard_state = "skipped"
        browser_state = "skipped"
        error_text = ""
        formatted = self.format_question(question)
        should_clipboard = self.settings.chatgpt_bridge_auto_clipboard if auto_clipboard is None else bool(auto_clipboard)
        should_open = self.settings.chatgpt_bridge_auto_open if auto_open is None else bool(auto_open)
        if should_clipboard:
            clipboard_state, clipboard_error = _copy_to_clipboard(formatted)
            if clipboard_error:
                error_text = clipboard_error
        if should_open:
            browser_state, browser_error = _open_chrome(self.settings.chatgpt_bridge_url)
            if browser_error:
                error_text = "; ".join(item for item in (error_text, browser_error) if item)

        status = _pending_status_for_driver(self.settings.chatgpt_bridge_driver, should_open=should_open)
        ticket = self._ticket(
            status=status,
            question=question,
            reason=reason,
            context=context,
            formatted_question=formatted,
            clipboard=clipboard_state,
            browser=browser_state,
            error=error_text,
        )
        self._write_state(ticket)
        return ticket

    def handle_console_command(self, text: str) -> str:
        command = text.strip()
        lowered = command.lower()
        if lowered in {"", "status"}:
            return self.status_text()
        if lowered in {"latest", "read", "json"}:
            state = self._read_state()
            return json.dumps(state.get("latest", state), ensure_ascii=False, indent=2)
        if lowered in {"clear", "reset", "idle"}:
            ticket = self._ticket(
                status="idle",
                question="",
                reason="manual_clear",
                context="",
            )
            self._write_state(ticket)
            return ticket.context_text()
        if lowered.startswith("ask "):
            ticket = self.prepare_question(command[4:].strip(), reason="manual_cli")
            return ticket.context_text()
        return "Onbekend chatgpt-bridge commando. Gebruik: status, latest, clear, ask <vraag>."

    def _ticket(
        self,
        *,
        status: str,
        question: str,
        reason: str,
        context: str,
        formatted_question: str = "",
        clipboard: str = "skipped",
        browser: str = "skipped",
        error: str = "",
    ) -> ChatGPTBridgeTicket:
        created = _now()
        wait_seconds = max(30.0, float(self.settings.chatgpt_bridge_min_wait_seconds))
        return ChatGPTBridgeTicket(
            created_at=created,
            status=status,
            question=_clean_text(question, self.settings.chatgpt_bridge_max_context_chars),
            formatted_question=formatted_question or self.format_question(question),
            url=self.settings.chatgpt_bridge_url,
            reason=_clean_text(reason, 240),
            context=_clean_text(context, self.settings.chatgpt_bridge_max_context_chars),
            wait_seconds=wait_seconds,
            answer_ready_after=_ready_after(created, wait_seconds),
            clipboard=clipboard,
            browser=browser,
            error=error,
        )

    def _permission_active(self) -> bool:
        for item in self.memory.list_memories(limit=500, include_training_artifacts=True):
            if item.key == CHATGPT_BRIDGE_PERMISSION_KEY:
                return True
        return False

    def _read_state(self) -> dict[str, Any]:
        try:
            value = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}

    def _write_state(self, ticket: ChatGPTBridgeTicket) -> None:
        state = self._read_state()
        history = state.get("history", [])
        if not isinstance(history, list):
            history = []
        row = asdict(ticket)
        history.append(row)
        payload = {
            "created_at": _now(),
            "enabled": self.settings.chatgpt_bridge_enabled,
            "driver": self.settings.chatgpt_bridge_driver,
            "url": self.settings.chatgpt_bridge_url,
            "latest": row,
            "history": history[-40:],
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def seed_chatgpt_bridge_memory(memory: MemoryStore) -> int:
    seeds = {
        CHATGPT_BRIDGE_PERMISSION_KEY: (
            "ChatGPT-bridge permissie: als Nova met eigen memory, sensorium en veilige web-learning "
            "niet uit een vraag of visuele onzekerheid komt, mag zij vrijwillig Abel's ChatGPT-tab als "
            "externe teacher raadplegen. Dit is een hulpbron, geen vaste opdracht en geen directe "
            "hardware- of actiebron."
        ),
        CHATGPT_BRIDGE_PROTOCOL_KEY: (
            "ChatGPT-bridge protocol is alleen voor de bridge-core, niet voor normale antwoorden aan Abel. "
            "De bridge-vraag begint exact met 'Ik ben Nova core, en ik heb een vraag.' gevolgd door een lege "
            "regel en de vraag. Gebruik de vaste Chrome/ChatGPT-tab, wacht minimaal 30 seconden op denktijd, "
            "en sla nuttige antwoorden later brongebonden op in memory."
        ),
    }
    existing = {item.key: item.value for item in memory.list_memories(limit=500, include_training_artifacts=True)}
    changed = 0
    for key, value in seeds.items():
        cleaned = _clean_memory_value(value)
        if existing.get(key) == cleaned:
            continue
        memory.upsert_memory(key, value, CHATGPT_BRIDGE_SOURCE)
        changed += 1
    return changed


def build_chatgpt_bridge_core(settings: Settings, memory: MemoryStore) -> ChatGPTBridgeCore:
    return ChatGPTBridgeCore(settings=settings, memory=memory)


def _copy_to_clipboard(text: str) -> tuple[str, str]:
    try:
        completed = subprocess.run(
            ["clip"],
            input=text,
            text=True,
            capture_output=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return "error", f"clipboard {exc.__class__.__name__}: {exc}"
    if completed.returncode != 0:
        return "error", _clean_text(completed.stderr or "clip.exe gaf foutcode", 180)
    return "copied", ""


def _open_chrome(url: str) -> tuple[str, str]:
    clean_url = str(url or "").strip()
    if not clean_url:
        return "error", "geen ChatGPT URL ingesteld"
    try:
        subprocess.Popen(
            ["cmd", "/c", "start", "", "chrome", clean_url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.1)
        return "opened_chrome", ""
    except OSError as exc:
        try:
            webbrowser.open(clean_url)
            return "opened_default_browser", f"chrome fallback: {exc.__class__.__name__}: {exc}"
        except Exception as fallback_exc:
            return "error", f"browser {fallback_exc.__class__.__name__}: {fallback_exc}"


def _pending_status_for_driver(driver: str, *, should_open: bool) -> str:
    if str(driver or "").strip().lower() == "chrome_manual":
        return "pending_manual_send"
    return "pending_browser_reply" if should_open else "pending_manual_send"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ready_after(created_at: str, wait_seconds: float) -> str:
    try:
        created = datetime.fromisoformat(created_at)
    except ValueError:
        created = datetime.now(timezone.utc)
    return (created + timedelta(seconds=wait_seconds)).isoformat(timespec="seconds")


def _clean_text(value: str, limit: int) -> str:
    cleaned = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _clean_memory_value(value: str) -> str:
    cleaned = value.strip().strip(" .?!,;:")
    return re.sub(r"\s+", " ", cleaned)
