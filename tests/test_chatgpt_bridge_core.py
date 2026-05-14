from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Nova_ai.chatgpt_bridge_core import (
    CHATGPT_BRIDGE_PERMISSION_KEY,
    ChatGPTBridgeCore,
    seed_chatgpt_bridge_memory,
)
from Nova_ai.config import Settings
from Nova_ai.memory import MemoryStore


class ChatGPTBridgeCoreTests(unittest.TestCase):
    def test_seed_plants_permission_memory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryStore(Path(temp_dir) / "memory.sqlite3")

            changed = seed_chatgpt_bridge_memory(memory)

            self.assertGreaterEqual(changed, 1)
            memories = {item.key: item.value for item in memory.list_memories(limit=50)}
            self.assertIn(CHATGPT_BRIDGE_PERMISSION_KEY, memories)
            self.assertIn("ChatGPT-tab", memories[CHATGPT_BRIDGE_PERMISSION_KEY])

    def test_format_question_forces_nova_core_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            memory = MemoryStore(root / "memory.sqlite3")
            seed_chatgpt_bridge_memory(memory)
            core = ChatGPTBridgeCore(
                settings=Settings(
                    memory_path=memory.path,
                    chatgpt_bridge_state_path=root / "bridge.json",
                    chatgpt_bridge_url="https://chatgpt.com/c/test",
                    chatgpt_bridge_auto_open=False,
                    chatgpt_bridge_auto_clipboard=False,
                ),
                memory=memory,
            )

            text = core.format_question("Wat zie ik?")

            self.assertTrue(text.startswith("Ik ben Nova core, en ik heb een vraag.\n\nWat zie ik?"))

    def test_prepare_question_writes_pending_state_and_waits_at_least_30_seconds(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            state_path = root / "bridge.json"
            memory = MemoryStore(root / "memory.sqlite3")
            seed_chatgpt_bridge_memory(memory)
            core = ChatGPTBridgeCore(
                settings=Settings(
                    memory_path=memory.path,
                    chatgpt_bridge_state_path=state_path,
                    chatgpt_bridge_url="https://chatgpt.com/c/test",
                    chatgpt_bridge_min_wait_seconds=5,
                    chatgpt_bridge_auto_open=False,
                    chatgpt_bridge_auto_clipboard=False,
                ),
                memory=memory,
            )

            ticket = core.prepare_question("Wat kan dit object zijn?", reason="test", context="vision=onzeker")

            self.assertEqual(ticket.status, "pending_manual_send")
            self.assertEqual(ticket.wait_seconds, 30.0)
            self.assertIn("Ik ben Nova core", ticket.formatted_question)
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(state["latest"]["status"], "pending_manual_send")
            self.assertEqual(state["latest"]["clipboard"], "skipped")
            self.assertEqual(state["latest"]["browser"], "skipped")

    def test_chrome_manual_open_does_not_claim_browser_reply(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            state_path = root / "bridge.json"
            memory = MemoryStore(root / "memory.sqlite3")
            seed_chatgpt_bridge_memory(memory)
            core = ChatGPTBridgeCore(
                settings=Settings(
                    memory_path=memory.path,
                    chatgpt_bridge_state_path=state_path,
                    chatgpt_bridge_url="https://chatgpt.com/c/test",
                    chatgpt_bridge_driver="chrome_manual",
                    chatgpt_bridge_auto_open=True,
                    chatgpt_bridge_auto_clipboard=True,
                ),
                memory=memory,
            )

            with (
                patch("Nova_ai.chatgpt_bridge_core._copy_to_clipboard", return_value=("copied", "")),
                patch("Nova_ai.chatgpt_bridge_core._open_chrome", return_value=("opened_chrome", "")),
            ):
                ticket = core.prepare_question("Wat kan dit object zijn?", reason="test")

            self.assertEqual(ticket.status, "pending_manual_send")
            self.assertIn("manual_step=plak_clipboard_en_verzend", ticket.context_text())
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(state["latest"]["status"], "pending_manual_send")
            self.assertEqual(state["latest"]["clipboard"], "copied")
            self.assertEqual(state["latest"]["browser"], "opened_chrome")

    def test_missing_permission_blocks_bridge(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            memory = MemoryStore(root / "memory.sqlite3")
            core = ChatGPTBridgeCore(
                settings=Settings(
                    memory_path=memory.path,
                    chatgpt_bridge_state_path=root / "bridge.json",
                    chatgpt_bridge_url="https://chatgpt.com/c/test",
                    chatgpt_bridge_auto_open=False,
                    chatgpt_bridge_auto_clipboard=False,
                ),
                memory=memory,
            )

            ticket = core.prepare_question("Vraag?", reason="test")

            self.assertEqual(ticket.status, "disabled")
            self.assertEqual(ticket.reason, "permission memory missing")

    def test_clear_command_sets_bridge_idle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            state_path = root / "bridge.json"
            memory = MemoryStore(root / "memory.sqlite3")
            seed_chatgpt_bridge_memory(memory)
            core = ChatGPTBridgeCore(
                settings=Settings(
                    memory_path=memory.path,
                    chatgpt_bridge_state_path=state_path,
                    chatgpt_bridge_url="https://chatgpt.com/c/test",
                    chatgpt_bridge_auto_open=False,
                    chatgpt_bridge_auto_clipboard=False,
                ),
                memory=memory,
            )

            text = core.handle_console_command("clear")

            self.assertIn("status=idle", text)
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(state["latest"]["status"], "idle")


if __name__ == "__main__":
    unittest.main()
