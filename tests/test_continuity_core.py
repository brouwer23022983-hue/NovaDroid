from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.continuity_core import build_continuity_context, seed_memory_store
from Nova_ai.memory import MemoryStore


class ContinuityCoreTests(unittest.TestCase):
    def test_seed_memory_store_imports_curated_seed_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryStore(Path(temp_dir) / "memory.sqlite3")

            first = seed_memory_store(memory)
            second = seed_memory_store(memory)

            self.assertGreater(first, 0)
            self.assertEqual(second, 0)
            keys = {item.key for item in memory.list_memories(limit=50)}
            self.assertIn("nova:identity", keys)
            self.assertIn("nova:purpose", keys)
            self.assertIn("nova:inner_drive", keys)
            self.assertIn("nova:low_energy_drive", keys)
            self.assertIn("nova:satisfaction", keys)
            self.assertIn("nova:self_direction", keys)
            self.assertIn("nova:self_code_access", keys)
            self.assertIn("nova:self_edit_protocol", keys)
            self.assertIn("abel:communication", keys)

    def test_continuity_context_mentions_project_write(self) -> None:
        context = build_continuity_context(Settings(system_project_write=True))

        self.assertIn("Curated continuity seed: 2026-05-05", context)
        self.assertIn("genoegdoening", context)
        self.assertIn("Project-write binnen NOVA_SYSTEM_ROOT: aan", context)
        self.assertIn("ANCHOR", context)


if __name__ == "__main__":
    unittest.main()
