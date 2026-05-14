from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from Nova_ai.memory import MemoryStore


class MemoryStoreTests(unittest.TestCase):
    def make_store(self) -> MemoryStore:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        return MemoryStore(Path(temp_dir.name) / "memory.sqlite3")

    def test_learns_name(self) -> None:
        store = self.make_store()

        learned = store.learn_from_user("Mijn naam is Sam")

        self.assertEqual(learned[0].key, "naam")
        self.assertEqual(learned[0].value, "Sam")

    def test_learns_explicit_note(self) -> None:
        store = self.make_store()

        learned = store.learn_from_user("Onthoud dat ik korte antwoorden fijn vind.")

        self.assertEqual(len(learned), 1)
        self.assertTrue(learned[0].key.startswith("notitie:"))
        self.assertEqual(learned[0].value, "ik korte antwoorden fijn vind")

    def test_learns_nova_purpose(self) -> None:
        store = self.make_store()

        learned = store.learn_from_user("Nova haar doel is Abel helpen met de robot core")

        self.assertEqual(learned[0].key, "nova:purpose:user")
        self.assertEqual(learned[0].source, "purpose")
        self.assertIn("robot core", learned[0].value)

    def test_searches_memories(self) -> None:
        store = self.make_store()
        store.upsert_memory("voorkeur", "korte antwoorden", "test")
        store.upsert_memory("kleur", "blauw", "test")

        results = store.search_memories("antwoord kort graag")

        self.assertEqual(results[0].key, "voorkeur")

    def test_searches_memories_with_singular_plural_variants(self) -> None:
        store = self.make_store()
        store.upsert_memory("voorkeur", "korte antwoorden", "test")

        results = store.search_memories("kort antwoord")

        self.assertEqual(results[0].key, "voorkeur")

    def test_training_artifacts_are_hidden_from_runtime_memory(self) -> None:
        store = self.make_store()
        store.upsert_memory("nova:purpose", "lokale core bouwen", "seed")
        store.upsert_memory(
            "nova:night_training:can_do",
            "Nachttraining capability-les",
            "codex_manual_training",
        )

        visible = store.list_memories(limit=10)
        all_items = store.list_memories(limit=10, include_training_artifacts=True)

        self.assertEqual([item.key for item in visible], ["nova:purpose"])
        self.assertEqual({item.key for item in all_items}, {"nova:purpose", "nova:night_training:can_do"})
        self.assertEqual(store.purge_training_artifacts(), 1)
        self.assertEqual([item.key for item in store.list_memories(limit=10)], ["nova:purpose"])

    def test_deletes_memory(self) -> None:
        store = self.make_store()
        store.upsert_memory("naam", "Sam", "test")

        self.assertTrue(store.delete_memory("naam"))
        self.assertFalse(store.list_memories())

    def test_lists_recent_messages_chronologically(self) -> None:
        store = self.make_store()
        store.add_message("user", "een")
        store.add_message("assistant", "twee")
        store.add_message("user", "drie")

        messages = store.list_messages(limit=2)

        self.assertEqual([item.content for item in messages], ["twee", "drie"])


if __name__ == "__main__":
    unittest.main()
