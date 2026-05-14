from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.memory import MemoryStore
from Nova_ai.web_learning_core import (
    WEB_LEARNING_DRIVE_KEY,
    WEB_LEARNING_MEMORY_PREFIX,
    WebLearningCore,
    WebLookupResult,
    seed_web_learning_memory,
)


class FakeLookup:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> WebLookupResult:
        self.calls.append(kwargs)
        return WebLookupResult(
            status="found",
            title="Koffiemok",
            extract="Een koffiemok is een drinkbeker voor koffie of thee.",
            url="https://nl.wikipedia.org/wiki/Koffiemok",
        )


class WebLearningCoreTests(unittest.TestCase):
    def test_seed_web_learning_memory_plants_drive(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            memory = MemoryStore(Path(temp_dir) / "memory.sqlite3")

            changed = seed_web_learning_memory(memory)

            self.assertGreaterEqual(changed, 1)
            memories = {item.key: item.value for item in memory.list_memories(limit=20)}
            self.assertIn(WEB_LEARNING_DRIVE_KEY, memories)
            self.assertIn("Wikipedia", memories[WEB_LEARNING_DRIVE_KEY])

    def test_generic_visual_state_does_not_search_web(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            vision_path = root / "vision.json"
            state_path = root / "web_learning.json"
            vision_path.write_text(
                json.dumps(
                    {
                        "active_pattern_label": "eye_pattern_022",
                        "last_preview_objects": [
                            {"label": "person_candidate", "confidence": 0.9},
                            {"label": "edge_region_left", "confidence": 0.88},
                            {"label": "motion_region_center", "confidence": 0.87},
                        ],
                        "last_frame": {"objects": ["camera_frame", "lit_scene", "eye_focus_center"]},
                    }
                ),
                encoding="utf-8",
            )
            memory = MemoryStore(root / "memory.sqlite3")
            seed_web_learning_memory(memory)
            lookup = FakeLookup()
            core = WebLearningCore(
                settings=Settings(
                    memory_path=memory.path,
                    vision_live_state_path=vision_path,
                    web_learning_state_path=state_path,
                ),
                memory=memory,
                lookup=lookup,
            )

            result = core.learn_from_visual_state(trigger="test")

            self.assertEqual(result.status, "no_candidate")
            self.assertEqual(lookup.calls, [])

    def test_semantic_visual_label_learns_and_stores_memory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            vision_path = root / "vision.json"
            state_path = root / "web_learning.json"
            vision_path.write_text(
                json.dumps(
                    {
                        "last_preview_objects": [{"label": "koffiemok", "confidence": 0.82}],
                        "last_frame": {"objects": ["camera_frame"]},
                    }
                ),
                encoding="utf-8",
            )
            memory = MemoryStore(root / "memory.sqlite3")
            seed_web_learning_memory(memory)
            lookup = FakeLookup()
            core = WebLearningCore(
                settings=Settings(
                    memory_path=memory.path,
                    vision_live_state_path=vision_path,
                    web_learning_state_path=state_path,
                    web_learning_cooldown_seconds=3600.0,
                ),
                memory=memory,
                lookup=lookup,
            )

            result = core.learn_from_visual_state(trigger="test")

            self.assertEqual(result.status, "learned")
            self.assertEqual(result.query, "koffiemok")
            memories = {item.key: item.value for item in memory.list_memories(limit=50)}
            self.assertIn(WEB_LEARNING_MEMORY_PREFIX + "koffiemok", memories)
            self.assertIn("Koffiemok", memories[WEB_LEARNING_MEMORY_PREFIX + "koffiemok"])
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(state["latest"]["status"], "learned")

    def test_recent_query_uses_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            vision_path = root / "vision.json"
            state_path = root / "web_learning.json"
            vision_path.write_text(
                json.dumps({"last_preview_objects": [{"label": "koffiemok", "confidence": 0.82}]}),
                encoding="utf-8",
            )
            memory = MemoryStore(root / "memory.sqlite3")
            seed_web_learning_memory(memory)
            lookup = FakeLookup()
            core = WebLearningCore(
                settings=Settings(
                    memory_path=memory.path,
                    vision_live_state_path=vision_path,
                    web_learning_state_path=state_path,
                    web_learning_cooldown_seconds=3600.0,
                ),
                memory=memory,
                lookup=lookup,
            )

            first = core.learn_from_visual_state(trigger="test")
            second = core.learn_from_visual_state(trigger="test")

            self.assertEqual(first.status, "learned")
            self.assertEqual(second.status, "cooldown")
            self.assertEqual(len(lookup.calls), 1)


if __name__ == "__main__":
    unittest.main()
