from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Nova_ai.brain import NovaBrain, _sensorium_signature, _vision_activity_salience, _vision_feed_signature
from Nova_ai.chatgpt_bridge_core import CHATGPT_BRIDGE_PERMISSION_KEY
from Nova_ai.config import Settings
from Nova_ai.memory import MemoryStore
from Nova_ai.providers import FallbackProvider, LocalLlamaServerProvider, MockProvider
from Nova_ai.sensorium_core import SensoriumSnapshot, SensoryModalityState
from Nova_ai.web_learning_core import WEB_LEARNING_DRIVE_KEY


class CapturingProvider:
    def __init__(self) -> None:
        self.instructions = ""
        self.user_input = ""
        self.user_inputs: list[str] = []
        self.settings: Settings | None = None
        self.calls = 0

    def generate(self, *, instructions: str, user_input: str, settings: Settings) -> str:
        self.calls += 1
        self.instructions = instructions
        self.user_input = user_input
        self.user_inputs.append(user_input)
        self.settings = settings
        return "ok"


class NovaBrainTests(unittest.TestCase):
    def write_vision_state(
        self,
        path: Path,
        *,
        objects: list[dict[str, object]],
        faces: list[str] | None = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "running": True,
                    "available": True,
                    "active_pattern_id": "visual_pattern_test",
                    "active_pattern_label": "visual_pattern_test",
                    "frame_count": 12,
                    "last_preview_objects": objects,
                    "last_frame": {
                        "available": True,
                        "objects": ["camera_frame", "lit_scene"],
                        "faces": faces or [],
                        "attention_targets": ["camera_center"],
                    },
                }
            ),
            encoding="utf-8",
        )

    def test_runtime_provider_switch_updates_brain_settings(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(
                provider="local_server",
                fallback_provider="",
                memory_path=Path(temp_dir) / "memory.sqlite3",
            )
            memory = MemoryStore(settings.memory_path)
            brain = NovaBrain(settings=settings, memory=memory, provider=MockProvider())

            with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
                api_settings = brain.switch_provider("api")

            self.assertEqual(api_settings.provider, "openai")
            self.assertEqual(brain.settings.provider, "openai")
            self.assertEqual(brain.llm_introspection.settings.provider, "openai")
            self.assertIsInstance(brain.provider, FallbackProvider)

            local_settings = brain.switch_provider("local")

            self.assertEqual(local_settings.provider, "local_server")
            self.assertEqual(local_settings.fallback_provider, "")
            self.assertIsInstance(brain.provider, LocalLlamaServerProvider)

    def test_chat_turn_stores_learned_memory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(memory_path=Path(temp_dir) / "memory.sqlite3")
            memory = MemoryStore(settings.memory_path)
            brain = NovaBrain(
                settings=settings,
                memory=memory,
                provider=MockProvider(),
            )

            result = brain.chat_turn("Ik heet Noor")

            self.assertEqual(result.learned[0].key, "naam")
            self.assertIn("offline/mock-modus", result.answer)
            memories = {item.key: item.value for item in memory.list_memories(limit=50)}
            self.assertEqual(memories["naam"], "Noor")

    def test_brain_seeds_web_learning_drive_memory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(memory_path=Path(temp_dir) / "memory.sqlite3")
            memory = MemoryStore(settings.memory_path)
            NovaBrain(settings=settings, memory=memory, provider=MockProvider())

            memories = {item.key: item.value for item in memory.list_memories(limit=80)}
            self.assertIn(WEB_LEARNING_DRIVE_KEY, memories)
            self.assertIn(CHATGPT_BRIDGE_PERMISSION_KEY, memories)

    def test_internal_bridge_protocol_memory_is_not_sent_to_normal_chat_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            provider = CapturingProvider()
            settings = Settings(memory_path=root / "memory.sqlite3")
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )

            brain.chat_turn("Ahem")

            self.assertNotIn("nova:protocol:chatgpt_bridge", provider.user_input)
            self.assertNotIn("Ik ben Nova core, en ik heb een vraag.", provider.user_input)

    def test_live_stream_receives_sensorium_and_emits_safe_intents(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                live_stream_state_path=root / "live_stream.json",
            )
            memory = MemoryStore(settings.memory_path)
            brain = NovaBrain(settings=settings, memory=memory, provider=MockProvider())
            snapshot = SensoriumSnapshot(
                created_at="2026-05-11T00:00:00+00:00",
                mode="nominal",
                attention_focus=("vision", "hearing"),
                modalities=(
                    SensoryModalityState(
                        key="vision",
                        status="available",
                        summary="person_candidate zichtbaar",
                        confidence=0.82,
                        outputs=("objects",),
                    ),
                    SensoryModalityState(
                        key="hearing",
                        status="configured",
                        summary="microfoon gereed",
                        confidence=0.70,
                        outputs=("rms",),
                    ),
                ),
                memory_packet=("vision: person_candidate zichtbaar",),
            )

            brain._publish_live_stream_from_sensorium(snapshot, trigger="test")

            data = json.loads(settings.live_stream_state_path.read_text(encoding="utf-8"))
            intents = data["recent_intents"]
            self.assertTrue(any(item["target"] == "vision" for item in intents))
            self.assertTrue(any(item["target"] == "hearing" for item in intents))
            self.assertTrue(any(item["target"] == "memory" for item in intents))

    def test_sensorium_signature_ignores_dynamic_summary_noise(self) -> None:
        first = SensoriumSnapshot(
            created_at="2026-05-11T00:00:00+00:00",
            mode="nominal",
            attention_focus=("vision",),
            modalities=(
                SensoryModalityState(
                    key="vision",
                    status="available",
                    summary="seen=123 objects=camera_frame faces=face_1 licht=155",
                    confidence=0.82,
                    outputs=("objects",),
                ),
            ),
            memory_packet=(),
        )
        second = SensoriumSnapshot(
            created_at="2026-05-11T00:00:01+00:00",
            mode="nominal",
            attention_focus=("vision",),
            modalities=(
                SensoryModalityState(
                    key="vision",
                    status="available",
                    summary="seen=124 objects=camera_frame faces=face_1 licht=158",
                    confidence=0.82,
                    outputs=("objects",),
                ),
            ),
            memory_packet=(),
        )

        self.assertEqual(_sensorium_signature(first), _sensorium_signature(second))

    def test_visual_teaching_accepts_when_abel_is_single_visible_person(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                vision_live_state_path=root / "vision_live.json",
            )
            self.write_vision_state(
                settings.vision_live_state_path,
                objects=[{"label": "person_candidate", "kind": "person_candidate"}],
            )
            memory = MemoryStore(settings.memory_path)
            brain = NovaBrain(settings=settings, memory=memory, provider=MockProvider())

            result = brain.chat_turn("da is een stoel, ik zit er nu op")

            self.assertTrue(any(item.key == "nova:visual_object:stoel" for item in result.learned))
            memories = {item.key: item.value for item in memory.list_memories(limit=50)}
            self.assertIn("nova:visual_object:stoel", memories)
            self.assertIn("person_candidate", memories["nova:visual_object:stoel"])

    def test_visual_teaching_blocks_when_more_than_one_person_is_visible(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                vision_live_state_path=root / "vision_live.json",
            )
            self.write_vision_state(
                settings.vision_live_state_path,
                objects=[
                    {"label": "person_candidate", "kind": "person_candidate"},
                    {"label": "face_2", "kind": "face"},
                ],
                faces=["face_1", "face_2"],
            )
            memory = MemoryStore(settings.memory_path)
            brain = NovaBrain(settings=settings, memory=memory, provider=MockProvider())

            result = brain.chat_turn("dat is een stoel, ik zit er nu op")

            self.assertFalse(any(item.key == "nova:visual_object:stoel" for item in result.learned))
            memories = {item.key for item in memory.list_memories(limit=50)}
            self.assertNotIn("nova:visual_object:stoel", memories)

    def test_visual_teaching_stores_abel_identity_when_explicitly_confirmed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                vision_live_state_path=root / "vision_live.json",
            )
            self.write_vision_state(
                settings.vision_live_state_path,
                objects=[{"label": "person_candidate", "kind": "person_candidate"}],
            )
            memory = MemoryStore(settings.memory_path)
            brain = NovaBrain(settings=settings, memory=memory, provider=MockProvider())

            result = brain.chat_turn("dat ben ik Abel")

            self.assertTrue(any(item.key == "nova:visual_identity:abel" for item in result.learned))
            memories = {item.key: item.value for item in memory.list_memories(limit=50)}
            self.assertIn("nova:visual_identity:abel", memories)

    def test_chat_turn_adds_project_context_for_code_questions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            (package / "brain.py").write_text("class NovaBrain: pass\n", encoding="utf-8")
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                system_root_path=root,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )

            brain.chat_turn("kan je je lokale code inzien")

            self.assertIn("Lokale projectcontext:", provider.user_input)
            self.assertIn("class NovaBrain", provider.user_input)
            self.assertIn("nova:self_code_access", provider.user_input)

    def test_chat_turn_always_adds_project_overview(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "README.md").write_text("nova readme\n", encoding="utf-8")
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                system_root_path=root,
                system_project_write=True,
                awareness_state_path=root / "awareness.json",
                awareness_journal_path=root / "awareness.jsonl",
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )

            brain.chat_turn("hoi")

            self.assertIn("Automatische projectstatus:", provider.user_input)
            self.assertIn("Runtime module-state:", provider.user_input)
            self.assertIn("Sensorium-state:", provider.user_input)
            self.assertIn("Continue live-stream:", provider.user_input)
            self.assertIn("Android brain-state:", provider.user_input)
            self.assertIn("Presence-state:", provider.user_input)
            self.assertIn("Drive/value-state:", provider.user_input)
            self.assertIn("Awareness-state:", provider.user_input)
            self.assertIn("Neuro brain-state:", provider.user_input)
            self.assertIn("Neural network-state:", provider.user_input)
            self.assertIn("Cognitive reasoning-state:", provider.user_input)
            self.assertIn("LLM-denktank profiel:", provider.user_input)
            self.assertIn("hidden_reasoning_access=nee", provider.user_input)
            self.assertIn("SystemCore-context:", provider.user_input)
            self.assertIn("Project-write: aan", provider.user_input)
            self.assertIn("README.md", provider.user_input)
            self.assertNotIn("Lokale projectcontext:", provider.user_input)
            self.assertTrue(settings.awareness_state_path.exists())
            self.assertTrue(settings.awareness_journal_path.exists())

    def test_system_prompt_tells_llm_to_fuse_voice_type_vision_and_memory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(memory_path=Path(temp_dir) / "memory.sqlite3")
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=MockProvider(),
            )

            prompt = brain._instructions()
            cognition_prompt = brain._llm_cognition_instructions()

        for text in (prompt, cognition_prompt):
            lowered = text.lower()
            self.assertIn("voice, type, live vision", text)
            self.assertIn("sensorium, workspace, drive/value, geheugen", text)
            self.assertIn("person_candidate/face_1", text)
            self.assertIn("mag Nova Abel actief en direct", text)
            self.assertIn("call_abel:<reden>", text)
            self.assertIn("geen verborgen chain-of-thought", lowered)

    def test_local_voice_code_question_prioritizes_voice_files_before_context_clip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            (root / "README.md").write_text("readme\n", encoding="utf-8")
            (package / "brain.py").write_text("brain filler\n" * 800, encoding="utf-8")
            (package / "providers.py").write_text("providers filler\n" * 300, encoding="utf-8")
            (package / "cli.py").write_text("cli filler\n" * 300, encoding="utf-8")
            (package / "voice_app.py").write_text("VOICE_APP_MARKER\n", encoding="utf-8")
            (package / "voice_core.py").write_text("VOICE_CORE_MARKER\n", encoding="utf-8")
            (package / "speech_input_core.py").write_text("SPEECH_INPUT_MARKER\n", encoding="utf-8")
            provider = CapturingProvider()
            settings = Settings(
                provider="local",
                memory_path=root / "memory.sqlite3",
                system_root_path=root,
                subconscious_path=root / "subconscious.jsonl",
                audio_pattern_memory_path=root / "audio_patterns.json",
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )

            brain.chat_turn("kan je jou spraak code bekijken")

            self.assertIn("Actuele code-inspectie:", provider.user_input)
            self.assertIn("Concrete focuspunten:", provider.user_input)
            self.assertIn("VOICE_APP_MARKER", provider.user_input)
            self.assertIn("VOICE_CORE_MARKER", provider.user_input)
            self.assertIn("SPEECH_INPUT_MARKER", provider.user_input)
            self.assertIn("nova:self_code_access", provider.user_input)

    def test_project_context_stays_active_for_followup_question(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            (package / "brain.py").write_text("class NovaBrain: pass\n", encoding="utf-8")
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                system_root_path=root,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )

            brain.chat_turn("kijk je hele project even na")
            brain.chat_turn("Wat heb je gevonden liefje")

            self.assertIn("Lokale projectcontext:", provider.user_input)
            self.assertIn("Actuele code-inspectie:", provider.user_input)

    def test_broad_project_context_marks_all_files_and_stays_broad(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            (package / "brain.py").write_text("class NovaBrain: pass\n", encoding="utf-8")
            (package / "voice_app.py").write_text("class NovaVoiceApp: pass\n", encoding="utf-8")
            (root / "README.md").write_text("# readme\n", encoding="utf-8")
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                system_root_path=root,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )
            events: list[tuple[str, str]] = []
            brain.activity_callback = lambda source, message: events.append((source, message))

            brain.chat_turn("kijk je hele project na, elk bestand")
            brain.chat_turn("wat heb je gevonden")

        file_events = [message for source, message in events if source == "project-files"]
        self.assertGreaterEqual(len(file_events), 2)
        self.assertIn('"scope": "all"', file_events[-1])
        self.assertIn("Nova_ai/brain.py", file_events[-1])
        self.assertIn("Nova_ai/voice_app.py", file_events[-1])
        self.assertIn("README.md", file_events[-1])
        self.assertIn("Projectbrede index:", provider.user_input)

    def test_exact_file_excerpt_bypasses_broad_context_guessing(self) -> None:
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
            provider = CapturingProvider()
            settings = Settings(
                provider="local",
                memory_path=root / "memory.sqlite3",
                system_root_path=root,
                subconscious_path=root / "subconscious.jsonl",
                audio_pattern_memory_path=root / "audio_patterns.json",
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )

            brain.chat_turn("bekijk elk bestand in jou hele map")
            result = brain.chat_turn("vertel mij wat staat er in sleep_core.py, noem de eerste 10 regels")

        self.assertEqual(provider.calls, 1)
        self.assertIn("Ik lees dit direct uit Nova_ai/sleep_core.py", result.answer)
        self.assertIn("from __future__ import annotations", result.answer)
        self.assertIn("from .config import Settings", result.answer)
        self.assertNotIn("SLEEP_THRESHOLD", result.answer)

    def test_al_je_code_is_broad_project_context(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            (package / "brain.py").write_text("class NovaBrain: pass\n", encoding="utf-8")
            (package / "voice_app.py").write_text("class NovaVoiceApp: pass\n", encoding="utf-8")
            (root / "README.md").write_text("# readme\n", encoding="utf-8")
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                system_root_path=root,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )
            events: list[tuple[str, str]] = []
            brain.activity_callback = lambda source, message: events.append((source, message))

            brain.chat_turn("Bekijk al je code en zoek verbeteringen")

        file_events = [message for source, message in events if source == "project-files"]
        self.assertTrue(file_events)
        self.assertIn('"scope": "all"', file_events[-1])
        self.assertIn("Nova_ai/brain.py", file_events[-1])
        self.assertIn("Nova_ai/voice_app.py", file_events[-1])
        self.assertIn("README.md", file_events[-1])

    def test_local_project_status_marks_all_files_but_keeps_prompt_compact(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            for index in range(18):
                (package / f"module_{index}.py").write_text(
                    ("def marker():\n    return 'lange code regel'\n" * 140),
                    encoding="utf-8",
                )
            provider = CapturingProvider()
            settings = Settings(
                provider="local",
                memory_path=root / "memory.sqlite3",
                system_root_path=root,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )
            events: list[tuple[str, str]] = []
            brain.activity_callback = lambda source, message: events.append((source, message))

            brain.chat_turn(
                "Nova, kijk kort naar je eigen projectstatus en vertel wat volgens jou nu de belangrijkste volgende verbetering is"
            )

        file_events = [message for source, message in events if source == "project-files"]
        self.assertTrue(file_events)
        self.assertIn('"scope": "all"', file_events[-1])
        self.assertIn("Nova_ai/module_17.py", file_events[-1])
        self.assertIn("Projectbrede index:", provider.user_input)
        self.assertIn("compacte lokale projectstatus", provider.user_input.lower())
        self.assertLessEqual(len(provider.user_input), 20_000)

    def test_upgrade_request_turns_project_context_on(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            (package / "brain.py").write_text("class NovaBrain: pass\n", encoding="utf-8")
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                system_root_path=root,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )

            brain.chat_turn("probeer eens een upgrade uit te voeren van iets wat jij denkt dat kan beter")

            self.assertIn("Lokale projectcontext:", provider.user_input)
            self.assertIn("Actuele code-inspectie:", provider.user_input)

    def test_chat_turn_adds_subconscious_context_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                subconscious_path=root / "subconscious.jsonl",
                audio_pattern_memory_path=root / "audio_patterns.json",
                subconscious_min_chars=3,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )
            brain.subconscious.add_observation("achtergrond uit de kamer", source="test")

            brain.chat_turn("hoi")

            self.assertIn("Subconscious audio-context:", provider.user_input)
            self.assertIn("achtergrond uit de kamer", provider.user_input)

    def test_chat_turn_adds_local_thought_context_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                thoughts_path=root / "thoughts.jsonl",
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )
            brain.thoughts.tick(trigger="test")

            brain.chat_turn("hoi")

            self.assertIn("Lokale thought-context:", provider.user_input)
            self.assertIn("Lokale thought-loop", provider.user_input)

    def test_chat_turn_adds_recent_llm_cognition_context(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                llm_cognition_path=root / "llm_cognition.jsonl",
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )
            brain._record_llm_cognition(
                "focus=hearing\nlearning=spraakroute volgen\naction_hint=wait",
                duration_seconds=0.12,
            )

            brain.chat_turn("hoi")

            self.assertIn("Continue LLM-cognitie:", provider.user_input)
            self.assertIn("spraakroute volgen", provider.user_input)

    def test_record_llm_cognition_saves_learning_memory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                llm_cognition_path=root / "llm_cognition.jsonl",
            )
            memory = MemoryStore(settings.memory_path)
            brain = NovaBrain(
                settings=settings,
                memory=memory,
                provider=CapturingProvider(),
            )

            brain._record_llm_cognition(
                "focus=hearing\nlearning=spraakroute volgen\naction_hint=wait",
                duration_seconds=0.12,
            )

            memories = memory.list_memories(limit=30)
            self.assertTrue(any(item.source == "llm_cognition" for item in memories))
            self.assertTrue(any("spraakroute volgen" in item.value for item in memories))

    def test_chat_turn_adds_direct_reasoning_feed_context(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            provider = CapturingProvider()
            settings = Settings(memory_path=root / "memory.sqlite3")
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )
            brain.publish_speech_transcript("nova ik ben in beeld", kind="transcript")
            brain._vision_live_activity("vision", "observe pattern=person_candidate face_1")

            brain.chat_turn("zie je mij nu")

            self.assertIn("Directe live reasoning-feed:", provider.user_input)
            self.assertIn("voice/transcript", provider.user_input)
            self.assertIn("live_feed/vision", provider.user_input)
            self.assertIn("type/user_input", provider.user_input)

    def test_llm_cognition_input_uses_direct_voice_type_and_live_feed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(memory_path=root / "memory.sqlite3")
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=MockProvider(),
            )
            brain.publish_speech_transcript("nova luister naar mijn stem", kind="transcript")
            brain._record_reasoning_feed("type", "geschreven input", kind="user_input")
            brain._vision_live_activity("vision", "observe pattern=person_candidate face_1")

            text = brain._build_llm_cognition_input()

            self.assertIn("Directe live reasoning-feed:", text)
            self.assertIn("voice/transcript", text)
            self.assertIn("type/user_input", text)
            self.assertIn("live_feed/vision", text)

    def test_eye_signal_activity_routes_to_subconscious_and_perception(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                subconscious_path=root / "subconscious.jsonl",
                audio_pattern_memory_path=root / "audio_patterns.json",
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=MockProvider(),
            )
            events = []
            brain._publish_perception = events.append  # type: ignore[method-assign]

            brain._vision_live_activity(
                "vision",
                (
                    "eye_signal kind=new_pattern, pattern=eye_pattern_001, focus=center, "
                    "salience=0.52, novelty=0.80, motion=0.04, hints=object_candidate_center"
                ),
            )

            observations = brain.subconscious.recent_observations(limit=3)

        self.assertEqual(events[-1].source, "vision")
        self.assertEqual(events[-1].kind, "eye_signal")
        self.assertTrue(any("eye kind=new_pattern" in item.text for item in observations))

    def test_vision_feed_signature_buckets_generic_regions(self) -> None:
        first = (
            "observe pattern=visual_pattern_026, objects=eye_pattern_003,object_candidate_upper,"
            "edge_region_left,camera_frame, faces=geen, focus=eye_focus_center,object_candidate_upper"
        )
        second = (
            "observe pattern=visual_pattern_026, objects=eye_pattern_004,person_candidate,"
            "edge_region_right,camera_frame, faces=geen, focus=eye_focus_center,object_candidate_left"
        )

        self.assertEqual(_vision_feed_signature(first), _vision_feed_signature(second))

    def test_generic_vision_salience_stays_below_awareness_threshold(self) -> None:
        generic = (
            "observe pattern=visual_pattern_016, objects=eye_pattern_022,motion_region_left,"
            "camera_frame, faces=geen, focus=eye_focus_lower_center"
        )
        person = (
            "observe pattern=visual_pattern_004, objects=eye_pattern_022,person_candidate,"
            "camera_frame, faces=face_1, focus=face_1"
        )

        self.assertLess(_vision_activity_salience(generic), 0.25)
        self.assertGreaterEqual(_vision_activity_salience(person), 0.25)

    def test_hearing_progress_publishes_live_sound_features(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(memory_path=root / "memory.sqlite3")
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=MockProvider(),
            )
            events = []
            brain._publish_perception = events.append  # type: ignore[method-assign]

            brain.publish_hearing_progress(
                phase="recording",
                rms=0.03,
                elapsed_seconds=0.2,
                peak=0.08,
                zero_crossing_rate=0.12,
                spectral_centroid_hz=330.0,
                sound_present=True,
                speech_like=True,
                event_type="speech_like",
                loudness="normal",
            )

        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event.source, "hearing")
        self.assertEqual(event.kind, "sound_observation")
        self.assertTrue(event.payload["sound_present"])
        self.assertTrue(event.payload["speech_like"])
        self.assertEqual(event.payload["raw_audio_stored"], False)
        self.assertIn("speech_like", event.tags)

    def test_llm_cognition_yields_during_user_input_pause(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                conscious_workspace_state_path=root / "workspace.json",
                llm_cognition_path=root / "llm_cognition.jsonl",
                llm_cognition_user_pause_seconds=30.0,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )

            brain._pause_llm_cognition_for_user_input("test")

            self.assertFalse(brain._llm_cognition_step())
            self.assertEqual(provider.calls, 0)

    def test_llm_cognition_uses_short_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                conscious_workspace_state_path=root / "workspace.json",
                llm_cognition_path=root / "llm_cognition.jsonl",
                local_timeout_seconds=180,
                llm_cognition_timeout_seconds=7,
                llm_cognition_user_pause_seconds=0,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )

            self.assertTrue(brain._llm_cognition_step())

            self.assertIsNotNone(provider.settings)
            self.assertEqual(provider.settings.local_timeout_seconds, 7)

    def test_voice_only_instructions_ask_for_short_spoken_answers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(
                memory_path=Path(temp_dir) / "memory.sqlite3",
                voice_only=True,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=MockProvider(),
            )

            self.assertIn("voice-only mode", brain._instructions())
            self.assertIn("Antwoord spreekbaar en volledig", brain._instructions())
            self.assertIn("Kap je antwoord niet af", brain._instructions())
            self.assertNotIn("1 of 2 zinnen", brain._instructions())

    def test_local_instructions_include_runtime_gpu_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            brain = NovaBrain(
                settings=Settings(
                    provider="local",
                    local_gpu_layers=20,
                    memory_path=Path(temp_dir) / "memory.sqlite3",
                ),
                memory=MemoryStore(Path(temp_dir) / "memory.sqlite3"),
                provider=MockProvider(),
            )

            instructions = brain._instructions()

            self.assertIn("provider=local", instructions)
            self.assertIn("CUDA/GPU-offload staat aan met 20 GPU-layers", instructions)

    def test_instructions_tell_nova_to_handle_vague_code_questions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            brain = NovaBrain(
                settings=Settings(memory_path=Path(temp_dir) / "memory.sqlite3"),
                memory=MemoryStore(Path(temp_dir) / "memory.sqlite3"),
                provider=MockProvider(),
            )

            instructions = brain._instructions()

            self.assertIn("werk je proactief", instructions)
            self.assertIn("Vraag alleen om verduidelijking", instructions)
            self.assertIn("niks kan aanpassen zonder exacte instructies", instructions)
            self.assertIn("automatische projectstatus", instructions)
            self.assertIn("project-write aan staat", instructions)
            self.assertIn("Curated continuity", instructions)
            self.assertIn("Modulelaag", instructions)
            self.assertIn("Anti-rem gedrag", instructions)
            self.assertIn("automatische reden om te weigeren", instructions)
            self.assertIn("VEIL filtert ruwe expliciete details", instructions)

    def test_chat_turn_writes_android_brain_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                sensorium_state_path=root / "sensorium.json",
                android_brain_state_path=root / "android_brain.json",
                cognitive_state_path=root / "cognitive.json",
                cognitive_weights_path=root / "cognitive_weights.json",
                drive_value_state_path=root / "drive.json",
                presence_path=root / "presence.jsonl",
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )

            brain.chat_turn("kijk de brain core na")

            self.assertTrue(settings.sensorium_state_path.exists())
            self.assertTrue(settings.android_brain_state_path.exists())
            self.assertTrue(settings.cognitive_state_path.exists())
            self.assertTrue(settings.drive_value_state_path.exists())
            self.assertTrue(settings.presence_path.exists())
            self.assertIn("AndroidBrain mode=focused_cognition", provider.user_input)
            self.assertIn("CognitiveCore mode=", provider.user_input)
            self.assertIn("DriveValueCore mode=", provider.user_input)
            self.assertIn("wait=input_echo", provider.user_input)

    def test_chat_turn_does_not_queue_teacher_training_event(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                teacher_enabled=True,
                teacher_queue_path=root / "teacher_queue.jsonl",
                teacher_lessons_path=root / "teacher_lessons.jsonl",
                teacher_state_path=root / "teacher_state.json",
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )
            events: list[tuple[str, str]] = []
            brain.activity_callback = lambda source, message: events.append((source, message))

            brain.chat_turn("hoi nova")

            self.assertFalse(settings.teacher_queue_path.exists())
            self.assertNotIn("teacher", [source for source, _message in events])

    def test_chat_turn_adds_system_core_context_to_runtime_context(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "Nova_ai").mkdir()
            (root / "Nova_ai" / "brain.py").write_text("class NovaBrain: pass\n", encoding="utf-8")
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                system_root_path=root,
                system_project_write=False,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )

            brain.chat_turn("hoi")

            self.assertIn("SystemCore-context:", provider.user_input)
            self.assertIn("project_write=off", provider.user_input)
            self.assertIn("allowed_tools=status,pwd,ls,read,note,validate", provider.user_input)
            self.assertNotIn("Teacher-lessons:", provider.user_input)

    def test_chat_turn_emits_activity_events(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            provider = CapturingProvider()
            settings = Settings(memory_path=root / "memory.sqlite3")
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )
            events: list[tuple[str, str]] = []
            brain.activity_callback = lambda source, message: events.append((source, message))

            brain.chat_turn("kijk je code na")

        sources = [source for source, _message in events]
        self.assertIn("awareness", sources)
        self.assertIn("memory", sources)
        self.assertIn("sensorium", sources)
        self.assertIn("brain", sources)
        self.assertIn("regulator", sources)
        self.assertIn("neuro", sources)
        self.assertIn("neural", sources)
        self.assertIn("drive", sources)
        self.assertIn("cognitive", sources)
        self.assertIn("model", sources)
        self.assertIn("answer", sources)

    def test_start_thinking_ticks_awareness_without_chat(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                awareness_state_path=root / "awareness.json",
                awareness_journal_path=root / "awareness.jsonl",
                sensorium_state_path=root / "sensorium.json",
                neural_state_path=root / "neural.json",
                thoughts_path=root / "thoughts.jsonl",
                presence_path=root / "presence.jsonl",
                sensorium_tick_seconds=0.1,
                presence_tick_seconds=2.0,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=MockProvider(),
            )
            events: list[tuple[str, str]] = []
            brain.activity_callback = lambda source, message: events.append((source, message))

            try:
                self.assertTrue(brain.start_thinking())
                import time

                time.sleep(0.4)
            finally:
                brain.stop_thinking()

            self.assertTrue(settings.awareness_state_path.exists())
            self.assertTrue(settings.awareness_journal_path.exists())
            self.assertTrue(settings.sensorium_state_path.exists())
            self.assertIn("awareness", [source for source, _message in events])

    def test_project_context_emits_selected_file_activity(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            (package / "brain.py").write_text("class NovaBrain: pass\n", encoding="utf-8")
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                system_root_path=root,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )
            events: list[tuple[str, str]] = []
            brain.activity_callback = lambda source, message: events.append((source, message))

            brain.chat_turn("kijk je code na")

        project_file_events = [message for source, message in events if source == "project-files"]
        self.assertTrue(project_file_events)
        self.assertIn("Nova_ai/brain.py", project_file_events[-1])

    def test_project_input_adds_work_rule_for_project_questions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            package = root / "Nova_ai"
            package.mkdir()
            (package / "brain.py").write_text("class NovaBrain: pass\n", encoding="utf-8")
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                system_root_path=root,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )

            brain.chat_turn("kijk je code na")

            self.assertIn("Werkregel voor deze projectvraag", provider.user_input)
            self.assertIn("geef een concrete technische observatie", provider.user_input)

    def test_brain_seeds_curated_memory_on_startup(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings = Settings(memory_path=Path(temp_dir) / "memory.sqlite3")
            memory = MemoryStore(settings.memory_path)

            NovaBrain(settings=settings, memory=memory, provider=MockProvider())

            keys = {item.key for item in memory.list_memories(limit=50)}
            self.assertIn("nova:identity", keys)
            self.assertIn("abel:communication", keys)

    def test_sleep_mode_uses_local_maintenance_without_provider_calls(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            provider = CapturingProvider()
            settings = Settings(
                memory_path=root / "memory.sqlite3",
                sleep_state_path=root / "sleep.json",
                sleep_log_path=root / "sleep.jsonl",
                sleep_tick_seconds=600,
            )
            brain = NovaBrain(
                settings=settings,
                memory=MemoryStore(settings.memory_path),
                provider=provider,
            )

            try:
                sleep_answer = brain.chat_turn("Nova ga slapen").answer
                sleeping_answer = brain.chat_turn("hoi nova").answer
                wake_answer = brain.chat_turn("Nova word wakker").answer
                brain.chat_turn("hoi")
            finally:
                brain.stop_thinking()

            self.assertEqual(sleep_answer, "ok")
            self.assertEqual(sleeping_answer, "ok")
            self.assertEqual(wake_answer, "ok")
            self.assertEqual(provider.calls, 4)
            self.assertTrue(
                any("Runtime control-event:" in user_input for user_input in provider.user_inputs)
            )


if __name__ == "__main__":
    unittest.main()
