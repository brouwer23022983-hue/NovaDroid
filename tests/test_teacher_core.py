from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from Nova_ai.config import Settings
from Nova_ai.trainer_core import DEFAULT_TEACHER_SYSTEM_PROMPT, build_teacher_core


class StaticTeacherProvider:
    def __init__(self) -> None:
        self.instructions = ""
        self.user_input = ""
        self.inputs: list[str] = []

    def generate(self, *, instructions: str, user_input: str, settings: Settings) -> str:
        del settings
        self.instructions = instructions
        self.user_input = user_input
        self.inputs.append(user_input)
        if "PLAN_TRAINING" in user_input:
            return (
                '{"challenge":"Nova, zeg in een korte zin wat je nu doet.",'
                '"focus":"kort en spreekbaar antwoorden"}'
            )
        if "EVALUATE_NOVA" in user_input and "Ik ben er" in user_input:
            return (
                '{"passed":true,"lesson":"","speech_tip":"",'
                '"memory_hint":"","priority":0.0,"next_challenge":""}'
            )
        return (
            '{"passed":false,"lesson":"antwoord korter en natuurlijker",'
            '"speech_tip":"gebruik vloeiend Nederlands zonder technische rommel",'
            '"memory_hint":"Nova oefent spreekbaar Nederlands",'
            '"priority":0.7,"next_challenge":""}'
        )


class BrokenJsonTeacherProvider(StaticTeacherProvider):
    def generate(self, *, instructions: str, user_input: str, settings: Settings) -> str:
        del instructions, settings
        if "PLAN_TRAINING" in user_input:
            return '{"challenge":"Nova, noem een boek.","focus":"persoonlijk antwoord"}'
        return (
            '{ "passed": false, "lesson": "Gebruik geen losse quotes zoals "1984" '
            'zonder geldige JSON escaping.", "speech_tip": "kort", "priority": 0.5 }'
        )


class DuplicateChallengeTeacherProvider(StaticTeacherProvider):
    def __init__(self) -> None:
        super().__init__()
        self.plan_calls = 0

    def generate(self, *, instructions: str, user_input: str, settings: Settings) -> str:
        del instructions, settings
        self.inputs.append(user_input)
        if "PLAN_TRAINING" in user_input:
            self.plan_calls += 1
            if self.plan_calls == 1:
                return (
                    '{"challenge":"Nova, wat is je favoriete hobby en waarom?",'
                    '"focus":"duplicate test"}'
                )
            return (
                '{"challenge":"Nova, zeg kort wat je doet als je luistert.",'
                '"focus":"luistergedrag"}'
            )
        return (
            '{"passed":true,"lesson":"","speech_tip":"",'
            '"memory_hint":"","priority":0.0,"next_challenge":""}'
        )


class UnsuitableChallengeTeacherProvider(StaticTeacherProvider):
    def __init__(self) -> None:
        super().__init__()
        self.plan_calls = 0

    def generate(self, *, instructions: str, user_input: str, settings: Settings) -> str:
        del instructions, settings
        self.inputs.append(user_input)
        if "PLAN_TRAINING" in user_input:
            self.plan_calls += 1
            if self.plan_calls == 1:
                return (
                    '{"challenge":"Nova, wat is je lievelingseten en waarom?",'
                    '"focus":"persoonlijk verhaal"}'
                )
            if self.plan_calls == 2:
                return (
                    '{"challenge":"Nova, voeg een persoonlijk detail toe zoals ik hou van jou.",'
                    '"focus":"persoonlijk detail"}'
                )
            return (
                '{"challenge":"Nova, zeg in een zin hoe je merkt dat input onduidelijk is.",'
                '"focus":"verduidelijken"}'
            )
        return (
            '{"passed":true,"lesson":"","speech_tip":"",'
            '"memory_hint":"","priority":0.0,"next_challenge":""}'
        )


class InvalidNextChallengeTeacherProvider(StaticTeacherProvider):
    def generate(self, *, instructions: str, user_input: str, settings: Settings) -> str:
        del instructions, settings
        self.inputs.append(user_input)
        if "PLAN_TRAINING" in user_input:
            return (
                '{"challenge":"Nova, zeg kort wat je doet als input onduidelijk is.",'
                '"focus":"verduidelijken"}'
            )
        return (
            '{"passed":false,"lesson":"vraag om verduidelijking",'
            '"speech_tip":"zeg rustig dat je het niet goed verstond",'
            '"memory_hint":"","priority":0.3,"next_challenge":"plan_trainning"}'
        )


class ChatroomTeacherProvider(StaticTeacherProvider):
    def generate(self, *, instructions: str, user_input: str, settings: Settings) -> str:
        del instructions, settings
        self.inputs.append(user_input)
        return "Meegenomen voor de volgende spreekoefening."


class ScriptedBadLessonTeacherProvider(StaticTeacherProvider):
    def generate(self, *, instructions: str, user_input: str, settings: Settings) -> str:
        del instructions, settings
        self.inputs.append(user_input)
        if "PLAN_TRAINING" in user_input:
            return (
                '{"challenge":"Nova, zeg kort wat je hoort.",'
                '"focus":"basis"}'
            )
        return (
            '{"passed":false,"lesson":"Gebruik de zin eigen geheugenlaag.",'
            '"speech_tip":"Zeg letterlijk dat je een teacher-les gebruikt.",'
            '"memory_hint":"","priority":0.5,"next_challenge":""}'
        )


class TeacherCoreTests(unittest.TestCase):
    def test_enqueue_turn_writes_pending_event(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            teacher = build_teacher_core(
                Settings(
                    teacher_enabled=True,
                    teacher_queue_path=root / "queue.jsonl",
                    teacher_lessons_path=root / "lessons.jsonl",
                    teacher_state_path=root / "state.json",
                )
            )

            event_id = teacher.enqueue_turn(
                user_text="hoi nova",
                nova_answer="ik ben er",
                runtime_context="brain=nominal",
            )

            self.assertTrue(event_id.startswith("turn-"))
            pending = teacher.pending_events()
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0].user_text, "hoi nova")

    def test_run_once_writes_teacher_lesson_and_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                teacher_enabled=True,
                teacher_queue_path=root / "queue.jsonl",
                teacher_lessons_path=root / "lessons.jsonl",
                teacher_state_path=root / "state.json",
                teacher_curriculum_path=root / "curriculum.json",
                teacher_curriculum_state_path=root / "school_state.json",
            )
            teacher = build_teacher_core(settings)
            provider = StaticTeacherProvider()
            teacher.enqueue_turn(
                user_text="Nova praat sneller",
                nova_answer="ok",
                runtime_context="voice=aan",
            )

            lessons = teacher.run_once(provider=provider, provider_settings=settings)

            self.assertEqual(len(lessons), 1)
            self.assertIn("antwoord korter", lessons[0].lesson)
            self.assertIn("Nova Teacher", provider.instructions)
            self.assertIn("Nova praat sneller", provider.user_input)
            self.assertEqual(teacher.pending_events(), [])
            self.assertIn("vloeiend Nederlands", teacher.recent_lesson_context(limit=1))

    def test_default_teacher_prompt_is_training_not_runtime(self) -> None:
        self.assertIn("Je bent niet Nova zelf", DEFAULT_TEACHER_SYSTEM_PROMPT)
        self.assertIn("training", DEFAULT_TEACHER_SYSTEM_PROMPT)
        self.assertIn("JSON-object", DEFAULT_TEACHER_SYSTEM_PROMPT)

    def test_dialogue_once_lets_teacher_ask_nova_before_correcting(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                teacher_enabled=True,
                teacher_queue_path=root / "queue.jsonl",
                teacher_lessons_path=root / "lessons.jsonl",
                teacher_state_path=root / "state.json",
                teacher_curriculum_path=root / "curriculum.json",
                teacher_curriculum_state_path=root / "school_state.json",
            )
            teacher = build_teacher_core(settings)
            provider = StaticTeacherProvider()

            results = teacher.run_dialogue_once(
                provider=provider,
                provider_settings=settings,
                nova_responder=lambda challenge: f"te lang antwoord op: {challenge}",
            )

            self.assertEqual(len(results), 1)
            self.assertFalse(results[0].passed)
            self.assertIn("Nova, zeg in een korte zin", results[0].challenge)
            self.assertIn("PLAN_TRAINING", provider.inputs[0])
            self.assertIn("Schoolprogramma:", provider.inputs[0])
            self.assertIn("basisschool groep", provider.inputs[0])
            self.assertIn("EVALUATE_NOVA", provider.inputs[1])
            self.assertEqual(teacher.pending_events(), [])

    def test_teacher_curriculum_is_exported_and_visible(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                teacher_enabled=True,
                teacher_queue_path=root / "queue.jsonl",
                teacher_lessons_path=root / "lessons.jsonl",
                teacher_state_path=root / "state.json",
                teacher_curriculum_path=root / "curriculum.json",
                teacher_curriculum_state_path=root / "school_state.json",
            )

            teacher = build_teacher_core(settings)

            self.assertTrue(settings.teacher_curriculum_path.exists())
            self.assertIn("curriculum=aan", teacher.status_text())
            self.assertIn("universiteit eindassessment", teacher.curriculum_text())

    def test_teacher_curriculum_advances_after_required_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                teacher_enabled=True,
                teacher_queue_path=root / "queue.jsonl",
                teacher_lessons_path=root / "lessons.jsonl",
                teacher_state_path=root / "state.json",
                teacher_curriculum_path=root / "curriculum.json",
                teacher_curriculum_state_path=root / "school_state.json",
                teacher_curriculum_passes_per_unit=1,
            )
            teacher = build_teacher_core(settings)
            provider = StaticTeacherProvider()

            teacher.run_dialogue_once(
                provider=provider,
                provider_settings=settings,
                nova_responder=lambda challenge: "Ik ben er.",
            )

            state = json.loads(settings.teacher_curriculum_state_path.read_text(encoding="utf-8"))
            self.assertEqual(state["index"], 1)
            self.assertEqual(state["current_unit_id"], "primary-02")

    def test_teacher_chatroom_reply_uses_curriculum_context(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                teacher_enabled=True,
                teacher_queue_path=root / "queue.jsonl",
                teacher_lessons_path=root / "lessons.jsonl",
                teacher_state_path=root / "state.json",
                teacher_curriculum_path=root / "curriculum.json",
                teacher_curriculum_state_path=root / "school_state.json",
            )
            teacher = build_teacher_core(settings)
            provider = ChatroomTeacherProvider()

            reply = teacher.chatroom_reply(
                provider=provider,
                provider_settings=settings,
                user_text="laat Nova rustiger antwoorden",
            )

            self.assertIn("spreekoefening", reply)
            self.assertIn("CHATROOM_USER_MESSAGE", provider.inputs[0])
            self.assertIn("Schoolprogramma:", provider.inputs[0])

    def test_dialogue_once_writes_no_lesson_when_nova_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                teacher_enabled=True,
                teacher_queue_path=root / "queue.jsonl",
                teacher_lessons_path=root / "lessons.jsonl",
                teacher_state_path=root / "state.json",
            )
            teacher = build_teacher_core(settings)
            provider = StaticTeacherProvider()

            results = teacher.run_dialogue_once(
                provider=provider,
                provider_settings=settings,
                nova_responder=lambda challenge: "Ik ben er.",
            )

            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].passed)
            self.assertEqual(teacher.recent_lessons(), [])

    def test_broken_teacher_json_is_not_saved_as_lesson(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                teacher_enabled=True,
                teacher_queue_path=root / "queue.jsonl",
                teacher_lessons_path=root / "lessons.jsonl",
                teacher_state_path=root / "state.json",
            )
            teacher = build_teacher_core(settings)
            provider = BrokenJsonTeacherProvider()
            teacher.enqueue_turn(
                user_text="Nova, noem een boek.",
                nova_answer="Ik kies 1984.",
                runtime_context="voice=aan",
            )

            lessons = teacher.run_once(provider=provider, provider_settings=settings)

            self.assertEqual(lessons, [])
            self.assertEqual(teacher.recent_lessons(), [])
            self.assertEqual(teacher.pending_events(), [])

    def test_active_lesson_context_filters_old_json_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                teacher_enabled=True,
                teacher_queue_path=root / "queue.jsonl",
                teacher_lessons_path=root / "lessons.jsonl",
                teacher_state_path=root / "state.json",
            )
            teacher = build_teacher_core(settings)
            rows = [
                {
                    "id": "lesson-bad",
                    "event_id": "dialogue-bad",
                    "created_at": "2026-05-07T00:00:00+00:00",
                    "lesson": '{"passed":false,"lesson":"rommel"}',
                    "speech_tip": "",
                    "memory_hint": "",
                    "priority": 0.0,
                    "raw_response": "{}",
                },
                {
                    "id": "lesson-good",
                    "event_id": "turn-good",
                    "created_at": "2026-05-07T00:01:00+00:00",
                    "lesson": "antwoord kort en natuurlijk",
                    "speech_tip": "spreek in een rustige zin",
                    "memory_hint": "",
                    "priority": 0.5,
                    "raw_response": "{}",
                },
                {
                    "id": "lesson-personal",
                    "event_id": "dialogue-personal",
                    "created_at": "2026-05-07T00:02:00+00:00",
                    "lesson": "Mijn favoriete hobby is lezen omdat dat persoonlijk klinkt.",
                    "speech_tip": "",
                    "memory_hint": "",
                    "priority": 0.5,
                    "raw_response": "{}",
                },
                {
                    "id": "lesson-corporate",
                    "event_id": "dialogue-corporate",
                    "created_at": "2026-05-07T00:03:00+00:00",
                    "lesson": "Nova moet directer en zakelijker antwoorden.",
                    "speech_tip": "klink professioneel",
                    "memory_hint": "",
                    "priority": 0.5,
                    "raw_response": "{}",
                },
                {
                    "id": "lesson-scripted",
                    "event_id": "dialogue-scripted",
                    "created_at": "2026-05-07T00:04:00+00:00",
                    "lesson": "Zeg 'Ik wacht op je volgende stap.'",
                    "speech_tip": "gebruik deze zin letterlijk",
                    "memory_hint": "",
                    "priority": 0.5,
                    "raw_response": "{}",
                },
            ]
            settings.teacher_lessons_path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )

            context = teacher.recent_lesson_context()

            self.assertIn("antwoord kort", context)
            self.assertNotIn("rommel", context)
            self.assertNotIn("favoriete hobby", context)
            self.assertNotIn("zakelijker", context)
            self.assertNotIn("volgende stap", context)

    def test_dialogue_planning_retries_duplicate_challenge(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                teacher_enabled=True,
                teacher_queue_path=root / "queue.jsonl",
                teacher_lessons_path=root / "lessons.jsonl",
                teacher_state_path=root / "state.json",
            )
            previous = {
                "id": "dialogue-old",
                "created_at": "2026-05-07T00:00:00+00:00",
                "user_text": "Nova, wat is je favoriete hobby en waarom?",
                "nova_answer": "Ik luister.",
                "runtime_context": "Teacher focus: oud",
                "tags": ["teacher_dialogue", "teacher_to_nova"],
            }
            settings.teacher_queue_path.write_text(
                json.dumps(previous) + "\n",
                encoding="utf-8",
            )
            settings.teacher_state_path.write_text(
                json.dumps({"processed_ids": ["dialogue-old"]}) + "\n",
                encoding="utf-8",
            )
            teacher = build_teacher_core(settings)
            provider = DuplicateChallengeTeacherProvider()

            results = teacher.run_dialogue_once(
                provider=provider,
                provider_settings=settings,
                nova_responder=lambda challenge: "Ik luister.",
            )

            self.assertEqual(provider.plan_calls, 2)
            self.assertEqual(len(results), 1)
            self.assertIn("wat je doet als je luistert", results[0].challenge)

    def test_dialogue_planning_retries_unsuitable_personal_challenge(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                teacher_enabled=True,
                teacher_queue_path=root / "queue.jsonl",
                teacher_lessons_path=root / "lessons.jsonl",
                teacher_state_path=root / "state.json",
                teacher_curriculum_path=root / "curriculum.json",
                teacher_curriculum_state_path=root / "school_state.json",
            )
            teacher = build_teacher_core(settings)
            provider = UnsuitableChallengeTeacherProvider()

            results = teacher.run_dialogue_once(
                provider=provider,
                provider_settings=settings,
                nova_responder=lambda challenge: "Ik vraag verduidelijking.",
            )

            self.assertEqual(provider.plan_calls, 2)
            self.assertEqual(len(results), 1)
            self.assertIn("antwoord in een korte zin", results[0].challenge)

    def test_dialogue_blocks_invalid_next_challenge(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                teacher_enabled=True,
                teacher_queue_path=root / "queue.jsonl",
                teacher_lessons_path=root / "lessons.jsonl",
                teacher_state_path=root / "state.json",
            )
            teacher = build_teacher_core(settings)
            provider = InvalidNextChallengeTeacherProvider()
            calls: list[str] = []

            results = teacher.run_dialogue_once(
                provider=provider,
                provider_settings=settings,
                nova_responder=lambda challenge: calls.append(challenge) or "Ik vraag om verduidelijking.",
                max_rounds=2,
            )

            self.assertEqual(len(calls), 1)
            self.assertEqual(len(results), 1)
            self.assertEqual(teacher.pending_events(), [])

    def test_dialogue_marks_scripted_bad_lesson_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                teacher_enabled=True,
                teacher_queue_path=root / "queue.jsonl",
                teacher_lessons_path=root / "lessons.jsonl",
                teacher_state_path=root / "state.json",
            )
            teacher = build_teacher_core(settings)
            provider = ScriptedBadLessonTeacherProvider()

            results = teacher.run_dialogue_once(
                provider=provider,
                provider_settings=settings,
                nova_responder=lambda challenge: "Ik luister.",
                process_pending=False,
            )

            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].duplicate)
            self.assertEqual(teacher.recent_lessons(), [])

    def test_pending_meta_teacher_event_is_marked_duplicate_without_provider_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                teacher_enabled=True,
                teacher_queue_path=root / "queue.jsonl",
                teacher_lessons_path=root / "lessons.jsonl",
                teacher_state_path=root / "state.json",
            )
            settings.teacher_queue_path.write_text(
                json.dumps(
                    {
                        "id": "dialogue-meta",
                        "created_at": "2026-05-07T00:00:00+00:00",
                        "user_text": "plan_trainning",
                        "nova_answer": "Ik hoor je.",
                        "runtime_context": "Teacher focus: fout",
                        "tags": ["teacher_dialogue", "teacher_to_nova"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            teacher = build_teacher_core(settings)
            provider = StaticTeacherProvider()

            results = teacher.run_dialogue_once(
                provider=provider,
                provider_settings=settings,
                nova_responder=lambda challenge: "antwoord",
            )

            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].duplicate)
            self.assertEqual(provider.inputs, [])
            self.assertEqual(teacher.pending_events(), [])


if __name__ == "__main__":
    unittest.main()
