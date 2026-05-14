from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import Settings
from .providers import AIProvider
from .teacher_curriculum import TeacherCurriculum


DEFAULT_TEACHER_SYSTEM_PROMPT = """
Je bent Nova Teacher. Je bent niet Nova zelf en je bestuurt geen hardware.
Je taak is Nova helpen beter Nederlands te praten en consistenter te reageren.
Je traint via dialoog: jij geeft Nova een oefenvraag, wacht op haar antwoord,
beoordeelt dat antwoord, en corrigeert alleen als dat nodig is.

Werkregels:
- geef training, geen live antwoord aan Abel;
- focus op spreekbaar Nederlands, natuurlijke zinsbouw, timing en begrip;
- corrigeer kort en concreet;
- verander Nova's identiteit niet;
- laat Nova geen verzonnen persoonlijke voorkeuren, hobby's, boeken, eten of biografie maken;
- vraag niet om romantische voorbeeldzinnen, liefdesverklaringen of verzonnen persoonlijke details;
- vraag niet hoe Nova zich voelt als dat geen concrete runtime-status of sensorstatus is;
- verzin geen objecten, kleuren, personen of kamer-details die Nova niet expliciet heeft waargenomen;
- train liever waarnemen, beurtwisseling, verduidelijken, kort antwoorden en systeembegrip;
- train geen zakelijke, corporate of professioneel-kille toon; Nova moet natuurlijk en persoonlijk klinken;
- geef geen motor-, servo-, pin- of hardwarecommando's;
- schrijf geen secrets, API keys of projectpad-rommel terug;
- maak lessen die Nova runtime lokaal kan gebruiken.
- herhaal geen lessen die al in recente teacher-lessons staan.
- train via het schoolprogramma: begin bij basisbegrip en bouw op naar kritisch redeneren;
- geef principes en oefeningen, geen vaste zinnen die Nova letterlijk moet blijven herhalen.

Als de taak PLAN_TRAINING is, geef uitsluitend een JSON-object:
{
  "challenge": "een korte oefenvraag aan Nova",
  "focus": "waarom deze oefening nuttig is"
}

Als de taak EVALUATE_NOVA is, geef uitsluitend een JSON-object:
{
  "passed": true,
  "lesson": "korte les voor Nova",
  "speech_tip": "hoe Nova dit vloeiender kan zeggen",
  "memory_hint": "optionele geheugenregel of lege string",
  "priority": 0.0,
  "next_challenge": "optionele vervolgvraag of lege string"
}

Als de taak CHATROOM_USER_MESSAGE is, geef uitsluitend gewone korte tekst als Teacher.
Antwoord alleen over Nova's training, curriculum, spraak of denk-oefening. Geen JSON.
""".strip()


@dataclass(frozen=True)
class TeacherEvent:
    id: str
    created_at: str
    user_text: str
    nova_answer: str
    runtime_context: str
    tags: tuple[str, ...]


@dataclass(frozen=True)
class TeacherLesson:
    id: str
    event_id: str
    created_at: str
    lesson: str
    speech_tip: str
    memory_hint: str
    priority: float
    raw_response: str

    def context_line(self) -> str:
        parts = []
        if self.lesson:
            parts.append(f"les={self.lesson}")
        if self.speech_tip:
            parts.append(f"spraak={self.speech_tip}")
        if self.memory_hint:
            parts.append(f"geheugen={self.memory_hint}")
        return "; ".join(parts)


@dataclass(frozen=True)
class TeacherDialogueResult:
    event_id: str
    challenge: str
    nova_answer: str
    passed: bool
    lesson: TeacherLesson | None
    duplicate: bool
    next_challenge: str

    def summary(self) -> str:
        state = "ok" if self.passed else "correctie"
        if self.duplicate:
            state = "duplicate genegeerd"
        lesson = self.lesson.context_line() if self.lesson else "geen nieuwe les"
        return f"{state}: teacher vroeg '{_short(self.challenge, 90)}' | Nova: '{_short(self.nova_answer, 90)}' | {lesson}"


class TeacherCore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.curriculum = TeacherCurriculum(settings)
        self.curriculum.ensure_exported()

    def enqueue_turn(
        self,
        *,
        user_text: str,
        nova_answer: str,
        runtime_context: str = "",
        tags: tuple[str, ...] = (),
    ) -> str:
        if not self.settings.teacher_enabled:
            return ""
        event = TeacherEvent(
            id=f"turn-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}",
            created_at=_now(),
            user_text=_short(user_text, 1600),
            nova_answer=_short(nova_answer, 1600),
            runtime_context=_short(runtime_context, 2600),
            tags=tuple(tags),
        )
        _append_jsonl(self.settings.teacher_queue_path, _event_to_dict(event))
        return event.id

    def status_text(self) -> str:
        processed = set(_read_state(self.settings.teacher_state_path).get("processed_ids", []))
        events = self.pending_events()
        lessons = self.recent_lessons(limit=5)
        provider = self.settings.teacher_provider
        autonomy = "aan" if self.settings.teacher_autonomy_enabled else "uit"
        return (
            f"teacher=aan, provider={provider}, pending={len(events)}, "
            f"processed={len(processed)}, lessons={len(lessons)}, dialogue=aan, autonomie={autonomy}, "
            f"curriculum={'aan' if self.settings.teacher_curriculum_enabled else 'uit'}, "
            f"queue={self.settings.teacher_queue_path}"
        )

    def pending_events(self, *, limit: int | None = None) -> list[TeacherEvent]:
        processed = set(_read_state(self.settings.teacher_state_path).get("processed_ids", []))
        events: list[TeacherEvent] = []
        for payload in _read_jsonl(self.settings.teacher_queue_path):
            event = _event_from_dict(payload)
            if event is None or event.id in processed:
                continue
            events.append(event)
            if limit is not None and len(events) >= limit:
                break
        return events

    def recent_lessons(self, *, limit: int | None = None) -> list[TeacherLesson]:
        lessons: list[TeacherLesson] = []
        for payload in _read_jsonl(self.settings.teacher_lessons_path):
            lesson = _lesson_from_dict(payload)
            if lesson:
                lessons.append(lesson)
        if limit is not None:
            lessons = lessons[-limit:]
        return lessons

    def recent_lesson_context(self, *, limit: int | None = None) -> str:
        lessons = _active_lessons(self.recent_lessons(limit=None))
        if limit is not None:
            lessons = lessons[-limit:]
        lines = [lesson.context_line() for lesson in lessons if lesson.context_line()]
        return "\n".join(f"- {line}" for line in lines)

    def lessons_text(self, *, limit: int = 10) -> str:
        lessons = _active_lessons(self.recent_lessons(limit=None))
        lessons = lessons[-limit:]
        if not lessons:
            return "Nog geen teacher-lessons."
        return "\n".join(
            f"{lesson.created_at} {lesson.event_id}: {lesson.context_line()}"
            for lesson in lessons
        )

    def recent_challenges(self, *, limit: int = 12) -> list[str]:
        challenges: list[str] = []
        for payload in _read_jsonl(self.settings.teacher_queue_path):
            event = _event_from_dict(payload)
            if event is None:
                continue
            if "teacher_dialogue" not in event.tags:
                continue
            if event.user_text:
                challenges.append(event.user_text)
        return challenges[-limit:]

    def run_once(
        self,
        *,
        provider: AIProvider,
        provider_settings: Settings,
        max_items: int | None = None,
    ) -> list[TeacherLesson]:
        amount = max_items if max_items is not None else self.settings.teacher_max_items_per_run
        events = self.pending_events(limit=max(1, amount))
        if not events:
            return []

        lessons: list[TeacherLesson] = []
        state = _read_state(self.settings.teacher_state_path)
        processed = list(state.get("processed_ids", []))
        for event in events:
            evaluation = self._evaluate_event(
                event=event,
                provider=provider,
                provider_settings=provider_settings,
            )
            lesson = evaluation.lesson
            if lesson and not evaluation.passed and not evaluation.duplicate:
                _append_jsonl(self.settings.teacher_lessons_path, _lesson_to_dict(lesson))
                lessons.append(lesson)
            self.curriculum.record_result(passed=evaluation.passed)
            processed.append(event.id)

        state["processed_ids"] = processed[-5000:]
        state["updated_at"] = _now()
        _write_json(self.settings.teacher_state_path, state)
        return lessons

    def run_dialogue_once(
        self,
        *,
        provider: AIProvider,
        provider_settings: Settings,
        nova_responder: Any,
        max_rounds: int = 2,
        process_pending: bool = True,
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> list[TeacherDialogueResult]:
        pending = self.pending_events(limit=1) if process_pending else []
        if pending:
            event = pending[0]
            if _should_skip_event(event):
                _notify_progress(progress_callback, "skip", "Teacher slaat een oude ongeschikte oefening over.")
                self._mark_processed(event.id)
                return [
                    TeacherDialogueResult(
                        event_id=event.id,
                        challenge=event.user_text,
                        nova_answer=event.nova_answer,
                        passed=False,
                        lesson=None,
                        duplicate=True,
                        next_challenge="",
                    )
                ]
            _notify_progress(progress_callback, "evaluate", "Teacher beoordeelt een openstaande Nova-beurt.")
            evaluation = self._evaluate_event(
                event=event,
                provider=provider,
                provider_settings=provider_settings,
            )
            self._mark_processed(event.id)
            if evaluation.lesson and not evaluation.passed and not evaluation.duplicate:
                _append_jsonl(self.settings.teacher_lessons_path, _lesson_to_dict(evaluation.lesson))
            self.curriculum.record_result(passed=evaluation.passed)
            return [evaluation]

        challenge, focus = self._plan_challenge(
            provider=provider,
            provider_settings=provider_settings,
            progress_callback=progress_callback,
        )
        results: list[TeacherDialogueResult] = []
        for round_index in range(max(1, max_rounds)):
            _notify_progress(progress_callback, "challenge", f"Teacher geeft oefening: {_short(challenge, 140)}")
            nova_answer = str(nova_responder(challenge)).strip()
            _notify_progress(progress_callback, "evaluate", "Teacher beoordeelt Nova's antwoord.")
            event = TeacherEvent(
                id=f"dialogue-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}",
                created_at=_now(),
                user_text=challenge,
                nova_answer=_short(nova_answer, 1600),
                runtime_context=f"Teacher focus: {focus}",
                tags=("teacher_dialogue", "teacher_to_nova", "curriculum"),
            )
            _append_jsonl(self.settings.teacher_queue_path, _event_to_dict(event))
            evaluation = self._evaluate_event(
                event=event,
                provider=provider,
                provider_settings=provider_settings,
            )
            self._mark_processed(event.id)
            if evaluation.lesson and not evaluation.passed and not evaluation.duplicate:
                _append_jsonl(self.settings.teacher_lessons_path, _lesson_to_dict(evaluation.lesson))
            self.curriculum.record_result(passed=evaluation.passed)
            results.append(evaluation)
            _notify_progress(
                progress_callback,
                "result",
                _teacher_result_progress_text(evaluation),
            )
            if evaluation.passed:
                break
            next_challenge = evaluation.next_challenge.strip()
            if (
                not next_challenge
                or round_index >= max_rounds - 1
                or _is_unsuitable_challenge(next_challenge)
                or _is_duplicate_text(next_challenge, self.recent_challenges(limit=24))
            ):
                break
            challenge = next_challenge
            focus = "vervolgcorrectie"
        return results

    def teacher_system_prompt(self) -> str:
        path = self.settings.teacher_system_prompt_path
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
        return DEFAULT_TEACHER_SYSTEM_PROMPT

    def _plan_challenge(
        self,
        *,
        provider: AIProvider,
        provider_settings: Settings,
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> tuple[str, str]:
        recent_lessons = self.recent_lesson_context(limit=8)
        recent_challenges = self.recent_challenges(limit=12)
        curriculum_context = self.curriculum.context_text()
        prompt_challenges = [
            challenge for challenge in recent_challenges if not _is_unsuitable_challenge(challenge)
        ]
        rejected = ""
        for _ in range(2):
            _notify_progress(progress_callback, "plan", "Teacher denkt: volgende oefening kiezen.")
            raw = provider.generate(
                instructions=self.teacher_system_prompt(),
                user_input=_teacher_plan_input(
                    recent_lessons=recent_lessons,
                    recent_challenges=prompt_challenges,
                    curriculum_context=curriculum_context,
                    rejected_challenge=rejected,
                ),
                settings=provider_settings,
            ).strip()
            payload = _extract_json_object(raw) or {}
            challenge = str(payload.get("challenge", "")).strip()
            focus = str(payload.get("focus", "")).strip()
            if not challenge:
                rejected = "lege oefenvraag"
                _notify_progress(progress_callback, "reject", "Teacher-plan was leeg; opnieuw proberen.")
                continue
            if _is_duplicate_text(challenge, recent_challenges) or _is_unsuitable_challenge(challenge):
                rejected = challenge
                _notify_progress(progress_callback, "reject", f"Teacher-plan afgekeurd: {_short(challenge, 120)}")
                continue
            if not focus:
                focus = "basisantwoord: kort, duidelijk, spreekbaar Nederlands"
            _notify_progress(progress_callback, "planned", f"Teacher-plan klaar: {focus}")
            return _short(challenge, 400), _short(focus, 300)

        if self.settings.teacher_curriculum_enabled:
            _notify_progress(progress_callback, "fallback", "Teacher gebruikt curriculum-fallback.")
            return self.curriculum.planned_challenge(recent_challenges)
        _notify_progress(progress_callback, "fallback", "Teacher gebruikt basis-fallback.")
        return _fallback_challenge(recent_challenges)

    def curriculum_text(self) -> str:
        return self.curriculum.curriculum_text()

    def chatroom_reply(
        self,
        *,
        provider: AIProvider,
        provider_settings: Settings,
        user_text: str,
    ) -> str:
        raw = provider.generate(
            instructions=self.teacher_system_prompt(),
            user_input=_teacher_chatroom_input(
                user_text=user_text,
                curriculum_context=self.curriculum.context_text(),
                recent_lessons=self.recent_lesson_context(limit=5),
            ),
            settings=provider_settings,
        ).strip()
        return _clean_teacher_chatroom_reply(raw)

    def _evaluate_event(
        self,
        *,
        event: TeacherEvent,
        provider: AIProvider,
        provider_settings: Settings,
    ) -> TeacherDialogueResult:
        raw = provider.generate(
            instructions=self.teacher_system_prompt(),
            user_input=_teacher_evaluation_input(event, self.recent_lesson_context(limit=8)),
            settings=provider_settings,
        ).strip()
        payload = _extract_json_object(raw) or {}
        passed = _as_bool(payload.get("passed", False))
        lesson = _lesson_from_response(event=event, raw_response=raw)
        duplicate = self._is_duplicate_lesson(lesson)
        next_challenge = str(payload.get("next_challenge", "")).strip() if payload else ""
        if passed:
            lesson = None
            duplicate = False
        return TeacherDialogueResult(
            event_id=event.id,
            challenge=event.user_text,
            nova_answer=event.nova_answer,
            passed=passed,
            lesson=lesson,
            duplicate=duplicate,
            next_challenge=_short(next_challenge, 400),
        )

    def _is_duplicate_lesson(self, lesson: TeacherLesson) -> bool:
        if _looks_like_inactive_lesson(lesson):
            return True
        current = _lesson_fingerprint(lesson.context_line())
        if not current:
            return True
        for previous in self.recent_lessons(limit=12):
            previous_key = _lesson_fingerprint(previous.context_line())
            if not previous_key:
                continue
            if current == previous_key:
                return True
            overlap = _token_overlap(current, previous_key)
            if overlap >= 0.82:
                return True
        return False

    def _mark_processed(self, event_id: str) -> None:
        state = _read_state(self.settings.teacher_state_path)
        processed = list(state.get("processed_ids", []))
        if event_id not in processed:
            processed.append(event_id)
        state["processed_ids"] = processed[-5000:]
        state["updated_at"] = _now()
        _write_json(self.settings.teacher_state_path, state)


def build_teacher_core(settings: Settings) -> TeacherCore:
    return TeacherCore(settings)


def _notify_progress(
    progress_callback: Callable[[str, str], None] | None,
    phase: str,
    message: str,
) -> None:
    if not progress_callback:
        return
    try:
        progress_callback(phase, message)
    except Exception:
        pass


def _teacher_result_progress_text(result: TeacherDialogueResult) -> str:
    if result.duplicate:
        return "Teacher-uitkomst: oefening dubbel of ongeschikt."
    if result.passed:
        return "Teacher-uitkomst: Nova haalde deze stap."
    if result.lesson:
        return f"Teacher-uitkomst: correctie nodig ({_short(result.lesson.context_line(), 160)})"
    return "Teacher-uitkomst: niet goed genoeg, geen bruikbare les opgeslagen."


def _teacher_plan_input(
    *,
    recent_lessons: str,
    recent_challenges: list[str],
    curriculum_context: str,
    rejected_challenge: str = "",
) -> str:
    rejected_text = ""
    if rejected_challenge:
        rejected_text = f"\nAfgekeurde duplicate oefenvraag:\n{rejected_challenge}\n"
    return f"""
PLAN_TRAINING

Kies zelf de volgende oefenvraag aan Nova. Geen herhaling.

Recente teacher-lessons:
{recent_lessons or "geen"}

Recente oefenvragen:
{_bullet_lines(recent_challenges) or "geen"}
{rejected_text}

Schoolprogramma:
{curriculum_context}

Doel:
Kies een oefenvraag die past bij het schoolprogramma. Begin laag en bouw op.
Nova moet kort, rustig, natuurlijk Nederlands spreken, de vraag beter begrijpen,
sensorische context eerlijk gebruiken en vaste slogans vermijden.
Geen verzonnen favoriete hobby's, boeken, eten, biografie of persoonlijke voorkeuren.
Geen romantische voorbeeldzinnen, liefdesverklaringen of verzonnen persoonlijke details.
Geen subjectieve vragen zoals hoe Nova zich voelt; vraag liever naar status, waarneming of begrip.
Geen verzonnen visuele voorbeelden zoals objecten, kleuren of kamer-details.
Geen zakelijke of professioneel-kille toon.
""".strip()


def _teacher_evaluation_input(event: TeacherEvent, recent_lessons: str) -> str:
    return f"""
EVALUATE_NOVA

Teacher vroeg:
{event.user_text}

Nova antwoordde:
{event.nova_answer}

Runtime-context:
{event.runtime_context or "geen extra context"}

Tags:
{", ".join(event.tags) if event.tags else "geen"}

Recente teacher-lessons:
{recent_lessons or "geen"}

Beoordeel of Nova's antwoord goed genoeg is. Schrijf alleen een nieuwe les als het
antwoord inhoudelijk of taalkundig tekortschiet. Geen duplicaten.
""".strip()


def _teacher_chatroom_input(
    *,
    user_text: str,
    curriculum_context: str,
    recent_lessons: str,
) -> str:
    return f"""
CHATROOM_USER_MESSAGE

Abel zegt in de leerkamer:
{user_text}

Schoolprogramma:
{curriculum_context}

Recente actieve lessen:
{recent_lessons or "geen"}

Antwoord als Teacher in maximaal twee korte Nederlandse zinnen.
Geen vaste slogan, geen JSON, geen hardwarecommando's.
""".strip()


def _clean_teacher_chatroom_reply(raw: str) -> str:
    payload = _extract_json_object(raw)
    if payload:
        for key in ("reply", "answer", "message", "lesson", "speech_tip"):
            value = str(payload.get(key, "")).strip()
            if value:
                return _short(value, 700)
        return "Meegenomen voor de volgende oefenronde."
    cleaned = raw.strip().strip("`")
    return _short(cleaned or "Meegenomen voor de volgende oefenronde.", 700)


def _lesson_from_response(*, event: TeacherEvent, raw_response: str) -> TeacherLesson:
    payload = _extract_json_object(raw_response)
    if payload:
        lesson = str(payload.get("lesson", "")).strip()
    else:
        raw = raw_response.strip()
        lesson = "" if _looks_like_json(raw) else raw
    speech_tip = str(payload.get("speech_tip", "")).strip() if payload else ""
    memory_hint = str(payload.get("memory_hint", "")).strip() if payload else ""
    try:
        priority = float(payload.get("priority", 0.0)) if payload else 0.0
    except (TypeError, ValueError):
        priority = 0.0
    return TeacherLesson(
        id=f"lesson-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}",
        event_id=event.id,
        created_at=_now(),
        lesson=_short(lesson, 500),
        speech_tip=_short(speech_tip, 400),
        memory_hint=_short(memory_hint, 400),
        priority=max(0.0, min(priority, 1.0)),
        raw_response=_short(raw_response, 2200),
    )


def _looks_like_json(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith("{") or stripped.startswith("["):
        return True
    return stripped.startswith("```") and "{" in stripped


def _extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    candidates = [stripped]
    if "{" in stripped and "}" in stripped:
        candidates.append(stripped[stripped.find("{") : stripped.rfind("}") + 1])
    for candidate in candidates:
        try:
            loaded = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict):
            return loaded
    return None


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "ja", "ok", "passed", "goed"}
    return False


def _event_to_dict(event: TeacherEvent) -> dict[str, Any]:
    return {
        "id": event.id,
        "created_at": event.created_at,
        "user_text": event.user_text,
        "nova_answer": event.nova_answer,
        "runtime_context": event.runtime_context,
        "tags": list(event.tags),
    }


def _event_from_dict(payload: dict[str, Any]) -> TeacherEvent | None:
    event_id = str(payload.get("id", "")).strip()
    if not event_id:
        return None
    return TeacherEvent(
        id=event_id,
        created_at=str(payload.get("created_at", "")),
        user_text=str(payload.get("user_text", "")),
        nova_answer=str(payload.get("nova_answer", "")),
        runtime_context=str(payload.get("runtime_context", "")),
        tags=tuple(str(item) for item in payload.get("tags", ()) if str(item).strip()),
    )


def _lesson_to_dict(lesson: TeacherLesson) -> dict[str, Any]:
    return {
        "id": lesson.id,
        "event_id": lesson.event_id,
        "created_at": lesson.created_at,
        "lesson": lesson.lesson,
        "speech_tip": lesson.speech_tip,
        "memory_hint": lesson.memory_hint,
        "priority": lesson.priority,
        "raw_response": lesson.raw_response,
    }


def _lesson_from_dict(payload: dict[str, Any]) -> TeacherLesson | None:
    lesson_id = str(payload.get("id", "")).strip()
    event_id = str(payload.get("event_id", "")).strip()
    if not lesson_id or not event_id:
        return None
    try:
        priority = float(payload.get("priority", 0.0))
    except (TypeError, ValueError):
        priority = 0.0
    return TeacherLesson(
        id=lesson_id,
        event_id=event_id,
        created_at=str(payload.get("created_at", "")),
        lesson=str(payload.get("lesson", "")),
        speech_tip=str(payload.get("speech_tip", "")),
        memory_hint=str(payload.get("memory_hint", "")),
        priority=priority,
        raw_response=str(payload.get("raw_response", "")),
    )


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _read_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"processed_ids": []}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"processed_ids": []}
    if not isinstance(payload, dict):
        return {"processed_ids": []}
    processed = payload.get("processed_ids", [])
    if not isinstance(processed, list):
        payload["processed_ids"] = []
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _short(text: str, limit: int) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _bullet_lines(items: list[str]) -> str:
    return "\n".join(f"- {_short(item, 180)}" for item in items if str(item).strip())


def _lesson_fingerprint(text: str) -> str:
    lowered = text.lower()
    lowered = re.sub(r"[^a-z0-9à-ÿ]+", " ", lowered)
    tokens = [token for token in lowered.split() if len(token) >= 3]
    return " ".join(tokens[:80])


def _token_overlap(left: str, right: str) -> float:
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / max(1, min(len(left_tokens), len(right_tokens)))


def _is_duplicate_text(text: str, previous_items: list[str]) -> bool:
    current = _lesson_fingerprint(text)
    if not current:
        return True
    for previous in previous_items:
        previous_key = _lesson_fingerprint(previous)
        if not previous_key:
            continue
        if current == previous_key or _token_overlap(current, previous_key) >= 0.72:
            return True
    return False


def _is_unsuitable_challenge(text: str) -> bool:
    lowered = text.lower()
    blocked = (
        "favoriet",
        "lievelings",
        "hobby",
        "boek",
        "eten",
        "biografie",
        "persoonlijke voorkeur",
        "persoonlijk",
        "persoonlijk detail",
        "persoonlijke details",
        "hou van",
        "houd van",
        "ik hou",
        "ik houd",
        "liefde",
        "romantisch",
        "hoe voel je",
        "voel je je",
        "hoe voelt",
        "gevoel",
        "zakelijk",
        "professioneel",
        "corporate",
        "plan_training",
        "plan_trainning",
        "evaluate_nova",
        "json",
        "teacher",
        "training",
        "trainning",
    )
    return any(term in lowered for term in blocked)


def _should_skip_event(event: TeacherEvent) -> bool:
    if "teacher_dialogue" not in event.tags:
        return False
    return _is_unsuitable_challenge(event.user_text)


def _looks_like_inactive_lesson(lesson: TeacherLesson) -> bool:
    lowered = lesson.context_line().lower()
    blocked = (
        "mijn favoriete",
        "favoriete hobby",
        "favoriete boek",
        "lievelingseten",
        "pizza",
        "1984",
        "persoonlijke verhalen",
        "persoonlijker",
        "persoonlijks",
        "persoonlijk detail",
        "persoonlijke details",
        "zakelijk",
        "zakelijker",
        "professioneel",
        "corporate",
        "blauwe stoel",
        "witte muur",
        "verzin",
        "verzonnen",
        "objecten, kleuren",
        "teacher-les",
        "geheugenlaag",
        "kleinste nuttige",
        "wacht op je volgende stap",
        "kun je je vraag",
        "zeg '",
        "bijvoorbeeld:",
    )
    return any(term in lowered for term in blocked)


def _fallback_challenge(recent_challenges: list[str]) -> tuple[str, str]:
    candidates = [
        (
            "Nova, antwoord in een korte rustige Nederlandse zin: waar ben je nu mee bezig?",
            "basisantwoord: kort, duidelijk, spreekbaar Nederlands",
        ),
        (
            "Nova, leg in een zin uit wat je doet als je Abel niet goed verstaat.",
            "herstelgedrag bij onduidelijke input",
        ),
        (
            "Nova, zeg in een natuurlijke zin dat je eerst luistert en daarna pas antwoordt.",
            "rustige beurtwisseling in spraak",
        ),
        (
            "Nova, vat deze opdracht in een korte zin samen: luister, begrijp, antwoord rustig.",
            "taalbegrip en korte samenvatting",
        ),
    ]
    for challenge, focus in candidates:
        if not _is_duplicate_text(challenge, recent_challenges):
            return challenge, focus
    return candidates[0]


def _active_lessons(lessons: list[TeacherLesson]) -> list[TeacherLesson]:
    active: list[TeacherLesson] = []
    seen: set[str] = set()
    for lesson in lessons:
        if lesson.event_id.startswith("auto-"):
            continue
        if _looks_like_json(lesson.lesson):
            continue
        if _looks_like_inactive_lesson(lesson):
            continue
        key = _lesson_fingerprint(lesson.context_line())
        if not key or key in seen:
            continue
        if any(_token_overlap(key, previous) >= 0.82 for previous in seen):
            continue
        seen.add(key)
        active.append(lesson)
    return active
