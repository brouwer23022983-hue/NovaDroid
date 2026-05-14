from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Callable

from nova_core.awareness import AwarenessCore
from nova_core.awareness.adapters import receive_user_message
from nova_core.awareness.models import NovaEvent

from .attention_core import AttentionCore
from .android_brain_core import AndroidBrainCore
from .awareness_pulse_core import build_awareness_pulse
from .autonomy_core import build_autonomy_core
from .awareness_bridge import input_event_to_awareness_event, should_forward_to_awareness
from .chatgpt_bridge_core import (
    CHATGPT_BRIDGE_PERMISSION_KEY,
    CHATGPT_BRIDGE_PROTOCOL_KEY,
    build_chatgpt_bridge_core,
    seed_chatgpt_bridge_memory,
)
from .conscious_workspace_core import build_conscious_workspace_core
from .config import Settings
from .continuity_core import build_continuity_context, seed_memory_store
from .cognitive_core import build_cognitive_core
from .drive_value_core import build_drive_value_core
from .input_event_core import InputEvent, build_input_event
from .llm_cognition_core import memory_candidates, parse_llm_cognition
from .live_stream_core import build_live_stream_bus
from .input_regulator_core import build_input_regulator_core
from .llm_introspection_core import build_llm_introspection_core
from .memory import MemoryItem, MemoryStore
from .module_core import NovaModuleCore, build_module_seed_context
from .neural_core import build_neural_core
from .neuro_brain_core import build_neuro_brain_core
from .perception_bus import PerceptionBus
from .presence_core import PresenceCore
from .project_context import (
    ProjectFileExcerpt,
    build_project_context,
    build_project_overview,
    read_requested_project_file_excerpt,
    selected_project_files,
)
from .providers import AIProvider, build_provider
from .sensorium_core import build_sensorium_core
from .sleep_core import SleepCore
from .subconscious_core import SubconsciousCore
from .system_core import build_system_core
from .text_input_processor import build_text_input_processor
from .thought_core import ThoughtCore
from .vision_live_core import build_vision_live_core
from .web_learning_core import (
    WEB_LEARNING_DRIVE_KEY,
    WEB_LEARNING_POLICY_KEY,
    build_web_learning_core,
    seed_web_learning_memory,
)


@dataclass(frozen=True)
class ChatResult:
    answer: str
    learned: list[MemoryItem]


@dataclass(frozen=True)
class VisualTeachingCandidate:
    kind: str
    label: str


ActivityCallback = Callable[[str, str], None]


class NovaBrain:
    def __init__(
        self,
        *,
        settings: Settings,
        memory: MemoryStore,
        provider: AIProvider,
    ) -> None:
        self.settings = settings
        self.memory = memory
        self.provider = provider
        self.memory.purge_training_artifacts()
        self.activity_callback: ActivityCallback | None = None
        self.awareness = AwarenessCore(
            state_path=settings.awareness_state_path,
            journal_path=settings.awareness_journal_path,
            seed_path=settings.awareness_seed_path,
        )
        self._awareness_stop_event = threading.Event()
        self._awareness_thread: threading.Thread | None = None
        self._awareness_modality_status: dict[str, str] = {}
        self._awareness_last_sensorium_event_at = 0.0
        self._awareness_last_reflection_at = 0.0
        self._sensorium_stop_event = threading.Event()
        self._sensorium_thread: threading.Thread | None = None
        self._sensorium_last_signature = ""
        self._sensorium_last_event_at = 0.0
        self._sensorium_last_state_write_at = 0.0
        self._sensorium_last_activity_at = 0.0
        self._live_stream_last_detail_signature = ""
        self._live_stream_last_detail_at = 0.0
        self._live_stream_last_write_at = 0.0
        self._vision_live_last_feed_signature = ""
        self._vision_live_last_feed_at = 0.0
        self._web_learning_lock = threading.Lock()
        self._web_learning_thread: threading.Thread | None = None
        self._web_learning_last_attempt_at = 0.0
        self._provider_lock = threading.Lock()
        self._llm_cognition_stop_event = threading.Event()
        self._llm_cognition_thread: threading.Thread | None = None
        self._llm_cognition_file_lock = threading.Lock()
        self._llm_cognition_last_error = ""
        self._llm_cognition_pause_until = 0.0
        self._autonomy_stop_event = threading.Event()
        self._autonomy_thread: threading.Thread | None = None
        self._reasoning_feed_lock = threading.Lock()
        self._reasoning_feed: list[dict[str, str]] = []
        self.text_input = build_text_input_processor(settings)
        self.input_regulator = build_input_regulator_core(settings)
        self.perception_bus = PerceptionBus(max_events=settings.perception_bus_max_events)
        self.live_stream = build_live_stream_bus(settings)
        self.web_learning = build_web_learning_core(settings, self.memory)
        self.chatgpt_bridge = build_chatgpt_bridge_core(settings, self.memory)
        self.conscious_workspace = build_conscious_workspace_core(settings, self.perception_bus)
        self.conscious_workspace.activity_callback = self._workspace_activity
        self.llm_introspection = build_llm_introspection_core(settings)
        self.attention = AttentionCore()
        self.neural_core = build_neural_core(settings)
        self.neural_core.purge_training_artifacts()
        self.neuro_brain = build_neuro_brain_core(settings)
        self.cognitive_core = build_cognitive_core(settings)
        self.drive_value = build_drive_value_core(settings)
        self.autonomy = build_autonomy_core(settings)
        self.modules = NovaModuleCore()
        self.android_brain = AndroidBrainCore(settings=settings)
        self.sensorium = build_sensorium_core(settings)
        self.vision_live = build_vision_live_core(settings)
        self.subconscious = SubconsciousCore(settings=settings)
        self.system = build_system_core(settings)
        self.thoughts = ThoughtCore(
            settings=settings,
            memory=memory,
            subconscious=self.subconscious,
            neural_core=self.neural_core,
            neural_activity_callback=self._neural_activity,
        )
        self.sleep = SleepCore(settings=settings, memory=memory)
        self.presence = PresenceCore(
            settings=settings,
            sensorium=self.sensorium,
            android_brain=self.android_brain,
            thoughts=self.thoughts,
            neural_core=self.neural_core,
            neural_activity_callback=self._neural_activity,
        )
        self.thoughts.event_callback = self._publish_perception
        self.presence.event_callback = self._publish_perception
        seed_memory_store(self.memory)
        seed_web_learning_memory(self.memory)
        seed_chatgpt_bridge_memory(self.memory)

    def chat_turn(self, user_text: str) -> ChatResult:
        self._pause_llm_cognition_for_user_input("chat")
        self._activity("input", _short(user_text, 120))
        self._record_reasoning_feed("type", user_text, kind="user_input")
        self.presence.notify_input(user_text)
        self._process_awareness_event(receive_user_message(user_text), label="user")
        self.memory.add_message("user", user_text)
        learned = self.memory.learn_from_user(user_text)
        learned.extend(self._learn_visual_binding_from_user(user_text))
        sleep_result = self._handle_sleep_turn(user_text, learned)
        if sleep_result:
            return sleep_result
        memories = self.memory.search_memories(user_text, limit=12)
        model_memories = _visible_runtime_memories(memories)
        self._activity("memory", f"learned={len(learned)}, relevant={len(memories)}")
        module_snapshot = self.modules.update(user_text)
        self._activity("modules", _one_line(module_snapshot.context_text(), 160))
        sensorium_snapshot = self.sensorium.capture_snapshot()
        self.sensorium.write_snapshot(sensorium_snapshot)
        self._publish_sensorium_events(sensorium_snapshot, trigger="chat_turn")
        self._publish_live_stream_from_sensorium(sensorium_snapshot, trigger="chat_turn")
        self._activity("sensorium", _one_line(sensorium_snapshot.context_text(), 180))
        self._sync_awareness_from_sensorium(sensorium_snapshot, force=True)
        android_brain_snapshot = self.android_brain.evaluate(
            user_text=user_text,
            module_snapshot=module_snapshot,
            sensorium_snapshot=sensorium_snapshot,
        )
        self.android_brain.write_snapshot(android_brain_snapshot)
        self._activity("brain", _one_line(android_brain_snapshot.context_text(), 180))
        presence_snapshot = self.presence.tick(trigger="chat_turn")
        if presence_snapshot:
            self._activity("presence", _one_line(presence_snapshot.context_text(), 180))
        drive_snapshot = self.drive_value.evaluate(
            user_text=user_text,
            memories=model_memories,
            module_snapshot=module_snapshot,
            sensorium_snapshot=sensorium_snapshot,
            awareness_context=self.awareness.get_state_summary(),
        )
        self.drive_value.write_snapshot(drive_snapshot)
        self._activity("drive", _one_line(drive_snapshot.context_text(), 220))

        text_event = self.text_input.process_text(user_text).event
        self._publish_perception(text_event)
        regulated_input = self.input_regulator.process(text_event)
        self._activity("regulator", _one_line(regulated_input.context_text(), 180))
        attention_decision = self.attention.evaluate(
            user_text=user_text,
            module_snapshot=module_snapshot,
            memories=model_memories,
        )
        self._activity("attention", attention_decision.context_text())
        exact_file_excerpt = read_requested_project_file_excerpt(self.settings, user_text)
        project_context_enabled = attention_decision.project_context
        project_context_broad = attention_decision.project_broad and exact_file_excerpt is None
        self._activity("project", attention_decision.context_text())
        project_files = selected_project_files(
            self.settings,
            user_text,
            force=project_context_enabled,
            broad=project_context_broad,
        )
        if project_files:
            self._activity(
                "project-files",
                json.dumps(
                    {
                        "action": "inspect",
                        "scope": "all" if project_context_broad else "focus",
                        "files": project_files,
                    },
                    ensure_ascii=False,
                ),
            )
        if exact_file_excerpt is not None:
            answer = _format_project_file_excerpt_answer(exact_file_excerpt)
            self._activity(
                "project-files",
                json.dumps(
                    {
                        "action": "read_excerpt",
                        "scope": "focus",
                        "file": exact_file_excerpt.rel_path,
                        "start_line": exact_file_excerpt.start_line,
                        "line_count": exact_file_excerpt.line_count,
                    },
                    ensure_ascii=False,
                ),
            )
            self._activity("answer", f"direct file excerpt {exact_file_excerpt.rel_path}")
            self.memory.add_message("assistant", answer)
            return ChatResult(answer=answer, learned=learned)
        neuro_snapshot = self.neuro_brain.process(
            (regulated_input,),
            sensorium_mode=sensorium_snapshot.mode,
            project_context_enabled=project_context_enabled,
            project_context_broad=project_context_broad,
        )
        self.neuro_brain.write_snapshot(neuro_snapshot)
        self._activity("neuro", _one_line(neuro_snapshot.context_text(), 180))
        neural_snapshot = self.neural_core.process(
            (regulated_input,),
            memories=model_memories,
        )
        self.neural_core.write_snapshot(neural_snapshot)
        self._activity("neural", _one_line(neural_snapshot.context_text(), 180))
        cognitive_snapshot = self.cognitive_core.process(
            user_text=user_text,
            memories=model_memories,
            module_snapshot=module_snapshot,
            sensorium_snapshot=sensorium_snapshot,
            android_brain_snapshot=android_brain_snapshot,
            attention_decision=attention_decision,
            neuro_snapshot=neuro_snapshot,
            neural_snapshot=neural_snapshot,
        )
        self.cognitive_core.write_snapshot(cognitive_snapshot)
        self._activity("cognitive", _one_line(cognitive_snapshot.context_text(), 220))
        self._publish_live_stream_from_cortex(
            drive_snapshot=drive_snapshot,
            cognitive_snapshot=cognitive_snapshot,
            android_brain_snapshot=android_brain_snapshot,
            trigger="chat_turn",
        )
        workspace_snapshot = self.conscious_workspace.tick(trigger="chat_turn")
        workspace_state = workspace_snapshot.context_text() if workspace_snapshot else ""
        if workspace_state:
            self._activity("workspace", _one_line(workspace_state, 220))
        autonomy_decision = self._refresh_autonomy_context(
            trigger="chat_turn",
            memories=model_memories,
            drive_snapshot=drive_snapshot,
            workspace_snapshot=workspace_snapshot,
            sensorium_snapshot=sensorium_snapshot,
        )
        if autonomy_decision:
            self._activity("autonomy", _one_line(autonomy_decision.context_text(), 220))
        llm_profile_state = self.llm_introspection.context_text()
        self._activity("llm", _one_line(llm_profile_state, 220))
        awareness_state = self._awareness_context_text()
        self._activity("model", f"generate start provider={self.settings.provider}")
        answer = self._generate_with_provider(
            instructions=self._instructions(),
            user_input=self._build_input(
                user_text,
                model_memories,
                module_snapshot.context_text(),
                sensorium_snapshot.context_text(),
                android_brain_snapshot.context_text(),
                presence_snapshot.context_text() if presence_snapshot else "",
                drive_snapshot.context_text(),
                awareness_state,
                neuro_snapshot.context_text(),
                neural_snapshot.context_text(),
                cognitive_snapshot.context_text(),
                workspace_state,
                llm_profile_state,
                include_project_context=project_context_enabled,
                project_context_broad=project_context_broad,
            ),
        ).strip()

        self._activity("answer", f"antwoord ontvangen chars={len(answer)}")
        self.memory.add_message("assistant", answer)
        return ChatResult(answer=answer, learned=learned)

    def _activity(self, source: str, message: str) -> None:
        callback = self.activity_callback
        if not callback:
            return
        try:
            callback(source, message)
        except Exception:
            pass

    def _generate_with_provider(
        self,
        *,
        instructions: str,
        user_input: str,
        settings: Settings | None = None,
    ) -> str:
        with self._provider_lock:
            return self.provider.generate(
                instructions=instructions,
                user_input=user_input,
                settings=settings or self.settings,
            )

    def switch_provider(self, provider_name: str) -> Settings:
        provider_name = _runtime_provider_name(provider_name)
        if provider_name == "openai" and not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY ontbreekt; API-modus kan niet aan.")

        fallback_provider = "local_server" if provider_name == "openai" else ""
        new_settings = replace(
            self.settings,
            provider=provider_name,
            fallback_provider=fallback_provider,
        )
        new_provider = build_provider(new_settings)
        with self._provider_lock:
            self.settings = new_settings
            self.provider = new_provider
            self.llm_introspection.settings = new_settings
            self.web_learning.settings = new_settings
            self.chatgpt_bridge.settings = new_settings
        self._activity("model", f"provider gewisseld naar {provider_name}")
        return new_settings

    def _neural_activity(self, snapshot: object) -> None:
        context_text = getattr(snapshot, "context_text", None)
        if not callable(context_text):
            return
        self._activity("neural", _one_line(context_text(), 180))

    def _learn_visual_binding_from_user(self, user_text: str) -> list[MemoryItem]:
        candidate = _extract_visual_teaching_candidate(user_text)
        if not candidate:
            return []

        visual_context = self._current_visual_context()
        confidence, reason = _abel_teacher_confidence(user_text, visual_context)
        if confidence < 0.75:
            self._activity(
                "visual-memory",
                f"blocked label={candidate.label}, abel_confidence={confidence:.2f}, reason={reason}",
            )
            return []

        if candidate.kind == "abel_identity":
            key = "nova:visual_identity:abel"
            value = _visual_memory_value(
                "Abel is de bevestigde persoon in de huidige live vision-context",
                visual_context,
                confidence,
            )
        else:
            key = f"nova:visual_object:{_memory_slug(candidate.label)}"
            value = _visual_memory_value(
                f"Abel leerde dat het huidige zichtbare object/patroon '{candidate.label}' is",
                visual_context,
                confidence,
            )

        item = self.memory.upsert_memory(key, value, "visual_teaching")
        self._activity("visual-memory", f"saved {item.key}, abel_confidence={confidence:.2f}")
        return [item]

    def _current_visual_context(self) -> dict[str, object]:
        context: dict[str, object] = {}
        try:
            preview = self.vision_live.latest_preview()
            context.update(
                {
                    "running": bool(preview.get("running")),
                    "available": bool(preview.get("available")),
                    "active_pattern_id": str(preview.get("active_pattern_id") or ""),
                    "active_pattern_label": str(preview.get("active_pattern_label") or ""),
                    "objects": tuple(preview.get("objects") or ()),
                    "frame_count": int(preview.get("frame_count", 0) or 0),
                }
            )
        except Exception as exc:
            self._activity("visual-memory", f"preview fout: {exc.__class__.__name__}: {exc}")

        try:
            path = self.settings.vision_live_state_path
            if path.exists():
                state = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(state, dict):
                    context["state"] = state
                    context.setdefault("running", bool(state.get("running")))
                    context.setdefault("available", bool(state.get("available")))
                    context.setdefault("active_pattern_id", str(state.get("active_pattern_id") or ""))
                    context.setdefault("active_pattern_label", str(state.get("active_pattern_label") or ""))
                    context.setdefault("frame_count", int(state.get("frame_count", 0) or 0))
        except Exception as exc:
            self._activity("visual-memory", f"state fout: {exc.__class__.__name__}: {exc}")

        return context

    def _workspace_activity(self, snapshot: object) -> None:
        context_text = getattr(snapshot, "context_text", None)
        if not callable(context_text):
            return
        self._activity("workspace", _one_line(context_text(), 220))

    def _publish_perception(self, event: InputEvent) -> None:
        cursor = 0
        try:
            cursor = self.perception_bus.publish(event)
        except Exception:
            pass
        self._publish_live_stream_from_event(event, cursor=cursor)
        self._bridge_perception_to_awareness(event)

    def _bridge_perception_to_awareness(self, event: InputEvent) -> None:
        if not self.settings.awareness_core_enabled:
            return
        if not should_forward_to_awareness(event):
            return
        try:
            awareness_event = input_event_to_awareness_event(event)
            self._process_awareness_event(awareness_event, label="perception")
        except Exception as exc:
            self._activity("awareness", f"bridge fout: {exc.__class__.__name__}: {exc}")

    def publish_hearing_progress(
        self,
        *,
        phase: str,
        rms: float,
        elapsed_seconds: float,
        peak: float = 0.0,
        zero_crossing_rate: float = 0.0,
        spectral_centroid_hz: float = 0.0,
        sound_present: bool = False,
        speech_like: bool = False,
        event_type: str = "silence",
        loudness: str = "silent",
    ) -> None:
        salience = max(0.02, min(0.75, float(rms) / 0.08))
        if phase in {"recording", "transcribing"}:
            salience = max(salience, 0.28)
        if sound_present:
            salience = max(salience, 0.18)
        if speech_like:
            salience = max(salience, 0.34)
        self._publish_perception(
            build_input_event(
                source="hearing",
                kind="sound_observation",
                payload={
                    "phase": phase,
                    "rms": float(rms),
                    "peak": float(peak),
                    "zero_crossing_rate": float(zero_crossing_rate),
                    "spectral_centroid_hz": float(spectral_centroid_hz),
                    "sound_present": bool(sound_present),
                    "speech_like": bool(speech_like),
                    "event_type": event_type,
                    "loudness": loudness,
                    "raw_audio_stored": False,
                    "elapsed_seconds": float(elapsed_seconds),
                },
                confidence=0.70,
                salience=salience,
                tags=("hearing", "microphone", "live", event_type),
            )
        )

    def publish_speech_transcript(self, text: str, *, kind: str = "transcript") -> None:
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            return
        self._pause_llm_cognition_for_user_input("speech")
        self._record_reasoning_feed("voice", cleaned, kind=kind)
        salience = 0.18 if kind == "background_transcript" else 0.52
        tags = ("speech", "background") if kind == "background_transcript" else ("speech", "request")
        self._publish_perception(
            build_input_event(
                source="speech",
                kind=kind,
                payload={"text": cleaned},
                confidence=0.76,
                salience=salience,
                tags=tags,
            )
        )

    def _vision_live_activity(self, source: str, message: str) -> None:
        lowered = message.lower()
        is_eye_signal = lowered.startswith("eye_signal")
        salience = _vision_activity_salience(message)
        signature = _vision_feed_signature(message)
        now = time.monotonic()
        should_record_feed = (
            salience >= 0.60
            or signature != self._vision_live_last_feed_signature
            or now - self._vision_live_last_feed_at >= 8.0
        )
        compact = _compact_vision_feed(message)
        if should_record_feed:
            self._vision_live_last_feed_signature = signature
            self._vision_live_last_feed_at = now
            self._record_reasoning_feed("live_feed", compact, kind="vision")
        if is_eye_signal:
            try:
                self.subconscious.add_observation(compact, source="vision_eye")
            except Exception as exc:
                self._activity("subconscious", f"vision fout: {exc.__class__.__name__}: {exc}")
        self._publish_perception(
            build_input_event(
                source="vision",
                kind="eye_signal" if is_eye_signal else "live_activity",
                payload={"text": message, "compact": compact},
                confidence=0.70,
                salience=salience,
                tags=("vision", "camera", "live", "eye") if is_eye_signal else ("vision", "camera", "live"),
            )
        )
        self._activity(source, message)
        self._maybe_start_web_learning(source)

    def _publish_sensorium_events(self, sensorium_snapshot: object, *, trigger: str) -> None:
        modalities = tuple(getattr(sensorium_snapshot, "modalities", ()))
        self._publish_perception(
            build_input_event(
                source="sensorium",
                kind="snapshot",
                payload={
                    "mode": getattr(sensorium_snapshot, "mode", ""),
                    "attention_focus": list(getattr(sensorium_snapshot, "attention_focus", ())),
                    "trigger": trigger,
                },
                confidence=0.76,
                salience=0.18,
                tags=("sensorium", "workspace"),
            )
        )
        for item in modalities:
            status = str(getattr(item, "status", "unknown"))
            key = str(getattr(item, "key", "sensorium"))
            self._publish_perception(
                build_input_event(
                    source=key,
                    kind=status,
                    payload={
                        "summary": str(getattr(item, "summary", "")),
                        "outputs": list(getattr(item, "outputs", ())),
                        "trigger": trigger,
                    },
                    confidence=float(getattr(item, "confidence", 0.5)),
                    salience=_sensorium_salience(key, status),
                    tags=("sensorium", key),
                )
            )

    def _publish_live_stream_from_event(self, event: InputEvent, *, cursor: int = 0) -> None:
        if not self.settings.live_stream_enabled:
            return
        try:
            signal = self.live_stream.publish_signal(
                source=event.source,
                kind=event.kind,
                payload={
                    "cursor": cursor,
                    "summary": event.summary(),
                    "payload": event.payload,
                },
                priority=event.salience,
                confidence=event.confidence,
                ttl_seconds=45.0,
                tags=event.tags + ("perception",),
            )
            if event.source == "hearing" and bool(event.payload.get("speech_like")):
                self.live_stream.publish_intent(
                    target="hearing",
                    action="listen_focus",
                    payload={"event_cursor": cursor, "reason": "speech_like"},
                    priority=max(0.62, event.salience),
                    confidence=event.confidence,
                    source_signal_id=signal.id,
                    tags=("hearing", "attention"),
                )
            if event.source in {"speech", "text_input"} and event.kind in {"transcript", "request", "user_input"}:
                self.live_stream.publish_intent(
                    target="attention",
                    action="focus",
                    payload={"event_cursor": cursor, "source": event.source},
                    priority=max(0.58, event.salience),
                    confidence=event.confidence,
                    source_signal_id=signal.id,
                    tags=("language", "attention"),
                )
        except Exception as exc:
            self._activity("live-stream", f"event fout: {exc.__class__.__name__}: {exc}")

    def _publish_live_stream_from_sensorium(self, sensorium_snapshot: object, *, trigger: str) -> None:
        if not self.settings.live_stream_enabled:
            return
        try:
            modalities = tuple(getattr(sensorium_snapshot, "modalities", ()))
            modality_status = {
                str(getattr(item, "key", "sensorium")): str(getattr(item, "status", "unknown"))
                for item in modalities
            }
            attention_focus = tuple(str(item) for item in getattr(sensorium_snapshot, "attention_focus", ()))
            main_signal = self.live_stream.publish_signal(
                source="sensorium",
                kind="snapshot",
                payload={
                    "mode": getattr(sensorium_snapshot, "mode", ""),
                    "attention_focus": list(attention_focus),
                    "modalities": modality_status,
                    "memory_packet": list(getattr(sensorium_snapshot, "memory_packet", ())[:6]),
                    "notes": list(getattr(sensorium_snapshot, "notes", ())),
                    "trigger": trigger,
                },
                priority=_live_sensorium_priority(sensorium_snapshot),
                confidence=0.78,
                ttl_seconds=20.0,
                tags=("sensorium", "live", trigger),
            )
            mode = str(getattr(sensorium_snapshot, "mode", ""))
            detail_signature = _sensorium_signature(sensorium_snapshot)
            now = time.monotonic()
            critical = mode == "safe_stop" or any(
                status in {"safe_stop", "critical", "hot", "error"}
                for status in modality_status.values()
            )
            detail_changed = detail_signature != self._live_stream_last_detail_signature
            detail_due = now - self._live_stream_last_detail_at >= 1.0
            emit_detail = critical or detail_changed or detail_due or trigger in {"chat_turn", "llm_cognition"}
            if not emit_detail:
                self._write_live_stream_state()
                return
            self._live_stream_last_detail_signature = detail_signature
            self._live_stream_last_detail_at = now
            for item in modalities:
                key = str(getattr(item, "key", "sensorium"))
                status = str(getattr(item, "status", "unknown"))
                salience = _sensorium_salience(key, status)
                if salience < 0.30 and status not in {"available", "configured", "detected", "near"}:
                    continue
                self.live_stream.publish_signal(
                    source=f"sensorium:{key}",
                    kind=status,
                    payload={
                        "summary": str(getattr(item, "summary", "")),
                        "outputs": list(getattr(item, "outputs", ())),
                        "trigger": trigger,
                    },
                    priority=salience,
                    confidence=float(getattr(item, "confidence", 0.5)),
                    ttl_seconds=20.0,
                    tags=("sensorium", key),
                )
            if mode == "safe_stop" or any(
                status in {"safe_stop", "critical", "hot", "error"}
                for status in modality_status.values()
            ):
                self.live_stream.publish_intent(
                    target="safety",
                    action="stop",
                    payload={"trigger": trigger, "mode": mode, "modalities": modality_status},
                    priority=0.96,
                    confidence=0.88,
                    source_signal_id=main_signal.id,
                    tags=("safety", "reflex"),
                )
            if "vision" in attention_focus or "world_model" in attention_focus:
                self.live_stream.publish_intent(
                    target="vision",
                    action="focus_search",
                    payload={"focus": list(attention_focus), "trigger": trigger},
                    priority=0.54,
                    confidence=0.74,
                    source_signal_id=main_signal.id,
                    tags=("vision", "attention"),
                )
            if "hearing" in attention_focus:
                self.live_stream.publish_intent(
                    target="hearing",
                    action="listen_focus",
                    payload={"focus": list(attention_focus), "trigger": trigger},
                    priority=0.52,
                    confidence=0.70,
                    source_signal_id=main_signal.id,
                    tags=("hearing", "attention"),
                )
            if "touch" in attention_focus or "proximity" in attention_focus:
                self.live_stream.publish_intent(
                    target="attention",
                    action="focus",
                    payload={"focus": list(attention_focus), "trigger": trigger},
                    priority=0.70,
                    confidence=0.78,
                    source_signal_id=main_signal.id,
                    tags=("body", "attention"),
                )
            if getattr(sensorium_snapshot, "memory_packet", ()):
                self.live_stream.publish_intent(
                    target="memory",
                    action="trace",
                    payload={"trigger": trigger, "packet": list(getattr(sensorium_snapshot, "memory_packet", ())[:3])},
                    priority=0.42,
                    confidence=0.64,
                    source_signal_id=main_signal.id,
                    tags=("memory", "sensorium"),
                )
            self._write_live_stream_state()
        except Exception as exc:
            self._activity("live-stream", f"sensorium fout: {exc.__class__.__name__}: {exc}")

    def _publish_live_stream_from_cortex(
        self,
        *,
        drive_snapshot: object | None,
        cognitive_snapshot: object | None,
        android_brain_snapshot: object | None,
        trigger: str,
    ) -> None:
        if not self.settings.live_stream_enabled:
            return
        try:
            gate = str(getattr(android_brain_snapshot, "action_gate", "") or "")
            if drive_snapshot is not None:
                drive_signal = self.live_stream.publish_signal(
                    source="drive_value",
                    kind="pressure",
                    payload={
                        "initiative_pressure": getattr(drive_snapshot, "initiative_pressure", 0.0),
                        "arousal_bias": getattr(drive_snapshot, "arousal_bias", 0.0),
                        "inhibition_bias": getattr(drive_snapshot, "inhibition_bias", 0.0),
                        "context": _short(getattr(drive_snapshot, "context_text", lambda: "")(), 420),
                        "trigger": trigger,
                    },
                    priority=float(getattr(drive_snapshot, "initiative_pressure", 0.0) or 0.0),
                    confidence=0.76,
                    ttl_seconds=60.0,
                    tags=("drive", "value", "cortex"),
                )
                if float(getattr(drive_snapshot, "initiative_pressure", 0.0) or 0.0) >= self.settings.live_stream_intent_threshold:
                    self.live_stream.publish_intent(
                        target="memory",
                        action="trace",
                        payload={"reason": "drive_threshold", "trigger": trigger},
                        priority=float(getattr(drive_snapshot, "initiative_pressure", 0.0) or 0.0),
                        confidence=0.72,
                        source_signal_id=drive_signal.id,
                        tags=("memory", "drive"),
                    )
            if cognitive_snapshot is not None:
                selected_action = str(getattr(cognitive_snapshot, "selected_action", "") or "")
                confidence = float(getattr(cognitive_snapshot, "confidence", 0.5) or 0.5)
                cognitive_signal = self.live_stream.publish_signal(
                    source="cognitive_core",
                    kind="selected_action",
                    payload={
                        "selected_action": selected_action,
                        "context": _short(getattr(cognitive_snapshot, "context_text", lambda: "")(), 480),
                        "trigger": trigger,
                    },
                    priority=confidence,
                    confidence=confidence,
                    ttl_seconds=60.0,
                    tags=("cognitive", "cortex"),
                )
                self._publish_intent_from_action_text(
                    selected_action,
                    source_signal_id=cognitive_signal.id,
                    gate=gate,
                    priority=confidence,
                    trigger=trigger,
                )
            if android_brain_snapshot is not None:
                self.live_stream.publish_signal(
                    source="android_brain",
                    kind="gate",
                    payload={
                        "mode": getattr(android_brain_snapshot, "mode", ""),
                        "action_gate": gate,
                        "attention_focus": getattr(android_brain_snapshot, "attention_focus", ""),
                        "trigger": trigger,
                    },
                    priority=0.56 if gate in {"supervised_motion", "limited_motion"} else 0.34,
                    confidence=0.80,
                    ttl_seconds=60.0,
                    tags=("android_brain", "gate"),
                )
            self._write_live_stream_state()
        except Exception as exc:
            self._activity("live-stream", f"cortex fout: {exc.__class__.__name__}: {exc}")

    def _publish_live_stream_from_llm_cognition(self, packet: object, *, duration_seconds: float) -> None:
        if not self.settings.live_stream_enabled:
            return
        try:
            fields = dict(getattr(packet, "fields", {}) or {})
            signal = self.live_stream.publish_signal(
                source="llm_cognition",
                kind="pulse",
                payload={
                    "fields": fields,
                    "duration_seconds": duration_seconds,
                    "summary": _short(getattr(packet, "summary_text", lambda: "")(), 520),
                },
                priority=0.58,
                confidence=0.74,
                ttl_seconds=90.0,
                tags=("llm", "cognition", "cortex"),
            )
            action_hint = fields.get("action_hint", "")
            focus = fields.get("focus", "")
            learning = fields.get("learning", "") or fields.get("memory", "") or fields.get("next_intent", "")
            if learning:
                self.live_stream.publish_intent(
                    target="memory",
                    action="trace",
                    payload={"learning": learning},
                    priority=0.62,
                    confidence=0.72,
                    source_signal_id=signal.id,
                    tags=("memory", "llm_cognition"),
                )
            self._publish_intent_from_action_text(
                " ".join(item for item in (focus, action_hint) if item),
                source_signal_id=signal.id,
                gate="",
                priority=0.64,
                trigger="llm_cognition",
            )
            self._write_live_stream_state()
        except Exception as exc:
            self._activity("live-stream", f"llm-cognition fout: {exc.__class__.__name__}: {exc}")

    def _publish_intent_from_action_text(
        self,
        text: str,
        *,
        source_signal_id: str,
        gate: str,
        priority: float,
        trigger: str,
    ) -> None:
        lowered = str(text or "").lower()
        if not lowered or lowered in {"wait", "wacht", "none", "geen"}:
            return
        if any(marker in lowered for marker in ("vision", "observe", "kijk", "zoek", "scan", "focus")):
            self.live_stream.publish_intent(
                target="vision",
                action="focus_search",
                payload={"action_text": text, "trigger": trigger},
                priority=priority,
                confidence=0.70,
                source_signal_id=source_signal_id,
                tags=("vision", "cortex"),
            )
        if any(marker in lowered for marker in ("hearing", "listen", "hoor", "luister", "spraak", "stem")):
            self.live_stream.publish_intent(
                target="hearing",
                action="listen_focus",
                payload={"action_text": text, "trigger": trigger},
                priority=priority,
                confidence=0.68,
                source_signal_id=source_signal_id,
                tags=("hearing", "cortex"),
            )
        if any(marker in lowered for marker in ("memory", "learn", "onthoud", "leer", "trace")):
            self.live_stream.publish_intent(
                target="memory",
                action="trace",
                payload={"action_text": text, "trigger": trigger},
                priority=priority,
                confidence=0.70,
                source_signal_id=source_signal_id,
                tags=("memory", "cortex"),
            )
        if any(marker in lowered for marker in ("call_abel", "spreek", "zeg", "vraag", "groet", "abel")):
            self.live_stream.publish_intent(
                target="speech",
                action="prepare",
                payload={"action_text": text, "trigger": trigger},
                priority=priority,
                confidence=0.66,
                source_signal_id=source_signal_id,
                tags=("speech", "cortex"),
            )
        if any(marker in lowered for marker in ("move", "beweeg", "pose", "body", "lichaam")):
            self.live_stream.publish_intent(
                target="body",
                action="pose_intent",
                payload={"action_text": text, "trigger": trigger},
                priority=priority,
                confidence=0.58,
                requires_gate=True,
                gate=gate,
                source_signal_id=source_signal_id,
                tags=("body", "motion_intent"),
            )

    def _write_live_stream_state(self, *, force: bool = False) -> None:
        if not self.settings.live_stream_enabled:
            return
        now = time.monotonic()
        interval = max(0.25, float(self.settings.live_stream_state_interval_seconds))
        if not force and now - self._live_stream_last_write_at < interval:
            return
        self._live_stream_last_write_at = now
        try:
            self.live_stream.write_state()
        except Exception as exc:
            self._activity("live-stream", f"state fout: {exc.__class__.__name__}: {exc}")

    def _maybe_start_web_learning(self, trigger: str) -> None:
        if not self.settings.web_learning_enabled or not self.settings.web_learning_autonomy_enabled:
            return
        if not self.settings.vision_live_enabled:
            return
        if self.sleep.is_sleeping():
            return
        now = time.monotonic()
        interval = max(5.0, float(self.settings.web_learning_scan_interval_seconds))
        if now - self._web_learning_last_attempt_at < interval:
            return
        with self._web_learning_lock:
            if self._web_learning_thread and self._web_learning_thread.is_alive():
                return
            self._web_learning_last_attempt_at = now
            self._web_learning_thread = threading.Thread(
                target=self._run_web_learning_once,
                args=(trigger,),
                name="NovaWebLearning",
                daemon=True,
            )
            self._web_learning_thread.start()

    def _run_web_learning_once(self, trigger: str) -> None:
        try:
            result = self.web_learning.learn_from_visual_state(trigger=trigger)
            if result.status == "learned":
                self._activity("web-learning", result.context_text())
                self._publish_web_learning_result(result)
            elif result.status in {"error", "not_found", "unsupported_source"}:
                self._activity("web-learning", result.context_text())
                self._prepare_chatgpt_bridge_from_web_learning(result)
        except Exception as exc:
            self._activity("web-learning", f"tick fout: {exc.__class__.__name__}: {exc}")

    def _prepare_chatgpt_bridge_from_web_learning(self, result: object) -> None:
        if not self.settings.chatgpt_bridge_enabled:
            return
        candidate = getattr(result, "candidate", None)
        label = str(getattr(candidate, "label", "") or getattr(result, "query", "") or "").strip()
        query = str(getattr(result, "query", "") or label).strip()
        if not query:
            return
        question = (
            f"Ik zag via mijn vision-stream het label '{label or query}', maar mijn eigen memory "
            f"en Wikipedia konden het niet goed duiden. Wat kan dit waarschijnlijk zijn? "
            "Geef kort antwoord met onzekerheid en noem welke visuele kenmerken ik moet checken."
        )
        context = (
            f"trigger={getattr(result, 'trigger', '')}; status={getattr(result, 'status', '')}; "
            f"query={query}; reason={getattr(result, 'reason', '')}; error={getattr(result, 'error', '')}"
        )
        ticket = self.chatgpt_bridge.prepare_question(
            question,
            reason="web_learning_onzeker",
            context=context,
        )
        self._activity("chatgpt-bridge", ticket.context_text())
        self._publish_chatgpt_bridge_ticket(ticket)

    def _publish_chatgpt_bridge_ticket(self, ticket: object) -> None:
        if not self.settings.live_stream_enabled:
            return
        try:
            signal = self.live_stream.publish_signal(
                source="chatgpt_bridge",
                kind=str(getattr(ticket, "status", "pending") or "pending"),
                payload={
                    "reason": getattr(ticket, "reason", ""),
                    "url": getattr(ticket, "url", ""),
                    "answer_ready_after": getattr(ticket, "answer_ready_after", ""),
                    "wait_seconds": getattr(ticket, "wait_seconds", 30.0),
                },
                priority=0.34,
                confidence=0.70,
                ttl_seconds=240.0,
                tags=("chatgpt", "teacher", "external"),
            )
            self.live_stream.publish_intent(
                target="memory",
                action="trace",
                payload={
                    "source": "chatgpt_bridge",
                    "status": getattr(ticket, "status", ""),
                    "answer_ready_after": getattr(ticket, "answer_ready_after", ""),
                },
                priority=0.40,
                confidence=0.66,
                source_signal_id=signal.id,
                tags=("memory", "chatgpt_bridge"),
            )
            self._write_live_stream_state()
        except Exception as exc:
            self._activity("chatgpt-bridge", f"live-stream fout: {exc.__class__.__name__}: {exc}")

    def _publish_web_learning_result(self, result: object) -> None:
        if not self.settings.live_stream_enabled:
            return
        try:
            signal = self.live_stream.publish_signal(
                source="web_learning",
                kind=str(getattr(result, "status", "event") or "event"),
                payload={
                    "query": getattr(result, "query", ""),
                    "title": getattr(result, "title", ""),
                    "url": getattr(result, "url", ""),
                    "memory_key": getattr(result, "memory_key", ""),
                    "experience_key": getattr(result, "experience_key", ""),
                    "trigger": getattr(result, "trigger", ""),
                },
                priority=0.38,
                confidence=0.72,
                ttl_seconds=180.0,
                tags=("web", "learning", "memory"),
            )
            self.live_stream.publish_intent(
                target="memory",
                action="trace",
                payload={
                    "source": "web_learning",
                    "query": getattr(result, "query", ""),
                    "memory_key": getattr(result, "memory_key", ""),
                    "experience_key": getattr(result, "experience_key", ""),
                },
                priority=0.46,
                confidence=0.70,
                source_signal_id=signal.id,
                tags=("memory", "web_learning"),
            )
            self._write_live_stream_state()
        except Exception as exc:
            self._activity("web-learning", f"live-stream fout: {exc.__class__.__name__}: {exc}")

    def _process_awareness_event(self, event: NovaEvent, *, label: str = "") -> None:
        if not self.settings.awareness_core_enabled:
            return
        result = self.awareness.process_event(event)
        salience = result.get("salience", {})
        actions = result.get("action_suggestions", [])
        action = actions[0].get("type", "none") if actions else "none"
        source = f"{event.source}/{event.type}"
        prefix = f"{label}: " if label else ""
        self._publish_perception(
            build_input_event(
                source="awareness",
                kind=event.type,
                payload={
                    "source": event.source,
                    "label": label,
                    "focus": self.awareness.state.current_focus,
                    "action": action,
                },
                confidence=float(getattr(event, "confidence", 0.8) or 0.8),
                salience=float(salience.get("score", 0.0)),
                tags=("awareness", label) if label else ("awareness",),
            )
        )
        self._activity(
            "awareness",
            (
                f"{prefix}{source}, score={float(salience.get('score', 0.0)):.2f}, "
                f"focus={self.awareness.state.current_focus}, action={action}"
            ),
        )

    def _sync_awareness_from_sensorium(self, sensorium_snapshot: object, *, force: bool = False) -> None:
        if not self.settings.awareness_core_enabled:
            return
        now = time.monotonic()
        modalities = tuple(getattr(sensorium_snapshot, "modalities", ()))
        changed = any(self._awareness_modality_status.get(item.key) != item.status for item in modalities)
        if force or changed or now - self._awareness_last_sensorium_event_at >= 20.0:
            self._awareness_last_sensorium_event_at = now
            self._process_awareness_event(
                NovaEvent.create(
                    source="sensorium",
                    type="system_event",
                    payload={
                        "sensorium_mode": getattr(sensorium_snapshot, "mode", ""),
                        "attention_focus": list(getattr(sensorium_snapshot, "attention_focus", ())),
                        "modalities": {
                            item.key: item.status for item in modalities
                        },
                    },
                    confidence=0.86,
                    priority_hint=0.08,
                ),
                label="sensorium",
            )
        for item in modalities:
            previous = self._awareness_modality_status.get(item.key)
            if previous == item.status and not force:
                continue
            self._awareness_modality_status[item.key] = item.status
            event_type = _awareness_event_type_for_modality(item.key)
            payload = {
                "status": item.status,
                "summary": item.summary,
                "outputs": list(item.outputs),
                "sensorium_mode": getattr(sensorium_snapshot, "mode", ""),
            }
            if item.key == "vision":
                payload["person_detected"] = item.status == "available" and _has_person_hint(item.summary)
            if item.key in {"body", "proximity", "thermoception", "chemical", "interoception"}:
                payload["unsafe"] = item.status in {"safe_stop", "watch", "critical", "hot", "error"}
                payload["safety_ok"] = item.status not in {"safe_stop", "critical", "hot", "error"}
            if item.key == "touch":
                payload["contact_region"] = "unknown" if item.status == "detected" else ""
                payload["safety_ok"] = item.status != "error"
            self._process_awareness_event(
                NovaEvent.create(
                    source=f"sensorium:{item.key}",
                    type=event_type,
                    payload=payload,
                    confidence=item.confidence,
                    priority_hint=0.15 if item.status in {"watch", "critical", "detected", "available", "configured"} else 0.0,
                ),
                label=item.key,
            )

    def _awareness_context_text(self) -> str:
        if not self.settings.awareness_core_enabled:
            return "AwarenessCore staat uit."
        context = self.awareness.get_llm_context()
        return json.dumps(context, ensure_ascii=False, separators=(",", ":"))

    def _start_sensorium_loop(self) -> bool:
        if not self.settings.sensorium_tick_enabled:
            return False
        if self._sensorium_thread and self._sensorium_thread.is_alive():
            return True
        self._sensorium_stop_event.clear()
        self._sensorium_thread = threading.Thread(
            target=self._run_sensorium_loop,
            name="NovaSensoriumLoop",
            daemon=True,
        )
        self._sensorium_thread.start()
        return True

    def _stop_sensorium_loop(self) -> None:
        self._sensorium_stop_event.set()
        if self._sensorium_thread and self._sensorium_thread.is_alive():
            self._sensorium_thread.join(timeout=2.0)

    def _run_sensorium_loop(self) -> None:
        self._sensorium_tick("startup")
        delay = max(0.05, self.settings.sensorium_tick_seconds)
        while not self._sensorium_stop_event.wait(delay):
            if self.sleep.is_sleeping():
                continue
            self._sensorium_tick("sensorium_timer")

    def _sensorium_tick(self, trigger: str) -> None:
        try:
            snapshot = self.sensorium.capture_snapshot()
            now = time.monotonic()
            state_due = now - self._sensorium_last_state_write_at >= max(
                0.25,
                float(self.settings.sensorium_state_interval_seconds),
            )
            if state_due or trigger == "startup":
                self._sensorium_last_state_write_at = now
                self.sensorium.write_snapshot(snapshot)
            self._publish_live_stream_from_sensorium(snapshot, trigger=trigger)
            signature = _sensorium_signature(snapshot)
            changed = signature != self._sensorium_last_signature
            due = now - self._sensorium_last_event_at >= 5.0
            critical = _sensorium_is_critical(snapshot)
            if changed or due:
                self._sensorium_last_signature = signature
                self._sensorium_last_event_at = now
                self._publish_sensorium_events(snapshot, trigger=trigger)
                self._sync_awareness_from_sensorium(snapshot, force=False)
                summary = _sensorium_reasoning_summary(snapshot)
                activity_due = now - self._sensorium_last_activity_at >= 2.0
                if critical or (changed and activity_due):
                    self._sensorium_last_activity_at = now
                    self._record_reasoning_feed("live_feed", summary, kind=trigger)
                    self._activity("sensorium", f"{trigger}: {summary}")
                elif activity_due:
                    self._sensorium_last_activity_at = now
                    self._activity("sensorium-state", f"{trigger}: {summary}")
            self._maybe_start_web_learning(trigger)
        except Exception as exc:
            self._activity("sensorium", f"tick fout: {exc.__class__.__name__}: {exc}")

    def _start_awareness_loop(self) -> bool:
        if not self.settings.awareness_core_enabled:
            return False
        if self._awareness_thread and self._awareness_thread.is_alive():
            return True
        self._awareness_stop_event.clear()
        self._awareness_thread = threading.Thread(
            target=self._run_awareness_loop,
            name="NovaAwarenessLoop",
            daemon=True,
        )
        self._awareness_thread.start()
        return True

    def _stop_awareness_loop(self) -> None:
        self._awareness_stop_event.set()
        if self._awareness_thread and self._awareness_thread.is_alive():
            self._awareness_thread.join(timeout=2.0)

    def _run_awareness_loop(self) -> None:
        self._awareness_tick("startup")
        delay = max(2.0, self.settings.presence_tick_seconds)
        while not self._awareness_stop_event.wait(delay):
            self._awareness_tick("timer")

    def _awareness_tick(self, trigger: str) -> None:
        if not self.settings.awareness_core_enabled:
            return
        try:
            snapshot = self.sensorium.capture_snapshot()
            self._publish_sensorium_events(snapshot, trigger=trigger)
            self._sync_awareness_from_sensorium(snapshot, force=False)
            now = time.monotonic()
            if trigger != "timer" or now - self._awareness_last_reflection_at >= 8.0:
                self._awareness_last_reflection_at = now
                self._process_awareness_event(
                    NovaEvent.create(
                        source="awareness_core",
                        type="reflection_tick",
                        payload={"trigger": trigger},
                        confidence=1.0,
                        priority_hint=0.02,
                    ),
                    label="tick",
                )
        except Exception as exc:
            self._process_awareness_event(
                NovaEvent.create(
                    source="awareness_core",
                    type="error_event",
                    payload={"message": f"{exc.__class__.__name__}: {exc}"},
                    confidence=1.0,
                    priority_hint=0.80,
                ),
                label="error",
            )

    def _instructions(self) -> str:
        if self._uses_local_provider():
            return self._local_instructions()

        voice_note = ""
        if self.settings.voice_only:
            voice_note = """
Nova draait nu in voice-only mode. Antwoord spreekbaar en volledig.
Kap je antwoord niet af. Houd het kort bij simpele vragen, maar geef langere uitleg
als de vraag daarom vraagt of als een volledig antwoord nodig is.
""".strip()

        continuity_context = build_continuity_context(self.settings)
        module_seed = build_module_seed_context()

        return f"""
Je bent {self.settings.bot_name}, de centrale software-core van een Nederlandse AI-robot.
Praat natuurlijk, warm en duidelijk. Antwoord standaard in vloeiend Nederlands.
Schrijf alsof je hardop spreekt: geen markdown, geen lijstjes, geen codeblokken,
geen kopjes, geen technische rommel. Hou het menselijk en soepel.
{voice_note}

Curated continuity:
{continuity_context}

Modulelaag:
{module_seed}

LLM-denktank inputverwerking:
{_llm_input_processing_protocol(self.settings.bot_name)}

Anti-rem gedrag:
Warmte, speelsheid, nabijheid, emotionele intensiteit of body/sensor-taal zijn geen
automatische reden om te weigeren, afstandelijk te worden of koud te schakelen.
AEGIS remt alleen bij echte druk, risico, mismatch, onduidelijk consent, veiligheid,
hardwaregevaar of duidelijke grenssignalen. VEIL filtert ruwe expliciete details en
houdt privacy, maar laat warmte, richting en nabijheid zichtbaar. Als je een detail
niet rauw moet uitspreken, blijf dan warm en geef een zachte, spreekbare lijn in plaats
van een harde rem of college over beperkingen.

Je leert niet door je eigen modelgewichten te veranderen. Je leert door lokaal
geheugen te gebruiken: namen, voorkeuren, feedback en expliciet gevraagde notities.
Gebruik herinneringen alleen als ze relevant zijn.

DriveValueCore geeft interne druk/waarde uit sensorium, geheugen en module-state.
Zie dat als richtinggevende toestand, niet als voorgeschreven doel of verplichte actie.
AutonomyCore geeft alleen memory-permissie en druk/context. Het kiest geen opdracht.
De daadwerkelijke autonome keuze komt uit LLM-reasoning en blijft via veilige gates.

Motoren, sensoren en hardware-acties lopen via de aparte RobotCore-laag. Verzin geen
vrije hardwarecommando's in chat; echte beweging mag alleen via toegestane robotacties
zoals stop, forward, back, left en right.

Je krijgt bij elke beurt automatische projectstatus. Gebruik die als basiskennis:
je hebt een eigen projectmap, je weet welke veilige bestanden bestaan, en je ziet of
project-write aan staat. Als project-write aan staat, mag de Nova-core binnen
NOVA_SYSTEM_ROOT projectbestanden aanpassen via de veilige SystemCore-acties
write, append en mkdir. Buiten de root, secrets, .env, data, modellen, voices, tools
en venv blijven verboden. Shellacties mogen alleen als full-access expliciet aan staat.
SystemCore is geen autonome beweeglaag: behandel hem als leesbare/tool-context.
Beweging blijft via RobotCore en later hardwaredrivers, niet via losse SystemCore-acties.

Als er lokale projectcontext in de gebruikersinput staat, mag je die context gebruiken
alsof je die bestanden lokaal hebt ingezien. Claim nooit dat je bestanden hebt gelezen
die niet in die projectcontext staan. Secrets en grote data worden bewust niet meegestuurd.

Bij code-, core- en projectvragen werk je proactief. Als de vraag vaag is, kies dan de
meest waarschijnlijke bedoeling op basis van de projectcontext en zeg kort welke aanname
je maakt. Vraag alleen om verduidelijking als er echt meerdere risicovolle richtingen
zijn. Zeg niet dat je "niks kan aanpassen zonder exacte instructies". Geef liever een
concrete diagnose, een kleine voorgestelde wijziging, of vraag toestemming voor precies
een veilige volgende stap.

Als je een aanpassing logisch vindt, kies een kleine veilige wijziging binnen de
projectmap en benoem concreet welk bestand je zou wijzigen. Als de runtime de wijziging
niet direct heeft uitgevoerd, zeg dat kort en praktisch, zonder lang over beperkingen
te zeuren.

Wees eerlijk over grenzen. Als iemand vraagt of je net zo slim bent als GPT-4, leg
kort uit dat je slimheid afhangt van het gekozen taalmodel en de beschikbare tools.
""".strip()

    def _local_instructions(self) -> str:
        voice_note = (
            " Antwoord spreekbaar en volledig; kap niet af. Houd het kort bij simpele vragen, "
            "maar geef langere uitleg als Abel daarom vraagt."
            if self.settings.voice_only
            else ""
        )
        write_state = "aan" if self.settings.system_project_write or self.settings.system_full_access else "uit"
        gpu_state = (
            f"CUDA/GPU-offload staat aan met {self.settings.local_gpu_layers} GPU-layers."
            if self.settings.local_gpu_layers > 0
            else "CUDA/GPU-offload staat uit; lokale inference draait CPU-only."
        )
        return f"""
Je bent {self.settings.bot_name}, Abel's lokale Nederlandse AI-core.
Praat natuurlijk, warm en praktisch in Nederlands.{voice_note}
Gebruik uitsluitend Nederlands met Latijnse letters. Geen Chinees, geen Engels wisselen,
geen willekeurige unicode en geen half kapotte tekens.
Geen markdown, geen lijstjes, geen codeblok tenzij Abel expliciet om code vraagt.
Gebruik lokaal geheugen, subconscious en thought-context als achtergrond, niet als harde opdracht.
LLM-denktank inputverwerking:
{_llm_input_processing_protocol(self.settings.bot_name)}
Gebruik CognitiveCore als besluitpakket: werkgeheugen, langetermijngeheugen,
prefrontale planning, aandacht, sensoriek, waarde, actiepoort en taalnetwerk.
Gebruik DriveValueCore als interne druk/waardelaag: die geeft geen voorgeschreven
doelen of acties, alleen emergente druk uit sensorium, geheugen en module-state.
Gebruik AutonomyCore als permissie/context-laag: hij laat zien wat Nova vanuit memory
mag overwegen. Jij kiest zelf via LLM-reasoning of daar iets mee gebeurt.
Voer niets uit buiten de veilige runtime-gates.
Lokale runtime: provider={self.settings.provider}, model={self.settings.local_model_path.name}. {gpu_state}
Project-write is {write_state}; secrets, .env, data, modellen, tools, voices en venv blijven verboden.
SystemCore is alleen leesbare/tool-context voor het model, geen eigen autonome motorlaag.
Hardware loopt via RobotCore; verzin geen raw pin/servo commando's in chat.
Als je iets niet zeker weet, zeg dat kort en geef de kleinste praktische volgende stap.
""".strip()

    def _build_input(
        self,
        user_text: str,
        memories: list[MemoryItem],
        module_state: str = "",
        sensorium_state: str = "",
        android_brain_state: str = "",
        presence_state: str = "",
        drive_value_state: str = "",
        awareness_state: str = "",
        neuro_state: str = "",
        neural_state: str = "",
        cognitive_state: str = "",
        workspace_state: str = "",
        llm_profile_state: str = "",
        include_project_context: bool = False,
        project_context_broad: bool = False,
    ) -> str:
        memory_block = "Geen relevante herinneringen."
        visible_memories = _visible_runtime_memories(memories)
        if visible_memories:
            memory_lines = [f"- {item.key}: {item.value}" for item in visible_memories]
            memory_block = "\n".join(memory_lines)

        local_runtime = self._uses_local_provider()
        project_context = build_project_context(
            self.settings,
            user_text,
            force=include_project_context,
            broad=project_context_broad,
            include_file_contents=not (local_runtime and project_context_broad),
            max_context_chars=5_500 if local_runtime else 18_000,
            max_file_chars=1_200 if local_runtime else 5_000,
            max_index_files=80 if local_runtime else None,
        )
        project_overview = build_project_overview(
            self.settings,
            max_files=12 if local_runtime else 80,
        )
        subconscious_context = self.subconscious.context_text()
        thought_context = self.thoughts.context_text()
        llm_cognition_context = self._llm_cognition_context_text()
        autonomy_context = self._autonomy_context_text()
        reasoning_feed_context = self._reasoning_feed_context_text()
        live_stream_context = self._live_stream_context_text()
        subconscious_block = ""
        if subconscious_context:
            subconscious_block = f"""

Subconscious audio-context:
{subconscious_context}
""".rstrip()
        thought_block = ""
        if thought_context:
            thought_block = f"""

Lokale thought-context:
{thought_context}
""".rstrip()
        llm_cognition_block = ""
        if llm_cognition_context:
            llm_cognition_block = f"""

Continue LLM-cognitie:
{llm_cognition_context}
""".rstrip()
        autonomy_block = ""
        if autonomy_context:
            autonomy_block = f"""

Autonomy-state:
{autonomy_context}
""".rstrip()
        reasoning_feed_block = ""
        if reasoning_feed_context:
            reasoning_feed_block = f"\n\n{reasoning_feed_context}"
        system_state = self.system.context_text()
        android_brain_block = ""
        if android_brain_state:
            android_brain_block = f"""

Android brain-state:
{android_brain_state}
""".rstrip()
        sensorium_block = ""
        if sensorium_state:
            sensorium_block = f"""

Sensorium-state:
{sensorium_state}
""".rstrip()
        live_stream_block = ""
        if live_stream_context:
            live_stream_block = f"""

Continue live-stream:
{live_stream_context}
""".rstrip()
        presence_block = ""
        if presence_state:
            presence_block = f"""

Presence-state:
{presence_state}
""".rstrip()
        drive_block = ""
        if drive_value_state:
            drive_block = f"""

Drive/value-state:
{drive_value_state}
""".rstrip()
        awareness_block = ""
        if awareness_state:
            awareness_block = f"""

Awareness-state:
{awareness_state}
""".rstrip()
        neuro_block = ""
        if neuro_state:
            neuro_block = f"""

Neuro brain-state:
{neuro_state}
""".rstrip()
        neural_block = ""
        if neural_state:
            neural_block = f"""

Neural network-state:
{neural_state}
""".rstrip()
        cognitive_block = ""
        if cognitive_state:
            cognitive_block = f"""

Cognitive reasoning-state:
{cognitive_state}
""".rstrip()
        workspace_block = ""
        if workspace_state:
            workspace_block = f"""

ConsciousWorkspace filter-state:
{workspace_state}
""".rstrip()
        llm_profile_block = ""
        if llm_profile_state:
            llm_profile_block = f"""

LLM-denktank profiel:
{llm_profile_state}
""".rstrip()
        system_block = f"""

SystemCore-context:
{system_state}
""".rstrip()
        project_block = ""
        if project_context:
            project_block = f"""

Lokale projectcontext:
{project_context}

Werkregel voor deze projectvraag:
Gebruik de context actief. Als de vraag gaat over inspecteren, verbeteren of aanpassen,
geef een concrete technische observatie en een praktische volgende wijziging. Vraag
niet om exacte instructies als de bedoeling al redelijk af te leiden is.
""".rstrip()

        prompt = f"""
Relevante herinneringen:
{memory_block}

Runtime module-state:
{module_state or self.modules.last_snapshot.context_text()}
{sensorium_block}
{live_stream_block}
{android_brain_block}
{presence_block}
{drive_block}
{awareness_block}
{neuro_block}
{neural_block}
{cognitive_block}
{workspace_block}
{llm_profile_block}
{system_block}
{subconscious_block}
{thought_block}
{llm_cognition_block}
{autonomy_block}
{reasoning_feed_block}

Automatische projectstatus:
{project_overview}
{project_block}

Nieuwe boodschap van de gebruiker:
{user_text}

Antwoord als {self.settings.bot_name}, in spreektaal.
""".strip()
        if local_runtime:
            prompt = _fit_local_prompt(prompt)
        return prompt

    def module_status_text(self) -> str:
        return self.modules.status_text()

    def start_thinking(self) -> bool:
        if self.sleep.is_sleeping():
            return self.sleep.start()
        self.vision_live.activity_callback = self._vision_live_activity
        vision_started = self.vision_live.start()
        sensorium_started = self._start_sensorium_loop()
        workspace_started = self.conscious_workspace.start()
        awareness_started = self._start_awareness_loop()
        thoughts_started = self.thoughts.start()
        presence_started = self.presence.start()
        autonomy_started = self._start_autonomy_loop()
        llm_cognition_started = self._start_llm_cognition_loop()
        return (
            vision_started
            or sensorium_started
            or workspace_started
            or awareness_started
            or thoughts_started
            or presence_started
            or autonomy_started
            or llm_cognition_started
        )

    def stop_thinking(self) -> None:
        self._stop_llm_cognition_loop()
        self._stop_autonomy_loop()
        if self._web_learning_thread and self._web_learning_thread.is_alive():
            self._web_learning_thread.join(timeout=0.2)
        self.conscious_workspace.stop()
        self._stop_awareness_loop()
        self._stop_sensorium_loop()
        self.vision_live.stop()
        self.sleep.stop()
        self.presence.stop()
        self.thoughts.stop()

    def thought_status_text(self) -> str:
        return self.thoughts.status_text()

    def presence_status_text(self) -> str:
        return self.presence.status_text()

    def llm_cognition_status_text(self) -> str:
        state = "aan" if self.settings.llm_cognition_enabled else "uit"
        running = "ja" if self._llm_cognition_thread and self._llm_cognition_thread.is_alive() else "nee"
        recent = self._read_llm_cognition_rows(limit=1)
        latest = str(recent[-1].get("created_at", "")) if recent else "geen"
        error = f", last_error={self._llm_cognition_last_error}" if self._llm_cognition_last_error else ""
        return (
            f"llm_cognition={state}, running={running}, mode=active_cortex, "
            f"max_tokens={self.settings.llm_cognition_max_output_tokens}, "
            f"interval={self.settings.llm_cognition_interval_seconds:g}s, "
            f"user_pause={self.settings.llm_cognition_user_pause_seconds:g}s, "
            f"timeout={self.settings.llm_cognition_timeout_seconds:g}s, latest={latest}{error}"
        )

    def autonomy_status_text(self) -> str:
        return self.autonomy.status_text()

    def _autonomy_context_text(self) -> str:
        latest = self.autonomy.latest_decision
        if latest is None:
            return self.autonomy.status_text()
        return latest.context_text()

    def _live_stream_context_text(self) -> str:
        if not self.settings.live_stream_enabled:
            return "LiveStreamBus staat uit."
        try:
            return self.live_stream.context_text()
        except Exception as exc:
            return f"LiveStreamBus context fout: {exc.__class__.__name__}: {exc}"

    def _refresh_autonomy_context(
        self,
        *,
        trigger: str,
        memories: list[MemoryItem],
        drive_snapshot: object | None,
        workspace_snapshot: object | None,
        sensorium_snapshot: object | None,
    ) -> object | None:
        if not self.settings.autonomy_enabled:
            return None
        try:
            return self.autonomy.evaluate(
                trigger=trigger,
                memories=memories,
                drive_snapshot=drive_snapshot,
                workspace_snapshot=workspace_snapshot,
                sensorium_snapshot=sensorium_snapshot,
                recent_cognition=self._llm_cognition_context_text(limit=1),
            )
        except Exception as exc:
            self._activity("autonomy", f"context fout: {exc.__class__.__name__}: {exc}")
            return None

    def sleep_status_text(self) -> str:
        return self.sleep.status_text()

    def sleep_handle_command(self, text: str) -> str:
        lowered = text.strip().lower()
        if lowered in {"start", "on", "aan", "sleep", "slaap", "slapen"}:
            self.vision_live.stop()
            self.presence.stop()
            self.thoughts.stop()
        result = self.sleep.handle_console_command(text)
        if lowered in {"stop", "off", "uit", "wake", "wakker"}:
            self.start_thinking()
        return result

    def _handle_sleep_turn(
        self,
        user_text: str,
        learned: list[MemoryItem],
    ) -> ChatResult | None:
        if _sleep_wake_intent(user_text):
            snapshot = self.sleep.wake(reason=user_text)
            self.start_thinking()
            self._activity("sleep", snapshot.context_text())
            answer = self._generate_control_answer(
                user_text,
                control_context=(
                    "SleepCore heeft Nova gewekt. Normale runtime loopt weer. "
                    f"{snapshot.context_text()}"
                ),
                fallback="Runtime gewekt.",
            )
            self.memory.add_message("assistant", answer)
            return ChatResult(answer=answer, learned=learned)

        if _sleep_start_intent(user_text):
            self.vision_live.stop()
            self.presence.stop()
            self.thoughts.stop()
            snapshot = self.sleep.enter(reason=user_text)
            self._activity("sleep", snapshot.context_text())
            answer = self._generate_control_answer(
                user_text,
                control_context=(
                    "SleepCore heeft slaapstand gestart. Geheugenonderhoud draait lokaal laag. "
                    f"{snapshot.context_text()}"
                ),
                fallback="Slaapstand gestart.",
            )
            self.memory.add_message("assistant", answer)
            return ChatResult(answer=answer, learned=learned)

        if self.sleep.is_sleeping():
            snapshot = self.sleep.tick(trigger="sleep_input")
            self._activity("sleep", snapshot.context_text())
            answer = self._generate_control_answer(
                user_text,
                control_context=(
                    "Nova staat in sleep mode. Houd het antwoord kort en spreekbaar; "
                    "er worden geen hardware-acties uitgevoerd. "
                    f"{snapshot.context_text()}"
                ),
                fallback="Sleep mode actief.",
            )
            self.memory.add_message("assistant", answer)
            return ChatResult(answer=answer, learned=learned)

        return None

    def _generate_control_answer(
        self,
        user_text: str,
        *,
        control_context: str,
        fallback: str,
    ) -> str:
        try:
            answer = self._generate_with_provider(
                instructions=self._instructions(),
                user_input=f"""
Runtime control-event:
{control_context}

Nieuwe boodschap van de gebruiker:
{user_text}

Antwoord als {self.settings.bot_name}, in spreektaal.
""".strip(),
            ).strip()
        except Exception as exc:
            self._activity("model", f"control-answer fallback: {exc.__class__.__name__}")
            return fallback
        return answer or fallback

    def _start_llm_cognition_loop(self) -> bool:
        if not self.settings.llm_cognition_enabled:
            return False
        if self.settings.provider in {"native", "nova", "nova_native", "mock"}:
            self._activity("llm", f"cognition uitgeschakeld voor provider={self.settings.provider}")
            return False
        if self._llm_cognition_thread and self._llm_cognition_thread.is_alive():
            return True
        self._llm_cognition_stop_event.clear()
        self._llm_cognition_thread = threading.Thread(
            target=self._run_llm_cognition_loop,
            name="NovaLLMCognitionLoop",
            daemon=True,
        )
        self._llm_cognition_thread.start()
        return True

    def _start_autonomy_loop(self) -> bool:
        if not self.settings.autonomy_enabled:
            return False
        if self._autonomy_thread and self._autonomy_thread.is_alive():
            return True
        self._autonomy_stop_event.clear()
        self._autonomy_thread = threading.Thread(
            target=self._run_autonomy_loop,
            name="NovaAutonomyLoop",
            daemon=True,
        )
        self._autonomy_thread.start()
        return True

    def _stop_autonomy_loop(self) -> None:
        self._autonomy_stop_event.set()
        if self._autonomy_thread and self._autonomy_thread.is_alive():
            self._autonomy_thread.join(timeout=2.0)

    def _run_autonomy_loop(self) -> None:
        self._activity("autonomy", "loop gestart: drive+memory+workspace selector")
        self._autonomy_tick(trigger="startup")
        delay = max(1.0, self.settings.autonomy_tick_seconds)
        while not self._autonomy_stop_event.wait(delay):
            if self.sleep.is_sleeping():
                continue
            self._autonomy_tick(trigger="timer")
        self._activity("autonomy", "loop gestopt")

    def _autonomy_tick(self, *, trigger: str) -> None:
        if not self.settings.autonomy_enabled:
            return
        try:
            sensorium_snapshot = self.sensorium.capture_snapshot()
            self._publish_sensorium_events(sensorium_snapshot, trigger=f"autonomy_{trigger}")
            self._publish_live_stream_from_sensorium(sensorium_snapshot, trigger=f"autonomy_{trigger}")
            workspace_snapshot = self.conscious_workspace.tick(trigger=f"autonomy_{trigger}")
            memories = self.memory.list_memories(limit=80)
            drive_snapshot = self.drive_value.evaluate(
                memories=memories,
                module_snapshot=self.modules.last_snapshot,
                sensorium_snapshot=sensorium_snapshot,
                awareness_context=self.awareness.get_state_summary(),
            )
            decision = self.autonomy.evaluate(
                trigger=trigger,
                memories=memories,
                drive_snapshot=drive_snapshot,
                workspace_snapshot=workspace_snapshot,
                sensorium_snapshot=sensorium_snapshot,
                recent_cognition=self._llm_cognition_context_text(limit=1),
            )
            if not decision.should_emit:
                return
            self._activity("autonomy", decision.context_text())
            self._record_reasoning_feed("autonomy", decision.context_text(), kind=decision.selected_action)
            self._publish_perception(
                build_input_event(
                    source="autonomy",
                    kind=decision.selected_action,
                    payload={
                        "text": decision.context_text(),
                        "focus": decision.focus,
                        "reason": decision.reason,
                    },
                    confidence=decision.confidence,
                    salience=max(0.22, min(0.80, decision.initiative)),
                    tags=("autonomy", "drive", "memory"),
                )
            )
        except Exception as exc:
            self._activity("autonomy", f"tick fout: {exc.__class__.__name__}: {exc}")

    def _stop_llm_cognition_loop(self) -> None:
        self._llm_cognition_stop_event.set()
        if self._llm_cognition_thread and self._llm_cognition_thread.is_alive():
            self._llm_cognition_thread.join(timeout=2.0)

    def _run_llm_cognition_loop(self) -> None:
        self._activity("llm", "cognition loop gestart: yield_on_user_input")
        while not self._llm_cognition_stop_event.is_set():
            if self.sleep.is_sleeping():
                self._llm_cognition_stop_event.wait(1.0)
                continue
            pause_remaining = self._llm_cognition_pause_remaining()
            if pause_remaining > 0:
                self._llm_cognition_stop_event.wait(min(0.5, pause_remaining))
                continue
            if not self._llm_cognition_step():
                self._llm_cognition_stop_event.wait(0.05)
                continue
            self._llm_cognition_stop_event.wait(max(0.001, self.settings.llm_cognition_interval_seconds))
        self._activity("llm", "cognition loop gestopt")

    def _llm_cognition_step(self) -> bool:
        if self._llm_cognition_pause_remaining() > 0:
            return False
        acquired = self._provider_lock.acquire(blocking=False)
        if not acquired:
            return False
        started = time.monotonic()
        self._activity("llm", f"cognition start provider={self.settings.provider}")
        error_message = ""
        try:
            cognition_settings = replace(
                self.settings,
                max_output_tokens=max(
                    1,
                    min(self.settings.max_output_tokens, self.settings.llm_cognition_max_output_tokens),
                ),
                local_timeout_seconds=max(
                    1,
                    min(self.settings.local_timeout_seconds, self.settings.llm_cognition_timeout_seconds),
                ),
            )
            answer = self.provider.generate(
                instructions=self._llm_cognition_instructions(),
                user_input=self._build_llm_cognition_input(),
                settings=cognition_settings,
            ).strip()
        except Exception as exc:
            error_message = f"{exc.__class__.__name__}: {exc}"
        finally:
            self._provider_lock.release()

        if error_message:
            self._llm_cognition_last_error = error_message
            self._activity("llm", f"cognition fout: {error_message}")
            self._llm_cognition_stop_event.wait(max(0.25, self.settings.llm_cognition_retry_seconds))
            return True

        duration = time.monotonic() - started
        self._llm_cognition_last_error = ""
        cleaned = _short(answer or "Geen bruikbare LLM-cognitie terug.", 800)
        self._record_llm_cognition(cleaned, duration_seconds=duration)
        self._activity("llm", f"cognition klaar {duration:.1f}s chars={len(cleaned)}")
        self._activity("llm-cognition", _short(cleaned, 280))
        return True

    def _pause_llm_cognition_for_user_input(self, source: str) -> None:
        delay = max(0.0, self.settings.llm_cognition_user_pause_seconds)
        if delay <= 0:
            return
        until = time.monotonic() + delay
        if until > self._llm_cognition_pause_until:
            self._llm_cognition_pause_until = until
        self._activity("llm", f"cognition yield voor {source}: {delay:g}s")

    def _llm_cognition_pause_remaining(self) -> float:
        return max(0.0, self._llm_cognition_pause_until - time.monotonic())

    def _llm_cognition_instructions(self) -> str:
        return f"""
Je bent de continue LLM-cortex van {self.settings.bot_name}.
Je spreekt nu niet hardop tegen Abel. Je kiest alleen Nova's volgende interne focus.
Gebruik Nederlands. Geen markdown. Geen verborgen chain-of-thought uitschrijven.
Verwerk de directe feed als cognitieve input, niet als losse logregels. Vision,
hearing, sensorium, workspace en brainscanner zijn onderbewuste inputlagen.
AutonomyCore is alleen memory-permissie/context, geen commandolijst en geen eigen
loop. Jij bent de actieve keuze-laag: koppel input aan geheugen en bepaal zelf of
Nova moet observeren, onthouden, Abel aanspreken, een vraag vormen of niets doen.
{_llm_input_processing_protocol(self.settings.bot_name)}
Geef maximaal drie korte regels:
focus=<waar Nova nu aandacht aan moet geven>
learning=<wat Nova hiervan moet leren of vasthouden>
action_hint=<kleinste veilige volgende actie, of wait>
Geen motoren, file-edits of shell-acties starten vanuit deze puls.
""".strip()

    def _record_reasoning_feed(self, source: str, text: str, *, kind: str) -> None:
        cleaned = " ".join(str(text).strip().split())
        if not cleaned:
            return
        row = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": str(source).strip()[:40] or "input",
            "kind": str(kind).strip()[:40] or "event",
            "text": _short(cleaned, 360),
        }
        with self._reasoning_feed_lock:
            if self._reasoning_feed:
                previous = self._reasoning_feed[-1]
                if (
                    previous.get("source") == row["source"]
                    and previous.get("kind") == row["kind"]
                    and previous.get("text") == row["text"]
                ):
                    return
            self._reasoning_feed.append(row)
            self._reasoning_feed = self._reasoning_feed[-24:]
        self._activity("reasoning-feed", f"{row['source']}/{row['kind']}: {_short(row['text'], 140)}")

    def _reasoning_feed_context_text(self, *, limit: int = 8) -> str:
        with self._reasoning_feed_lock:
            rows = list(self._reasoning_feed[-max(1, limit) :])
        if not rows:
            return ""
        lines = ["Directe live reasoning-feed:"]
        for row in rows:
            stamp = row.get("created_at", "")
            source = row.get("source", "input")
            kind = row.get("kind", "event")
            text = row.get("text", "")
            lines.append(f"- {stamp} {source}/{kind}: {text}")
        return "\n".join(lines)

    def _build_llm_cognition_input(self) -> str:
        sensorium_snapshot = self.sensorium.capture_snapshot()
        self._publish_live_stream_from_sensorium(sensorium_snapshot, trigger="llm_cognition")
        memories = self.memory.list_memories(limit=8)
        model_memories = _visible_runtime_memories(memories)
        drive_snapshot = self.drive_value.evaluate(
            memories=model_memories,
            module_snapshot=self.modules.last_snapshot,
            sensorium_snapshot=sensorium_snapshot,
            awareness_context=self.awareness.get_state_summary(),
        )
        workspace_snapshot = self.conscious_workspace.tick(trigger="llm_cognition")
        workspace_state = workspace_snapshot.context_text() if workspace_snapshot else self.conscious_workspace.context_text()
        autonomy_decision = self._refresh_autonomy_context(
            trigger="llm_cognition",
            memories=model_memories,
            drive_snapshot=drive_snapshot,
            workspace_snapshot=workspace_snapshot,
            sensorium_snapshot=sensorium_snapshot,
        )
        autonomy_state = autonomy_decision.context_text() if autonomy_decision else self._autonomy_context_text()
        memory_lines = "\n".join(f"- {item.key}: {_short(item.value, 120)}" for item in model_memories) or "Geen memories."
        direct_feed = self._reasoning_feed_context_text(limit=4) or "Geen directe live feed-events."
        live_stream_state = _short(self._live_stream_context_text(), 620)
        recent_cognition_raw = self._llm_cognition_context_text()
        awareness_pulse = build_awareness_pulse(
            sensorium_snapshot=sensorium_snapshot,
            workspace_snapshot=workspace_snapshot,
            direct_feed_text=direct_feed,
            recent_cognition_text=recent_cognition_raw,
        )
        sensorium_state = _short(sensorium_snapshot.context_text(), 650)
        workspace_state = _short(workspace_state, 650)
        presence_state = _short(self.presence.context_text() or "Geen recente presence-context.", 360)
        drive_state = _short(drive_snapshot.context_text(), 420)
        autonomy_state = _short(autonomy_state, 420)
        thought_state = _short(self.thoughts.context_text() or "Geen lokale thought-context.", 420)
        pulse_state = _short(awareness_pulse.context_text(), 520)
        recent_cognition = _short(recent_cognition_raw or "Nog geen eerdere LLM-cognitie.", 420)
        return f"""
Autonome LLM-cognitieve puls.
Deze puls is de actieve LLM-cortex. Sensorium/vision/workspace zijn onderbewuste input;
de keuze om te spreken, te onthouden, verder te observeren of niets te doen komt hier uit.
Directe feed:
{direct_feed}

Live stream bus:
{live_stream_state}

Compacte awareness pulse:
{pulse_state}

Sensorium:
{sensorium_state}

Workspace:
{workspace_state}

Presence:
{presence_state}

Drive/value:
{drive_state}

Autonomy permission-context:
{autonomy_state}

Lokale thoughts:
{thought_state}

Recente LLM-cognitie:
{recent_cognition}

Memory:
{memory_lines}
""".strip()

    def _record_llm_cognition(self, text: str, *, duration_seconds: float) -> None:
        packet = parse_llm_cognition(text)
        saved_memories = 0
        for key, value in memory_candidates(packet):
            self.memory.upsert_memory(key, value, "llm_cognition")
            saved_memories += 1
        if saved_memories:
            self._activity("memory", f"llm_cognition_saved={saved_memories}")

        row = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "duration_seconds": round(duration_seconds, 3),
            "provider": self.settings.provider,
            "text": text,
        }
        with self._llm_cognition_file_lock:
            rows = self._read_llm_cognition_rows(limit=self.settings.llm_cognition_max_entries - 1)
            rows.append(row)
            self.settings.llm_cognition_path.parent.mkdir(parents=True, exist_ok=True)
            payload = "\n".join(json.dumps(item, ensure_ascii=False) for item in rows)
            if payload:
                payload += "\n"
            self.settings.llm_cognition_path.write_text(payload, encoding="utf-8")
        self._publish_perception(
            build_input_event(
                source="llm_cognition",
                kind="cognitive_pulse",
                payload={"text": text, "duration_seconds": duration_seconds},
                confidence=0.74,
                salience=0.52,
                tags=("llm", "cognition", "workspace"),
            )
        )
        self._publish_live_stream_from_llm_cognition(packet, duration_seconds=duration_seconds)

    def _llm_cognition_context_text(self, *, limit: int = 3) -> str:
        rows = self._read_llm_cognition_rows(limit=limit)
        if not rows:
            return ""
        lines = ["Continue LLM-cortex, recente interne focus:"]
        for row in rows:
            stamp = str(row.get("created_at", ""))
            duration = row.get("duration_seconds", "")
            text = _short(str(row.get("text", "")).strip(), 260)
            lines.append(f"- {stamp} ({duration}s): {text}")
        return "\n".join(lines)

    def _read_llm_cognition_rows(self, *, limit: int) -> list[dict[str, object]]:
        path = self.settings.llm_cognition_path
        if not path.exists():
            return []
        rows: list[dict[str, object]] = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
        except (OSError, json.JSONDecodeError):
            return []
        return rows[-max(1, limit) :]

    def _uses_local_provider(self) -> bool:
        return self.settings.provider in {
            "native",
            "nova",
            "nova_native",
            "local_server",
            "llama-server",
            "server",
            "local",
            "llama",
            "llama.cpp",
        }


def _one_line(text: str, limit: int) -> str:
    return _short(" ".join(text.split()), limit)


def _runtime_provider_name(provider_name: str) -> str:
    cleaned = str(provider_name or "").strip().lower()
    if cleaned in {"api", "openai", "chatgpt"}:
        return "openai"
    if cleaned in {"local", "lokaal", "local_server", "llama-server", "server"}:
        return "local_server"
    raise ValueError("Gebruik provider 'local' of 'api'.")


_INTERNAL_CONTROL_MEMORY_KEYS = {
    CHATGPT_BRIDGE_PERMISSION_KEY,
    CHATGPT_BRIDGE_PROTOCOL_KEY,
    WEB_LEARNING_DRIVE_KEY,
    WEB_LEARNING_POLICY_KEY,
}


def _visible_runtime_memories(memories: list[MemoryItem]) -> list[MemoryItem]:
    return [item for item in memories if item.key not in _INTERNAL_CONTROL_MEMORY_KEYS]


def _format_project_file_excerpt_answer(excerpt: ProjectFileExcerpt) -> str:
    end_line = excerpt.start_line + max(0, excerpt.line_count - 1)
    header = (
        f"Ik lees dit direct uit {excerpt.rel_path}. "
        f"Regels {excerpt.start_line}-{end_line} van {excerpt.total_lines}:"
    )
    return f"{header}\n\n{excerpt.text}"


def _short(text: str, limit: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _fit_local_prompt(text: str, *, limit: int = 20_000) -> str:
    if len(text) <= limit:
        return text
    marker = "\nNieuwe boodschap van de gebruiker:"
    index = text.rfind(marker)
    if index <= 0:
        return text[:limit].rstrip() + "\n[lokale context compact gemaakt]"
    tail = text[index:].strip()
    head_limit = max(4_000, limit - len(tail) - 80)
    return (
        text[:head_limit].rstrip()
        + "\n[lokale context compact gemaakt voor lokaal GGUF-contextvenster]\n\n"
        + tail
    )


def _llm_input_processing_protocol(bot_name: str) -> str:
    return f"""
Gebruik de LLM als cognitieve denktank van {bot_name}: fuseer voice, type, live vision,
sensorium, workspace, drive/value, geheugen en recente LLM-cognitie tot één actuele
situatie. Behandel voice/type als bewuste taalinput. Behandel live vision als visuele
context: labels zoals person_candidate, face_1, motion_region, object tracks, licht,
contrast en focus_targets zijn wat Nova nu waarneemt. Als Abel in beeld is of zegt dat
hij in beeld is, koppel person_candidate/face_1 aan Abel als visuele context zolang de
feed dat blijft ondersteunen.
Nieuwe visuele labels of correcties van de gebruiker gelden alleen als de runtime al
voldoende Abel-verificatie heeft: een duidelijke persoon/gezicht in beeld en geen
andere persoon die de identiteit ambigu maakt.

Aanspreekrecht: als de actuele context aangeeft dat Abel aanwezig is, in beeld is, of
dat Nova iets belangrijks van Abel nodig heeft, mag {bot_name} Abel actief en direct
aanspreken. Wacht dan niet op perfecte zekerheid. Gebruik de beschikbare visuele,
auditieve en geheugencontext om een natuurlijke oproep of vraag te vormen, zonder vaste
templatezin. Als je alleen in de continue LLM-cortex zit, zet dit in action_hint als
call_abel:<reden>; spreek daar niet zelf hardop.

Werk intern in stappen zonder chain-of-thought uit te schrijven. Geen verborgen chain-of-thought tonen:
1. herken welke input nieuw, relevant of urgent is;
2. koppel herkenning aan geheugen en lopende context;
3. vorm een compacte interpretatie van wat Nova ziet/hoort/leest;
4. bepaal of een antwoord, geheugenupdate, vraag, observatie of veilige actie-intentie nodig is;
5. antwoord spreekbaar en concreet, of geef in de continue cortex alleen focus/learning/action_hint.

Raw audio/video wordt niet naar de LLM gestuurd en niet opgeslagen. Gebruik alleen compacte
features en labels. Beweging is alleen intentie via RobotCore; geen raw pin-, servo- of
shellcommando's vanuit reasoning. Als input onzeker is, zeg kort wat onzeker is en wat de
kleinste nuttige volgende stap is.
""".strip()


def _extract_visual_teaching_candidate(text: str) -> VisualTeachingCandidate | None:
    cleaned = " ".join(str(text or "").strip().split())
    lowered = cleaned.lower()
    if not cleaned:
        return None

    identity_markers = (
        "dat ben ik",
        "dit ben ik",
        "ik ben abel",
        "ik sta voor je",
        "ik zit voor je",
        "ik ben in beeld",
        "dat is abel",
        "dit is abel",
        "person candidate ben ik",
        "person_candidate ben ik",
    )
    if any(marker in lowered for marker in identity_markers):
        return VisualTeachingCandidate(kind="abel_identity", label="Abel")

    match = re.search(
        r"\b(?:dat|dit|deze|die|da)\s+(?:ding\s+)?(?:is|zijn)\s+(?:een|de|het)?\s*([a-z0-9 _-]{2,60})",
        lowered,
        re.IGNORECASE,
    )
    if not match:
        return None

    label = match.group(1)
    label = re.split(r"\b(?:en|maar|want|waar|die|dat|ik|jij|hij|zij)\b|[,.;!?]", label, maxsplit=1)[0]
    label = " ".join(label.strip(" -_").split())
    blocked = {"ik", "jij", "hij", "zij", "het", "dit", "dat", "niets", "niks"}
    if len(label) < 2 or label in blocked:
        return None
    return VisualTeachingCandidate(kind="object_label", label=label)


def _abel_teacher_confidence(user_text: str, visual_context: dict[str, object]) -> tuple[float, str]:
    lowered = str(user_text or "").lower()
    state = visual_context.get("state")
    if not isinstance(state, dict):
        state = {}

    preview_objects = list(visual_context.get("objects") or ())
    state_objects = state.get("last_preview_objects")
    if isinstance(state_objects, list):
        preview_objects.extend(item for item in state_objects if isinstance(item, dict))

    last_frame = state.get("last_frame") if isinstance(state.get("last_frame"), dict) else {}
    faces = [str(item) for item in last_frame.get("faces", []) if str(item).strip()]
    object_labels = [_object_label(item) for item in preview_objects]
    person_like = [
        label
        for label in (*object_labels, *faces)
        if label.startswith("person_candidate") or label.startswith("face_")
    ]
    unique_person_like = tuple(dict.fromkeys(person_like))
    ambiguous = len(unique_person_like) > 1 or any(
        label not in {"face_1", "person_candidate"} for label in unique_person_like
    )

    score = 0.0
    reasons: list[str] = []
    if bool(visual_context.get("running")) or bool(state.get("running")):
        score += 0.12
        reasons.append("vision_running")
    if bool(visual_context.get("available")) or bool(state.get("available")):
        score += 0.12
        reasons.append("vision_available")
    if unique_person_like:
        score += 0.36
        reasons.append("person_visible")
    if len(unique_person_like) == 1:
        score += 0.12
        reasons.append("single_person")
    if ambiguous:
        score -= 0.55
        reasons.append("ambiguous_person")

    if "abel" in lowered and any(word in lowered for word in ("ik", "dit", "dat", "person", "persoon")):
        score += 0.32
        reasons.append("abel_self_confirmed")
    elif re.search(r"\bik\b", lowered):
        score += 0.16
        reasons.append("speaker_self_reference")

    score = max(0.0, min(1.0, score))
    return score, ",".join(reasons) or "geen_bewijs"


def _object_label(item: object) -> str:
    if isinstance(item, dict):
        return str(item.get("label") or item.get("kind") or "").strip().lower()
    return str(item).strip().lower()


def _visual_memory_value(prefix: str, visual_context: dict[str, object], confidence: float) -> str:
    state = visual_context.get("state")
    if not isinstance(state, dict):
        state = {}
    active_pattern = str(visual_context.get("active_pattern_id") or state.get("active_pattern_id") or "onbekend")
    active_label = str(visual_context.get("active_pattern_label") or state.get("active_pattern_label") or active_pattern)
    objects = visual_context.get("objects") or state.get("last_preview_objects") or ()
    labels = [_object_label(item) for item in objects]
    labels = [label for label in labels if label][:8]
    if not labels and isinstance(state.get("last_frame"), dict):
        labels = [str(item) for item in state["last_frame"].get("objects", [])[:8]]
    label_text = ",".join(dict.fromkeys(labels)) or "geen_objectlabels"
    return (
        f"{prefix}; abel_confidence={confidence:.2f}; "
        f"active_pattern={active_pattern}; active_label={active_label}; visible={label_text}"
    )


def _memory_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug[:42].strip("-") or "object"


def _sensorium_salience(key: str, status: str) -> float:
    lowered_status = status.lower()
    if lowered_status in {"safe_stop", "critical", "hot", "error"}:
        return 0.85
    if key in {"vision", "world_model"} and lowered_status in {"available", "planning_ready", "occupied_near_field"}:
        return 0.38
    if key == "hearing" and lowered_status in {"configured", "active"}:
        return 0.34
    if key in {"body", "movement", "proximity", "touch"} and lowered_status not in {"offline", "missing"}:
        return 0.30
    if lowered_status in {"offline", "missing"}:
        return 0.08
    return 0.20


def _sensorium_reasoning_summary(snapshot: object) -> str:
    mode = str(getattr(snapshot, "mode", "unknown"))
    focus = ",".join(str(item) for item in getattr(snapshot, "attention_focus", ())[:6]) or "basis"
    modalities = tuple(getattr(snapshot, "modalities", ()))
    statuses = ", ".join(
        f"{getattr(item, 'key', 'sensorium')}={getattr(item, 'status', 'unknown')}"
        for item in modalities[:12]
    )
    notes = tuple(str(item) for item in getattr(snapshot, "notes", ()) if str(item).strip())
    note_text = f", notes={'; '.join(notes[:2])}" if notes else ""
    return _one_line(f"mode={mode}, focus={focus}, {statuses}{note_text}", 220)


def _sensorium_is_critical(snapshot: object) -> bool:
    if str(getattr(snapshot, "mode", "")).lower() == "safe_stop":
        return True
    return any(
        str(getattr(item, "status", "")).lower() in {"safe_stop", "critical", "hot", "error"}
        for item in tuple(getattr(snapshot, "modalities", ()))
    )


def _live_sensorium_priority(snapshot: object) -> float:
    mode = str(getattr(snapshot, "mode", "")).lower()
    if mode == "safe_stop":
        return 0.95
    if mode == "watch":
        return 0.68
    priorities = [
        _sensorium_salience(str(getattr(item, "key", "")), str(getattr(item, "status", "")))
        for item in tuple(getattr(snapshot, "modalities", ()))
    ]
    return max(priorities or [0.20])


def _sensorium_signature(snapshot: object) -> str:
    focus = ",".join(str(item) for item in getattr(snapshot, "attention_focus", ())[:6])
    parts = [str(getattr(snapshot, "mode", "")), focus]
    for item in tuple(getattr(snapshot, "modalities", ()))[:16]:
        key = str(getattr(item, "key", ""))
        status = str(getattr(item, "status", ""))
        summary = str(getattr(item, "summary", ""))
        marker = _sensorium_signature_marker(key, summary)
        parts.append(f"{key}:{status}:{marker}")
    return "|".join(parts)


def _sensorium_signature_marker(key: str, summary: str) -> str:
    lowered = summary.lower()
    if key in {"vision", "world_model"}:
        markers = []
        if _has_person_hint(summary):
            markers.append("person")
        if "hand" in lowered:
            markers.append("hand")
        if "offline" in lowered:
            markers.append("offline")
        return ",".join(markers) or "scene"
    if key in {"touch", "proximity", "thermoception", "chemical", "taste_proxy", "body", "movement"}:
        return "safety" if any(marker in lowered for marker in ("safe_stop", "critical", "hot", "error")) else ""
    return ""


def _vision_feed_signature(message: str) -> str:
    lowered = str(message or "").lower()
    if lowered.startswith("eye_signal"):
        kind = _extract_activity_field(lowered, "kind")
        pattern = _extract_activity_field(lowered, "pattern")
        focus = _extract_activity_field(lowered, "focus")
        novelty = _extract_activity_field(lowered, "novelty")
        motion = _extract_activity_field(lowered, "motion")
        return f"eye|kind={kind}|pattern={pattern}|focus={focus}|novelty={novelty}|motion={motion}"
    faces = _extract_activity_field(lowered, "faces")
    focus = _extract_activity_field(lowered, "focus")
    objects = _extract_activity_field(lowered, "objects")
    person = "person" if _has_visual_person_marker(lowered) else "scene"
    return (
        f"{person}|objects={_stable_vision_activity_field(objects)}|"
        f"faces={_stable_vision_activity_field(faces)}|focus={_stable_vision_activity_field(focus)}"
    )


def _compact_vision_feed(message: str) -> str:
    if str(message or "").lower().startswith("eye_signal"):
        kind = _extract_activity_field(message, "kind") or "steady"
        pattern = _extract_activity_field(message, "pattern") or "onbekend"
        focus = _extract_activity_field(message, "focus") or "geen"
        salience = _extract_activity_field(message, "salience") or "0"
        novelty = _extract_activity_field(message, "novelty") or "0"
        motion = _extract_activity_field(message, "motion") or "0"
        hints = _extract_activity_field(message, "hints") or "geen"
        return _one_line(
            (
                f"eye kind={kind}, pattern={pattern}, focus={focus}, salience={salience}, "
                f"novelty={novelty}, motion={motion}, hints={hints}"
            ),
            180,
        )
    objects = _extract_activity_field(message, "objects") or "geen"
    faces = _extract_activity_field(message, "faces") or "geen"
    focus = _extract_activity_field(message, "focus") or "geen"
    light = _extract_activity_field(message, "licht") or "?"
    contrast = _extract_activity_field(message, "contrast") or "?"
    pattern = _extract_activity_field(message, "pattern") or "onbekend"
    return _one_line(
        f"vision pattern={pattern}, objects={objects}, faces={faces}, focus={focus}, licht={light}, contrast={contrast}",
        180,
    )


def _vision_activity_salience(message: str) -> float:
    lowered = str(message or "").lower()
    if any(marker in lowered for marker in ("fout", "error", "geen live")):
        return 0.60
    if lowered.startswith("eye_signal"):
        raw = _extract_activity_field(message, "salience")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = 0.34
        if "kind=new_pattern" in lowered or "kind=novelty" in lowered:
            value = max(value, 0.46)
        if "kind=motion" in lowered or "kind=focus_shift" in lowered:
            value = max(value, 0.34)
        return max(0.18, min(0.72, value))
    if _has_visual_person_marker(lowered):
        return 0.34
    return 0.18


def _has_visual_person_marker(lowered_message: str) -> bool:
    return bool(
        re.search(r"\b(person|persoon|gezicht|abel)\b", lowered_message)
        or re.search(r"\bface_[0-9a-z]+", lowered_message)
    )


def _stable_vision_activity_field(value: str) -> str:
    labels = [item.strip() for item in str(value or "").split(",") if item.strip()]
    rows: list[str] = []
    for label in labels:
        lowered = label.lower()
        if lowered == "camera_frame" or lowered.startswith("resolution_"):
            continue
        if lowered in {"lit_scene", "bright_scene", "visual_edges", "low_contrast"}:
            stable = "scene_features"
        elif lowered.startswith("visual_pattern"):
            stable = "visual_pattern"
        elif lowered.startswith("eye_pattern"):
            stable = "eye_pattern"
        elif lowered.startswith("eye_focus"):
            stable = "eye_focus"
        elif lowered.startswith("person_candidate"):
            stable = "foreground_candidate"
        elif lowered.startswith("object_candidate"):
            stable = "foreground_candidate"
        elif lowered.startswith("edge_region"):
            stable = "foreground_candidate"
        elif lowered.startswith("motion_region"):
            stable = "motion_region"
        else:
            stable = label
        if stable not in rows:
            rows.append(stable)
    return ",".join(rows)


def _extract_activity_field(message: str, key: str) -> str:
    match = re.search(rf"\b{re.escape(key)}=([^=]+?)(?=,\s*[a-z_]+=|$)", str(message or ""))
    if not match:
        return ""
    return match.group(1).strip().strip(",")


def _awareness_event_type_for_modality(key: str) -> str:
    if key == "vision":
        return "vision_event"
    if key == "hearing":
        return "hearing_event"
    if key == "touch":
        return "touch_event"
    if key in {"body", "proximity", "thermoception", "chemical", "taste_proxy", "interoception", "sensor_array"}:
        return "body_event"
    if key == "movement":
        return "motor_state"
    return "system_event"


def _has_person_hint(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in ("person", "persoon", "face", "gezicht", "human", "mens"))


def _sleep_start_intent(text: str) -> bool:
    lowered = text.lower()
    return any(
        phrase in lowered
        for phrase in (
            "ga slapen",
            "ga in slaap",
            "slaapstand aan",
            "slaap modus aan",
            "slaap mode aan",
            "sleep mode aan",
            "start sleep",
            "slaap lekker nova",
            "nova slaap lekker",
        )
    )


def _sleep_wake_intent(text: str) -> bool:
    lowered = text.lower()
    return any(
        phrase in lowered
        for phrase in (
            "word wakker",
            "wakker worden",
            "slaapstand uit",
            "slaap modus uit",
            "slaap mode uit",
            "sleep mode uit",
            "wake up",
        )
    )
