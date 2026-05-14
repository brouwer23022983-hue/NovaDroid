from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import scrolledtext, ttk
from typing import Any

from .config import Settings
from .providers import build_provider
from .trainer_core import build_teacher_core


Event = tuple[str, Any]


class NovaTeacherApp:
    def __init__(self, *, root: tk.Tk, settings: Settings) -> None:
        self.root = root
        self.settings = settings
        self.teacher = build_teacher_core(settings)
        self.events: queue.Queue[Event] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.last_idle_log_at = 0.0
        self.last_dialogue_at = 0.0
        self.start_dialogue_done = False

        self.status_var = tk.StringVar(value="Teacher gereed.")
        self._build_ui()
        self._start()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(250, self._drain_events)
        self.root.after(1500, self._refresh_status)

    def _build_ui(self) -> None:
        self.root.title("Nova Teacher")
        self.root.geometry("920x620")

        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x")
        ttk.Label(header, text="Nova Teacher", font=("Segoe UI", 18, "bold")).pack(side="left")
        ttk.Button(header, text="Stop", command=self._close).pack(side="right")
        ttk.Button(header, text="Run once", command=self._run_once_async).pack(side="right", padx=(0, 8))

        self.meta = ttk.Label(outer, text="", anchor="w")
        self.meta.pack(fill="x", pady=(8, 10))

        panes = ttk.PanedWindow(outer, orient="horizontal")
        panes.pack(fill="both", expand=True)

        left = ttk.Frame(panes)
        right = ttk.Frame(panes)
        panes.add(left, weight=2)
        panes.add(right, weight=1)

        ttk.Label(left, text="Teacher acties", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.log = scrolledtext.ScrolledText(left, wrap="word", height=24)
        self.log.pack(fill="both", expand=True, pady=(6, 0))
        self.log.configure(state="disabled")

        ttk.Label(right, text="Laatste lessen", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.lessons = scrolledtext.ScrolledText(right, wrap="word", height=24)
        self.lessons.pack(fill="both", expand=True, pady=(6, 0))
        self.lessons.configure(state="disabled")

        ttk.Label(outer, textvariable=self.status_var, anchor="w").pack(fill="x", pady=(10, 0))

    def _start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        self.stop_event.clear()
        self.worker = threading.Thread(target=self._watch_loop, name="NovaTeacherWorker", daemon=True)
        self.worker.start()
        self._put("log", "watch gestart")

    def _watch_loop(self) -> None:
        while not self.stop_event.is_set():
            pending = bool(self.teacher.pending_events(limit=1))
            autonomous_due = (
                self.settings.teacher_autonomy_enabled
                and self._seconds_until_next_dialogue() <= 0.0
            )
            if not self.start_dialogue_done or pending or autonomous_due:
                self.start_dialogue_done = True
                self._run_dialogue_once()
            else:
                self._update_idle_status()
            self.stop_event.wait(max(2.0, self.settings.teacher_poll_seconds))

    def _run_once_async(self) -> None:
        threading.Thread(target=self._run_dialogue_once, name="NovaTeacherRunOnce", daemon=True).start()

    def _run_once(self) -> None:
        teacher_settings = replace(
            self.settings,
            provider=self.settings.teacher_provider,
            fallback_provider=self.settings.teacher_fallback_provider,
            openai_model=self.settings.teacher_model,
            max_output_tokens=self.settings.teacher_max_output_tokens,
            voice_only=False,
        )
        try:
            provider = build_provider(teacher_settings)
            lessons = self.teacher.run_once(provider=provider, provider_settings=teacher_settings)
        except Exception as exc:  # pragma: no cover - provider/runtime path
            self._put("log", f"fout: {exc.__class__.__name__}: {exc}")
            return
        if not lessons:
            now = time.monotonic()
            if now - self.last_idle_log_at >= 30.0:
                self.last_idle_log_at = now
                self._put("log", "geen pending trainingsitems")
            return
        for lesson in lessons:
            self._put("log", f"les {lesson.event_id}: {lesson.context_line()}")
        self._put("refresh", None)

    def _run_dialogue_once(self) -> None:
        self.last_dialogue_at = time.monotonic()
        teacher_settings = replace(
            self.settings,
            provider=self.settings.teacher_provider,
            fallback_provider=self.settings.teacher_fallback_provider,
            openai_model=self.settings.teacher_model,
            max_output_tokens=self.settings.teacher_max_output_tokens,
            voice_only=False,
        )
        try:
            provider = build_provider(teacher_settings)
            results = self.teacher.run_dialogue_once(
                provider=provider,
                provider_settings=teacher_settings,
                nova_responder=self._ask_nova,
                max_rounds=2,
            )
        except Exception as exc:  # pragma: no cover - provider/runtime path
            self._put("log", f"fout: {exc.__class__.__name__}: {exc}")
            return
        if not results:
            self._put("log", "geen trainingsronde uitgevoerd")
            return
        for result in results:
            self._put("log", result.summary())
        self._put("refresh", None)

    def _seconds_until_next_dialogue(self) -> float:
        if self.last_dialogue_at <= 0.0:
            return 0.0
        return max(0.0, self.settings.teacher_autonomy_interval_seconds - (time.monotonic() - self.last_dialogue_at))

    def _update_idle_status(self) -> None:
        if self.settings.teacher_autonomy_enabled:
            remaining = int(self._seconds_until_next_dialogue())
            minutes = max(0, remaining // 60)
            seconds = max(0, remaining % 60)
            self._put("status", f"idle, volgende teacher-dialoog over {minutes:02d}:{seconds:02d}")
        else:
            self._put("status", "idle, wacht op Nova of Run once")

    def _ask_nova(self, challenge: str) -> str:
        from .brain import NovaBrain
        from .memory import MemoryStore

        sidecar = _teacher_sidecar_dir(self.settings)
        nova_settings = replace(
            self.settings,
            provider="native",
            teacher_enabled=False,
            voice_enabled=False,
            voice_only=True,
            memory_path=sidecar / "nova_teacher_dialogue.sqlite3",
            subconscious_path=sidecar / "nova_teacher_subconscious.jsonl",
            thoughts_path=sidecar / "nova_teacher_thoughts.jsonl",
            presence_path=sidecar / "nova_teacher_presence.jsonl",
            sleep_state_path=sidecar / "nova_teacher_sleep_state.json",
            sleep_log_path=sidecar / "nova_teacher_sleep_log.jsonl",
            neural_state_path=sidecar / "nova_teacher_neural.json",
            neuro_state_path=sidecar / "nova_teacher_neuro.json",
            sensorium_state_path=sidecar / "nova_teacher_sensorium.json",
            android_brain_state_path=sidecar / "nova_teacher_android_brain.json",
            awareness_core_enabled=False,
            awareness_state_path=sidecar / "nova_teacher_awareness.json",
            awareness_journal_path=sidecar / "nova_teacher_awareness.jsonl",
            thoughts_enabled=False,
            presence_enabled=False,
        )
        brain = NovaBrain(
            settings=nova_settings,
            memory=MemoryStore(nova_settings.memory_path),
            provider=build_provider(nova_settings),
        )
        try:
            return brain.chat_turn(challenge).answer
        finally:
            brain.stop_thinking()

    def _refresh_status(self) -> None:
        self.meta.configure(text=self.teacher.status_text())
        self._set_lessons(self.teacher.lessons_text(limit=12))
        self.root.after(1500, self._refresh_status)

    def _put(self, kind: str, value: Any) -> None:
        self.events.put((kind, value))

    def _drain_events(self) -> None:
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self._append_log(str(value))
            elif kind == "status":
                self.status_var.set(str(value))
            elif kind == "refresh":
                self._refresh_status()
        self.root.after(250, self._drain_events)

    def _append_log(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log.configure(state="normal")
        self.log.insert("end", f"{stamp} {text}\n")
        _trim_text(self.log, max_lines=220)
        self.log.see("end")
        self.log.configure(state="disabled")
        self.status_var.set(text)

    def _set_lessons(self, text: str) -> None:
        self.lessons.configure(state="normal")
        self.lessons.delete("1.0", "end")
        self.lessons.insert("end", text)
        self.lessons.configure(state="disabled")

    def _close(self) -> None:
        self.stop_event.set()
        self.root.after(100, self.root.destroy)


def run_teacher_app(settings: Settings) -> int:
    root = tk.Tk()
    NovaTeacherApp(root=root, settings=settings)
    root.mainloop()
    return 0


def _trim_text(widget: scrolledtext.ScrolledText, *, max_lines: int) -> None:
    line_count = int(widget.index("end-1c").split(".", 1)[0])
    if line_count <= max_lines:
        return
    widget.delete("1.0", f"{line_count - max_lines}.0")


def _teacher_sidecar_dir(settings: Settings) -> Path:
    path = settings.teacher_state_path.parent / "runtime"
    path.mkdir(parents=True, exist_ok=True)
    return path
