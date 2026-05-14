from __future__ import annotations

import json
import queue
import re
import threading
import tkinter as tk
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from tkinter import scrolledtext, ttk

from nova_core.log_rotation import rotate_file_if_needed

from .brain import NovaBrain
from .config import Settings
from .project_context import list_safe_project_files
from .speech_input_core import (
    SpeechInputCore,
    SpeechInputProgress,
    filter_talk_request,
    should_stop_talk_mode,
)
from .thought_core import ThoughtSnapshot
from .voice_core import VoiceCore


Event = tuple[str, Any]
PREVIEW_WIDTH = 320
PREVIEW_HEIGHT = 240
PREVIEW_ASPECT_RATIO = 4 / 3
PREVIEW_MIN_WIDTH = 180
PREVIEW_MIN_HEIGHT = 135
PREVIEW_MAX_WIDTH = 640
PREVIEW_MAX_HEIGHT = 480
PREVIEW_REFRESH_MS = 33
VOICE_APP_LOG_MAX_BYTES = 10 * 1024 * 1024
VOICE_APP_LOG_BACKUPS = 3


class NovaVoiceApp:
    def __init__(
        self,
        *,
        root: tk.Tk,
        settings: Settings,
        brain: NovaBrain,
        voice: VoiceCore,
        speech: SpeechInputCore,
    ) -> None:
        self.root = root
        self.settings = settings
        self.brain = brain
        self.voice = voice
        self.speech = speech
        self.events: queue.Queue[Event] = queue.Queue()
        self.reply_queue: queue.Queue[tuple[str, str] | None] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.reply_worker: threading.Thread | None = None
        self.reply_lock = threading.Lock()
        self.project_file_items: set[str] = set()
        self.project_item_status: dict[str, str] = {}
        self.last_user_text = ""
        self.mic_phase = "idle"
        self.mic_rms = 0.0
        self.mic_elapsed = 0.0
        self.mic_updated_at = 0.0
        self.last_activity_mic_phase = ""
        self.last_activity_brain_key = ""
        self.last_activity_modalities: dict[str, str] = {}
        self.last_live_activity_at = 0.0
        self.last_state_write_at = 0.0
        self.last_thought_summary = ""
        self.last_thought_at = 0.0
        self.last_thought_activity_at = 0.0
        self.last_neural_activity_at = 0.0
        self.last_neural_activity_mode = ""
        self.last_user_interaction_at = time.monotonic()
        self.brain_scanner_paused = False
        self.camera_preview_photo: tk.PhotoImage | None = None
        self.last_preview_updated_at = ""
        self.preview_width = PREVIEW_WIDTH
        self.preview_height = PREVIEW_HEIGHT
        self.object_list_last_text = ""
        self.object_list_last_update_at = 0.0
        self.log_path = Path("data/nova_voice_app.log")
        self.system_audit_path = _resolve_root_path(
            self.settings.system_root_path,
            self.settings.system_audit_path,
        )
        self.system_audit_position = _file_size(self.system_audit_path)

        self.voice.enabled = True
        self.voice.voice_only = True
        self.brain.activity_callback = self._activity
        self.brain.thoughts.activity_callback = self._thought_activity
        self.brain.start_thinking()

        self.status_var = tk.StringVar(value="Gereed.")
        self.mode_var = tk.StringVar(value=self._mode_text())
        self.provider_api_var = tk.BooleanVar(value=_is_api_provider(self.settings.provider))
        self.provider_status_var = tk.StringVar(value=self._provider_status_text())
        self._log("app gestart")
        self._log(self._mode_text())
        self._build_ui()
        self._append_activity("app", "gestart")
        self._append_activity("mode", self._mode_text())
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self._drain_events)
        self.root.after(250, self._refresh_brain_scanner)
        self.root.after(500, self._refresh_perception_preview)
        self.root.after(1000, self._refresh_system_audit)

    def start(self) -> None:
        self.stop_event.clear()
        if not self.reply_worker or not self.reply_worker.is_alive():
            self.reply_worker = threading.Thread(target=self._reply_loop, daemon=True)
            self.reply_worker.start()
        if not self.worker or not self.worker.is_alive():
            self.worker = threading.Thread(target=self._listen_loop, daemon=True)
            self.worker.start()
        self._set_status("Luisteren...")
        self._activity("hearing", "luisterloop gestart")

    def stop(self) -> None:
        self.stop_event.set()
        self.reply_queue.put(None)
        self._set_status("Stop aangevraagd...")
        self._activity("app", "stop aangevraagd")

    def close(self) -> None:
        self._activity("app", "sluiten")
        self.stop_event.set()
        self.reply_queue.put(None)
        self.brain.stop_thinking()
        self.brain.activity_callback = None
        self.brain.thoughts.activity_callback = None
        self.root.destroy()

    def _build_ui(self) -> None:
        self.root.title("Nova Spraak")
        self.root.geometry("1720x920")
        self.root.minsize(1500, 820)

        frame = ttk.Frame(self.root, padding=16)
        frame.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=2, minsize=620)
        frame.columnconfigure(1, weight=1, minsize=640)
        frame.rowconfigure(0, weight=1)

        left = ttk.Frame(frame, padding=(0, 0, 12, 0))
        right = ttk.Frame(frame, padding=(12, 0, 0, 0))
        left.grid(row=0, column=0, sticky="nsew")
        right.grid(row=0, column=1, sticky="nsew")

        left.columnconfigure(0, weight=1)
        left.rowconfigure(2, weight=2)
        left.rowconfigure(3, weight=1)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        right.rowconfigure(1, weight=0)

        self._build_chat_panel(left)
        self._build_project_panel(right)
        self._refresh_project_tree()

    def _build_chat_panel(self, frame: ttk.Frame) -> None:
        header = ttk.Label(frame, text="Nova spraakinput", font=("Segoe UI", 16, "bold"))
        header.grid(row=0, column=0, sticky="w")

        mode_frame = ttk.Frame(frame)
        mode_frame.grid(row=1, column=0, sticky="ew", pady=(4, 12))
        mode_frame.columnconfigure(0, weight=1)

        mode = ttk.Label(mode_frame, textvariable=self.mode_var)
        mode.grid(row=0, column=0, sticky="w")

        provider_frame = ttk.Frame(mode_frame)
        provider_frame.grid(row=0, column=1, sticky="e")
        ttk.Label(provider_frame, text="LLM").grid(row=0, column=0, padx=(0, 6))
        ttk.Label(provider_frame, text="Lokaal").grid(row=0, column=1)
        self.provider_api_toggle = ttk.Checkbutton(
            provider_frame,
            text="API",
            variable=self.provider_api_var,
            command=self._toggle_llm_provider,
        )
        self.provider_api_toggle.grid(row=0, column=2, padx=(8, 6))
        ttk.Label(provider_frame, textvariable=self.provider_status_var).grid(row=0, column=3)

        reasoning_frame = ttk.Frame(frame)
        reasoning_frame.grid(row=2, column=0, sticky="nsew")
        reasoning_frame.columnconfigure(0, weight=1)
        reasoning_frame.rowconfigure(1, weight=1)
        ttk.Label(reasoning_frame, text="Reasoning", font=("Segoe UI", 11, "bold")).grid(row=0, column=0, sticky="w")
        self.reasoning_log = scrolledtext.ScrolledText(
            reasoning_frame,
            height=14,
            wrap="word",
            font=("Consolas", 9),
            state="disabled",
        )
        self.reasoning_log.grid(row=1, column=0, sticky="nsew", pady=(4, 0))

        room_frame = ttk.Frame(frame)
        room_frame.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
        room_frame.columnconfigure(0, weight=1)
        room_frame.rowconfigure(1, weight=1)
        ttk.Label(room_frame, text="Gesprek", font=("Segoe UI", 11, "bold")).grid(row=0, column=0, sticky="w")
        self.chat_room = scrolledtext.ScrolledText(
            room_frame,
            height=9,
            wrap="word",
            font=("Consolas", 9),
            state="disabled",
        )
        self.chat_room.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        self.chat_room.tag_configure("speaker_jij", foreground="#005a9e")
        self.chat_room.tag_configure("speaker_nova", foreground="#5a287d")
        self.chat_room.tag_configure("speaker_system", foreground="#555555")
        self.chat_room.tag_configure("speaker_systeem", foreground="#555555")

        input_frame = ttk.Frame(frame)
        input_frame.grid(row=4, column=0, sticky="ew", pady=(12, 0))
        input_frame.columnconfigure(0, weight=1)

        self.text_input = ttk.Entry(input_frame)
        self.text_input.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.text_input.bind("<Return>", lambda _event: self.submit_text())
        self.text_input.focus_set()

        ttk.Button(input_frame, text="Stuur", command=self.submit_text).grid(row=0, column=1)

        bottom = ttk.Frame(frame)
        bottom.grid(row=5, column=0, sticky="ew", pady=(12, 0))
        bottom.columnconfigure(0, weight=1)

        status = ttk.Label(bottom, textvariable=self.status_var)
        status.grid(row=0, column=0, sticky="w")

        buttons = ttk.Frame(bottom)
        buttons.grid(row=0, column=1, sticky="e")

        ttk.Button(buttons, text="Start", command=self.start).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(buttons, text="Stop", command=self.stop).grid(row=0, column=1)

    def _build_project_panel(self, frame: ttk.Frame) -> None:
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)

        tabs = ttk.Notebook(frame)
        tabs.grid(row=0, column=0, sticky="nsew")

        project_tab = ttk.Frame(tabs, padding=6)
        scanner_tab = ttk.Frame(tabs, padding=6)
        activity_tab = ttk.Frame(tabs, padding=6)
        camera_tab = ttk.Frame(tabs, padding=6)
        tabs.add(project_tab, text="Projectmap")
        tabs.add(camera_tab, text="Camera")
        tabs.add(scanner_tab, text="Brainscanner")
        tabs.add(activity_tab, text="Acties")

        project_tab.columnconfigure(0, weight=1)
        project_tab.rowconfigure(1, weight=1)
        scanner_tab.columnconfigure(0, weight=1)
        scanner_tab.rowconfigure(1, weight=1)
        activity_tab.columnconfigure(0, weight=1)
        activity_tab.rowconfigure(1, weight=1)
        camera_tab.columnconfigure(0, weight=1)
        camera_tab.rowconfigure(0, weight=1)

        header = ttk.Frame(project_tab)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)

        ttk.Label(header, text="Projectmap", font=("Segoe UI", 14, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Button(header, text="Vernieuw", command=self._refresh_project_tree).grid(row=0, column=1, sticky="e")

        tree_frame = ttk.Frame(project_tab)
        tree_frame.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        tree_frame.columnconfigure(0, weight=1)
        tree_frame.rowconfigure(0, weight=1)

        self.project_tree = ttk.Treeview(tree_frame, show="tree", selectmode="browse")
        self.project_tree.grid(row=0, column=0, sticky="nsew")
        self.project_tree.bind("<<TreeviewSelect>>", lambda _event: self._show_selected_project_file())
        self.project_tree.tag_configure("project_inspect", background="#fff3bf")
        self.project_tree.tag_configure("project_edit", background="#ffd9a8")
        self.project_tree.tag_configure("project_saved", background="#c9f5d2")
        self.project_tree.tag_configure("project_failed", background="#ffd0d0")
        self.project_tree.tag_configure("project_validate", background="#d7e8ff")

        tree_scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.project_tree.yview)
        tree_scroll.grid(row=0, column=1, sticky="ns")
        self.project_tree.configure(yscrollcommand=tree_scroll.set)

        scanner_header = ttk.Frame(scanner_tab)
        scanner_header.grid(row=0, column=0, sticky="ew")
        scanner_header.columnconfigure(0, weight=1)
        ttk.Label(scanner_header, text="Brainscanner", font=("Segoe UI", 12, "bold")).grid(
            row=0,
            column=0,
            sticky="w",
        )
        self.brain_scanner_pause_button = ttk.Button(
            scanner_header,
            text="Pauze",
            command=self._toggle_brain_scanner_pause,
        )
        self.brain_scanner_pause_button.grid(row=0, column=1, sticky="e")

        self.brain_scanner = scrolledtext.ScrolledText(
            scanner_tab,
            height=10,
            wrap="none",
            font=("Consolas", 9),
            state="disabled",
        )
        self.brain_scanner.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        self._set_brain_scanner("Brainscanner start...")

        activity_header = ttk.Frame(activity_tab)
        activity_header.grid(row=0, column=0, sticky="ew")
        activity_header.columnconfigure(0, weight=1)
        ttk.Label(activity_header, text="Acties", font=("Segoe UI", 12, "bold")).grid(
            row=0,
            column=0,
            sticky="w",
        )

        self.activity_log = scrolledtext.ScrolledText(
            activity_tab,
            height=10,
            wrap="word",
            font=("Consolas", 9),
            state="disabled",
        )
        self.activity_log.grid(row=1, column=0, sticky="nsew", pady=(4, 0))

        self._build_perception_panel(camera_tab)

    def _build_perception_panel(self, frame: ttk.Frame) -> None:
        panel = ttk.Frame(frame)
        panel.grid(row=0, column=0, sticky="nsew")
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(1, weight=1)
        panel.rowconfigure(3, weight=1)
        self.camera_preview_panel = panel

        ttk.Label(panel, text="Camera + detecties", font=("Segoe UI", 9, "bold")).grid(
            row=0,
            column=0,
            sticky="w",
            padx=(4, 4),
        )

        camera_frame = ttk.Frame(panel, width=self.preview_width, height=self.preview_height)
        camera_frame.grid(row=1, column=0, sticky="n", padx=4, pady=(2, 8))
        camera_frame.grid_propagate(False)
        self.camera_preview_frame = camera_frame

        self.camera_preview_canvas = tk.Canvas(
            camera_frame,
            width=self.preview_width,
            height=self.preview_height,
            bg="#111111",
            highlightthickness=1,
            highlightbackground="#777777",
        )
        self.camera_preview_canvas.grid(row=0, column=0, sticky="nsew")
        self._clear_preview_canvas(self.camera_preview_canvas, "geen live beeld")

        ttk.Label(panel, text="Herkende objecten/patronen", font=("Segoe UI", 9, "bold")).grid(
            row=2,
            column=0,
            sticky="w",
            padx=4,
        )
        self.object_list = scrolledtext.ScrolledText(
            panel,
            height=5,
            wrap="word",
            font=("Consolas", 8),
            state="disabled",
        )
        self.object_list.grid(row=3, column=0, sticky="nsew", padx=4, pady=(2, 4))
        panel.bind("<Configure>", lambda _event: self._update_preview_layout())

    def _refresh_project_tree(self) -> None:
        self.project_tree.delete(*self.project_tree.get_children())
        self.project_file_items.clear()

        files = list_safe_project_files(self.settings)
        if not files:
            self.project_tree.insert("", "end", iid="empty", text="Geen veilige projectbestanden gevonden")
            self._set_status("Geen veilige projectbestanden gevonden.")
            self._activity("project", "geen veilige projectbestanden gevonden")
            return

        for rel_path in files:
            parent = ""
            parts = rel_path.split("/")
            for index, part in enumerate(parts):
                is_file = index == len(parts) - 1
                prefix = "file:" if is_file else "dir:"
                item_path = "/".join(parts[: index + 1])
                item_id = prefix + item_path
                if self.project_tree.exists(item_id):
                    parent = item_id
                    continue
                self.project_tree.insert(parent, "end", iid=item_id, text=part)
                status = self.project_item_status.get(item_id)
                if status:
                    self.project_tree.item(item_id, tags=(_project_status_tag(status),))
                parent = item_id
                if is_file:
                    self.project_file_items.add(item_id)

        for child in self.project_tree.get_children():
            self.project_tree.item(child, open=True)
        self._set_status(f"{len(files)} veilige projectbestanden zichtbaar. Brainscanner actief.")
        self._activity("project", f"{len(files)} veilige projectbestanden zichtbaar")

    def _show_selected_project_file(self) -> None:
        selection = self.project_tree.selection()
        if not selection:
            return
        item_id = selection[0]
        if item_id not in self.project_file_items:
            self._set_status("Map geselecteerd. Brainscanner blijft live.")
            self._activity("project", "map geselecteerd")
            return

        rel_path = item_id.removeprefix("file:")
        self._set_status(f"Bestand geselecteerd: {rel_path}. Brainscanner blijft live.")
        self._activity("project", f"bestand geselecteerd: {rel_path}")

    def _mark_project_files(self, files: list[str], status: str) -> None:
        if not files:
            return
        for rel_path in files:
            self._set_project_item_status(rel_path, status)
        self._set_status(f"Projectmap: {len(files)} bestand(en) status={status}.")

    def _set_project_item_status(self, rel_path: str, status: str) -> None:
        normalized = rel_path.strip().replace("\\", "/").strip("/")
        if not normalized:
            return
        parts = normalized.split("/")
        for index in range(len(parts)):
            is_file = index == len(parts) - 1
            prefix = "file:" if is_file else "dir:"
            item_id = prefix + "/".join(parts[: index + 1])
            self.project_item_status[item_id] = status
            if self.project_tree.exists(item_id):
                self.project_tree.item(item_id, tags=(_project_status_tag(status),))
                parent = self.project_tree.parent(item_id)
                while parent:
                    self.project_tree.item(parent, open=True)
                    parent = self.project_tree.parent(parent)
        file_id = "file:" + normalized
        if self.project_tree.exists(file_id):
            self.project_tree.see(file_id)

    def _handle_project_activity_marker(self, source: str, message: str) -> None:
        if source == "project-files":
            action, files = _parse_project_files_activity(message)
            status = "inspect" if action in {"", "inspect", "read"} else action
            self._mark_project_files(files, status)
            if files:
                self._log(f"projectmap mark {status}: {', '.join(files)}")
            return
        if source == "system":
            action, rel_path = _parse_system_activity(message)
            if rel_path:
                self._set_project_item_status(rel_path, action)

    def _set_brain_scanner(self, text: str) -> None:
        try:
            yview = self.brain_scanner.yview()
            scroll_position = yview[0] if yview else 0.0
        except tk.TclError:
            scroll_position = 0.0
        self.brain_scanner.configure(state="normal")
        self.brain_scanner.delete("1.0", "end")
        self.brain_scanner.insert("1.0", text)
        self.brain_scanner.yview_moveto(scroll_position)
        self.brain_scanner.configure(state="disabled")

    def _toggle_brain_scanner_pause(self) -> None:
        self.brain_scanner_paused = not self.brain_scanner_paused
        label = "Hervat" if self.brain_scanner_paused else "Pauze"
        self.brain_scanner_pause_button.configure(text=label)
        state = "gepauzeerd" if self.brain_scanner_paused else "live"
        self._set_status(f"Brainscanner {state}.")
        self._activity("scanner", state)

    def submit_text(self) -> None:
        user_text = self.text_input.get().strip()
        if not user_text:
            return
        self.text_input.delete(0, "end")
        self.last_user_interaction_at = time.monotonic()
        self.last_user_text = user_text
        self._log(f"getypt: {user_text}")
        self._activity("input", f"tekst: {_short(user_text, 120)}")
        self._put("room", ("Jij", user_text))
        if self._handle_local_app_command(user_text):
            return
        route, routed_text = _route_chatroom_text(user_text)
        del route

        user_text = routed_text

        if should_stop_talk_mode(user_text):
            self.stop_event.set()
            self._set_status("Gestopt via tekstcommando.")
            self._activity("app", "stop via tekstcommando")
            return

        self._enqueue_answer(user_text, "tekst")

    def _handle_local_app_command(self, text: str) -> bool:
        command = _local_app_command(text)
        if command is None:
            return False
        target, payload = command
        if target == "vision-live":
            result = self.brain.vision_live.handle_console_command(payload)
            self._put("status", result)
            self._activity("vision", result)
            self._put("room", ("Nova", result))
            return True
        return False

    def _listen_loop(self) -> None:
        self._put("status", "Luisteren...")
        self._log("luisteren gestart")
        while not self.stop_event.is_set():
            result = self.speech.listen_once(progress_callback=self._speech_progress)
            if self.stop_event.is_set():
                break

            if not result.ok:
                if result.message != "Geen spraak gehoord.":
                    self._log(f"listen fout: {result.message}")
                    self._put("status", result.message)
                    self._activity("hearing", result.message)
                continue

            user_text = result.text.strip()
            if not user_text:
                continue

            self.brain.publish_speech_transcript(user_text, kind="transcript")
            self.last_user_interaction_at = time.monotonic()
            self.last_user_text = user_text
            self._log(f"gehoord: {user_text}")
            self._activity("hearing", f"transcript: {_short(user_text, 120)}")
            if should_stop_talk_mode(user_text):
                self._put("heard", user_text)
                self._put("status", "Gestopt via stemcommando.")
                self._log("gestopt via stemcommando")
                self._activity("app", "stop via stemcommando")
                self.stop_event.set()
                break

            gate = filter_talk_request(
                user_text,
                wake_words=self.settings.talk_wake_words,
                require_wake_word=self.settings.talk_require_wake_word,
                min_request_chars=self.settings.talk_min_request_chars,
            )
            if not gate.should_answer:
                self.brain.publish_speech_transcript(user_text, kind="background_transcript")
                stored = self.brain.subconscious.add_observation(user_text, source="microfoon")
                if stored:
                    self._log(f"subconscious opgeslagen: {user_text}")
                    self._put("status", "Onderlaag bijgewerkt. Geen API-call.")
                    self._activity("subconscious", "spraak opgeslagen zonder model-call")
                else:
                    self._put("status", f"Lokaal genegeerd: {gate.reason}.")
                    self._activity("hearing", f"lokaal genegeerd: {gate.reason}")
                self._log(f"lokaal genegeerd: {gate.reason}")
                continue

            self.last_user_text = gate.text
            self._put("heard", gate.text)
            self._activity("input", f"wake-request: {_short(gate.text, 120)}")
            self._enqueue_answer(gate.text, "spraak")

        self._put("status", "Gestopt.")
        self._log("luisteren gestopt")

    def _enqueue_answer(self, user_text: str, source: str) -> None:
        cleaned = " ".join(str(user_text).strip().split())
        if not cleaned:
            return
        self.reply_queue.put((cleaned, source))
        self._activity("thinking", f"antwoord queued ({source}); luisteren blijft actief")

    def _reply_loop(self) -> None:
        self._activity("thinking", "antwoord-worker gestart")
        while not self.stop_event.is_set():
            try:
                item = self.reply_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            user_text, source = item
            self._answer_and_speak(user_text, source)
            self.reply_queue.task_done()
        self._activity("thinking", "antwoord-worker gestopt")

    def _answer_and_speak(self, user_text: str, source: str) -> None:
        with self.reply_lock:
            self._put("status", "Nova denkt...")
            self._activity("thinking", f"start ({source})")
            self._log(f"api start ({source}): {user_text}")
            self._log(f"aandacht start ({source}): brain bepaalt context uit signalen")
            try:
                answer = self.brain.chat_turn(user_text).answer
            except Exception as exc:  # pragma: no cover - provider/network path
                self._log(f"api fout ({source}): {exc.__class__.__name__}: {exc}")
                self._put("status", f"AI-fout: {exc}")
                self._activity("error", f"AI-fout: {exc}")
                return

            self._put("status", "Nova spreekt...")
            self._put("room", ("Nova", answer))
            self._activity("answer", f"volledig antwoord: {_short(answer, 420)}")
            self._log(f"api klaar ({source}): antwoord_chars={len(answer)}")
            self._activity("voice", "spraakuitvoer start")
            spoken = self.voice.speak(answer)
            if not spoken.ok:
                self._log(f"voice fout ({source}): {spoken.message}")
                self._put("status", f"Voice-fout: {spoken.message}")
                self._activity("error", f"voice-fout: {spoken.message}")
                return
            self._log(f"voice klaar ({source})")
            self._activity("voice", "spraakuitvoer klaar")
            if not self.stop_event.is_set():
                self._put("status", "Luisteren...")

    def _mode_text(self) -> str:
        wake = self.settings.talk_wake_words if self.settings.talk_require_wake_word else "uit"
        subconscious = "aan" if self.settings.subconscious_audio_enabled else "uit"
        thoughts = "aan" if self.settings.thoughts_enabled else "uit"
        vision = "live" if self.settings.vision_live_enabled else self.settings.vision_driver
        sleep = "aan" if self.brain.sleep.is_sleeping() else "uit"
        workspace = "aan" if self.settings.conscious_workspace_enabled else "uit"
        llm_mode = "denktank-continu" if self.settings.llm_cognition_enabled else "denktank"
        gpu = f"gpu-layers={self.settings.local_gpu_layers}" if self.settings.local_gpu_layers > 0 else "gpu=uit"
        return (
            f"ai={self.settings.provider} | {gpu} | {self.speech.status_text()} | wake-word={wake} | "
            f"onderlaag={subconscious} | vision={vision} | workspace={workspace} | llm={llm_mode} | "
            f"gedachten={thoughts} | slaap={sleep} | antwoord=alleen stem"
        )

    def _provider_status_text(self) -> str:
        if _is_api_provider(self.settings.provider):
            return f"API {self.settings.openai_model}"
        if _is_local_provider(self.settings.provider):
            return "Lokaal local_server"
        return self.settings.provider

    def _toggle_llm_provider(self) -> None:
        target = "api" if self.provider_api_var.get() else "local"
        previous_api = _is_api_provider(self.settings.provider)
        if hasattr(self, "provider_api_toggle"):
            self.provider_api_toggle.configure(state="disabled")
        try:
            self.settings = self.brain.switch_provider(target)
        except Exception as exc:  # pragma: no cover - GUI guard
            self.provider_api_var.set(previous_api)
            self._set_status(f"LLM-wissel mislukt: {exc}")
            self._activity("model", f"provider-switch fout: {exc}")
        else:
            self.provider_api_var.set(_is_api_provider(self.settings.provider))
            self.provider_status_var.set(self._provider_status_text())
            self.mode_var.set(self._mode_text())
            self._set_status(f"LLM: {self._provider_status_text()}")
            self._activity("model", f"runtime provider={self.settings.provider}")
        finally:
            if hasattr(self, "provider_api_toggle"):
                self.provider_api_toggle.configure(state="normal")

    def _put(self, kind: str, value: Any) -> None:
        self.events.put((kind, value))

    def _drain_events(self) -> None:
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "heard":
                self._append_chat_room("Jij", str(value))
            elif kind == "status":
                self._set_status(str(value))
            elif kind == "activity":
                source, message = value
                self._handle_project_activity_marker(str(source), str(message))
                self._append_activity(str(source), str(message))
            elif kind == "room":
                speaker, message = value
                self._append_chat_room(str(speaker), str(message))
            elif kind == "mic":
                phase, rms, elapsed = value
                self.mic_phase = str(phase)
                self.mic_rms = float(rms)
                self.mic_elapsed = float(elapsed)
                self.mic_updated_at = time.monotonic()
        self.root.after(100, self._drain_events)

    def _refresh_brain_scanner(self) -> None:
        try:
            scanner_user_text = self.last_user_text
            if self.mic_phase == "recording" and self.mic_rms >= self.settings.speech_input_silence_threshold:
                scanner_user_text = f"{scanner_user_text} spraak microfoon hearing".strip()
            sensorium_snapshot = self.brain.sensorium.capture_snapshot()
            sample = self.brain.sensorium.body_input.read_sample()
            body_snapshot = self.brain.sensorium.body.evaluate(sample.signals)
            reflex_output = self.brain.sensorium.reflex.evaluate(body_snapshot)
            snapshot = self.brain.android_brain.evaluate(
                user_text=scanner_user_text,
                sensorium_snapshot=sensorium_snapshot,
                body_snapshot=body_snapshot,
                reflex_output=reflex_output,
            )
            self._queue_sensorium_activity(sensorium_snapshot)
            self._queue_brain_activity(snapshot)
            now = time.monotonic()
            if now - self.last_state_write_at >= 1.0:
                self.last_state_write_at = now
                self.brain.sensorium.write_snapshot(sensorium_snapshot)
                self.brain.android_brain.write_snapshot(snapshot)
            if now - self.last_live_activity_at >= 10.0:
                self.last_live_activity_at = now
                focus = ",".join(snapshot.attention_focus[:3]) if snapshot.attention_focus else "basis"
                sleep_state = "sleeping" if self.brain.sleep.is_sleeping() else "awake"
                self._activity(
                    "live",
                    (
                        f"mic={self.mic_phase} rms={self.mic_rms:.5f}, "
                        f"sensorium={sensorium_snapshot.mode}, brain={snapshot.mode}, sleep={sleep_state}, "
                        f"focus={focus}"
                    ),
                )
            mic_age = time.monotonic() - self.mic_updated_at if self.mic_updated_at else 999.0
            self.mode_var.set(self._mode_text())
            neural_status = self.brain.neural_core.latest_context_text()
            workspace_status = self.brain.conscious_workspace.context_text()
            text = _brain_scan_text(
                snapshot,
                mic_phase=self.mic_phase,
                mic_rms=self.mic_rms,
                mic_elapsed=self.mic_elapsed,
                mic_age=mic_age,
                sleep_status=self.brain.sleep.status_text(),
                llm_cognition_status=self.brain.llm_cognition_status_text(),
                autonomy_status=self.brain.autonomy_status_text(),
                neural_status=neural_status,
                workspace_status=workspace_status,
            )
        except Exception as exc:  # pragma: no cover - GUI runtime guard
            text = f"Brainscanner fout: {exc.__class__.__name__}: {exc}"
        if not self.brain_scanner_paused:
            self._set_brain_scanner(text)
        self.root.after(250, self._refresh_brain_scanner)

    def _refresh_perception_preview(self) -> None:
        try:
            self._update_preview_layout()
            preview = self.brain.vision_live.latest_preview()
            available = bool(preview.get("available"))
            updated_at = str(preview.get("updated_at") or "")
            if available:
                if updated_at != self.last_preview_updated_at:
                    self.last_preview_updated_at = updated_at
                    self._set_preview_image(
                        self.camera_preview_canvas,
                        preview.get("normal_png"),
                        attr_name="camera_preview_photo",
                        fallback="geen live beeld",
                    )
            elif self.camera_preview_photo is None:
                self._clear_preview_canvas(self.camera_preview_canvas, "geen live beeld")
                self.camera_preview_photo = None
                self.last_preview_updated_at = ""
            self._set_object_list(preview)
        except Exception as exc:  # pragma: no cover - GUI runtime guard
            if hasattr(self, "object_list"):
                self._set_object_list({"errors": (f"{exc.__class__.__name__}: {exc}",)})
        self.root.after(PREVIEW_REFRESH_MS, self._refresh_perception_preview)

    def _update_preview_layout(self) -> None:
        if not hasattr(self, "camera_preview_panel"):
            return
        panel_width = int(self.camera_preview_panel.winfo_width() or 0)
        panel_height = int(self.camera_preview_panel.winfo_height() or 0)
        if panel_width <= 1 or panel_height <= 1:
            return

        available_width = max(PREVIEW_MIN_WIDTH, panel_width - 24)
        available_height = max(PREVIEW_MIN_HEIGHT, panel_height - 190)
        width = min(PREVIEW_MAX_WIDTH, available_width, int(available_height * PREVIEW_ASPECT_RATIO))
        height = int(width / PREVIEW_ASPECT_RATIO)
        if height > PREVIEW_MAX_HEIGHT:
            height = PREVIEW_MAX_HEIGHT
            width = int(height * PREVIEW_ASPECT_RATIO)
        width = max(PREVIEW_MIN_WIDTH, width)
        height = max(PREVIEW_MIN_HEIGHT, height)

        if width == self.preview_width and height == self.preview_height:
            return
        self.preview_width = width
        self.preview_height = height
        for widget in (self.camera_preview_frame, self.camera_preview_canvas):
            widget.configure(width=width, height=height)
        self.brain.vision_live.set_preview_size(width, height)

    def _set_preview_image(
        self,
        canvas: tk.Canvas,
        png_data: object,
        *,
        attr_name: str,
        fallback: str,
    ) -> None:
        if not isinstance(png_data, (bytes, bytearray)) or not png_data:
            self._clear_preview_canvas(canvas, fallback)
            setattr(self, attr_name, None)
            return
        photo = tk.PhotoImage(data=bytes(png_data), format="PPM")
        canvas.delete("all")
        canvas.create_image(self.preview_width // 2, self.preview_height // 2, anchor="center", image=photo)
        setattr(self, attr_name, photo)

    def _clear_preview_canvas(self, canvas: tk.Canvas, text: str) -> None:
        canvas.delete("all")
        canvas.create_text(
            self.preview_width // 2,
            self.preview_height // 2,
            text=text,
            fill="#dddddd",
            font=("Segoe UI", 10),
        )

    def _set_object_list(self, preview: dict[str, object]) -> None:
        if not hasattr(self, "object_list"):
            return
        objects = preview.get("objects")
        errors = tuple(str(item) for item in preview.get("errors", ()) if str(item).strip())
        lines = [
            f"live={str(bool(preview.get('available'))).lower()} "
            f"frame={preview.get('frame_count', 0)} {_preview_fps_text(preview)}",
            f"pattern={preview.get('active_pattern_label') or preview.get('active_pattern_id') or 'geen'}",
        ]
        if errors:
            lines.extend(f"error: {error}" for error in errors)
        if isinstance(objects, tuple) and objects:
            for item in objects:
                label = str(item.get("label", "object"))
                object_id = str(item.get("id", "obj"))
                kind = str(item.get("kind", "object"))
                color = str(item.get("color", ""))
                box = item.get("box", ())
                pixels = int(item.get("pixels", 0) or 0)
                source = str(item.get("source", "") or "")
                source_text = f" source={source}" if source else ""
                lines.append(f"{object_id} {color} {kind}: {label}{source_text} pixels~{pixels} bbox={box}")
        else:
            lines.append("geen objecten/patronen zichtbaar")
        text = "\n".join(lines)
        now = time.monotonic()
        if text == self.object_list_last_text:
            return
        if now - self.object_list_last_update_at < 0.45 and not errors:
            return
        view = self.object_list.yview()
        at_bottom = view[1] >= 0.98
        self.object_list.configure(state="normal")
        self.object_list.delete("1.0", "end")
        self.object_list.insert("1.0", text)
        self.object_list.configure(state="disabled")
        if at_bottom:
            self.object_list.see("end")
        else:
            self.object_list.yview_moveto(view[0])
        self.object_list_last_text = text
        self.object_list_last_update_at = now

    def _refresh_system_audit(self) -> None:
        try:
            if not self.system_audit_path.exists():
                self.root.after(1000, self._refresh_system_audit)
                return
            size = self.system_audit_path.stat().st_size
            if size < self.system_audit_position:
                self.system_audit_position = 0
            with self.system_audit_path.open("r", encoding="utf-8", errors="replace") as handle:
                handle.seek(self.system_audit_position)
                text = handle.read()
                self.system_audit_position = handle.tell()
            for line in text.splitlines():
                status, rel_path = _parse_system_audit_line(
                    line,
                    root_path=self.settings.system_root_path,
                )
                if not rel_path:
                    continue
                self._set_project_item_status(rel_path, status)
                self._activity("system", f"{status}: {rel_path}")
        except OSError as exc:
            self._activity("system", f"audit-fout: {exc}")
        self.root.after(1000, self._refresh_system_audit)

    def _speech_progress(self, progress: SpeechInputProgress) -> None:
        self._put("mic", (progress.phase, progress.rms, progress.elapsed_seconds))
        self.brain.publish_hearing_progress(
            phase=progress.phase,
            rms=progress.rms,
            elapsed_seconds=progress.elapsed_seconds,
            peak=progress.peak,
            zero_crossing_rate=progress.zero_crossing_rate,
            spectral_centroid_hz=progress.spectral_centroid_hz,
            sound_present=progress.sound_present,
            speech_like=progress.speech_like,
            event_type=progress.event_type,
            loudness=progress.loudness,
        )
        if progress.phase != self.last_activity_mic_phase:
            self.last_activity_mic_phase = progress.phase
            self._activity(
                "hearing",
                (
                    f"{progress.phase} {progress.event_type} "
                    f"rms={progress.rms:.5f} peak={progress.peak:.5f} "
                    f"zcr={progress.zero_crossing_rate:.3f} "
                    f"centroid={progress.spectral_centroid_hz:.0f}Hz "
                    f"elapsed={progress.elapsed_seconds:.1f}s"
                ),
            )

    def _thought_activity(self, snapshot: ThoughtSnapshot) -> None:
        focus = f" focus={','.join(snapshot.focus[:4])}" if snapshot.focus else ""
        self.last_thought_summary = snapshot.summary
        self.last_thought_at = time.monotonic()
        if snapshot.trigger == "timer" and self.last_thought_at - self.last_thought_activity_at < 10.0:
            return
        self.last_thought_activity_at = self.last_thought_at
        self._activity(
            "thought",
            (
                f"{snapshot.trigger} #{snapshot.tick_index} "
                f"satisfaction={snapshot.satisfaction:.2f}: {_short(snapshot.summary, 260)}{focus}"
            ),
        )

    def _queue_sensorium_activity(self, sensorium_snapshot: object) -> None:
        for item in sensorium_snapshot.modalities:
            previous = self.last_activity_modalities.get(item.key)
            if previous == item.status:
                continue
            self.last_activity_modalities[item.key] = item.status
            self._activity("sensorium", f"{item.key}={item.status}")

    def _queue_brain_activity(self, snapshot: object) -> None:
        focus = ",".join(snapshot.attention_focus[:3]) if snapshot.attention_focus else "basis"
        key = f"{snapshot.mode}|{snapshot.action_gate}|{focus}"
        if key == self.last_activity_brain_key:
            return
        self.last_activity_brain_key = key
        self._activity(
            "brain",
            f"mode={snapshot.mode}, gate={snapshot.action_gate}, focus={focus}, arousal={snapshot.arousal:.2f}",
        )

    def _append_reasoning(self, source: str, message: str) -> None:
        if not hasattr(self, "reasoning_log"):
            return
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"{stamp} [{source}] {message}\n"
        self.reasoning_log.configure(state="normal")
        self.reasoning_log.insert("end", line)
        _trim_scrolled_text(self.reasoning_log, max_lines=260)
        self.reasoning_log.see("end")
        self.reasoning_log.configure(state="disabled")

    def _append_chat_room(self, speaker: str, text: str) -> None:
        if not hasattr(self, "chat_room"):
            return
        stamp = datetime.now().strftime("%H:%M:%S")
        tag = "speaker_" + speaker.lower().replace(" ", "_")
        line = f"{stamp} {speaker}> {text}\n"
        self.chat_room.configure(state="normal")
        start = self.chat_room.index("end-1c")
        self.chat_room.insert("end", line)
        end = self.chat_room.index("end-1c")
        self.chat_room.tag_add(tag, start, end)
        _trim_scrolled_text(self.chat_room, max_lines=260)
        self.chat_room.see("end")
        self.chat_room.configure(state="disabled")
        self._log(f"room [{speaker}] {text}")

    def _set_status(self, value: str) -> None:
        self.status_var.set(value)

    def _activity(self, source: str, message: str) -> None:
        if source == "neural":
            compact = _compact_neural_activity(message)
            mode = _neural_activity_mode(compact)
            now = time.monotonic()
            if mode == self.last_neural_activity_mode and now - self.last_neural_activity_at < 10.0:
                return
            self.last_neural_activity_at = now
            self.last_neural_activity_mode = mode
            message = compact
        self._put("activity", (source, message))

    def _append_activity(self, source: str, message: str) -> None:
        if not hasattr(self, "activity_log"):
            return
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"{stamp} [{source}] {message}\n"
        self.activity_log.configure(state="normal")
        self.activity_log.insert("end", line)
        _trim_scrolled_text(self.activity_log, max_lines=220)
        self.activity_log.see("end")
        self.activity_log.configure(state="disabled")
        if _is_reasoning_activity_source(source) and _should_append_reasoning_activity(source, message):
            self._append_reasoning(source, message)
        self._log(f"activity [{source}] {message}")

    def _log(self, message: str) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            rotate_file_if_needed(
                self.log_path,
                max_bytes=VOICE_APP_LOG_MAX_BYTES,
                backups=VOICE_APP_LOG_BACKUPS,
            )
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{stamp} {message}\n")
        except OSError:
            pass


def _brain_scan_text(
    snapshot: object,
    *,
    mic_phase: str,
    mic_rms: float,
    mic_elapsed: float,
    mic_age: float,
    sleep_status: str,
    llm_cognition_status: str = "",
    autonomy_status: str = "",
    neural_status: str = "",
    workspace_status: str = "",
) -> str:
    regions = sorted(snapshot.regions, key=lambda region: (-region.activation, region.key))
    focus = ", ".join(snapshot.attention_focus) if snapshot.attention_focus else "basis"
    phase = mic_phase if mic_age <= 2.0 else "idle"
    rms = mic_rms if mic_age <= 2.0 else 0.0
    lines = [
        f"Nova Brainscanner live - {datetime.now().strftime('%H:%M:%S')}",
        f"mode={snapshot.mode} | gate={snapshot.action_gate}",
        f"arousal={snapshot.arousal:.2f} | inhibition={snapshot.inhibition:.2f} | focus={focus}",
        f"input={phase} {_level_bar(rms)} rms={rms:.5f} elapsed={mic_elapsed:.1f}s",
        f"sleep={sleep_status}",
        f"llm={llm_cognition_status}" if llm_cognition_status else "llm=geen continue cortex-status",
        f"autonomy={autonomy_status}" if autonomy_status else "autonomy=geen intentie-status",
        f"neural={neural_status}" if neural_status else "neural=geen snapshot",
        f"workspace={workspace_status}" if workspace_status else "workspace=geen snapshot",
        "bron=SensoriumCore + AndroidBrainCore lokaal; LLM-cortex is actieve keuze-laag wanneer ingeschakeld",
        "",
        "Region activity:",
    ]
    for region in regions:
        lines.append(
            f"{region.key:<20} {_activation_bar(region.activation)} "
            f"{region.activation:.2f} {region.runtime_status}"
        )
    if snapshot.notes:
        lines.extend(["", "Notes:", *[f"- {note}" for note in snapshot.notes]])
    return "\n".join(lines)


def _activation_bar(value: float, *, width: int = 18) -> str:
    clamped = max(0.0, min(1.0, float(value)))
    filled = round(clamped * width)
    return "[" + ("#" * filled) + ("." * (width - filled)) + "]"


def _level_bar(value: float, *, width: int = 18, floor: float = 0.0015, ceiling: float = 0.08) -> str:
    if value <= floor:
        percent = 0.0
    elif value >= ceiling:
        percent = 1.0
    else:
        percent = (value - floor) / (ceiling - floor)
    filled = round(percent * width)
    return "[" + ("#" * filled) + ("." * (width - filled)) + "]"


def _trim_scrolled_text(widget: Any, *, max_lines: int) -> None:
    try:
        line_count = int(widget.index("end-1c").split(".", 1)[0])
    except (tk.TclError, ValueError):
        return
    if line_count <= max_lines:
        return
    delete_to = f"{line_count - max_lines}.0"
    widget.delete("1.0", delete_to)


def _preview_fps_text(preview: dict[str, object]) -> str:
    target_fps = float(preview.get("target_fps", 0.0) or 0.0)
    camera_fps = float(preview.get("camera_read_fps", preview.get("fps", 0.0)) or 0.0)
    if target_fps > 0:
        return f"fixed={target_fps:.1f}fps cam={camera_fps:.1f}fps"
    return f"fps={camera_fps:.1f}"


def _short(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _compact_neural_activity(message: str) -> str:
    cleaned = " ".join(message.split())
    match = re.search(
        r"NeuralCore mode=([^,]+), neurons=(\d+), synapses=(\d+), fired=(\d+), avg=([0-9.]+)",
        cleaned,
    )
    if not match:
        return _short(cleaned, 180)
    mode, neurons, synapses, fired, average = match.groups()
    return (
        f"mode={mode}, neurons={neurons}, synapses={synapses}, "
        f"fired={fired}, avg={average}"
    )


def _neural_activity_mode(message: str) -> str:
    match = re.search(r"\bmode=([^,\s]+)", message)
    return match.group(1) if match else ""


def _is_reasoning_activity_source(source: str) -> bool:
    return source in {
        "attention",
        "autonomy",
        "brain",
        "cognitive",
        "drive",
        "llm",
        "llm-cognition",
        "model",
        "neural",
        "reasoning-feed",
        "regulator",
        "thinking",
        "thought",
        "workspace",
    }


def _should_append_reasoning_activity(source: str, message: str) -> bool:
    if source != "reasoning-feed":
        return True
    lowered = message.lower()
    if lowered.startswith("live_feed/sensorium"):
        return False
    if lowered.startswith("live_feed/vision"):
        return any(marker in lowered for marker in ("person", "persoon", "face_", "gezicht_", "abel"))
    return True


def _route_chatroom_text(text: str) -> tuple[str, str]:
    cleaned = text.strip()
    lowered = cleaned.lower()
    for prefix in ("nova:", "noba:"):
        if lowered.startswith(prefix):
            return "nova", cleaned.split(":", 1)[1].strip()
    return "nova", cleaned


def _local_app_command(text: str) -> tuple[str, str] | None:
    cleaned = text.strip()
    lowered = cleaned.lower()
    for prefix in ("/vision-live", "/vision live", "/visionlive"):
        if lowered == prefix:
            return "vision-live", "status"
        if lowered.startswith(prefix + " "):
            return "vision-live", cleaned[len(prefix) :].strip()
    return None


def _project_status_tag(status: str) -> str:
    return {
        "inspect": "project_inspect",
        "read": "project_inspect",
        "edit": "project_edit",
        "saved": "project_saved",
        "failed": "project_failed",
        "validate": "project_validate",
    }.get(status, "project_inspect")


def _parse_project_files_activity(message: str) -> tuple[str, list[str]]:
    try:
        payload = json.loads(message)
    except json.JSONDecodeError:
        return "inspect", _split_file_list(message)
    if not isinstance(payload, dict):
        return "inspect", []
    action = str(payload.get("action", "inspect")).strip().lower() or "inspect"
    files = payload.get("files", [])
    if not isinstance(files, list):
        return action, []
    clean_files = [
        str(item).replace("\\", "/").strip("/")
        for item in files
        if str(item).strip()
    ]
    return action, clean_files


def _parse_system_activity(message: str) -> tuple[str, str]:
    status, _, rel_path = message.partition(":")
    status = status.strip().lower()
    rel_path = rel_path.strip().replace("\\", "/").strip("/")
    if status not in {"inspect", "read", "edit", "saved", "failed", "validate"}:
        return "", ""
    return status, rel_path


def _parse_system_audit_line(line: str, *, root_path: Path) -> tuple[str, str]:
    marker_status = (
        (" candidate-failed ", "failed"),
        (" rollback ", "failed"),
        (" candidate ", "edit"),
        (" implemented ", "saved"),
        ("] write ", "saved"),
        ("] append ", "saved"),
    )
    for marker, status in marker_status:
        if marker not in line:
            continue
        tail = line.split(marker, 1)[1].strip()
        raw_path = _extract_audit_path(tail)
        rel_path = _to_project_rel_path(raw_path, root_path=root_path)
        if rel_path:
            return status, rel_path
    return "", ""


def _extract_audit_path(text: str) -> str:
    lowered = text.lower()
    endings = sorted(
        [".yaml", ".json", ".toml", ".ps1", ".txt", ".yml", ".md", ".py"],
        key=len,
        reverse=True,
    )
    best_index = -1
    best_extension = ""
    for extension in endings:
        index = lowered.find(extension)
        if index >= 0 and (best_index < 0 or index < best_index):
            best_index = index
            best_extension = extension
    if best_index >= 0:
        return text[: best_index + len(best_extension)].strip().strip('"')
    return text.split(" Backup:", 1)[0].strip().strip('"')


def _to_project_rel_path(raw_path: str, *, root_path: Path) -> str:
    if not raw_path:
        return ""
    candidate = Path(raw_path)
    root = Path(root_path).resolve()
    try:
        if candidate.is_absolute():
            return str(candidate.resolve().relative_to(root)).replace("\\", "/")
    except (OSError, ValueError):
        return ""
    return raw_path.replace("\\", "/").strip("/")


def _split_file_list(value: str) -> list[str]:
    return [
        item.strip().replace("\\", "/").strip("/")
        for item in re.split(r"[|,]", value)
        if item.strip()
    ]


def _resolve_root_path(root_path: Path, path: Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (Path(root_path).resolve() / candidate).resolve()


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _is_api_provider(provider: str) -> bool:
    return str(provider or "").strip().lower() in {"openai", "chatgpt"}


def _is_local_provider(provider: str) -> bool:
    return str(provider or "").strip().lower() in {
        "local_server",
        "llama-server",
        "server",
        "local",
        "lokaal",
        "llama",
        "llama.cpp",
    }


def run_voice_app(
    *,
    settings: Settings,
    brain: NovaBrain,
    voice: VoiceCore,
    speech: SpeechInputCore,
) -> int:
    root = tk.Tk()
    app = NovaVoiceApp(
        root=root,
        settings=settings,
        brain=brain,
        voice=voice,
        speech=speech,
    )
    app.start()
    root.mainloop()
    return 0
