from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .config import Settings
from .eye_signal_core import EyeSignalSnapshot, build_autonomous_eye_core
from .vision_core import (
    VisionFrame,
    _apply_camera_orientation,
    _frame_from_opencv,
    _frame_shape,
    _load_cv2,
    _now,
    _open_capture,
    _read_json_frame,
    _set_capture_size,
)


ActivityCallback = Callable[[str, str], None]

_FEATURE_KEYS = (
    "brightness",
    "contrast",
    "edge_density",
    "blue_mean",
    "green_mean",
    "red_mean",
    "face_presence",
)
PREVIEW_WIDTH = 320
PREVIEW_HEIGHT = 240
PREVIEW_MIN_WIDTH = 160
PREVIEW_MIN_HEIGHT = 120
PREVIEW_MAX_WIDTH = 960
PREVIEW_MAX_HEIGHT = 720
VISION_LIVE_STALE_SECONDS = 5.0
FIXED_CAMERA_FPS = 30.0


@dataclass(frozen=True)
class VisualPattern:
    id: str
    label: str
    created_at: str
    updated_at: str
    seen_count: int
    vector: tuple[float, ...]
    hints: tuple[str, ...]


class VisionLiveCore:
    """Live camera stream processor.

    The camera is kept open as a live sensor. Raw pixels are used only in RAM
    for immediate feature extraction, then discarded. Disk state contains
    compact features and learned pattern prototypes only.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.activity_callback: ActivityCallback | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._patterns = self._load_patterns()
        self._patterns_dirty = False
        self._last_pattern_write_at = 0.0
        self._preview_frame_png: bytes | None = None
        self._preview_overlay_png: bytes | None = None
        self._preview_objects: tuple[dict[str, object], ...] = ()
        self._preview_updated_at = ""
        self._preview_width = PREVIEW_WIDTH
        self._preview_height = PREVIEW_HEIGHT
        self._motion_reference_gray: object | None = None
        self.eye = build_autonomous_eye_core(settings)

    def start(self) -> bool:
        if not self.settings.vision_live_enabled:
            return False
        if self.settings.vision_driver.strip().lower() not in {"opencv", "camera", "webcam"}:
            self._write_state(
                running=False,
                available=False,
                frame_count=0,
                fps=0.0,
                active_pattern=None,
                vision_frame=None,
                features={},
                errors=("live vision vereist NOVA_VISION_DRIVER=opencv",),
            )
            return False
        if self._thread and self._thread.is_alive():
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="NovaVisionLive",
            daemon=True,
        )
        self._thread.start()
        self._activity("vision", "live feed gestart; raw frames worden niet opgeslagen")
        return True

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._write_patterns_if_due(force=True)
        state = self._read_state()
        with self._lock:
            self._preview_frame_png = None
            self._preview_overlay_png = None
            self._preview_objects = ()
            self._preview_updated_at = ""
            self._motion_reference_gray = None
        self._write_state(
            running=False,
            available=False,
            frame_count=int(state.get("frame_count", 0) or 0),
            fps=float(state.get("camera_read_fps", state.get("fps", 0.0)) or 0.0),
            active_pattern=self._pattern_by_id(str(state.get("active_pattern_id") or "")),
            vision_frame=None,
            features={},
            errors=tuple(str(item) for item in state.get("errors", []) if str(item).strip()),
        )
        self.eye.write_inactive_state(reason="vision live gestopt")

    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def latest_frame(self) -> VisionFrame:
        state = self._read_state()
        if state:
            return _vision_frame_from_state(state)
        frame = _vision_frame_from_state(state)
        if frame.available:
            return frame
        return _read_json_frame(self.settings.vision_live_state_path)

    def latest_preview(self) -> dict[str, object]:
        """Return RAM-only preview images for UI display.

        Raw camera frames are not written to disk. The returned PNG bytes live
        only in memory and are overwritten by the live capture thread.
        """

        with self._lock:
            normal = self._preview_frame_png
            overlay = self._preview_overlay_png
            objects = tuple(dict(item) for item in self._preview_objects)
            updated_at = self._preview_updated_at
        state = self._read_state()
        available = _state_live_available(state) and bool(overlay)
        return {
            "available": available,
            "running": self.is_running() or (bool(state.get("running", False)) and available),
            "updated_at": updated_at or str(state.get("created_at") or ""),
            "normal_png": normal,
            "overlay_png": overlay,
            "objects": objects,
            "active_pattern_id": str(state.get("active_pattern_id") or ""),
            "active_pattern_label": str(state.get("active_pattern_label") or ""),
            "frame_count": int(state.get("frame_count", 0) or 0),
            "fps": float(state.get("fps", 0.0) or 0.0),
            "target_fps": float(state.get("target_fps", 0.0) or self.settings.vision_camera_fps),
            "camera_read_fps": float(state.get("camera_read_fps", state.get("fps", 0.0)) or 0.0),
            "errors": tuple(str(item) for item in state.get("errors", []) if str(item).strip()),
        }

    def set_preview_size(self, width: int, height: int) -> None:
        clean_width = max(PREVIEW_MIN_WIDTH, min(PREVIEW_MAX_WIDTH, int(width)))
        clean_height = max(PREVIEW_MIN_HEIGHT, min(PREVIEW_MAX_HEIGHT, int(height)))
        with self._lock:
            self._preview_width = clean_width
            self._preview_height = clean_height

    def status_text(self) -> str:
        state = self._read_state()
        available = _state_live_available(state)
        running = self.is_running() or (bool(state.get("running", False)) and available)
        pattern_count = int(state.get("pattern_count", len(self._patterns)) or 0)
        active = str(state.get("active_pattern_id") or "geen")
        frames = int(state.get("frame_count", 0) or 0)
        target_fps = float(state.get("target_fps", self.settings.vision_camera_fps) or 0.0)
        camera_fps = float(state.get("camera_read_fps", state.get("fps", 0.0)) or 0.0)
        errors = tuple(str(item) for item in state.get("errors", []) if str(item).strip())
        error_text = f", error={errors[-1]}" if errors else ""
        return (
            f"vision-live={'aan' if running else 'uit'}, available={str(available).lower()}, "
            f"camera={self.settings.vision_camera_index}, frames={frames}, "
            f"target_fps={target_fps:.1f}, camera_read_fps={camera_fps:.1f}, "
            f"patterns={pattern_count}, active={active}{error_text}"
        )

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"patterns", "memory", "patronen"}:
            return self.patterns_text()
        if command in {"json", "state"}:
            return json.dumps(self._read_state(), ensure_ascii=False, indent=2)
        if command.startswith(("label ", "teach ", "leer ")):
            return self.label_active_pattern(command.split(" ", 1)[1])
        if command.startswith(("label-id ", "teach-id ", "leer-id ")):
            parts = command.split(" ", 2)
            if len(parts) < 3:
                return "Gebruik: label-id <visual_pattern_id> <label>"
            return self.label_pattern(parts[1], parts[2])
        if command in {"start", "aan", "on"}:
            started = self.start()
            return self.status_text() if started else "vision-live kon niet starten"
        if command in {"stop", "uit", "off"}:
            self.stop()
            return self.status_text()
        return "Onbekend vision-live commando. Gebruik: status, patterns, label <naam>, label-id <id> <naam>, json, start, stop."

    def patterns_text(self) -> str:
        with self._lock:
            patterns = sorted(self._patterns, key=lambda item: (-item.seen_count, item.id))
        if not patterns:
            return "vision-patterns=geen"
        rows = []
        for pattern in patterns[:12]:
            hints = ",".join(pattern.hints[:5]) or "geen hints"
            rows.append(f"- {pattern.id}: label={pattern.label}, seen={pattern.seen_count}, hints={hints}")
        return "vision-patterns:\n" + "\n".join(rows)

    def label_active_pattern(self, label: str) -> str:
        state = self._read_state()
        pattern_id = str(state.get("active_pattern_id") or "").strip()
        if not pattern_id:
            return "Geen actief visueel patroon om te labelen."
        return self.label_pattern(pattern_id, label)

    def label_pattern(self, pattern_id: str, label: str) -> str:
        cleaned = _clean_label(label)
        if not cleaned:
            return "Label is leeg."
        normalized_id = pattern_id.strip()
        with self._lock:
            for index, pattern in enumerate(self._patterns):
                if pattern.id != normalized_id:
                    continue
                updated = replace(pattern, label=cleaned, updated_at=_now())
                self._patterns[index] = updated
                self._patterns_dirty = True
                self._write_patterns_if_due(force=True)
                self._refresh_active_label(updated)
                return f"Vision pattern gelabeld: {updated.id} = {updated.label}"
        return f"Visueel patroon niet gevonden: {normalized_id}"

    def learn_features(self, features: dict[str, float], hints: tuple[str, ...]) -> VisualPattern:
        vector = _feature_vector(features)
        now = _now()
        with self._lock:
            index, distance = _nearest_pattern(self._patterns, vector)
            should_create = index is None or distance > self.settings.vision_pattern_match_threshold
            if should_create and len(self._patterns) < max(1, self.settings.vision_max_patterns):
                pattern_id = f"visual_pattern_{len(self._patterns) + 1:03d}"
                pattern = VisualPattern(
                    id=pattern_id,
                    label=pattern_id,
                    created_at=now,
                    updated_at=now,
                    seen_count=1,
                    vector=vector,
                    hints=_merge_hints((), hints),
                )
                self._patterns.append(pattern)
            else:
                if index is None:
                    index = 0
                existing = self._patterns[index]
                rate = max(0.01, min(1.0, self.settings.vision_pattern_learning_rate))
                updated_vector = tuple(
                    round((old * (1.0 - rate)) + (new * rate), 6)
                    for old, new in zip(existing.vector, vector)
                )
                pattern = VisualPattern(
                    id=existing.id,
                    label=existing.label,
                    created_at=existing.created_at,
                    updated_at=now,
                    seen_count=existing.seen_count + 1,
                    vector=updated_vector,
                    hints=_merge_hints(existing.hints, hints),
                )
                self._patterns[index] = pattern
            self._patterns_dirty = True
            return pattern

    def _run_loop(self) -> None:
        capture = None
        frame_count = 0
        started_at = time.monotonic()
        last_state_write_at = 0.0
        last_activity_at = 0.0
        last_activity_signature = ""
        last_preview_at = 0.0
        try:
            cv2 = _load_cv2()
            capture = _open_capture(
                cv2,
                self.settings.vision_camera_index,
                self.settings.vision_camera_backend,
            )
            if not capture or not capture.isOpened():
                self._write_state(
                    running=False,
                    available=False,
                    frame_count=0,
                    fps=0.0,
                    active_pattern=None,
                    vision_frame=None,
                    features={},
                    errors=(
                        f"camera index {self.settings.vision_camera_index} niet geopend "
                        f"(backend={self.settings.vision_camera_backend})",
                    ),
                )
                return
            _set_capture_size(
                capture,
                cv2,
                width=self.settings.vision_camera_width,
                height=self.settings.vision_camera_height,
                fourcc=self.settings.vision_camera_fourcc,
                fps=FIXED_CAMERA_FPS,
            )
            target_delay = _target_frame_delay(
                fps=FIXED_CAMERA_FPS,
                fallback_interval=self.settings.vision_live_interval_seconds,
            )
            analysis_delay = _target_analysis_delay(self.settings.vision_analysis_fps)
            preview_delay = _target_preview_delay(FIXED_CAMERA_FPS)
            activity_interval = max(0.5, float(self.settings.vision_live_activity_interval_seconds))
            periodic_activity_interval = max(5.0, activity_interval * 3.0)
            last_analysis_at = 0.0
            last_eye_at = 0.0
            last_vision_frame: VisionFrame | None = None
            last_features: dict[str, float] = {}
            last_pattern: VisualPattern | None = None
            missed_reads = 0
            while not self._stop_event.is_set():
                loop_started_at = time.monotonic()
                ok, frame = capture.read()
                if not ok or frame is None:
                    missed_reads += 1
                    if missed_reads >= 3:
                        self._write_state(
                            running=True,
                            available=False,
                            frame_count=frame_count,
                            fps=_fps(frame_count, started_at),
                            active_pattern=last_pattern,
                            vision_frame=last_vision_frame,
                            features=last_features,
                            errors=("camera open, maar geen live frame ontvangen",),
                        )
                    self._stop_event.wait(target_delay)
                    continue

                missed_reads = 0
                frame = _apply_camera_orientation(cv2, frame, self.settings)
                frame_count += 1
                now = time.monotonic()
                should_analyze = last_vision_frame is None or now - last_analysis_at >= analysis_delay
                if should_analyze:
                    last_analysis_at = now
                    last_vision_frame = _frame_from_opencv(cv2, frame, self.settings)
                    last_features = _features_from_opencv_frame(cv2, frame, last_vision_frame)
                    hints = tuple(sorted(set((*last_vision_frame.objects, *last_vision_frame.faces))))
                    last_pattern = self.learn_features(last_features, hints)

                if last_vision_frame is not None and last_pattern is not None:
                    should_update_preview = now - last_preview_at >= preview_delay
                    if should_update_preview:
                        last_preview_at = now
                        if should_analyze:
                            preview_objects = self._update_preview(
                                cv2,
                                frame,
                                last_vision_frame,
                                last_pattern,
                                refresh_objects=True,
                            )
                        else:
                            self._update_fast_preview(cv2, frame)
                            with self._lock:
                                preview_objects = tuple(dict(item) for item in self._preview_objects)
                    else:
                        with self._lock:
                            preview_objects = tuple(dict(item) for item in self._preview_objects)
                    if should_analyze and should_update_preview and preview_objects:
                        last_vision_frame = _frame_with_preview_objects(last_vision_frame, preview_objects)
                        last_pattern = self._merge_pattern_hints(
                            last_pattern,
                            tuple(sorted(set((*last_vision_frame.objects, *last_vision_frame.faces)))),
                        )
                    eye_hints = tuple(
                        sorted(
                            set(
                                (
                                    *last_vision_frame.objects,
                                    *last_vision_frame.faces,
                                    *_preview_labels_from_objects(preview_objects),
                                )
                            )
                        )
                    )
                    if now - last_eye_at >= analysis_delay:
                        last_eye_at = now
                        eye_snapshot = self.eye.process_frame(
                            cv2,
                            frame,
                            frame_count=frame_count,
                            hints=eye_hints,
                        )
                        self.eye.write_state_if_due(eye_snapshot, force=eye_snapshot.emit_activity)
                        last_vision_frame = _frame_with_eye_signal(last_vision_frame, eye_snapshot)
                        last_pattern = self._merge_pattern_hints(
                            last_pattern,
                            tuple(sorted(set((*last_vision_frame.objects, *last_vision_frame.faces)))),
                        )
                        if eye_snapshot.emit_activity:
                            self._activity("vision", eye_snapshot.activity_text())

                if now - last_state_write_at >= max(0.1, self.settings.vision_live_state_interval_seconds):
                    if last_vision_frame is not None and last_pattern is not None:
                        last_state_write_at = now
                        self._write_state(
                            running=True,
                            available=True,
                            frame_count=frame_count,
                            fps=_fps(frame_count, started_at),
                            active_pattern=last_pattern,
                            vision_frame=last_vision_frame,
                            features=last_features,
                            errors=(),
                        )
                        self._write_patterns_if_due()
                if not should_analyze or last_vision_frame is None or last_pattern is None:
                    elapsed = time.monotonic() - loop_started_at
                    if elapsed < target_delay:
                        self._stop_event.wait(target_delay - elapsed)
                    continue
                signature = _activity_signature(last_pattern, last_vision_frame)
                activity_age = now - last_activity_at
                if activity_age >= activity_interval and (
                    signature != last_activity_signature or activity_age >= periodic_activity_interval
                ):
                    last_activity_at = now
                    last_activity_signature = signature
                    self._activity("vision", _vision_activity_message(last_pattern, last_vision_frame))

                elapsed = time.monotonic() - loop_started_at
                if elapsed < target_delay:
                    self._stop_event.wait(target_delay - elapsed)
        except Exception as exc:
            self._write_state(
                running=False,
                available=False,
                frame_count=frame_count,
                fps=_fps(frame_count, started_at),
                active_pattern=None,
                vision_frame=None,
                features={},
                errors=(f"{exc.__class__.__name__}: {exc}",),
            )
            self._activity("vision", f"live feed fout: {exc.__class__.__name__}: {exc}")
        finally:
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    pass
            self._write_patterns_if_due(force=True)

    def _load_patterns(self) -> list[VisualPattern]:
        path = self.settings.vision_pattern_memory_path
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        raw_patterns = data.get("patterns", []) if isinstance(data, dict) else []
        patterns: list[VisualPattern] = []
        for item in raw_patterns:
            if not isinstance(item, dict):
                continue
            vector = tuple(float(value) for value in item.get("vector", [])[: len(_FEATURE_KEYS)])
            if len(vector) != len(_FEATURE_KEYS):
                continue
            pattern_id = str(item.get("id") or f"visual_pattern_{len(patterns) + 1:03d}")
            patterns.append(
                VisualPattern(
                    id=pattern_id,
                    label=str(item.get("label") or pattern_id),
                    created_at=str(item.get("created_at") or _now()),
                    updated_at=str(item.get("updated_at") or _now()),
                    seen_count=max(1, int(item.get("seen_count", 1) or 1)),
                    vector=vector,
                    hints=tuple(str(hint) for hint in item.get("hints", []) if str(hint).strip()),
                )
            )
        return patterns

    def _write_patterns_if_due(self, *, force: bool = False) -> None:
        if not self._patterns_dirty and not force:
            return
        now = time.monotonic()
        if not force and now - self._last_pattern_write_at < 2.0:
            return
        self._last_pattern_write_at = now
        path = self.settings.vision_pattern_memory_path
        with self._lock:
            data = {
                "updated_at": _now(),
                "feature_keys": list(_FEATURE_KEYS),
                "raw_frame_storage": False,
                "note": "Geen raw camera frames. Alleen zelfgeleerde live feature patronen.",
                "patterns": [asdict(pattern) for pattern in self._patterns],
            }
            self._patterns_dirty = False
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _write_state(
        self,
        *,
        running: bool,
        available: bool,
        frame_count: int,
        fps: float,
        active_pattern: VisualPattern | None,
        vision_frame: VisionFrame | None,
        features: dict[str, float],
        errors: tuple[str, ...],
    ) -> None:
        path = self.settings.vision_live_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        target_fps = FIXED_CAMERA_FPS
        display_fps = target_fps if running and available and target_fps > 0 else fps
        data = {
            "created_at": _now(),
            "running": running,
            "available": available,
            "driver": "opencv-live",
            "camera_index": self.settings.vision_camera_index,
            "backend": self.settings.vision_camera_backend,
            "frame_count": frame_count,
            "fps": round(display_fps, 2),
            "target_fps": round(target_fps, 2),
            "camera_read_fps": round(fps, 2),
            "active_pattern_id": active_pattern.id if active_pattern else "",
            "active_pattern_label": active_pattern.label if active_pattern else "",
            "active_pattern_hints": list(active_pattern.hints) if active_pattern else [],
            "pattern_count": len(self._patterns),
            "last_features": features,
            "eye_light": _eye_light_state_from_features(features),
            "last_frame": asdict(vision_frame) if running and available and vision_frame else {},
            "last_preview_objects": self._state_preview_objects() if running and available else [],
            "errors": list(errors),
            "raw_frame_storage": False,
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _state_preview_objects(self) -> list[dict[str, object]]:
        """Compact live recognition state; no raw camera pixels are persisted."""

        with self._lock:
            objects = tuple(dict(item) for item in self._preview_objects)
        rows: list[dict[str, object]] = []
        for item in objects[:12]:
            box = item.get("box", ())
            rows.append(
                {
                    "id": str(item.get("id") or f"obj_{len(rows) + 1:02d}"),
                    "label": str(item.get("label") or "object"),
                    "kind": str(item.get("kind") or "object"),
                    "source": str(item.get("source") or ""),
                    "pixels": int(item.get("pixels", 0) or 0),
                    "parts": int(item.get("parts", 1) or 1),
                    "bbox": tuple(int(value) for value in box) if isinstance(box, (list, tuple)) and len(box) == 4 else (),
                    "skeleton": _compact_skeleton(item.get("skeleton")),
                }
            )
        return rows

    def _read_state(self) -> dict[str, object]:
        path = self.settings.vision_live_state_path
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _refresh_active_label(self, pattern: VisualPattern) -> None:
        state = self._read_state()
        if str(state.get("active_pattern_id") or "") != pattern.id:
            return
        state["active_pattern_label"] = pattern.label
        state["active_pattern_hints"] = list(pattern.hints)
        path = self.settings.vision_live_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _merge_pattern_hints(self, pattern: VisualPattern, hints: tuple[str, ...]) -> VisualPattern:
        merged = _merge_hints(pattern.hints, hints)
        if merged == pattern.hints:
            return pattern
        with self._lock:
            for index, existing in enumerate(self._patterns):
                if existing.id != pattern.id:
                    continue
                updated = replace(existing, hints=merged, updated_at=_now())
                self._patterns[index] = updated
                self._patterns_dirty = True
                return updated
        return replace(pattern, hints=merged, updated_at=_now())

    def _pattern_by_id(self, pattern_id: str) -> VisualPattern | None:
        if not pattern_id:
            return None
        with self._lock:
            for pattern in self._patterns:
                if pattern.id == pattern_id:
                    return pattern
        return None

    def _activity(self, source: str, message: str) -> None:
        callback = self.activity_callback
        if not callback:
            return
        try:
            callback(source, message)
        except Exception:
            pass

    def _update_preview(
        self,
        cv2: object,
        frame: object,
        vision_frame: VisionFrame,
        pattern: VisualPattern,
        *,
        refresh_objects: bool,
    ) -> tuple[dict[str, object], ...]:
        try:
            with self._lock:
                width = self._preview_width
                height = self._preview_height
                motion_reference = self._motion_reference_gray
                cached_objects = self._preview_objects
            normal, overlay, objects, motion_gray = _preview_images_from_frame(
                cv2,
                frame,
                vision_frame,
                pattern,
                width=width,
                height=height,
                objects=None if refresh_objects else cached_objects,
                motion_reference=motion_reference,
                skeleton_enabled=self.settings.vision_skeleton_overlay_enabled,
            )
        except Exception:
            return ()
        clean_objects = tuple(dict(item) for item in objects)
        with self._lock:
            self._preview_frame_png = normal
            self._preview_overlay_png = overlay
            self._preview_objects = clean_objects
            self._preview_updated_at = f"{time.monotonic():.6f}"
            if refresh_objects:
                self._motion_reference_gray = motion_gray
        return clean_objects

    def _update_fast_preview(self, cv2: object, frame: object) -> None:
        try:
            with self._lock:
                width = self._preview_width
                height = self._preview_height
            preview = _resize_preview(cv2, frame, width=width, height=height)
            normal = _encode_png(cv2, preview)
        except Exception:
            return
        with self._lock:
            self._preview_frame_png = normal
            self._preview_overlay_png = normal
            self._preview_updated_at = f"{time.monotonic():.6f}"


def build_vision_live_core(settings: Settings) -> VisionLiveCore:
    return VisionLiveCore(settings=settings)


def live_state_to_frame(settings: Settings) -> VisionFrame | None:
    path = settings.vision_live_state_path
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not _state_live_available(data):
        return None
    frame = _vision_frame_from_state(data)
    return frame if frame.available else None


def _vision_frame_from_state(state: dict[str, object]) -> VisionFrame:
    raw = state.get("last_frame")
    if not isinstance(raw, dict):
        raw = {}
    if not _state_live_available(state, raw):
        return _offline_live_frame(state, raw)
    objects = _tuple_from_value(raw.get("objects"))
    preview_labels = _preview_labels_from_state(state)
    if preview_labels:
        objects = tuple(dict.fromkeys((*preview_labels, *objects)))
    active_label = str(state.get("active_pattern_label") or state.get("active_pattern_id") or "").strip()
    if active_label:
        objects = tuple(dict.fromkeys((active_label, *objects)))
    return VisionFrame(
        created_at=str(raw.get("created_at") or state.get("created_at") or _now()),
        driver="opencv-live",
        available=bool(raw.get("available", state.get("available", False))),
        scene=str(raw.get("scene") or "live camera stream"),
        objects=objects,
        faces=_tuple_from_value(raw.get("faces")),
        hands=_tuple_from_value(raw.get("hands")),
        motion=str(raw.get("motion") or "stable"),
        attention_targets=tuple(dict.fromkeys((*preview_labels[:3], *_tuple_from_value(raw.get("attention_targets"))))),
        errors=_tuple_from_value(raw.get("errors")) or _tuple_from_value(state.get("errors")),
        frame_width=_int_value(raw.get("frame_width")),
        frame_height=_int_value(raw.get("frame_height")),
        brightness=_float_value(raw.get("brightness")),
        contrast=_float_value(raw.get("contrast")),
    )


def _offline_live_frame(state: dict[str, object], raw: dict[str, object]) -> VisionFrame:
    errors = tuple(str(item) for item in state.get("errors", []) if str(item).strip())
    reason = _live_state_unavailable_reason(state, raw)
    if reason and reason not in errors:
        errors = (*errors, reason)
    return VisionFrame(
        created_at=str(state.get("created_at") or raw.get("created_at") or _now()),
        driver="opencv-live",
        available=False,
        scene="",
        objects=(),
        faces=(),
        hands=(),
        motion="",
        attention_targets=(),
        errors=errors,
    )


def _state_live_available(state: dict[str, object], raw: dict[str, object] | None = None) -> bool:
    if not bool(state.get("available", False)):
        return False
    if state.get("running") is False:
        return False
    frame = raw if isinstance(raw, dict) else state.get("last_frame")
    if isinstance(frame, dict) and frame.get("available") is False:
        return False
    timestamp = _state_frame_timestamp(state, frame if isinstance(frame, dict) else {})
    if timestamp and _seconds_since_utc(timestamp) > VISION_LIVE_STALE_SECONDS:
        return False
    return True


def _live_state_unavailable_reason(state: dict[str, object], raw: dict[str, object]) -> str:
    if not bool(state.get("available", False)):
        return "live vision is niet beschikbaar"
    if state.get("running") is False:
        return "live vision is niet actief"
    if raw.get("available") is False:
        return "laatste live camera-frame is niet beschikbaar"
    timestamp = _state_frame_timestamp(state, raw)
    if timestamp and _seconds_since_utc(timestamp) > VISION_LIVE_STALE_SECONDS:
        return "live vision state is verouderd"
    return "live vision is niet beschikbaar"


def _state_frame_timestamp(state: dict[str, object], raw: dict[str, object]) -> str:
    return str(raw.get("created_at") or state.get("created_at") or "").strip()


def _seconds_since_utc(value: str) -> float:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return 0.0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)).total_seconds())


def _features_from_opencv_frame(cv2: object, frame: object, vision_frame: VisionFrame) -> dict[str, float]:
    sample = _analysis_sample(cv2, frame)
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    edge_density = float(edges.mean()) / 255.0
    try:
        blue, green, red = sample.mean(axis=(0, 1))[:3]
    except Exception:
        blue = green = red = 0.0
    return {
        "brightness": round(max(0.0, min(1.0, vision_frame.brightness / 255.0)), 6),
        "contrast": round(max(0.0, min(1.0, vision_frame.contrast / 128.0)), 6),
        "edge_density": round(max(0.0, min(1.0, edge_density)), 6),
        "blue_mean": round(max(0.0, min(1.0, float(blue) / 255.0)), 6),
        "green_mean": round(max(0.0, min(1.0, float(green) / 255.0)), 6),
        "red_mean": round(max(0.0, min(1.0, float(red) / 255.0)), 6),
        "face_presence": round(max(0.0, min(1.0, len(vision_frame.faces) / 3.0)), 6),
    }


def _eye_light_state_from_features(features: dict[str, float]) -> dict[str, object]:
    brightness = _clamp_float(float(features.get("brightness", 0.0) or 0.0))
    contrast = _clamp_float(float(features.get("contrast", 0.0) or 0.0))
    if brightness < 0.20:
        condition = "low_light"
        pupil = 0.95
        retinal_gain = 1.65
    elif brightness < 0.38:
        condition = "dim_light"
        pupil = 0.74
        retinal_gain = 1.28
    elif brightness > 0.82:
        condition = "overbright"
        pupil = 0.18
        retinal_gain = 0.62
    elif brightness > 0.68:
        condition = "bright_light"
        pupil = 0.32
        retinal_gain = 0.78
    else:
        condition = "normal_light"
        pupil = 0.50
        retinal_gain = 1.0
    if contrast > 0.68:
        retinal_gain *= 0.88
    elif contrast < 0.20:
        retinal_gain *= 1.10
    return {
        "condition": condition,
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "pupil_open": round(_clamp_float(pupil), 3),
        "retinal_gain": round(max(0.35, min(1.8, retinal_gain)), 3),
    }


def _clamp_float(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _preview_labels_from_state(state: dict[str, object]) -> tuple[str, ...]:
    raw_objects = state.get("last_preview_objects")
    if not isinstance(raw_objects, list):
        return ()
    labels: list[str] = []
    for item in raw_objects[:6]:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or item.get("kind") or "").strip()
        kind = str(item.get("kind") or "").strip()
        if kind == "person_skeleton" or label == "person_skeleton":
            continue
        if label and label not in labels:
            labels.append(label)
    return tuple(labels)


def _preview_labels_from_objects(objects: tuple[dict[str, object], ...]) -> tuple[str, ...]:
    labels: list[str] = []
    for item in objects[:8]:
        label = str(item.get("label") or item.get("kind") or "").strip()
        kind = str(item.get("kind") or "").strip()
        if kind == "person_skeleton" or label == "person_skeleton":
            continue
        if label and label not in labels:
            labels.append(label)
    return tuple(labels)


def _frame_with_preview_objects(frame: VisionFrame, objects: tuple[dict[str, object], ...]) -> VisionFrame:
    labels = _preview_labels_from_objects(objects)
    if not labels:
        return frame
    motion_active = any(
        str(item.get("kind") or "").startswith("motion") or str(item.get("source") or "") == "motion"
        for item in objects
    )
    motion = frame.motion
    if motion_active and motion.lower() in {"", "none", "stable", "unknown"}:
        motion = "motion_region"
    return replace(
        frame,
        objects=tuple(dict.fromkeys((*labels, *frame.objects))),
        attention_targets=tuple(dict.fromkeys((*labels[:3], *frame.attention_targets))),
        motion=motion,
    )


def _frame_with_eye_signal(frame: VisionFrame, snapshot: EyeSignalSnapshot) -> VisionFrame:
    labels: list[str] = []
    if snapshot.active_pattern_label:
        labels.append(snapshot.active_pattern_label)
    if snapshot.focus_zone:
        labels.append(f"eye_focus_{snapshot.focus_zone}")
    labels = [label for label in labels if label and label not in {"eye_pattern_", "eye_focus_"}]
    motion = frame.motion
    if snapshot.motion_energy >= 0.045 and motion.lower() in {"", "none", "stable", "unknown"}:
        motion = "visual_motion"
    return replace(
        frame,
        objects=tuple(dict.fromkeys((*labels[:1], *frame.objects))),
        attention_targets=tuple(dict.fromkeys((*labels, *frame.attention_targets))),
        motion=motion,
    )


def _vision_activity_message(pattern: VisualPattern, frame: VisionFrame) -> str:
    objects = ",".join(frame.objects[:6]) or "geen"
    faces = ",".join(frame.faces[:4]) or "geen"
    targets = ",".join(frame.attention_targets[:4]) or "geen"
    hints = ",".join(pattern.hints[:6]) or "geen"
    return (
        f"observe pattern={pattern.id}, label={pattern.label}, seen={pattern.seen_count}, "
        f"objects={objects}, faces={faces}, focus={targets}, hints={hints}, "
        f"licht={frame.brightness:.0f}, contrast={frame.contrast:.0f}"
    )


def _preview_images_from_frame(
    cv2: object,
    frame: object,
    vision_frame: VisionFrame,
    pattern: VisualPattern,
    *,
    width: int,
    height: int,
    objects: tuple[dict[str, object], ...] | None = None,
    motion_reference: object | None = None,
    skeleton_enabled: bool = True,
) -> tuple[bytes, bytes, list[dict[str, object]], object]:
    preview = _resize_preview(cv2, frame, width=width, height=height)
    overlay = preview.copy()
    motion_gray = _motion_gray(cv2, preview)
    if objects is None:
        draw_objects = _preview_objects(
            cv2,
            preview,
            vision_frame,
            pattern,
            motion_reference=motion_reference,
            current_gray=motion_gray,
            include_skeleton=skeleton_enabled,
        )
        if not draw_objects:
            draw_objects = _recognition_preview_objects(vision_frame, pattern)
    else:
        draw_objects = _drawable_objects(objects)
    for item in draw_objects:
        if str(item.get("kind") or "") == "person_skeleton" or item.get("contour") or item.get("contours"):
            _draw_pixel_overlay(cv2, overlay, item)
    encoded_normal = _encode_png(cv2, preview)
    encoded_overlay = _encode_png(cv2, overlay)
    return (
        encoded_normal,
        encoded_overlay,
        [
            {
                "id": str(item["id"]),
                "label": str(item["label"]),
                "kind": str(item["kind"]),
                "color": str(item["color"]),
                "box": tuple(int(value) for value in item["box"]),
                "pixels": int(item.get("pixels", 0) or 0),
                "contour": tuple((int(x), int(y)) for x, y in item.get("contour", ())),
                "contours": tuple(
                    tuple((int(x), int(y)) for x, y in contour)
                    for contour in item.get("contours", ())
                ),
                "source": str(item.get("source") or "pixel"),
                "parts": int(item.get("parts", 1) or 1),
                "skeleton": _compact_skeleton(item.get("skeleton")),
            }
            for item in draw_objects
        ],
        motion_gray,
    )


def _resize_preview(cv2: object, frame: object, *, width: int, height: int) -> object:
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def _target_frame_delay(*, fps: float, fallback_interval: float) -> float:
    candidates: list[float] = []
    if fps > 0:
        candidates.append(1.0 / max(1.0, min(120.0, fps)))
    if fallback_interval > 0:
        candidates.append(max(0.001, fallback_interval))
    if not candidates:
        return 0.01
    return min(candidates)


def _target_analysis_delay(fps: float) -> float:
    return 1.0 / max(1.0, min(60.0, fps))


def _target_preview_delay(fps: float = 10.0) -> float:
    return 1.0 / max(1.0, min(30.0, float(fps)))


def _preview_objects(
    cv2: object,
    frame: object,
    vision_frame: VisionFrame,
    pattern: VisualPattern,
    *,
    motion_reference: object | None = None,
    current_gray: object | None = None,
    include_skeleton: bool = True,
) -> list[dict[str, object]]:
    height, width = _frame_shape(frame)
    regions = _candidate_regions(
        cv2,
        frame,
        width=width,
        height=height,
        motion_reference=motion_reference,
        current_gray=current_gray,
    )
    rows: list[dict[str, object]] = []
    for index, region in enumerate(regions[:12]):
        source = str(region.get("source") or "pixel")
        box = region.get("box") or (0, 0, 0, 0)
        if source != "person":
            label, kind = _region_label_and_kind(region, frame_width=width, frame_height=height)
            color = _color_for_label(label)
            rows.append(
                {
                    "id": f"obj_{index + 1:02d}",
                    "label": label,
                    "kind": kind,
                    "color": color,
                    "bgr": _hex_to_bgr(color),
                    "box": box,
                    "pixels": int(region.get("pixels", 0) or 0),
                    "contour": region.get("contour") or (),
                    "contours": tuple(region.get("contours", ())),
                    "source": source,
                    "parts": int(region.get("parts", 1) or 1),
                }
            )
            continue
        label = "person_candidate"
        pose_box = region.get("pose_box")
        if not isinstance(pose_box, (list, tuple)) or len(pose_box) != 4:
            pose_box = box
        contour = region.get("contour") or ()
        color = _color_for_label(label)
        rows.append(
            {
                "id": f"obj_{index + 1:02d}",
                "label": label,
                "kind": "person_candidate",
                "color": color,
                "bgr": _hex_to_bgr(color),
                "box": box,
                "pixels": int(region.get("pixels", 0) or 0),
                "contour": contour,
                "contours": tuple(region.get("contours", ())),
                "source": source,
                "parts": int(region.get("parts", 1) or 1),
            }
        )
        skeleton = _skeleton_from_person_box(pose_box, frame_width=width, frame_height=height) if include_skeleton else {}
        if skeleton:
            rows.append(
                {
                    "id": f"skel_{index + 1:02d}",
                    "label": "person_skeleton",
                    "kind": "person_skeleton",
                    "color": "#30d5a8",
                    "bgr": _hex_to_bgr("#30d5a8"),
                    "box": pose_box,
                    "pixels": int(region.get("pixels", 0) or 0),
                    "contour": (),
                    "contours": (),
                    "source": "skeleton",
                    "parts": int(region.get("parts", 1) or 1),
                    "skeleton": skeleton,
                }
            )
    return rows


def _region_label_and_kind(
    region: dict[str, object],
    *,
    frame_width: int,
    frame_height: int,
) -> tuple[str, str]:
    source = str(region.get("source") or "pixel")
    position = _region_position_label(region.get("box", ()), frame_width=frame_width, frame_height=frame_height)
    if source == "motion":
        return f"motion_region_{position}", "motion_region"
    if source == "edge":
        return f"edge_region_{position}", "edge_region"
    return f"object_candidate_{position}", "object_candidate"


def _region_position_label(
    box: object,
    *,
    frame_width: int,
    frame_height: int,
) -> str:
    if not isinstance(box, (list, tuple)) or len(box) != 4 or frame_width <= 0 or frame_height <= 0:
        return "center"
    x, y, width, height = (int(value) for value in box)
    center_x = (x + width / 2.0) / max(1.0, float(frame_width))
    center_y = (y + height / 2.0) / max(1.0, float(frame_height))
    horizontal = "left" if center_x < 0.34 else "right" if center_x > 0.66 else "center"
    if 0.34 <= center_x <= 0.66:
        return "upper" if center_y < 0.34 else "lower" if center_y > 0.66 else "center"
    return horizontal


def _recognition_preview_objects(vision_frame: VisionFrame, pattern: VisualPattern) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen: set[str] = set()

    def add(label: str, kind: str, source: str) -> None:
        cleaned = str(label).strip()
        if not cleaned or cleaned in seen:
            return
        seen.add(cleaned)
        color = _color_for_label(cleaned)
        rows.append(
            {
                "id": f"rec_{len(rows) + 1:02d}",
                "label": cleaned,
                "kind": kind,
                "color": color,
                "bgr": _hex_to_bgr(color),
                "box": (),
                "pixels": 0,
                "contour": (),
                "contours": (),
                "source": source,
                "parts": 1,
            }
        )

    add(pattern.label or pattern.id, "learned_pattern", "pattern")
    for label in vision_frame.faces:
        add(label, "face", "vision_frame")
    for label in vision_frame.hands:
        add(label, "hand", "vision_frame")
    for label in vision_frame.objects:
        cleaned = str(label).strip()
        if not cleaned or cleaned == "camera_frame" or cleaned.startswith("resolution_"):
            continue
        add(cleaned, _object_kind(cleaned), "vision_frame")
    return rows[:8]


def _candidate_regions(
    cv2: object,
    frame: object,
    *,
    width: int,
    height: int,
    motion_reference: object | None = None,
    current_gray: object | None = None,
) -> list[dict[str, object]]:
    sample = frame
    sample_width = width
    sample_height = height
    scale = 1.0
    if width > 320:
        scale = 320.0 / float(width)
        sample_width = 320
        sample_height = max(1, int(height * scale))
        sample = cv2.resize(frame, (sample_width, sample_height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 35, 110)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.dilate(edges, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    frame_area = max(1, sample_width * sample_height)
    edge_regions = _regions_from_mask(
        cv2,
        mask,
        frame_area=frame_area,
        sample_width=sample_width,
        sample_height=sample_height,
        scale=scale,
        min_area=max(45, int(frame_area * 0.0009)),
        max_area=int(frame_area * 0.18),
        min_box_size=18,
        source="edge",
    )
    pixel_regions = _pixel_salience_regions(
        cv2,
        sample,
        frame_area=frame_area,
        sample_width=sample_width,
        sample_height=sample_height,
        scale=scale,
    )
    motion_regions = _motion_regions(
        cv2,
        current_gray=current_gray if current_gray is not None else gray,
        reference_gray=motion_reference,
        frame_area=width * height,
        sample_width=width,
        sample_height=height,
        scale=1.0,
    )
    regions = _merge_regions((*motion_regions, *pixel_regions, *edge_regions), frame_width=width, frame_height=height)
    return regions[:8]


def _pixel_salience_regions(
    cv2: object,
    sample: object,
    *,
    frame_area: int,
    sample_width: int,
    sample_height: int,
    scale: float,
) -> list[dict[str, object]]:
    try:
        hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        thresholds = _retinal_thresholds_from_gray(gray)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        local_light = cv2.GaussianBlur(gray, (31, 31), 0)
        contrast_delta = cv2.absdiff(gray, local_light)
        _threshold, saturation_mask = cv2.threshold(saturation, thresholds["saturation"], 255, cv2.THRESH_BINARY)
        _threshold, contrast_mask = cv2.threshold(contrast_delta, thresholds["contrast"], 255, cv2.THRESH_BINARY)
        _threshold, bright_mask = cv2.threshold(value, thresholds["bright"], 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_or(saturation_mask, contrast_mask)
        mask = cv2.bitwise_or(mask, bright_mask)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    except Exception:
        return []
    return _regions_from_mask(
        cv2,
        mask,
        frame_area=frame_area,
        sample_width=sample_width,
        sample_height=sample_height,
        scale=scale,
        min_area=max(90, int(frame_area * 0.0018)),
        max_area=int(frame_area * 0.26),
        min_box_size=16,
        source="pixel",
    )


def _retinal_thresholds_from_gray(gray: object) -> dict[str, int]:
    try:
        brightness = _clamp_float(float(gray.mean()) / 255.0)
        contrast = _clamp_float(float(gray.std()) / 128.0)
    except Exception:
        brightness = 0.5
        contrast = 0.35
    eye = _eye_light_state_from_features({"brightness": brightness, "contrast": contrast})
    gain = float(eye["retinal_gain"])
    saturation = int(max(22, min(58, 38 + (brightness - 0.50) * 36 - (gain - 1.0) * 14)))
    contrast_threshold = int(max(9, min(34, 18 + (brightness - 0.50) * 20 - (gain - 1.0) * 8)))
    bright = int(max(145, min(232, 182 + (brightness - 0.50) * 82 + (1.0 - gain) * 24)))
    return {
        "saturation": saturation,
        "contrast": contrast_threshold,
        "bright": bright,
    }


def _motion_regions(
    cv2: object,
    *,
    current_gray: object,
    reference_gray: object | None,
    frame_area: int,
    sample_width: int,
    sample_height: int,
    scale: float,
) -> list[dict[str, object]]:
    if reference_gray is None:
        return []
    if _frame_shape(reference_gray) != _frame_shape(current_gray):
        return []
    try:
        current = cv2.GaussianBlur(current_gray, (5, 5), 0)
        previous = cv2.GaussianBlur(reference_gray, (5, 5), 0)
        diff = cv2.absdiff(current, previous)
        _threshold, mask = cv2.threshold(diff, 6, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)
    except Exception:
        return []
    return _regions_from_mask(
        cv2,
        mask,
        frame_area=frame_area,
        sample_width=sample_width,
        sample_height=sample_height,
        scale=scale,
        min_area=max(8, int(frame_area * 0.00008)),
        max_area=int(frame_area * 0.10),
        min_box_size=5,
        source="motion",
    )


def _regions_from_mask(
    cv2: object,
    mask: object,
    *,
    frame_area: int,
    sample_width: int,
    sample_height: int,
    scale: float,
    min_area: int,
    max_area: int,
    min_box_size: int,
    source: str,
) -> list[dict[str, object]]:
    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[float, int, int, int, int, object]] = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        area = float(cv2.contourArea(contour))
        box_area = box_width * box_height
        if area < min_area or area > max_area:
            continue
        if box_width < min_box_size or box_height < min_box_size:
            continue
        if box_area / frame_area > 0.34:
            continue
        if _touches_scene_edges(x, y, box_width, box_height, sample_width, sample_height):
            continue
        candidates.append((area, x, y, box_width, box_height, contour))
    candidates.sort(key=lambda item: item[0], reverse=True)
    inverse = 1.0 / scale
    regions: list[dict[str, object]] = []
    for area, x, y, box_width, box_height, contour in candidates[:8]:
        if scale == 1.0:
            box = (x, y, box_width, box_height)
            pixels = int(area)
            points = _contour_points(contour)
        else:
            box = (
                int(x * inverse),
                int(y * inverse),
                int(box_width * inverse),
                int(box_height * inverse),
            )
            pixels = int(area * inverse * inverse)
            points = tuple((int(px * inverse), int(py * inverse)) for px, py in _contour_points(contour))
        regions.append(
            {
                "box": box,
                "pixels": pixels,
                "contour": points,
                "source": source,
            }
        )
    return regions


def _merge_regions(
    regions: tuple[dict[str, object], ...],
    *,
    frame_width: int,
    frame_height: int,
) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    for region in sorted(regions, key=lambda item: _region_priority(item), reverse=True):
        box = region.get("box", (0, 0, 0, 0))
        if any(_box_overlap_ratio(box, existing.get("box", (0, 0, 0, 0))) > 0.45 for existing in selected):
            continue
        selected.append(region)
        if len(selected) >= 12:
            break
    person = _person_candidate_from_regions(selected, frame_width=frame_width, frame_height=frame_height)
    if person:
        person_box = person.get("box", (0, 0, 0, 0))
        remaining = [
            item
            for item in selected
            if _box_overlap_ratio(item.get("box", (0, 0, 0, 0)), person_box) < 0.70
        ]
        return [person, *remaining[:7]]
    return selected


def _region_priority(region: dict[str, object]) -> float:
    pixels = float(region.get("pixels", 0) or 0)
    source = str(region.get("source") or "")
    source_bonus = 1.8 if source == "motion" else 1.2 if source == "pixel" else 1.0
    return pixels * source_bonus * _region_position_weight(region)


def _region_position_weight(region: dict[str, object]) -> float:
    box = region.get("box", (0, 0, 0, 0))
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return 1.0
    _x, y, width, height = (int(value) for value in box)
    if y <= 2 and height > width * 2:
        return 0.04
    if width < 12 or height < 12:
        return 0.55
    return 1.0


def _person_candidate_from_regions(
    regions: list[dict[str, object]],
    *,
    frame_width: int,
    frame_height: int,
) -> dict[str, object] | None:
    frame_area = max(1, frame_width * frame_height)
    usable = [
        region
        for region in regions
        if str(region.get("source") or "") in {"motion", "edge", "pixel"}
        and _box_area(region.get("box", (0, 0, 0, 0))) >= frame_area * 0.00015
        and _region_position_weight(region) >= 0.5
    ]
    if len(usable) < 2:
        return _single_body_candidate_from_regions(
            usable,
            frame_width=frame_width,
            frame_height=frame_height,
        )

    clusters = _region_clusters(usable, frame_width=frame_width, frame_height=frame_height)
    if not clusters:
        return None
    cluster = max(clusters, key=lambda items: _cluster_score(items, frame_width=frame_width, frame_height=frame_height))
    if len(cluster) < 2:
        return _single_body_candidate_from_regions(
            usable,
            frame_width=frame_width,
            frame_height=frame_height,
        )

    box = _union_box(tuple(item.get("box", (0, 0, 0, 0)) for item in cluster))
    x, y, width, height = box
    if _body_candidate_touches_bad_edges(box, frame_width=frame_width, frame_height=frame_height):
        return None
    if width * height < frame_area * 0.025:
        return None
    if width < frame_width * 0.08 or height < frame_height * 0.28:
        return None
    sources = {str(item.get("source") or "") for item in cluster}
    if "motion" not in sources and "pixel" not in sources and width * height < frame_area * 0.08:
        return None

    padded = _padded_box(box, frame_width=frame_width, frame_height=frame_height, padding=max(4, int(frame_width * 0.012)))
    contours = tuple(
        tuple((int(px), int(py)) for px, py in item.get("contour", ()))
        for item in cluster
        if item.get("contour")
    )
    pixels = sum(int(item.get("pixels", 0) or 0) for item in cluster)
    pose_box = _pose_box_from_regions(
        cluster,
        person_box=padded,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    return {
        "box": padded,
        "pose_box": pose_box,
        "pixels": pixels,
        "contour": _box_contour(padded),
        "contours": contours,
        "source": "person",
        "parts": len(cluster),
    }


def _single_body_candidate_from_regions(
    regions: list[dict[str, object]],
    *,
    frame_width: int,
    frame_height: int,
) -> dict[str, object] | None:
    frame_area = max(1, frame_width * frame_height)
    for region in sorted(regions, key=lambda item: _region_priority(item), reverse=True):
        box = region.get("box", ())
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x, y, width, height = (int(value) for value in box)
        if width <= 0 or height <= 0:
            continue
        if _body_candidate_touches_bad_edges((x, y, width, height), frame_width=frame_width, frame_height=frame_height):
            continue
        area = width * height
        aspect = width / max(1.0, float(height))
        if area < frame_area * 0.03:
            continue
        if width < frame_width * 0.08 or height < frame_height * 0.28:
            continue
        if not 0.22 <= aspect <= 2.25:
            continue
        if _region_position_weight(region) < 0.5:
            continue
        padded = _padded_box(
            (x, y, width, height),
            frame_width=frame_width,
            frame_height=frame_height,
            padding=max(4, int(frame_width * 0.012)),
        )
        pose_box = _pose_box_from_regions(
            [region],
            person_box=padded,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        contour = region.get("contour") or _box_contour(padded)
        return {
            "box": padded,
            "pose_box": pose_box,
            "pixels": int(region.get("pixels", 0) or area),
            "contour": _box_contour(padded),
            "contours": (tuple((int(px), int(py)) for px, py in contour),) if contour else (),
            "source": "person",
            "parts": 1,
        }
    return None


def _region_clusters(
    regions: list[dict[str, object]],
    *,
    frame_width: int,
    frame_height: int,
) -> list[list[dict[str, object]]]:
    clusters: list[list[dict[str, object]]] = []
    margin = max(18, int(min(frame_width, frame_height) * 0.10))
    for region in regions:
        placed = False
        for cluster in clusters:
            if any(_boxes_near(region.get("box", (0, 0, 0, 0)), item.get("box", (0, 0, 0, 0)), margin) for item in cluster):
                cluster.append(region)
                placed = True
                break
        if not placed:
            clusters.append([region])

    changed = True
    while changed:
        changed = False
        merged: list[list[dict[str, object]]] = []
        while clusters:
            current = clusters.pop(0)
            current_box = _union_box(tuple(item.get("box", (0, 0, 0, 0)) for item in current))
            index = 0
            while index < len(clusters):
                other = clusters[index]
                other_box = _union_box(tuple(item.get("box", (0, 0, 0, 0)) for item in other))
                if _boxes_near(current_box, other_box, margin):
                    current.extend(other)
                    clusters.pop(index)
                    current_box = _union_box(tuple(item.get("box", (0, 0, 0, 0)) for item in current))
                    changed = True
                else:
                    index += 1
            merged.append(current)
        clusters = merged
    return clusters


def _pose_box_from_regions(
    regions: list[dict[str, object]],
    *,
    person_box: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    clean: list[tuple[tuple[int, int, int, int], float]] = []
    for region in regions:
        box = region.get("box", ())
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x, y, width, height = (int(value) for value in box)
        if width <= 0 or height <= 0:
            continue
        weight = max(float(region.get("pixels", 0) or 0), float(width * height))
        clean.append(((x, y, width, height), weight))
    if not clean:
        return person_box

    person_x, person_y, person_width, person_height = person_box
    if person_width <= 0 or person_height <= 0:
        return person_box

    total_weight = sum(weight for _box, weight in clean)
    if total_weight <= 0:
        return person_box
    weighted_center_x = sum((box[0] + box[2] / 2.0) * weight for box, weight in clean) / total_weight
    dominant_box = max(clean, key=lambda item: item[1])[0]
    weighted_width = sum(box[2] * weight for box, weight in clean) / total_weight
    core_width = max(float(dominant_box[2]), weighted_width)
    pose_width = int(round(min(person_width, max(24.0, core_width * 1.55, person_width * 0.58))))
    pose_left = int(round(weighted_center_x - pose_width / 2.0))
    pose_left = max(person_x, min(person_x + person_width - pose_width, pose_left))

    left = max(0, min(frame_width - 1, pose_left))
    top = max(0, min(frame_height - 1, person_y))
    right = min(frame_width, left + pose_width)
    bottom = min(frame_height, person_y + person_height)
    return (left, top, max(0, right - left), max(0, bottom - top))


def _cluster_score(items: list[dict[str, object]], *, frame_width: int, frame_height: int) -> float:
    box = _union_box(tuple(item.get("box", (0, 0, 0, 0)) for item in items))
    x, y, width, height = box
    pixels = sum(float(item.get("pixels", 0) or 0) for item in items)
    center_x = x + width / 2.0
    center_bias = 1.0 - min(1.0, abs(center_x - frame_width / 2.0) / max(1.0, frame_width / 2.0))
    lower_bias = min(1.0, (y + height) / max(1.0, frame_height))
    motion_bonus = 1.45 if any(str(item.get("source") or "") == "motion" for item in items) else 1.0
    edge_penalty = 0.12 if _body_candidate_touches_bad_edges(box, frame_width=frame_width, frame_height=frame_height) else 1.0
    side_touch = x <= 2 or x + width >= frame_width - 2
    side_penalty = 0.62 if side_touch and y <= frame_height * 0.10 else 1.0
    return (
        (pixels + width * height * 0.08)
        * motion_bonus
        * (1.0 + center_bias * 0.35 + lower_bias * 0.20)
        * edge_penalty
        * side_penalty
    )


def _body_candidate_touches_bad_edges(
    box: object,
    *,
    frame_width: int,
    frame_height: int,
) -> bool:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    x, y, width, height = (int(value) for value in box)
    if width <= 0 or height <= 0 or frame_width <= 0 or frame_height <= 0:
        return False
    touches_top = y <= 2
    touches_left = x <= 2
    touches_right = x + width >= frame_width - 2
    touches_bottom = y + height >= frame_height - 2
    area_ratio = (width * height) / max(1, frame_width * frame_height)
    width_ratio = width / max(1.0, float(frame_width))
    height_ratio = height / max(1.0, float(frame_height))
    near_left = x <= frame_width * 0.08
    near_right = x + width >= frame_width * 0.92
    if touches_top and (touches_left or touches_right) and area_ratio >= 0.015:
        return True
    if (near_left or near_right) and y <= frame_height * 0.15 and height_ratio >= 0.40:
        return True
    if (touches_left or touches_right) and width_ratio <= 0.18 and height_ratio >= 0.55:
        return True
    if touches_top and touches_bottom and area_ratio >= 0.08:
        return True
    return False


def _boxes_near(left: object, right: object, margin: int) -> bool:
    if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
        return False
    if len(left) != 4 or len(right) != 4:
        return False
    lx, ly, lw, lh = (int(value) for value in left)
    rx, ry, rw, rh = (int(value) for value in right)
    return not (
        lx + lw + margin < rx
        or rx + rw + margin < lx
        or ly + lh + margin < ry
        or ry + rh + margin < ly
    )


def _union_box(boxes: tuple[object, ...]) -> tuple[int, int, int, int]:
    clean = [tuple(int(value) for value in box) for box in boxes if isinstance(box, (list, tuple)) and len(box) == 4]
    if not clean:
        return (0, 0, 0, 0)
    left = min(box[0] for box in clean)
    top = min(box[1] for box in clean)
    right = max(box[0] + box[2] for box in clean)
    bottom = max(box[1] + box[3] for box in clean)
    return (left, top, max(0, right - left), max(0, bottom - top))


def _padded_box(
    box: tuple[int, int, int, int],
    *,
    frame_width: int,
    frame_height: int,
    padding: int,
) -> tuple[int, int, int, int]:
    x, y, width, height = box
    left = max(0, x - padding)
    top = max(0, y - padding)
    right = min(frame_width, x + width + padding)
    bottom = min(frame_height, y + height + padding)
    return (left, top, max(0, right - left), max(0, bottom - top))


def _box_area(box: object) -> int:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return 0
    return max(0, int(box[2])) * max(0, int(box[3]))


def _box_contour(box: tuple[int, int, int, int]) -> tuple[tuple[int, int], ...]:
    x, y, width, height = box
    return ((x, y), (x + width, y), (x + width, y + height), (x, y + height))


def _box_overlap_ratio(left: object, right: object) -> float:
    if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
        return 0.0
    if len(left) != 4 or len(right) != 4:
        return 0.0
    lx, ly, lw, lh = (int(value) for value in left)
    rx, ry, rw, rh = (int(value) for value in right)
    ix1 = max(lx, rx)
    iy1 = max(ly, ry)
    ix2 = min(lx + lw, rx + rw)
    iy2 = min(ly + lh, ry + rh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    intersection = (ix2 - ix1) * (iy2 - iy1)
    smallest = max(1, min(lw * lh, rw * rh))
    return intersection / smallest


def _touches_scene_edges(x: int, y: int, width: int, height: int, frame_width: int, frame_height: int) -> bool:
    touches = 0
    if x <= 1:
        touches += 1
    if y <= 1:
        touches += 1
    if x + width >= frame_width - 2:
        touches += 1
    if y + height >= frame_height - 2:
        touches += 1
    if touches < 2:
        return False
    return (width * height) / max(1, frame_width * frame_height) > 0.12

def _object_labels(vision_frame: VisionFrame, pattern: VisualPattern) -> list[str]:
    labels: list[str] = []
    for value in (
        pattern.label,
        *vision_frame.faces,
        *vision_frame.hands,
        *vision_frame.objects,
        *vision_frame.attention_targets,
    ):
        label = str(value).strip()
        if label and label not in labels:
            labels.append(label)
    return labels[:12]


def _object_kind(label: str) -> str:
    lowered = label.lower()
    if lowered.startswith("face"):
        return "face"
    if lowered.startswith("hand"):
        return "hand"
    if lowered.startswith("person_candidate"):
        return "person_candidate"
    if lowered.startswith("object_candidate"):
        return "object_candidate"
    if lowered.startswith("motion_region"):
        return "motion_region"
    if lowered.startswith("edge_region"):
        return "edge_region"
    if "light" in lowered or "contrast" in lowered or "resolution" in lowered:
        return "scene_feature"
    if lowered.startswith("visual_pattern"):
        return "learned_pattern"
    return "object"


_SKELETON_SEGMENTS: tuple[tuple[str, str], ...] = (
    ("head", "neck"),
    ("neck", "left_shoulder"),
    ("neck", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("neck", "pelvis"),
    ("pelvis", "left_hip"),
    ("pelvis", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)


def _skeleton_from_person_box(
    box: object,
    *,
    frame_width: int,
    frame_height: int,
) -> dict[str, object]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return {}
    x, y, width, height = (int(value) for value in box)
    if width < 24 or height < 48:
        return {}

    def point(px: float, py: float) -> tuple[int, int]:
        return (
            max(0, min(frame_width - 1, int(round(px)))),
            max(0, min(frame_height - 1, int(round(py)))),
        )

    cx = x + width * 0.50
    shoulder_dx = width * 0.24
    elbow_dx = width * 0.34
    wrist_dx = width * 0.42
    hip_dx = width * 0.16
    knee_dx = width * 0.20
    ankle_dx = width * 0.24
    keypoints = {
        "head": point(cx, y + height * 0.12),
        "neck": point(cx, y + height * 0.26),
        "left_shoulder": point(cx - shoulder_dx, y + height * 0.32),
        "right_shoulder": point(cx + shoulder_dx, y + height * 0.32),
        "left_elbow": point(cx - elbow_dx, y + height * 0.48),
        "right_elbow": point(cx + elbow_dx, y + height * 0.48),
        "left_wrist": point(cx - wrist_dx, y + height * 0.64),
        "right_wrist": point(cx + wrist_dx, y + height * 0.64),
        "pelvis": point(cx, y + height * 0.62),
        "left_hip": point(cx - hip_dx, y + height * 0.64),
        "right_hip": point(cx + hip_dx, y + height * 0.64),
        "left_knee": point(cx - knee_dx, y + height * 0.80),
        "right_knee": point(cx + knee_dx, y + height * 0.80),
        "left_ankle": point(cx - ankle_dx, y + height * 0.96),
        "right_ankle": point(cx + ankle_dx, y + height * 0.96),
    }
    confidence = min(0.75, max(0.25, (width * height) / max(1.0, frame_width * frame_height) * 4.0))
    return {
        "keypoints": keypoints,
        "segments": _SKELETON_SEGMENTS,
        "head_radius": max(4, min(18, int(min(width, height) * 0.08))),
        "confidence": round(confidence, 3),
    }


def _compact_skeleton(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        return {}
    raw_keypoints = value.get("keypoints")
    if not isinstance(raw_keypoints, dict):
        return {}
    keypoints: dict[str, tuple[int, int]] = {}
    for name, point in raw_keypoints.items():
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            continue
        keypoints[str(name)] = (int(point[0]), int(point[1]))
    if not keypoints:
        return {}

    segments: list[tuple[str, str]] = []
    raw_segments = value.get("segments", _SKELETON_SEGMENTS)
    if isinstance(raw_segments, (list, tuple)):
        for segment in raw_segments:
            if isinstance(segment, (list, tuple)) and len(segment) == 2:
                segments.append((str(segment[0]), str(segment[1])))

    try:
        confidence = round(float(value.get("confidence", 0.0)), 3)
    except (TypeError, ValueError):
        confidence = 0.0
    try:
        head_radius = int(value.get("head_radius", 6) or 6)
    except (TypeError, ValueError):
        head_radius = 6
    return {
        "keypoints": keypoints,
        "segments": tuple(segments or _SKELETON_SEGMENTS),
        "head_radius": head_radius,
        "confidence": confidence,
    }


def _drawable_objects(objects: tuple[dict[str, object], ...]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for item in objects:
        color = str(item.get("color") or "#ffffff")
        box = item.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        rows.append(
            {
                "id": str(item.get("id") or f"obj_{len(rows) + 1:02d}"),
                "label": str(item.get("label") or "object"),
                "kind": str(item.get("kind") or "object"),
                "color": color,
                "bgr": _hex_to_bgr(color),
                "box": tuple(int(value) for value in box),
                "pixels": int(item.get("pixels", 0) or 0),
                "contour": tuple((int(x), int(y)) for x, y in item.get("contour", ())),
                "contours": tuple(
                    tuple((int(x), int(y)) for x, y in contour)
                    for contour in item.get("contours", ())
                ),
                "source": str(item.get("source") or "cached"),
                "parts": int(item.get("parts", 1) or 1),
                "skeleton": _compact_skeleton(item.get("skeleton")),
            }
        )
    return rows


def _draw_pixel_overlay(cv2: object, overlay: object, item: dict[str, object]) -> None:
    if str(item.get("source") or "") == "skeleton" or str(item.get("kind") or "") == "person_skeleton":
        _draw_skeleton_overlay(cv2, overlay, item)
        return

    box = item.get("box", (0, 0, 0, 0))
    x, y, _width, _height = tuple(int(value) for value in box)
    color = tuple(int(value) for value in item["bgr"])
    label = str(item["label"])
    contour_points = tuple(item.get("contour", ()))
    contour_groups = tuple(item.get("contours", ()))
    if not contour_points and not contour_groups:
        return

    try:
        import numpy as np

        mask = np.zeros(overlay.shape[:2], dtype=np.uint8)
        contours = []
        for group in contour_groups:
            if len(group) >= 3:
                contours.append(np.array(group, dtype=np.int32).reshape((-1, 1, 2)))
        if contour_points and not (str(item.get("source") or "") == "person" and contour_groups):
            contours.append(np.array(contour_points, dtype=np.int32).reshape((-1, 1, 2)))
        if not contours:
            return
        cv2.drawContours(mask, contours, -1, 255, thickness=-1)
        active = mask > 0
        if active.any():
            ys, xs = np.nonzero(active)
            camera_pixels = overlay[ys, xs].astype(np.float32)
            luminance = (
                camera_pixels[:, 0] * 0.114
                + camera_pixels[:, 1] * 0.587
                + camera_pixels[:, 2] * 0.299
            ) / 255.0
            grain = 0.72 + (((xs * 17 + ys * 31) % 23).astype(np.float32) / 22.0) * 0.35
            tint = np.array(color, dtype=np.float32)
            sensor_pixels = camera_pixels * 0.48 + tint * (0.18 + luminance[:, None] * 0.62) * grain[:, None]
            overlay[ys, xs] = np.clip(sensor_pixels, 0, 255).astype(np.uint8)
    except Exception:
        return

    cv2.putText(
        overlay,
        label[:24],
        (x, max(14, y - 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        color,
        1,
        cv2.LINE_AA,
    )


def _draw_skeleton_overlay(cv2: object, overlay: object, item: dict[str, object]) -> None:
    skeleton = _compact_skeleton(item.get("skeleton"))
    keypoints = skeleton.get("keypoints")
    segments = skeleton.get("segments")
    if not isinstance(keypoints, dict) or not keypoints:
        return
    if not isinstance(segments, (list, tuple)):
        segments = _SKELETON_SEGMENTS
    color = tuple(int(value) for value in item["bgr"])
    line_type = getattr(cv2, "LINE_AA", 16)

    try:
        for left, right in segments:
            left_point = keypoints.get(str(left))
            right_point = keypoints.get(str(right))
            if left_point is None or right_point is None:
                continue
            cv2.line(overlay, tuple(left_point), tuple(right_point), color, 2, line_type)
        for name, point in keypoints.items():
            radius = int(skeleton.get("head_radius", 6) or 6) if name == "head" else 3
            cv2.circle(overlay, tuple(point), radius, color, 1 if name == "head" else -1, line_type)
    except Exception:
        return


def _contour_points(contour: object) -> tuple[tuple[int, int], ...]:
    points = []
    try:
        for point in contour.reshape(-1, 2):
            points.append((int(point[0]), int(point[1])))
    except Exception:
        return ()
    return tuple(points[:600])


def _motion_gray(cv2: object, frame: object) -> object:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _color_for_label(label: str) -> str:
    palette = (
        "#00c2ff",
        "#ff4f81",
        "#30d158",
        "#ffd60a",
        "#bf5af2",
        "#ff9f0a",
        "#64d2ff",
        "#ff453a",
        "#a8e063",
        "#5e5ce6",
    )
    index = sum(ord(char) for char in label) % len(palette)
    return palette[index]


def _hex_to_bgr(value: str) -> tuple[int, int, int]:
    cleaned = value.strip().lstrip("#")
    if len(cleaned) != 6:
        return (255, 255, 255)
    red = int(cleaned[0:2], 16)
    green = int(cleaned[2:4], 16)
    blue = int(cleaned[4:6], 16)
    return blue, green, red


def _encode_png(cv2: object, frame: object) -> bytes:
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = _frame_shape(rgb)
        return f"P6\n{width} {height}\n255\n".encode("ascii") + rgb.tobytes()
    except Exception:
        return b""


def _analysis_sample(cv2: object, frame: object, *, max_width: int = 320) -> object:
    height, width = _frame_shape(frame)
    if width <= max_width or width <= 0 or height <= 0:
        return frame
    scale = max_width / float(width)
    return cv2.resize(frame, (max_width, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)


def _activity_signature(pattern: VisualPattern, frame: VisionFrame) -> str:
    return "|".join(
        (
            ",".join(_stable_activity_labels(frame.objects)[:6]),
            ",".join(_stable_activity_labels(frame.faces)[:4]),
            ",".join(_stable_activity_labels(frame.attention_targets)[:4]),
            f"light={_metric_bucket(frame.brightness, bucket_size=24)}",
            f"contrast={_metric_bucket(frame.contrast, bucket_size=16)}",
        )
    )


def _stable_activity_labels(labels: tuple[str, ...]) -> tuple[str, ...]:
    rows: list[str] = []
    for label in labels:
        cleaned = str(label).strip()
        lowered = cleaned.lower()
        if not cleaned or lowered == "camera_frame" or lowered.startswith("resolution_"):
            continue
        if lowered in {"lit_scene", "bright_scene", "visual_edges", "low_contrast"}:
            value = "scene_features"
        elif lowered.startswith("visual_pattern"):
            value = "visual_pattern"
        elif lowered.startswith("eye_pattern"):
            value = "eye_pattern"
        elif lowered.startswith("eye_focus"):
            value = "eye_focus"
        elif lowered.startswith("person_candidate"):
            value = "foreground_candidate"
        elif lowered.startswith("object_candidate"):
            value = "foreground_candidate"
        elif lowered.startswith("edge_region"):
            value = "foreground_candidate"
        elif lowered.startswith("motion_region"):
            value = "motion_region"
        else:
            value = cleaned
        if value not in rows:
            rows.append(value)
    return tuple(rows)


def _metric_bucket(value: float, *, bucket_size: int) -> int:
    try:
        return int(float(value) // max(1, int(bucket_size)))
    except (TypeError, ValueError):
        return 0


def _feature_vector(features: dict[str, float]) -> tuple[float, ...]:
    return tuple(round(max(0.0, min(1.0, float(features.get(key, 0.0)))), 6) for key in _FEATURE_KEYS)


def _nearest_pattern(patterns: list[VisualPattern], vector: tuple[float, ...]) -> tuple[int | None, float]:
    if not patterns:
        return None, math.inf
    best_index: int | None = None
    best_distance = math.inf
    for index, pattern in enumerate(patterns):
        distance = math.sqrt(sum((left - right) ** 2 for left, right in zip(pattern.vector, vector)))
        if distance < best_distance:
            best_index = index
            best_distance = distance
    return best_index, best_distance


def _merge_hints(existing: tuple[str, ...], new: tuple[str, ...]) -> tuple[str, ...]:
    merged: list[str] = []
    for hint in (*existing, *new):
        value = str(hint).strip()
        if value and value not in merged:
            merged.append(value)
    return tuple(merged[:16])


def _clean_label(label: str) -> str:
    cleaned = " ".join(str(label).strip().split())
    if len(cleaned) > 60:
        cleaned = cleaned[:60].rstrip()
    return cleaned


def _fps(frame_count: int, started_at: float) -> float:
    elapsed = max(0.001, time.monotonic() - started_at)
    return frame_count / elapsed


def _dict_value(value: object) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, float] = {}
    for key, raw in value.items():
        try:
            result[str(key)] = float(raw)
        except (TypeError, ValueError):
            continue
    return result


def _tuple_from_value(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(str(item) for item in value if str(item).strip())


def _int_value(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float_value(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
