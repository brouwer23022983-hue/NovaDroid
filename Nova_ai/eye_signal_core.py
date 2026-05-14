from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .config import Settings
from .vision_core import _frame_shape, _now


RETINA_GRID_WIDTH = 6
RETINA_GRID_HEIGHT = 4
RETINA_CELL_COUNT = RETINA_GRID_WIDTH * RETINA_GRID_HEIGHT


@dataclass(frozen=True)
class EyePattern:
    id: str
    label: str
    created_at: str
    updated_at: str
    seen_count: int
    vector: tuple[float, ...]
    hints: tuple[str, ...]


@dataclass(frozen=True)
class EyeSignalSnapshot:
    created_at: str
    available: bool
    frame_count: int
    mode: str
    active_pattern_id: str
    active_pattern_label: str
    pattern_count: int
    event_kind: str
    emit_activity: bool
    focus_zone: str
    salience: float
    novelty: float
    motion_energy: float
    brightness: float
    contrast: float
    edge_density: float
    color_bias: tuple[float, float, float]
    signal_grid: tuple[float, ...]
    motion_grid: tuple[float, ...]
    fovea: dict[str, object]
    hints: tuple[str, ...]
    pixel_signal_count: int
    raw_frame_storage: bool = False

    def activity_text(self) -> str:
        hints = ",".join(self.hints[:6]) or "geen"
        return (
            f"eye_signal kind={self.event_kind}, pattern={self.active_pattern_label or self.active_pattern_id}, "
            f"focus={self.focus_zone}, salience={self.salience:.2f}, novelty={self.novelty:.2f}, "
            f"motion={self.motion_energy:.2f}, light={self.brightness:.2f}, contrast={self.contrast:.2f}, "
            f"signals={self.pixel_signal_count}, hints={hints}, raw_pixels=false"
        )

    def state_payload(self, pattern_memory_path: Path) -> dict[str, object]:
        pupil_open = _clamp(0.70 - self.brightness * 0.38 + self.salience * 0.10)
        retinal_gain = max(0.45, min(1.75, 1.20 - self.brightness * 0.45 + self.contrast * 0.28))
        return {
            "created_at": self.created_at,
            "mode": self.mode,
            "sleeping": False,
            "available": self.available,
            "software_only": True,
            "raw_frame_storage": False,
            "virtual_controls": {
                "eye_brightness": round(max(0.18, min(0.75, self.brightness + self.salience * 0.12)), 3),
                "screen_brightness": round(max(0.18, min(0.75, self.brightness + self.salience * 0.08)), 3),
                "eyelid_soft": round(max(0.08, min(0.45, 0.22 - self.salience * 0.08)), 3),
                "blink": 0.0,
                "pupil_open": round(pupil_open, 3),
                "retinal_gain": round(retinal_gain, 3),
            },
            "retina": {
                "pixel_signal_count": self.pixel_signal_count,
                "grid_size": [RETINA_GRID_WIDTH, RETINA_GRID_HEIGHT],
                "signal_grid": list(self.signal_grid),
                "motion_grid": list(self.motion_grid),
                "focus_zone": self.focus_zone,
                "fovea": self.fovea,
                "raw_pixels": False,
            },
            "visual_brain": {
                "active_pattern_id": self.active_pattern_id,
                "active_pattern_label": self.active_pattern_label,
                "pattern_count": self.pattern_count,
                "pattern_memory_path": str(pattern_memory_path),
                "event_kind": self.event_kind,
                "salience": self.salience,
                "novelty": self.novelty,
                "motion_energy": self.motion_energy,
                "brightness": self.brightness,
                "contrast": self.contrast,
                "edge_density": self.edge_density,
                "color_bias": list(self.color_bias),
                "hints": list(self.hints),
            },
            "hardware_intent": {
                "target": "eyes",
                "action": "observe_continuous",
                "direct_actuator_control": False,
                "requires_driver": "future_eye_or_avatar_adapter",
            },
        }


class AutonomousEyeCore:
    """Continuous RAM-only visual signal loop for Nova's eyes."""

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.state_path = settings.eye_state_path
        self.pattern_memory_path = settings.eye_pattern_memory_path
        self._lock = threading.RLock()
        self._patterns = self._load_patterns()
        self._patterns_dirty = False
        self._last_pattern_write_at = 0.0
        self._last_state_write_at = 0.0
        self._previous_grid: tuple[float, ...] = ()
        self._last_focus_zone = ""
        self._last_activity_signature = ""
        self._last_activity_at = 0.0

    def process_frame(
        self,
        cv2: object,
        frame: object,
        *,
        frame_count: int,
        hints: tuple[str, ...] = (),
    ) -> EyeSignalSnapshot:
        descriptor = _retina_descriptor(cv2, frame, previous_grid=self._previous_grid)
        pattern, novelty, created = self._learn_pattern(descriptor["vector"], hints)
        focus_zone = str(descriptor["focus_zone"])
        motion_energy = float(descriptor["motion_energy"])
        salience = _salience(
            novelty=novelty,
            motion_energy=motion_energy,
            contrast=float(descriptor["contrast"]),
            edge_density=float(descriptor["edge_density"]),
        )
        event_kind = _event_kind(
            created=created,
            novelty=novelty,
            motion_energy=motion_energy,
            focus_changed=bool(self._last_focus_zone and self._last_focus_zone != focus_zone),
            salience=salience,
        )
        signature = f"{event_kind}|{pattern.id}|{focus_zone}"
        now = time.monotonic()
        emit = event_kind != "steady" and (
            signature != self._last_activity_signature or now - self._last_activity_at >= 2.0
        )
        if not emit and now - self._last_activity_at >= 8.0 and salience >= 0.22:
            emit = True
        if emit:
            self._last_activity_signature = signature
            self._last_activity_at = now
        self._last_focus_zone = focus_zone
        self._previous_grid = tuple(float(value) for value in descriptor["signal_grid"])
        merged_hints = _merge_hints(pattern.hints, hints)
        if merged_hints != pattern.hints:
            pattern = self._update_pattern_hints(pattern, merged_hints)
        with self._lock:
            pattern_count = len(self._patterns)
        return EyeSignalSnapshot(
            created_at=_now(),
            available=True,
            frame_count=frame_count,
            mode="awake_live",
            active_pattern_id=pattern.id,
            active_pattern_label=pattern.label,
            pattern_count=pattern_count,
            event_kind=event_kind,
            emit_activity=emit,
            focus_zone=focus_zone,
            salience=salience,
            novelty=round(novelty, 4),
            motion_energy=round(motion_energy, 4),
            brightness=round(float(descriptor["brightness"]), 4),
            contrast=round(float(descriptor["contrast"]), 4),
            edge_density=round(float(descriptor["edge_density"]), 4),
            color_bias=tuple(float(value) for value in descriptor["color_bias"]),
            signal_grid=tuple(float(value) for value in descriptor["signal_grid"]),
            motion_grid=tuple(float(value) for value in descriptor["motion_grid"]),
            fovea=dict(descriptor["fovea"]),
            hints=merged_hints,
            pixel_signal_count=int(descriptor["pixel_signal_count"]),
        )

    def write_state_if_due(self, snapshot: EyeSignalSnapshot, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_state_write_at < 0.25:
            self._write_patterns_if_due()
            return
        self._last_state_write_at = now
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(snapshot.state_payload(self.pattern_memory_path), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        self._write_patterns_if_due()

    def write_inactive_state(self, *, reason: str) -> None:
        value = {
            "created_at": _now(),
            "mode": "awake_idle",
            "sleeping": False,
            "available": False,
            "reason": reason,
            "software_only": True,
            "raw_frame_storage": False,
            "virtual_controls": {
                "eye_brightness": 0.25,
                "screen_brightness": 0.25,
                "eyelid_soft": 0.20,
                "blink": 0.0,
                "pupil_open": 0.50,
                "retinal_gain": 1.0,
            },
            "retina": {
                "pixel_signal_count": 0,
                "grid_size": [RETINA_GRID_WIDTH, RETINA_GRID_HEIGHT],
                "signal_grid": [],
                "motion_grid": [],
                "raw_pixels": False,
            },
            "visual_brain": {
                "active_pattern_id": "",
                "active_pattern_label": "",
                "pattern_count": len(self._patterns),
                "pattern_memory_path": str(self.pattern_memory_path),
                "event_kind": "inactive",
            },
            "hardware_intent": {
                "target": "eyes",
                "action": "idle",
                "direct_actuator_control": False,
                "requires_driver": "future_eye_or_avatar_adapter",
            },
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self._previous_grid = ()
        self._last_focus_zone = ""
        self._write_patterns_if_due(force=True)

    def _learn_pattern(self, vector: tuple[float, ...], hints: tuple[str, ...]) -> tuple[EyePattern, float, bool]:
        now = _now()
        threshold = _pattern_threshold(self.settings)
        with self._lock:
            index, distance = _nearest_pattern(self._patterns, vector)
            novelty = 1.0 if index is None else min(1.0, distance / max(0.001, threshold))
            should_create = index is None or distance > threshold
            if should_create and len(self._patterns) < max(1, self.settings.vision_max_patterns):
                pattern_id = f"eye_pattern_{len(self._patterns) + 1:03d}"
                pattern = EyePattern(
                    id=pattern_id,
                    label=pattern_id,
                    created_at=now,
                    updated_at=now,
                    seen_count=1,
                    vector=vector,
                    hints=_merge_hints((), hints),
                )
                self._patterns.append(pattern)
                self._patterns_dirty = True
                return pattern, novelty, True
            if index is None:
                index = 0
                novelty = 1.0
            existing = self._patterns[index]
            rate = max(0.005, min(0.35, self.settings.vision_pattern_learning_rate * 0.5))
            updated_vector = tuple(
                round((old * (1.0 - rate)) + (new * rate), 6)
                for old, new in zip(existing.vector, vector)
            )
            pattern = replace(
                existing,
                updated_at=now,
                seen_count=existing.seen_count + 1,
                vector=updated_vector,
                hints=_merge_hints(existing.hints, hints),
            )
            self._patterns[index] = pattern
            self._patterns_dirty = True
            return pattern, novelty, False

    def _update_pattern_hints(self, pattern: EyePattern, hints: tuple[str, ...]) -> EyePattern:
        with self._lock:
            for index, existing in enumerate(self._patterns):
                if existing.id != pattern.id:
                    continue
                updated = replace(existing, hints=hints, updated_at=_now())
                self._patterns[index] = updated
                self._patterns_dirty = True
                return updated
        return replace(pattern, hints=hints, updated_at=_now())

    def _load_patterns(self) -> list[EyePattern]:
        path = self.pattern_memory_path
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        raw_patterns = data.get("patterns", []) if isinstance(data, dict) else []
        patterns: list[EyePattern] = []
        for item in raw_patterns:
            if not isinstance(item, dict):
                continue
            vector = tuple(_float_value(value) for value in item.get("vector", ()))
            if len(vector) != _descriptor_length():
                continue
            pattern_id = str(item.get("id") or f"eye_pattern_{len(patterns) + 1:03d}")
            patterns.append(
                EyePattern(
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
        with self._lock:
            data = {
                "updated_at": _now(),
                "descriptor": "retina_grid_color_edge",
                "grid_size": [RETINA_GRID_WIDTH, RETINA_GRID_HEIGHT],
                "raw_frame_storage": False,
                "patterns": [asdict(pattern) for pattern in self._patterns],
            }
            self._patterns_dirty = False
        self.pattern_memory_path.parent.mkdir(parents=True, exist_ok=True)
        self.pattern_memory_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_autonomous_eye_core(settings: Settings) -> AutonomousEyeCore:
    return AutonomousEyeCore(settings=settings)


def _retina_descriptor(cv2: object, frame: object, *, previous_grid: tuple[float, ...]) -> dict[str, object]:
    height, width = _frame_shape(frame)
    small = cv2.resize(frame, (RETINA_GRID_WIDTH, RETINA_GRID_HEIGHT), interpolation=cv2.INTER_AREA)
    gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    signal_grid = tuple(round(float(value) / 255.0, 6) for value in gray_small.reshape(-1))
    if len(previous_grid) == len(signal_grid):
        motion_grid = tuple(round(abs(current - previous), 6) for current, previous in zip(signal_grid, previous_grid))
    else:
        motion_grid = tuple(0.0 for _ in signal_grid)
    focus_index = _focus_index(signal_grid, motion_grid)
    focus_zone = _zone_for_index(focus_index)
    fovea = _fovea_descriptor(cv2, frame, focus_index=focus_index)
    try:
        full_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = _clamp(float(full_gray.mean()) / 255.0)
        contrast = _clamp(float(full_gray.std()) / 128.0)
        edge_gray = _edge_sample(cv2, full_gray)
        edges = cv2.Canny(edge_gray, 80, 160)
        edge_density = _clamp(float(edges.mean()) / 255.0)
        blue, green, red = frame.mean(axis=(0, 1))[:3]
    except Exception:
        brightness = sum(signal_grid) / max(1, len(signal_grid))
        contrast = 0.0
        edge_density = 0.0
        blue = green = red = 0.0
    color_bias = (
        round(_clamp(float(blue) / 255.0), 6),
        round(_clamp(float(green) / 255.0), 6),
        round(_clamp(float(red) / 255.0), 6),
    )
    vector = tuple(
        round(value, 6)
        for value in (
            *signal_grid,
            *color_bias,
            _clamp(edge_density),
            float(fovea.get("brightness", 0.0)),
            float(fovea.get("contrast", 0.0)),
        )
    )
    return {
        "signal_grid": signal_grid,
        "motion_grid": motion_grid,
        "vector": vector,
        "focus_zone": focus_zone,
        "motion_energy": sum(motion_grid) / max(1, len(motion_grid)),
        "brightness": brightness,
        "contrast": contrast,
        "edge_density": edge_density,
        "color_bias": color_bias,
        "fovea": fovea,
        "pixel_signal_count": max(0, int(width) * int(height)),
    }


def _fovea_descriptor(cv2: object, frame: object, *, focus_index: int) -> dict[str, object]:
    height, width = _frame_shape(frame)
    column = focus_index % RETINA_GRID_WIDTH
    row = focus_index // RETINA_GRID_WIDTH
    cell_width = max(1, width // RETINA_GRID_WIDTH)
    cell_height = max(1, height // RETINA_GRID_HEIGHT)
    x1 = max(0, column * cell_width - cell_width // 2)
    y1 = max(0, row * cell_height - cell_height // 2)
    x2 = min(width, x1 + cell_width * 2)
    y2 = min(height, y1 + cell_height * 2)
    try:
        crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edge_gray = _edge_sample(cv2, gray)
        edges = cv2.Canny(edge_gray, 80, 160)
        return {
            "zone": _zone_for_index(focus_index),
            "bbox": [int(x1), int(y1), int(max(0, x2 - x1)), int(max(0, y2 - y1))],
            "brightness": round(_clamp(float(gray.mean()) / 255.0), 4),
            "contrast": round(_clamp(float(gray.std()) / 128.0), 4),
            "edge_density": round(_clamp(float(edges.mean()) / 255.0), 4),
            "raw_pixels": False,
        }
    except Exception:
        return {
            "zone": _zone_for_index(focus_index),
            "bbox": [int(x1), int(y1), int(max(0, x2 - x1)), int(max(0, y2 - y1))],
            "brightness": 0.0,
            "contrast": 0.0,
            "edge_density": 0.0,
            "raw_pixels": False,
        }


def _edge_sample(cv2: object, gray: object, *, max_width: int = 160) -> object:
    height, width = _frame_shape(gray)
    if width <= max_width or width <= 0 or height <= 0:
        return gray
    scale = max_width / float(width)
    return cv2.resize(gray, (max_width, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)


def _focus_index(signal_grid: tuple[float, ...], motion_grid: tuple[float, ...]) -> int:
    if not signal_grid:
        return 0
    mean_light = sum(signal_grid) / len(signal_grid)
    scores = [
        abs(light - mean_light) * 0.45 + motion_grid[index] * 1.25 + _center_bias(index) * 0.04
        for index, light in enumerate(signal_grid)
    ]
    return max(range(len(scores)), key=lambda index: scores[index])


def _zone_for_index(index: int) -> str:
    column = index % RETINA_GRID_WIDTH
    row = index // RETINA_GRID_WIDTH
    vertical = "upper" if row <= 0 else "lower" if row >= RETINA_GRID_HEIGHT - 1 else "middle"
    horizontal = "left" if column < 2 else "right" if column >= RETINA_GRID_WIDTH - 2 else "center"
    if horizontal == "center" and vertical == "middle":
        return "center"
    return f"{vertical}_{horizontal}"


def _center_bias(index: int) -> float:
    column = index % RETINA_GRID_WIDTH
    row = index // RETINA_GRID_WIDTH
    center_x = (RETINA_GRID_WIDTH - 1) / 2.0
    center_y = (RETINA_GRID_HEIGHT - 1) / 2.0
    distance = math.sqrt((column - center_x) ** 2 + (row - center_y) ** 2)
    return max(0.0, 1.0 - distance / 4.0)


def _salience(*, novelty: float, motion_energy: float, contrast: float, edge_density: float) -> float:
    return round(_clamp(max(novelty * 0.72, motion_energy * 2.4, contrast * 0.32, edge_density * 1.6)), 4)


def _event_kind(
    *,
    created: bool,
    novelty: float,
    motion_energy: float,
    focus_changed: bool,
    salience: float,
) -> str:
    if created:
        return "new_pattern"
    if novelty >= 0.55:
        return "novelty"
    if motion_energy >= 0.045:
        return "motion"
    if focus_changed and salience >= 0.25:
        return "focus_shift"
    return "steady"


def _pattern_threshold(settings: Settings) -> float:
    return max(0.16, min(0.55, float(settings.vision_pattern_match_threshold) * 1.55))


def _descriptor_length() -> int:
    return RETINA_CELL_COUNT + 6


def _nearest_pattern(patterns: list[EyePattern], vector: tuple[float, ...]) -> tuple[int | None, float]:
    if not patterns:
        return None, math.inf
    best_index: int | None = None
    best_distance = math.inf
    for index, pattern in enumerate(patterns):
        if len(pattern.vector) != len(vector):
            continue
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


def _float_value(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _clamp(value: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0
