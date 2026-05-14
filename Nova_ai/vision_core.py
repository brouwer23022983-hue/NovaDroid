from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings

_FACE_CLASSIFIER: object | None = None
_FACE_CLASSIFIER_PATH = ""


@dataclass(frozen=True)
class VisionFrame:
    created_at: str
    driver: str
    available: bool
    scene: str
    objects: tuple[str, ...]
    faces: tuple[str, ...]
    hands: tuple[str, ...]
    motion: str
    attention_targets: tuple[str, ...]
    errors: tuple[str, ...] = ()
    frame_width: int = 0
    frame_height: int = 0
    brightness: float = 0.0
    contrast: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        if not self.available:
            return f"vision={self.driver}: niet beschikbaar ({'; '.join(self.errors) or 'geen camera-frame'})"
        objects = ", ".join(self.objects[:5]) if self.objects else "geen objecten"
        targets = ", ".join(self.attention_targets[:3]) if self.attention_targets else "geen focus"
        resolution = f"; resolutie={self.frame_width}x{self.frame_height}" if self.frame_width and self.frame_height else ""
        light = f"; licht={self.brightness:.0f}; contrast={self.contrast:.0f}" if self.brightness or self.contrast else ""
        return (
            f"vision={self.driver}: scene={self.scene}; objecten={objects}; "
            f"focus={targets}; motion={self.motion or 'none'}{resolution}{light}"
        )


class VisionCore:
    """Vision input contract for Nova.

    This layer stores structured visual features and summaries. It deliberately
    does not store raw camera frames by default.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings

    def status_text(self) -> str:
        frame = self.capture_frame()
        state = "available" if frame.available else "offline"
        return (
            f"vision=aan, driver={self.settings.vision_driver}, state={state}, "
            f"objects={len(frame.objects)}, state_path={self.settings.vision_state_path}"
        )

    def capture_frame(self) -> VisionFrame:
        driver = self.settings.vision_driver.strip().lower()
        if driver == "json":
            return _read_json_frame(self.settings.vision_state_path)
        if driver in {"opencv", "camera", "webcam"}:
            if self.settings.vision_live_enabled:
                from .vision_live_core import live_state_to_frame

                live_frame = live_state_to_frame(self.settings)
                if live_frame:
                    return live_frame
                return _offline_frame("opencv-live", "live feed is aan, maar heeft nog geen feature-state")
            return _capture_opencv_frame(self.settings)
        if driver in {"off", "none", "uit"}:
            return _offline_frame("off", "vision driver staat uit")
        return VisionFrame(
            created_at=_now(),
            driver="simulated",
            available=False,
            scene="geen echte camera actief",
            objects=(),
            faces=(),
            hands=(),
            motion="unknown",
            attention_targets=(),
            errors=("geen vision-driver gekoppeld",),
        )

    def write_template(self, *, available: bool = True) -> str:
        path = self.settings.vision_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = VisionFrame(
            created_at=_now(),
            driver="json",
            available=available,
            scene="werkbank voor Nova",
            objects=("tafel", "robot_frame", "laptop"),
            faces=(),
            hands=("hand_left", "hand_right"),
            motion="stable",
            attention_targets=("robot_frame",),
        )
        path.write_text(frame.to_json() + "\n", encoding="utf-8")
        return f"Vision template geschreven: {path}"

    def handle_console_command(self, text: str) -> str:
        command = text.strip().lower()
        if command in {"", "status"}:
            return self.status_text()
        if command in {"read", "frame", "capture"}:
            return self.capture_frame().context_text()
        if command in {"detect", "cameras", "camera-detect", "probe"}:
            return _detect_cameras_text(self.settings)
        if command in {"cortex", "visual-cortex", "visual_cortex"}:
            from .visual_cortex_core import build_visual_cortex_core

            cortex = build_visual_cortex_core(self.settings)
            return cortex.analyze_frame(self.capture_frame()).context_text()
        if command in {"world", "world-model", "world_model"}:
            from .visual_cortex_core import build_visual_cortex_core
            from .world_model_core import build_world_model_core

            frame = self.capture_frame()
            cortex = build_visual_cortex_core(self.settings).analyze_frame(frame)
            world = build_world_model_core(self.settings).update_from_vision(frame, cortex)
            return world.context_text()
        if command in {"json", "snapshot"}:
            return self.capture_frame().to_json()
        if command in {"template", "write-template", "init"}:
            return self.write_template(available=True)
        return "Onbekend vision commando. Gebruik: status, read, json, detect, template."


def build_vision_core(settings: Settings) -> VisionCore:
    return VisionCore(settings=settings)


def _read_json_frame(path: str | Path) -> VisionFrame:
    selected = Path(path)
    if not selected.exists():
        return _offline_frame("json", f"vision bestand ontbreekt: {selected}")
    try:
        data = json.loads(selected.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _offline_frame("json", f"vision bestand kon niet gelezen worden: {exc}")
    if not isinstance(data, dict):
        return _offline_frame("json", "vision root moet een object zijn")

    return VisionFrame(
        created_at=str(data.get("created_at") or _now()),
        driver=str(data.get("driver") or "json"),
        available=bool(data.get("available", True)),
        scene=str(data.get("scene") or ""),
        objects=_string_tuple(data.get("objects")),
        faces=_string_tuple(data.get("faces")),
        hands=_string_tuple(data.get("hands")),
        motion=str(data.get("motion") or ""),
        attention_targets=_string_tuple(data.get("attention_targets")),
        errors=_string_tuple(data.get("errors")),
        frame_width=_int_value(data.get("frame_width")),
        frame_height=_int_value(data.get("frame_height")),
        brightness=_float_value(data.get("brightness")),
        contrast=_float_value(data.get("contrast")),
    )


def _capture_opencv_frame(settings: Settings) -> VisionFrame:
    try:
        cv2 = _load_cv2()
    except Exception as exc:
        return _offline_frame("opencv", f"OpenCV ontbreekt: {exc}")

    capture = _open_capture(cv2, settings.vision_camera_index, settings.vision_camera_backend)
    if not capture or not capture.isOpened():
        return _offline_frame(
            "opencv",
            (
                f"camera index {settings.vision_camera_index} niet geopend "
                f"(backend={settings.vision_camera_backend})"
            ),
        )
    try:
        _set_capture_size(
            capture,
            cv2,
            width=settings.vision_camera_width,
            height=settings.vision_camera_height,
            fourcc=settings.vision_camera_fourcc,
        )
        ok = False
        frame: Any = None
        for _ in range(3):
            ok, frame = capture.read()
            if ok and frame is not None:
                break
        if not ok or frame is None:
            return _offline_frame("opencv", "camera geopend maar geen frame ontvangen")
        frame = _apply_camera_orientation(cv2, frame, settings)
        return _frame_from_opencv(cv2, frame, settings)
    except Exception as exc:
        return _offline_frame("opencv", f"camera-frame verwerken mislukt: {exc}")
    finally:
        try:
            capture.release()
        except Exception:
            pass


def _frame_from_opencv(cv2: object, frame: object, settings: Settings) -> VisionFrame:
    height, width = _frame_shape(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    objects = _scene_objects(width=width, height=height, brightness=brightness, contrast=contrast)
    faces = _detect_faces(cv2, gray)
    hands: tuple[str, ...] = ()
    attention_targets = _attention_targets(faces=faces, objects=objects)
    motion = "stable"
    scene = (
        f"live camera sample via {settings.vision_camera_backend}; "
        f"brightness={brightness:.0f}; contrast={contrast:.0f}"
    )
    return VisionFrame(
        created_at=_now(),
        driver="opencv",
        available=True,
        scene=scene,
        objects=objects,
        faces=faces,
        hands=hands,
        motion=motion,
        attention_targets=attention_targets,
        frame_width=width,
        frame_height=height,
        brightness=round(brightness, 2),
        contrast=round(contrast, 2),
    )


def _apply_camera_orientation(cv2: object, frame: Any, settings: Settings) -> Any:
    if not settings.vision_camera_flip_horizontal:
        return frame
    flip = getattr(cv2, "flip", None)
    if not callable(flip):
        return frame
    return flip(frame, 1)


def _detect_cameras_text(settings: Settings) -> str:
    try:
        cv2 = _load_cv2()
    except Exception as exc:
        return f"vision> OpenCV ontbreekt: {exc}"
    found: list[str] = []
    for index in range(max(1, settings.vision_camera_probe_count)):
        capture = _open_capture(cv2, index, settings.vision_camera_backend)
        if not capture or not capture.isOpened():
            continue
        try:
            ok, frame = capture.read()
            if ok and frame is not None:
                height, width = _frame_shape(frame)
                found.append(f"index={index}, backend={settings.vision_camera_backend}, frame={width}x{height}")
        finally:
            try:
                capture.release()
            except Exception:
                pass
    if not found:
        return "vision> geen OpenCV-camera gevonden"
    return "vision> gevonden camera's:\n" + "\n".join(f"- {item}" for item in found)


def _offline_frame(driver: str, error: str) -> VisionFrame:
    return VisionFrame(
        created_at=_now(),
        driver=driver,
        available=False,
        scene="",
        objects=(),
        faces=(),
        hands=(),
        motion="",
        attention_targets=(),
        errors=(error,),
    )


def _write_frame_snapshot(path: str | Path, frame: VisionFrame) -> None:
    selected = Path(path)
    selected.parent.mkdir(parents=True, exist_ok=True)
    selected.write_text(frame.to_json() + "\n", encoding="utf-8")


def _string_tuple(value: object) -> tuple[str, ...]:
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


def _load_cv2() -> object:
    import cv2  # type: ignore[import-not-found]

    return cv2


def _open_capture(cv2: object, index: int, backend: str) -> object:
    flag = _backend_flag(cv2, backend)
    if flag is None:
        return cv2.VideoCapture(index)
    return cv2.VideoCapture(index, flag)


def _backend_flag(cv2: object, backend: str) -> int | None:
    key = backend.strip().lower()
    if key in {"", "auto", "default"}:
        return None
    names = {
        "dshow": "CAP_DSHOW",
        "directshow": "CAP_DSHOW",
        "msmf": "CAP_MSMF",
        "vfw": "CAP_VFW",
    }
    name = names.get(key)
    if not name:
        return None
    value = getattr(cv2, name, None)
    if value is None:
        return None
    return int(value)


def _set_capture_size(
    capture: object,
    cv2: object,
    *,
    width: int,
    height: int,
    fourcc: str = "",
    fps: float = 0.0,
) -> None:
    code = fourcc.strip()
    if code and len(code) >= 4:
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*code[:4]))
    if width > 0:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    if height > 0:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    if fps > 0:
        capture.set(cv2.CAP_PROP_FPS, float(fps))
    buffer_size = getattr(cv2, "CAP_PROP_BUFFERSIZE", None)
    if buffer_size is not None:
        capture.set(buffer_size, 1)


def _frame_shape(frame: object) -> tuple[int, int]:
    shape = getattr(frame, "shape", None)
    if not shape or len(shape) < 2:
        return 0, 0
    return int(shape[0]), int(shape[1])


def _scene_objects(*, width: int, height: int, brightness: float, contrast: float) -> tuple[str, ...]:
    objects = ["camera_frame", f"resolution_{width}x{height}"]
    if brightness < 45:
        objects.append("low_light")
    elif brightness > 210:
        objects.append("bright_scene")
    else:
        objects.append("lit_scene")
    objects.append("visual_edges" if contrast >= 18 else "low_contrast")
    return tuple(objects)


def _detect_faces(cv2: object, gray: object) -> tuple[str, ...]:
    try:
        classifier = _face_classifier(cv2)
        if classifier is None:
            return ()
        height, width = _frame_shape(gray)
        sample = gray
        min_size = (40, 40)
        if width > 320:
            scale = 320.0 / float(width)
            sample = cv2.resize(gray, (320, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
            min_size = (24, 24)
        faces = classifier.detectMultiScale(sample, scaleFactor=1.15, minNeighbors=5, minSize=min_size)
    except Exception:
        return ()
    return tuple(f"face_{index + 1}" for index, _face in enumerate(faces[:4]))


def _face_classifier(cv2: object) -> object | None:
    global _FACE_CLASSIFIER, _FACE_CLASSIFIER_PATH
    cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    if _FACE_CLASSIFIER is not None and _FACE_CLASSIFIER_PATH == cascade_path:
        return _FACE_CLASSIFIER
    classifier = cv2.CascadeClassifier(cascade_path)
    if classifier.empty():
        return None
    _FACE_CLASSIFIER = classifier
    _FACE_CLASSIFIER_PATH = cascade_path
    return classifier


def _attention_targets(*, faces: tuple[str, ...], objects: tuple[str, ...]) -> tuple[str, ...]:
    if faces:
        return tuple(faces[:2])
    if "low_light" in objects:
        return ("lighting",)
    return ("camera_center",)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
