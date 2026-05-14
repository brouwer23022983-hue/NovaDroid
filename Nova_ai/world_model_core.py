from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from .config import Settings
from .vision_core import VisionFrame
from .visual_cortex_core import VisualCortexSnapshot


@dataclass(frozen=True)
class WorldTrack:
    key: str
    label: str
    class_name: str
    confidence: float
    range_band: str
    bearing: str
    motion: str


@dataclass(frozen=True)
class WorldModelSnapshot:
    created_at: str
    available: bool
    mode: str
    depth_state: str
    segmentation_layers: tuple[str, ...]
    occupancy_zones: tuple[str, ...]
    tracks: tuple[WorldTrack, ...]
    planning_hints: tuple[str, ...]
    notes: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        tracks = ", ".join(f"{track.label}:{track.range_band}/{track.bearing}" for track in self.tracks[:5])
        if not tracks:
            tracks = "geen tracks"
        occupancy = ", ".join(self.occupancy_zones) if self.occupancy_zones else "geen occupancy"
        hints = ", ".join(self.planning_hints[:4]) if self.planning_hints else "geen planning hints"
        return (
            f"WorldModel mode={self.mode}; depth={self.depth_state}; "
            f"tracks={tracks}; occupancy={occupancy}; hints={hints}."
        )


class WorldModelCore:
    """Tesla-inspired, Nova-owned scene/world model contract.

    Camera features are converted into robot-useful state: depth estimate,
    segmentation layers, occupancy zones, object tracks and planning hints.
    This is not a motor controller and it never stores raw video by default.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings

    def update_from_vision(
        self,
        frame: VisionFrame,
        cortex: VisualCortexSnapshot,
    ) -> WorldModelSnapshot:
        if not frame.available:
            snapshot = WorldModelSnapshot(
                created_at=_now(),
                available=False,
                mode="offline",
                depth_state="unavailable",
                segmentation_layers=(),
                occupancy_zones=(),
                tracks=(),
                planning_hints=(),
                notes=frame.errors or ("geen camera-frame",),
            )
            self.write_snapshot(snapshot)
            return snapshot

        tracks = _tracks_from_frame(frame)
        occupancy = _occupancy_from_tracks(tracks, frame)
        planning_hints = _planning_hints(frame, cortex, tracks, occupancy)
        segmentation_layers = _segmentation_layers(frame, tracks)
        snapshot = WorldModelSnapshot(
            created_at=_now(),
            available=True,
            mode=_mode(tracks, occupancy, planning_hints),
            depth_state=_depth_state(frame, cortex),
            segmentation_layers=segmentation_layers,
            occupancy_zones=occupancy,
            tracks=tracks,
            planning_hints=planning_hints,
            notes=(
                "multi-cam/depth/segmentation kan later echte drivers krijgen",
                "output blijft intent/context, geen direct motorcommando",
            ),
        )
        self.write_snapshot(snapshot)
        return snapshot

    def write_snapshot(self, snapshot: WorldModelSnapshot) -> str:
        path = self.settings.world_model_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(snapshot.to_json() + "\n", encoding="utf-8")
        return f"WorldModel-state geschreven: {path}"


def build_world_model_core(settings: Settings) -> WorldModelCore:
    return WorldModelCore(settings=settings)


def _tracks_from_frame(frame: VisionFrame) -> tuple[WorldTrack, ...]:
    tracks: list[WorldTrack] = []
    labels = [(label, "object") for label in frame.objects]
    labels.extend((label, "face") for label in frame.faces)
    labels.extend((label, "hand") for label in frame.hands)
    for index, (label, class_name) in enumerate(labels[:16]):
        tracks.append(
            WorldTrack(
                key=f"{class_name}:{_safe_key(label)}:{index}",
                label=label,
                class_name=class_name,
                confidence=_confidence(class_name, label, frame),
                range_band=_range_band(index, class_name, label, frame),
                bearing=_bearing(index),
                motion=frame.motion or "unknown",
            )
        )
    return tuple(tracks)


def _segmentation_layers(frame: VisionFrame, tracks: tuple[WorldTrack, ...]) -> tuple[str, ...]:
    layers = ["free_space_proxy", "object_masks"]
    if frame.faces:
        layers.append("person_face_masks")
    if frame.hands:
        layers.append("hand_masks")
    if any("floor" in item.lower() or "grond" in item.lower() for item in frame.objects):
        layers.append("floor_plane")
    if tracks:
        layers.append("track_ids")
    return tuple(dict.fromkeys(layers))


def _occupancy_from_tracks(
    tracks: tuple[WorldTrack, ...],
    frame: VisionFrame,
) -> tuple[str, ...]:
    zones: list[str] = []
    for track in tracks:
        if track.range_band == "near":
            zones.append(f"near_{track.bearing}")
        elif track.range_band == "mid":
            zones.append(f"mid_{track.bearing}")
    if not zones and frame.objects:
        zones.append("far_scene_objects")
    return tuple(dict.fromkeys(zones[:8]))


def _planning_hints(
    frame: VisionFrame,
    cortex: VisualCortexSnapshot,
    tracks: tuple[WorldTrack, ...],
    occupancy: tuple[str, ...],
) -> tuple[str, ...]:
    hints: list[str] = []
    if any(track.class_name == "hand" for track in tracks):
        hints.append("hand_interaction_possible")
    if any(track.class_name == "face" for track in tracks):
        hints.append("social_attention")
    if frame.attention_targets:
        hints.append("focus_targets=" + ",".join(frame.attention_targets[:4]))
    if any(zone.startswith("near_") for zone in occupancy):
        hints.append("near_object_slow_motion")
    if cortex.mode.startswith("dorsal"):
        hints.append("where_action_stream_active")
    if cortex.mode.startswith("ventral"):
        hints.append("what_object_stream_active")
    return tuple(dict.fromkeys(hints))


def _depth_state(frame: VisionFrame, cortex: VisualCortexSnapshot) -> str:
    if "depth" in frame.scene.lower():
        return "driver_depth"
    if cortex.available and frame.attention_targets:
        return "monocular_attention_estimate"
    if frame.objects or frame.hands or frame.faces:
        return "monocular_object_estimate"
    return "scene_only"


def _mode(
    tracks: tuple[WorldTrack, ...],
    occupancy: tuple[str, ...],
    planning_hints: tuple[str, ...],
) -> str:
    if any(zone.startswith("near_") for zone in occupancy):
        return "occupied_near_field"
    if planning_hints:
        return "planning_ready"
    if tracks:
        return "tracking"
    return "scene_context"


def _confidence(class_name: str, label: str, frame: VisionFrame) -> float:
    value = 0.62
    if class_name in {"face", "hand"}:
        value += 0.12
    if label in frame.attention_targets:
        value += 0.12
    return _clamp(value)


def _range_band(index: int, class_name: str, label: str, frame: VisionFrame) -> str:
    if label in frame.attention_targets or class_name == "hand":
        return "near"
    if index <= 3:
        return "mid"
    return "far"


def _bearing(index: int) -> str:
    return ("left", "center", "right", "center")[index % 4]


def _safe_key(value: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else "_" for char in value).strip("_")
    return cleaned[:32] or "unknown"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
