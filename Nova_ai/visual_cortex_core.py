from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from .config import Settings
from .vision_core import VisionFrame


@dataclass(frozen=True)
class VisualCortexRegion:
    key: str
    role: str
    activation: float
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class VisualCortexSnapshot:
    created_at: str
    available: bool
    mode: str
    attention_targets: tuple[str, ...]
    regions: tuple[VisualCortexRegion, ...]
    dorsal_packet: tuple[str, ...]
    ventral_packet: tuple[str, ...]
    feedback_packet: tuple[str, ...]
    notes: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def context_text(self) -> str:
        active = ", ".join(
            f"{region.key}={region.activation:.2f}"
            for region in self.regions
            if region.activation >= 0.20
        )
        if not active:
            active = "geen actieve visuele regio"
        dorsal = ", ".join(self.dorsal_packet) if self.dorsal_packet else "geen waar/actie packet"
        ventral = ", ".join(self.ventral_packet) if self.ventral_packet else "geen wat/object packet"
        return (
            f"VisualCortex mode={self.mode}; active={active}; "
            f"dorsal={dorsal}; ventral={ventral}."
        )


class VisualCortexCore:
    """Software visual-cortex layer for camera/eye features.

    The wiring follows a practical machine equivalent of the biological visual
    flow: retina/camera features -> LGN relay -> V1/V2 early features -> V4/MT
    specialization -> ventral what-stream and dorsal where/action-stream.
    """

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings

    def analyze_frame(self, frame: VisionFrame) -> VisualCortexSnapshot:
        if not frame.available:
            snapshot = VisualCortexSnapshot(
                created_at=_now(),
                available=False,
                mode="offline",
                attention_targets=(),
                regions=_offline_regions(),
                dorsal_packet=(),
                ventral_packet=(),
                feedback_packet=(),
                notes=frame.errors or ("geen camera-frame",),
            )
            self.write_snapshot(snapshot)
            return snapshot

        object_count = len(frame.objects)
        social_count = len(frame.faces) + len(frame.hands)
        target_count = len(frame.attention_targets)
        motion_active = frame.motion.lower() not in {"", "none", "stable", "unknown"}

        retina = 0.82
        lgn = 0.76
        v1 = _clamp(0.34 + object_count * 0.04 + social_count * 0.05)
        v2 = _clamp(0.24 + object_count * 0.05 + target_count * 0.08)
        v4 = _clamp(0.18 + object_count * 0.08 + len(frame.faces) * 0.10)
        mt = 0.72 if motion_active else 0.22
        dorsal = _clamp(0.20 + target_count * 0.12 + len(frame.hands) * 0.12 + (0.20 if motion_active else 0.0))
        ventral = _clamp(0.20 + object_count * 0.10 + len(frame.faces) * 0.16)
        feedback = _clamp(0.16 + target_count * 0.12 + max(dorsal, ventral) * 0.24)

        snapshot = VisualCortexSnapshot(
            created_at=_now(),
            available=True,
            mode=_mode(dorsal=dorsal, ventral=ventral, motion_active=motion_active),
            attention_targets=frame.attention_targets,
            regions=(
                VisualCortexRegion("retina", "camera/eye feature intake", retina, ("luminance", "field", "timestamp")),
                VisualCortexRegion("lgn", "relay and gain control", lgn, ("gated_frame", "salience_gain")),
                VisualCortexRegion("v1", "edges, contrast, orientation", v1, ("edges", "contrast", "orientation")),
                VisualCortexRegion("v2", "contours and grouped forms", v2, ("contours", "figure_ground", "shape_groups")),
                VisualCortexRegion("v4", "color/form/object features", v4, ("object_features", "color_form", "face_bias")),
                VisualCortexRegion("mt", "motion and direction", mt, ("motion", "direction", "speed_hint")),
                VisualCortexRegion("dorsal_stream", "where/action pathway", dorsal, ("location_targets", "hand_motion", "movement_affordance")),
                VisualCortexRegion("ventral_stream", "what/object pathway", ventral, ("objects", "faces", "identity_hints")),
                VisualCortexRegion("top_down_feedback", "attention feedback", feedback, ("attention_targets", "expected_features")),
            ),
            dorsal_packet=_dorsal_packet(frame, motion_active),
            ventral_packet=_ventral_packet(frame),
            feedback_packet=_feedback_packet(frame),
            notes=("raw frames blijven buiten memory; alleen features worden doorgegeven",),
        )
        self.write_snapshot(snapshot)
        return snapshot

    def write_snapshot(self, snapshot: VisualCortexSnapshot) -> str:
        path = self.settings.visual_cortex_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(snapshot.to_json() + "\n", encoding="utf-8")
        return f"VisualCortex-state geschreven: {path}"


def build_visual_cortex_core(settings: Settings) -> VisualCortexCore:
    return VisualCortexCore(settings=settings)


def _offline_regions() -> tuple[VisualCortexRegion, ...]:
    return (
        VisualCortexRegion("retina", "camera/eye feature intake", 0.0, ()),
        VisualCortexRegion("lgn", "relay and gain control", 0.0, ()),
        VisualCortexRegion("v1", "edges, contrast, orientation", 0.0, ()),
        VisualCortexRegion("v2", "contours and grouped forms", 0.0, ()),
        VisualCortexRegion("v4", "color/form/object features", 0.0, ()),
        VisualCortexRegion("mt", "motion and direction", 0.0, ()),
        VisualCortexRegion("dorsal_stream", "where/action pathway", 0.0, ()),
        VisualCortexRegion("ventral_stream", "what/object pathway", 0.0, ()),
        VisualCortexRegion("top_down_feedback", "attention feedback", 0.0, ()),
    )


def _dorsal_packet(frame: VisionFrame, motion_active: bool) -> tuple[str, ...]:
    packet: list[str] = []
    if frame.attention_targets:
        packet.append("targets=" + ",".join(frame.attention_targets[:4]))
    if frame.hands:
        packet.append("hands=" + ",".join(frame.hands[:4]))
    if motion_active:
        packet.append(f"motion={frame.motion}")
    return tuple(packet)


def _ventral_packet(frame: VisionFrame) -> tuple[str, ...]:
    packet: list[str] = []
    if frame.objects:
        packet.append("objects=" + ",".join(frame.objects[:6]))
    if frame.faces:
        packet.append("faces=" + ",".join(frame.faces[:3]))
    if frame.scene:
        packet.append(f"scene={frame.scene}")
    return tuple(packet)


def _feedback_packet(frame: VisionFrame) -> tuple[str, ...]:
    packet = list(frame.attention_targets[:4])
    if frame.faces:
        packet.append("social_attention")
    if frame.hands:
        packet.append("hand_attention")
    return tuple(dict.fromkeys(packet))


def _mode(*, dorsal: float, ventral: float, motion_active: bool) -> str:
    if motion_active and dorsal >= ventral:
        return "dorsal_motion_focus"
    if ventral > dorsal:
        return "ventral_object_focus"
    if dorsal > 0.35:
        return "dorsal_spatial_focus"
    return "early_visual_features"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
