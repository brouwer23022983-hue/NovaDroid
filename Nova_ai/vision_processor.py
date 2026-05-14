from __future__ import annotations

from dataclasses import asdict

from .config import Settings
from .input_event_core import InputEvent, build_input_event
from .visual_cortex_core import VisualCortexCore, build_visual_cortex_core
from .vision_core import VisionCore, build_vision_core
from .world_model_core import WorldModelCore, build_world_model_core


class VisionProcessor:
    """Regulates structured camera/vision frames into input events."""

    def __init__(
        self,
        *,
        settings: Settings,
        vision: VisionCore | None = None,
        visual_cortex: VisualCortexCore | None = None,
        world_model: WorldModelCore | None = None,
    ) -> None:
        self.settings = settings
        self.vision = vision or build_vision_core(settings)
        self.visual_cortex = visual_cortex or build_visual_cortex_core(settings)
        self.world_model = world_model or build_world_model_core(settings)

    def capture_event(self) -> InputEvent:
        frame = self.vision.capture_frame()
        cortex = self.visual_cortex.analyze_frame(frame)
        world = self.world_model.update_from_vision(frame, cortex)
        if not frame.available:
            return build_input_event(
                source="vision",
                kind="offline",
                payload={
                    **asdict(frame),
                    "visual_cortex": asdict(cortex),
                    "world_model": asdict(world),
                },
                confidence=0.10,
                salience=0.0,
                tags=("offline", "visual_cortex", "world_model"),
                enabled=False,
            )

        salience = 0.25
        if frame.faces or frame.hands:
            salience = max(salience, 0.55)
        if frame.motion and frame.motion.lower() not in {"", "none", "stable", "unknown"}:
            salience = max(salience, 0.60)
        if frame.attention_targets:
            salience = max(salience, 0.50)
        if cortex.mode in {"dorsal_motion_focus", "ventral_object_focus"}:
            salience = max(salience, 0.62)
        if world.mode in {"occupied_near_field", "planning_ready"}:
            salience = max(salience, 0.66)

        return build_input_event(
            source="vision",
            kind="scene",
            payload={
                **asdict(frame),
                "visual_cortex": asdict(cortex),
                "world_model": asdict(world),
            },
            confidence=0.78,
            salience=salience,
            tags=(
                "scene",
                "camera",
                "visual_cortex",
                "world_model",
                "retina",
                "lgn",
                "v1",
                "dorsal",
                "ventral",
                "depth",
                "segmentation",
                "occupancy",
            ),
        )

    def status_text(self) -> str:
        event = self.capture_event()
        return (
            f"vision_processor={event.kind}, enabled={str(event.enabled).lower()}, "
            f"driver={self.settings.vision_driver}, cortex_state={self.settings.visual_cortex_state_path}, "
            f"world_state={self.settings.world_model_state_path}"
        )


def build_vision_processor(settings: Settings) -> VisionProcessor:
    return VisionProcessor(settings=settings)
