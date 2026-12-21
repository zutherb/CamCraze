"""Base class for scenes (menu, games)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pygame

from .engine.input import Action

if TYPE_CHECKING:  # pragma: no cover
    from .app import App


class Scene:
    #: Color mod for the camera image (applied on the GPU), e.g. dimmed in the menu
    tint: tuple[int, int, int] = (255, 255, 255)

    def __init__(self, app: "App"):
        self.app = app
        self.W, self.H = app.size
        #: Hitboxes shown in the debug overlay: (rect, value)
        self.debug_zones: list[tuple[pygame.Rect, float]] = []

    # Lifecycle
    def enter(self) -> None:
        pass

    def exit(self) -> None:
        pass

    # Input / logic / drawing
    def handle_action(self, action: Action) -> None:
        pass

    def update(self, dt: float) -> None:
        pass

    def draw(self, surface: pygame.Surface) -> None:
        pass

    def hand_rate(self) -> float:
        """Hand detections per second this scene needs (menus: as many as possible)."""
        return 30.0

    def shows_pointer(self) -> bool:
        """Whether the app draws the hand cursor over this scene."""
        return True

    def back_gesture(self) -> tuple[str, float] | None:
        """Label and hold-time factor for the two-hand "back" gesture (None = disabled)."""
        return "BACK", 1.0

    def process_background(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Hook to modify the camera image (e.g. fun mirror)."""
        return frame_rgb

    # Tracking helper that records zones for debugging
    def zone_motion(self, rect) -> float:
        value = self.app.tracker.get_zone_motion(rect)
        if self.app.debug:
            self.debug_zones.append((pygame.Rect(rect), value))
        return value
