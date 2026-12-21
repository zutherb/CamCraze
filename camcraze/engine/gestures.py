"""Whole-body gestures on top of the motion tracker.

``TwoHandWave`` – wave both hands above your head (motion in two zones in the
top-left and top-right of the image at the same time) and hold it until the ring
is full. It acts like Esc / the B button: pause a game, leave the pause menu,
open the quit dialog in the main menu.

Why not "hands on head"? The frame-difference tracker only sees *motion*; a pose
that is held still is invisible to it. A pose backend (e.g. MoveNet behind the
``TrackerBackend`` interface) could add static poses later.
"""

from __future__ import annotations

import pygame

from . import gfx
from .tracker import TrackerBackend


class TwoHandWave:
    RELEASE_TIME = 0.4  # both zones must calm down before the gesture can fire again

    def __init__(self, screen_size: tuple[int, int], dwell: float = 1.2, threshold: float = 0.10,
                 decay: float = 2.5):
        w, h = screen_size
        zw, zh = int(w * 0.22), int(h * 0.24)
        # left/right of where the head usually is, high up (the image is mirrored)
        self.left = pygame.Rect(int(w * 0.17), 0, zw, zh)
        self.right = pygame.Rect(w - int(w * 0.17) - zw, 0, zw, zh)
        self.center = (w // 2, int(h * 0.13))
        self.dwell = dwell
        self.threshold = threshold
        self.decay = decay
        self.progress = 0.0
        self.armed = True
        self._calm = 0.0
        self.left_value = 0.0
        self.right_value = 0.0
        self.flash = 0.0

    def reset(self, disarm: bool = False) -> None:
        self.progress = 0.0
        if disarm:
            self.armed = False
            self._calm = 0.0

    def update(self, tracker: TrackerBackend, dt: float, dwell: float | None = None) -> bool:
        """Returns True once when the gesture is completed. ``dwell`` overrides the hold time."""
        self.left_value = tracker.get_zone_motion(self.left)
        self.right_value = tracker.get_zone_motion(self.right)
        return self._advance(dt, dwell)

    def _advance(self, dt: float, dwell: float | None) -> bool:
        dwell = dwell or self.dwell
        self.flash = max(0.0, self.flash - dt)
        both = self.left_value >= self.threshold and self.right_value >= self.threshold
        if not self.armed:
            any_active = self.left_value >= self.threshold or self.right_value >= self.threshold
            self._calm = 0.0 if any_active else self._calm + dt
            if self._calm >= self.RELEASE_TIME:
                self.armed = True
            return False
        if both:
            self.progress += dt / dwell
        else:
            self.progress -= dt * self.decay / dwell
        self.progress = max(0.0, min(1.0, self.progress))
        if self.progress >= 1.0:
            self.reset(disarm=True)
            self.flash = 0.4
            return True
        return False

    HANDS_TOP = 0.5  # both open hands above this share of the screen height ...
    HANDS_APART = 0.12  # ... and at least this share of the width apart (two hands, not one)

    def update_hands(self, hands, dt: float, dwell: float | None = None) -> bool:
        """Hand-tracking variant: both open hands raised – wherever the player stands."""
        self.hand_mode = True
        w, h = self.center[0] * 2, self.left.bottom / 0.24
        up = sorted((hd for hd in hands if hd.y < h * self.HANDS_TOP and not hd.grab), key=lambda hd: hd.x)
        both = len(up) >= 2 and up[-1].x - up[0].x >= w * self.HANDS_APART
        self.left_value = 1.0 if up else 0.0
        self.right_value = 1.0 if both else 0.0
        self.raised = [(hd.x, hd.y) for hd in up]
        return self._advance(dt, dwell)

    def draw(self, surface: pygame.Surface, label: str = "BACK") -> None:
        """Feedback while the gesture is being performed."""
        if self.progress <= 0.02 and self.flash <= 0:
            return
        if getattr(self, "hand_mode", False):
            for x, y in getattr(self, "raised", []):
                pygame.draw.circle(surface, gfx.YELLOW, (int(x), int(y)), 46, 8)
        else:
            for rect, value in ((self.left, self.left_value), (self.right, self.right_value)):
                col = gfx.YELLOW if value >= self.threshold else (160, 160, 160)
                pygame.draw.rect(surface, col, rect, 6, border_radius=24)
        cx, cy = self.center
        gfx.alpha_circle(surface, (0, 0, 0, 150), (cx, cy), 95)
        gfx.progress_ring(surface, (cx, cy), 85, 1.0 if self.flash > 0 else self.progress, gfx.YELLOW, 14)
        gfx.draw_text(surface, label, 44, (cx, cy), gfx.WHITE)
