"""Motion buttons: waving over an area fills a progress ring."""

from __future__ import annotations

import pygame

from . import gfx
from .tracker import TrackerBackend


class MotionButton:
    # set by the app when hand tracking runs: then buttons are clicked by hand
    # (hold still, pinch) and waving no longer presses them
    pointer = None

    def __init__(self, rect, label: str = "", color=gfx.CYAN, dwell: float = 1.0,
                 threshold: float = 0.10, decay: float = 1.2, icon: str | None = None):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.color = color
        self.dwell = dwell
        self.threshold = threshold
        self.decay = decay
        self.icon = icon
        self.progress = 0.0
        self.enabled = True
        self.flash = 0.0

    def reset(self) -> None:
        self.progress = 0.0
        self.flash = 0.0

    def update(self, tracker: TrackerBackend, dt: float) -> bool:
        self.flash = max(0.0, self.flash - dt)
        if not self.enabled:
            self.progress = 0.0
            return False
        pointer = MotionButton.pointer
        if pointer is not None and pointer.active:
            self.progress = pointer.progress_at(self.rect)
            if pointer.clicked(self.rect):
                self.progress = 0.0
                self.flash = 0.35
                return True
            return False
        motion = tracker.get_zone_motion(self.rect)
        if motion >= self.threshold:
            self.progress += dt / self.dwell
        else:
            self.progress -= dt * self.decay / self.dwell
        self.progress = max(0.0, min(1.0, self.progress))
        if self.progress >= 1.0:
            self.progress = 0.0
            self.flash = 0.35
            return True
        return False

    def draw(self, surface: pygame.Surface, selected: bool = False) -> None:
        alpha = 200 if self.enabled else 90
        base = (*gfx.lerp_color(self.color, gfx.WHITE, self.flash * 2), alpha)
        gfx.panel(surface, self.rect, (0, 0, 0, 120), radius=28, border=6 if not selected else 10,
                  border_color=base[:3])
        cx, cy = self.rect.center
        if self.icon == "left":
            pygame.draw.polygon(surface, self.color, [(cx + 30, cy - 45), (cx - 40, cy), (cx + 30, cy + 45)])
        elif self.icon == "right":
            pygame.draw.polygon(surface, self.color, [(cx - 30, cy - 45), (cx + 40, cy), (cx - 30, cy + 45)])
        if self.label:
            ty = cy if not self.icon else self.rect.bottom - 34
            gfx.draw_text(surface, self.label, 52 if not self.icon else 40, (cx, ty), gfx.WHITE)
        if self.progress > 0:
            r = min(self.rect.w, self.rect.h) // 2 - 14
            gfx.progress_ring(surface, (cx, cy), r, self.progress, gfx.YELLOW, 12)
