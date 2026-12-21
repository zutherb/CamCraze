"""Shared fixtures. Everything runs headless: no camera, no display, no audio device."""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pygame  # noqa: E402
import pytest  # noqa: E402

from camcraze.engine.config import Config  # noqa: E402
from camcraze.engine.tracker import TrackerBackend, rect_tuple  # noqa: E402


class FakeTracker(TrackerBackend):
    """Deterministic tracker: motion is 'present' inside configurable screen rectangles."""

    name = "fake"

    def __init__(self):
        self.hot: list[tuple[float, float, float, float]] = []
        self.value = 0.0  # value used everywhere when hot is empty
        self.global_value = 0.0
        self.vector = (0.0, 0.0)

    def process(self, frame_bgr, timestamp) -> None:
        pass

    def _overlap(self, rect) -> float:
        x, y, w, h = rect_tuple(rect)
        best = 0.0
        for hx, hy, hw, hh in self.hot:
            ix = max(0.0, min(x + w, hx + hw) - max(x, hx))
            iy = max(0.0, min(y + h, hy + hh) - max(y, hy))
            if w * h > 0:
                best = max(best, ix * iy / (w * h))
        return best

    def get_zone_motion(self, rect) -> float:
        return self._overlap(rect) if self.hot else self.value

    def get_motion_vector(self, rect):
        return self.vector

    def get_global_motion(self) -> float:
        return self.global_value

    def get_debug_mask(self):
        return np.zeros((180, 320), np.uint8)


@pytest.fixture
def fake_tracker() -> FakeTracker:
    return FakeTracker()


@pytest.fixture
def app(tmp_path, fake_tracker):
    """A real App (software renderer, dummy camera) wired to the FakeTracker."""
    from camcraze.app import App

    cfg = Config()
    cfg.root = tmp_path
    cfg.display.fullscreen = False
    cfg.display.renderer = "software"
    cfg.display.vsync = False
    cfg.audio.enabled = False
    cfg.menu_motion_select = False
    cfg.hands.enabled = False  # games use motion control; hand tests inject their own source
    cfg.body.enabled = False  # ... the same for body tracking
    application = App(cfg, force_dummy=True, tracker=fake_tracker)
    yield application
    application.camera.stop()
    pygame.quit()


def run_frames(app, seconds: float, dt: float = 1 / 60, draw: bool = False) -> None:
    """Advances the current scene without the full app loop (fast, deterministic)."""
    for _ in range(int(seconds / dt)):
        scene = app.scene
        scene.update(dt)
        if draw:
            scene.draw(app.display.begin(scene.tint))
