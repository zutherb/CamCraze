"""Fun Mirror: real-time AR distortion mirror with switchable OpenCV effects.

All effects work on the small capture frame (e.g. 640x360) before the GPU scales
it up, so they stay cheap enough for 60 FPS on a Raspberry Pi.
"""

from __future__ import annotations

import colorsys
import math

import cv2
import numpy as np
import pygame

from ..engine import gfx
from ..engine.input import Action
from ..engine.widgets import MotionButton
from .base import BaseGame


# --------------------------------------------------------------------------
# Effects (pure functions / small stateful classes on RGB uint8 frames)
# --------------------------------------------------------------------------
def symmetry(frame: np.ndarray) -> np.ndarray:
    """Left half mirrored onto the right half."""
    h, w = frame.shape[:2]
    half = w // 2
    out = frame.copy()
    out[:, w - half:] = frame[:, :half][:, ::-1]
    return out


def kaleidoscope(frame: np.ndarray) -> np.ndarray:
    """4-way kaleidoscope built from the centre region of the image."""
    h, w = frame.shape[:2]
    qh, qw = h // 2, w // 2
    y0, x0 = (h - qh) // 2, (w - qw) // 2
    q = frame[y0:y0 + qh, x0:x0 + qw]
    top = np.hstack([q, q[:, ::-1]])
    out = np.vstack([top, top[::-1]])
    if out.shape[:2] != (h, w):
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(out)


class Bulge:
    """Fisheye/bulge distortion via a pre-computed cv2.remap lookup table."""

    def __init__(self, strength: float = 0.55, radius: float = 0.55):
        self.strength = strength
        self.radius = radius
        self._maps: tuple[np.ndarray, np.ndarray] | None = None
        self._size: tuple[int, int] | None = None

    def build(self, w: int, h: int) -> None:
        ys, xs = np.indices((h, w), dtype=np.float32)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        rad = self.radius * min(w, h)
        dx, dy = xs - cx, ys - cy
        r = np.sqrt(dx * dx + dy * dy)
        rn = np.clip(r / rad, 0.0, 1.0)
        # Inside the radius the source radius is r * rn^strength (< r), i.e. pixels
        # are sampled closer to the centre → magnified bulge. Continuous at rn = 1.
        factor = (rn ** self.strength).astype(np.float32)
        self._maps = ((cx + dx * factor).astype(np.float32), (cy + dy * factor).astype(np.float32))
        self._size = (w, h)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if self._size != (w, h):
            self.build(w, h)
        mx, my = self._maps
        return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


class GhostTrail:
    """Slow-motion ghost trail via frame blending."""

    def __init__(self, keep: float = 0.82):
        self.keep = keep
        self._acc: np.ndarray | None = None

    def reset(self) -> None:
        self._acc = None

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if self._acc is None or self._acc.shape != frame.shape:
            self._acc = frame.copy()
        else:
            self._acc = cv2.addWeighted(self._acc, self.keep, frame, 1.0 - self.keep, 0)
        # keep the live image slightly visible on top so the player stays readable
        return cv2.addWeighted(self._acc, 0.75, frame, 0.25, 0)


class NeonComic:
    """Posterised comic look with glowing neon outlines (colour cycles over time)."""

    def __init__(self):
        self.t = 0.0

    def __call__(self, frame: np.ndarray, dt: float = 1 / 30) -> np.ndarray:
        self.t += dt
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 50, 120)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
        poster = (frame // 64) * 64 + 32
        out = (poster * 0.55).astype(np.uint8)
        r, g, b = colorsys.hsv_to_rgb((self.t * 0.15) % 1.0, 1.0, 1.0)
        out[edges > 0] = (int(r * 255), int(g * 255), int(b * 255))
        return out


def pop_art(frame: np.ndarray) -> np.ndarray:
    """Four colour-shifted mini copies in a 2x2 grid."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    tiles = [small, small[..., [1, 2, 0]], small[..., [2, 0, 1]], 255 - small]
    out = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    if out.shape[:2] != (h, w):
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(out)


EFFECT_NAMES = ["SYMMETRY TWIN", "BUBBLE FISHEYE", "GHOST TRAIL", "NEON COMIC", "KALEIDOSCOPE", "POP ART"]


class FunMirror(BaseGame):
    key = "fun_mirror"
    title = "FUN MIRROR"
    subtitle = "Crazy mirror effects"
    color = gfx.PURPLE
    instructions = [
        "A magic mirror with crazy effects!",
        "Switch effects: LEFT/RIGHT on the gamepad",
        "or wave at the arrow buttons in the top corners.",
    ]
    has_score = False

    def __init__(self, app):
        super().__init__(app)
        self.effect = 0
        self.bulge = Bulge()
        self.ghost = GhostTrail()
        self.neon = NeonComic()
        self.switch_cooldown = 0.0
        self.banner = 0.0
        self.btn_prev = MotionButton((40, 40, 300, 240), "PREV", gfx.CYAN, dwell=0.6, threshold=0.12, icon="left")
        self.btn_next = MotionButton((self.W - 340, 40, 300, 240), "NEXT", gfx.PINK, dwell=0.6, threshold=0.12,
                                     icon="right")
        self._last_frame_t = 0.0

    def reset(self) -> None:
        self.ghost.reset()
        self.banner = 2.0
        self.btn_prev.reset()
        self.btn_next.reset()

    def apply_effect(self, frame: np.ndarray, index: int | None = None) -> np.ndarray:
        idx = self.effect if index is None else index
        if idx == 0:
            return symmetry(frame)
        if idx == 1:
            return self.bulge(frame)
        if idx == 2:
            return self.ghost(frame)
        if idx == 3:
            return self.neon(frame)
        if idx == 4:
            return kaleidoscope(frame)
        return pop_art(frame)

    def process_background(self, frame_rgb: np.ndarray) -> np.ndarray:
        if self.state not in ("play", "paused", "intro"):
            return frame_rgb
        return self.apply_effect(frame_rgb)

    def switch(self, step: int) -> None:
        self.effect = (self.effect + step) % len(EFFECT_NAMES)
        self.ghost.reset()
        self.banner = 1.6
        self.switch_cooldown = 1.0
        self.app.sound.play("pop")
        self.particles.burst(self.W / 2, self.H - 140, gfx.PINK if step > 0 else gfx.CYAN, 25, 700, 10, 0.6)

    def on_game_action(self, action: Action) -> bool:
        if action == Action.LEFT:
            self.switch(-1)
            return True
        if action in (Action.RIGHT, Action.CONFIRM):
            self.switch(1)
            return True
        return False

    def update_play(self, dt: float) -> None:
        self.banner = max(0.0, self.banner - dt)
        self.switch_cooldown = max(0.0, self.switch_cooldown - dt)
        tracker = self.app.tracker
        enabled = self.switch_cooldown <= 0
        self.btn_prev.enabled = self.btn_next.enabled = enabled
        if self.btn_prev.update(tracker, dt):
            self.switch(-1)
        elif self.btn_next.update(tracker, dt):
            self.switch(1)
        if self.app.debug:
            self.debug_zones.append((self.btn_prev.rect, tracker.get_zone_motion(self.btn_prev.rect)))
            self.debug_zones.append((self.btn_next.rect, tracker.get_zone_motion(self.btn_next.rect)))

    def draw_play(self, surface: pygame.Surface) -> None:
        if self.state != "play":
            return
        self.btn_prev.draw(surface)
        self.btn_next.draw(surface)
        name = EFFECT_NAMES[self.effect]
        size = 110 if self.banner > 0 else 64
        y = self.H - 90
        gfx.panel(surface, (self.W // 2 - 420, y - 60, 840, 120), (0, 0, 0, 140), 30)
        gfx.draw_text(surface, name, min(size, 90), (self.W // 2, y), gfx.lerp_color(gfx.WHITE, gfx.YELLOW, self.banner))
        dots_y = y + 75
        n = len(EFFECT_NAMES)
        for i in range(n):
            x = self.W // 2 + (i - (n - 1) / 2) * 36
            pygame.draw.circle(surface, gfx.YELLOW if i == self.effect else (120, 120, 120), (int(x), dots_y), 10)

    def draw_hud(self, surface: pygame.Surface) -> None:
        pass  # no score in free play

    @staticmethod
    def draw_icon(surface: pygame.Surface, center, size: int) -> None:
        cx, cy = center
        rect = pygame.Rect(0, 0, int(size * 0.62), int(size * 0.85))
        rect.center = center
        pygame.draw.ellipse(surface, (160, 200, 255), rect)
        pygame.draw.ellipse(surface, gfx.PURPLE, rect, 10)
        for i, col in enumerate((gfx.PINK, gfx.YELLOW, gfx.CYAN)):
            a = math.radians(200 + i * 25)
            pygame.draw.line(surface, col, (cx + math.cos(a) * size * 0.08, cy + math.sin(a) * size * 0.1),
                             (cx + math.cos(a) * size * 0.25, cy + math.sin(a) * size * 0.33), 6)
        pygame.draw.circle(surface, gfx.WHITE, (cx - size // 8, cy - size // 6), size // 14)
