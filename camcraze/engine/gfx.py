"""Drawing helpers for TV-friendly arcade graphics (outlined text, panels, particles)."""

from __future__ import annotations

import math
import random
from collections import OrderedDict
from dataclasses import dataclass

import pygame

# Bold, high-contrast palette
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
YELLOW = (255, 214, 10)
ORANGE = (255, 140, 0)
RED = (240, 40, 60)
GREEN = (40, 220, 90)
CYAN = (0, 210, 255)
BLUE = (40, 110, 255)
PINK = (255, 70, 170)
PURPLE = (150, 70, 255)
DARK = (12, 14, 30)


class _LRU(OrderedDict):
    def __init__(self, maxsize: int):
        super().__init__()
        self.maxsize = maxsize

    def get_or(self, key, factory):
        if key in self:
            self.move_to_end(key)
            return self[key]
        value = factory()
        self[key] = value
        if len(self) > self.maxsize:
            self.popitem(last=False)
        return value


_fonts: dict[tuple[int, bool], pygame.font.Font] = {}
_text_cache = _LRU(512)
_panel_cache = _LRU(128)


def clear_caches() -> None:
    """Drop cached fonts and surfaces (required after pygame.quit()/init())."""
    _fonts.clear()
    _text_cache.clear()
    _panel_cache.clear()


def font(size: int, bold: bool = True) -> pygame.font.Font:
    key = (size, bold)
    f = _fonts.get(key)
    if f is None:
        f = pygame.font.Font(None, size)  # bundled freesansbold – no external files
        f.set_bold(bold and size < 60)
        _fonts[key] = f
    return f


def render_text(text: str, size: int, color=WHITE, outline: int = 0, outline_color=BLACK) -> pygame.Surface:
    def make() -> pygame.Surface:
        f = font(size)
        base = f.render(text, True, color)
        if outline <= 0:
            return base
        edge = f.render(text, True, outline_color)
        w, h = base.get_width() + 2 * outline, base.get_height() + 2 * outline
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        steps = 12
        for i in range(steps):
            a = 2 * math.pi * i / steps
            surf.blit(edge, (outline + round(math.cos(a) * outline), outline + round(math.sin(a) * outline)))
        surf.blit(base, (outline, outline))
        return surf

    return _text_cache.get_or((text, size, tuple(color), outline, tuple(outline_color)), make)


def draw_text(surface: pygame.Surface, text: str, size: int, pos, color=WHITE, anchor: str = "center",
              outline: int | None = None, outline_color=BLACK) -> pygame.Rect:
    if outline is None:
        outline = max(2, size // 18)
    img = render_text(text, size, color, outline, outline_color)
    rect = img.get_rect(**{anchor: (int(pos[0]), int(pos[1]))})
    surface.blit(img, rect)
    return rect


def panel(surface: pygame.Surface, rect, color=(0, 0, 0, 150), radius: int = 24,
          border: int = 0, border_color=WHITE) -> None:
    rect = pygame.Rect(rect)

    def make() -> pygame.Surface:
        s = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(s, color, s.get_rect(), border_radius=radius)
        if border:
            pygame.draw.rect(s, border_color, s.get_rect(), border, border_radius=radius)
        return s

    surface.blit(_panel_cache.get_or((rect.size, tuple(color), radius, border, tuple(border_color)), make), rect)


def alpha_circle(surface: pygame.Surface, color, center, radius: int) -> None:
    """Semi-transparent circle that blends correctly in GPU and software mode."""
    radius = max(1, int(radius))
    s = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
    pygame.draw.circle(s, color, (radius, radius), radius)
    surface.blit(s, (int(center[0]) - radius, int(center[1]) - radius))


def screen_border(surface: pygame.Surface, color, thickness: int = 28) -> None:
    w, h = surface.get_size()
    pygame.draw.rect(surface, color, (0, 0, w, h), thickness)


def heart(surface: pygame.Surface, center, size: int, color=RED, outline=WHITE) -> None:
    cx, cy = center
    pts = []
    for i in range(40):
        t = 2 * math.pi * i / 40
        x = 16 * math.sin(t) ** 3
        y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
        pts.append((cx + x * size / 34, cy + y * size / 34))
    pygame.draw.polygon(surface, color, pts)
    pygame.draw.polygon(surface, outline, pts, max(2, size // 12))


def draw_lives(surface: pygame.Surface, lives: int, max_lives: int, topright, size: int = 56) -> None:
    x, y = topright
    for i in range(max_lives):
        col = RED if i < lives else (70, 70, 80)
        heart(surface, (x - i * (size + 14) - size // 2, y + size // 2), size, col)


def progress_ring(surface: pygame.Surface, center, radius: int, progress: float, color=YELLOW, width: int = 12) -> None:
    progress = max(0.0, min(1.0, progress))
    rect = pygame.Rect(0, 0, radius * 2, radius * 2)
    rect.center = (int(center[0]), int(center[1]))
    if progress >= 0.999:
        pygame.draw.circle(surface, color, rect.center, radius, width)
    elif progress > 0:
        start = math.pi / 2
        pygame.draw.arc(surface, color, rect, start, start + 2 * math.pi * progress, width)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(c1, c2, t: float):
    t = max(0.0, min(1.0, t))
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))


# --------------------------------------------------------------------------
# Particles
# --------------------------------------------------------------------------
@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    color: tuple
    size: float
    gravity: float = 900.0


class ParticleSystem:
    def __init__(self, max_particles: int = 700):
        self.particles: list[Particle] = []
        self.max_particles = max_particles

    def burst(self, x: float, y: float, color, count: int = 20, speed: float = 600.0,
              size: float = 10.0, life: float = 0.8, gravity: float = 900.0, spread: float = 2 * math.pi,
              direction: float = 0.0) -> None:
        for _ in range(count):
            if len(self.particles) >= self.max_particles:
                self.particles.pop(0)
            a = direction + random.uniform(-spread / 2, spread / 2)
            s = speed * random.uniform(0.3, 1.0)
            lf = life * random.uniform(0.6, 1.0)
            self.particles.append(Particle(x, y, math.cos(a) * s, math.sin(a) * s, lf, lf, color,
                                           size * random.uniform(0.5, 1.2), gravity))

    def update(self, dt: float) -> None:
        alive = []
        for p in self.particles:
            p.life -= dt
            if p.life <= 0:
                continue
            p.vy += p.gravity * dt
            p.vx *= 0.99
            p.x += p.vx * dt
            p.y += p.vy * dt
            alive.append(p)
        self.particles = alive

    def draw(self, surface: pygame.Surface) -> None:
        for p in self.particles:
            r = max(1, int(p.size * (p.life / p.max_life) ** 0.5))
            pygame.draw.circle(surface, p.color, (int(p.x), int(p.y)), r)

    def clear(self) -> None:
        self.particles.clear()


@dataclass
class FloatingText:
    text: str
    x: float
    y: float
    color: tuple
    size: int = 64
    life: float = 0.9
    max_life: float = 0.9


class FloatingTexts:
    def __init__(self):
        self.items: list[FloatingText] = []

    def add(self, text: str, x: float, y: float, color=YELLOW, size: int = 64, life: float = 0.9) -> None:
        self.items.append(FloatingText(text, x, y, color, size, life, life))

    def update(self, dt: float) -> None:
        for it in self.items:
            it.life -= dt
            it.y -= 120 * dt
        self.items = [it for it in self.items if it.life > 0]

    def draw(self, surface: pygame.Surface) -> None:
        for it in self.items:
            draw_text(surface, it.text, it.size, (it.x, it.y), it.color)

    def clear(self) -> None:
        self.items.clear()
