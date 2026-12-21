"""Balloon Bounce: keep balloons in the air by moving."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import pygame

from ..engine import gfx
from .base import BaseGame
from .physics import Body, bounce_walls

GRAVITY = 260.0  # gentle – balloons float
DRAG = 0.9  # air drag (1/s)
MAX_FALL_SPEED = 520.0
HIT_THRESHOLD = 0.12
HIT_COOLDOWN = 0.35
BOOST_VY = -820.0
EXTRA_BALLOON_TIMES = (20.0, 45.0)
BALLOON_COLORS = [gfx.RED, gfx.CYAN, gfx.YELLOW, gfx.PINK, gfx.GREEN, gfx.PURPLE]


@dataclass
class Balloon:
    body: Body
    color: tuple
    cooldown: float = 0.0
    squash: float = 0.0
    wobble: float = field(default_factory=lambda: random.uniform(0, 6.28))

    def hitbox(self) -> pygame.Rect:
        r = self.body.radius
        # slightly larger than the balloon – forgives imprecise movements
        return pygame.Rect(int(self.body.x - r * 1.2), int(self.body.y - r * 1.3), int(r * 2.4), int(r * 2.6))


def step_balloon(b: Balloon, dt: float, width: float) -> None:
    """Balloon physics: gravity, drag, terminal fall speed, walls."""
    b.body.step(dt, GRAVITY, DRAG)
    if b.body.vy > MAX_FALL_SPEED:
        b.body.vy = MAX_FALL_SPEED
    b.body.angle = max(-25.0, min(25.0, b.body.vx * 0.04))
    bounce_walls(b.body, width, restitution=0.7, ceiling=True)
    b.cooldown = max(0.0, b.cooldown - dt)
    b.squash = max(0.0, b.squash - dt * 3)
    b.wobble += dt * 2.0


def hit_balloon(b: Balloon, motion: tuple[float, float], rng: random.Random | None = None) -> None:
    """Bumps the balloon upwards; the motion direction sets the sideways impulse."""
    rng = rng or random
    mx, my = motion
    b.body.vy = BOOST_VY * (1.0 + 0.25 * max(0.0, -my))
    b.body.vx = b.body.vx * 0.3 + mx * 420.0 + rng.uniform(-80, 80)
    b.cooldown = HIT_COOLDOWN
    b.squash = 1.0


def touches_floor(b: Balloon, floor_y: float) -> bool:
    return b.body.y + b.body.radius >= floor_y


class KeepyUppy(BaseGame):
    key = "keepy_uppy"
    title = "BALLOON BOUNCE"
    subtitle = "Keep the balloons up!"
    color = gfx.CYAN
    instructions = [
        "Bump the balloons with your hands, head or feet!",
        "No balloon may touch the floor.",
        "More balloons join after 20 and 45 seconds!",
    ]

    def __init__(self, app):
        super().__init__(app)
        self.balloons: list[Balloon] = []
        self.contacts = 0
        self.rng = random.Random()
        self._next_extra = 0

    def reset(self) -> None:
        self.balloons = [self._new_balloon(self.W / 2)]
        self.contacts = 0
        self._next_extra = 0

    def _new_balloon(self, x: float) -> Balloon:
        color = BALLOON_COLORS[len(self.balloons) % len(BALLOON_COLORS)]
        return Balloon(Body(x, self.H * 0.25, self.rng.uniform(-60, 60), 0.0, 95), color)

    def start_round(self) -> None:
        for b in self.balloons:
            b.body.vy = -200

    def update_play(self, dt: float) -> None:
        if self._next_extra < len(EXTRA_BALLOON_TIMES) and self.elapsed >= EXTRA_BALLOON_TIMES[self._next_extra]:
            self._next_extra += 1
            x = self.W * (0.25 if self._next_extra == 1 else 0.75)
            nb = self._new_balloon(x)
            nb.body.y = -nb.body.radius
            nb.body.vy = 100
            self.balloons.append(nb)
            self.texts.add("ANOTHER BALLOON!", self.W / 2, self.H * 0.3, gfx.PINK, 90, 1.5)
            self.app.sound.play("whoosh")

        tracker = self.app.tracker
        for b in self.balloons:
            step_balloon(b, dt, self.W)
            if b.cooldown <= 0 and b.body.y > 0:
                box = b.hitbox()
                if self.zone_motion(box) >= HIT_THRESHOLD:
                    hit_balloon(b, tracker.get_motion_vector(box), self.rng)
                    self.contacts += 1
                    self.particles.burst(b.body.x, b.body.y + b.body.radius, gfx.WHITE, 10, 300, 6, 0.4, 200)
                    self.app.sound.play("boing")
            if touches_floor(b, self.H):
                self.particles.burst(b.body.x, b.body.y, b.color, 50, 900, 14, 0.9)
                self.app.sound.play("pop")
                self.end_round("POP! BALLOON BURST")
                return
        self.score = int(self.elapsed * 10) + self.contacts * 5

    # -------------------------------------------------------------- draw
    @staticmethod
    def draw_balloon(surface: pygame.Surface, x: float, y: float, r: float, color, squash: float = 0.0,
                     angle: float = 0.0, wobble: float = 0.0) -> None:
        w = int(r * 2 * (1 + 0.15 * squash))
        h = int(r * 2.3 * (1 - 0.12 * squash))
        surf = pygame.Surface((w + 20, h + 60), pygame.SRCALPHA)
        cx = surf.get_width() // 2
        body = pygame.Rect(0, 0, w, h)
        body.midtop = (cx, 4)
        pygame.draw.ellipse(surf, color, body)
        dark = tuple(int(c * 0.6) for c in color)
        pygame.draw.ellipse(surf, dark, body, 5)
        hl = pygame.Rect(0, 0, w // 4, h // 3)
        hl.topleft = (body.left + w // 5, body.top + h // 8)
        pygame.draw.ellipse(surf, (255, 255, 255), hl)
        knot = [(cx, body.bottom - 4), (cx - 12, body.bottom + 14), (cx + 12, body.bottom + 14)]
        pygame.draw.polygon(surf, dark, knot)
        if angle:
            surf = pygame.transform.rotate(surf, -angle)
        rect = surf.get_rect(center=(int(x), int(y + 20)))
        # string
        pts = []
        sx, sy = x, y + h / 2 + 10
        for i in range(12):
            pts.append((sx + math.sin(wobble + i * 0.7) * 10, sy + i * 14))
        pygame.draw.lines(surface, (240, 240, 240), False, pts, 3)
        surface.blit(surf, rect)

    def draw_play(self, surface: pygame.Surface) -> None:
        for b in self.balloons:
            self.draw_balloon(surface, b.body.x, b.body.y, b.body.radius, b.color, b.squash, b.body.angle, b.wobble)
            # warning when a balloon falls low
            if b.body.y > self.H * 0.7 and b.body.vy > 0:
                gfx.draw_text(surface, "!", 120, (b.body.x, b.body.y - b.body.radius - 90), gfx.RED)
        # floor danger zone
        danger = pygame.Surface((self.W, 24), pygame.SRCALPHA)
        danger.fill((240, 40, 60, 140))
        surface.blit(danger, (0, self.H - 24))

    def draw_hud(self, surface: pygame.Surface) -> None:
        super().draw_hud(surface)
        gfx.draw_text(surface, f"{int(self.elapsed)} s", 80, (self.W // 2, 30), gfx.WHITE, anchor="midtop")
        gfx.draw_text(surface, f"BUMPS {self.contacts}", 56, (self.W - 40, 120), gfx.CYAN, anchor="topright")

    def draw_over_extra(self, surface: pygame.Surface) -> None:
        gfx.draw_text(surface, f"{self.elapsed:.1f} seconds  ·  {self.contacts} bumps", 52,
                      (self.W // 2, 740), gfx.WHITE)

    @staticmethod
    def draw_icon(surface: pygame.Surface, center, size: int) -> None:
        KeepyUppy.draw_balloon(surface, center[0] - size * 0.18, center[1] - size * 0.15, size * 0.28, gfx.RED)
        KeepyUppy.draw_balloon(surface, center[0] + size * 0.2, center[1] - size * 0.05, size * 0.24, gfx.CYAN)
