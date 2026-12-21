"""Star Catcher: catch the falling stars, stay away from the thunderclouds."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pygame

from ..engine import gfx
from .base import BaseGame

CATCH_THRESHOLD = 0.14
CATCH_FROM = 0.22  # items can be caught below this fraction of the screen height
SIZES = {"star": 70, "gold": 55, "cloud": 90}
POINTS = {"star": 50, "gold": 150}


@dataclass
class Faller:
    kind: str  # "star" | "gold" | "cloud"
    x: float
    y: float
    vy: float
    phase: float
    sway: float
    spin: float = 0.0

    @property
    def size(self) -> int:
        return SIZES[self.kind]

    def hitbox(self) -> pygame.Rect:
        r = int(self.size * 1.2)
        return pygame.Rect(int(self.x) - r, int(self.y) - r, 2 * r, 2 * r)


def fall_speed(elapsed: float) -> float:
    """Base fall speed in px/s: 230 at the start, 560 after about 80 s."""
    return min(560.0, 230.0 + elapsed * 4.0)


def spawn_interval(elapsed: float) -> float:
    return max(0.42, 1.2 - elapsed * 0.01)


def star_points(kind: str, streak: int) -> int:
    return POINTS.get(kind, 0) + 10 * min(streak, 10)


def star_polygon(x: float, y: float, r: float, rot: float = 0.0, points: int = 5) -> list[tuple[float, float]]:
    pts = []
    for i in range(points * 2):
        a = rot - math.pi / 2 + i * math.pi / points
        rr = r if i % 2 == 0 else r * 0.45
        pts.append((x + math.cos(a) * rr, y + math.sin(a) * rr))
    return pts


class StarCatcher(BaseGame):
    key = "star_catcher"
    title = "STAR CATCHER"
    subtitle = "Catch the falling stars!"
    color = gfx.YELLOW
    instructions = [
        "Grab the falling stars with your hands!",
        "A star that hits the ground costs a life.",
        "Stay away from the thunderclouds!",
    ]
    max_lives = 3

    def __init__(self, app):
        super().__init__(app)
        self.rng = random.Random()
        self.items: list[Faller] = []
        self.spawn_timer = 0.0
        self.streak = 0
        self.caught = 0

    def reset(self) -> None:
        self.items = []
        self.spawn_timer = 0.5
        self.streak = 0
        self.caught = 0

    def spawn(self, kind: str | None = None) -> Faller:
        if kind is None:
            roll = self.rng.random()
            cloud = min(0.28, 0.08 + self.elapsed * 0.003)
            kind = "cloud" if roll < cloud else "gold" if roll < cloud + 0.12 else "star"
        speed = fall_speed(self.elapsed) * (1.35 if kind == "gold" else 1.0) * self.rng.uniform(0.85, 1.15)
        item = Faller(kind, self.rng.uniform(self.W * 0.08, self.W * 0.92), -SIZES[kind], speed,
                      self.rng.uniform(0, 6.28), self.rng.uniform(0, 70))
        self.items.append(item)
        return item

    def update_play(self, dt: float) -> None:
        self.spawn_timer -= dt
        if self.spawn_timer <= 0:
            self.spawn()
            self.spawn_timer = spawn_interval(self.elapsed)
        for item in list(self.items):
            item.y += item.vy * dt
            item.phase += dt * 2.2
            item.x += math.cos(item.phase) * item.sway * dt
            item.spin += dt * (3.0 if item.kind == "gold" else 1.2)
            if item.y > self.H * CATCH_FROM and self.zone_motion(item.hitbox()) >= CATCH_THRESHOLD:
                self.items.remove(item)
                if item.kind == "cloud":
                    self.streak = 0
                    self.particles.burst(item.x, item.y, (200, 200, 220), 30, 700, 14, 0.6)
                    self.app.sound.play("buzz")
                    self.lose_life(item.x, item.y)
                    if self.state != "play":
                        return
                else:
                    self.streak += 1
                    self.caught += 1
                    color = gfx.ORANGE if item.kind == "gold" else gfx.YELLOW
                    self.add_score(star_points(item.kind, self.streak), item.x, item.y - item.size, color)
                    self.particles.burst(item.x, item.y, color, 26, 650, 9, 0.6, 200)
                    self.app.sound.play("pop")
                continue
            if item.y - item.size > self.H:
                self.items.remove(item)
                if item.kind == "star":
                    self.streak = 0
                    self.app.sound.play("thud")
                    self.lose_life(item.x, self.H - 80)
                    if self.state != "play":
                        return

    # --------------------------------------------------------------- draw
    @staticmethod
    def draw_star(surface: pygame.Surface, x: float, y: float, r: float, color, rot: float = 0.0) -> None:
        gfx.alpha_circle(surface, (*color, 40), (x, y), int(r * 1.12))
        pts = star_polygon(x, y, r, rot)
        pygame.draw.polygon(surface, color, pts)
        pygame.draw.polygon(surface, gfx.WHITE, pts, max(2, int(r // 12)))
        pygame.draw.circle(surface, gfx.DARK, (int(x - r * 0.16), int(y - r * 0.05)), max(2, int(r * 0.07)))
        pygame.draw.circle(surface, gfx.DARK, (int(x + r * 0.16), int(y - r * 0.05)), max(2, int(r * 0.07)))

    @staticmethod
    def draw_cloud(surface: pygame.Surface, x: float, y: float, r: float, t: float = 0.0) -> None:
        bolt = [(x - r * 0.1, y + r * 0.3), (x + r * 0.25, y + r * 0.3), (x, y + r * 0.75),
                (x + r * 0.3, y + r * 0.75), (x - r * 0.25, y + r * 1.35), (x - r * 0.05, y + r * 0.85),
                (x - r * 0.3, y + r * 0.85)]
        if int(t * 4) % 2 == 0:
            pygame.draw.polygon(surface, gfx.YELLOW, bolt)
        for dx, dy, rr in ((-0.5, 0.1, 0.5), (0.45, 0.12, 0.48), (0.0, -0.2, 0.62), (0.0, 0.2, 0.5)):
            pygame.draw.circle(surface, (90, 90, 110), (int(x + dx * r), int(y + dy * r)), int(rr * r))
        for dx, dy, rr in ((-0.5, 0.05, 0.42), (0.45, 0.07, 0.4), (0.0, -0.25, 0.54)):
            pygame.draw.circle(surface, (130, 130, 150), (int(x + dx * r), int(y + dy * r)), int(rr * r))
        pygame.draw.line(surface, gfx.DARK, (x - r * 0.3, y - r * 0.15), (x - r * 0.1, y - r * 0.05), 5)
        pygame.draw.line(surface, gfx.DARK, (x + r * 0.3, y - r * 0.15), (x + r * 0.1, y - r * 0.05), 5)

    def draw_play(self, surface: pygame.Surface) -> None:
        for item in self.items:
            if item.kind == "cloud":
                self.draw_cloud(surface, item.x, item.y, item.size, self.elapsed)
            else:
                color = gfx.ORANGE if item.kind == "gold" else gfx.YELLOW
                self.draw_star(surface, item.x, item.y, item.size, color, item.spin * 0.3)

    def draw_hud(self, surface: pygame.Surface) -> None:
        super().draw_hud(surface)
        if self.streak >= 3:
            gfx.draw_text(surface, f"STREAK {self.streak}", 56, (self.W - 40, 120), gfx.YELLOW, anchor="topright")
        gfx.draw_text(surface, f"{int(self.elapsed)} s", 80, (self.W // 2, 30), gfx.WHITE, anchor="midtop")

    def draw_over_extra(self, surface: pygame.Surface) -> None:
        gfx.draw_text(surface, f"{self.caught} stars caught  ·  {self.elapsed:.0f} seconds", 52,
                      (self.W // 2, 740), gfx.WHITE)

    @staticmethod
    def draw_icon(surface: pygame.Surface, center, size: int) -> None:
        cx, cy = center
        StarCatcher.draw_star(surface, cx - size * 0.12, cy + size * 0.05, size * 0.3, gfx.YELLOW, 0.2)
        StarCatcher.draw_star(surface, cx + size * 0.28, cy - size * 0.28, size * 0.15, gfx.ORANGE, -0.3)
