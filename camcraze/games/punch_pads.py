"""Punch Pads: hit the pads before they vanish – but never touch a spike mine."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pygame

from ..engine import gfx
from .base import BaseGame

HIT_THRESHOLD = 0.14
ARM_TIME = 0.3  # a new pad ignores motion this long – no hits by chance on spawn
PAD_RADIUS = {"pad": 95, "gold": 70, "mine": 85}
PAD_POINTS = {"pad": 100, "gold": 250}


@dataclass
class Pad:
    kind: str  # "pad" | "gold" | "mine"
    x: float
    y: float
    life: float
    age: float = 0.0

    @property
    def radius(self) -> int:
        return PAD_RADIUS[self.kind]

    @property
    def remaining(self) -> float:
        return max(0.0, 1.0 - self.age / self.life)

    def hitbox(self) -> pygame.Rect:
        r = int(self.radius * 1.15)
        return pygame.Rect(int(self.x) - r, int(self.y) - r, 2 * r, 2 * r)


def spawn_interval(elapsed: float) -> float:
    """Seconds between new pads: 1.1 s at the start, 0.5 s after 50 s."""
    return max(0.5, 1.1 - elapsed * 0.012)


def pad_life(kind: str, elapsed: float) -> float:
    base = {"pad": 2.4, "gold": 1.3, "mine": 2.8}[kind]
    return base * max(0.6, 1.0 - elapsed * 0.006)


def combo_multiplier(combo: int) -> int:
    return 1 + min(combo // 5, 3)


def pad_points(kind: str, combo: int) -> int:
    return PAD_POINTS.get(kind, 0) * combo_multiplier(combo)


class PunchPads(BaseGame):
    key = "punch_pads"
    title = "PUNCH PADS"
    subtitle = "Hit fast, dodge spikes!"
    color = gfx.ORANGE
    instructions = [
        "Punch the glowing pads before they disappear!",
        "Small gold pads give extra points.",
        "Never touch the red spike mines!",
    ]
    max_lives = 3
    round_time = 60.0

    def __init__(self, app):
        super().__init__(app)
        self.rng = random.Random()
        self.pads: list[Pad] = []
        self.spawn_timer = 0.0
        self.combo = 0
        self.hits = 0
        self.misses = 0

    def reset(self) -> None:
        self.pads = []
        self.spawn_timer = 0.6
        self.combo = 0
        self.hits = 0
        self.misses = 0

    # -------------------------------------------------------------- logic
    def _free_spot(self, radius: int) -> tuple[float, float]:
        # playfield below the two-hand gesture zones and above the floor
        for _ in range(20):
            x = self.rng.uniform(self.W * 0.1, self.W * 0.9)
            y = self.rng.uniform(self.H * 0.3, self.H * 0.82)
            if all(math.hypot(x - p.x, y - p.y) > radius + p.radius + 40 for p in self.pads):
                return x, y
        return x, y

    def spawn(self, kind: str | None = None) -> Pad:
        if kind is None:
            roll = self.rng.random()
            mine_chance = min(0.3, 0.1 + self.elapsed * 0.004)
            kind = "mine" if roll < mine_chance else "gold" if roll < mine_chance + 0.15 else "pad"
        x, y = self._free_spot(PAD_RADIUS[kind])
        pad = Pad(kind, x, y, pad_life(kind, self.elapsed))
        self.pads.append(pad)
        return pad

    def update_play(self, dt: float) -> None:
        self.spawn_timer -= dt
        if self.spawn_timer <= 0 and len(self.pads) < 6:
            self.spawn()
            self.spawn_timer = spawn_interval(self.elapsed)
        for pad in list(self.pads):
            pad.age += dt
            if pad.age >= ARM_TIME and self.zone_motion(pad.hitbox()) >= HIT_THRESHOLD:
                self.pads.remove(pad)
                if pad.kind == "mine":
                    self.combo = 0
                    self.particles.burst(pad.x, pad.y, gfx.RED, 40, 900, 12, 0.7)
                    self.app.sound.play("buzz")
                    self.lose_life(pad.x, pad.y)
                    if self.state != "play":
                        return
                else:
                    self.combo += 1
                    self.hits += 1
                    points = pad_points(pad.kind, self.combo)
                    color = gfx.YELLOW if pad.kind == "gold" else gfx.CYAN
                    self.add_score(points, pad.x, pad.y - pad.radius, color)
                    self.particles.burst(pad.x, pad.y, color, 30, 800, 10, 0.6, 300)
                    self.app.sound.play("thud" if pad.kind == "pad" else "pop")
                continue
            if pad.age >= pad.life:
                self.pads.remove(pad)
                if pad.kind != "mine":
                    self.misses += 1
                    if self.combo >= 5:
                        self.texts.add("COMBO LOST", pad.x, pad.y, gfx.ORANGE, 60)
                    self.combo = 0

    # --------------------------------------------------------------- draw
    @staticmethod
    def draw_pad(surface: pygame.Surface, x: float, y: float, r: int, kind: str, remaining: float = 1.0,
                 t: float = 0.0) -> None:
        if kind == "mine":
            spikes, pts = 12, []
            spin = t * 1.5
            for i in range(spikes * 2):
                a = spin + i * math.pi / spikes
                rr = r if i % 2 == 0 else r * 0.62
                pts.append((x + math.cos(a) * rr, y + math.sin(a) * rr))
            pygame.draw.polygon(surface, gfx.RED, pts)
            pygame.draw.polygon(surface, (90, 0, 10), pts, 5)
            pygame.draw.circle(surface, (40, 0, 5), (int(x), int(y)), int(r * 0.42))
            pygame.draw.circle(surface, gfx.WHITE, (int(x - r * 0.12), int(y - r * 0.12)), max(3, r // 9))
            return
        main = gfx.YELLOW if kind == "gold" else gfx.CYAN
        gfx.alpha_circle(surface, (*main, 90), (x, y), int(r * 1.15))
        pygame.draw.circle(surface, main, (int(x), int(y)), r)
        pygame.draw.circle(surface, gfx.WHITE, (int(x), int(y)), int(r * 0.66))
        pygame.draw.circle(surface, main, (int(x), int(y)), int(r * 0.36))
        pygame.draw.circle(surface, gfx.DARK, (int(x), int(y)), r, 5)
        gfx.progress_ring(surface, (x, y), int(r * 1.25), remaining, gfx.WHITE if remaining > 0.3 else gfx.RED, 8)

    def draw_play(self, surface: pygame.Surface) -> None:
        for pad in self.pads:
            pop_in = min(1.0, pad.age / 0.15)
            self.draw_pad(surface, pad.x, pad.y, max(4, int(pad.radius * pop_in)), pad.kind, pad.remaining,
                          self.elapsed)

    def draw_hud(self, surface: pygame.Surface) -> None:
        super().draw_hud(surface)
        if self.combo >= 2:
            mult = combo_multiplier(self.combo)
            gfx.draw_text(surface, f"COMBO {self.combo}" + (f"  x{mult}" if mult > 1 else ""), 56,
                          (self.W - 40, 120), gfx.ORANGE, anchor="topright")

    def draw_over_extra(self, surface: pygame.Surface) -> None:
        gfx.draw_text(surface, f"{self.hits} hits  ·  {self.misses} missed", 52, (self.W // 2, 740), gfx.WHITE)

    @staticmethod
    def draw_icon(surface: pygame.Surface, center, size: int) -> None:
        cx, cy = center
        PunchPads.draw_pad(surface, cx - size * 0.12, cy - size * 0.08, int(size * 0.3), "pad")
        PunchPads.draw_pad(surface, cx + size * 0.28, cy + size * 0.25, int(size * 0.17), "mine")
