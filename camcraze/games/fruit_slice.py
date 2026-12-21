"""Fruit Frenzy: fruit flies up – slice it with motion, avoid the bombs."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import pygame

from ..engine import gfx
from .base import BaseGame
from .physics import Body, launch_velocity

GRAVITY = 1500.0
SLICE_THRESHOLD = 0.16
BOMB_THRESHOLD = 0.22
COMBO_WINDOW = 0.55
SLICEABLE_DELAY = 0.12


# --------------------------------------------------------------------------
# Vector graphics for the fruit (pre-rendered once)
# --------------------------------------------------------------------------
def _clip_circle(surf: pygame.Surface, center, radius: int) -> pygame.Surface:
    mask = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
    pygame.draw.circle(mask, (255, 255, 255, 255), center, radius)
    surf.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
    return surf


@dataclass
class FruitKind:
    name: str
    radius: int
    juice: tuple
    points: int = 10
    whole: pygame.Surface | None = None
    halves: tuple = ()
    _rot_cache: dict = field(default_factory=dict)

    def rotated(self, angle: float) -> pygame.Surface:
        bucket = int(angle // 10) % 36
        surf = self._rot_cache.get(bucket)
        if surf is None:
            surf = pygame.transform.rotate(self.whole, bucket * 10)
            self._rot_cache[bucket] = surf
        return surf


def _render_watermelon(r: int):
    size = r * 2 + 8
    c = (size // 2, size // 2)
    whole = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.circle(whole, (40, 150, 55), c, r)
    for i in range(-3, 4):
        w = int(r * 2 * (1 - abs(i) / 4.2))
        rect = pygame.Rect(0, 0, max(8, w), r * 2)
        rect.center = (c[0] + i * r // 3, c[1])
        pygame.draw.ellipse(whole, (20, 95, 35), rect, max(4, r // 9))
    _clip_circle(whole, c, r)
    pygame.draw.circle(whole, (15, 70, 25), c, r, 4)
    pygame.draw.circle(whole, (140, 230, 140), (c[0] - r // 3, c[1] - r // 3), r // 6)
    face = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.circle(face, (40, 150, 55), c, r)
    pygame.draw.circle(face, (235, 250, 210), c, r - 8)
    pygame.draw.circle(face, (235, 45, 70), c, r - 16)
    rng = random.Random(1)
    for _ in range(12):
        a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0.25, 0.7) * r
        pygame.draw.ellipse(face, (20, 20, 20), (c[0] + math.cos(a) * d - 4, c[1] + math.sin(a) * d - 6, 8, 12))
    return whole, face


def _render_orange(r: int):
    size = r * 2 + 8
    c = (size // 2, size // 2)
    whole = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.circle(whole, (255, 150, 20), c, r)
    rng = random.Random(2)
    for _ in range(40):
        a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0, 0.9) * r
        pygame.draw.circle(whole, (230, 120, 10), (c[0] + math.cos(a) * d, c[1] + math.sin(a) * d), 3)
    pygame.draw.circle(whole, (200, 100, 0), c, r, 4)
    pygame.draw.circle(whole, (255, 210, 140), (c[0] - r // 3, c[1] - r // 3), r // 5)
    pygame.draw.circle(whole, (60, 140, 40), (c[0], c[1] - r + 6), 6)
    face = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.circle(face, (255, 150, 20), c, r)
    pygame.draw.circle(face, (255, 240, 200), c, r - 6)
    pygame.draw.circle(face, (255, 175, 40), c, r - 12)
    for i in range(10):
        a = 2 * math.pi * i / 10
        pygame.draw.line(face, (255, 230, 170), c, (c[0] + math.cos(a) * (r - 12), c[1] + math.sin(a) * (r - 12)), 3)
    pygame.draw.circle(face, (255, 240, 200), c, r // 7)
    return whole, face


def _render_apple(r: int):
    size = r * 2 + 30
    c = (size // 2, size // 2 + 8)
    whole = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.circle(whole, (215, 25, 40), (c[0] - r // 4, c[1]), int(r * 0.85))
    pygame.draw.circle(whole, (215, 25, 40), (c[0] + r // 4, c[1]), int(r * 0.85))
    pygame.draw.circle(whole, (215, 25, 40), (c[0], c[1] + r // 6), int(r * 0.85))
    pygame.draw.circle(whole, (255, 140, 140), (c[0] - r // 3, c[1] - r // 3), r // 6)
    pygame.draw.line(whole, (100, 60, 20), (c[0], c[1] - r // 2), (c[0] + 6, c[1] - r - 8), 7)
    pygame.draw.ellipse(whole, (60, 180, 50), (c[0] + 6, c[1] - r - 10, r // 1.6, r // 3.2))
    face = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.circle(face, (215, 25, 40), c, r)
    pygame.draw.circle(face, (250, 240, 200), c, r - 7)
    pygame.draw.ellipse(face, (235, 215, 160), (c[0] - r // 4, c[1] - r // 3, r // 2, r // 1.5))
    for dx in (-8, 8):
        pygame.draw.ellipse(face, (70, 40, 20), (c[0] + dx - 4, c[1] - 6, 8, 14))
    return whole, face


def _render_kiwi(r: int):
    size = r * 2 + 8
    c = (size // 2, size // 2)
    whole = pygame.Surface((size, size), pygame.SRCALPHA)
    rect = pygame.Rect(0, 0, r * 2, int(r * 1.7))
    rect.center = c
    pygame.draw.ellipse(whole, (140, 95, 50), rect)
    rng = random.Random(3)
    for _ in range(70):
        a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0, 0.85)
        p = (c[0] + math.cos(a) * d * r, c[1] + math.sin(a) * d * r * 0.85)
        pygame.draw.circle(whole, (105, 70, 35), p, 2)
    pygame.draw.ellipse(whole, (90, 60, 30), rect, 4)
    face = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.circle(face, (140, 95, 50), c, r)
    pygame.draw.circle(face, (110, 200, 60), c, r - 6)
    pygame.draw.circle(face, (160, 225, 90), c, int(r * 0.7))
    pygame.draw.circle(face, (245, 250, 225), c, int(r * 0.32))
    for i in range(18):
        a = 2 * math.pi * i / 18
        p = (c[0] + math.cos(a) * r * 0.45, c[1] + math.sin(a) * r * 0.45)
        pygame.draw.circle(face, (20, 20, 10), p, 3)
    return whole, face


def _render_bomb(r: int) -> pygame.Surface:
    size = r * 2 + 40
    c = (size // 2, size // 2 + 12)
    s = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.rect(s, (90, 90, 100), (c[0] - 14, c[1] - r - 12, 28, 22), border_radius=4)
    pygame.draw.circle(s, (25, 25, 30), c, r)
    pygame.draw.circle(s, (240, 40, 60), c, r, 5)
    pygame.draw.circle(s, (120, 120, 140), (c[0] - r // 3, c[1] - r // 3), r // 5)
    pygame.draw.line(s, (200, 170, 120), (c[0], c[1] - r - 12), (c[0] + 14, c[1] - r - 30), 5)
    # warning symbol (X)
    d = r // 3
    pygame.draw.line(s, (240, 40, 60), (c[0] - d, c[1] - d + 6), (c[0] + d, c[1] + d + 6), 9)
    pygame.draw.line(s, (240, 40, 60), (c[0] + d, c[1] - d + 6), (c[0] - d, c[1] + d + 6), 9)
    return s


def _split(face: pygame.Surface) -> tuple[pygame.Surface, pygame.Surface]:
    w, h = face.get_size()
    left = pygame.Surface((w, h), pygame.SRCALPHA)
    right = pygame.Surface((w, h), pygame.SRCALPHA)
    left.blit(face, (0, 0), (0, 0, w // 2, h))
    right.blit(face, (w // 2, 0), (w // 2, 0, w - w // 2, h))
    return left, right


_KINDS: list[FruitKind] | None = None
_BOMB: pygame.Surface | None = None


def fruit_kinds() -> list[FruitKind]:
    global _KINDS, _BOMB
    if _KINDS is None:
        defs = [
            ("Watermelon", 92, (235, 45, 70), 15, _render_watermelon),
            ("Orange", 64, (255, 160, 30), 10, _render_orange),
            ("Apple", 62, (250, 235, 190), 10, _render_apple),
            ("Kiwi", 56, (130, 210, 60), 12, _render_kiwi),
        ]
        _KINDS = []
        for name, r, juice, pts, fn in defs:
            whole, face = fn(r)
            _KINDS.append(FruitKind(name, r, juice, pts, whole, _split(face)))
        _BOMB = _render_bomb(62)
    return _KINDS


# --------------------------------------------------------------------------
# Game objects
# --------------------------------------------------------------------------
@dataclass
class Flyer:
    body: Body
    kind: FruitKind | None  # None = bomb
    age: float = 0.0

    @property
    def is_bomb(self) -> bool:
        return self.kind is None

    def hitbox(self) -> pygame.Rect:
        r = int(self.body.radius * 0.85)
        return pygame.Rect(int(self.body.x) - r, int(self.body.y) - r, 2 * r, 2 * r)


@dataclass
class Half:
    body: Body
    surf: pygame.Surface
    life: float = 2.0


@dataclass
class Slash:
    x: float
    y: float
    angle: float
    length: float
    life: float = 0.25


def combo_multiplier(combo: int) -> int:
    """1-2 hits: x1, 3-4: x2, 5-6: x3 … capped at x5."""
    return max(1, min(5, 1 + (combo - 1) // 2))


class FruitSlice(BaseGame):
    key = "fruit_slice"
    title = "FRUIT FRENZY"
    subtitle = "Slice the fruit!"
    color = gfx.GREEN
    instructions = [
        "Swipe through the fruit with quick movements!",
        "Several hits in a row = COMBO bonus",
        "Keep away from the BOMBS! (3 lives, 60 seconds)",
    ]
    max_lives = 3
    round_time = 60.0

    def __init__(self, app):
        super().__init__(app)
        self.kinds = fruit_kinds()
        self.rng = random.Random()
        self.flyers: list[Flyer] = []
        self.halves: list[Half] = []
        self.slashes: list[Slash] = []
        self.spawn_timer = 0.0
        self.combo = 0
        self.last_slice = -10.0
        self.sliced = 0
        self.best_combo = 0

    def reset(self) -> None:
        self.flyers.clear()
        self.halves.clear()
        self.slashes.clear()
        self.spawn_timer = 0.5
        self.combo = 0
        self.last_slice = -10.0
        self.sliced = 0
        self.best_combo = 0

    # ---------------------------------------------------------- spawning
    def difficulty(self) -> float:
        return min(1.0, self.elapsed / self.round_time) if self.round_time else 0.5

    def spawn_wave(self) -> None:
        d = self.difficulty()
        count = self.rng.randint(1, 2 + int(d * 3))
        bomb_chance = 0.08 + 0.17 * d
        for _ in range(count):
            self.spawn_one(self.rng.random() < bomb_chance)

    def spawn_one(self, bomb: bool = False) -> Flyer:
        W, H = self.W, self.H
        kind = None if bomb else self.rng.choice(self.kinds)
        r = 62 if bomb else kind.radius
        x0 = self.rng.uniform(0.15 * W, 0.85 * W)
        y0 = H + r + 10
        apex = self.rng.uniform(0.1 * H, 0.45 * H)
        target = self.rng.uniform(0.2 * W, 0.8 * W)
        vx, vy = launch_velocity(x0, y0, apex, target, GRAVITY)
        f = Flyer(Body(x0, y0, vx, vy, r, self.rng.uniform(0, 360), self.rng.uniform(-200, 200)), kind)
        self.flyers.append(f)
        return f

    # ------------------------------------------------------------ update
    def update_play(self, dt: float) -> None:
        d = self.difficulty()
        self.spawn_timer -= dt
        if self.spawn_timer <= 0:
            self.spawn_wave()
            self.spawn_timer = self.rng.uniform(1.3, 1.8) - 0.7 * d

        tracker = self.app.tracker
        alive: list[Flyer] = []
        for f in self.flyers:
            f.age += dt
            f.body.step(dt, GRAVITY)
            if f.body.y - f.body.radius > self.H + 60 and f.body.vy > 0:
                continue  # fell out at the bottom – no penalty
            if f.age > SLICEABLE_DELAY and f.body.y + f.body.radius * 0.5 < self.H:
                m = self.zone_motion(f.hitbox())
                if f.is_bomb and m >= BOMB_THRESHOLD:
                    self.explode(f)
                    continue
                if not f.is_bomb and m >= SLICE_THRESHOLD:
                    self.slice(f, tracker.get_motion_vector(f.hitbox()))
                    continue
            alive.append(f)
        self.flyers = alive

        for h in self.halves:
            h.life -= dt
            h.body.step(dt, GRAVITY)
        self.halves = [h for h in self.halves if h.life > 0 and h.body.y < self.H + 200]
        for s in self.slashes:
            s.life -= dt
        self.slashes = [s for s in self.slashes if s.life > 0]
        if self.elapsed - self.last_slice > COMBO_WINDOW:
            self.combo = 0

    def slice(self, f: Flyer, motion: tuple[float, float]) -> None:
        kind = f.kind
        assert kind is not None
        mx, my = motion
        if abs(mx) + abs(my) < 0.05:
            mx, my = self.rng.choice([(1, 0), (0, 1), (0.7, 0.7), (-0.7, 0.7)])
        cut_angle = math.degrees(math.atan2(my, mx))
        if self.elapsed - self.last_slice <= COMBO_WINDOW:
            self.combo += 1
        else:
            self.combo = 1
        self.last_slice = self.elapsed
        self.best_combo = max(self.best_combo, self.combo)
        mult = combo_multiplier(self.combo)
        pts = kind.points * mult
        self.add_score(pts, f.body.x, f.body.y - f.body.radius, gfx.YELLOW if mult == 1 else gfx.ORANGE)
        if self.combo >= 3:
            self.texts.add(f"COMBO x{mult}!", f.body.x, f.body.y - f.body.radius - 80, gfx.PINK, 72, 1.0)
        self.sliced += 1
        # halves fly apart perpendicular to the cut direction
        nx, ny = -math.sin(math.radians(cut_angle)), math.cos(math.radians(cut_angle))
        rot = -cut_angle + 90
        for sign, surf in ((-1, kind.halves[0]), (1, kind.halves[1])):
            b = Body(f.body.x, f.body.y, f.body.vx * 0.5 + sign * nx * 260, min(f.body.vy, 0) * 0.3 + sign * ny * 260,
                     f.body.radius, rot, sign * self.rng.uniform(120, 260))
            self.halves.append(Half(b, surf))
        self.particles.burst(f.body.x, f.body.y, kind.juice, 26, 700, 11, 0.7)
        self.slashes.append(Slash(f.body.x, f.body.y, cut_angle, f.body.radius * 3.0))
        self.app.sound.play("slice")

    def explode(self, f: Flyer) -> None:
        self.particles.burst(f.body.x, f.body.y, gfx.ORANGE, 40, 1000, 16, 0.8, gravity=300)
        self.particles.burst(f.body.x, f.body.y, (60, 60, 60), 25, 500, 22, 1.0, gravity=-100)
        self.app.sound.play("alarm")
        self.combo = 0
        self.lose_life(f.body.x, f.body.y)

    # -------------------------------------------------------------- draw
    def draw_play(self, surface: pygame.Surface) -> None:
        for h in self.halves:
            img = pygame.transform.rotate(h.surf, h.body.angle)
            surface.blit(img, img.get_rect(center=(int(h.body.x), int(h.body.y))))
        t = self.elapsed
        for f in self.flyers:
            if f.is_bomb:
                img = pygame.transform.rotate(_BOMB, (f.body.angle * 0.3) % 360)
                rect = img.get_rect(center=(int(f.body.x), int(f.body.y)))
                surface.blit(img, rect)
                spark = 10 + 6 * math.sin(t * 30)
                tip = (int(f.body.x + 14), int(f.body.y - f.body.radius - 18))
                pygame.draw.circle(surface, gfx.YELLOW, tip, int(spark))
                pygame.draw.circle(surface, gfx.WHITE, tip, int(spark * 0.5))
            else:
                img = f.kind.rotated(f.body.angle)
                surface.blit(img, img.get_rect(center=(int(f.body.x), int(f.body.y))))
        for s in self.slashes:
            a = math.radians(s.angle)
            dx, dy = math.cos(a) * s.length / 2, math.sin(a) * s.length / 2
            w = max(2, int(18 * s.life / 0.25))
            p1, p2 = (s.x - dx, s.y - dy), (s.x + dx, s.y + dy)
            pygame.draw.line(surface, gfx.WHITE, p1, p2, w)
            pygame.draw.line(surface, gfx.CYAN, p1, p2, max(1, w // 3))

    def draw_hud(self, surface: pygame.Surface) -> None:
        super().draw_hud(surface)
        if self.combo >= 2:
            gfx.draw_text(surface, f"COMBO {self.combo}", 56, (self.W // 2, 150), gfx.PINK)

    def draw_over_extra(self, surface: pygame.Surface) -> None:
        gfx.draw_text(surface, f"{self.sliced} fruit  ·  best combo {self.best_combo}", 52,
                      (self.W // 2, 740), gfx.WHITE)

    @staticmethod
    def draw_icon(surface: pygame.Surface, center, size: int) -> None:
        kinds = fruit_kinds()
        img = pygame.transform.smoothscale(kinds[0].halves[0], (size, size))
        img2 = pygame.transform.smoothscale(kinds[0].halves[1], (size, size))
        surface.blit(pygame.transform.rotate(img, 20), img.get_rect(center=(center[0] - 18, center[1] - 6)))
        surface.blit(pygame.transform.rotate(img2, -20), img2.get_rect(center=(center[0] + 18, center[1] + 6)))
        pygame.draw.line(surface, gfx.WHITE, (center[0] - size // 2, center[1] + size // 2),
                         (center[0] + size // 2, center[1] - size // 2), 8)
