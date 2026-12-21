"""Super Keeper: balls fly out of the depth towards target zones – block them in time."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pygame

from ..engine import gfx
from .base import BaseGame

Z_FAR = 9.0  # perspective depth at spawn (1.0 = screen plane)
R_FAR, R_NEAR = 14.0, 120.0
WINDOW_START = 0.72  # fraction of flight time when blocking starts to count
LATE_GRACE = 0.18  # seconds after impact where a block still counts
PERFECT_FROM = 0.9
SAVE_THRESHOLD = 0.14


def projection(t: float, z_far: float = Z_FAR) -> float:
    """Perspective interpolation 0..1 for flight progress t (0 = far, 1 = impact).

    The ball moves linearly in depth, so on screen it grows slowly at first and
    then quickly – like a real shot coming at you.
    """
    t = max(0.0, min(1.0, t))
    z = z_far + (1.0 - z_far) * t
    inv_far = 1.0 / z_far
    return (1.0 / z - inv_far) / (1.0 - inv_far)


def flight_time(level: int) -> float:
    return max(0.95, 2.3 - 0.12 * level)


def make_zones(w: int, h: int) -> list[pygame.Rect]:
    """Eight fixed target zones around the screen edge (the centre is the player)."""
    zw, zh = int(w * 0.18), int(h * 0.27)
    mx, my = int(w * 0.03), int(h * 0.06)
    xs = (mx, (w - zw) // 2, w - zw - mx)
    ys = (my, (h - zh) // 2, h - zh - my)
    zones = [pygame.Rect(x, ys[0], zw, zh) for x in xs]  # top row
    zones += [pygame.Rect(xs[0], ys[1], zw, zh), pygame.Rect(xs[2], ys[1], zw, zh)]  # sides
    zones += [pygame.Rect(x, ys[2], zw, zh) for x in xs]  # bottom row
    return zones


@dataclass
class Shot:
    zone: int
    duration: float
    age: float = 0.0
    saved: bool = False
    done: bool = False
    # deflection animation after a save
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    r: float = 0.0
    spin: float = 0.0

    @property
    def t(self) -> float:
        return self.age / self.duration

    def in_window(self) -> bool:
        return self.t >= WINDOW_START and self.age <= self.duration + LATE_GRACE

    def missed(self) -> bool:
        return not self.saved and self.age > self.duration + LATE_GRACE


_BALL_CACHE: dict[int, pygame.Surface] = {}


def ball_surface(radius: int) -> pygame.Surface:
    radius = max(4, int(radius) // 4 * 4)
    surf = _BALL_CACHE.get(radius)
    if surf is None:
        size = radius * 2 + 4
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        c = (size // 2, size // 2)
        pygame.draw.circle(surf, (250, 250, 250), c, radius)
        pent = [(c[0] + math.cos(a) * radius * 0.33, c[1] + math.sin(a) * radius * 0.33)
                for a in [math.radians(-90 + 72 * i) for i in range(5)]]
        pygame.draw.polygon(surf, (25, 25, 30), pent)
        for i in range(5):
            a = math.radians(-90 + 72 * i)
            px, py = c[0] + math.cos(a) * radius * 0.85, c[1] + math.sin(a) * radius * 0.85
            pygame.draw.circle(surf, (25, 25, 30), (px, py), max(2, int(radius * 0.22)))
            pygame.draw.line(surf, (60, 60, 70), pent[i], (px, py), max(1, radius // 20))
        pygame.draw.circle(surf, (40, 40, 50), c, radius, max(2, radius // 18))
        _BALL_CACHE[radius] = surf
    return surf


class GoalKeeper(BaseGame):
    key = "goal_keeper"
    title = "SUPER KEEPER"
    subtitle = "Stop every shot!"
    color = gfx.ORANGE
    instructions = [
        "Balls fly towards the glowing target zones.",
        "Move inside the zone just before the ball arrives!",
        "Shots get faster and faster – 3 lives.",
    ]
    max_lives = 3

    def __init__(self, app):
        super().__init__(app)
        self.zones = make_zones(self.W, self.H)
        self.vanish = (self.W / 2, self.H * 0.42)
        self.rng = random.Random()
        self.shots: list[Shot] = []
        self.spawn_timer = 0.0
        self.saves = 0
        self.streak = 0
        self.level = 0

    def reset(self) -> None:
        self.shots.clear()
        self.spawn_timer = 0.8
        self.saves = 0
        self.streak = 0
        self.level = 0

    def max_concurrent(self) -> int:
        return 1 if self.level < 4 else (2 if self.level < 10 else 3)

    def spawn(self) -> Shot | None:
        busy = {s.zone for s in self.shots if not s.done and not s.saved}
        free = [i for i in range(len(self.zones)) if i not in busy]
        if not free:
            return None
        shot = Shot(self.rng.choice(free), flight_time(self.level) * self.rng.uniform(0.9, 1.1))
        self.shots.append(shot)
        self.app.sound.play("whoosh", 0.5)
        return shot

    def ball_state(self, shot: Shot) -> tuple[float, float, float]:
        s = projection(shot.t)
        tx, ty = self.zones[shot.zone].center
        vx, vy = self.vanish
        return vx + (tx - vx) * s, vy + (ty - vy) * s, R_FAR + (R_NEAR - R_FAR) * s

    # ------------------------------------------------------------ update
    def update_play(self, dt: float) -> None:
        active = [s for s in self.shots if not s.saved and not s.done]
        self.spawn_timer -= dt
        if self.spawn_timer <= 0 and len(active) < self.max_concurrent():
            if self.spawn():
                self.spawn_timer = max(0.45, 1.6 - 0.07 * self.level) * self.rng.uniform(0.8, 1.2)

        for shot in self.shots:
            shot.age += dt
            if shot.saved:
                shot.vy += 1800 * dt
                shot.x += shot.vx * dt
                shot.y += shot.vy * dt
                shot.r *= 1.0 + 0.4 * dt
                shot.spin += 720 * dt
                if shot.y > self.H + 200 or shot.x < -200 or shot.x > self.W + 200:
                    shot.done = True
                continue
            if shot.done:
                continue
            if shot.in_window() and self.zone_motion(self.zones[shot.zone]) >= SAVE_THRESHOLD:
                self.save(shot)
            elif shot.missed():
                self.goal(shot)
        self.shots = [s for s in self.shots if not s.done]

    def save(self, shot: Shot) -> None:
        x, y, r = self.ball_state(shot)
        shot.saved = True
        shot.x, shot.y, shot.r = x, y, r
        dx, dy = x - self.vanish[0], y - self.vanish[1]
        n = math.hypot(dx, dy) or 1.0
        shot.vx, shot.vy = dx / n * 900, dy / n * 600 - 700
        self.saves += 1
        self.streak += 1
        self.level = self.saves // 3
        perfect = PERFECT_FROM <= shot.t <= 1.0 + LATE_GRACE / shot.duration
        pts = 10 + (5 if perfect else 0) + min(20, 2 * (self.streak - 1))
        self.add_score(pts, x, y - r - 40, gfx.GREEN if perfect else gfx.YELLOW)
        if perfect:
            self.texts.add("PERFECT!", x, y + r + 40, gfx.CYAN, 64)
        self.particles.burst(x, y, gfx.WHITE, 22, 700, 10, 0.5)
        self.particles.burst(x, y, gfx.YELLOW, 12, 500, 8, 0.5)
        self.app.sound.play("thud")

    def goal(self, shot: Shot) -> None:
        shot.done = True
        zone = self.zones[shot.zone]
        self.streak = 0
        self.particles.burst(zone.centerx, zone.centery, gfx.RED, 30, 600, 12, 0.7)
        self.texts.add("GOAL!", zone.centerx, zone.centery, gfx.RED, 110, 1.0)
        self.app.sound.play("buzz")
        self.lose_life()

    # -------------------------------------------------------------- draw
    def draw_play(self, surface: pygame.Surface) -> None:
        targeted = {s.zone: s for s in self.shots if not s.saved and not s.done}
        for i, zone in enumerate(self.zones):
            shot = targeted.get(i)
            if shot is None:
                gfx.panel(surface, zone, (255, 255, 255, 25), 30, 4, (255, 255, 255))
                continue
            hot = shot.in_window()
            col = gfx.GREEN if hot else gfx.ORANGE
            gfx.panel(surface, zone, (*col, 70 if hot else 40), 30, 8, col)
            # shrinking timing ring: reaches the zone size at impact
            base = min(zone.w, zone.h) // 2 - 10
            ring = int(base * (1.0 + 0.9 * max(0.0, 1.0 - shot.t)))
            pygame.draw.circle(surface, col, zone.center, ring, 8)
            pygame.draw.circle(surface, gfx.WHITE, zone.center, base, 3)
        # balls, far ones first
        flying = sorted((s for s in self.shots if not s.saved and not s.done), key=lambda s: s.t)
        for s in [s for s in self.shots if s.saved] + flying:
            if s.saved:
                x, y, r = s.x, s.y, s.r
                angle = s.spin
            else:
                x, y, r = self.ball_state(s)
                angle = s.age * 400
                # shadow towards the zone gives a depth cue
                gfx.alpha_circle(surface, (0, 0, 0, 70), (x + r * 0.15, y + r * 0.25), int(r * 0.95))
            img = pygame.transform.rotate(ball_surface(int(r)), angle % 360)
            surface.blit(img, img.get_rect(center=(int(x), int(y))))

    def draw_hud(self, surface: pygame.Surface) -> None:
        super().draw_hud(surface)
        if self.streak >= 3:
            gfx.draw_text(surface, f"STREAK {self.streak}", 56, (self.W // 2, self.H - 60), gfx.CYAN)

    def draw_over_extra(self, surface: pygame.Surface) -> None:
        gfx.draw_text(surface, f"{self.saves} saves  ·  level {self.level + 1}", 52, (self.W // 2, 740), gfx.WHITE)

    @staticmethod
    def draw_icon(surface: pygame.Surface, center, size: int) -> None:
        cx, cy = center
        rect = pygame.Rect(0, 0, int(size * 0.95), int(size * 0.6))
        rect.center = (cx, cy + size // 10)
        pygame.draw.rect(surface, gfx.WHITE, rect, 8)
        for i in range(1, 5):
            x = rect.left + rect.w * i // 5
            pygame.draw.line(surface, (200, 200, 200), (x, rect.top), (x, rect.bottom), 2)
        for i in range(1, 3):
            y = rect.top + rect.h * i // 3
            pygame.draw.line(surface, (200, 200, 200), (rect.left, y), (rect.right, y), 2)
        img = ball_surface(int(size * 0.2))
        surface.blit(img, img.get_rect(center=(cx + size // 5, cy - size // 6)))
