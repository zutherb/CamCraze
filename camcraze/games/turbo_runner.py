"""Turbo Runner: run on the spot to make the runner sprint, jump over hurdles."""

from __future__ import annotations

import math
import random

import pygame

from ..engine import gfx
from .base import BaseGame

IDLE_MOTION = 0.012  # global motion below this = standing
FULL_MOTION = 0.11  # global motion at full sprint
MAX_SPEED = 12.0  # m/s
ACCEL = 2.5  # how fast the speed follows the target (1/s)
SMOOTH = 6.0  # motion smoothing (1/s)
PX_PER_M = 90.0
JUMP_TIME = 0.75  # seconds in the air
JUMP_HEIGHT = 1.0  # relative: > HURDLE_HEIGHT clears a hurdle
HURDLE_HEIGHT = 0.45
JUMP_MOTION = 0.12  # motion in the upper-body zone ...
JUMP_UP = -0.35  # ... moving upwards
STUMBLE_TIME = 0.9


def target_speed(motion: float) -> float:
    """Running speed for a smoothed global motion value."""
    t = (motion - IDLE_MOTION) / (FULL_MOTION - IDLE_MOTION)
    return MAX_SPEED * max(0.0, min(1.0, t))


def jump_height(t_air: float) -> float:
    """Height (relative) after t_air seconds of a jump; 0 on the ground."""
    if t_air <= 0 or t_air >= JUMP_TIME:
        return 0.0
    return JUMP_HEIGHT * math.sin(math.pi * t_air / JUMP_TIME)


def is_jump(zone_motion: float, vector: tuple[float, float]) -> bool:
    return zone_motion >= JUMP_MOTION and vector[1] <= JUMP_UP


class TurboRunner(BaseGame):
    key = "turbo_runner"
    title = "TURBO RUNNER"
    subtitle = "Run on the spot!"
    color = gfx.GREEN
    instructions = [
        "Run on the spot – the faster you move, the faster you sprint!",
        "Jump with your arms up to clear the hurdles.",
        "How far can you get in 60 seconds?",
    ]
    round_time = 60.0
    back_gesture_play_factor = 1.5  # arms swing a lot while running

    def __init__(self, app):
        super().__init__(app)
        self.rng = random.Random()
        self.reset()

    def reset(self) -> None:
        self.motion = 0.0
        self.speed = 0.0
        self.distance = 0.0
        self.air_time = 0.0  # > 0 while jumping
        self.jump_cooldown = 0.0
        self.stumble = 0.0
        self.hurdles: list[float] = [40.0]  # positions in metres
        self.cleared = 0
        self.knocked = 0
        self.leg_phase = 0.0

    @property
    def runner_x(self) -> float:
        return self.W * 0.28

    @property
    def ground_y(self) -> float:
        return self.H * 0.84

    def jump_zone(self) -> pygame.Rect:
        return pygame.Rect(int(self.W * 0.25), int(self.H * 0.08), int(self.W * 0.5), int(self.H * 0.4))

    def height(self) -> float:
        return jump_height(self.air_time)

    # -------------------------------------------------------------- logic
    def update_play(self, dt: float) -> None:
        tracker = self.app.tracker
        raw = tracker.get_global_motion()
        self.motion += (raw - self.motion) * min(1.0, SMOOTH * dt)
        target = target_speed(self.motion) * (0.3 if self.stumble > 0 else 1.0)
        self.speed += (target - self.speed) * min(1.0, ACCEL * dt)
        self.stumble = max(0.0, self.stumble - dt)
        self.distance += self.speed * dt
        self.leg_phase += self.speed * dt * 1.6

        # jumping
        self.jump_cooldown = max(0.0, self.jump_cooldown - dt)
        if self.air_time > 0:
            self.air_time += dt
            if self.air_time >= JUMP_TIME:
                self.air_time = 0.0
                self.jump_cooldown = 0.25
        elif self.jump_cooldown <= 0:
            zone = self.jump_zone()
            if is_jump(self.zone_motion(zone), tracker.get_motion_vector(zone)):
                self.air_time = 1e-3
                self.app.sound.play("whoosh")

        # hurdles
        for h in list(self.hurdles):
            if h <= self.distance:
                self.hurdles.remove(h)
                if self.height() >= HURDLE_HEIGHT:
                    self.cleared += 1
                    self.texts.add("CLEARED!", self.runner_x, self.ground_y - 330, gfx.GREEN, 70)
                    self.app.sound.play("pop")
                else:
                    self.knocked += 1
                    self.stumble = STUMBLE_TIME
                    self.speed *= 0.3
                    self.flash, self.flash_color = 0.4, gfx.ORANGE
                    self.particles.burst(self.runner_x + 40, self.ground_y - 60, gfx.WHITE, 25, 500, 8, 0.5)
                    self.texts.add("OUCH!", self.runner_x, self.ground_y - 330, gfx.ORANGE, 70)
                    self.app.sound.play("thud")
        if not self.hurdles or self.hurdles[-1] < self.distance + 60:
            last = self.hurdles[-1] if self.hurdles else self.distance
            self.hurdles.append(last + self.rng.uniform(28, 55))
        self.score = int(self.distance) + self.cleared * 10

    # --------------------------------------------------------------- draw
    def hurdle_screen_x(self, pos: float) -> float:
        return self.runner_x + (pos - self.distance) * PX_PER_M

    def draw_play(self, surface: pygame.Surface) -> None:
        gy = int(self.ground_y)
        track = pygame.Surface((self.W, self.H - gy), pygame.SRCALPHA)
        track.fill((170, 60, 40, 190))
        surface.blit(track, (0, gy))
        offset = (self.distance * PX_PER_M) % 240
        for i in range(-1, self.W // 240 + 2):
            x = int(i * 240 - offset)
            pygame.draw.line(surface, gfx.WHITE, (x, gy + 40), (x + 120, gy + 40), 6)
        # metre marks every 10 m
        first = int(self.distance // 10) * 10
        for m in range(first, first + 30, 10):
            x = self.hurdle_screen_x(m)
            if -100 < x < self.W + 100:
                gfx.draw_text(surface, f"{m} m", 34, (x, gy + 95), (255, 230, 200))
        for h in self.hurdles:
            x = self.hurdle_screen_x(h)
            if -100 < x < self.W + 100:
                self.draw_hurdle(surface, x, gy)
        soon = any(0 < h - self.distance < max(4.0, self.speed * 0.9) for h in self.hurdles)
        if soon and self.air_time == 0:
            pulse = 1 + 0.1 * math.sin(self.elapsed * 14)
            gfx.draw_text(surface, "JUMP!", int(120 * pulse), (self.W // 2, self.H * 0.33), gfx.YELLOW)
        lift = self.height() * 230
        self.draw_runner(surface, self.runner_x, gy - lift, self.leg_phase, self.stumble > 0, self.air_time > 0)

    @staticmethod
    def draw_hurdle(surface: pygame.Surface, x: float, ground: int, scale: float = 1.0) -> None:
        h, w = int(110 * scale), int(90 * scale)
        x = int(x)
        for dx in (-w // 2, w // 2):
            pygame.draw.line(surface, gfx.WHITE, (x + dx, ground), (x + dx, ground - h), max(3, int(8 * scale)))
        bar = pygame.Rect(x - w // 2 - 6, ground - h - int(14 * scale), w + 12, int(22 * scale))
        pygame.draw.rect(surface, gfx.RED, bar)
        for i in range(0, bar.w, max(6, int(24 * scale))):
            pygame.draw.rect(surface, gfx.WHITE, (bar.x + i, bar.y, max(3, int(12 * scale)), bar.h))

    @staticmethod
    def draw_runner(surface: pygame.Surface, x: float, foot_y: float, phase: float, stumbling: bool = False,
                    airborne: bool = False, scale: float = 1.0) -> None:
        s = scale
        hip = (x, foot_y - 120 * s)
        neck = (x + (25 if not stumbling else 45) * s, foot_y - 220 * s)
        col, w = gfx.GREEN, max(4, int(16 * s))
        swing = 0.6 if airborne else math.sin(phase)
        for sign in (1, -1):
            a = swing * sign * 0.9
            knee = (hip[0] + math.sin(a) * 55 * s, hip[1] + math.cos(a) * 55 * s)
            foot = (knee[0] + math.sin(a - 0.6) * 60 * s, knee[1] + math.cos(a - 0.6) * 60 * s)
            if airborne:
                foot = (knee[0] - 40 * s, knee[1] + 20 * s)
            pygame.draw.lines(surface, col, False, [hip, knee, foot], w)
            elbow = (neck[0] - math.sin(a) * 45 * s, neck[1] + 45 * s)
            hand = (elbow[0] + 40 * s, elbow[1] - (55 if airborne else 10) * s)
            pygame.draw.lines(surface, col, False, [neck, elbow, hand], max(3, int(12 * s)))
        pygame.draw.line(surface, col, hip, neck, w)
        pygame.draw.circle(surface, col, (int(neck[0] + 12 * s), int(neck[1] - 38 * s)), max(5, int(32 * s)))
        pygame.draw.circle(surface, gfx.DARK, (int(neck[0] + 12 * s), int(neck[1] - 38 * s)), max(5, int(32 * s)), 3)

    def draw_hud(self, surface: pygame.Surface) -> None:
        super().draw_hud(surface)
        # speedometer
        x, y, w, h = self.W - 460, 140, 420, 40
        gfx.panel(surface, (x, y, w, h), (0, 0, 0, 160), 12)
        frac = self.speed / MAX_SPEED
        if frac > 0.01:
            col = gfx.lerp_color(gfx.YELLOW, gfx.GREEN, frac)
            pygame.draw.rect(surface, col, (x + 4, y + 4, int((w - 8) * frac), h - 8), border_radius=10)
        gfx.draw_text(surface, f"{self.speed * 3.6:.0f} km/h", 48, (self.W - 40, 190), gfx.WHITE, anchor="topright")
        gfx.draw_text(surface, f"{self.distance:.0f} m", 64, (self.W - 40, 40), gfx.GREEN, anchor="topright")

    def draw_over_extra(self, surface: pygame.Surface) -> None:
        gfx.draw_text(surface, f"{self.distance:.0f} m  ·  {self.cleared} hurdles cleared", 52,
                      (self.W // 2, 740), gfx.WHITE)

    @staticmethod
    def draw_icon(surface: pygame.Surface, center, size: int) -> None:
        cx, cy = center
        ground = int(cy + size * 0.4)
        TurboRunner.draw_hurdle(surface, cx + size * 0.28, ground, size / 300)
        TurboRunner.draw_runner(surface, cx - size * 0.15, ground, 0.8, scale=size / 330)
