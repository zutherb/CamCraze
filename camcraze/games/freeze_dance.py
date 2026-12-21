"""Freeze Dance (musical statues): dance while the music plays, freeze when it stops."""

from __future__ import annotations

import math
import random

import pygame

from ..engine import gfx
from .base import BaseGame

DANCE = "dance"
WARN = "warn"
FREEZE = "freeze"
CAUGHT = "caught"

WARN_TIME = 1.5
CAUGHT_TIME = 1.8
FREEZE_GRACE = 0.4  # reaction time after "FREEZE!" before motion counts
MOTION_SMOOTHING = 8.0  # 1/s for the exponential moving average


def freeze_duration(round_no: int) -> float:
    return min(5.5, 2.5 + 0.3 * round_no)


def freeze_threshold(round_no: int, base: float = 0.035) -> float:
    """Allowed (smoothed) global motion while frozen – stricter every round."""
    return max(0.008, base * (0.9 ** round_no))


def dance_duration(round_no: int, rng: random.Random) -> float:
    return rng.uniform(4.0, 8.5) if round_no else rng.uniform(5.0, 7.0)


class PhaseMachine:
    """Pure timing state machine: DANCE → WARN → FREEZE → DANCE (or CAUGHT → DANCE)."""

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()
        self.round = 0
        self.phase = DANCE
        self.t = 0.0
        self.duration = dance_duration(0, self.rng)

    def _enter(self, phase: str) -> str:
        self.phase = phase
        self.t = 0.0
        if phase == DANCE:
            self.duration = dance_duration(self.round, self.rng)
        elif phase == WARN:
            self.duration = WARN_TIME
        elif phase == FREEZE:
            self.duration = freeze_duration(self.round)
        else:
            self.duration = CAUGHT_TIME
        return phase

    def update(self, dt: float) -> list[str]:
        """Advances time; returns the phases entered during this step."""
        self.t += dt
        entered: list[str] = []
        while self.t >= self.duration:
            overflow = self.t - self.duration
            if self.phase == DANCE:
                entered.append(self._enter(WARN))
            elif self.phase == WARN:
                entered.append(self._enter(FREEZE))
            elif self.phase == FREEZE:
                self.round += 1  # survived
                entered.append("survived")
                entered.append(self._enter(DANCE))
            else:  # CAUGHT
                self.round += 1
                entered.append(self._enter(DANCE))
            self.t = overflow
        return entered

    def catch(self) -> None:
        if self.phase == FREEZE:
            self._enter(CAUGHT)

    @property
    def progress(self) -> float:
        return min(1.0, self.t / self.duration) if self.duration > 0 else 1.0


class FreezeDance(BaseGame):
    key = "freeze_dance"
    title = "FREEZE DANCE"
    subtitle = "Dance – and freeze!"
    color = gfx.PINK
    instructions = [
        "Dance like crazy while the frame is GREEN!",
        "YELLOW = get ready ... RED = FREEZE! Don't move!",
        "Move while frozen and you lose a life (3 lives).",
    ]
    max_lives = 3
    back_gesture_play_factor = 1.5  # dancers raise their arms a lot

    def __init__(self, app):
        super().__init__(app)
        self.rng = random.Random()
        self.machine = PhaseMachine(self.rng)
        self.motion = 0.0
        self.wobble = 0.0
        self.idle = 0.0
        self.dance_points = 0.0
        self.survived = 0

    def reset(self) -> None:
        self.machine = PhaseMachine(self.rng)
        self.motion = 0.0
        self.wobble = 0.0
        self.idle = 0.0
        self.dance_points = 0.0
        self.survived = 0

    def start_round(self) -> None:
        self.app.sound.start_music()

    def update_play(self, dt: float) -> None:
        raw = self.app.tracker.get_global_motion()
        a = 1.0 - math.exp(-MOTION_SMOOTHING * dt)
        self.motion += (raw - self.motion) * a
        m = self.machine
        for ev in m.update(dt):
            if ev == WARN:
                self.app.sound.play("beep")
            elif ev == FREEZE:
                self.app.sound.pause_music()
                self.app.sound.play("alarm", 0.6)
                self.wobble = 0.0
            elif ev == "survived":
                self.survived += 1
                bonus = 100 + 25 * m.round
                self.add_score(bonus)
                self.texts.add(f"PERFECT STATUE! +{bonus}", self.W / 2, self.H * 0.35, gfx.GREEN, 90, 1.4)
                self.app.sound.play("fanfare", 0.7)
            elif ev == DANCE:
                self.app.sound.resume_music()

        if m.phase == DANCE:
            energy = min(1.0, raw * 8.0)
            self.dance_points += energy * dt * 40
            if self.dance_points >= 1:
                gained = int(self.dance_points)
                self.dance_points -= gained
                self.score += gained
            self.idle = self.idle + dt if raw < 0.01 else 0.0
            if energy > 0.5 and self.rng.random() < dt * 6:
                self.particles.burst(self.rng.uniform(0, self.W), self.H + 10,
                                     self.rng.choice([gfx.PINK, gfx.CYAN, gfx.YELLOW, gfx.GREEN]),
                                     6, 900, 12, 1.2, gravity=400, spread=0.6, direction=-math.pi / 2)
        elif m.phase == FREEZE and m.t > FREEZE_GRACE:
            limit = freeze_threshold(m.round)
            self.wobble = self.motion / limit
            if self.motion > limit:
                m.catch()
                self.app.sound.play("buzz")
                self.texts.add("CAUGHT!", self.W / 2, self.H * 0.4, gfx.RED, 160, 1.5)
                self.lose_life()  # music resumes with the next DANCE phase

    # -------------------------------------------------------------- draw
    def _frame_color(self):
        p = self.machine.phase
        if p == DANCE:
            return gfx.GREEN
        if p == WARN:
            return gfx.YELLOW
        if p == FREEZE:
            return gfx.RED
        return gfx.ORANGE

    def draw_play(self, surface: pygame.Surface) -> None:
        if self.state != "play":
            return
        m = self.machine
        col = self._frame_color()
        thick = 36
        if m.phase == WARN:
            thick = 36 + int(14 * abs(math.sin(m.t * 10)))
        gfx.screen_border(surface, col, thick)
        cx = self.W // 2
        if m.phase == DANCE:
            bounce = abs(math.sin(m.t * math.pi * 2)) * 20
            gfx.draw_text(surface, "DANCE!", 170, (cx, 190 - bounce), gfx.GREEN)
            if self.idle > 1.5:
                gfx.draw_text(surface, "MOVE IT!", 90, (cx, 330), gfx.YELLOW)
            self._draw_meter(surface, min(1.0, self.motion * 8), gfx.GREEN, "ENERGY")
        elif m.phase == WARN:
            gfx.draw_text(surface, "GET READY...", 150, (cx, 190), gfx.YELLOW)
        elif m.phase == FREEZE:
            gfx.draw_text(surface, "FREEZE!", 190, (cx, 190), gfx.RED)
            left = max(0.0, m.duration - m.t)
            gfx.draw_text(surface, f"{left:.1f}", 80, (cx, 330), gfx.WHITE)
            self._draw_meter(surface, min(1.0, self.wobble), gfx.lerp_color(gfx.GREEN, gfx.RED, self.wobble),
                             "WOBBLE")
        else:
            gfx.draw_text(surface, "YOU MOVED!", 150, (cx, 190), gfx.ORANGE)

    def _draw_meter(self, surface: pygame.Surface, value: float, color, label: str) -> None:
        x, y, w, h = self.W - 140, 260, 70, 560
        gfx.panel(surface, (x - 10, y - 10, w + 20, h + 20), (0, 0, 0, 160), 18)
        fill = int(h * max(0.0, min(1.0, value)))
        pygame.draw.rect(surface, color, (x, y + h - fill, w, fill), border_radius=10)
        pygame.draw.rect(surface, gfx.WHITE, (x, y, w, h), 4, border_radius=10)
        gfx.draw_text(surface, label, 40, (x + w // 2, y + h + 50), gfx.WHITE)

    def draw_hud(self, surface: pygame.Surface) -> None:
        super().draw_hud(surface)
        gfx.draw_text(surface, f"ROUND {self.machine.round + 1}", 56, (self.W // 2, 50), gfx.WHITE, anchor="midtop")

    def draw_over_extra(self, surface: pygame.Surface) -> None:
        gfx.draw_text(surface, f"{self.survived} perfect statues", 52, (self.W // 2, 740), gfx.WHITE)

    @staticmethod
    def draw_icon(surface: pygame.Surface, center, size: int) -> None:
        cx, cy = center
        s = size / 100
        col = gfx.PINK
        pygame.draw.circle(surface, col, (cx, int(cy - 30 * s)), int(12 * s))
        pygame.draw.line(surface, col, (cx, cy - 18 * s), (cx, cy + 15 * s), int(8 * s))
        pygame.draw.line(surface, col, (cx, cy - 10 * s), (cx - 28 * s, cy - 32 * s), int(7 * s))
        pygame.draw.line(surface, col, (cx, cy - 10 * s), (cx + 26 * s, cy + 2 * s), int(7 * s))
        pygame.draw.line(surface, col, (cx, cy + 15 * s), (cx - 20 * s, cy + 42 * s), int(7 * s))
        pygame.draw.line(surface, col, (cx, cy + 15 * s), (cx + 24 * s, cy + 38 * s), int(7 * s))
        for i, c in enumerate((gfx.YELLOW, gfx.CYAN)):
            nx = cx + (32 + 14 * i) * s
            ny = cy - (36 - 12 * i) * s
            pygame.draw.circle(surface, c, (int(nx), int(ny)), int(7 * s))
            pygame.draw.line(surface, c, (nx + 6 * s, ny), (nx + 6 * s, ny - 22 * s), max(2, int(3 * s)))
