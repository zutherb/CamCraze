"""Wall Rush: a wall with a gap rushes towards you – move only inside the gap.

The tracker sees motion, not bodies: when the wall arrives, the player has to
wave inside the glowing gap and keep everything else still.
"""

from __future__ import annotations

import random

import pygame

from ..engine import gfx
from .base import BaseGame

COLS, ROWS = 6, 4
CHECK_TIME = 0.8  # last seconds of the approach in which motion is judged
RESULT_TIME = 0.9
GAP_NEEDED = 0.10  # peak motion that must happen inside the gap
SOLID_LIMIT = 0.12  # peak motion allowed in any solid cell

# '#' = solid wall, '.' = gap; rows from top to bottom (the top row is high above the head)
SHAPES = {
    "STEP LEFT": ["######", "...###", "...###", "...###"],
    "STEP RIGHT": ["######", "###...", "###...", "###..."],
    "ARMS UP": ["#.##.#", "#.##.#", "##..##", "##..##"],
    "DUCK": ["######", "######", "......", "......"],
    "STAND TALL": ["##..##", "##..##", "##..##", "##..##"],
    "ARMS OUT": ["######", "......", "##..##", "##..##"],
    "LEFT HAND ONLY": ["######", "..####", "######", "######"],
    "RIGHT HAND ONLY": ["######", "####..", "######", "######"],
}


def parse_shape(rows: list[str]) -> set[tuple[int, int]]:
    """Set of (col, row) gap cells."""
    assert len(rows) == ROWS and all(len(r) == COLS for r in rows)
    return {(c, r) for r, line in enumerate(rows) for c, ch in enumerate(line) if ch == "."}


def judge(gap_peak: float, solid_peak: float) -> bool:
    """True if the player moved inside the gap and nowhere else."""
    return gap_peak >= GAP_NEEDED and solid_peak < SOLID_LIMIT


def approach_time(walls: int) -> float:
    """Seconds a wall needs to arrive: 4.0 s at first, 2.4 s later."""
    return max(2.4, 4.0 - walls * 0.12)


class WallRush(BaseGame):
    key = "wall_rush"
    title = "WALL RUSH"
    subtitle = "Fit through the gap!"
    color = gfx.PURPLE
    instructions = [
        "A wall rushes towards you – look for the gap!",
        "When it arrives, wave inside the glowing gap",
        "and keep the rest of your body still!",
    ]
    max_lives = 3
    back_gesture_play_factor = 1.5  # some gaps are in the top corners

    def __init__(self, app):
        super().__init__(app)
        self.rng = random.Random()
        self.reset()

    def reset(self) -> None:
        self.walls = 0
        self.passed = 0
        self.streak = 0
        self.shape_name = ""
        self.gap: set[tuple[int, int]] = set()
        self.t = 0.0
        self.duration = approach_time(0)
        self.gap_peak = 0.0
        self.solid_peak = 0.0
        self.result: bool | None = None
        self.result_t = 0.0
        self._last = ""

    def start_round(self) -> None:
        self.next_wall()

    def next_wall(self) -> None:
        names = [n for n in SHAPES if n != self._last]
        self.shape_name = self.rng.choice(names)
        self._last = self.shape_name
        self.gap = parse_shape(SHAPES[self.shape_name])
        self.duration = approach_time(self.walls)
        self.t = 0.0
        self.gap_peak = self.solid_peak = 0.0
        self.result = None

    # field covers the screen below the HUD line
    def cell_rect(self, c: int, r: int) -> pygame.Rect:
        top = int(self.H * 0.06)
        cw, ch = self.W / COLS, (self.H - top) / ROWS
        return pygame.Rect(int(c * cw), int(top + r * ch), int(cw), int(ch))

    def update_play(self, dt: float) -> None:
        if self.result is not None:
            self.result_t += dt
            if self.result_t >= RESULT_TIME:
                self.next_wall()
            return
        self.t += dt
        if self.t >= self.duration - CHECK_TIME:
            for r in range(ROWS):
                for c in range(COLS):
                    m = self.zone_motion(self.cell_rect(c, r))
                    if (c, r) in self.gap:
                        self.gap_peak = max(self.gap_peak, m)
                    else:
                        self.solid_peak = max(self.solid_peak, m)
        if self.t >= self.duration:
            self.walls += 1
            self.result = judge(self.gap_peak, self.solid_peak)
            self.result_t = 0.0
            if self.result:
                self.passed += 1
                self.streak += 1
                self.add_score(100 + 20 * min(self.streak, 10), self.W / 2, self.H / 2, gfx.GREEN)
                self.app.sound.play("fanfare" if self.streak % 5 == 0 else "whoosh")
            else:
                self.streak = 0
                self.app.sound.play("thud")
                reason = "NO MOVE IN THE GAP" if self.gap_peak < GAP_NEEDED else "YOU HIT THE WALL"
                self.texts.add(reason, self.W / 2, self.H * 0.35, gfx.RED, 80, 1.2)
                self.lose_life()

    # --------------------------------------------------------------- draw
    def draw_play(self, surface: pygame.Surface) -> None:
        if not self.gap:
            return
        progress = min(1.0, self.t / self.duration) if self.result is None else 1.0
        scale = 0.18 + 0.82 * progress ** 2
        checking = self.result is None and self.t >= self.duration - CHECK_TIME
        cx, cy = self.W / 2, self.H * 0.53
        alpha = int(90 + 110 * progress)
        if self.result is True:
            solid = (40, 200, 90, 150)
        elif self.result is False:
            solid = (230, 40, 60, 200)
        else:
            solid = (120, 70, 200, alpha)
        layer = pygame.Surface((self.W, self.H), pygame.SRCALPHA)
        for r in range(ROWS):
            for c in range(COLS):
                rect = self.cell_rect(c, r)
                x = cx + (rect.x - cx) * scale
                y = cy + (rect.y - cy) * scale
                cell = pygame.Rect(int(x), int(y), int(rect.w * scale) + 1, int(rect.h * scale) + 1)
                if (c, r) in self.gap:
                    glow = gfx.YELLOW if checking else (255, 255, 255)
                    pygame.draw.rect(layer, (*glow, 60 if checking else 25), cell)
                    # outline only where the gap ends, so it reads as one shape
                    lw, col = max(2, int(10 * scale)), (*glow, 255 if checking else 170)
                    if (c, r - 1) not in self.gap:
                        pygame.draw.line(layer, col, cell.topleft, cell.topright, lw)
                    if (c, r + 1) not in self.gap:
                        pygame.draw.line(layer, col, cell.bottomleft, cell.bottomright, lw)
                    if (c - 1, r) not in self.gap:
                        pygame.draw.line(layer, col, cell.topleft, cell.bottomleft, lw)
                    if (c + 1, r) not in self.gap:
                        pygame.draw.line(layer, col, cell.topright, cell.bottomright, lw)
                else:
                    pygame.draw.rect(layer, solid, cell)
                    # brick lines
                    pygame.draw.rect(layer, (40, 20, 70, min(255, alpha + 30)), cell, max(1, int(4 * scale)))
                    mid = cell.y + cell.h // 2
                    pygame.draw.line(layer, (40, 20, 70, alpha), (cell.x, mid), (cell.right, mid),
                                     max(1, int(3 * scale)))
        surface.blit(layer, (0, 0))
        if self.result is None:
            label = "NOW! MOVE IN THE GAP" if checking else self.shape_name
            gfx.draw_text(surface, label, 90 if checking else 70, (self.W / 2, self.H * 0.16),
                          gfx.YELLOW if checking else gfx.WHITE)
        elif self.result:
            gfx.draw_text(surface, "PERFECT FIT!", 130, (self.W / 2, self.H * 0.3), gfx.GREEN)

    def draw_hud(self, surface: pygame.Surface) -> None:
        super().draw_hud(surface)
        gfx.draw_text(surface, f"WALL {self.walls + (1 if self.result is None else 0)}", 56,
                      (self.W - 40, 120), gfx.PURPLE, anchor="topright")

    def draw_over_extra(self, surface: pygame.Surface) -> None:
        gfx.draw_text(surface, f"{self.passed} of {self.walls} walls passed", 52, (self.W // 2, 740), gfx.WHITE)

    @staticmethod
    def draw_icon(surface: pygame.Surface, center, size: int) -> None:
        cx, cy = center
        w, h = int(size * 0.8), int(size * 0.7)
        wall = pygame.Rect(0, 0, w, h)
        wall.center = (int(cx), int(cy))
        pygame.draw.rect(surface, gfx.PURPLE, wall, border_radius=8)
        for i in range(1, 4):
            y = wall.y + i * h // 4
            pygame.draw.line(surface, (60, 30, 110), (wall.x, y), (wall.right, y), 3)
        gap = pygame.Rect(0, 0, w // 3, int(h * 0.8))
        gap.midbottom = wall.midbottom
        pygame.draw.rect(surface, (0, 0, 0, 0), gap)
        pygame.draw.rect(surface, gfx.YELLOW, gap, 4)
        head = (gap.centerx, gap.y + gap.w // 3)
        pygame.draw.circle(surface, gfx.WHITE, head, gap.w // 5)
        pygame.draw.line(surface, gfx.WHITE, (head[0], head[1] + gap.w // 5), (head[0], gap.bottom - 6), 5)
