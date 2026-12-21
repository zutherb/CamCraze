"""Wall Rush: a wall with a gap rushes towards you – fit your body through the gap.

With body tracking (MediaPipe selfie segmentation) the game sees where your body
is: when the wall arrives, your whole body has to be inside the gap. Your
silhouette is shown, parts that would hit the wall glow red.

Without body tracking it falls back to motion: wave inside the gap, keep the
rest of your body still.
"""

from __future__ import annotations

import random

import numpy as np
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


# Body mode: shapes you can fit into by stepping aside or ducking (the camera sees the whole body)
BODY_SHAPES = {
    "STEP LEFT": ["..####", "..####", "..####", "..####"],
    "STEP RIGHT": ["####..", "####..", "####..", "####.."],
    "STAND IN THE MIDDLE": ["##..##", "##..##", "##..##", "##..##"],
    "DUCK!": ["######", "######", "......", "......"],
    "DUCK LEFT": ["######", "######", "...###", "...###"],
    "DUCK RIGHT": ["######", "######", "###...", "###..."],
}
BODY_CHECK = 0.5  # last seconds of the approach in which the body is judged
MIN_BODY = 0.02  # share of the field the body must cover (someone has to be there)
OUTSIDE_LIMIT = 0.15  # share of the body allowed to touch the wall


def body_fit(mask: np.ndarray, solid: np.ndarray, field: np.ndarray) -> tuple[float, float]:
    """(share of the field covered by the body, share of the body inside solid wall)."""
    body = mask * field
    total = float(body.sum())
    area = float(field.sum()) or 1.0
    if total <= 0:
        return 0.0, 0.0
    return total / area, float((body * solid).sum()) / total


def judge_body(samples: list[tuple[float, float]]) -> str | None:
    """None if the player fitted through, otherwise the reason why not."""
    if not samples:
        return "NO ONE THERE"
    presence = sum(p for p, _ in samples) / len(samples)
    if presence < MIN_BODY:
        return "NO ONE THERE"
    outside = sum(o for _, o in samples) / len(samples)
    return "YOU HIT THE WALL" if outside > OUTSIDE_LIMIT else None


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
    body_instructions = [
        "A wall rushes towards you – look for the gap!",
        "Move your whole body into the glowing gap:",
        "step aside or duck.  Red = you would hit the wall!",
    ]
    motion_instructions = instructions
    max_lives = 3
    back_gesture_play_factor = 1.5  # some gaps are in the top corners

    def __init__(self, app):
        super().__init__(app)
        self.rng = random.Random()
        self.body = None
        self.reset()

    def enter(self) -> None:
        self.body = self.app.body_source()
        if self.body is not None:
            self.body.start()
        self.instructions = self.body_instructions if self.body else self.motion_instructions
        super().enter()

    def exit(self) -> None:
        if self.body is not None:
            self.body.stop()
        super().exit()

    @property
    def shapes(self) -> dict:
        return BODY_SHAPES if self.body is not None else SHAPES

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
        self.samples: list[tuple[float, float]] = []
        self.mask: np.ndarray | None = None
        self.reason = ""

    def start_round(self) -> None:
        self.next_wall()

    def next_wall(self) -> None:
        names = [n for n in self.shapes if n != self._last]
        self.shape_name = self.rng.choice(names)
        self._last = self.shape_name
        self.gap = parse_shape(self.shapes[self.shape_name])
        self.samples = []
        self.duration = approach_time(self.walls)
        self.t = 0.0
        self.gap_peak = self.solid_peak = 0.0
        self.result = None

    # field covers the screen below the HUD line
    def cell_rect(self, c: int, r: int) -> pygame.Rect:
        top = int(self.H * 0.06)
        cw, ch = self.W / COLS, (self.H - top) / ROWS
        return pygame.Rect(int(c * cw), int(top + r * ch), int(cw), int(ch))

    def mask_grids(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """(solid wall, playing field) as 0/1 arrays in mask resolution."""
        mh, mw = shape
        solid = np.zeros((mh, mw), np.float32)
        field = np.zeros((mh, mw), np.float32)
        for r in range(ROWS):
            for c in range(COLS):
                rect = self.cell_rect(c, r)
                x0, x1 = round(rect.left * mw / self.W), round(rect.right * mw / self.W)
                y0, y1 = round(rect.top * mh / self.H), round(rect.bottom * mh / self.H)
                field[y0:y1, x0:x1] = 1.0
                if (c, r) not in self.gap:
                    solid[y0:y1, x0:x1] = 1.0
        return solid, field

    def update_play(self, dt: float) -> None:
        if self.body is not None:
            self.mask = self.body.get_mask()
        if self.result is not None:
            self.result_t += dt
            if self.result_t >= RESULT_TIME:
                self.next_wall()
            return
        self.t += dt
        if self.body is not None:
            self._update_body()
            return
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

    def _update_body(self) -> None:
        if self.t >= self.duration - BODY_CHECK and self.mask is not None:
            solid, field = self.mask_grids(self.mask.shape)
            self.samples.append(body_fit(self.mask, solid, field))
        if self.t < self.duration:
            return
        self.walls += 1
        reason = judge_body(self.samples)
        self.result, self.result_t = reason is None, 0.0
        if self.result:
            self.passed += 1
            self.streak += 1
            self.add_score(100 + 20 * min(self.streak, 10), self.W / 2, self.H / 2, gfx.GREEN)
            self.app.sound.play("fanfare" if self.streak % 5 == 0 else "whoosh")
        else:
            self.streak = 0
            self.app.sound.play("thud")
            self.texts.add(reason, self.W / 2, self.H * 0.35, gfx.RED, 80, 1.2)
            self.lose_life()

    def draw_silhouette(self, surface: pygame.Surface) -> None:
        """The player's body: white inside the gap, red where it would hit the wall."""
        if self.mask is None:
            return
        solid, _ = self.mask_grids(self.mask.shape)
        a = np.clip(self.mask, 0, 1)
        rgba = np.zeros((*a.shape, 4), np.uint8)
        hit = solid > 0
        rgba[..., 0] = np.where(hit, 255, 235)
        rgba[..., 1] = np.where(hit, 40, 240)
        rgba[..., 2] = np.where(hit, 60, 255)
        rgba[..., 3] = (a * np.where(hit, 200, 120)).astype(np.uint8)
        small = pygame.image.frombuffer(np.ascontiguousarray(rgba).tobytes(), (a.shape[1], a.shape[0]), "RGBA")
        surface.blit(pygame.transform.smoothscale(small, (self.W, self.H)), (0, 0))

    def draw_target(self, surface: pygame.Surface, checking: bool) -> None:
        """Where the gap will be when the wall arrives – stand inside this frame."""
        color = gfx.YELLOW if checking else (255, 255, 255)
        lw = 8 if checking else 4
        for c, r in self.gap:
            cell = self.cell_rect(c, r)
            if (c, r - 1) not in self.gap:
                pygame.draw.line(surface, color, cell.topleft, cell.topright, lw)
            if (c, r + 1) not in self.gap:
                pygame.draw.line(surface, color, cell.bottomleft, cell.bottomright, lw)
            if (c - 1, r) not in self.gap:
                pygame.draw.line(surface, color, cell.topleft, cell.bottomleft, lw)
            if (c + 1, r) not in self.gap:
                pygame.draw.line(surface, color, cell.topright, cell.bottomright, lw)

    # --------------------------------------------------------------- draw
    def draw_play(self, surface: pygame.Surface) -> None:
        if not self.gap:
            return
        progress = min(1.0, self.t / self.duration) if self.result is None else 1.0
        scale = 0.18 + 0.82 * progress ** 2
        window = BODY_CHECK if self.body is not None else CHECK_TIME
        checking = self.result is None and self.t >= self.duration - window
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
        if self.body is not None:
            self.draw_silhouette(surface)
            if self.result is None:
                self.draw_target(surface, checking)
        if self.result is None:
            now = "NOW! FIT IN THE GAP" if self.body is not None else "NOW! MOVE IN THE GAP"
            label = now if checking else self.shape_name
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
