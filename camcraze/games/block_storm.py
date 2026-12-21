"""Block Storm: a falling-block puzzle played with your hands on the piece.

* wave over the falling piece        → it turns
* push it sideways / downwards       → it moves / falls faster
* wave over the HOLD pad             → the piece is put aside (or swapped back)

A ghost piece and guide lines show where it will land. Full rows vanish.
The pieces are CamCraze's own set of 2 to 5 cells.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import pygame

from ..engine import gfx
from ..engine.input import Action
from ..engine.widgets import MotionButton
from .base import BaseGame

COLS, ROWS = 12, 16
CELL = 58
HAND_THRESHOLD = 0.12  # motion over the piece that counts as a hand
PUSH = 0.4  # smoothed motion direction needed for a push
DOMINANCE = 1.3  # a push must clearly go one way (sideways vs. down)
SMOOTH = 8.0  # direction smoothing (1/s): waving back and forth averages out
TURN_DWELL = 0.35  # waving without a clear direction this long turns the piece
TURN_COOLDOWN = 0.7
MOVE_REPEAT = 0.2  # seconds between steps while pushing sideways
SOFT_DROP_STEP = 0.05
HOLD_DWELL = 0.6
ROWS_PER_LEVEL = 8
ROW_POINTS = {1: 100, 2: 250, 3: 450, 4: 700}

# CamCraze's own pieces: (name, cells, colour, weight)
PIECES = [
    ("DUO", [(0, 0), (1, 0)], (255, 120, 200), 3),
    ("BAR", [(0, 0), (1, 0), (2, 0)], (0, 210, 255), 4),
    ("CORNER", [(0, 0), (0, 1), (1, 1)], (255, 214, 10), 4),
    ("BLOCK", [(0, 0), (1, 0), (0, 1), (1, 1)], (40, 220, 90), 3),
    ("PLUS", [(1, 0), (0, 1), (1, 1), (2, 1), (1, 2)], (255, 90, 60), 2),
    ("CUP", [(0, 0), (2, 0), (0, 1), (1, 1), (2, 1)], (150, 90, 255), 2),
    ("BIG CORNER", [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)], (255, 150, 0), 1),
]


def normalize(cells: list[tuple[int, int]]) -> list[tuple[int, int]]:
    mx = min(x for x, _ in cells)
    my = min(y for _, y in cells)
    return sorted((x - mx, y - my) for x, y in cells)


def turn(cells: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Cells turned a quarter clockwise, moved back to the origin."""
    return normalize([(-y, x) for x, y in cells])


def full_rows(grid: list[list]) -> list[int]:
    return [r for r, row in enumerate(grid) if all(row)]


def clear_rows(grid: list[list], rows: list[int]) -> list[list]:
    keep = [row for r, row in enumerate(grid) if r not in rows]
    return [[None] * COLS for _ in rows] + keep


def row_points(count: int, level: int) -> int:
    if count <= 0:
        return 0
    return ROW_POINTS.get(count, 700 + 300 * (count - 4)) * level


def fall_interval(level: int) -> float:
    return max(0.12, 0.85 * 0.85 ** (level - 1))


def classify_push(vx: float, vy: float) -> str | None:
    """'left', 'right' or 'down' for a smoothed motion direction, None if unclear."""
    if abs(vx) >= PUSH and abs(vx) >= abs(vy) * DOMINANCE:
        return "left" if vx < 0 else "right"
    if vy >= PUSH and vy >= abs(vx) * DOMINANCE:
        return "down"
    return None


@dataclass
class Piece:
    name: str
    cells: list[tuple[int, int]]
    color: tuple
    x: int = 0
    y: int = 0

    def blocks(self, dx: int = 0, dy: int = 0, cells=None) -> list[tuple[int, int]]:
        return [(self.x + cx + dx, self.y + cy + dy) for cx, cy in (cells or self.cells)]


class BlockStorm(BaseGame):
    key = "block_storm"
    title = "BLOCK STORM"
    subtitle = "Stack blocks by waving!"
    color = gfx.PINK
    instructions = [
        "Wave over the falling piece to turn it,",
        "push it left, right or down with your hand.",
        "HOLD pad: put a piece aside and swap it back later!",
    ]
    back_gesture_play_factor = 1.3

    def __init__(self, app):
        super().__init__(app)
        self.rng = random.Random()
        bw, bh = COLS * CELL, ROWS * CELL
        self.board = pygame.Rect((self.W - bw) // 2, self.H - bh - 40, bw, bh)
        side = min(420, self.board.left - 80)
        self.hold_button = MotionButton((50, int(self.H * 0.36), side, int(self.H * 0.4)), "", gfx.CYAN,
                                        dwell=HOLD_DWELL, threshold=HAND_THRESHOLD)
        self.next_box = pygame.Rect(self.W - 50 - side, int(self.H * 0.36), side, int(self.H * 0.4))
        self.reset()

    def reset(self) -> None:
        self.grid: list[list] = [[None] * COLS for _ in range(ROWS)]
        self.rows_cleared = 0
        self.level = 1
        self.fall_timer = 0.0
        self.move_timer = 0.0
        self.turn_timer = 0.0
        self.turn_dwell = 0.0
        self.drop_timer = 0.0
        self.push_v = [0.0, 0.0]
        self.hand_on_piece = 0.0  # glow while a hand is on the piece
        self.held: Piece | None = None
        self.can_hold = True
        self.hold_button.reset()
        self.clearing: list[int] = []
        self.clear_timer = 0.0
        self.next = self._random_piece()
        self.piece: Piece | None = None

    def start_round(self) -> None:
        self.spawn()

    # ------------------------------------------------------------ pieces
    def _random_piece(self) -> Piece:
        name, cells, color, _ = self.rng.choices(PIECES, weights=[p[3] for p in PIECES])[0]
        cells = normalize(cells)
        for _ in range(self.rng.randrange(4)):
            cells = turn(cells)
        return Piece(name, cells, color)

    def spawn(self, piece: Piece | None = None) -> None:
        if piece is None:
            piece, self.next = self.next, self._random_piece()
        width = max(x for x, _ in piece.cells) + 1
        piece.x, piece.y = (COLS - width) // 2, 0
        self.piece = piece
        self.can_hold = True
        self.push_v = [0.0, 0.0]
        self.turn_dwell = 0.0
        self.fall_timer = 0.0
        if not self.fits(piece.blocks()):
            self.piece = None
            self.end_round("STACK OVERFLOW")

    def fits(self, blocks) -> bool:
        return all(0 <= x < COLS and y < ROWS and (y < 0 or self.grid[y][x] is None) for x, y in blocks)

    def move(self, dx: int) -> bool:
        if self.piece and self.fits(self.piece.blocks(dx=dx)):
            self.piece.x += dx
            return True
        return False

    def rotate(self) -> bool:
        if not self.piece:
            return False
        cells = turn(self.piece.cells)
        for kick in (0, -1, 1, -2, 2):
            if self.fits(self.piece.blocks(dx=kick, cells=cells)):
                self.piece.cells = cells
                self.piece.x += kick
                self.app.sound.play("click")
                return True
        return False

    def hold(self) -> bool:
        """Puts the falling piece aside; brings back the one put aside before. Once per piece."""
        if not self.piece or not self.can_hold:
            return False
        current, back = self.piece, self.held
        current.x = current.y = 0
        self.held = current
        self.app.sound.play("whoosh")
        self.spawn(back)
        self.can_hold = False
        return True

    def step_down(self) -> bool:
        """One row down; locks the piece if it cannot fall. True if it moved."""
        if self.piece and self.fits(self.piece.blocks(dy=1)):
            self.piece.y += 1
            return True
        self.lock()
        return False

    def lock(self) -> None:
        if not self.piece:
            return
        for x, y in self.piece.blocks():
            if y >= 0:
                self.grid[y][x] = self.piece.color
        self.piece = None
        self.app.sound.play("thud")
        rows = full_rows(self.grid)
        if rows:
            self.clearing = rows
            self.clear_timer = 0.35
            for r in rows:
                for c in range(COLS):
                    x, y = self.cell_center(c, r)
                    self.particles.burst(x, y, self.grid[r][c], 4, 500, 8, 0.6)
            points = row_points(len(rows), self.level)
            self.add_score(points, self.board.centerx, self.board.top + min(rows) * CELL, gfx.YELLOW)
            self.app.sound.play("fanfare" if len(rows) >= 3 else "pop")
        else:
            self.spawn()

    def cell_center(self, c: int, r: int) -> tuple[float, float]:
        return self.board.left + c * CELL + CELL / 2, self.board.top + r * CELL + CELL / 2

    # ------------------------------------------------------------- input
    def on_game_action(self, action: Action) -> bool:
        if action == Action.LEFT:
            self.move(-1)
        elif action == Action.RIGHT:
            self.move(1)
        elif action == Action.CONFIRM:
            self.rotate()
        elif action == Action.UP:
            self.hold()
        elif action == Action.DOWN:
            self.step_down()
        else:
            return False
        return True

    def piece_zone(self) -> pygame.Rect:
        """Screen area of the falling piece plus one cell around it – where the hand goes."""
        xs = [x for x, _ in self.piece.blocks()]
        ys = [max(0, y) for _, y in self.piece.blocks()]
        rect = pygame.Rect(self.board.left + min(xs) * CELL, self.board.top + min(ys) * CELL,
                           (max(xs) - min(xs) + 1) * CELL, (max(ys) - min(ys) + 1) * CELL)
        return rect.inflate(2 * CELL, 2 * CELL)

    def _hands(self, dt: float) -> None:
        if self.hold_button.update(self.app.tracker, dt) and self.hold():
            return
        zone = self.piece_zone()
        motion = self.zone_motion(zone)
        self.move_timer = max(0.0, self.move_timer - dt)
        self.turn_timer = max(0.0, self.turn_timer - dt)
        self.drop_timer = max(0.0, self.drop_timer - dt)
        if motion < HAND_THRESHOLD:
            k = min(1.0, dt * 6)
            self.push_v = [v * (1 - k) for v in self.push_v]
            self.turn_dwell = 0.0
            self.hand_on_piece = max(0.0, self.hand_on_piece - dt * 3)
            return
        self.hand_on_piece = 1.0
        vx, vy = self.app.tracker.get_motion_vector(zone)
        k = min(1.0, dt * SMOOTH)
        self.push_v = [self.push_v[0] + (vx - self.push_v[0]) * k, self.push_v[1] + (vy - self.push_v[1]) * k]
        push = classify_push(*self.push_v)
        if push in ("left", "right"):
            self.turn_dwell = 0.0
            if self.move_timer <= 0:
                self.move(-1 if push == "left" else 1)
                self.move_timer = MOVE_REPEAT
        elif push == "down":
            self.turn_dwell = 0.0
            if self.drop_timer <= 0:
                self.drop_timer = SOFT_DROP_STEP
                self.fall_timer = 0.0
                if self.step_down():
                    self.score += 1
        else:
            self.turn_dwell += dt
            if self.turn_dwell >= TURN_DWELL and self.turn_timer <= 0:
                self.rotate()
                self.turn_timer = TURN_COOLDOWN
                self.turn_dwell = 0.0

    # ------------------------------------------------------------ update
    def update_play(self, dt: float) -> None:
        if self.clearing:
            self.clear_timer -= dt
            if self.clear_timer <= 0:
                self.grid = clear_rows(self.grid, self.clearing)
                self.rows_cleared += len(self.clearing)
                level = 1 + self.rows_cleared // ROWS_PER_LEVEL
                if level > self.level:
                    self.level = level
                    self.texts.add(f"LEVEL {level}", self.W / 2, self.H * 0.4, gfx.CYAN, 110, 1.2)
                self.clearing = []
                self.spawn()
            return
        if self.piece is None:
            return
        self._hands(dt)
        if self.piece is None or self.state != "play":
            return
        self.fall_timer += dt
        if self.fall_timer >= fall_interval(self.level):
            self.fall_timer = 0.0
            self.step_down()

    # -------------------------------------------------------------- draw
    @staticmethod
    def draw_cell(surface: pygame.Surface, x: int, y: int, size: int, color, alpha: int = 255) -> None:
        r = pygame.Rect(x + 2, y + 2, size - 4, size - 4)
        light = tuple(min(255, c + 70) for c in color)
        dark = tuple(int(c * 0.55) for c in color)
        if alpha < 255:
            s = pygame.Surface(r.size, pygame.SRCALPHA)
            pygame.draw.rect(s, (*color, alpha), s.get_rect(), border_radius=size // 5)
            surface.blit(s, r)
            return
        pygame.draw.rect(surface, dark, r, border_radius=size // 5)
        pygame.draw.rect(surface, color, r.inflate(-size // 6, -size // 6), border_radius=size // 6)
        pygame.draw.circle(surface, light, (r.x + size // 3, r.y + size // 3), max(2, size // 9))

    def _ghost_y(self) -> int:
        dy = 0
        while self.fits(self.piece.blocks(dy=dy + 1)):
            dy += 1
        return dy

    def draw_play(self, surface: pygame.Surface) -> None:
        b = self.board
        gfx.panel(surface, b.inflate(16, 16), (5, 5, 20, 170), 14, 4, gfx.PINK)
        for c in range(1, COLS):
            pygame.draw.line(surface, (60, 40, 80), (b.left + c * CELL, b.top), (b.left + c * CELL, b.bottom), 1)
        for r, row in enumerate(self.grid):
            flash = r in self.clearing
            for c, col in enumerate(row):
                if col:
                    self.draw_cell(surface, b.left + c * CELL, b.top + r * CELL, CELL, gfx.WHITE if flash else col)
        if self.piece:
            ghost = self._ghost_y()
            cells = self.piece.blocks()
            # guide lines from the piece down to its landing place
            layer = pygame.Surface(b.size, pygame.SRCALPHA)
            for col in sorted({x for x, _ in cells}):
                top = max(0, max(y for x, y in cells if x == col) + 1) * CELL
                bottom = (min(y for x, y in self.piece.blocks(dy=ghost) if x == col)) * CELL
                if bottom > top:
                    layer.fill((*self.piece.color, 35), (col * CELL + 6, top, CELL - 12, bottom - top))
            surface.blit(layer, b.topleft)
            for x, y in self.piece.blocks(dy=ghost):
                if y >= 0:
                    self.draw_ghost_cell(surface, b.left + x * CELL, b.top + y * CELL, CELL, self.piece.color)
            if self.hand_on_piece > 0:
                zone = self.piece_zone().clip(b.inflate(2 * CELL, 0))
                gfx.panel(surface, zone, (255, 255, 255, int(30 * self.hand_on_piece)), 18, 4,
                          gfx.lerp_color(gfx.DARK, gfx.YELLOW, self.hand_on_piece))
            for x, y in cells:
                if y >= 0:
                    self.draw_cell(surface, b.left + x * CELL, b.top + y * CELL, CELL, self.piece.color)
        self._draw_side_box(surface, self.hold_button.rect, "HOLD", self.held,
                            gfx.CYAN if self.can_hold else (110, 110, 120), self.hold_button.progress)
        self._draw_side_box(surface, self.next_box, "NEXT", self.next, (200, 200, 210), 0.0)

    @staticmethod
    def draw_ghost_cell(surface: pygame.Surface, x: int, y: int, size: int, color) -> None:
        r = pygame.Rect(x + 3, y + 3, size - 6, size - 6)
        s = pygame.Surface(r.size, pygame.SRCALPHA)
        pygame.draw.rect(s, (*color, 60), s.get_rect(), border_radius=size // 5)
        pygame.draw.rect(s, (*color, 230), s.get_rect(), 4, border_radius=size // 5)
        surface.blit(s, r)

    def _draw_side_box(self, surface: pygame.Surface, rect: pygame.Rect, label: str, piece, color,
                       progress: float) -> None:
        gfx.panel(surface, rect, (0, 0, 0, 140), 28, 6, color)
        gfx.draw_text(surface, label, 56, (rect.centerx, rect.top + 50), color)
        if piece is not None:
            w = max(x for x, _ in piece.cells) + 1
            h = max(y for _, y in piece.cells) + 1
            size = 52
            x0 = rect.centerx - w * size // 2
            y0 = rect.centery + 30 - h * size // 2
            for cx, cy in piece.cells:
                self.draw_cell(surface, x0 + cx * size, y0 + cy * size, size, piece.color)
        elif label == "HOLD":
            gfx.draw_text(surface, "wave here to", 34, (rect.centerx, rect.centery + 10), (200, 200, 210))
            gfx.draw_text(surface, "put a piece aside", 34, (rect.centerx, rect.centery + 52), (200, 200, 210))
        if progress > 0:
            gfx.progress_ring(surface, (rect.centerx, rect.centery + 30), min(rect.w, rect.h) // 2 - 30,
                              progress, gfx.YELLOW, 12)

    def draw_hud(self, surface: pygame.Surface) -> None:
        super().draw_hud(surface)
        gfx.draw_text(surface, f"LEVEL {self.level}", 52, (self.W - 40, 40), gfx.CYAN, anchor="topright")
        gfx.draw_text(surface, f"ROWS {self.rows_cleared}", 44, (self.W - 40, 105), gfx.WHITE, anchor="topright")

    def draw_over_extra(self, surface: pygame.Surface) -> None:
        gfx.draw_text(surface, f"{self.rows_cleared} rows  ·  level {self.level}", 52, (self.W // 2, 740), gfx.WHITE)

    @staticmethod
    def draw_icon(surface: pygame.Surface, center, size: int) -> None:
        cx, cy = center
        c = size // 5
        x0, y0 = int(cx - 2.5 * c), int(cy - 1.5 * c)
        layout = [((1, 0), PIECES[4][2]), ((0, 1), PIECES[4][2]), ((1, 1), PIECES[4][2]), ((2, 1), PIECES[4][2]),
                  ((1, 2), PIECES[4][2]), ((3, 2), PIECES[1][2]), ((4, 2), PIECES[1][2]), ((0, 2), PIECES[2][2]),
                  ((2, 2), PIECES[2][2]), ((4, 1), PIECES[3][2])]
        for (gx, gy), col in layout:
            BlockStorm.draw_cell(surface, x0 + gx * c, y0 + gy * c, c, col)
