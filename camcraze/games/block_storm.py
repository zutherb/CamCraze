"""Block Storm: a falling-block puzzle played with your hands.

With hand tracking (MediaPipe, or the mouse without camera):

* open hand, move it                 → the piece follows left / right, moving down drops it
* pinch thumb and index, other fingers open → it turns, once per pinch; it holds still meanwhile
* close the hand to a fist           → it drops all the way down
* pinch over the HOLD box            → the piece is put aside (or swapped back)

Without hand tracking, plain motion control:

* wave on the falling piece          → it turns
* hand left or right of the piece    → the piece walks to the hand
* hand below the piece               → it falls faster
* wave over the HOLD pad             → the piece is put aside (or swapped back)

The game looks for the hand in a grid of cells around the piece – the position
of the strongest motion counts, not its direction, which makes turning by waving
reliable. A ghost piece and guide lines show where it will land.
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
HAND_THRESHOLD = 0.25  # smoothed motion in a cell that counts as a hand (body sway stays below)
CELL_SMOOTH = 12.0  # smoothing of the per-cell motion (1/s)
ROWS_ABOVE, ROWS_BELOW = 3, 6  # where the hand is looked for, relative to the piece
TURN_DWELL = 0.3  # waving on the piece this long turns it
TURN_COOLDOWN = 0.55
MOVE_REPEAT = 0.15  # seconds per step while the piece walks to the hand
SOFT_DROP_STEP = 0.06
MOVE_DELAY = 0.12  # a hand beside the piece must stay this long before it walks
DROP_DELAY = 0.3  # ... below the piece before it drops (the body is usually below the piece)
HOLD_DWELL = 0.6
# hand control (hand tracking): open hand steers, pinch turns
DRAG_GAIN = 1.3  # piece columns per cell of hand movement
LOST_GRACE = 0.25  # tracking may lose the hand for a moment
PINCH_SETTLE = 0.12  # after a pinch the hand opens and jumps a bit – steering waits this long
DECIDE = 0.12  # a closing hand is watched this long: fist = drop, pinch = turn
ROWS_PER_LEVEL = 8
ROW_POINTS = {1: 100, 2: 250, 3: 450, 4: 700}

# The seven four-cell shapes (tetrominoes) in CamCraze colours: (name, cells, colour, weight)
PIECES = [
    ("LINE", [(0, 0), (1, 0), (2, 0), (3, 0)], (255, 120, 200), 1),
    ("SQUARE", [(0, 0), (1, 0), (0, 1), (1, 1)], (40, 220, 90), 1),
    ("TEE", [(0, 0), (1, 0), (2, 0), (1, 1)], (255, 214, 10), 1),
    ("STEP", [(1, 0), (2, 0), (0, 1), (1, 1)], (255, 150, 0), 1),
    ("STEP BACK", [(0, 0), (1, 0), (1, 1), (2, 1)], (0, 210, 255), 1),
    ("HOOK", [(0, 0), (0, 1), (1, 1), (2, 1)], (255, 90, 60), 1),
    ("HOOK BACK", [(2, 0), (0, 1), (1, 1), (2, 1)], (150, 90, 255), 1),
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


def hand_intent(hand: tuple[int, int] | None, blocks: list[tuple[int, int]], turning: bool = False) -> str | None:
    """What a hand at grid cell (col, row) means for a piece covering ``blocks``:
    'turn' (on the piece), 'left'/'right' (beside it), 'down' (below it) or None.
    While ``turning``, a waving hand may stick out one column on each side."""
    if hand is None or not blocks:
        return None
    c, r = hand
    x0, x1 = min(x for x, _ in blocks), max(x for x, _ in blocks)
    if turning:
        x0, x1 = x0 - 1, x1 + 1
    y1 = max(y for _, y in blocks)
    if r > y1 + 1 and x0 - 1 <= c <= x1 + 1:
        return "down"
    if c < x0:
        return "left"
    if c > x1:
        return "right"
    return "turn"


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
        "Wave on the falling piece to turn it.",
        "Hand beside it: it follows.  Hand below it: it drops.",
        "HOLD pad: put a piece aside and swap it back later!",
    ]
    back_gesture_play_factor = 1.3
    motion_instructions = instructions
    grab_instructions = [
        "Open hand: move it and the piece follows – down drops it.",
        "Pinch thumb and finger (OK sign): it turns.  Make a fist: it drops.",
        "Pinch over HOLD to put a piece aside.",
    ]

    def __init__(self, app):
        super().__init__(app)
        self.rng = random.Random()
        bw, bh = COLS * CELL, ROWS * CELL
        self.board = pygame.Rect((self.W - bw) // 2, self.H - bh - 40, bw, bh)
        side = min(420, self.board.left - 80)
        self.hold_button = MotionButton((50, int(self.H * 0.36), side, int(self.H * 0.4)), "", gfx.CYAN,
                                        dwell=HOLD_DWELL, threshold=HAND_THRESHOLD)
        self.next_box = pygame.Rect(self.W - 50 - side, int(self.H * 0.36), side, int(self.H * 0.4))
        self.hands = None
        self.reset()

    def enter(self) -> None:
        self.hands = self.app.hand_source()
        if self.hands is not None:
            self.hands.start()
        self.instructions = self.grab_instructions if self.hands else self.motion_instructions
        super().enter()

    def hand_rate(self) -> float:
        return 30.0  # the piece follows the hand

    def shows_pointer(self) -> bool:
        return not (self.hands is not None and self.state == "play")  # it draws its own hands

    def reset(self) -> None:
        self.grid: list[list] = [[None] * COLS for _ in range(ROWS)]
        self.rows_cleared = 0
        self.level = 1
        self.fall_timer = 0.0
        self.move_timer = 0.0
        self.turn_timer = 0.0
        self.turn_dwell = 0.0
        self.drop_timer = 0.0
        self.cell_motion = [[0.0] * COLS for _ in range(ROWS)]
        self.hand: tuple[int, int] | None = None
        self.intent: str | None = None
        self.intent_time = 0.0
        self.cursors: list = []
        self._last_hand = (0.0, 0.0)
        self.pinched = False
        self.closing: float | None = None  # time the hand has been closing, until fist or pinch is decided
        self.anchor = None  # (hand x, piece x, piece) where steering started
        self.last_y: float | None = None
        self.down = 0.0  # hand movement downwards not yet turned into rows
        self.settle = 0.0
        self.lost = 0.0
        self.press_flash = 0.0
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

    def cell_rect(self, c: int, r: int) -> pygame.Rect:
        return pygame.Rect(self.board.left + c * CELL, self.board.top + r * CELL, CELL, CELL)

    def find_hand(self, dt: float) -> tuple[int, int] | None:
        """Grid cell with the strongest (smoothed) motion around the piece, or None."""
        ys = [y for _, y in self.piece.blocks()]
        r0, r1 = max(0, min(ys) - ROWS_ABOVE), min(ROWS - 1, max(ys) + ROWS_BELOW)
        k = min(1.0, dt * CELL_SMOOTH)
        tracker = self.app.tracker
        best, best_v = None, HAND_THRESHOLD
        for r in range(ROWS):
            row = self.cell_motion[r]
            for c in range(COLS):
                raw = tracker.get_zone_motion(self.cell_rect(c, r)) if r0 <= r <= r1 else 0.0
                row[c] += (raw - row[c]) * k
                if r0 <= r <= r1 and row[c] >= best_v:
                    best, best_v = (c, r), row[c]
        return best

    # ------------------------------------------------------- hand control
    def _pick_hand(self, hands):
        if not hands:
            return None
        ox, oy = self._last_hand if self.anchor or self.pinched else self.board.center
        return min(hands, key=lambda h: (h.x - ox) ** 2 + (h.y - oy) ** 2)

    def _grab_control(self, dt: float) -> None:
        """Open hand steers the piece, a pinch turns it (or puts it aside over HOLD)."""
        self.press_flash = max(0.0, self.press_flash - dt)
        self.settle = max(0.0, self.settle - dt)
        hands = self.hands.get_hands()
        self.cursors = hands
        hand = self._pick_hand(hands)
        if hand is None:
            self.lost += dt
            if self.lost >= LOST_GRACE:
                self.anchor, self.last_y, self.pinched, self.closing = None, None, False, None
            return
        self.lost = 0.0
        self._last_hand = (hand.x, hand.y)
        if hand.grab:
            self.anchor, self.last_y = None, None  # steering starts afresh after the pinch
            if self.pinched:
                return
            if self.hold_button.rect.collidepoint(hand.x, hand.y):
                self.pinched = True
                self.hold()
                return
            # a closing hand passes a pinch on its way to a fist – watch it briefly before deciding
            self.closing = (self.closing or 0.0) + dt
            if hand.fist:
                self.pinched, self.closing = True, None
                self.hard_drop()
            elif self.closing >= DECIDE:
                self.pinched, self.closing = True, None
                self._pinch(hand)
            return
        if self.closing is not None:  # opened again before deciding: a quick pinch
            self.closing = None
            self._pinch(hand)
            self.pinched = True
        if self.pinched:
            self.pinched, self.settle = False, PINCH_SETTLE
        if self.settle > 0 or self.piece is None:
            return
        self._steer(hand)

    def hard_drop(self) -> None:
        """Lets the piece fall all the way and lock."""
        piece, rows = self.piece, 0
        while self.piece is piece and self.step_down():
            rows += 1
        self.score += 2 * rows
        self.fall_timer = 0.0

    def _pinch(self, hand) -> None:
        if self.rotate():
            self.press_flash = 0.25
            self.particles.burst(hand.x, hand.y, gfx.YELLOW, 12, 300, 6, 0.35, 0)

    def _steer(self, hand) -> None:
        piece = self.piece
        if self.anchor is None or self.anchor[2] is not piece:
            self.anchor, self.last_y, self.down = (hand.x, piece.x, piece), hand.y, 0.0
            return
        hx, px, _ = self.anchor
        target_x = px + round((hand.x - hx) / CELL * DRAG_GAIN)
        while self.piece is piece and piece.x != target_x:
            if not self.move(1 if target_x > piece.x else -1):
                break
        # downwards: only the movement counts (gravity moves the piece, too)
        self.down = max(0.0, self.down + (hand.y - self.last_y) / CELL * DRAG_GAIN)
        self.last_y = hand.y
        while self.down >= 1.0 and self.piece is piece:
            self.down -= 1.0
            self.fall_timer = 0.0
            if not self.step_down():
                break  # landed – the next piece starts with fresh steering
            self.score += 1

    def _hands(self, dt: float) -> None:
        if self.hold_button.update(self.app.tracker, dt) and self.hold():
            return
        self.move_timer = max(0.0, self.move_timer - dt)
        self.turn_timer = max(0.0, self.turn_timer - dt)
        self.drop_timer = max(0.0, self.drop_timer - dt)
        self.hand = self.find_hand(dt)
        turning = self.intent == "turn" or self.turn_dwell > 0
        intent = hand_intent(self.hand, self.piece.blocks(), turning)
        self.intent_time = self.intent_time + dt if intent == self.intent else 0.0
        self.intent = intent
        if self.intent == "turn":
            self.turn_dwell += dt
            if self.turn_dwell >= TURN_DWELL and self.turn_timer <= 0:
                self.rotate()
                self.turn_timer = TURN_COOLDOWN
                self.turn_dwell = 0.0
            return
        self.turn_dwell = max(0.0, self.turn_dwell - dt * 2)  # short slips do not lose the progress
        if self.intent in ("left", "right") and self.intent_time >= MOVE_DELAY and self.move_timer <= 0:
            self.move(-1 if self.intent == "left" else 1)
            self.move_timer = MOVE_REPEAT
        elif self.intent == "down" and self.intent_time >= DROP_DELAY and self.drop_timer <= 0:
            self.drop_timer = SOFT_DROP_STEP
            self.fall_timer = 0.0
            if self.step_down():
                self.score += 1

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
        if self.hands is not None:
            self._grab_control(dt)
        else:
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
            for x, y in cells:
                if y >= 0:
                    self.draw_cell(surface, b.left + x * CELL, b.top + y * CELL, CELL, self.piece.color)
            if self.hands is None:
                self._draw_hand(surface, cells)
            elif self.anchor is not None and self.anchor[2] is self.piece:
                xs = [x for x, _ in cells]
                ys = [max(0, y) for _, y in cells]
                box = pygame.Rect(b.left + min(xs) * CELL - 6, b.top + min(ys) * CELL - 6,
                                  (max(xs) - min(xs) + 1) * CELL + 12, (max(ys) - min(ys) + 1) * CELL + 12)
                pygame.draw.rect(surface, gfx.YELLOW, box, 5, border_radius=12)
        if self.hands is not None:
            self._draw_cursors(surface)
        self._draw_side_box(surface, self.hold_button.rect, "HOLD", self.held,
                            gfx.CYAN if self.can_hold else (110, 110, 120), self.hold_button.progress)
        self._draw_side_box(surface, self.next_box, "NEXT", self.next, (200, 200, 210), 0.0)

    def _draw_cursors(self, surface: pygame.Surface) -> None:
        for hand in self.cursors:
            pos = (int(hand.x), int(hand.y))
            if self.app.debug:  # what the game sees – for tuning in front of the camera
                state = "POINT" if hand.point else "GRAB" if hand.grab else "OPEN"
                gfx.draw_text(surface, f"{state}  pinch {hand.pinch:.2f}  index {hand.index:.2f}", 30,
                              (pos[0], pos[1] + 70), gfx.WHITE)
            if hand.grab:
                pygame.draw.circle(surface, gfx.YELLOW, pos, 30 + int(40 * self.press_flash))
                pygame.draw.circle(surface, gfx.DARK, pos, 30, 4)
            else:
                pygame.draw.circle(surface, gfx.WHITE, pos, 38, 6)
                pygame.draw.circle(surface, gfx.WHITE, pos, 6)

    def _draw_hand(self, surface: pygame.Surface, cells) -> None:
        """Shows where the game sees the hand and what it will do."""
        if self.hand is None:
            return
        colors = {"turn": gfx.YELLOW, "left": gfx.CYAN, "right": gfx.CYAN, "down": gfx.GREEN}
        col = colors.get(self.intent, gfx.WHITE)
        hx, hy = self.cell_rect(*self.hand).center
        pygame.draw.circle(surface, col, (hx, hy), CELL // 2, 5)
        pygame.draw.circle(surface, col, (hx, hy), 7)
        if self.intent == "turn":
            xs = [x for x, _ in cells]
            ys = [max(0, y) for _, y in cells]
            cx = self.board.left + (min(xs) + max(xs) + 1) * CELL / 2
            cy = self.board.top + (min(ys) + max(ys) + 1) * CELL / 2
            radius = int(max(max(xs) - min(xs) + 1, max(ys) - min(ys) + 1) * CELL * 0.75)
            gfx.progress_ring(surface, (cx, cy), radius, self.turn_dwell / TURN_DWELL, gfx.YELLOW, 10)
        elif self.intent in ("left", "right"):
            d = -1 if self.intent == "left" else 1
            tip = (hx + d * CELL, hy)
            pygame.draw.polygon(surface, col, [tip, (hx + d * 20, hy - 22), (hx + d * 20, hy + 22)])
        elif self.intent == "down":
            pygame.draw.polygon(surface, col, [(hx, hy + CELL), (hx - 22, hy + 20), (hx + 22, hy + 20)])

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
            gfx.draw_text(surface, "pinch here to" if self.hands else "wave here to", 34,
                          (rect.centerx, rect.centery + 10), (200, 200, 210))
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
