"""Main menu: big tiles over the dimmed live camera image.

Navigation with D-pad/stick/arrow keys + A/Enter, hands-free by waving over a
tile until its ring is full, or – with hand tracking – by pointing the open hand
at a tile and pinching thumb and index finger together.
"""

from __future__ import annotations

import logging
import math

import pygame

from .engine import gfx
from .engine.input import Action
from .engine.widgets import MotionButton
from .games import GAMES
from .games.base import side_buttons
from .scene import Scene

TILE_W, TILE_H, GAP = 316, 300, 34
PER_ROW = 5
TOP = 278
ICON = 150
MENU_DWELL = 1.6
HAND_AIM = 0.4  # open hand resting on a tile this long arms it ...
HAND_PINCH = 0.25  # ... then a pinch held this long starts the game

log = logging.getLogger(__name__)


def tile_rects(count: int, width: int) -> list[pygame.Rect]:
    """Tiles in rows of PER_ROW, every row centered (the last one may be shorter)."""
    rects = []
    for i in range(count):
        row, col = divmod(i, PER_ROW)
        in_row = min(PER_ROW, count - row * PER_ROW)
        x0 = (width - (in_row * TILE_W + (in_row - 1) * GAP)) // 2
        rects.append(pygame.Rect(x0 + col * (TILE_W + GAP), TOP + row * (TILE_H + GAP), TILE_W, TILE_H))
    return rects


class MenuScene(Scene):
    tint = (120, 120, 140)

    def __init__(self, app):
        super().__init__(app)
        self.selected = 0
        self.t = 0.0
        self.confirm_quit = False
        self.tiles = tile_rects(len(GAMES), self.W)
        self.buttons = [MotionButton(r, "", g.color, dwell=MENU_DWELL, threshold=0.10) for r, g in zip(self.tiles, GAMES)]
        self._icons: dict[int, pygame.Surface] = {}
        self._btn_no, self._btn_yes = side_buttons(self.W, self.H, ("NO", gfx.GREEN), ("QUIT", gfx.RED))
        self._confirm_t = 0.0
        self.hands = None
        self.cursors: list = []
        self._reset_hand()

    def enter(self) -> None:
        self.confirm_quit = False
        self.t = 0.0
        for b in self.buttons:
            b.reset()
        self.hands = self.app.hand_source()
        if self.hands is not None:
            self.hands.start()
        self.cursors = []
        self._reset_hand()

    def exit(self) -> None:
        if self.hands is not None:
            self.hands.stop()

    def icon(self, i: int) -> pygame.Surface:
        surf = self._icons.get(i)
        if surf is None:
            surf = pygame.Surface((ICON, ICON), pygame.SRCALPHA)
            GAMES[i].draw_icon(surf, (ICON // 2, ICON // 2), int(ICON * 0.82))
            self._icons[i] = surf
        return surf

    # ------------------------------------------------------------- input
    def handle_action(self, action: Action) -> None:
        if self.confirm_quit:
            if action == Action.CONFIRM:
                self.app.quit()
            elif action in (Action.BACK, Action.PAUSE):
                self.confirm_quit = False
            return
        if action == Action.LEFT:
            self.selected = (self.selected - 1) % len(GAMES)
            self.app.sound.play("click")
        elif action == Action.RIGHT:
            self.selected = (self.selected + 1) % len(GAMES)
            self.app.sound.play("click")
        elif action in (Action.UP, Action.DOWN):
            step = PER_ROW if action == Action.DOWN else -PER_ROW
            target = self.selected + step
            if 0 <= target < len(GAMES):
                self.selected = target
            elif action == Action.DOWN and self.selected // PER_ROW < (len(GAMES) - 1) // PER_ROW:
                self.selected = len(GAMES) - 1  # short last row
            else:
                return
            self.app.sound.play("click")
        elif action == Action.CONFIRM:
            self.start(self.selected, "button")
        elif action == Action.BACK:
            self.open_quit_dialog()

    def back_gesture(self):
        return None if self.confirm_quit else ("QUIT?", 1.0)

    def open_quit_dialog(self) -> None:
        self.confirm_quit = True
        self._confirm_t = 0.0
        self._btn_no.reset()
        self._btn_yes.reset()
        self.app.sound.play("click")

    def start(self, index: int, via: str = "") -> None:
        log.info("Menu: starting %s (%s)", GAMES[index].title, via or "?")
        self.app.sound.play("go")
        self.app.start_game(GAMES[index])

    # ------------------------------------------------------------ update
    def update(self, dt: float) -> None:
        self.t += dt
        if self.confirm_quit:
            self._confirm_t += dt
            if self._confirm_t > 0.8:
                if self._btn_no.update(self.app.tracker, dt):
                    self.confirm_quit = False
                    self.app.sound.play("click")
                elif self._btn_yes.update(self.app.tracker, dt):
                    self.app.quit()
            return
        # short grace period so leftover motion from a game does not start the next one
        if self.t < 1.0:
            return
        if self.hands is not None:
            # with hand tracking only a pinch starts a game – waving is too easily
            # triggered by ordinary body movement
            self._hand_select(dt)
            return
        if not self.app.config.menu_motion_select:
            return
        for i, btn in enumerate(self.buttons):
            if self.app.debug:
                self.debug_zones.append((btn.rect, self.app.tracker.get_zone_motion(btn.rect)))
            if btn.update(self.app.tracker, dt):
                self.selected = i
                self.start(i, "waving over the tile")
                return
            if btn.progress > 0.25:
                self.selected = i

    def _reset_hand(self) -> None:
        self.aim_tile: int | None = None
        self.aim_time = 0.0
        self.pinch_time = 0.0
        self.hand_pos: tuple[float, float] | None = None

    @property
    def hand_progress(self) -> float:
        """0..1 for the ring on the aimed tile: first half aiming, second half pinching."""
        if self.aim_tile is None:
            return 0.0
        return 0.5 * min(1.0, self.aim_time / HAND_AIM) + 0.5 * min(1.0, self.pinch_time / HAND_PINCH)

    def _pick_hand(self, hands):
        if self.hand_pos is not None:  # keep following the same hand
            px, py = self.hand_pos
            return min(hands, key=lambda h: (h.x - px) ** 2 + (h.y - py) ** 2)
        return min(hands, key=lambda h: h.y)  # the raised hand, not one hanging at the side

    def _hand_select(self, dt: float) -> bool:
        """Open hand resting on a tile arms it, then a held pinch starts it.

        Fists do not count (relaxed hands at the side look like fists), and every
        step needs the hand on the same tile – stray detections start nothing."""
        hands = self.hands.get_hands()
        self.cursors = hands
        if not hands:
            self._reset_hand()
            return False
        hand = self._pick_hand(hands)
        self.hand_pos = (hand.x, hand.y)
        tile = next((i for i, r in enumerate(self.tiles) if r.collidepoint(hand.x, hand.y)), None)
        if tile is None or (tile != self.aim_tile and self.aim_tile is not None):
            self._reset_hand()
            self.hand_pos = (hand.x, hand.y)
            if tile is None:
                return False
        if tile != self.selected:
            self.selected = tile
            self.app.sound.play("click")
        self.aim_tile = tile
        pinch = hand.grab and not hand.fist
        if not hand.grab:
            self.aim_time += dt
            self.pinch_time = 0.0
            return False
        if not pinch or self.aim_time < HAND_AIM:  # fist, or closed before aiming: start over
            self.aim_time = self.pinch_time = 0.0
            return False
        self.pinch_time += dt
        if self.pinch_time < HAND_PINCH:
            return False
        log.info("Menu: pinch (ratio %.2f) on tile %d at (%d, %d), %d hand(s) seen",
                 hand.pinch, tile, hand.x, hand.y, len(hands))
        self._reset_hand()
        self.start(tile, "pinch")
        return True

    # -------------------------------------------------------------- draw
    def draw(self, surface: pygame.Surface) -> None:
        cx = self.W // 2
        wave = math.sin(self.t * 2) * 8
        gfx.draw_text(surface, "CAMCRAZE", 150, (cx, 115 + wave), gfx.YELLOW, outline=8)
        gfx.draw_text(surface, "Move your body – play with the camera!", 48, (cx, 212), gfx.WHITE)
        hs = self.app.highscores
        for i, (rect, game) in enumerate(zip(self.tiles, GAMES)):
            sel = i == self.selected
            r = rect.inflate(20, 20) if sel else rect
            gfx.panel(surface, r, (*gfx.DARK, 215 if sel else 170), 32, 10 if sel else 5,
                      game.color if sel else (180, 180, 190))
            icon = self.icon(i)
            surface.blit(icon, icon.get_rect(center=(r.centerx, r.top + 95)))
            size = 48
            while size > 30 and gfx.font(size).size(game.title)[0] + 2 * (size // 18) > r.w - 36:
                size -= 2
            gfx.draw_text(surface, game.title, size, (r.centerx, r.top + 192), game.color if sel else gfx.WHITE)
            gfx.draw_text(surface, game.subtitle, 26, (r.centerx, r.top + 230), (210, 210, 220))
            if game.has_score:
                gfx.draw_text(surface, f"BEST {hs.best(game.key)}", 34, (r.centerx, r.bottom - 30), gfx.YELLOW)
            else:
                gfx.draw_text(surface, "FREE PLAY", 34, (r.centerx, r.bottom - 30), gfx.CYAN)
            btn = self.buttons[i]
            progress = self.hand_progress if i == self.aim_tile else btn.progress
            if progress > 0:
                gfx.progress_ring(surface, (r.centerx, r.top + 95), 82, progress, gfx.YELLOW, 12)
        hint = "D-pad/arrows: choose   A/Enter: play   Start+Select: quit"
        if self.hands is not None:
            hint = "Hold your open hand on a game, then pinch to start   ·   " + hint
        elif self.app.config.menu_motion_select:
            hint = "Wave over a game to start it   ·   " + hint
        gfx.draw_text(surface, hint, 34, (cx, self.H - 82), (230, 230, 230))
        if self.app.camera.is_dummy:
            gfx.draw_text(surface, "No webcam found – mouse simulation mode (move the mouse = move your hand)",
                          32, (cx, self.H - 36), gfx.ORANGE)
        for hand in self.cursors:
            pos = (int(hand.x), int(hand.y))
            if hand.grab:
                pygame.draw.circle(surface, gfx.YELLOW, pos, 30)
                pygame.draw.circle(surface, gfx.DARK, pos, 30, 4)
            else:
                pygame.draw.circle(surface, gfx.WHITE, pos, 38, 6)
                pygame.draw.circle(surface, gfx.WHITE, pos, 6)
        if self.confirm_quit:
            gfx.panel(surface, (cx - 520, 380, 1040, 320), (0, 0, 0, 220), 36, 6, gfx.RED)
            gfx.draw_text(surface, "Quit CamCraze?", 100, (cx, 490), gfx.WHITE)
            gfx.draw_text(surface, "A: Yes    B: No", 64, (cx, 610), gfx.YELLOW)
            if self._confirm_t > 0.8:
                self._btn_no.draw(surface)
                self._btn_yes.draw(surface)
