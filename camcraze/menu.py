"""Main menu: big tiles over the dimmed live camera image.

Navigation with D-pad/stick/arrow keys + A/Enter, or hands-free by waving over a
tile until its ring is full.
"""

from __future__ import annotations

import math

import pygame

from .engine import gfx
from .engine.input import Action
from .engine.widgets import MotionButton
from .games import GAMES
from .games.base import side_buttons
from .scene import Scene

TILE_W, TILE_H, GAP = 330, 430, 40
MENU_DWELL = 1.6


class MenuScene(Scene):
    tint = (120, 120, 140)

    def __init__(self, app):
        super().__init__(app)
        self.selected = 0
        self.t = 0.0
        self.confirm_quit = False
        total = len(GAMES) * TILE_W + (len(GAMES) - 1) * GAP
        x0 = (self.W - total) // 2
        y0 = 300
        self.tiles = [pygame.Rect(x0 + i * (TILE_W + GAP), y0, TILE_W, TILE_H) for i in range(len(GAMES))]
        self.buttons = [MotionButton(r, "", g.color, dwell=MENU_DWELL, threshold=0.10) for r, g in zip(self.tiles, GAMES)]
        self._icons: dict[int, pygame.Surface] = {}
        self._btn_no, self._btn_yes = side_buttons(self.W, self.H, ("NO", gfx.GREEN), ("QUIT", gfx.RED))
        self._confirm_t = 0.0

    def enter(self) -> None:
        self.confirm_quit = False
        self.t = 0.0
        for b in self.buttons:
            b.reset()

    def icon(self, i: int) -> pygame.Surface:
        surf = self._icons.get(i)
        if surf is None:
            surf = pygame.Surface((220, 220), pygame.SRCALPHA)
            GAMES[i].draw_icon(surf, (110, 110), 180)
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
        elif action == Action.CONFIRM:
            self.start(self.selected)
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

    def start(self, index: int) -> None:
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
        if self.confirm_quit or not self.app.config.menu_motion_select or self.t < 1.0:
            return
        for i, btn in enumerate(self.buttons):
            if self.app.debug:
                self.debug_zones.append((btn.rect, self.app.tracker.get_zone_motion(btn.rect)))
            if btn.update(self.app.tracker, dt):
                self.selected = i
                self.start(i)
                return
            if btn.progress > 0.25:
                self.selected = i

    # -------------------------------------------------------------- draw
    def draw(self, surface: pygame.Surface) -> None:
        cx = self.W // 2
        wave = math.sin(self.t * 2) * 8
        gfx.draw_text(surface, "CAMCRAZE", 170, (cx, 130 + wave), gfx.YELLOW, outline=8)
        gfx.draw_text(surface, "Move your body – play with the camera!", 52, (cx, 235), gfx.WHITE)
        hs = self.app.highscores
        for i, (rect, game) in enumerate(zip(self.tiles, GAMES)):
            sel = i == self.selected
            r = rect.inflate(30, 30) if sel else rect
            gfx.panel(surface, r, (*gfx.DARK, 215 if sel else 170), 32, 10 if sel else 5,
                      game.color if sel else (180, 180, 190))
            icon = self.icon(i)
            surface.blit(icon, icon.get_rect(center=(r.centerx, r.top + 140)))
            size = 56
            while size > 30 and gfx.font(size).size(game.title)[0] + 2 * (size // 18) > r.w - 36:
                size -= 2
            gfx.draw_text(surface, game.title, size, (r.centerx, r.top + 280), game.color if sel else gfx.WHITE)
            gfx.draw_text(surface, game.subtitle, 30, (r.centerx, r.top + 330), (210, 210, 220))
            if game.has_score:
                gfx.draw_text(surface, f"BEST {hs.best(game.key)}", 40, (r.centerx, r.bottom - 45), gfx.YELLOW)
            else:
                gfx.draw_text(surface, "FREE PLAY", 40, (r.centerx, r.bottom - 45), gfx.CYAN)
            btn = self.buttons[i]
            if btn.progress > 0:
                gfx.progress_ring(surface, (r.centerx, r.top + 140), 115, btn.progress, gfx.YELLOW, 14)
        hint = "D-pad/arrows: choose   A/Enter: play   Start+Select: quit"
        if self.app.config.menu_motion_select:
            hint = "Wave over a game to start it   ·   " + hint
        gfx.draw_text(surface, hint, 38, (cx, self.H - 120), (230, 230, 230))
        if self.app.camera.is_dummy:
            gfx.draw_text(surface, "No webcam found – mouse simulation mode (move the mouse = move your hand)",
                          36, (cx, self.H - 60), gfx.ORANGE)
        if self.confirm_quit:
            gfx.panel(surface, (cx - 520, 380, 1040, 320), (0, 0, 0, 220), 36, 6, gfx.RED)
            gfx.draw_text(surface, "Quit CamCraze?", 100, (cx, 490), gfx.WHITE)
            gfx.draw_text(surface, "A: Yes    B: No", 64, (cx, 610), gfx.YELLOW)
            if self._confirm_t > 0.8:
                self._btn_no.draw(surface)
                self._btn_yes.draw(surface)
