"""Shared frame for all games: intro/countdown, pause, HUD, game over, highscores."""

from __future__ import annotations

import pygame

from ..engine import gfx
from ..engine.events import outcome_for
from ..engine.input import Action
from ..engine.widgets import MotionButton
from ..scene import Scene

INTRO_TIME = 4.0  # instructions + 3-2-1
OVER_INPUT_DELAY = 1.2
PAUSE_INPUT_DELAY = 0.8


def side_buttons(w: int, h: int, left: tuple, right: tuple) -> tuple[MotionButton, MotionButton]:
    """Two motion buttons at the left/right screen edge at chest height – where hands
    reach naturally and away from the two-hand "back" gesture zones at the top."""
    bw, bh = 280, 260
    y = int(h * 0.42)
    return (MotionButton((30, y, bw, bh), left[0], left[1], dwell=1.2),
            MotionButton((w - 30 - bw, y, bw, bh), right[0], right[1], dwell=1.2))


class BaseGame(Scene):
    key = "base"
    title = "Game"
    subtitle = ""
    color = gfx.CYAN
    instructions: list[str] = []
    has_score = True
    max_lives = 0  # 0 = no lives
    round_time = 0.0  # 0 = no time limit
    pausable = True

    def __init__(self, app):
        super().__init__(app)
        self.state = "intro"
        self.state_time = 0.0
        self.score = 0
        self.lives = self.max_lives
        self.time_left = self.round_time
        self.elapsed = 0.0
        self.end_reason = ""
        self.rank: int | None = None
        self.best = 0
        self.particles = gfx.ParticleSystem()
        self.texts = gfx.FloatingTexts()
        self.flash = 0.0
        self.flash_color = gfx.RED
        self._last_count = None
        self._btn_again, self._btn_menu = side_buttons(self.W, self.H, ("AGAIN", gfx.GREEN), ("MENU", gfx.ORANGE))
        self._btn_resume, self._btn_quit = side_buttons(self.W, self.H, ("RESUME", gfx.GREEN), ("MENU", gfx.ORANGE))

    # ------------------------------------------------------------ hooks
    def reset(self) -> None:
        """Reset game state for a new round (before the intro)."""

    def start_round(self) -> None:
        """Called after the countdown."""

    def update_play(self, dt: float) -> None:
        pass

    def draw_play(self, surface: pygame.Surface) -> None:
        pass

    def on_game_action(self, action: Action) -> bool:
        """Game specific actions while playing. True = consumed."""
        return False

    #: extra hold-time factor for the back gesture while playing (games with lots of
    #: arm-waving above the head, like Freeze Dance, use a larger value)
    back_gesture_play_factor = 1.0

    def hand_rate(self) -> float:
        # while playing, hands only matter for the "both hands up" pause gesture
        return 5.0 if self.state == "play" else 30.0

    def back_gesture(self) -> tuple[str, float] | None:
        if self.state == "play":
            return ("PAUSE", self.back_gesture_play_factor) if self.pausable else None
        return "MENU", 1.0

    @staticmethod
    def draw_icon(surface: pygame.Surface, center, size: int) -> None:
        pygame.draw.circle(surface, gfx.WHITE, center, size // 3)

    # --------------------------------------------------------- lifecycle
    def enter(self) -> None:
        self.restart()

    def exit(self) -> None:
        self.app.sound.stop_music()

    def restart(self) -> None:
        self.score = 0
        self.lives = self.max_lives
        self.time_left = self.round_time
        self.elapsed = 0.0
        self.rank = None
        self.end_reason = ""
        self.flash = 0.0
        self.particles.clear()
        self.texts.clear()
        self.best = self.app.highscores.best(self.key)
        self._last_count = None
        self.reset()
        self.set_state("intro")

    def set_state(self, state: str) -> None:
        self.state = state
        self.state_time = 0.0
        for btn in (self._btn_again, self._btn_menu, self._btn_resume, self._btn_quit):
            btn.reset()

    def end_round(self, reason: str = "GAME OVER") -> None:
        if self.state == "over":
            return
        self.end_reason = reason
        self.app.sound.stop_music()
        if self.has_score:
            self.rank = self.app.highscores.submit(self.key, self.score)
            self.app.sound.play("fanfare" if self.rank == 1 else "buzz")
        else:
            self.app.sound.play("fanfare")
        self.set_state("over")
        self.app.events.emit("game_over", game=self.key, title=self.title, score=self.score, rank=self.rank,
                             best=self.app.highscores.best(self.key), outcome=outcome_for(self.rank, self.has_score),
                             reason=reason)

    def lose_life(self, x: float | None = None, y: float | None = None) -> None:
        self.lives -= 1
        self.flash = 0.5
        self.flash_color = gfx.RED
        if x is not None and y is not None:
            self.texts.add("-1", x, y, gfx.RED, 90)
        if self.lives > 0:
            self.app.events.emit("life_lost", game=self.key, lives=self.lives)
        if self.lives <= 0:
            self.end_round("OUT OF LIVES")

    def add_score(self, points: int, x: float | None = None, y: float | None = None, color=gfx.YELLOW) -> None:
        self.score += points
        if x is not None and y is not None:
            self.texts.add(f"+{points}", x, y, color)

    # ------------------------------------------------------------- input
    def handle_action(self, action: Action) -> None:
        st = self.state
        if st == "intro":
            if action == Action.CONFIRM:
                self.state_time = INTRO_TIME - 0.01
            elif action == Action.BACK:
                self.app.go_to_menu()
        elif st == "play":
            if action in (Action.PAUSE, Action.BACK) and self.pausable:
                self.set_state("paused")
                self.app.sound.pause_music()
                self.app.sound.play("click")
            else:
                self.on_game_action(action)
        elif st == "paused":
            if action in (Action.CONFIRM, Action.PAUSE):
                self.set_state("play")
                self.app.sound.resume_music()
            elif action == Action.BACK:
                self.app.go_to_menu()
        elif st == "over" and self.state_time > OVER_INPUT_DELAY * 0.5:
            if action == Action.CONFIRM:
                self.app.sound.play("click")
                self.restart()
            elif action == Action.BACK:
                self.app.go_to_menu()

    # ------------------------------------------------------------ update
    def update(self, dt: float) -> None:
        self.state_time += dt
        self.flash = max(0.0, self.flash - dt)
        self.particles.update(dt)
        self.texts.update(dt)
        if self.state == "intro":
            remaining = INTRO_TIME - self.state_time
            count = int(remaining) + 1 if remaining > 0 else 0
            if count != self._last_count and 0 < count <= 3:
                self.app.sound.play("beep")
            self._last_count = count
            if remaining <= 0:
                self.app.sound.play("go")
                self.texts.add("GO!", self.W / 2, self.H / 2, gfx.GREEN, 200, 0.8)
                self.set_state("play")
                self.start_round()
                self.app.events.emit("game_start", game=self.key, title=self.title)
        elif self.state == "play":
            self.elapsed += dt
            if self.round_time > 0:
                self.time_left = max(0.0, self.time_left - dt)
            self.update_play(dt)
            if self.round_time > 0 and self.time_left <= 0 and self.state == "play":
                self.end_round("TIME'S UP")
        elif self.state == "paused" and self.state_time > PAUSE_INPUT_DELAY:
            tracker = self.app.tracker
            if self._btn_resume.update(tracker, dt):
                self.set_state("play")
                self.app.sound.resume_music()
                self.app.sound.play("click")
            elif self._btn_quit.update(tracker, dt):
                self.app.go_to_menu()
        elif self.state == "over" and self.state_time > OVER_INPUT_DELAY:
            tracker = self.app.tracker
            if self._btn_again.update(tracker, dt):
                self.app.sound.play("click")
                self.restart()
            elif self._btn_menu.update(tracker, dt):
                self.app.go_to_menu()

    # -------------------------------------------------------------- draw
    def draw(self, surface: pygame.Surface) -> None:
        self.draw_play(surface)
        self.particles.draw(surface)
        self.texts.draw(surface)
        if self.state in ("play", "paused"):
            self.draw_hud(surface)
        if self.flash > 0:
            gfx.screen_border(surface, self.flash_color, int(20 + 60 * self.flash))
        if self.state == "intro":
            self._draw_intro(surface)
        elif self.state == "paused":
            self._draw_pause(surface)
        elif self.state == "over":
            self._draw_over(surface)

    def draw_hud(self, surface: pygame.Surface) -> None:
        if self.has_score:
            gfx.draw_text(surface, f"{self.score}", 110, (50, 30), gfx.YELLOW, anchor="topleft")
            gfx.draw_text(surface, f"BEST {max(self.best, self.score)}", 40, (56, 140), gfx.WHITE, anchor="topleft")
        if self.max_lives:
            gfx.draw_lives(surface, self.lives, self.max_lives, (self.W - 40, 40))
        if self.round_time > 0:
            t = int(self.time_left + 0.999)
            col = gfx.RED if t <= 10 else gfx.WHITE
            gfx.draw_text(surface, f"{t}", 100, (self.W // 2, 30), col, anchor="midtop")

    def _draw_intro(self, surface: pygame.Surface) -> None:
        cx = self.W // 2
        gfx.panel(surface, (cx - 700, 140, 1400, 560), (0, 0, 0, 170), 40, 6, self.color)
        gfx.draw_text(surface, self.title, 130, (cx, 240), self.color)
        y = 360
        for line in self.instructions:
            gfx.draw_text(surface, line, 54, (cx, y), gfx.WHITE)
            y += 70
        remaining = INTRO_TIME - self.state_time
        if remaining <= 3.0:
            n = int(remaining) + 1
            frac = remaining - int(remaining)
            gfx.draw_text(surface, str(n), int(220 + 120 * frac), (cx, 860), gfx.YELLOW)
        else:
            gfx.draw_text(surface, "A / ENTER: start now", 44, (cx, 860), (200, 200, 200))

    def _draw_pause(self, surface: pygame.Surface) -> None:
        cx, cy = self.W // 2, self.H // 2
        gfx.panel(surface, (cx - 500, cy - 220, 1000, 440), (0, 0, 0, 190), 40, 6, gfx.WHITE)
        gfx.draw_text(surface, "PAUSE", 150, (cx, cy - 80), gfx.WHITE)
        gfx.draw_text(surface, "A: Resume    B: Menu", 64, (cx, cy + 60), gfx.YELLOW)
        gfx.draw_text(surface, "or wave at a side button", 44, (cx, cy + 140), (220, 220, 220))
        if self.state_time > PAUSE_INPUT_DELAY:
            self._btn_resume.draw(surface)
            self._btn_quit.draw(surface)

    def _draw_over(self, surface: pygame.Surface) -> None:
        cx = self.W // 2
        gfx.panel(surface, (cx - 650, 330, 1300, 560), (0, 0, 0, 190), 40, 6, self.color)
        gfx.draw_text(surface, self.end_reason, 110, (cx, 430), self.color)
        if self.has_score:
            gfx.draw_text(surface, f"SCORE: {self.score}", 100, (cx, 560), gfx.YELLOW)
            if self.rank == 1:
                pulse = 1.0 + 0.08 * abs(((self.state_time * 2) % 2) - 1)
                gfx.draw_text(surface, "NEW HIGHSCORE!", int(80 * pulse), (cx, 670), gfx.GREEN)
            elif self.rank:
                gfx.draw_text(surface, f"Rank {self.rank} on the leaderboard", 60, (cx, 670), gfx.GREEN)
            else:
                gfx.draw_text(surface, f"Best: {self.app.highscores.best(self.key)}", 60, (cx, 670), gfx.WHITE)
        self.draw_over_extra(surface)
        gfx.draw_text(surface, "A: Play again    B: Menu", 56, (cx, 810), (220, 220, 220))
        if self.state_time > OVER_INPUT_DELAY:
            self._btn_again.draw(surface)
            self._btn_menu.draw(surface)

    def draw_over_extra(self, surface: pygame.Surface) -> None:
        pass
