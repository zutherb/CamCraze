"""Air click: the hand-tracking replacement for waving at buttons.

Hold the open hand still over a button (the ring fills halfway), then pinch
thumb and index finger and hold briefly (the ring fills up) – that is a click.

* fists do not count (relaxed hands hanging at the side look like fists)
* the raised hand is followed; with two hands the same one stays in control
* after a click the hand has to open again before the next one
"""

from __future__ import annotations

import math

import pygame

from . import gfx

AIM_TIME = 0.4  # open hand held still this long arms a click ...
PINCH_TIME = 0.25  # ... and a pinch held this long fires it
STILL_PX = 70  # the hand may wobble this much while aiming


class HandPointer:
    def __init__(self, source=None):
        self.source = source
        self.hands: list = []
        self.click: tuple[float, float] | None = None
        self._reset()

    @property
    def active(self) -> bool:
        return self.source is not None

    def _reset(self) -> None:
        self.pos: tuple[float, float] | None = None
        self.anchor: tuple[float, float] | None = None
        self.aim = 0.0
        self.pinch = 0.0
        self.need_open = False

    def _pick(self, hands):
        if self.pos is not None:  # keep following the same hand
            px, py = self.pos
            return min(hands, key=lambda h: (h.x - px) ** 2 + (h.y - py) ** 2)
        return min(hands, key=lambda h: h.y)  # the raised one, not one hanging at the side

    def update(self, dt: float) -> None:
        self.click = None
        self.hands = self.source.get_hands() if self.source is not None else []
        if not self.hands:
            self._reset()
            return
        hand = self._pick(self.hands)
        self.pos = (hand.x, hand.y)
        if not hand.grab:
            self.need_open = False
            self.pinch = 0.0
            if self.anchor is None or math.dist(self.anchor, self.pos) > STILL_PX:
                self.anchor, self.aim = self.pos, 0.0
            else:
                self.aim += dt
            return
        if self.need_open or hand.fist or self.aim < AIM_TIME:  # fist, or closed before aiming
            self.aim = self.pinch = 0.0
            self.anchor = None
            return
        self.pinch += dt
        if self.pinch >= PINCH_TIME:
            self.click = self.anchor
            self.aim = self.pinch = 0.0
            self.anchor = None
            self.need_open = True

    @property
    def progress(self) -> float:
        return 0.5 * min(1.0, self.aim / AIM_TIME) + 0.5 * min(1.0, self.pinch / PINCH_TIME)

    def over(self, rect) -> bool:
        point = self.anchor or self.pos
        return point is not None and pygame.Rect(rect).collidepoint(point)

    def progress_at(self, rect) -> float:
        return self.progress if self.over(rect) else 0.0

    def clicked(self, rect) -> bool:
        return self.click is not None and pygame.Rect(rect).collidepoint(self.click)

    def draw(self, surface: pygame.Surface) -> None:
        for hand in self.hands:
            pos = (int(hand.x), int(hand.y))
            mine = self.pos is not None and (hand.x, hand.y) == self.pos
            color = gfx.YELLOW if hand.grab and not hand.fist else gfx.WHITE
            if not mine:
                pygame.draw.circle(surface, (150, 150, 160), pos, 22, 4)
                continue
            pygame.draw.circle(surface, color, pos, 38, 6)
            pygame.draw.circle(surface, color, pos, 8)
            if self.progress > 0:
                gfx.progress_ring(surface, pos, 52, self.progress, gfx.YELLOW, 8)
