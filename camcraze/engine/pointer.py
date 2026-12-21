"""Air click: the hand-tracking replacement for waving at buttons.

Hold the open hand still over a button (its ring fills halfway), then pinch
thumb and index finger and hold briefly (the ring fills up) – that is a click.

* every hand is tracked on its own: either hand can click, none blocks the other
* fists do not count (relaxed hands hanging at the side look like fists)
* after a click that hand has to open again before its next one
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pygame

from . import gfx

AIM_TIME = 0.4  # open hand held still this long arms a click ...
PINCH_TIME = 0.25  # ... and a pinch held this long fires it
STILL_PX = 70  # the hand may wobble this much while aiming
MATCH_PX = 260  # a hand in the next frame within this distance is the same hand


@dataclass
class Track:
    pos: tuple[float, float]
    hand: object = None
    anchor: tuple[float, float] | None = None
    aim: float = 0.0
    pinch: float = 0.0
    need_open: bool = False

    @property
    def progress(self) -> float:
        return 0.5 * min(1.0, self.aim / AIM_TIME) + 0.5 * min(1.0, self.pinch / PINCH_TIME)

    @property
    def point(self) -> tuple[float, float]:
        return self.anchor or self.pos

    def update(self, hand, dt: float) -> tuple[float, float] | None:
        """Advances this hand; returns the click position when it clicks."""
        self.hand, self.pos = hand, (hand.x, hand.y)
        if not hand.grab:
            self.need_open = False
            self.pinch = 0.0
            if self.anchor is None or math.dist(self.anchor, self.pos) > STILL_PX:
                self.anchor, self.aim = self.pos, 0.0
            else:
                self.aim += dt
            return None
        if self.need_open or hand.fist or self.aim < AIM_TIME:  # fist, or closed before aiming
            self.aim = self.pinch = 0.0
            self.anchor = None
            return None
        self.pinch += dt
        if self.pinch < PINCH_TIME:
            return None
        click = self.anchor
        self.aim = self.pinch = 0.0
        self.anchor = None
        self.need_open = True
        return click


class HandPointer:
    def __init__(self, source=None):
        self.source = source
        self.hands: list = []
        self.tracks: list[Track] = []
        self.click: tuple[float, float] | None = None

    @property
    def active(self) -> bool:
        return self.source is not None

    def update(self, dt: float) -> None:
        self.click = None
        self.hands = self.source.get_hands() if self.source is not None else []
        # match this frame's hands to the known ones (nearest first), new hands get a new track
        pairs = sorted((math.dist(t.pos, (h.x, h.y)), ti, hi) for ti, t in enumerate(self.tracks)
                       for hi, h in enumerate(self.hands))
        used_t, used_h, matched = set(), set(), []
        for d, ti, hi in pairs:
            if d <= MATCH_PX and ti not in used_t and hi not in used_h:
                used_t.add(ti)
                used_h.add(hi)
                matched.append((self.tracks[ti], self.hands[hi]))
        matched += [(Track((h.x, h.y)), h) for hi, h in enumerate(self.hands) if hi not in used_h]
        self.tracks = []
        for track, hand in matched:
            click = track.update(hand, dt)
            if click is not None and self.click is None:
                self.click = click
            self.tracks.append(track)

    @property
    def primary(self) -> Track | None:
        """The hand that is furthest in a click – or the raised one."""
        if not self.tracks:
            return None
        return max(self.tracks, key=lambda t: (t.progress, -t.pos[1]))

    @property
    def pos(self) -> tuple[float, float] | None:
        t = self.primary
        return t.pos if t else None

    def over(self, rect) -> bool:
        """The primary hand is over ``rect`` (for highlighting a selection)."""
        t = self.primary
        return t is not None and pygame.Rect(rect).collidepoint(t.point)

    def progress_at(self, rect) -> float:
        r = pygame.Rect(rect)
        return max((t.progress for t in self.tracks if r.collidepoint(t.point)), default=0.0)

    def clicked(self, rect) -> bool:
        return self.click is not None and pygame.Rect(rect).collidepoint(self.click)

    def draw(self, surface: pygame.Surface) -> None:
        for t in self.tracks:
            pos = (int(t.pos[0]), int(t.pos[1]))
            pinching = t.hand is not None and t.hand.grab and not t.hand.fist
            color = gfx.YELLOW if pinching else gfx.WHITE
            pygame.draw.circle(surface, color, pos, 38, 6)
            pygame.draw.circle(surface, color, pos, 8)
            if t.progress > 0:
                gfx.progress_ring(surface, pos, 52, t.progress, gfx.YELLOW, 8)
