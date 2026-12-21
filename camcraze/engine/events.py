"""Game events for optional integrations (e.g. a robot that cheers along).

The games only *emit* events; they never know who listens. Listeners must be
fast and must not raise – slow work belongs on their own thread.

Event types and their data:

``app_start``   –
``app_quit``    –
``game_start``  game, title
``life_lost``   game, lives
``game_over``   game, title, score, rank, best, outcome, reason
                outcome: "highscore" (new best), "good" (made the top list),
                "lose" (no entry) or "done" (games without a score)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GameEvent:
    type: str
    data: dict = field(default_factory=dict)


Listener = Callable[[GameEvent], None]


class EventBus:
    def __init__(self) -> None:
        self._listeners: list[Listener] = []

    def subscribe(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def emit(self, type_: str, **data) -> GameEvent:
        event = GameEvent(type_, data)
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception:  # an integration must never break the game
                log.exception("Event listener failed for %s", type_)
        return event


def outcome_for(rank: int | None, has_score: bool) -> str:
    if not has_score:
        return "done"
    if rank == 1:
        return "highscore"
    if rank:
        return "good"
    return "lose"
