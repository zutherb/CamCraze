"""Game registry – the menu shows the games in this order."""

from .base import BaseGame
from .block_storm import BlockStorm
from .freeze_dance import FreezeDance
from .fruit_slice import FruitSlice
from .fun_mirror import FunMirror
from .goal_keeper import GoalKeeper
from .keepy_uppy import KeepyUppy
from .punch_pads import PunchPads
from .star_catcher import StarCatcher
from .turbo_runner import TurboRunner
from .wall_rush import WallRush

GAMES: list[type[BaseGame]] = [FruitSlice, KeepyUppy, FreezeDance, GoalKeeper, FunMirror,
                               PunchPads, StarCatcher, TurboRunner, WallRush, BlockStorm]
GAMES_BY_KEY = {g.key: g for g in GAMES}

__all__ = ["BaseGame", "GAMES", "GAMES_BY_KEY", "FruitSlice", "KeepyUppy", "FreezeDance", "GoalKeeper", "FunMirror",
           "PunchPads", "StarCatcher", "TurboRunner", "WallRush", "BlockStorm"]
