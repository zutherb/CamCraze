"""One Euro filter (Casiez, Roussel, Vogel, CHI 2012) for jittery pointer input.

Strong smoothing while the hand rests (no jitter), little lag when it moves fast:
the cut-off frequency rises with the speed.
"""

from __future__ import annotations

import math


class OneEuro:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x: float | None = None
        self.dx = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, value: float, dt: float) -> float:
        if self.x is None or dt <= 0:
            self.x = value
            return value
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx += a_d * ((value - self.x) / dt - self.dx)
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        self.x += self._alpha(cutoff, dt) * (value - self.x)
        return self.x
