"""Pure physics helpers (no pygame) – easy to test."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Body:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    radius: float = 50.0
    angle: float = 0.0
    spin: float = 0.0

    def step(self, dt: float, gravity: float = 0.0, drag: float = 0.0) -> None:
        """Semi-implicit Euler integration with linear air drag."""
        self.vy += gravity * dt
        if drag > 0:
            f = math.exp(-drag * dt)
            self.vx *= f
            self.vy *= f
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.angle = (self.angle + self.spin * dt) % 360.0


def launch_velocity(x0: float, y0: float, apex_y: float, target_x: float, gravity: float) -> tuple[float, float]:
    """Initial velocity for a throw that peaks at ``apex_y`` and comes back down
    to height ``y0`` at ``target_x`` (y grows downwards)."""
    h = max(1.0, y0 - apex_y)
    vy = -math.sqrt(2.0 * gravity * h)
    flight = 2.0 * -vy / gravity
    vx = (target_x - x0) / flight
    return vx, vy


def apex_height(y0: float, vy: float, gravity: float) -> float:
    """y coordinate of the apex."""
    return y0 - vy * vy / (2.0 * gravity)


def bounce_walls(body: Body, width: float, restitution: float = 0.8, ceiling: bool = True) -> bool:
    """Reflects off left/right walls and optionally the ceiling. True on contact."""
    hit = False
    if body.x - body.radius < 0:
        body.x = body.radius
        body.vx = abs(body.vx) * restitution
        hit = True
    elif body.x + body.radius > width:
        body.x = width - body.radius
        body.vx = -abs(body.vx) * restitution
        hit = True
    if ceiling and body.y - body.radius < 0:
        body.y = body.radius
        body.vy = abs(body.vy) * restitution
        hit = True
    return hit
