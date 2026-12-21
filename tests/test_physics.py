"""Pure game physics and timing logic."""

from __future__ import annotations

import random

import pytest

from camcraze.games.freeze_dance import (
    CAUGHT, DANCE, FREEZE, WARN, WARN_TIME, PhaseMachine, freeze_duration, freeze_threshold,
)
from camcraze.games.fruit_slice import GRAVITY, combo_multiplier
from camcraze.games.goal_keeper import WINDOW_START, Shot, flight_time, make_zones, projection
from camcraze.games.keepy_uppy import (
    BOOST_VY, MAX_FALL_SPEED, Balloon, hit_balloon, step_balloon, touches_floor,
)
from camcraze.games.physics import Body, apex_height, bounce_walls, launch_velocity


def simulate(body: Body, gravity: float, seconds: float, dt: float = 1 / 240):
    path = []
    for _ in range(int(seconds / dt)):
        body.step(dt, gravity)
        path.append((body.x, body.y))
    return path


# ------------------------------------------------------------------ projectiles
def test_launch_velocity_reaches_apex_and_target():
    x0, y0, apex, target = 300.0, 1150.0, 250.0, 1400.0
    vx, vy = launch_velocity(x0, y0, apex, target, GRAVITY)
    assert vy < 0
    assert apex_height(y0, vy, GRAVITY) == pytest.approx(apex)
    path = simulate(Body(x0, y0, vx, vy), GRAVITY, 2 * -vy / GRAVITY)
    min_y = min(p[1] for p in path)
    assert min_y == pytest.approx(apex, abs=5)
    assert path[-1][0] == pytest.approx(target, abs=10)
    assert path[-1][1] == pytest.approx(y0, abs=10)


def test_body_step_gravity_and_drag():
    b = Body(0, 0, 100, 0)
    b.step(1.0, gravity=10)
    assert (b.vy, b.y) == (10, 10)  # semi-implicit Euler
    d = Body(0, 0, 100, 0)
    d.step(0.5, drag=2.0)
    assert d.vx < 100


def test_spin_wraps_angle():
    b = Body(0, 0, spin=720)
    b.step(0.75)
    assert 0 <= b.angle < 360


def test_bounce_walls():
    b = Body(-5, 500, -300, 0, radius=50)
    assert bounce_walls(b, 1920)
    assert b.x == 50 and b.vx > 0
    b = Body(1900, 500, 300, 0, radius=50)
    assert bounce_walls(b, 1920)
    assert b.x == 1870 and b.vx < 0
    b = Body(500, 10, 0, -200, radius=50)
    assert bounce_walls(b, 1920)
    assert b.vy > 0
    assert not bounce_walls(Body(500, 500, radius=50), 1920)


def test_combo_multiplier():
    assert [combo_multiplier(c) for c in range(1, 12)] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5]


# ------------------------------------------------------------------ balloons
def test_balloon_falls_gently_with_terminal_speed():
    b = Balloon(Body(960, 100, 0, 0, 95), (255, 0, 0))
    for _ in range(600):
        step_balloon(b, 1 / 60, 1920)
    assert b.body.vy <= MAX_FALL_SPEED + 1e-6
    assert b.body.y > 100


def test_balloon_takes_a_while_to_reach_the_floor():
    b = Balloon(Body(960, 270, 0, 0, 95), (255, 0, 0))
    t = 0.0
    while not touches_floor(b, 1080):
        step_balloon(b, 1 / 60, 1920)
        t += 1 / 60
    assert t > 2.0  # floaty enough to react to


def test_hit_balloon_pushes_up_and_sideways():
    b = Balloon(Body(960, 800, 0, 300, 95), (255, 0, 0))
    hit_balloon(b, (1.0, 0.0), random.Random(1))
    assert b.body.vy <= BOOST_VY
    assert b.body.vx > 200
    assert b.cooldown > 0
    hit_balloon(b, (-1.0, -1.0), random.Random(1))
    assert b.body.vx < 0
    assert b.body.vy < BOOST_VY  # upward motion gives an extra push


def test_balloon_stays_inside_walls():
    b = Balloon(Body(100, 500, -2000, 0, 95), (255, 0, 0))
    for _ in range(120):
        step_balloon(b, 1 / 60, 1920)
        assert b.body.radius - 1e-6 <= b.body.x <= 1920 - b.body.radius + 1e-6


# ------------------------------------------------------------------ goal keeper
def test_projection_monotonic_and_accelerating():
    values = [projection(i / 20) for i in range(21)]
    assert values[0] == pytest.approx(0.0)
    assert values[-1] == pytest.approx(1.0)
    assert all(b > a for a, b in zip(values, values[1:]))
    steps = [b - a for a, b in zip(values, values[1:])]
    assert steps[-1] > steps[0] * 5  # perspective: grows quickly at the end
    assert projection(-1) == 0.0 and projection(2) == 1.0


def test_flight_time_gets_shorter_but_has_floor():
    times = [flight_time(level) for level in range(30)]
    assert all(b <= a for a, b in zip(times, times[1:]))
    assert min(times) >= 0.95


def test_zones_fit_screen_and_do_not_overlap():
    zones = make_zones(1920, 1080)
    assert 6 <= len(zones) <= 9
    for z in zones:
        assert z.left >= 0 and z.top >= 0 and z.right <= 1920 and z.bottom <= 1080
    for i, a in enumerate(zones):
        for b in zones[i + 1:]:
            assert not a.colliderect(b)
    centre = (960, 540)
    assert not any(z.collidepoint(centre) for z in zones)


def test_shot_window_and_miss():
    s = Shot(zone=0, duration=1.0)
    s.age = WINDOW_START - 0.05
    assert not s.in_window()
    s.age = 0.95
    assert s.in_window() and not s.missed()
    s.age = 1.5
    assert s.missed() and not s.in_window()


# ------------------------------------------------------------------ freeze dance
def test_phase_machine_cycle():
    m = PhaseMachine(random.Random(0))
    assert m.phase == DANCE
    seen = []
    for _ in range(int(40 / 0.05)):
        seen += m.update(0.05)
    assert seen[:4] == [WARN, FREEZE, "survived", DANCE]
    assert m.round >= 2


def test_warn_phase_is_one_and_a_half_seconds():
    m = PhaseMachine(random.Random(0))
    m.update(m.duration + 1e-6)
    assert m.phase == WARN
    m.update(WARN_TIME - 0.01)
    assert m.phase == WARN
    m.update(0.02)
    assert m.phase == FREEZE


def test_catch_only_during_freeze():
    m = PhaseMachine(random.Random(0))
    m.catch()
    assert m.phase == DANCE
    m.update(m.duration + WARN_TIME + 0.01)
    assert m.phase == FREEZE
    m.catch()
    assert m.phase == CAUGHT
    events = m.update(5.0)
    assert DANCE in events and "survived" not in events


def test_rounds_get_harder():
    assert freeze_threshold(5) < freeze_threshold(0)
    assert freeze_threshold(100) >= 0.008
    assert freeze_duration(5) > freeze_duration(0)
