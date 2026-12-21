"""Game logic driven by a FakeTracker inside a real (headless) App."""

from __future__ import annotations

import random

import numpy as np
import pytest

from camcraze.engine.input import Action
from camcraze.games import GAMES, FreezeDance, FruitSlice, FunMirror, GoalKeeper, KeepyUppy
from camcraze.games import freeze_dance as fd
from camcraze.games.fun_mirror import EFFECT_NAMES, Bulge, kaleidoscope, pop_art, symmetry

from .conftest import run_frames


def start(app, cls):
    app.start_game(cls)
    game = app.scene
    game.handle_action(Action.CONFIRM)  # skip intro
    game.update(1 / 60)
    assert game.state == "play"
    return game


# ---------------------------------------------------------------- generic
@pytest.mark.parametrize("cls", GAMES, ids=lambda c: c.key)
def test_every_game_survives_long_random_play(app, fake_tracker, cls):
    game = start(app, cls)
    rng = random.Random(42)
    surface = app.display.begin()
    for i in range(60 * 90):
        if i % 30 == 0:
            fake_tracker.value = rng.choice([0.0, 0.0, 0.05, 0.3, 0.8])
            fake_tracker.global_value = fake_tracker.value / 4
            fake_tracker.vector = (rng.uniform(-1, 1), rng.uniform(-1, 1))
        game.update(1 / 60)
        if i % 20 == 0:
            game.draw(surface)
        if game.state == "over":
            game.handle_action(Action.CONFIRM)  # play again
            game.update(1 / 60)
    frame = np.zeros((360, 640, 3), np.uint8)
    out = game.process_background(frame)
    assert out.shape == frame.shape


@pytest.mark.parametrize("cls", GAMES, ids=lambda c: c.key)
def test_pause_and_back_to_menu(app, cls):
    game = start(app, cls)
    game.handle_action(Action.PAUSE)
    assert game.state == "paused"
    game.handle_action(Action.CONFIRM)
    assert game.state == "play"
    game.handle_action(Action.BACK)
    game.handle_action(Action.BACK)
    assert app.scene is app.menu


def test_start_select_returns_to_menu_and_quits_from_menu(app):
    start(app, FruitSlice)
    app.dispatch(Action.MENU)
    assert app.scene is app.menu
    app.dispatch(Action.MENU)
    assert not app.running


def test_menu_navigation_starts_selected_game(app):
    menu = app.menu
    menu.handle_action(Action.RIGHT)
    menu.handle_action(Action.RIGHT)
    menu.handle_action(Action.CONFIRM)
    assert isinstance(app.scene, GAMES[2])


def test_menu_back_asks_before_quitting(app):
    app.menu.handle_action(Action.BACK)
    assert app.running and app.menu.confirm_quit
    app.menu.handle_action(Action.BACK)
    assert not app.menu.confirm_quit
    app.menu.handle_action(Action.BACK)
    app.menu.handle_action(Action.CONFIRM)
    assert not app.running


def test_full_app_step_renders(app):
    for _ in range(5):
        app.step(1 / 60)
    app.debug = True
    start(app, GoalKeeper)
    for _ in range(5):
        app.step(1 / 60)


# ---------------------------------------------------------------- fruit
def test_fruit_is_sliced_by_motion(app, fake_tracker):
    game = start(app, FruitSlice)
    game.spawn_timer = 999
    fruit = game.spawn_one(bomb=False)
    fruit.body.y, fruit.body.vy = 500, 0
    fruit.age = 1.0
    fake_tracker.value = 0.0
    game.update(1 / 60)
    assert fruit in game.flyers and game.score == 0
    fake_tracker.value = 0.5
    fake_tracker.vector = (1.0, 0.0)
    game.update(1 / 60)
    assert fruit not in game.flyers
    assert game.score == fruit.kind.points
    assert len(game.halves) == 2


def test_fruit_combo_increases_points(app, fake_tracker):
    game = start(app, FruitSlice)
    game.spawn_timer = 999
    fake_tracker.value = 0.0
    for _ in range(4):
        f = game.spawn_one(False)
        f.body.y, f.body.vy, f.age = 500, 0, 1.0
    game.update(1 / 60)
    fake_tracker.value = 0.9
    game.update(1 / 60)
    assert game.combo == 4
    assert game.best_combo == 4
    assert game.score > sum(k.points for k in game.kinds) * 0  # sanity
    assert game.score >= 4 * 10


def test_bomb_costs_a_life_and_three_end_the_round(app, fake_tracker):
    game = start(app, FruitSlice)
    game.spawn_timer = 999
    fake_tracker.value = 0.9
    for expected in (2, 1, 0):
        bomb = game.spawn_one(bomb=True)
        bomb.body.y, bomb.body.vy, bomb.age = 500, 0, 1.0
        game.update(1 / 60)
        assert game.lives == expected
    assert game.state == "over"


def test_fruit_round_ends_after_60_seconds(app, fake_tracker):
    game = start(app, FruitSlice)
    fake_tracker.value = 0.0
    run_frames(app, 61)
    assert game.state == "over"
    assert game.end_reason == "TIME'S UP"


def test_highscore_is_saved(app, fake_tracker):
    game = start(app, FruitSlice)
    game.score = 123
    game.end_round()
    assert app.highscores.best("fruit_slice") == 123
    assert app.highscores.path.exists()
    assert game.rank == 1


# ---------------------------------------------------------------- balloons
def test_balloon_round_ends_when_it_touches_the_floor(app, fake_tracker):
    game = start(app, KeepyUppy)
    fake_tracker.value = 0.0
    run_frames(app, 15)
    assert game.state == "over"
    assert game.contacts == 0


def test_balloon_can_be_kept_up_and_more_balloons_join(app, fake_tracker):
    game = start(app, KeepyUppy)

    def keep_up():
        fake_tracker.hot = [b.hitbox() for b in game.balloons if b.body.y > 600]

    for _ in range(60 * 50):
        keep_up()
        game.update(1 / 60)
    assert game.state == "play"
    assert game.contacts > 5
    assert len(game.balloons) == 3
    assert game.score >= int(game.elapsed * 10)


# ---------------------------------------------------------------- freeze dance
def _skip_to_phase(game, phase):
    for _ in range(60 * 30):
        if game.machine.phase == phase:
            return
        game.update(1 / 60)
    raise AssertionError(f"phase {phase} not reached")


def test_freeze_dance_catches_movement(app, fake_tracker):
    game = start(app, FreezeDance)
    fake_tracker.global_value = 0.2
    _skip_to_phase(game, fd.FREEZE)
    run_frames(app, 1.0)
    assert game.lives == 2
    assert game.machine.phase == fd.CAUGHT


def test_freeze_dance_rewards_standing_still(app, fake_tracker):
    game = start(app, FreezeDance)
    fake_tracker.global_value = 0.2
    _skip_to_phase(game, fd.WARN)
    dance_score = game.score
    assert dance_score > 0  # dancing earns points
    fake_tracker.global_value = 0.0
    _skip_to_phase(game, fd.FREEZE)
    _skip_to_phase(game, fd.DANCE)
    assert game.lives == 3
    assert game.survived == 1
    assert game.score >= dance_score + 100


def test_freeze_grace_period_allows_reaction(app, fake_tracker):
    game = start(app, FreezeDance)
    fake_tracker.global_value = 0.3
    _skip_to_phase(game, fd.FREEZE)
    run_frames(app, fd.FREEZE_GRACE * 0.5)
    assert game.lives == 3


# ---------------------------------------------------------------- goal keeper
def test_goal_keeper_save_and_goal(app, fake_tracker):
    game = start(app, GoalKeeper)
    game.spawn_timer = 999
    fake_tracker.value = 0.0
    shot = game.spawn()
    fake_tracker.hot = [tuple(game.zones[shot.zone])]
    # moving in the zone too early does not count
    run_frames(app, shot.duration * 0.5)
    assert not shot.saved
    run_frames(app, shot.duration * 0.4)
    assert shot.saved and game.saves == 1 and game.score > 0

    fake_tracker.hot = []
    shot2 = game.spawn()
    run_frames(app, shot2.duration + 0.5)
    assert game.lives == 2


def test_goal_keeper_only_the_targeted_zone_counts(app, fake_tracker):
    game = start(app, GoalKeeper)
    game.spawn_timer = 999
    shot = game.spawn()
    other = (shot.zone + 1) % len(game.zones)
    fake_tracker.hot = [tuple(game.zones[other])]
    run_frames(app, shot.duration + 0.5)
    assert not shot.saved
    assert game.lives == 2


def test_goal_keeper_gets_faster(app, fake_tracker):
    game = start(app, GoalKeeper)
    first = game.spawn().duration
    game.saves, game.level = 30, 10
    assert game.max_concurrent() == 3
    later = [game.spawn() for _ in range(3)]
    assert min(s.duration for s in later if s) < first


# ---------------------------------------------------------------- fun mirror
def _frame():
    rng = np.random.default_rng(3)
    return rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)


def test_mirror_effects_keep_shape_and_type():
    f = _frame()
    for fn in (symmetry, kaleidoscope, pop_art, Bulge()):
        out = fn(f)
        assert out.shape == f.shape and out.dtype == np.uint8
        assert out.flags["C_CONTIGUOUS"]


def test_symmetry_is_mirrored():
    out = symmetry(_frame())
    assert np.array_equal(out[:, :320], out[:, 320:][:, ::-1])


def test_kaleidoscope_has_four_fold_symmetry():
    out = kaleidoscope(_frame())
    assert np.array_equal(out[:, :320], out[:, 320:][:, ::-1])
    assert np.array_equal(out[:180], out[180:][::-1])


def test_bulge_lut_is_cached_and_centre_is_fixed():
    b = Bulge()
    f = _frame()
    b(f)
    maps = b._maps
    b(f)
    assert b._maps is maps
    mx, my = maps
    assert abs(mx[180, 320] - 319.5) < 1.0 and abs(my[180, 320] - 179.5) < 1.0
    assert mx[0, 0] == 0 and my[0, 0] == 0  # corners untouched


def test_mirror_switches_by_gamepad_and_by_waving(app, fake_tracker):
    game = start(app, FunMirror)
    assert len(EFFECT_NAMES) >= 5
    game.handle_action(Action.RIGHT)
    assert game.effect == 1
    game.handle_action(Action.LEFT)
    game.handle_action(Action.LEFT)
    assert game.effect == len(EFFECT_NAMES) - 1
    run_frames(app, 1.5)  # cooldown
    fake_tracker.hot = [tuple(game.btn_next.rect)]
    run_frames(app, 1.0)
    assert game.effect == 0
    for i in range(len(EFFECT_NAMES)):
        game.effect = i
        out = game.process_background(_frame())
        assert out.shape == (360, 640, 3)
