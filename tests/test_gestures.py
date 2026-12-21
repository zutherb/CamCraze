"""Hands-free control: two-hand "back" gesture, pause and quit dialogs via motion buttons."""

from __future__ import annotations

from camcraze.engine.gestures import TwoHandWave
from camcraze.engine.input import Action
from camcraze.games import FreezeDance, FruitSlice

from .test_games import start

DT = 1 / 60


def tick(app, seconds: float) -> None:
    for _ in range(int(seconds / DT)):
        app.scene.update(DT)
        app.update_gesture(DT)


def both_hands(app, fake_tracker) -> None:
    fake_tracker.hot = [tuple(app.gesture.left), tuple(app.gesture.right)]


# ---------------------------------------------------------------- detector
def test_gesture_needs_both_hands_and_hold_time(fake_tracker):
    g = TwoHandWave((1920, 1080), dwell=1.0)
    fake_tracker.hot = [tuple(g.left)]
    assert not any(g.update(fake_tracker, DT) for _ in range(120))
    fake_tracker.hot = [tuple(g.left), tuple(g.right)]
    fired = [g.update(fake_tracker, DT) for _ in range(70)]
    assert fired.count(True) == 1
    assert 55 <= fired.index(True) <= 62


def test_gesture_must_be_released_before_firing_again(fake_tracker):
    g = TwoHandWave((1920, 1080), dwell=0.5)
    fake_tracker.hot = [tuple(g.left), tuple(g.right)]
    fired = sum(g.update(fake_tracker, DT) for _ in range(300))
    assert fired == 1  # holding on does not repeat
    fake_tracker.hot = []
    for _ in range(int(TwoHandWave.RELEASE_TIME / DT) + 2):
        g.update(fake_tracker, DT)
    fake_tracker.hot = [tuple(g.left), tuple(g.right)]
    assert sum(g.update(fake_tracker, DT) for _ in range(60)) == 1


def test_short_interruptions_only_slow_the_progress(fake_tracker):
    g = TwoHandWave((1920, 1080), dwell=1.0)
    fake_tracker.hot = [tuple(g.left), tuple(g.right)]
    for _ in range(30):
        g.update(fake_tracker, DT)
    fake_tracker.hot = []
    g.update(fake_tracker, DT)
    assert 0.3 < g.progress < 0.5


def test_gesture_zones_do_not_cover_the_centre():
    g = TwoHandWave((1920, 1080))
    assert not g.left.collidepoint(960, 100) and not g.right.collidepoint(960, 100)
    assert g.left.bottom <= 1080 * 0.25 and g.right.bottom <= 1080 * 0.25


# ---------------------------------------------------------------- app flow
def test_gesture_pauses_then_opens_menu(app, fake_tracker):
    game = start(app, FruitSlice)
    game.spawn_timer = 999
    both_hands(app, fake_tracker)
    tick(app, 1.5)
    assert game.state == "play"  # in-game hold time is longer (2 s)
    tick(app, 0.7)
    assert game.state == "paused"
    tick(app, 3.0)
    assert game.state == "paused"  # still waving: no chain reaction
    fake_tracker.hot = []
    tick(app, 0.6)
    both_hands(app, fake_tracker)
    tick(app, 1.4)
    assert app.scene is app.menu


def test_freeze_dance_needs_a_longer_hold(app, fake_tracker):
    game = start(app, FreezeDance)
    both_hands(app, fake_tracker)
    tick(app, 2.2)
    assert game.state == "play"
    tick(app, 1.0)
    assert game.state == "paused"


def test_pause_menu_resume_by_waving(app, fake_tracker):
    game = start(app, FruitSlice)
    game.handle_action(Action.PAUSE)
    fake_tracker.hot = [tuple(game._btn_resume.rect)]
    tick(app, 0.5)
    assert game.state == "paused"  # buttons wait a moment after pausing
    tick(app, 1.8)
    assert game.state == "play"


def test_pause_menu_to_main_menu_by_waving(app, fake_tracker):
    game = start(app, FruitSlice)
    game.handle_action(Action.PAUSE)
    fake_tracker.hot = [tuple(game._btn_quit.rect)]
    tick(app, 2.5)
    assert app.scene is app.menu


def test_quit_dialog_hands_free(app, fake_tracker):
    both_hands(app, fake_tracker)
    tick(app, 1.4)
    assert app.menu.confirm_quit
    fake_tracker.hot = [tuple(app.menu._btn_no.rect)]
    tick(app, 2.5)
    assert not app.menu.confirm_quit and app.running
    app.menu.open_quit_dialog()
    fake_tracker.hot = [tuple(app.menu._btn_yes.rect)]
    tick(app, 2.5)
    assert not app.running


def test_gesture_can_be_disabled(app, fake_tracker):
    app.config.gestures.back_enabled = False
    game = start(app, FruitSlice)
    both_hands(app, fake_tracker)
    tick(app, 4.0)
    assert game.state == "play"
