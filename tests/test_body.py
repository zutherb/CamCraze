"""Body tracking and Wall Rush's body mode (with a scripted body source)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from camcraze.engine import body as body_mod
from camcraze.engine.body import MASK_H, MASK_W, BodySource, MouseBody, create_body_source, figure_mask
from camcraze.games import WallRush, wall_rush

from .test_games import start


class ScriptedBody(BodySource):
    def __init__(self):
        self.mask = None
        self.started = False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def get_mask(self):
        return self.mask


@pytest.fixture
def body(app):
    src = ScriptedBody()
    app._body, app._body_checked = src, True
    return src


@pytest.fixture
def game(app, body):
    g = start(app, WallRush)
    return g


def set_wall(game, name):
    game.shape_name = name
    game.gap = wall_rush.parse_shape(wall_rush.BODY_SHAPES[name])
    game.t, game.samples, game.result = 0.0, [], None


def run_wall(game, body, mask) -> tuple[bool, str]:
    body.mask = mask
    lives = game.lives
    while game.result is None:
        game.update(1 / 60)
    return game.result, game.lives < lives


def test_body_mode_uses_body_shapes_and_instructions(game, body):
    assert body.started and game.instructions is WallRush.body_instructions
    assert game.shape_name in wall_rush.BODY_SHAPES


def test_standing_in_the_gap_passes(game, body):
    set_wall(game, "STEP LEFT")
    ok, lost = run_wall(game, body, figure_mask(0.15, 0.25))
    assert ok and not lost and game.passed == 1


def test_standing_in_the_wall_fails(game, body):
    set_wall(game, "STEP LEFT")
    ok, lost = run_wall(game, body, figure_mask(0.5, 0.25))
    assert not ok and lost


def test_duck_needs_the_head_down(game, body):
    set_wall(game, "DUCK!")
    assert not run_wall(game, body, figure_mask(0.5, 0.2))[0]
    game.update(1.0)  # next wall
    set_wall(game, "DUCK!")
    assert run_wall(game, body, figure_mask(0.5, 0.6))[0]


def test_nobody_in_front_of_the_camera_fails(game, body):
    set_wall(game, "STAND IN THE MIDDLE")
    ok, lost = run_wall(game, body, np.zeros((MASK_H, MASK_W), np.float32))
    assert not ok and lost
    body.mask = None
    game.update(1.0)
    set_wall(game, "STAND IN THE MIDDLE")
    assert not run_wall(game, body, None)[0]  # tracking lost


def test_only_the_last_moment_counts(game, body):
    set_wall(game, "STEP RIGHT")
    body.mask = figure_mask(0.5, 0.25)  # in the wall for most of the approach ...
    while game.t < game.duration - wall_rush.BODY_CHECK - 0.05:
        game.update(1 / 60)
    assert run_wall(game, body, figure_mask(0.85, 0.25))[0]  # ... but in the gap when it arrives


def test_judge_and_fit():
    solid = np.zeros((4, 4), np.float32)
    solid[:, :2] = 1
    field = np.ones((4, 4), np.float32)
    mask = np.zeros((4, 4), np.float32)
    mask[:, 3] = 1
    assert wall_rush.body_fit(mask, solid, field) == (0.25, 0.0)
    mask[:, 1] = 1
    assert wall_rush.body_fit(mask, solid, field) == (0.5, 0.5)
    assert wall_rush.judge_body([]) == "NO ONE THERE"
    assert wall_rush.judge_body([(0.3, 0.05)]) is None
    assert wall_rush.judge_body([(0.3, 0.4)]) == "YOU HIT THE WALL"


def test_silhouette_draws(app, game, body):
    set_wall(game, "STEP LEFT")
    body.mask = figure_mask(0.5, 0.3)
    game.update(1 / 60)
    surface = app.display.begin()
    game.draw(surface)
    x, y = app.size[0] // 2, int(app.size[1] * 0.8)
    r, g, b = surface.get_at((x, y))[:3]
    assert r > 150 and g < r  # red: the body is in the wall


def test_mouse_body_and_source_selection(app):
    cfg = app.config.body
    cfg.enabled = False
    assert create_body_source(app, cfg) is None
    cfg.enabled = True
    src = create_body_source(app, cfg)
    assert isinstance(src, MouseBody) and src.get_mask().shape == (MASK_H, MASK_W)


def test_missing_model_means_no_body_tracking(app, tmp_path, monkeypatch):
    monkeypatch.setattr(type(app.camera), "is_dummy", property(lambda self: False))
    cfg = app.config.body
    cfg.enabled, cfg.model = True, str(tmp_path / "missing.tflite")
    assert create_body_source(app, cfg) is None


def test_motion_mode_without_body_tracking(app):
    g = start(app, WallRush)
    assert g.body is None and g.shape_name in wall_rush.SHAPES


def test_segmenter_loads_and_runs():
    """The real model on a synthetic frame (no person: the mask stays almost empty)."""
    try:
        body_mod._import_mediapipe()
    except ImportError:
        pytest.skip("mediapipe not installed")
    import time

    model = Path(__file__).resolve().parent.parent / "assets/models/selfie_segmenter.tflite"

    class Cam:
        def get_frame(self):
            return 1, np.full((360, 640, 3), 90, np.uint8)

    src = body_mod.MediaPipeBody(Cam(), str(model))
    src.start()
    try:
        for _ in range(100):
            if src.get_mask() is not None:
                break
            time.sleep(0.02)
        mask = src.get_mask()
        assert mask is not None and mask.shape == (MASK_H, MASK_W) and mask.mean() < 0.1
    finally:
        src.close()


def test_segmenter_keeps_working_after_stop_and_start():
    try:
        body_mod._import_mediapipe()
    except ImportError:
        pytest.skip("mediapipe not installed")
    import time

    model = Path(__file__).resolve().parent.parent / "assets/models/selfie_segmenter.tflite"

    class Cam:
        n = 0

        def get_frame(self):
            self.n += 1
            return self.n, np.full((360, 640, 3), 90, np.uint8)

    src = body_mod.MediaPipeBody(Cam(), str(model))
    try:
        for round_ in range(3):
            src.start()
            started = time.monotonic()
            while src.get_mask() is None and time.monotonic() - started < 0.8:
                time.sleep(0.02)
            assert src.get_mask() is not None, f"no mask after start #{round_ + 1}"
            time.sleep(1.5 - (time.monotonic() - started))
            src.stop()
    finally:
        src.close()


def test_menu_with_hand_tracking_ignores_waving(app):
    from camcraze.engine.hands import HandSource

    class NoHands(HandSource):
        def get_hands(self):
            return []

    app._hands, app._hands_checked = NoHands(), True
    app.config.menu_motion_select = True
    menu = app.scene
    menu.enter()
    app.tracker.hot = [tuple(menu.tiles[2])]  # strong motion over a tile
    for _ in range(int(5 * 60)):
        menu.update(1 / 60)
    assert app.scene is menu
