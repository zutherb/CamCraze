"""Hand tracking and Block Storm's grab control (with a scripted hand source)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from camcraze.engine import hands as hands_mod
from camcraze.engine.hands import Hand, HandSource, MouseHands, create_hand_source, palm_center, pinch_ratio
from camcraze.games import BlockStorm, block_storm

from .test_games import start

CELL = block_storm.CELL


class ScriptedHands(HandSource):
    def __init__(self):
        self.hands: list[Hand] = []
        self.started = False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def get_hands(self):
        return list(self.hands)


@pytest.fixture
def hands(app):
    src = ScriptedHands()
    app._hands, app._hands_checked = src, True
    return src


@pytest.fixture
def game(app, hands):
    g = start(app, BlockStorm)
    g.piece = block_storm.Piece("LINE", [(0, 0), (1, 0), (2, 0), (3, 0)], (255, 120, 200), 4, 3)
    g.fall_timer = -99
    return g


def step(game, hands, x, y, grab, seconds=1 / 60):
    hands.hands = [Hand(x, y, grab)]
    for _ in range(max(1, round(seconds * 60))):
        game.fall_timer = -99
        game.update(1 / 60)


# ---------------------------------------------------------------- landmarks
def _lm(points):
    return [SimpleNamespace(x=x, y=y) for x, y in points]


def _hand_landmarks(pinch: float):
    pts = [(0.5, 0.8)] + [(0.5, 0.6)] * 20  # wrist, everything else near the knuckles
    pts[9] = (0.5, 0.6)  # palm length 0.2
    pts[4] = (0.45, 0.5)
    pts[8] = (0.45 + 0.2 * pinch, 0.5)
    return _lm(pts)


def test_pinch_ratio_and_palm_center():
    assert pinch_ratio(_hand_landmarks(0.1)) == pytest.approx(0.1)
    assert pinch_ratio(_hand_landmarks(1.0)) == pytest.approx(1.0)
    cx, cy = palm_center(_hand_landmarks(1.0))
    assert cx == pytest.approx(0.5) and 0.6 <= cy <= 0.8


def test_grab_hysteresis():
    src = object.__new__(hands_mod.MediaPipeHands)
    src.screen, src._hands, src._grab = (1920, 1080), [], []
    import threading

    src._lock, src._stamp = threading.Lock(), 0.0
    src._publish([_hand_landmarks(0.2)])
    assert src._hands[0].grab
    src._publish([_hand_landmarks(0.4)])  # between ON and OFF: stays closed
    assert src._hands[0].grab
    src._publish([_hand_landmarks(0.6)])
    assert not src._hands[0].grab
    src._publish([_hand_landmarks(0.4)])  # ... and stays open
    assert not src._hands[0].grab


def test_hand_source_selection(app):
    cfg = app.config.hands
    cfg.enabled = False
    assert create_hand_source(app, cfg) is None
    cfg.enabled = True
    assert isinstance(create_hand_source(app, cfg), MouseHands)  # dummy camera → mouse


def test_missing_model_means_no_hand_tracking(app, tmp_path, monkeypatch):
    monkeypatch.setattr(type(app.camera), "is_dummy", property(lambda self: False))
    cfg = app.config.hands
    cfg.enabled, cfg.model = True, str(tmp_path / "missing.task")
    assert create_hand_source(app, cfg) is None


# ---------------------------------------------------------------- block storm
def test_block_storm_uses_grab_mode_and_starts_tracking(game, hands):
    assert game.hands is hands and hands.started
    assert game.instructions is BlockStorm.grab_instructions


def test_grab_and_drag_moves_the_piece(game, hands):
    x0, y0 = 900, 400
    step(game, hands, x0, y0, False)
    step(game, hands, x0, y0, True)  # grab
    assert game.grabbing
    step(game, hands, x0 - 3 * CELL / block_storm.DRAG_GAIN, y0, True, 0.1)
    assert game.piece.x == 1
    step(game, hands, x0 + 2 * CELL / block_storm.DRAG_GAIN, y0, True, 0.1)
    assert game.piece.x == 6
    step(game, hands, x0 + 2 * CELL / block_storm.DRAG_GAIN, y0, False)  # let go
    assert not game.grabbing
    step(game, hands, x0 - 5 * CELL, y0, False, 0.3)  # open hand does nothing
    assert game.piece.x == 6


def test_pulling_down_drops_and_landing_needs_a_new_grab(game, hands):
    step(game, hands, 900, 300, True)
    step(game, hands, 900, 300 + 20 * CELL, True, 0.1)  # far down: lands
    assert game.grab_spent and game.score > 0
    for _ in range(40):
        game.update(1 / 60)
    new = game.piece
    step(game, hands, 600, 300 + 20 * CELL, True, 0.2)  # still closed: the new piece stays
    assert game.piece is new and new.x == (block_storm.COLS - (max(x for x, _ in new.cells) + 1)) // 2


def test_double_grab_turns(game, hands):
    step(game, hands, 900, 400, False)
    step(game, hands, 900, 400, True, 0.1)
    step(game, hands, 900, 400, False, 0.15)
    assert game.piece.cells == [(0, 0), (1, 0), (2, 0), (3, 0)]  # one click: nothing yet
    step(game, hands, 900, 400, True)
    assert game.piece.cells == [(0, 0), (0, 1), (0, 2), (0, 3)]


def test_slow_grabs_and_drags_do_not_turn(game, hands):
    step(game, hands, 900, 400, True, 0.1)
    step(game, hands, 900, 400, False, 0.8)  # too long between the grabs
    step(game, hands, 900, 400, True, 0.1)
    assert game.piece.cells == [(0, 0), (1, 0), (2, 0), (3, 0)]
    step(game, hands, 900 + 2 * CELL, 400, True, 0.1)  # drag
    step(game, hands, 900 + 2 * CELL, 400, False, 0.1)
    step(game, hands, 900 + 2 * CELL, 400, True)
    assert game.piece.cells == [(0, 0), (1, 0), (2, 0), (3, 0)]  # a drag is no click


def test_short_tracking_dropout_keeps_the_grab(game, hands):
    step(game, hands, 900, 400, True)
    hands.hands = []
    for _ in range(int(block_storm.LOST_GRACE * 60) - 3):
        game.update(1 / 60)
    assert game.grabbing
    for _ in range(10):
        game.update(1 / 60)
    assert not game.grabbing


def test_grab_in_hold_box(game, hands):
    first = game.piece
    hx, hy = game.hold_button.rect.center
    step(game, hands, hx, hy, True)
    assert game.held is first and game.piece is not first


def test_hand_tracking_stops_when_leaving(app, game, hands):
    app.go_to_menu()
    assert not hands.started


# ---------------------------------------------------------------- real MediaPipe
def test_mediapipe_end_to_end_on_photos():
    """Open hand vs. fist on real photos (MediaPipe test images) through the full source."""
    try:
        hands_mod._import_mediapipe()
    except ImportError:
        pytest.skip("mediapipe not installed")
    import time
    from pathlib import Path

    import cv2

    root = Path(__file__).resolve().parent.parent
    model = root / "assets/models/hand_landmarker.task"
    if not model.is_file():
        pytest.skip("hand model not present")

    class PhotoCamera:
        def __init__(self):
            self.frame, self.id = None, 0

        def show(self, name):
            img = cv2.imread(str(root / "tests/data" / name))
            self.frame = cv2.cvtColor(cv2.resize(img, (640, 360)), cv2.COLOR_BGR2RGB)
            self.id += 1

        def get_frame(self):
            return self.id, self.frame

    cam = PhotoCamera()
    src = hands_mod.MediaPipeHands(cam, str(model), (1920, 1080), 1)
    src.start()
    try:
        results = {}
        for name in ("victory.jpg", "fist.jpg"):
            got = []
            for _ in range(8):  # a few frames, like a camera
                cam.show(name)
                time.sleep(0.08)
                got = src.get_hands() or got
            results[name] = got
        assert results["victory.jpg"] and not results["victory.jpg"][0].grab
        assert results["fist.jpg"] and results["fist.jpg"][0].grab
        hand = results["fist.jpg"][0]
        assert 0 < hand.x < 1920 and 0 < hand.y < 1080
    finally:
        src.close()
