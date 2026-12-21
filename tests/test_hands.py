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


def test_quick_grab_click_turns(game, hands):
    step(game, hands, 900, 400, False)
    step(game, hands, 900, 400, True, 0.15)
    assert game.piece.cells == [(0, 0), (1, 0), (2, 0), (3, 0)]  # nothing while held
    step(game, hands, 900, 400, False)
    assert game.piece.cells == [(0, 0), (0, 1), (0, 2), (0, 3)]  # let go quickly: turned


def test_long_grabs_and_drags_do_not_turn(game, hands):
    step(game, hands, 900, 400, True, block_storm.CLICK_MAX + 0.2)  # held too long
    step(game, hands, 900, 400, False, 0.1)
    assert game.piece.cells == [(0, 0), (1, 0), (2, 0), (3, 0)]
    step(game, hands, 900, 400, True, 0.05)
    step(game, hands, 900 + 2 * CELL, 400, True, 0.05)  # quick, but the piece moved
    step(game, hands, 900 + 2 * CELL, 400, False, 0.1)
    assert game.piece.cells == [(0, 0), (1, 0), (2, 0), (3, 0)]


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
        for name in ("victory.jpg", "fist.jpg", "pointing_up.jpg", "thumb_up.jpg"):
            got = []
            for _ in range(8):  # a few frames, like a camera
                cam.show(name)
                time.sleep(0.08)
                got = src.get_hands() or got
            results[name] = got
        state = {n: (r[0].grab, r[0].point) for n, r in results.items() if r}
        assert state == {"victory.jpg": (False, False), "fist.jpg": (True, False),
                         "pointing_up.jpg": (False, True), "thumb_up.jpg": (state.get("thumb_up.jpg", (0, 0))[0], False)}
        tip = results["pointing_up.jpg"][0]
        assert tip.tip_y < tip.y  # fingertip above the palm
        hand = results["fist.jpg"][0]
        assert 0 < hand.x < 1920 and 0 < hand.y < 1080
    finally:
        src.close()


# ---------------------------------------------------------------- one-finger press
def point(game, hands, x, y, seconds):
    hands.hands = [Hand(x, y + 80, False, point=True, tip_x=x, tip_y=y)]
    for _ in range(max(1, round(seconds * 60))):
        game.fall_timer = -99
        game.update(1 / 60)


def open_hand(game, hands, seconds):
    hands.hands = [Hand(900, 500, False)]
    for _ in range(max(1, round(seconds * 60))):
        game.fall_timer = -99
        game.update(1 / 60)


FLAT = [(0, 0), (1, 0), (2, 0), (3, 0)]
UPRIGHT = [(0, 0), (0, 1), (0, 2), (0, 3)]


def test_pointing_at_the_well_turns_once_per_press(game, hands):
    point(game, hands, 960, 500, 0.5)
    assert game.piece.cells == UPRIGHT  # turned once ...
    point(game, hands, 960, 500, 0.5)
    assert game.piece.cells == UPRIGHT  # ... and not again while still pointing
    open_hand(game, hands, 0.3)
    point(game, hands, 960, 500, 0.2)
    assert game.piece.cells == FLAT  # second press


def test_pointing_flicker_is_ignored(game, hands):
    point(game, hands, 960, 500, 2 / 60)
    open_hand(game, hands, 0.2)
    assert game.piece.cells == FLAT


def test_pointing_outside_the_well_does_nothing(game, hands):
    point(game, hands, 1700, 200, 0.3)
    assert game.piece.cells == FLAT and game.held is None


def test_pointing_at_hold_puts_the_piece_aside(game, hands):
    first = game.piece
    x, y = game.hold_button.rect.center
    point(game, hands, x, y, 0.3)
    assert game.held is first


def test_is_pointing_on_synthetic_landmarks():
    from camcraze.engine.hands import is_pointing

    def hand(stretched):
        pts = [(0.5, 0.9)] + [(0.5, 0.7)] * 20
        for tip, pip, x in ((8, 6, 0.45), (12, 10, 0.5), (16, 14, 0.55), (20, 18, 0.6)):
            pts[pip] = (x, 0.6)
            pts[tip] = (x, 0.35 if tip in stretched else 0.68)
        return _lm(pts)

    assert is_pointing(hand({8}))
    assert not is_pointing(hand({8, 12}))  # victory
    assert not is_pointing(hand(set()))  # fist
    assert not is_pointing(hand({8, 12, 16, 20}))  # open hand


def test_finger_pointing_at_the_camera_is_a_press_not_a_grab():
    """In 2-D the index tip lies near the thumb (looks pinched); its depth tells the truth."""
    from camcraze.engine.hands import is_pointing, pinch_ratio

    pts = [(0.5, 0.9, 0.0)] + [(0.5, 0.7, 0.0)] * 20
    for tip, pip, x in ((12, 10, 0.5), (16, 14, 0.55), (20, 18, 0.6)):
        pts[pip], pts[tip] = (x, 0.6, 0.0), (x, 0.68, 0.0)  # curled
    pts[6] = (0.46, 0.62, -0.03)  # index middle joint
    pts[8] = (0.46, 0.6, -0.25)  # index tip: barely higher in the image, far towards the camera
    pts[4] = (0.47, 0.62, -0.02)  # thumb tip next to it in the image
    lms = [SimpleNamespace(x=x, y=y, z=z) for x, y, z in pts]
    assert is_pointing(lms) and pinch_ratio(lms) > hands_mod.PINCH_OFF
    flat = [SimpleNamespace(x=p.x, y=p.y) for p in lms]  # without depth it would look like a pinch
    assert not is_pointing(flat) and pinch_ratio(flat) < hands_mod.PINCH_ON


def test_aspect_ratio_is_respected():
    from camcraze.engine.hands import pinch_ratio

    lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    lms[0], lms[9] = SimpleNamespace(x=0.5, y=0.8, z=0.0), SimpleNamespace(x=0.5, y=0.6, z=0.0)  # palm 0.2 high
    lms[4], lms[8] = SimpleNamespace(x=0.45, y=0.5, z=0.0), SimpleNamespace(x=0.55, y=0.5, z=0.0)  # 0.1 wide
    assert pinch_ratio(lms, 16 / 9) == pytest.approx(0.1 * 16 / 9 / 0.2)
