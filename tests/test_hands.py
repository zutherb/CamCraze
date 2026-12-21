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


def step(game, hands, x, y, grab, seconds=1 / 60, fist=False):
    hands.hands = [Hand(x, y, grab or fist, fist=fist)]
    for _ in range(max(1, round(seconds * 60))):
        game.fall_timer = -99
        game.update(1 / 60)


# ---------------------------------------------------------------- landmarks
def _lm(points):
    return [SimpleNamespace(x=x, y=y) for x, y in points]


def _hand_landmarks(pinch: float):
    pts = [(0.5, 0.8)] + [(0.5, 0.6)] * 20  # wrist, everything else near the knuckles
    pts[9] = (0.5, 0.6)  # palm length 0.2
    for tip in (12, 16, 20):  # middle, ring and little finger stretched: not a fist
        pts[tip] = (0.5, 0.3)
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


FLAT = [(0, 0), (1, 0), (2, 0), (3, 0)]
UPRIGHT = [(0, 0), (0, 1), (0, 2), (0, 3)]
STEP_X = CELL / block_storm.DRAG_GAIN  # hand movement for one column / row


def test_open_hand_steers_left_and_right(game, hands):
    x0, y0 = 900, 400
    step(game, hands, x0, y0, False, 0.05)  # hand appears: steering anchored, nothing moves
    assert game.piece.x == 4
    step(game, hands, x0 - 3 * STEP_X, y0, False, 0.1)
    assert game.piece.x == 1
    step(game, hands, x0 + 2 * STEP_X, y0, False, 0.1)
    assert game.piece.x == 6
    hands.hands = []
    for _ in range(30):
        game.update(1 / 60)
    step(game, hands, x0 - 5 * STEP_X, y0, False, 0.1)  # hand back after a while: re-anchored
    assert game.piece.x == 6


def test_moving_the_open_hand_down_drops(game, hands):
    step(game, hands, 900, 300, False, 0.05)
    y = game.piece.y
    step(game, hands, 900, 300 + 3 * STEP_X + 5, False, 0.1)
    assert game.piece.y == y + 3 and game.score > 0
    step(game, hands, 900, 200, False, 0.1)  # moving up does not lift it ...
    step(game, hands, 900, 200 + STEP_X + 5, False, 0.1)  # ... and only new downward movement counts
    assert game.piece.y == y + 4


def test_landing_starts_the_next_piece_with_fresh_steering(game, hands):
    step(game, hands, 900, 100, False, 0.05)
    step(game, hands, 900, 100 + 20 * STEP_X, False, 0.1)  # far down: lands
    for _ in range(40):
        game.update(1 / 60)
    new = game.piece
    y = new.y
    step(game, hands, 900, 100 + 20 * STEP_X, False, 0.2)  # hand stays low: the new piece stays up
    assert game.piece is new and new.y == y


def test_pinch_turns_once_and_holds_the_piece_still(game, hands):
    step(game, hands, 900, 400, False, 0.05)
    step(game, hands, 900, 400, True, block_storm.DECIDE / 2)
    assert game.piece.cells == FLAT  # not decided yet: could become a fist
    step(game, hands, 900, 400, True, block_storm.DECIDE)
    assert game.piece.cells == UPRIGHT
    x = game.piece.x
    step(game, hands, 900 + 4 * STEP_X, 400, True, 0.3)  # still pinched: no second turn, no move
    assert game.piece.cells == UPRIGHT and game.piece.x == x
    step(game, hands, 900 + 4 * STEP_X, 400, False, 0.3)  # opening: steering starts afresh
    assert game.piece.x == x
    step(game, hands, 900 + 4 * STEP_X, 400, True, 0.05)
    step(game, hands, 900 + 4 * STEP_X, 400, False)
    assert game.piece.cells == FLAT  # a quick pinch turns, too


def test_fist_drops_the_piece(game, hands):
    step(game, hands, 900, 400, False, 0.05)
    step(game, hands, 900, 400, True, 2 / 60)  # closing passes a pinch ...
    step(game, hands, 900, 400, False, 0, fist=True)  # ... and ends as a fist
    bottom = game.grid[block_storm.ROWS - 1]
    assert [x for x in range(block_storm.COLS) if bottom[x]] == [4, 5, 6, 7]  # flat, unturned, at the bottom
    step(game, hands, 900, 400, False, 0.4, fist=True)  # keeping the fist drops nothing else
    assert sum(1 for row in game.grid for c in row if c) == 4


def test_short_tracking_dropout_keeps_steering(game, hands):
    step(game, hands, 900, 400, False, 0.05)
    hands.hands = []
    for _ in range(int(block_storm.LOST_GRACE * 60) - 3):
        game.update(1 / 60)
    step(game, hands, 900 - 2 * STEP_X, 400, False, 0.05)
    assert game.piece.x == 2


def test_pinch_over_hold_puts_the_piece_aside(game, hands):
    first = game.piece
    hx, hy = game.hold_button.rect.center
    step(game, hands, hx, hy, True)
    assert game.held is first and game.piece is not first


def test_hand_tracking_keeps_running_for_the_menu(app, game, hands):
    app.go_to_menu()
    app.step(1 / 60)
    assert hands.started and app.pointer.source is hands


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
        assert results["fist.jpg"][0].fist and not results["victory.jpg"][0].fist
        assert not results["pointing_up.jpg"][0].fist
        tip = results["pointing_up.jpg"][0]
        assert tip.tip_y < tip.y  # fingertip above the palm
        hand = results["fist.jpg"][0]
        assert 0 < hand.x < 1920 and 0 < hand.y < 1080
    finally:
        src.close()


# ---------------------------------------------------------------- gesture maths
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


# ---------------------------------------------------------------- air click / menu
from camcraze.engine.pointer import AIM_TIME, PINCH_TIME, STILL_PX, HandPointer  # noqa: E402


def _run(app, hands, hand_list, seconds):
    hands.hands = hand_list
    for _ in range(max(1, round(seconds * 60))):
        app.step(1 / 60)


def _menu(app, hands):
    menu = app.scene
    _run(app, hands, [], 1.1)  # grace period
    return menu


def test_pointer_click_needs_aim_then_pinch(hands):
    p = HandPointer(hands)
    hands.hands = [Hand(500, 400, False)]
    for _ in range(int(AIM_TIME * 60) + 2):
        p.update(1 / 60)
    assert 0.45 <= p.primary.progress <= 0.55 and p.click is None
    hands.hands = [Hand(505, 404, True)]
    clicks = []
    for _ in range(int(PINCH_TIME * 60) + 2):
        p.update(1 / 60)
        clicks.append(p.click)
    assert [c for c in clicks if c] == [(500, 400)]  # exactly one click, where the hand aimed
    for _ in range(30):  # holding the pinch does not click again
        p.update(1 / 60)
        assert p.click is None


def test_pointer_ignores_fists_quick_pinches_and_moving_hands(hands):
    p = HandPointer(hands)

    def run(hand, frames):
        out = []
        hands.hands = [hand]
        for _ in range(frames):
            p.update(1 / 60)
            out.append(p.click)
        return [c for c in out if c]

    assert not run(Hand(500, 400, True), 60)  # pinch without aiming
    assert not run(Hand(500, 400, False), 30) and not run(Hand(500, 400, True, fist=True), 60)  # fist
    for k in range(40):  # moving hand never arms
        assert not run(Hand(500 + k * STILL_PX / 4, 400, False), 1)
    assert not run(Hand(1000, 400, True), 60)


def test_two_hands_do_not_block_each_other(hands):
    p = HandPointer(hands)
    left, right = Hand(400, 500, False), Hand(1400, 300, False)
    clicks = []
    for k in range(int((AIM_TIME + PINCH_TIME) * 60) + 10):
        moving = Hand(1400 + 40 * (k % 2) * 3, 300, False)  # the other hand keeps moving
        pinch = k > AIM_TIME * 60 + 2
        hands.hands = [Hand(400, 500, pinch), moving]
        p.update(1 / 60)
        clicks.append(p.click)
    assert [c for c in clicks if c] == [(400, 500)]  # the lower hand clicked although the raised one moved
    assert len(p.tracks) == 2


def test_either_hand_can_click(hands):
    p = HandPointer(hands)
    for who in ((400, 500), (1400, 300)):
        other = (1400, 300) if who == (400, 500) else (400, 500)
        clicks = []
        for k in range(int((AIM_TIME + PINCH_TIME) * 60) + 30):
            pinch = AIM_TIME * 60 + 2 < k < AIM_TIME * 60 + 2 + PINCH_TIME * 60 + 5
            hands.hands = [Hand(*who, pinch), Hand(*other, False)]
            p.update(1 / 60)
            clicks.append(p.click)
        assert who in [c for c in clicks if c]


def test_menu_air_click_starts_a_game(app, hands):
    from camcraze.games import GAMES

    menu = _menu(app, hands)
    x, y = menu.tiles[3].center
    _run(app, hands, [Hand(x, y, False)], AIM_TIME + 0.05)
    assert menu.selected == 3 and app.scene is menu
    _run(app, hands, [Hand(x, y, True)], PINCH_TIME / 2)
    assert app.scene is menu
    _run(app, hands, [Hand(x, y, True)], PINCH_TIME)
    assert isinstance(app.scene, GAMES[3])


def test_menu_waving_does_nothing_with_hand_tracking(app, hands):
    app.config.menu_motion_select = True
    menu = _menu(app, hands)
    app.tracker.hot = [tuple(menu.tiles[2])]
    _run(app, hands, [], 4.0)
    assert app.scene is menu


def test_pause_buttons_are_clicked_by_hand(app, hands):
    from camcraze.engine.input import Action

    g = start(app, BlockStorm)
    assert g.state == "play"
    app.dispatch(Action.PAUSE)
    assert g.state == "paused"
    _run(app, hands, [], 1.0)  # input delay
    x, y = g._btn_resume.rect.center
    _run(app, hands, [Hand(x, y, False)], AIM_TIME + 0.05)
    assert g.state == "paused"  # aiming alone does nothing
    _run(app, hands, [Hand(x, y, True)], PINCH_TIME + 0.05)
    assert g.state == "play"


def test_two_raised_open_hands_go_back(app, hands):
    menu = _menu(app, hands)
    w, h = app.size
    _run(app, hands, [Hand(w * 0.3, h * 0.12, False), Hand(w * 0.7, h * 0.12, False)], 2.0)
    assert menu.confirm_quit  # back in the menu = quit dialog


@pytest.mark.parametrize("xs", [(0.1, 0.3), (0.7, 0.9), (0.4, 0.6)])
def test_raised_hands_work_wherever_the_player_stands(app, hands, xs):
    menu = _menu(app, hands)
    w, h = app.size
    _run(app, hands, [Hand(w * xs[0], h * 0.4, False), Hand(w * xs[1], h * 0.42, False)], 2.0)
    assert menu.confirm_quit


@pytest.mark.parametrize("hand_list", [
    lambda w, h: [Hand(w * 0.4, h * 0.3, False)],  # one hand up
    lambda w, h: [Hand(w * 0.4, h * 0.3, False), Hand(w * 0.6, h * 0.8, False)],  # the other one down
    lambda w, h: [Hand(w * 0.4, h * 0.3, True), Hand(w * 0.6, h * 0.3, True)],  # pinching, not open
])
def test_raised_hands_gesture_needs_two_open_hands_up(app, hands, hand_list):
    menu = _menu(app, hands)
    _run(app, hands, hand_list(*app.size), 3.0)
    assert not menu.confirm_quit



def test_mediapipe_keeps_working_after_stop_and_start():
    """Regression: MediaPipe's video mode rejects timestamps that do not rise; a restart
    (menu → game → menu) used to start counting at 0 again and every frame failed."""
    try:
        hands_mod._import_mediapipe()
    except ImportError:
        pytest.skip("mediapipe not installed")
    import time
    from pathlib import Path

    import cv2

    root = Path(__file__).resolve().parent.parent
    img = cv2.cvtColor(cv2.resize(cv2.imread(str(root / "tests/data/fist.jpg")), (640, 360)), cv2.COLOR_BGR2RGB)

    class Cam:
        n = 0

        def get_frame(self):
            self.n += 1
            return self.n, img

    src = hands_mod.MediaPipeHands(Cam(), str(root / "assets/models/hand_landmarker.task"), (1920, 1080), 1)
    try:
        for round_ in range(3):
            src.start()
            started, got = time.monotonic(), []
            while not got and time.monotonic() - started < 0.8:  # the first round also loads the model
                time.sleep(0.02)
                got = src.get_hands()
            assert got and got[0].grab, f"no hand after start #{round_ + 1}"
            time.sleep(1.5 - (time.monotonic() - started))  # play a while before leaving
            src.stop()
    finally:
        src.close()


def test_hand_rate_follows_the_scene(app, hands):
    from camcraze.engine.input import Action

    hands.interval = 0.0
    app.step(1 / 60)
    assert hands.interval == 0.0  # menu: full rate
    from camcraze.games import FruitSlice

    game = start(app, FruitSlice)
    app.step(1 / 60)
    assert hands.interval == pytest.approx(0.2)  # playing a motion game: only the pause gesture
    app.dispatch(Action.PAUSE)
    app.step(1 / 60)
    assert game.state == "paused" and hands.interval == 0.0
    start(app, BlockStorm)
    app.step(1 / 60)
    assert hands.interval == 0.0  # the piece follows the hand


def test_smoothed_hands_calm_a_resting_hand_and_follow_a_moving_one(monkeypatch):
    import random

    import numpy as np

    from camcraze.engine import hands as hands_mod
    from camcraze.engine.hands import Hand, HandSource, SmoothedHands

    class Jittery(HandSource):
        """New detection 10 times a second (like the Pi), each off by up to 25 px."""

        x = 900.0
        calls = 0
        last = None

        def get_hands(self):
            if self.calls % 6 == 0:
                self.last = Hand(self.x + random.uniform(-25, 25), 500 + random.uniform(-25, 25), False)
            self.calls += 1
            return [self.last]

    clock = [100.0]
    monkeypatch.setattr(hands_mod.time, "monotonic", lambda: clock[0])
    src = Jittery()
    smooth = SmoothedHands(src)
    random.seed(1)
    xs, raw = [], []
    for _ in range(240):  # resting hand, 4 s at 60 fps
        clock[0] += 1 / 60
        xs.append(smooth.get_hands()[0].x)
        raw.append(src.last.x)
    assert np.std(xs[60:]) < np.std(raw[60:]) / 2
    for _ in range(30):  # a fast swipe of 1200 px in half a second
        clock[0] += 1 / 60
        src.x += 40
        last = smooth.get_hands()[0].x
    assert abs(last - src.last.x) < 120  # little lag behind the newest detection
    smooth.interval = 0.2
    assert src.interval == 0.2
