"""Motion detection on synthetic frames – no camera required."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from camcraze.engine.config import MotionConfig
from camcraze.engine.motion import MotionDetector

W, H = 640, 360  # capture size
SCREEN = (1920, 1080)


def frame_with_box(x: int, y: int, size: int = 60, bg: int = 40, fg: int = 220) -> np.ndarray:
    img = np.full((H, W, 3), bg, np.uint8)
    cv2.rectangle(img, (x, y), (x + size, y + size), (fg, fg, fg), -1)
    return img


def feed(det: MotionDetector, frames, t0: float = 100.0, fps: float = 30.0) -> None:
    for i, f in enumerate(frames):
        det.process(f, t0 + i / fps)


@pytest.fixture
def det() -> MotionDetector:
    return MotionDetector(MotionConfig(), SCREEN)


def test_static_scene_has_no_motion(det):
    static = frame_with_box(100, 100)
    feed(det, [static] * 5)
    assert det.get_global_motion() == 0.0
    assert det.get_zone_motion((0, 0, *SCREEN)) == 0.0
    assert det.get_motion_vector((0, 0, *SCREEN)) == (0.0, 0.0)


def test_first_frame_produces_no_motion(det):
    det.process(frame_with_box(10, 10), 1.0)
    assert det.get_global_motion() == 0.0


def test_moving_box_is_detected_in_its_zone_only(det):
    feed(det, [frame_with_box(400, 150), frame_with_box(420, 150)])
    # box spans x 400..480 / y 150..210 in capture pixels → x3 in screen coordinates
    box_zone = (400 * 3, 150 * 3, 80 * 3, 60 * 3)
    far_zone = (0, 0, 300, 300)
    assert det.get_zone_motion(box_zone) > 0.15
    assert det.get_zone_motion(far_zone) == 0.0
    assert 0.0 < det.get_global_motion() < 0.1


def test_zone_motion_accepts_pygame_rect(det):
    import pygame

    feed(det, [frame_with_box(400, 150), frame_with_box(420, 150)])
    assert det.get_zone_motion(pygame.Rect(1200, 450, 240, 180)) > 0.1


def test_threshold_ignores_small_noise():
    det = MotionDetector(MotionConfig(threshold=25), SCREEN)
    rng = np.random.default_rng(0)
    base = np.full((H, W, 3), 120, np.int16)
    frames = [np.clip(base + rng.integers(-6, 7, base.shape), 0, 255).astype(np.uint8) for _ in range(4)]
    feed(det, frames)
    assert det.get_global_motion() < 0.001


def test_sensitivity_scales_and_clamps():
    frames = [frame_with_box(300, 100, 120), frame_with_box(330, 100, 120)]
    low = MotionDetector(MotionConfig(sensitivity=1.0), SCREEN)
    high = MotionDetector(MotionConfig(sensitivity=3.0), SCREEN)
    feed(low, frames)
    feed(high, frames)
    zone = (900, 300, 450, 360)
    assert high.get_zone_motion(zone) == pytest.approx(min(1.0, low.get_zone_motion(zone) * 3.0))
    assert high.get_zone_motion(zone) <= 1.0


def test_global_motion_large_for_full_frame_change(det):
    feed(det, [np.zeros((H, W, 3), np.uint8), np.full((H, W, 3), 255, np.uint8)])
    assert det.get_global_motion() > 0.95


@pytest.mark.parametrize("dx,dy,axis,sign", [(12, 0, 0, 1), (-12, 0, 0, -1), (0, 10, 1, 1), (0, -10, 1, -1)])
def test_motion_vector_points_in_movement_direction(det, dx, dy, axis, sign):
    x, y = 280, 150
    frames = [frame_with_box(x + dx * i, y + dy * i, 50) for i in range(8)]
    feed(det, frames)
    # zone around the box path (capture px * 3 = screen px)
    xs = [x, x + dx * 7]
    ys = [y, y + dy * 7]
    zone = (min(xs) * 3 - 30, min(ys) * 3 - 30, (abs(dx) * 7 + 50) * 3 + 60, (abs(dy) * 7 + 50) * 3 + 60)
    vec = det.get_motion_vector(zone)
    norm = np.hypot(*vec)
    assert norm > 0.1, vec
    assert vec[axis] / norm * sign > 0.8, vec  # clearly pointing the right way


def test_motion_vector_is_bounded(det):
    frames = [frame_with_box(100 + 15 * i, 100, 80) for i in range(6)]
    feed(det, frames)
    vx, vy = det.get_motion_vector((0, 0, *SCREEN))
    assert np.hypot(vx, vy) <= 1.0 + 1e-6


def test_history_expires(det):
    feed(det, [frame_with_box(100, 100), frame_with_box(130, 100)], t0=0.0)
    assert det.get_global_motion() > 0
    # one second of stillness later: no motion, no stale direction
    still = frame_with_box(130, 100)
    det.process(still, 1.0)
    det.process(still, 1.05)
    assert det.get_global_motion() == 0.0
    assert det.get_motion_vector((0, 0, *SCREEN)) == (0.0, 0.0)


def test_out_of_screen_rect_returns_zero(det):
    feed(det, [frame_with_box(0, 0, 640), frame_with_box(10, 10, 640)])
    assert det.get_zone_motion((-500, -500, 100, 100)) == 0.0
    assert det.get_zone_motion((2000, 100, 100, 100)) == 0.0
    assert det.get_zone_motion((100, 100, 0, 0)) == 0.0


def test_reset_clears_state(det):
    feed(det, [frame_with_box(100, 100), frame_with_box(140, 100)])
    det.reset()
    assert det.get_global_motion() == 0.0
    det.process(frame_with_box(140, 100), 5.0)
    assert det.get_global_motion() == 0.0  # first frame after reset is the new reference


def test_frames_of_other_sizes_are_handled(det):
    small = [cv2.resize(frame_with_box(100, 100), (320, 240)), cv2.resize(frame_with_box(160, 100), (320, 240))]
    feed(det, small)
    assert det.get_debug_mask().shape == (180, 320)
    assert det.get_global_motion() > 0


def test_latency_is_reported(det):
    import time

    now = time.monotonic()
    det.process(frame_with_box(0, 0), now)
    det.process(frame_with_box(30, 0), now)
    assert det.latency_ms >= 0.0
