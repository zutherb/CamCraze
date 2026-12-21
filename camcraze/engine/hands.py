"""Hand tracking: where the hands are and whether they grab (pinch or fist).

Two sources share one small interface (``get_hands()`` → list of :class:`Hand`):

* :class:`MediaPipeHands` – Google MediaPipe hand landmarks on the camera image,
  run on its own thread. Optional dependency (``pip install --no-deps mediapipe``,
  see README) plus the model file ``assets/models/hand_landmarker.task``.
* :class:`MouseHands` – in dummy-camera mode the mouse is the hand and the left
  mouse button grabs.

Games ask ``app.hand_source()``; it is ``None`` when hand tracking is not
available, and games fall back to plain motion control.
"""

from __future__ import annotations

import logging
import math
import sys
import threading
import time
import types
from dataclasses import dataclass

import numpy as np
import pygame

from .config import HandsConfig

log = logging.getLogger(__name__)

PINCH_ON = 0.33  # thumb–index distance / hand size below this = grab
PINCH_OFF = 0.5  # ... above this = open again (hysteresis)
STALE_S = 0.4  # hands older than this are dropped


@dataclass(frozen=True)
class Hand:
    x: float  # screen position (logical pixels), palm centre
    y: float
    grab: bool
    pinch: float = 1.0  # thumb–index distance relative to hand size (small = closed)


class HandSource:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def get_hands(self) -> list[Hand]:
        raise NotImplementedError


class MouseHands(HandSource):
    """Dummy-camera mode: mouse position = hand, left button = grab."""

    def __init__(self, app):
        self.app = app

    def get_hands(self) -> list[Hand]:
        if not pygame.mouse.get_focused():
            return []
        x, y = self.app.display.to_logical(pygame.mouse.get_pos())
        return [Hand(float(x), float(y), bool(pygame.mouse.get_pressed()[0]))]


def pinch_ratio(landmarks) -> float:
    """Thumb tip–index tip distance relative to the palm length (wrist → middle knuckle)."""
    th, ix, wr, mid = landmarks[4], landmarks[8], landmarks[0], landmarks[9]
    span = math.hypot(wr.x - mid.x, wr.y - mid.y) or 1e-6
    return math.hypot(th.x - ix.x, th.y - ix.y) / span


def palm_center(landmarks) -> tuple[float, float]:
    pts = [landmarks[i] for i in (0, 5, 9, 13, 17)]
    return sum(p.x for p in pts) / 5, sum(p.y for p in pts) / 5


def _import_mediapipe():
    # mediapipe's vision package imports matplotlib for its drawing helpers, which we do
    # not use – a stub keeps that heavy dependency out of the bundle.
    for name in ("matplotlib", "matplotlib.pyplot"):
        sys.modules.setdefault(name, types.ModuleType(name))
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core import base_options

    return mp, vision, base_options


class MediaPipeHands(HandSource):
    def __init__(self, camera, model_path: str, screen_size: tuple[int, int], max_hands: int = 2):
        mp, vision, base_options = _import_mediapipe()
        self._mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO, num_hands=max_hands,
            min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
        self._landmarker = vision.HandLandmarker.create_from_options(opts)
        self.camera = camera
        self.screen = screen_size
        self._hands: list[Hand] = []
        self._grab: list[bool] = []
        self._stamp = 0.0
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self.latency_ms = 0.0

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="hands", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None
        with self._lock:
            self._hands = []

    def close(self) -> None:
        self.stop()
        try:
            self._landmarker.close()
        except Exception:  # pragma: no cover
            pass

    def get_hands(self) -> list[Hand]:
        with self._lock:
            if time.monotonic() - self._stamp > STALE_S:
                return []
            return list(self._hands)

    def _run(self) -> None:
        last_id, t0 = -1, time.monotonic()
        while self._running:
            frame_id, frame = self.camera.get_frame()
            if frame is None or frame_id == last_id:
                time.sleep(0.005)
                continue
            last_id = frame_id
            start = time.perf_counter()
            try:
                image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
                result = self._landmarker.detect_for_video(image, int((time.monotonic() - t0) * 1000))
            except Exception as exc:  # pragma: no cover - never kill the game for a bad frame
                log.warning("Hand tracking failed: %s", exc)
                time.sleep(0.1)
                continue
            self._publish(result.hand_landmarks)
            self.latency_ms = (time.perf_counter() - start) * 1000

    def _publish(self, all_landmarks) -> None:
        w, h = self.screen
        hands = []
        grabs = self._match_previous(all_landmarks)
        for lms, was_grab in zip(all_landmarks, grabs):
            ratio = pinch_ratio(lms)
            grab = ratio < (PINCH_OFF if was_grab else PINCH_ON)
            cx, cy = palm_center(lms)  # camera image is already mirrored
            hands.append(Hand(cx * w, cy * h, grab, ratio))
        with self._lock:
            self._hands = hands
            self._grab = [hd.grab for hd in hands]
            self._stamp = time.monotonic()

    def _match_previous(self, all_landmarks) -> list[bool]:
        """Grab state of the nearest hand of the last frame, for the hysteresis."""
        prev = self._hands
        out = []
        for lms in all_landmarks:
            cx, cy = palm_center(lms)
            best = None
            for hd in prev:
                d = math.hypot(hd.x / self.screen[0] - cx, hd.y / self.screen[1] - cy)
                if d < 0.15 and (best is None or d < best[0]):
                    best = (d, hd.grab)
            out.append(bool(best and best[1]))
        return out


def create_hand_source(app, cfg: HandsConfig) -> HandSource | None:
    """The best available hand source, or None (then games use motion control)."""
    if not cfg.enabled:
        return None
    if app.camera.is_dummy:
        return MouseHands(app)
    model = app.config.resolve(cfg.model)
    if not model.is_file():
        log.warning("Hand tracking off: model %s not found", model)
        return None
    try:
        source = MediaPipeHands(app.camera, str(model), app.size, cfg.max_hands)
    except ImportError:
        log.info("Hand tracking off: mediapipe is not installed")
        return None
    except Exception as exc:
        log.warning("Hand tracking off: %s", exc)
        return None
    log.info("Hand tracking: MediaPipe (%s)", model.name)
    return source
