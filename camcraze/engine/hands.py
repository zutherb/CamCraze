"""Hand tracking: where the hands are and whether they grab (pinch or fist).

Two sources share one small interface (``get_hands()`` → list of :class:`Hand`):

* :class:`MediaPipeHands` – Google MediaPipe hand landmarks on the camera image,
  run on its own thread. Optional dependency (``pip install --no-deps mediapipe``,
  see README) plus the model file ``assets/models/hand_landmarker.task``.
* :class:`MouseHands` – in dummy-camera mode the mouse is the hand, the left
  mouse button pinches and the right one makes a fist.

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
    point: bool = False  # only the index finger stretched out – a "press"
    fist: bool = False  # all four fingers curled (a closed hand, not just a pinch)
    tip_x: float = 0.0  # index fingertip (screen) – where a press lands
    tip_y: float = 0.0
    index: float = 0.0  # how far the index finger is stretched (tip / middle joint distance from the wrist)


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
        left, _, right = pygame.mouse.get_pressed()[:3]
        return [Hand(float(x), float(y), bool(left or right), fist=bool(right), tip_x=float(x), tip_y=float(y))]


EXTENDED = 1.15  # tip at least this much farther from the wrist than the middle joint = stretched


def _dist(a, b, aspect: float) -> float:
    """3-D distance of two normalised landmarks in units of the image height.

    MediaPipe normalises x by the image width, y by the height and z roughly like x,
    so x and z are scaled by the aspect ratio. Depth matters: a finger pointing at
    the camera is short in the image but long in 3-D."""
    return math.sqrt(((a.x - b.x) * aspect) ** 2 + (a.y - b.y) ** 2
                     + ((getattr(a, "z", 0.0) - getattr(b, "z", 0.0)) * aspect) ** 2)


def pinch_ratio(landmarks, aspect: float = 1.0) -> float:
    """Thumb tip–index tip distance relative to the palm length (wrist → middle knuckle)."""
    span = _dist(landmarks[0], landmarks[9], aspect) or 1e-6
    return _dist(landmarks[4], landmarks[8], aspect) / span


def finger_ratio(landmarks, tip: int, pip: int, aspect: float = 1.0) -> float:
    wr = landmarks[0]
    return _dist(landmarks[tip], wr, aspect) / (_dist(landmarks[pip], wr, aspect) or 1e-6)


def finger_extended(landmarks, tip: int, pip: int, aspect: float = 1.0) -> bool:
    """A finger is stretched when its tip is clearly farther from the wrist than its middle joint."""
    return finger_ratio(landmarks, tip, pip, aspect) > EXTENDED


def is_fist(landmarks, aspect: float = 1.0) -> bool:
    """All four fingers curled (the thumb does not matter)."""
    return not any(finger_extended(landmarks, t, p, aspect) for t, p in ((8, 6), (12, 10), (16, 14), (20, 18)))


def is_pointing(landmarks, aspect: float = 1.0) -> bool:
    """Index finger out, middle, ring and little finger curled (the thumb does not matter)."""
    return (finger_extended(landmarks, 8, 6, aspect)
            and not any(finger_extended(landmarks, t, p, aspect) for t, p in ((12, 10), (16, 14), (20, 18))))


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
        self._aspect = screen_size[0] / screen_size[1]
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._last_ts = -1
        self.interval = 0.0  # minimum seconds between two detections (0 = every camera frame)
        self._running = False
        self._thread: threading.Thread | None = None
        self.latency_ms = 0.0

    def _next_timestamp(self) -> int:
        """Milliseconds for MediaPipe's video mode: must keep rising, also across stop/start."""
        ts = max(int((time.monotonic() - self._t0) * 1000), self._last_ts + 1)
        self._last_ts = ts
        return ts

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
        last_id = -1
        while self._running:
            frame_id, frame = self.camera.get_frame()
            if frame is None or frame_id == last_id:
                time.sleep(0.005)
                continue
            last_id = frame_id
            self._aspect = frame.shape[1] / frame.shape[0]
            start = time.perf_counter()
            self._busy_until = start + self.interval
            try:
                image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
                result = self._landmarker.detect_for_video(image, self._next_timestamp())
            except Exception as exc:  # pragma: no cover - never kill the game for a bad frame
                log.warning("Hand tracking failed: %s", exc)
                time.sleep(0.1)
                continue
            self._publish(result.hand_landmarks)
            self.latency_ms = (time.perf_counter() - start) * 1000
            rest = self._busy_until - time.perf_counter()
            if rest > 0:  # throttled: leave the CPU to the game
                time.sleep(rest)

    def _publish(self, all_landmarks) -> None:
        w, h = self.screen
        hands = []
        grabs = self._match_previous(all_landmarks)
        a = getattr(self, "_aspect", 1.0)
        for lms, was_grab in zip(all_landmarks, grabs):
            ratio = pinch_ratio(lms, a)
            # 3-D distances: an index finger aimed at the camera looks pinched in 2-D, not in 3-D
            fist = is_fist(lms, a)
            grab = fist or ratio < (PINCH_OFF if was_grab else PINCH_ON)
            point = not grab and is_pointing(lms, a)
            cx, cy = palm_center(lms)  # camera image is already mirrored
            hands.append(Hand(cx * w, cy * h, grab, ratio, point=point, fist=fist,
                              tip_x=lms[8].x * w, tip_y=lms[8].y * h, index=finger_ratio(lms, 8, 6, a)))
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


class SmoothedHands(HandSource):
    """Wraps a hand source and steadies each hand (read once per game frame).

    Every new detection goes through a One Euro filter (strong smoothing while the
    hand rests, little lag when it moves fast); between detections – the Pi finds
    hands ~10 times a second – the hand glides towards the filtered point instead
    of jumping."""

    MATCH_PX = 300
    GLIDE_S = 0.05  # time constant of the glide between detections

    def __init__(self, source: HandSource, min_cutoff: float = 0.6, beta: float = 0.004):
        self.source = source
        self.min_cutoff, self.beta = min_cutoff, beta
        self._tracks: list[dict] = []
        self._t: float | None = None
        self._out: list[Hand] = []

    def __getattr__(self, name):  # interval, latency_ms, close … of the wrapped source
        if name == "source":
            raise AttributeError(name)
        return getattr(self.source, name)

    def __setattr__(self, name, value):
        if name == "interval":
            self.source.interval = value
        else:
            super().__setattr__(name, value)

    def start(self) -> None:
        self.source.start()

    def stop(self) -> None:
        self.source.stop()

    def get_hands(self) -> list[Hand]:
        from .filters import OneEuro

        now = time.monotonic()
        if self._t is not None and now - self._t < 0.004:  # several calls in one frame
            return list(self._out)
        dt = 1 / 60 if self._t is None else now - self._t
        self._t = now
        glide = 1 - math.exp(-dt / self.GLIDE_S)
        free = list(self._tracks)
        tracks, out = [], []
        for h in self.source.get_hands():
            raw = (h.x, h.y, h.tip_x, h.tip_y)
            best = min(free, key=lambda t: math.dist(t["raw"][:2], raw[:2]), default=None)
            if best is not None and math.dist(best["raw"][:2], raw[:2]) <= self.MATCH_PX:
                free.remove(best)
                tr = best
                if raw != tr["raw"]:  # a new detection
                    step = max(1e-3, now - tr["t"])
                    tr["target"] = [f(v, step) for f, v in zip(tr["filters"], raw)]
                    tr["raw"], tr["t"] = raw, now
                tr["pos"] = [p + (g - p) * glide for p, g in zip(tr["pos"], tr["target"])]
            else:
                filters = [OneEuro(self.min_cutoff, self.beta) for _ in range(4)]
                for f, v in zip(filters, raw):
                    f(v, 0)
                tr = {"raw": raw, "t": now, "filters": filters, "target": list(raw), "pos": list(raw)}
            tracks.append(tr)
            x, y, tx, ty = tr["pos"]
            out.append(Hand(x, y, h.grab, h.pinch, point=h.point, fist=h.fist, tip_x=tx, tip_y=ty, index=h.index))
        self._tracks, self._out = tracks, out
        return list(out)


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
    vision = getattr(app, "vision", None)
    if vision is not None:  # MediaPipe runs in the tracking process
        import importlib.util

        if importlib.util.find_spec("mediapipe") is None:
            log.info("Hand tracking off: mediapipe is not installed")
            return None
        from .vision import RemoteHands

        log.info("Hand tracking: MediaPipe in the tracking process (%s)", model.name)
        return RemoteHands(vision)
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
