"""Body tracking: where in the picture the player's body is.

* :class:`MediaPipeBody` – MediaPipe's selfie segmenter on its own thread; gives a
  small person mask (probability per pixel) in screen orientation.
* :class:`MouseBody` – dummy-camera mode: a simple standing figure whose head
  follows the mouse (move down = duck).

Games ask the app for ``body_source()``; it is None when mediapipe or the model
is missing, and the game falls back to plain motion detection.
"""

from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

from .hands import _import_mediapipe

log = logging.getLogger(__name__)

MASK_W, MASK_H = 96, 54  # mask resolution handed to games (16:9 like the screen)
STALE_S = 0.5


class BodySource:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def get_mask(self) -> np.ndarray | None:
        """Person probability (MASK_H x MASK_W, 0..1) covering the whole screen, or None."""
        raise NotImplementedError


class MouseBody(BodySource):
    """Dummy-camera mode: a figure with its head at the mouse, reaching the bottom edge."""

    def __init__(self, app):
        self.app = app

    def get_mask(self) -> np.ndarray:
        import pygame

        x, y = self.app.display.to_logical(pygame.mouse.get_pos())
        w, h = self.app.size
        return figure_mask(x / w, y / h)


def figure_mask(head_x: float, head_y: float, width: float = 0.12) -> np.ndarray:
    """A simple standing figure: head (normalised position), body below it down to the floor."""
    mask = np.zeros((MASK_H, MASK_W), np.float32)
    cx, top = int(head_x * MASK_W), int(head_y * MASK_H)
    half = max(1, int(width * MASK_W / 2))
    head = max(1, int(half * 0.6))
    cv2.circle(mask, (cx, top + head), head, 1.0, -1)
    cv2.rectangle(mask, (cx - half, top + 2 * head), (cx + half, MASK_H - 1), 1.0, -1)
    return mask


class MediaPipeBody(BodySource):
    def __init__(self, camera, model_path: str):
        mp, vision, base_options = _import_mediapipe()
        self._mp = mp
        opts = vision.ImageSegmenterOptions(
            base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True, output_category_mask=False)
        self._segmenter = vision.ImageSegmenter.create_from_options(opts)
        self.camera = camera
        self._mask: np.ndarray | None = None
        self._stamp = 0.0
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._last_ts = -1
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
        self._thread = threading.Thread(target=self._run, name="body", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None
        with self._lock:
            self._mask = None

    def close(self) -> None:
        self.stop()
        try:
            self._segmenter.close()
        except Exception:  # pragma: no cover
            pass

    def get_mask(self) -> np.ndarray | None:
        with self._lock:
            if self._mask is None or time.monotonic() - self._stamp > STALE_S:
                return None
            return self._mask

    def _run(self) -> None:
        last_id = -1
        while self._running:
            frame_id, frame = self.camera.get_frame()
            if frame is None or frame_id == last_id:
                time.sleep(0.005)
                continue
            last_id = frame_id
            start = time.perf_counter()
            try:
                image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
                result = self._segmenter.segment_for_video(image, self._next_timestamp())
                mask = result.confidence_masks[0].numpy_view()
                if mask.ndim == 3:
                    mask = mask[:, :, 0]
                small = cv2.resize(mask, (MASK_W, MASK_H), interpolation=cv2.INTER_AREA).astype(np.float32)
            except Exception as exc:  # pragma: no cover - never kill the game for a bad frame
                log.warning("Body tracking failed: %s", exc)
                time.sleep(0.1)
                continue
            with self._lock:  # camera image is already mirrored: the mask is in screen orientation
                self._mask, self._stamp = small, time.monotonic()
            self.latency_ms = (time.perf_counter() - start) * 1000


def create_body_source(app, cfg) -> BodySource | None:
    if not cfg.enabled:
        return None
    if app.camera.is_dummy:
        log.info("Body tracking: mouse figure (no camera)")
        return MouseBody(app)
    model = app.config.resolve(cfg.model)
    if not model.is_file():
        log.warning("Body tracking off: model %s not found", model)
        return None
    vision = getattr(app, "vision", None)
    if vision is not None:  # MediaPipe runs in the tracking process
        import importlib.util

        if importlib.util.find_spec("mediapipe") is None:
            log.info("Body tracking off: mediapipe is not installed")
            return None
        from .vision import RemoteBody

        log.info("Body tracking: MediaPipe in the tracking process")
        return RemoteBody(vision)
    try:
        source = MediaPipeBody(app.camera, str(model))
    except ImportError:
        log.info("Body tracking off: mediapipe not installed")
        return None
    except Exception as exc:
        log.warning("Body tracking off: %s", exc)
        return None
    log.info("Body tracking: MediaPipe selfie segmenter")
    return source
