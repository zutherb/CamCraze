"""Fast OpenCV motion detection via frame differencing.

Pipeline (runs on the camera thread):
    BGR frame → 320x180 → grayscale → Gaussian blur → absdiff(prev)
    → threshold → dilate → motion mask
Additionally a motion history image (timestamp per pixel) is maintained; its
gradient yields the direction of motion.

Results are published as an immutable snapshot that the render thread can read
without locking (reference assignment is atomic).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import MotionConfig
from .tracker import TrackerBackend, rect_tuple

_KERNEL3 = np.ones((3, 3), np.uint8)


@dataclass(frozen=True)
class MotionSnapshot:
    mask: np.ndarray  # uint8 0/255, (ph, pw)
    integral: np.ndarray  # int32 (ph+1, pw+1) integral of the 0/1 mask
    grad_x: np.ndarray  # float32 (ph, pw), only meaningful where valid
    grad_y: np.ndarray
    valid_integral: np.ndarray  # integral of pixels with a valid gradient
    gx_integral: np.ndarray  # float64 integrals of the gradients
    gy_integral: np.ndarray
    global_motion: float
    timestamp: float
    latency_ms: float


def _empty_snapshot(pw: int, ph: int) -> MotionSnapshot:
    z8 = np.zeros((ph, pw), np.uint8)
    zf = np.zeros((ph, pw), np.float32)
    zi = np.zeros((ph + 1, pw + 1), np.int32)
    zd = np.zeros((ph + 1, pw + 1), np.float64)
    return MotionSnapshot(z8, zi, zf, zf, zi, zd, zd, 0.0, 0.0, 0.0)


class MotionDetector(TrackerBackend):
    """Frame-difference backend (default)."""

    name = "framediff"

    def __init__(self, cfg: MotionConfig | None = None, screen_size: tuple[int, int] = (1920, 1080)):
        self.cfg = cfg or MotionConfig()
        self.pw = int(self.cfg.process_width)
        self.ph = int(self.cfg.process_height)
        self.screen_w, self.screen_h = screen_size
        self._prev: np.ndarray | None = None
        self._mhi = np.zeros((self.ph, self.pw), np.float32)
        self._t0: float | None = None
        self._snap = _empty_snapshot(self.pw, self.ph)

    # ----------------------------------------------------------- lifecycle
    def set_screen_size(self, size: tuple[int, int]) -> None:
        self.screen_w, self.screen_h = size

    def reset(self) -> None:
        self._prev = None
        self._mhi.fill(0)
        self._t0 = None
        self._snap = _empty_snapshot(self.pw, self.ph)

    # ---------------------------------------------------------- processing
    def process(self, frame_bgr: np.ndarray, timestamp: float | None = None) -> None:
        if timestamp is None:
            timestamp = time.monotonic()
        if frame_bgr is None or frame_bgr.size == 0:
            return
        cfg = self.cfg
        small = cv2.resize(frame_bgr, (self.pw, self.ph), interpolation=cv2.INTER_AREA)
        if small.ndim == 3:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        else:
            gray = small
        k = cfg.blur_kernel
        if k > 1:
            gray = cv2.GaussianBlur(gray, (k, k), 0)

        prev, self._prev = self._prev, gray
        if prev is None:
            self._t0 = timestamp
            return

        diff = cv2.absdiff(gray, prev)
        _, mask = cv2.threshold(diff, cfg.threshold, 255, cv2.THRESH_BINARY)
        if cfg.dilate_iterations > 0:
            mask = cv2.dilate(mask, _KERNEL3, iterations=cfg.dilate_iterations)

        # Motion history: relative time (float32 friendly), 0 = no motion.
        t_rel = float(timestamp - (self._t0 or 0.0)) + 1.0
        duration = max(0.05, cfg.history_seconds)
        mhi = self._mhi
        mhi[mask > 0] = t_rel
        mhi[mhi < t_rel - duration] = 0.0
        norm = np.where(mhi > 0, (mhi - (t_rel - duration)) / duration, 0.0).astype(np.float32)
        gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
        # Gradient is only valid where the whole 3x3 neighbourhood has history
        # (otherwise the edges to the background dominate – like cv2.calcMotionGradient).
        valid = cv2.erode((mhi > 0).astype(np.uint8), _KERNEL3, iterations=1)
        gx = gx * valid
        gy = gy * valid

        mask01 = (mask > 0).astype(np.uint8)
        integral = cv2.integral(mask01, sdepth=cv2.CV_32S)
        valid_integral = cv2.integral(valid, sdepth=cv2.CV_32S)
        gx_integral = cv2.integral(gx, sdepth=cv2.CV_64F)
        gy_integral = cv2.integral(gy, sdepth=cv2.CV_64F)
        global_motion = float(integral[-1, -1]) / float(self.pw * self.ph)
        latency = max(0.0, (time.monotonic() - timestamp) * 1000.0)
        self._snap = MotionSnapshot(
            mask, integral, gx, gy, valid_integral, gx_integral, gy_integral,
            global_motion, timestamp, latency,
        )

    # ------------------------------------------------------------- queries
    def _to_mask_box(self, rect) -> tuple[int, int, int, int] | None:
        x, y, w, h = rect_tuple(rect)
        sx = self.pw / float(self.screen_w)
        sy = self.ph / float(self.screen_h)
        x0 = max(0, min(self.pw, int(math.floor(x * sx))))
        y0 = max(0, min(self.ph, int(math.floor(y * sy))))
        x1 = max(0, min(self.pw, int(math.ceil((x + w) * sx))))
        y1 = max(0, min(self.ph, int(math.ceil((y + h) * sy))))
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, x1, y1

    @staticmethod
    def _box_sum(integral: np.ndarray, box: tuple[int, int, int, int]) -> float:
        x0, y0, x1, y1 = box
        return float(integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0])

    def get_zone_motion(self, rect) -> float:
        snap = self._snap
        box = self._to_mask_box(rect)
        if box is None:
            return 0.0
        area = (box[2] - box[0]) * (box[3] - box[1])
        frac = self._box_sum(snap.integral, box) / area
        return float(min(1.0, frac * self.cfg.sensitivity))

    def get_motion_vector(self, rect) -> tuple[float, float]:
        """Direction (unit vector) scaled by motion strength (0..1).

        Screen coordinates: +x = right, +y = down.
        """
        snap = self._snap
        box = self._to_mask_box(rect)
        if box is None:
            return 0.0, 0.0
        n_valid = self._box_sum(snap.valid_integral, box)
        if n_valid < 3:
            return 0.0, 0.0
        sx = self._box_sum(snap.gx_integral, box) / n_valid
        sy = self._box_sum(snap.gy_integral, box) / n_valid
        mag = math.hypot(sx, sy)
        if mag < 1e-4:
            return 0.0, 0.0
        strength = min(1.0, self.get_zone_motion(rect) * 5.0)
        return sx / mag * strength, sy / mag * strength

    def get_global_motion(self) -> float:
        return float(min(1.0, self._snap.global_motion * self.cfg.sensitivity))

    def get_debug_mask(self) -> np.ndarray | None:
        return self._snap.mask

    @property
    def latency_ms(self) -> float:
        return self._snap.latency_ms
