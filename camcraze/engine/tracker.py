"""Abstract tracking interface.

Games only ever talk to :class:`TrackerBackend`. The current backend is the
frame-difference detector (:class:`camcraze.engine.motion.MotionDetector`);
a future ONNX/MoveNet backend only has to implement this interface.

All rectangles are given in **screen coordinates** (1920x1080 by default).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


def rect_tuple(rect) -> tuple[float, float, float, float]:
    """Accepts pygame.Rect, FRect or (x, y, w, h)."""
    if hasattr(rect, "w") and hasattr(rect, "x"):
        return float(rect.x), float(rect.y), float(rect.w), float(rect.h)
    x, y, w, h = rect
    return float(x), float(y), float(w), float(h)


class TrackerBackend(ABC):
    """Interface for all motion/pose backends."""

    name: str = "abstract"

    @abstractmethod
    def process(self, frame_bgr: np.ndarray, timestamp: float) -> None:
        """Processes an (already mirrored) camera frame. Runs on the vision thread."""

    @abstractmethod
    def get_zone_motion(self, rect) -> float:
        """Fraction of moving pixels (0.0–1.0) inside a screen rectangle."""

    @abstractmethod
    def get_motion_vector(self, rect) -> tuple[float, float]:
        """Rough direction of motion inside the rectangle, components roughly in [-1, 1]."""

    @abstractmethod
    def get_global_motion(self) -> float:
        """Overall motion in the whole image (0.0–1.0)."""

    def get_debug_mask(self) -> np.ndarray | None:
        """Binary motion mask (uint8, 0/255) for the debug overlay."""
        return None

    @property
    def latency_ms(self) -> float:
        """Time from frame capture until analysis finished."""
        return 0.0

    def set_screen_size(self, size: tuple[int, int]) -> None:  # pragma: no cover - optional
        pass

    def reset(self) -> None:  # pragma: no cover - optional
        pass
