"""Camera capture on a dedicated background thread.

* UVC webcam via OpenCV (V4L2 + MJPEG on Linux), mirrored horizontally.
* Automatic fallback to :class:`DummySource`, which renders a synthetic image
  with a "hand" blob at the mouse position. The real motion detector therefore
  runs even without a camera (mouse simulation mode).
* Every frame is handed to the tracker backend directly on the camera thread;
  the render loop only picks up the finished RGB image.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from abc import ABC, abstractmethod

import cv2
import numpy as np

from .config import CameraConfig
from .tracker import TrackerBackend

log = logging.getLogger(__name__)


def crop_to_aspect(frame: np.ndarray, aspect: float = 16 / 9) -> np.ndarray:
    """Center crop to the screen aspect ratio (no copy)."""
    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        return frame
    cur = w / h
    if abs(cur - aspect) < 0.01:
        return frame
    if cur > aspect:  # too wide
        nw = int(round(h * aspect))
        x0 = (w - nw) // 2
        return frame[:, x0:x0 + nw]
    nh = int(round(w / aspect))
    y0 = (h - nh) // 2
    return frame[y0:y0 + nh, :]


# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------
class FrameSource(ABC):
    name = "source"
    is_dummy = False
    mirror = True

    @abstractmethod
    def open(self) -> bool: ...

    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None]: ...

    def release(self) -> None:
        pass


def usb_cameras(sysfs: str = "/sys/class/video4linux") -> list[str]:
    """Capture nodes of USB webcams (driver uvcvideo), e.g. ["/dev/video4"]; Linux only.

    On a Raspberry Pi /dev/video0… also exist without any webcam: they belong to the
    CSI camera interface and the video codecs, so the driver tells them apart."""
    found = []
    try:
        names = sorted(os.listdir(sysfs), key=lambda n: int("".join(ch for ch in n if ch.isdigit()) or 0))
    except OSError:
        return found
    for name in names:
        node = os.path.join(sysfs, name)
        try:
            driver = os.path.basename(os.path.realpath(os.path.join(node, "device", "driver")))
            with open(os.path.join(node, "index")) as fh:
                index = fh.read().strip()
        except OSError:
            continue
        if driver == "uvcvideo" and index == "0":  # index 1 is the metadata node of the same camera
            found.append(f"/dev/{name}")
    return found


class UVCSource(FrameSource):
    name = "uvc"

    def __init__(self, cfg: CameraConfig, device: str | None = None):
        self.cfg = cfg
        self.device = device
        self.cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        cfg = self.cfg
        if sys.platform.startswith("linux"):
            device = self.device or cfg.device
            target: int | str = device if device and os.path.exists(device) else cfg.index
            if isinstance(target, str) and not os.path.exists(target):
                return False
            if isinstance(target, int) and not os.path.exists(f"/dev/video{target}"):
                return False
            cap = cv2.VideoCapture(target, cv2.CAP_V4L2)
        else:
            cap = cv2.VideoCapture(cfg.index)
        if not cap or not cap.isOpened():
            return False
        if cfg.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cfg.fourcc[:4].ljust(4)))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        cap.set(cv2.CAP_PROP_FPS, cfg.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Some drivers open fine but never deliver frames → probe briefly.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                self.cap = cap
                log.info(
                    "Camera opened: %s @ %dx%d (requested %dx%d@%d %s)",
                    (self.device or cfg.device) if sys.platform.startswith("linux") else cfg.index,
                    frame.shape[1], frame.shape[0], cfg.width, cfg.height, cfg.fps, cfg.fourcc,
                )
                return True
            time.sleep(0.05)
        cap.release()
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.cap is None:
            return False, None
        return self.cap.read()

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class PiCamera2Source(FrameSource):
    """Raspberry Pi camera module (CSI) through picamera2/libcamera."""

    name = "picamera2"

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self.cam = None

    @staticmethod
    def available() -> bool:
        try:
            from picamera2 import Picamera2
        except Exception:
            return False
        try:
            return bool(Picamera2.global_camera_info())
        except Exception:  # pragma: no cover - hardware dependent
            return False

    def open(self) -> bool:
        try:
            from picamera2 import Picamera2

            cam = Picamera2()
            # 4:3 sensor modes are cheapest; the camera thread crops to 16:9 anyway
            height = max(self.cfg.height, self.cfg.width * 3 // 4)
            config = cam.create_video_configuration(
                main={"size": (self.cfg.width, height), "format": "RGB888"},  # stored as B, G, R
                controls={"FrameRate": float(self.cfg.fps)}, buffer_count=3)
            cam.configure(config)
            cam.start()
            frame = cam.capture_array("main")
        except Exception as exc:  # pragma: no cover - hardware dependent
            log.warning("Pi camera not usable: %s", exc)
            try:
                cam.close()
            except Exception:
                pass
            return False
        self.cam = cam
        log.info("Pi camera opened @ %dx%d", frame.shape[1], frame.shape[0])
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.cam is None:
            return False, None
        frame = self.cam.capture_array("main")
        return frame is not None, frame[:, :, :3] if frame is not None else None

    def release(self) -> None:
        if self.cam is not None:
            try:
                self.cam.stop()
                self.cam.close()
            except Exception:  # pragma: no cover
                pass
            self.cam = None


class DummySource(FrameSource):
    """Synthetic camera with a mouse-driven "hand" for development and tests."""

    name = "dummy"
    is_dummy = True
    mirror = False  # pointer is already in screen coordinates

    def __init__(self, width: int = 640, height: int = 360, fps: int = 30, realtime: bool = True):
        self.w, self.h, self.fps = width, height, max(1, fps)
        self.realtime = realtime
        self._pointer: tuple[float, float] | None = None
        self._pressed = False
        self._lock = threading.Lock()
        self._next = 0.0
        self._base = self._make_background()

    def _make_background(self) -> np.ndarray:
        w, h = self.w, self.h
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        b = (70 + 60 * y + 0 * x).astype(np.uint8)
        g = (40 + 40 * x * (1 - y) + 0 * y).astype(np.uint8)
        r = (60 + 50 * (1 - y) + 0 * x).astype(np.uint8)
        img = np.dstack([np.broadcast_to(b, (h, w)), np.broadcast_to(g, (h, w)),
                         np.broadcast_to(r, (h, w))]).copy()
        # "Living room": floor, sofa, lamp – just so the image does not look empty.
        cv2.rectangle(img, (0, int(h * 0.78)), (w, h), (45, 60, 90), -1)
        cv2.rectangle(img, (int(w * 0.12), int(h * 0.55)), (int(w * 0.45), int(h * 0.8)), (90, 70, 110), -1)
        cv2.circle(img, (int(w * 0.85), int(h * 0.25)), int(h * 0.06), (120, 200, 230), -1)
        cv2.putText(img, "NO CAMERA - mouse = hand", (int(w * 0.03), int(h * 0.96)),
                    cv2.FONT_HERSHEY_SIMPLEX, h / 900, (220, 220, 220), 1, cv2.LINE_AA)
        return img

    def set_pointer(self, x_norm: float | None, y_norm: float | None, pressed: bool = False) -> None:
        with self._lock:
            if x_norm is None or y_norm is None:
                self._pointer = None
            else:
                self._pointer = (min(1.0, max(0.0, x_norm)), min(1.0, max(0.0, y_norm)))
            self._pressed = pressed

    def open(self) -> bool:
        self._next = time.monotonic()
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.realtime:
            now = time.monotonic()
            if now < self._next:
                time.sleep(self._next - now)
            self._next = max(self._next + 1.0 / self.fps, time.monotonic() - 0.5)
        frame = self._base.copy()
        with self._lock:
            pointer, pressed = self._pointer, self._pressed
        if pointer is not None:
            cx, cy = int(pointer[0] * self.w), int(pointer[1] * self.h)
            radius = int(self.h * (0.11 if pressed else 0.07))
            cv2.circle(frame, (cx, cy), radius, (120, 170, 235), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), radius, (60, 90, 160), 2, cv2.LINE_AA)
        return True, frame


# --------------------------------------------------------------------------
# Thread
# --------------------------------------------------------------------------
class Camera:
    """Camera thread with tracker hookup and automatic fallback."""

    RECONNECT_INTERVAL = 3.0

    def __init__(self, cfg: CameraConfig, tracker: TrackerBackend | None = None,
                 force_dummy: bool = False, aspect: float = 16 / 9, on_frame=None):
        """``on_frame(rgb, frame_id)`` is called on the camera thread for every frame
        (the vision worker process publishes frames and motion from there)."""
        self.on_frame = on_frame
        self.cfg = cfg
        self.tracker = tracker
        self.aspect = aspect
        self.force_dummy = force_dummy
        self._dummy = DummySource(640, 360, cfg.fps)  # synthetic picture: small is enough
        self._source: FrameSource = self._dummy
        self._thread: threading.Thread | None = None
        self._running = threading.Event()
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._fps = 0.0
        self.status = "init"

    # --------------------------------------------------------------- props
    @property
    def is_dummy(self) -> bool:
        return self._source.is_dummy

    @property
    def source_name(self) -> str:
        return self._source.name

    @property
    def fps(self) -> float:
        return self._fps

    # ------------------------------------------------------------- control
    def start(self) -> None:
        if self._thread is not None:
            return
        self._source = self._open_source()
        self._running.set()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._source.release()

    def set_pointer(self, x_norm: float | None, y_norm: float | None, pressed: bool = False) -> None:
        self._dummy.set_pointer(x_norm, y_norm, pressed)

    def get_frame(self) -> tuple[int, np.ndarray | None]:
        """Returns (frame_id, RGB frame). The frame must not be modified."""
        with self._lock:
            return self._frame_id, self._frame

    # ------------------------------------------------------------ internal
    def _candidates(self) -> list[FrameSource]:
        kind = (self.cfg.source or "auto").lower()
        if kind == "picamera2":
            return [PiCamera2Source(self.cfg)]
        if kind == "uvc":
            return [UVCSource(self.cfg)]
        if sys.platform.startswith("linux"):
            usb = usb_cameras()
            if usb:  # a plugged-in webcam wins over the Pi camera
                device = self.cfg.device if self.cfg.device in usb else usb[0]
                return [UVCSource(self.cfg, device)]
            if PiCamera2Source.available():
                return [PiCamera2Source(self.cfg)]
        return [UVCSource(self.cfg)]

    def _open_real(self) -> FrameSource | None:
        for source in self._candidates():
            try:
                if source.open():
                    return source
            except cv2.error as exc:  # pragma: no cover - hardware dependent
                log.warning("Camera error: %s", exc)
        return None

    def _open_source(self) -> FrameSource:
        if not self.force_dummy:
            source = self._open_real()
            if source is not None:
                self.status = "camera"
                return source
            if not self.cfg.fallback_to_dummy:
                raise RuntimeError("No webcam found and fallback_to_dummy=false")
            log.warning("No webcam found – starting mouse simulation mode")
        self._dummy.open()
        self.status = "dummy"
        return self._dummy

    def _process(self, frame: np.ndarray, ts: float) -> None:
        if self._source.mirror and self.cfg.mirror:
            frame = cv2.flip(frame, 1)
        frame = crop_to_aspect(frame, self.aspect)
        if self.tracker is not None:
            self.tracker.process(frame, ts)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with self._lock:
            self._frame = rgb
            self._frame_id += 1
            frame_id = self._frame_id
        if self.on_frame is not None:
            self.on_frame(rgb, frame_id)

    def _run(self) -> None:
        fails = 0
        last_retry = time.monotonic()
        frames = 0
        fps_t0 = time.monotonic()
        while self._running.is_set():
            try:
                ok, frame = self._source.read()
            except cv2.error as exc:  # pragma: no cover
                log.warning("Camera read error: %s", exc)
                ok, frame = False, None
            ts = time.monotonic()
            if not ok or frame is None:
                fails += 1
                if fails > 30 and not self._source.is_dummy:
                    log.warning("Camera stopped delivering frames – switching to dummy mode")
                    self._source.release()
                    self._source = self._dummy
                    self._dummy.open()
                    self.status = "dummy (disconnected)"
                    if self.tracker:
                        self.tracker.reset()
                    last_retry = ts
                time.sleep(0.01)
                continue
            fails = 0
            self._process(frame, ts)
            frames += 1
            if ts - fps_t0 >= 1.0:
                self._fps = frames / (ts - fps_t0)
                frames, fps_t0 = 0, ts
            # Was a camera plugged in later?
            # (Linux only: there UVCSource cheaply checks whether /dev/videoN exists first)
            if (self._source.is_dummy and not self.force_dummy and sys.platform.startswith("linux")
                    and ts - last_retry > self.RECONNECT_INTERVAL):
                last_retry = ts
                source = self._open_real()
                if source is not None:
                    log.info("Camera reconnected")
                    self._source = source
                    self.status = "camera"
                    if self.tracker:
                        self.tracker.reset()
