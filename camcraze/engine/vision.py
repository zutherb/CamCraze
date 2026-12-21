"""Vision in worker processes: camera + motion and MediaPipe run beside the game.

Python threads share one interpreter lock (GIL); on a Raspberry Pi the busy game
loop starved the camera thread down to ~4 fps. Worker *processes* have their own
interpreter, so camera, motion detection and hand/body tracking really run in
parallel on the other CPU cores.

::

    game process                      camera process            tracking process
    ─────────────                     ──────────────            ────────────────
    RemoteCamera.get_frame()  ◀─ frames ─  Camera thread
    SharedMotion queries      ◀─ motion ─  MotionDetector
                                          └─ small frames ─▶  MediaPipe hands/body
    RemoteHands.get_hands()   ◀──────────── hands ───────────────┘
    RemoteBody.get_mask()     ◀──────────── body mask ───────────┘
    ProcessBus  ◀──── events / commands (pipes) ────▶  both workers

Data (``◀─ … ─``) goes through shared-memory triple buffers – only the newest
state counts, nothing queues up. The :class:`~camcraze.engine.bus.ProcessBus`
carries the rare messages: status, statistics, log records, commands.

The game side offers the same interfaces as the in-process classes
(``Camera``, ``TrackerBackend``, ``HandSource``, ``BodySource``), so games do
not notice the difference. Tests and machines where processes fail keep the
in-process path.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import threading
import time

import cv2
import numpy as np

from .body import MASK_H, MASK_W, BodySource
from .bus import BusLogHandler, Endpoint, ProcessBus
from .camera import Camera
from .config import CameraConfig, MotionConfig
from .hands import STALE_S, Hand, HandSource
from .motion import MotionDetector, MotionSnapshot
from .shm import TripleBuffer

log = logging.getLogger(__name__)

SMALL_W = 640  # frames for MediaPipe: it scales down to ~200 px internally anyway
MAX_HANDS = 4
HAND_FIELDS = 9  # x, y, grab, pinch, point, fist, tip_x, tip_y, index
START_TIMEOUT = 10.0
MAX_RESTARTS = 3


# --------------------------------------------------------------------------
# Buffer layouts
# --------------------------------------------------------------------------
def frame_fields(width: int, height: int) -> dict:
    return {"rgb": ((height, width, 3), "uint8"), "meta": ((3,), "int64")}  # frame id, h, w


def motion_fields(pw: int, ph: int) -> dict:
    return {
        "mask": ((ph, pw), "uint8"),
        "integral": ((ph + 1, pw + 1), "int32"),
        "valid_integral": ((ph + 1, pw + 1), "int32"),
        "gx_integral": ((ph + 1, pw + 1), "float64"),
        "gy_integral": ((ph + 1, pw + 1), "float64"),
        "meta": ((3,), "float64"),  # global motion, timestamp, latency ms
    }


HANDS_FIELDS = {"hands": ((MAX_HANDS, HAND_FIELDS), "float32"), "meta": ((2,), "float64")}  # count, stamp
BODY_FIELDS = {"mask": ((MASK_H, MASK_W), "float32"), "meta": ((2,), "float64")}  # valid, stamp


def put_frame(buf: TripleBuffer, rgb: np.ndarray, frame_id: int) -> None:
    """Stores a frame contiguously at the start of the slot (it may be smaller than the slot)."""
    slot = buf.back()
    cap_h, cap_w = slot["rgb"].shape[:2]
    h, w = rgb.shape[:2]
    if w > cap_w or h > cap_h:
        scale = min(cap_w / w, cap_h / h)
        w, h = max(1, int(w * scale)), max(1, int(h * scale))
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    slot["rgb"].reshape(-1)[: h * w * 3] = np.ascontiguousarray(rgb).reshape(-1)
    slot["meta"][:] = (frame_id, h, w)
    buf.publish()


def get_frame(slot: dict) -> tuple[int, np.ndarray | None]:
    frame_id, h, w = (int(v) for v in slot["meta"])
    if frame_id <= 0:
        return 0, None
    return frame_id, slot["rgb"].reshape(-1)[: h * w * 3].reshape(h, w, 3)


def _worker_logging(endpoint: Endpoint) -> None:
    root = logging.getLogger()
    root.handlers[:] = [BusLogHandler(endpoint)]
    root.setLevel(logging.INFO)


# --------------------------------------------------------------------------
# Camera worker process
# --------------------------------------------------------------------------
def camera_worker(conn, cam_cfg: CameraConfig, motion_cfg: MotionConfig, screen, aspect: float,
                  force_dummy: bool, frames_spec, small_spec, motion_spec) -> None:
    endpoint = Endpoint(conn)
    _worker_logging(endpoint)
    frames = TripleBuffer.attach(frames_spec)
    small = TripleBuffer.attach(small_spec)
    motion = TripleBuffer.attach(motion_spec)
    detector = MotionDetector(motion_cfg, tuple(screen))
    small_size = (SMALL_W, max(1, round(SMALL_W / aspect)))

    def on_frame(rgb: np.ndarray, frame_id: int) -> None:
        put_frame(frames, rgb, frame_id)
        put_frame(small, cv2.resize(rgb, small_size, interpolation=cv2.INTER_AREA), frame_id)
        snap, slot = detector._snap, motion.back()
        for name in ("mask", "integral", "valid_integral", "gx_integral", "gy_integral"):
            slot[name][...] = getattr(snap, name)
        slot["meta"][:] = (snap.global_motion, snap.timestamp, snap.latency_ms)
        motion.publish()

    camera = Camera(cam_cfg, detector, force_dummy=force_dummy, aspect=aspect, on_frame=on_frame)

    def status() -> None:
        endpoint.send("camera", status=camera.status, source=camera.source_name,
                      dummy=camera.is_dummy, fps=camera.fps)

    try:
        camera.start()
        status()
        last = time.monotonic()
        while True:
            for topic, data in endpoint.poll():
                if topic == "stop":
                    return
                if topic == "pointer":
                    camera.set_pointer(data.get("x"), data.get("y"), data.get("pressed", False))
            if time.monotonic() - last >= 1.0:
                last = time.monotonic()
                status()
            conn.poll(0.05)  # sleep until the next command (or 50 ms)
    except Exception as exc:  # pragma: no cover - reported to the game, which restarts us
        logging.getLogger(__name__).exception("Camera worker failed: %s", exc)
    finally:
        camera.stop()
        for b in (frames, small, motion):
            b.close()


# --------------------------------------------------------------------------
# Tracking worker process (MediaPipe)
# --------------------------------------------------------------------------
class _SharedFrames:
    """Camera-like reader of the small frames for the MediaPipe threads (thread-safe, copies)."""

    def __init__(self, buf: TripleBuffer):
        self.buf = buf
        self._lock = threading.Lock()
        self._cache: tuple[int, np.ndarray | None] = (0, None)

    def get_frame(self) -> tuple[int, np.ndarray | None]:
        with self._lock:
            new, slot = self.buf.latest()
            if new:
                fid, frame = get_frame(slot)
                self._cache = (fid, None if frame is None else frame.copy())
            return self._cache


def tracking_worker(conn, hands_model: str | None, max_hands: int, body_model: str | None, screen,
                    small_spec, hands_spec, body_spec) -> None:
    from .body import MediaPipeBody
    from .hands import MediaPipeHands

    endpoint = Endpoint(conn)
    _worker_logging(endpoint)
    small, hands_buf, body_buf = (TripleBuffer.attach(s) for s in (small_spec, hands_spec, body_spec))
    frames = _SharedFrames(small)
    hands = body = None
    hands_on = body_on = False
    try:
        if hands_model:
            try:
                hands = MediaPipeHands(frames, hands_model, tuple(screen), max_hands)
            except Exception as exc:
                endpoint.send("tracking_error", what="hands", error=str(exc))
        last_stats = time.monotonic()
        while True:
            for topic, data in endpoint.poll():
                if topic == "stop":
                    return
                if topic == "hands" and hands is not None:
                    hands_on = bool(data["enabled"])
                    (hands.start if hands_on else hands.stop)()
                elif topic == "hands_interval" and hands is not None:
                    hands.interval = float(data["interval"])
                elif topic == "body" and body_model:
                    body_on = bool(data["enabled"])
                    if body_on and body is None:
                        try:
                            body = MediaPipeBody(frames, body_model)
                        except Exception as exc:
                            endpoint.send("tracking_error", what="body", error=str(exc))
                            body_on = False
                    if body is not None:
                        (body.start if body_on else body.stop)()
            if hands_on:
                found = hands.get_hands()
                slot = hands_buf.back()
                for i, h in enumerate(found[:MAX_HANDS]):
                    slot["hands"][i] = (h.x, h.y, h.grab, h.pinch, h.point, h.fist, h.tip_x, h.tip_y, h.index)
                slot["meta"][:] = (min(len(found), MAX_HANDS), hands._stamp)
                hands_buf.publish()
            if body_on and body is not None:
                mask = body.get_mask()
                slot = body_buf.back()
                if mask is not None:
                    slot["mask"][...] = mask
                slot["meta"][:] = (mask is not None, body._stamp)
                body_buf.publish()
            if time.monotonic() - last_stats >= 1.0:
                last_stats = time.monotonic()
                endpoint.send("tracking", hands_ms=hands.latency_ms if hands else 0.0,
                              body_ms=body.latency_ms if body else 0.0)
            time.sleep(0.008)
    except Exception as exc:  # pragma: no cover
        logging.getLogger(__name__).exception("Tracking worker failed: %s", exc)
    finally:
        for src in (hands, body):
            if src is not None:
                src.close()
        for b in (small, hands_buf, body_buf):
            b.close()


# --------------------------------------------------------------------------
# Game-process side
# --------------------------------------------------------------------------
class RemoteCamera:
    """Same interface as :class:`camcraze.engine.camera.Camera`, fed by the camera process."""

    def __init__(self, vision: VisionProcesses):
        self.vision = vision
        self.status = "init"
        self.source_name = "?"
        self.is_dummy = True
        self.fps = 0.0
        self._last = (0, None)

    def start(self) -> None:
        self.vision.start_camera()

    def stop(self) -> None:
        self.vision.close()

    def set_pointer(self, x_norm, y_norm, pressed: bool = False) -> None:
        if self.is_dummy:
            self.vision.bus.send("camera", "pointer", x=x_norm, y=y_norm, pressed=pressed)

    def get_frame(self) -> tuple[int, np.ndarray | None]:
        """Newest frame; the array stays valid until the next call (no copy)."""
        new, slot = self.vision.frames.latest()
        if new:
            self._last = get_frame(slot)
        return self._last


class SharedMotion(MotionDetector):
    """The game-side MotionDetector: same queries, data computed in the camera process."""

    name = "framediff (process)"

    def __init__(self, vision: VisionProcesses, cfg: MotionConfig, screen_size):
        super().__init__(cfg, screen_size)
        self.vision = vision
        self._zero = np.zeros((self.ph, self.pw), np.float32)

    def process(self, frame_bgr, timestamp=None) -> None:  # done in the camera process
        pass

    def refresh(self) -> None:
        """Takes the newest motion data – once per game frame, so all queries agree."""
        new, s = self.vision.motion_buf.latest()
        if new:
            g, ts, lat = (float(v) for v in s["meta"])
            self._snap = MotionSnapshot(s["mask"], s["integral"], self._zero, self._zero, s["valid_integral"],
                                        s["gx_integral"], s["gy_integral"], g, ts, lat)


class RemoteHands(HandSource):
    def __init__(self, vision: VisionProcesses):
        self.vision = vision
        self._interval = 0.0
        self._hands: list[Hand] = []

    @property
    def latency_ms(self) -> float:
        return self.vision.hands_ms

    @property
    def interval(self) -> float:
        return self._interval

    @interval.setter
    def interval(self, value: float) -> None:
        if value != self._interval:
            self._interval = value
            self.vision.bus.send("tracking", "hands_interval", interval=value)

    def start(self) -> None:
        self.vision.start_tracking()
        self.vision.bus.send("tracking", "hands", enabled=True)

    def stop(self) -> None:
        self.vision.bus.send("tracking", "hands", enabled=False)

    def get_hands(self) -> list[Hand]:
        new, slot = self.vision.hands_buf.latest()
        count, stamp = int(slot["meta"][0]), float(slot["meta"][1])
        if new:
            self._hands = [Hand(float(r[0]), float(r[1]), bool(r[2]), float(r[3]), point=bool(r[4]),
                                fist=bool(r[5]), tip_x=float(r[6]), tip_y=float(r[7]), index=float(r[8]))
                           for r in slot["hands"][:count]]
        if time.monotonic() - stamp > STALE_S:
            return []
        return list(self._hands)


class RemoteBody(BodySource):
    def __init__(self, vision: VisionProcesses):
        self.vision = vision

    @property
    def latency_ms(self) -> float:
        return self.vision.body_ms

    def start(self) -> None:
        self.vision.start_tracking()
        self.vision.bus.send("tracking", "body", enabled=True)

    def stop(self) -> None:
        self.vision.bus.send("tracking", "body", enabled=False)

    def get_mask(self) -> np.ndarray | None:
        _, slot = self.vision.body_buf.latest()
        valid, stamp = slot["meta"]
        if not valid or time.monotonic() - float(stamp) > 0.5:
            return None
        return slot["mask"].copy()


class VisionProcesses:
    """Starts, feeds and supervises the camera and tracking processes."""

    def __init__(self, cam_cfg: CameraConfig, motion_cfg: MotionConfig, screen, force_dummy: bool = False):
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        self.ctx = mp.get_context("spawn")  # never fork a process that has SDL/GL state
        self.cam_cfg, self.motion_cfg = cam_cfg, motion_cfg
        self.screen = tuple(screen)
        self.aspect = self.screen[0] / self.screen[1]
        self.force_dummy = force_dummy
        cap_w = max(cam_cfg.width, 640)
        lock = self.ctx.Lock
        self.frames = TripleBuffer(frame_fields(cap_w, max(1, round(cap_w / self.aspect))), lock())
        self.small = TripleBuffer(frame_fields(SMALL_W, max(1, round(SMALL_W / self.aspect))), lock())
        self.motion_buf = TripleBuffer(motion_fields(motion_cfg.process_width, motion_cfg.process_height), lock())
        self.hands_buf = TripleBuffer(HANDS_FIELDS, lock())
        self.body_buf = TripleBuffer(BODY_FIELDS, lock())
        self.bus = ProcessBus()
        self.bus.subscribe("log", self._on_log)
        self.bus.subscribe("camera", self._on_camera)
        self.bus.subscribe("tracking", self._on_tracking)
        self.bus.subscribe("tracking_error", self._on_tracking_error)
        self.camera = RemoteCamera(self)
        self.motion = SharedMotion(self, motion_cfg, self.screen)
        self.processes: dict[str, mp.Process] = {}
        self.restarts: dict[str, int] = {}
        self.models: tuple = (None, 2, None)
        self.hands_ms = self.body_ms = 0.0
        self._camera_seen = False
        self._next_check = 0.0
        self.closed = False

    # ---------------------------------------------------------- processes
    def _spawn(self, name: str, target, args: tuple) -> None:
        parent, child = self.ctx.Pipe()
        proc = self.ctx.Process(target=target, args=(child, *args), name=f"camcraze-{name}", daemon=True)
        proc.start()
        child.close()
        self.processes[name] = proc
        self.bus.add(name, Endpoint(parent))
        self._args = getattr(self, "_args", {})
        self._args[name] = (target, args)

    def start_camera(self) -> None:
        if "camera" in self.processes:
            return
        self._spawn("camera", camera_worker, (self.cam_cfg, self.motion_cfg, self.screen, self.aspect,
                                              self.force_dummy, self.frames.spec(), self.small.spec(),
                                              self.motion_buf.spec()))
        deadline = time.monotonic() + START_TIMEOUT  # opening a webcam can take a few seconds
        while not self._camera_seen and time.monotonic() < deadline:
            self.bus.poll()
            if not self.processes["camera"].is_alive():
                raise RuntimeError("camera process ended during start")
            time.sleep(0.02)
        if not self._camera_seen:
            raise RuntimeError("camera process did not report in time")

    def set_models(self, hands_model: str | None, max_hands: int, body_model: str | None) -> None:
        self.models = (hands_model, max_hands, body_model)

    def start_tracking(self) -> None:
        if "tracking" in self.processes:
            return
        hands_model, max_hands, body_model = self.models
        self._spawn("tracking", tracking_worker, (hands_model, max_hands, body_model, self.screen,
                                                  self.small.spec(), self.hands_buf.spec(),
                                                  self.body_buf.spec()))

    def poll(self) -> None:
        """Once per game frame: handle bus messages; once a second: restart crashed workers."""
        self.bus.poll()
        now = time.monotonic()
        if now < self._next_check or self.closed:
            return
        self._next_check = now + 1.0
        for name, proc in list(self.processes.items()):
            if proc.is_alive():
                continue
            count = self.restarts.get(name, 0)
            if count >= MAX_RESTARTS:
                continue
            self.restarts[name] = count + 1
            log.error("%s process ended (exit code %s) – restarting (%d/%d)", name, proc.exitcode,
                      count + 1, MAX_RESTARTS)
            target, args = self._args[name]
            del self.processes[name]
            self._spawn(name, target, args)
            if name == "tracking":  # tell the new worker what was switched on
                self.bus.send("tracking", "hands", enabled=True)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for name in self.processes:
            self.bus.send(name, "stop")
        for proc in self.processes.values():
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
        self.camera._last = (0, None)
        self.motion._snap = None
        for buf in (self.frames, self.small, self.motion_buf, self.hands_buf, self.body_buf):
            buf.close()

    # ------------------------------------------------------------- events
    @staticmethod
    def _on_log(topic: str, data: dict) -> None:
        logging.getLogger(data.get("name", "worker")).log(data.get("level", logging.INFO), "%s",
                                                          data.get("message", ""))

    def _on_camera(self, topic: str, data: dict) -> None:
        cam = self.camera
        if cam.status != data["status"] and self._camera_seen:
            log.info("Camera status: %s (%s)", data["status"], data["source"])
        cam.status, cam.source_name, cam.is_dummy, cam.fps = (data["status"], data["source"],
                                                              data["dummy"], data["fps"])
        self._camera_seen = True

    def _on_tracking(self, topic: str, data: dict) -> None:
        self.hands_ms, self.body_ms = data.get("hands_ms", 0.0), data.get("body_ms", 0.0)

    @staticmethod
    def _on_tracking_error(topic: str, data: dict) -> None:
        log.warning("%s tracking unavailable: %s", data.get("what"), data.get("error"))
