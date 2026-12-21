"""Vision in worker processes: shared-memory buffers, process bus, workers."""

from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pygame
import pytest

from camcraze.app import App
from camcraze.engine.bus import Endpoint, ProcessBus
from camcraze.engine.config import Config
from camcraze.engine.shm import TripleBuffer

ROOT = Path(__file__).resolve().parent.parent


def test_triple_buffer_newest_wins_and_views_stay_stable():
    ctx = mp.get_context("spawn")
    w = TripleBuffer({"v": ((4,), "int64")}, ctx.Lock())
    r = TripleBuffer.attach(w.spec())
    try:
        assert r.latest()[0] is False
        for value in (1, 2, 3):  # the reader is slow: only the newest counts
            w.back()["v"][:] = value
            w.publish()
        new, view = r.latest()
        assert new and view["v"][0] == 3
        for value in (4, 5):  # the writer goes on; the reader's slot is not touched
            w.back()["v"][:] = value
            w.publish()
        assert view["v"][0] == 3
        new, view = r.latest()
        assert new and view["v"][0] == 5
        assert r.latest()[0] is False
    finally:
        r.close()
        w.close()


def test_process_bus_dispatches_by_topic():
    a, b = mp.Pipe()
    bus = ProcessBus()
    bus.add("worker", Endpoint(a))
    got = []
    bus.subscribe("camera", lambda topic, data: got.append((topic, data)))
    Endpoint(b).send("camera", status="dummy")
    Endpoint(b).send("other", x=1)
    bus.poll()
    assert got == [("camera", {"status": "dummy", "worker": "worker"})]


@pytest.fixture
def mp_app(tmp_path):
    cfg = Config()
    cfg.root = ROOT
    cfg.highscores_file = str(tmp_path / "highscores.json")
    cfg.display.fullscreen, cfg.display.renderer, cfg.audio.enabled = False, "software", False
    app = App(cfg, force_dummy=True)
    yield app
    app.shutdown()


def _steps(app, n, pointer=None):
    peak = 0.0
    for i in range(n):
        if pointer:
            app.camera.set_pointer(*pointer(i), True)
        app.step(1 / 60)
        peak = max(peak, app.tracker.get_global_motion())
        time.sleep(1 / 120)
    return peak


def test_app_runs_vision_in_worker_processes(mp_app):
    app = mp_app
    assert app.vision is not None and app.camera.status == "dummy"
    assert app.vision.processes["camera"].is_alive()
    first = app.camera.get_frame()[0]
    peak = _steps(app, 90, pointer=lambda i: (0.3 + 0.2 * ((i // 6) % 2), 0.4))
    frame_id, frame = app.camera.get_frame()
    assert frame_id > first and frame.shape[2] == 3
    assert peak > 0.01  # the dummy hand moved: motion computed in the camera process arrived


def test_shutdown_stops_workers_and_frees_shared_memory(tmp_path):
    cfg = Config()
    cfg.root = ROOT
    cfg.highscores_file = str(tmp_path / "h.json")
    cfg.display.fullscreen, cfg.display.renderer, cfg.audio.enabled = False, "software", False
    app = App(cfg, force_dummy=True)
    procs = list(app.vision.processes.values())
    names = [b.name for b in (app.vision.frames, app.vision.motion_buf)]
    app.shutdown()
    assert all(not p.is_alive() for p in procs)
    from multiprocessing import shared_memory

    for name in names:
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)


def test_crashed_camera_process_is_restarted(mp_app):
    app = mp_app
    proc = app.vision.processes["camera"]
    proc.terminate()
    proc.join(2)
    app.vision._next_check = 0
    app.step(1 / 60)
    new = app.vision.processes["camera"]
    assert new is not proc
    deadline = time.monotonic() + 10
    before = app.camera.get_frame()[0]
    while app.camera.get_frame()[0] == before and time.monotonic() < deadline:
        app.step(1 / 60)
        time.sleep(0.02)
    assert app.camera.get_frame()[0] != before  # frames flow again


def test_hand_tracking_in_the_tracking_process():
    """A real MediaPipe run in the worker: a fist photo arrives as a grabbing hand."""
    from camcraze.engine.hands import _import_mediapipe

    try:
        _import_mediapipe()
    except ImportError:
        pytest.skip("mediapipe not installed")
    import cv2

    from camcraze.engine.config import CameraConfig, MotionConfig
    from camcraze.engine.vision import RemoteHands, VisionProcesses, put_frame

    vision = VisionProcesses(CameraConfig(), MotionConfig(), (1920, 1080))
    vision.set_models(str(ROOT / "assets/models/hand_landmarker.task"), 1, None)
    img = cv2.cvtColor(cv2.resize(cv2.imread(str(ROOT / "tests/data/fist.jpg")), (640, 360)), cv2.COLOR_BGR2RGB)
    hands = RemoteHands(vision)
    try:
        hands.start()
        found, deadline, fid = [], time.monotonic() + 20, 0
        while not found and time.monotonic() < deadline:
            fid += 1
            put_frame(vision.small, img, fid)  # what the camera process would do
            vision.poll()
            time.sleep(0.05)
            found = hands.get_hands()
        assert found and found[0].grab
        assert vision.processes["tracking"].is_alive()
    finally:
        vision.close()


def test_threads_when_processes_are_off(tmp_path):
    cfg = Config()
    cfg.root = ROOT
    cfg.highscores_file = str(tmp_path / "h.json")
    cfg.display.fullscreen, cfg.display.renderer, cfg.audio.enabled = False, "software", False
    cfg.multiprocess = False
    app = App(cfg, force_dummy=True)
    try:
        assert app.vision is None and app.camera.__class__.__name__ == "Camera"
    finally:
        app.shutdown()
        pygame.quit()
