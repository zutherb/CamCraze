"""Config, highscores, sound synthesis, input mapping and the camera thread."""

from __future__ import annotations

import json
import time

import numpy as np
import pygame
import pytest

from camcraze.engine import sound
from camcraze.engine.camera import Camera, DummySource, crop_to_aspect
from camcraze.engine.config import CameraConfig, load_config
from camcraze.engine.highscores import MAX_ENTRIES, Highscores
from camcraze.engine.input import Action, InputHandler, _Device
from camcraze.engine.motion import MotionDetector


# ---------------------------------------------------------------- config
def test_config_defaults_and_merge(tmp_path):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"camera": {"index": 2, "mirror": False}, "motion": {"blur_kernel": 4},
                             "debug": True, "bogus": 1}))
    cfg = load_config(p)
    assert cfg.camera.index == 2 and cfg.camera.mirror is False
    assert cfg.camera.width == 1280  # default kept
    assert cfg.motion.blur_kernel == 5  # forced odd
    assert cfg.debug is True
    assert cfg.root == tmp_path
    assert cfg.highscores_path == tmp_path / "highscores.json"


def test_config_broken_json_falls_back(tmp_path):
    p = tmp_path / "config.json"
    p.write_text("{nope")
    cfg = load_config(p)
    assert cfg.display.width == 1920


def test_shipped_config_is_valid():
    from pathlib import Path

    data = json.loads((Path(__file__).parents[1] / "config.json").read_text())
    cfg = load_config(Path(__file__).parents[1] / "config.json")
    assert data["camera"]["width"] == cfg.camera.width


# ---------------------------------------------------------------- highscores
def test_highscores_ranking_and_persistence(tmp_path):
    hs = Highscores(tmp_path / "hs.json")
    assert hs.best("g") == 0
    assert hs.submit("g", 0) is None
    assert hs.submit("g", 50) == 1
    assert hs.submit("g", 80) == 1
    assert hs.submit("g", 60) == 2
    for s in range(10, 10 + MAX_ENTRIES):
        hs.submit("g", s)
    assert len(hs.top("g")) == MAX_ENTRIES
    assert hs.submit("g", 1) is None
    again = Highscores(tmp_path / "hs.json")
    assert again.best("g") == 80


def test_highscores_corrupt_file(tmp_path):
    p = tmp_path / "hs.json"
    p.write_text("[1, 2")
    assert Highscores(p).best("x") == 0


# ---------------------------------------------------------------- sound
@pytest.mark.parametrize("name", sorted(sound.SYNTHS))
def test_synth_sounds_are_valid(name):
    data = sound.SYNTHS[name]()
    assert data.dtype == np.float32
    assert 0.01 < len(data) / sound.SAMPLE_RATE < 2.0
    assert np.max(np.abs(data)) <= 1.0
    assert np.max(np.abs(data)) > 0.1


def test_beat_loop_length():
    beat = sound.synth_beat(120, 2)
    assert len(beat) == int(2 * 4 * 0.5 * sound.SAMPLE_RATE)
    assert np.max(np.abs(beat)) <= 1.0


def test_to_pcm_stereo_int16():
    pcm = sound.to_pcm(np.array([0.0, 1.0, -1.0, 2.0], np.float32), channels=2)
    assert pcm.shape == (4, 2) and pcm.dtype == np.int16
    assert pcm[1, 0] == 32767 and pcm[3, 1] == 32767


def test_sound_manager_without_audio_is_silent(tmp_path):
    m = sound.SoundManager(enabled=False, music_dir=tmp_path)
    m.play("pop")
    m.start_music()
    m.pause_music()
    m.resume_music()
    m.stop_music()
    assert m.music_files() == []


def test_music_files_are_found(tmp_path):
    (tmp_path / "a.ogg").write_bytes(b"x")
    (tmp_path / "b.txt").write_bytes(b"x")
    m = sound.SoundManager(enabled=False, music_dir=tmp_path)
    assert [p.name for p in m.music_files()] == ["a.ogg"]


# ---------------------------------------------------------------- input
@pytest.fixture
def handler():
    pygame.init()
    h = InputHandler()
    yield h
    pygame.quit()


def key(k, mod=0):
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=mod)


def test_keyboard_mapping(handler):
    assert handler.process_event(key(pygame.K_LEFT)) == [Action.LEFT]
    assert handler.process_event(key(pygame.K_RETURN)) == [Action.CONFIRM]
    assert handler.process_event(key(pygame.K_ESCAPE)) == [Action.BACK]
    assert handler.process_event(key(pygame.K_d)) == [Action.DEBUG]
    assert handler.process_event(key(pygame.K_F4, pygame.KMOD_ALT)) == [Action.QUIT]
    assert handler.process_event(pygame.event.Event(pygame.QUIT)) == [Action.QUIT]


def test_controller_buttons_and_start_select_combo(handler):
    handler.devices[7] = _Device("controller", object())

    def btn(b, down=True):
        t = pygame.CONTROLLERBUTTONDOWN if down else pygame.CONTROLLERBUTTONUP
        return handler.process_event(pygame.event.Event(t, instance_id=7, button=b))

    assert btn(pygame.CONTROLLER_BUTTON_A) == [Action.CONFIRM]
    assert btn(pygame.CONTROLLER_BUTTON_B) == [Action.BACK]
    assert btn(pygame.CONTROLLER_BUTTON_DPAD_UP) == [Action.UP]
    assert btn(pygame.CONTROLLER_BUTTON_START) == [Action.PAUSE]
    assert btn(pygame.CONTROLLER_BUTTON_BACK) == [Action.MENU]  # Start held + Select
    btn(pygame.CONTROLLER_BUTTON_START, down=False)
    btn(pygame.CONTROLLER_BUTTON_BACK, down=False)
    assert btn(pygame.CONTROLLER_BUTTON_BACK) == []
    assert btn(pygame.CONTROLLER_BUTTON_GUIDE) == [Action.MENU]


def test_raw_joystick_hat_and_stick_repeat(handler):
    handler.devices[3] = _Device("joystick", object())
    hat = pygame.event.Event(pygame.JOYHATMOTION, instance_id=3, hat=0, value=(1, 0))
    assert handler.process_event(hat) == [Action.RIGHT]
    axis = pygame.event.Event(pygame.JOYAXISMOTION, instance_id=3, axis=1, value=-0.9)
    assert handler.process_event(axis) == [Action.UP]
    assert handler.process_event(axis) == []  # no repeat on the same event
    assert handler.update(0.2) == []
    assert handler.update(0.3) == [Action.UP]  # auto repeat after delay
    centre = pygame.event.Event(pygame.JOYAXISMOTION, instance_id=3, axis=1, value=0.0)
    handler.process_event(centre)
    assert handler.update(1.0) == []
    btn = pygame.event.Event(pygame.JOYBUTTONDOWN, instance_id=3, button=0)
    assert handler.process_event(btn) == [Action.CONFIRM]


def test_events_from_unknown_devices_are_ignored(handler):
    ev = pygame.event.Event(pygame.JOYBUTTONDOWN, instance_id=99, button=0)
    assert handler.process_event(ev) == []


# ---------------------------------------------------------------- camera
def test_crop_to_aspect():
    assert crop_to_aspect(np.zeros((480, 640, 3))).shape[:2] == (360, 640)
    assert crop_to_aspect(np.zeros((360, 800, 3))).shape[:2] == (360, 640)
    assert crop_to_aspect(np.zeros((360, 640, 3))).shape[:2] == (360, 640)


def test_dummy_source_draws_pointer():
    src = DummySource(320, 180, realtime=False)
    src.open()
    _, a = src.read()
    src.set_pointer(0.5, 0.5)
    _, b = src.read()
    assert not np.array_equal(a, b)
    assert np.array_equal(a[:20, :20], b[:20, :20])


def test_camera_thread_falls_back_to_dummy_and_feeds_tracker():
    det = MotionDetector()
    cam = Camera(CameraConfig(fps=60), det, force_dummy=True)
    cam.start()
    try:
        assert cam.is_dummy
        deadline = time.monotonic() + 3.0
        x, seen = 0.1, 0.0
        while time.monotonic() < deadline and seen == 0.0:
            x = 0.9 if x < 0.5 else 0.1
            cam.set_pointer(x, 0.5)
            for _ in range(10):  # frames between pointer moves are static → sample often
                seen = max(seen, det.get_global_motion())
                time.sleep(0.005)
        assert seen > 0.0
        fid, frame = cam.get_frame()
        assert fid > 0 and frame.shape == (360, 640, 3)
    finally:
        cam.stop()


# ---------------------------------------------------------------- display sizing
def test_fit_size_keeps_aspect_and_never_upscales_windows():
    from camcraze.engine.display import fit_size

    assert fit_size((1920, 1080), (1249, 812)) == (1249, 702)  # MacBook desktop * 0.85
    assert fit_size((1920, 1080), (3840, 2160)) == (1920, 1080)  # capped at 1x
    assert fit_size((1920, 1080), (3840, 2160), max_scale=10) == (3840, 2160)


def test_letterbox_for_16_10_and_4k():
    from camcraze.engine.display import letterbox

    box = letterbox((1920, 1080), (1920, 1200))
    assert (box.w, box.h, box.y) == (1920, 1080, 60)  # black bars top/bottom
    assert letterbox((1920, 1080), (1280, 720)) == pygame.Rect(0, 0, 1280, 720)
    assert letterbox((1920, 1080), (3840, 2160)).size == (3840, 2160)


def test_software_window_maps_mouse_to_logical(app):
    d = app.display
    assert d._scaled_output
    box_w, box_h = d.output_size()
    x, y = d.to_logical((box_w // 2, box_h // 2))
    assert abs(x - 960) < 5 and abs(y - 540) < 5


def test_monitor_index_is_one_based_and_falls_back():
    from camcraze.engine.display import monitor_index

    assert monitor_index(1, 3) == 0
    assert monitor_index(3, 3) == 2
    assert monitor_index(4, 3) == 0  # unplugged monitor → primary
    assert monitor_index(2, 0) == 0  # headless


def test_list_monitors(capsys):
    from camcraze import app as app_module

    assert app_module.main(["--list-monitors"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert all(line.startswith("monitor ") for line in lines)


def _fake_sysfs(tmp_path, devices):
    """devices: name -> (driver, index)"""
    root = tmp_path / "video4linux"
    for name, (driver, index) in devices.items():
        node = root / name
        (node / "device").mkdir(parents=True)
        drv = tmp_path / "drivers" / driver
        drv.mkdir(parents=True, exist_ok=True)
        (node / "device" / "driver").symlink_to(drv)
        (node / "index").write_text(f"{index}\n")
    return str(root)


def test_usb_cameras_ignores_the_pi_camera_interface(tmp_path):
    from camcraze.engine.camera import usb_cameras

    pi = {"video0": ("rp1-cfe", 0), "video1": ("rp1-cfe", 1), "video19": ("rpi-hevc-dec", 0)}
    assert usb_cameras(_fake_sysfs(tmp_path / "a", pi)) == []
    pi.update({"video8": ("uvcvideo", 0), "video9": ("uvcvideo", 1)})
    assert usb_cameras(_fake_sysfs(tmp_path / "b", pi)) == ["/dev/video8"]
    assert usb_cameras(str(tmp_path / "missing")) == []


def test_camera_source_choice(monkeypatch):
    from camcraze.engine import camera as cam_mod
    from camcraze.engine.config import CameraConfig

    cfg = CameraConfig()
    cam = cam_mod.Camera(cfg, None, force_dummy=True)
    kinds = lambda: [(type(s).__name__, getattr(s, "device", None)) for s in cam._candidates()]
    monkeypatch.setattr(cam_mod.sys, "platform", "linux")
    monkeypatch.setattr(cam_mod.PiCamera2Source, "available", staticmethod(lambda: True))
    monkeypatch.setattr(cam_mod, "usb_cameras", lambda: [])
    assert kinds() == [("PiCamera2Source", None)]  # no webcam: Pi camera
    monkeypatch.setattr(cam_mod, "usb_cameras", lambda: ["/dev/video8"])
    assert kinds() == [("UVCSource", "/dev/video8")]  # webcam plugged in: webcam
    monkeypatch.setattr(cam_mod.PiCamera2Source, "available", staticmethod(lambda: False))
    monkeypatch.setattr(cam_mod, "usb_cameras", lambda: [])
    assert kinds() == [("UVCSource", None)]  # neither: plain default device
    monkeypatch.setattr(cam_mod.sys, "platform", "darwin")
    assert kinds() == [("UVCSource", None)]  # macOS/Windows: OpenCV's camera index
    cfg.source = "picamera2"
    assert kinds() == [("PiCamera2Source", None)]
    cfg.source = "uvc"
    assert kinds() == [("UVCSource", None)]


def test_app_hands_the_gil_over_often(app):
    import sys

    assert sys.getswitchinterval() <= 0.001  # camera/tracking threads must not starve
