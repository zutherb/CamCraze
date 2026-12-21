"""Configuration: loads ``config.json`` and fills in defaults for missing values."""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class CameraConfig:
    source: str = "auto"  # auto (USB webcam if plugged in, else Raspberry Pi camera), picamera2, uvc
    index: int = 0
    device: str = "/dev/video0"
    width: int = 1280  # sharp background on a 1080p screen; detection works on scaled-down copies
    height: int = 720
    fps: int = 30
    fourcc: str = "MJPG"
    mirror: bool = True
    fallback_to_dummy: bool = True


@dataclass
class MotionConfig:
    process_width: int = 320
    process_height: int = 180
    threshold: int = 25
    blur_kernel: int = 5
    dilate_iterations: int = 2
    sensitivity: float = 1.0
    history_seconds: float = 0.5


@dataclass
class DisplayConfig:
    width: int = 1920
    height: int = 1080
    fullscreen: bool = True
    fps: int = 60
    renderer: str = "gpu"  # "gpu" (SDL2 Renderer/Texture) or "software"
    vsync: bool = True
    monitor: int = 1  # 1 = primary monitor, 2 = second, ... (see --list-monitors)


@dataclass
class AudioConfig:
    enabled: bool = True
    volume: float = 0.8
    music_dir: str = "assets/music"


@dataclass
class GestureConfig:
    back_enabled: bool = True  # wave both hands above the head = Esc / B
    dwell: float = 1.2  # hold time in menus and dialogs (seconds)
    dwell_in_game: float = 2.0  # longer while playing to avoid accidental pauses
    threshold: float = 0.10


@dataclass
class HandsConfig:
    enabled: bool = True  # hand tracking for games that use it (Block Storm); needs mediapipe
    model: str = "assets/models/hand_landmarker.task"
    max_hands: int = 2


@dataclass
class BodyConfig:
    enabled: bool = True  # body tracking for games that use it (Wall Rush); needs mediapipe
    model: str = "assets/models/selfie_segmenter.tflite"


@dataclass
class RobotConfig:
    """Optional robot mascot reached through its MCP server (see camcraze/integrations/robot.py)."""

    enabled: bool = False
    url: str = "https://picrawler.local:8090/mcp"
    token: str = ""  # better: token_file or $CAMCRAZE_ROBOT_TOKEN
    token_file: str = ""
    ca_file: str = ""  # CA certificate of the robot (its own local CA)
    language: str = "de"  # language of the spoken phrases: de / en
    speak: bool = True  # needs a client with say = true on the robot
    react_to_lives: bool = True
    timeout_s: float = 30.0
    # movements the robot may make; the default keeps all feet in place (shelf-safe)
    actions: list = field(default_factory=lambda: ["stand", "sit", "nod", "shake head",
                                                     "look up", "look down", "look left", "look right"])


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    gestures: GestureConfig = field(default_factory=GestureConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    # camera, motion detection and hand/body tracking in worker processes (real parallelism);
    # off = threads in the game process (tests, or if processes cause trouble)
    multiprocess: bool = True
    hands: HandsConfig = field(default_factory=HandsConfig)
    body: BodyConfig = field(default_factory=BodyConfig)
    menu_motion_select: bool = True
    debug: bool = False
    highscores_file: str = "highscores.json"
    # Base directory that relative paths are resolved against (not part of the JSON).
    root: Path = field(default_factory=lambda: app_root(), repr=False)

    # ------------------------------------------------------------------ paths
    def resolve(self, path: str | os.PathLike[str]) -> Path:
        p = Path(path).expanduser()
        return p if p.is_absolute() else self.root / p

    @property
    def highscores_path(self) -> Path:
        return self.resolve(self.highscores_file)

    @property
    def music_path(self) -> Path:
        return self.resolve(self.audio.music_dir)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("root", None)
        return data


def app_root() -> Path:
    """Directory holding config.json, highscores and user assets.

    Order: ``$CAMCRAZE_HOME`` → directory of the PyInstaller bundle →
    project root (development).
    """
    env = os.environ.get("CAMCRAZE_HOME")
    if env:
        return Path(env).expanduser()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def _merge(target: Any, data: dict[str, Any], prefix: str = "") -> None:
    known = {f.name: f for f in fields(target)}
    for key, value in data.items():
        if key not in known or key == "root":
            log.warning("Ignoring unknown config key: %s%s", prefix, key)
            continue
        current = getattr(target, key)
        if is_dataclass(current):
            if isinstance(value, dict):
                _merge(current, value, f"{prefix}{key}.")
            else:
                log.warning("Config section %s%s must be an object", prefix, key)
            continue
        try:
            if isinstance(current, bool):
                value = bool(value)
            elif isinstance(current, int):
                value = int(value)
            elif isinstance(current, float):
                value = float(value)
            elif isinstance(current, str):
                value = str(value)
        except (TypeError, ValueError):
            log.warning("Invalid value for %s%s: %r – keeping default", prefix, key, value)
            continue
        setattr(target, key, value)


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    cfg = Config()
    cfg_path = Path(path) if path else cfg.root / "config.json"
    if path:
        cfg.root = cfg_path.resolve().parent
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _merge(cfg, data)
            else:
                log.warning("config.json must contain a JSON object")
        except (OSError, json.JSONDecodeError) as exc:
            log.error("Could not read config.json (%s) – using defaults", exc)
    else:
        log.info("No config.json at %s – using defaults", cfg_path)
    _sanitize(cfg)
    return cfg


def _sanitize(cfg: Config) -> None:
    m = cfg.motion
    m.blur_kernel = max(1, m.blur_kernel | 1)  # GaussianBlur needs an odd kernel
    m.threshold = min(255, max(1, m.threshold))
    m.sensitivity = min(5.0, max(0.05, m.sensitivity))
    m.process_width = max(32, m.process_width)
    m.process_height = max(18, m.process_height)
    m.dilate_iterations = max(0, m.dilate_iterations)
    cfg.display.fps = max(10, cfg.display.fps)
    cfg.audio.volume = min(1.0, max(0.0, cfg.audio.volume))
    cfg.camera.fps = max(1, cfg.camera.fps)
    g = cfg.gestures
    g.dwell = max(0.3, g.dwell)
    g.dwell_in_game = max(0.3, g.dwell_in_game)
    g.threshold = min(1.0, max(0.01, g.threshold))
    cfg.display.monitor = max(1, int(cfg.display.monitor))
    if cfg.display.renderer not in ("gpu", "software"):
        log.warning("Unknown display.renderer=%r – using 'gpu'", cfg.display.renderer)
        cfg.display.renderer = "gpu"
