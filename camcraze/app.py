"""Application: main loop, scene switching and debug overlay."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import numpy as np
import pygame

from . import __version__
from .engine import gfx
from .engine.camera import Camera
from .engine.config import Config, load_config
from .engine.display import Display
from .engine.events import EventBus
from .engine.gestures import TwoHandWave
from .engine.highscores import Highscores
from .engine.input import Action, InputHandler
from .engine.motion import MotionDetector
from .engine.sound import SoundManager
from .engine.tracker import TrackerBackend
from .games import GAMES_BY_KEY
from .menu import MenuScene
from .scene import Scene

log = logging.getLogger("camcraze")


class App:
    # The game loop holds Python's GIL most of the time. With the default 5 ms switch
    # interval the camera and tracking threads wait so long for it on a Raspberry Pi
    # that the camera dropped to ~4 fps; handing it over more often fixes that.
    GIL_SWITCH_INTERVAL = 0.0005

    def __init__(self, config: Config, force_dummy: bool = False, tracker: TrackerBackend | None = None):
        sys.setswitchinterval(self.GIL_SWITCH_INTERVAL)
        self.config = config
        self.size = (config.display.width, config.display.height)
        self.debug = config.debug
        self.running = True

        pygame.mixer.pre_init(44100, -16, 2, 512)
        pygame.init()
        gfx.clear_caches()
        self.display = Display(config.display)
        self.input = InputHandler()
        self.sound = SoundManager(config.audio.enabled, config.audio.volume, config.music_path)
        self.highscores = Highscores(config.highscores_path)
        self.vision = None
        if config.multiprocess and tracker is None:
            self.vision = self._start_vision_processes(force_dummy)
        if self.vision is not None:
            self.tracker, self.camera = self.vision.motion, self.vision.camera
        else:
            self.tracker = tracker or MotionDetector(config.motion, self.size)
            self.tracker.set_screen_size(self.size)
            self.camera = Camera(config.camera, self.tracker, force_dummy=force_dummy,
                                 aspect=self.size[0] / self.size[1])
            self.camera.start()
        self._hands = None
        self._hands_checked = False
        self._body = None
        self._body_checked = False
        from .engine.pointer import HandPointer
        from .engine.widgets import MotionButton

        self.pointer = HandPointer()
        MotionButton.pointer = self.pointer
        self.events = EventBus()
        self.integrations = load_integrations(self)
        self.events.emit("app_start")

        self.clock = pygame.time.Clock()
        self.fps = 0.0
        self.frame_ms = 0.0
        self._perf = {"frames": 0, "update": 0.0, "background": 0.0, "draw": 0.0, "present": 0.0}
        self._perf_t0 = time.perf_counter()
        self._last_frame_id = -1
        self._bg_frame: np.ndarray | None = None
        self._pointer_down = False
        g = config.gestures
        self.gesture = TwoHandWave(self.size, dwell=g.dwell, threshold=g.threshold)
        self.menu = MenuScene(self)
        self.scene: Scene = self.menu
        self.scene.enter()

    # ----------------------------------------------------------- scenes
    def set_scene(self, scene: Scene) -> None:
        self.scene.exit()
        self.scene = scene
        self._last_frame_id = -1  # re-run background processing for the new scene
        self.gesture.reset()
        scene.enter()

    def start_game(self, game_cls) -> None:
        self.set_scene(game_cls(self))

    def go_to_menu(self) -> None:
        if self.scene is not self.menu:
            self.sound.play("click")
            self.set_scene(self.menu)

    def quit(self) -> None:
        self.running = False

    # ------------------------------------------------------------ input
    def dispatch(self, action: Action) -> None:
        if action == Action.QUIT:
            self.quit()
        elif action == Action.DEBUG:
            self.debug = not self.debug
        elif action == Action.MENU:
            if self.scene is self.menu:
                self.quit()
            else:
                self.go_to_menu()
        else:
            self.scene.handle_action(action)

    def hand_source(self):
        """Hand tracking (MediaPipe, or the mouse in dummy mode); None if not available.
        Created on first use, so the model is only loaded when a game needs it."""
        if not self._hands_checked:
            self._hands_checked = True
            from .engine.hands import create_hand_source

            self._hands = create_hand_source(self, self.config.hands)
            from .engine.hands import MouseHands, SmoothedHands

            if self._hands is not None and not isinstance(self._hands, MouseHands):
                self._hands = SmoothedHands(self._hands)  # camera hands jitter; the mouse does not
        return self._hands

    def body_source(self):
        """Body tracking (MediaPipe segmenter, or a mouse figure in dummy mode); None if not available."""
        if not self._body_checked:
            self._body_checked = True
            from .engine.body import create_body_source

            self._body = create_body_source(self, self.config.body)
        return self._body

    def _pointer(self, event: pygame.event.Event) -> None:
        """Mouse drives the simulated hand in dummy-camera mode."""
        if event.type == pygame.MOUSEBUTTONDOWN:
            self._pointer_down = True
        elif event.type == pygame.MOUSEBUTTONUP:
            self._pointer_down = False
        if event.type == getattr(pygame, "WINDOWLEAVE", -1):
            self.camera.set_pointer(None, None)
            return
        pos = getattr(event, "pos", None)
        if pos is not None:
            x, y = self.display.to_logical(pos)
            self.camera.set_pointer(x / self.size[0], y / self.size[1], self._pointer_down)

    # ------------------------------------------------------------- loop
    def step(self, dt: float) -> None:
        """One frame: input → update → background → draw → present."""
        t0 = time.perf_counter()
        for event in pygame.event.get():
            if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP,
                              getattr(pygame, "WINDOWLEAVE", -1)):
                self._pointer(event)
            for action in self.input.process_event(event):
                self.dispatch(action)
        for action in self.input.update(dt):
            self.dispatch(action)
        if not self.running:
            return

        if self.vision is not None:
            self.vision.poll()
            self.vision.motion.refresh()
        self.update_pointer(dt)
        scene = self.scene
        scene.debug_zones.clear()
        t_update = time.perf_counter()
        scene.update(dt)
        scene = self.scene  # update() may switch scenes
        gesture = self.update_gesture(dt)
        scene = self.scene

        t_bg = time.perf_counter()
        frame_id, frame = self.camera.get_frame()
        if frame is not None and frame_id != self._last_frame_id:
            self._last_frame_id = frame_id
            self._bg_frame = scene.process_background(frame)
        self.display.set_background(self._bg_frame, frame_id)

        t_draw = time.perf_counter()
        surface = self.display.begin(scene.tint)
        scene.draw(surface)
        if gesture:
            self.gesture.draw(surface, gesture[0])
        if self.pointer.active and scene.shows_pointer():
            self.pointer.draw(surface)
        if self.debug:
            self.draw_debug(surface)
        t_present = time.perf_counter()
        self.display.present()
        t_end = time.perf_counter()
        self.frame_ms = (t_end - t0) * 1000.0
        self._log_perf(t_bg - t_update + (t_update - t0), t_draw - t_bg, t_present - t_draw, t_end - t_present)

    def _log_perf(self, update: float, background: float, draw: float, present: float) -> None:
        """Every 10 s one line with the frame rate and where the time goes (for slow machines)."""
        p = self._perf
        p["frames"] += 1
        p["update"] += update
        p["background"] += background
        p["draw"] += draw
        p["present"] += present
        elapsed = time.perf_counter() - self._perf_t0
        if elapsed < 10.0:
            return
        n = p["frames"]
        src = self.pointer.source
        log.info("perf: %.1f fps, per frame update %.1f ms, background %.1f ms, draw %.1f ms, present %.1f ms; "
                 "camera %.1f fps; hands %s, seen now %s; scene %s",
                 n / elapsed, *(1000 * p[k] / n for k in ("update", "background", "draw", "present")),
                 self.camera.fps,
                 f"{getattr(src, 'latency_ms', 0):.0f} ms per detection" if src else "off",
                 [f"({h.x / self.size[0]:.2f},{h.y / self.size[1]:.2f}){'G' if h.grab else 'O'}"
                  for h in self.pointer.hands],
                 type(self.scene).__name__)
        self._perf = {k: 0 if k == "frames" else 0.0 for k in p}
        self._perf_t0 = time.perf_counter()

    def _start_vision_processes(self, force_dummy: bool):
        """Camera + motion and MediaPipe in worker processes; None → threads in this process."""
        from .engine.vision import VisionProcesses

        cfg = self.config
        vision = None
        try:
            vision = VisionProcesses(cfg.camera, cfg.motion, self.size, force_dummy)
            hands = cfg.resolve(cfg.hands.model) if cfg.hands.enabled else None
            body = cfg.resolve(cfg.body.model) if cfg.body.enabled else None
            vision.set_models(str(hands) if hands and hands.is_file() else None, cfg.hands.max_hands,
                              str(body) if body and body.is_file() else None)
            vision.start_camera()
        except Exception as exc:
            log.warning("Vision processes not available (%s) – using threads", exc)
            if vision is not None:
                vision.close()
            return None
        log.info("Vision runs in worker processes (camera: %s)", vision.camera.status)
        return vision

    def update_pointer(self, dt: float) -> None:
        """Hand tracking runs for the whole session once available; it drives the air click."""
        if self.pointer.source is None:
            source = self.hand_source()
            if source is None:
                return
            source.start()
            self.pointer.source = source
        rate = self.scene.hand_rate()
        if hasattr(self.pointer.source, "interval"):
            self.pointer.source.interval = 1.0 / rate if rate < 30 else 0.0
        self.pointer.update(dt)

    def update_gesture(self, dt: float) -> tuple[str, float] | None:
        """Two-hand wave above the head acts like Esc / B. Returns the active (label, factor)."""
        if not self.config.gestures.back_enabled:
            return None
        info = self.scene.back_gesture()
        if info is None:
            self.gesture.reset()
            return None
        label, factor = info
        cfg = self.config.gestures
        dwell = (cfg.dwell_in_game if label == "PAUSE" else cfg.dwell) * factor
        if self.pointer.active:
            fired = self.gesture.update_hands(self.pointer.hands, dt, dwell)
        else:
            fired = self.gesture.update(self.tracker, dt, dwell)
        if fired:
            log.info("Back gesture (%s) in %s", "both hands up" if self.pointer.active else "waving",
                     type(self.scene).__name__)
            self.dispatch(Action.BACK)
        return info

    def run(self, max_frames: int | None = None) -> int:
        target_fps = self.config.display.fps
        frames = 0
        try:
            while self.running:
                dt = min(0.05, self.clock.tick(target_fps) / 1000.0)
                self.fps = self.clock.get_fps()
                self.step(dt)
                frames += 1
                if max_frames is not None and frames >= max_frames:
                    break
        finally:
            self.shutdown()
        return 0

    def shutdown(self) -> None:
        self.events.emit("app_quit")
        try:
            self.scene.exit()
        except Exception:  # pragma: no cover
            log.exception("Error while leaving scene")
        if self._hands is not None:
            getattr(self._hands, "close", self._hands.stop)()
        if self._body is not None:
            getattr(self._body, "close", self._body.stop)()
        self.camera.stop()
        self.display.close()  # screen goes back to the launcher at once ...
        for integration in self.integrations:  # ... while the robot still says goodbye
            try:
                integration.close()
            except Exception:  # pragma: no cover
                log.exception("Error while closing %s", integration)
        pygame.quit()

    # ------------------------------------------------------------ debug
    def draw_debug(self, surface: pygame.Surface) -> None:
        if self.config.gestures.back_enabled:
            for rect in (self.gesture.left, self.gesture.right):
                pygame.draw.rect(surface, gfx.CYAN, rect, 2)
        for rect, value in self.scene.debug_zones:
            col = gfx.lerp_color(gfx.GREEN, gfx.RED, min(1.0, value * 4))
            pygame.draw.rect(surface, col, rect, 3)
            gfx.draw_text(surface, f"{value:.2f}", 30, rect.topleft, col, anchor="topleft")
        lines = [
            f"FPS {self.fps:5.1f}   frame {self.frame_ms:4.1f} ms",
            f"vision latency {self.tracker.latency_ms:4.1f} ms   camera {self.camera.fps:4.1f} fps",
            f"source {self.camera.status}   tracker {self.tracker.name}",
            f"global motion {self.tracker.get_global_motion():.3f}",
            f"renderer {self.display.mode}   pads {len(self.input.devices)}",
        ]
        gfx.panel(surface, (20, self.H - 40 - 44 * len(lines), 900, 44 * len(lines) + 20), (0, 0, 0, 170), 16)
        for i, line in enumerate(lines):
            gfx.draw_text(surface, line, 36, (40, self.H - 30 - 44 * (len(lines) - i)), gfx.GREEN,
                          anchor="topleft", outline=0)
        mask = self.tracker.get_debug_mask()
        if mask is not None and mask.size:
            h, w = mask.shape[:2]
            rgb = np.zeros((h, w, 3), np.uint8)
            rgb[..., 1] = mask
            rgb[..., 0] = mask // 3
            thumb = pygame.transform.scale(pygame.image.frombuffer(rgb.tobytes(), (w, h), "RGB"), (480, 270))
            x, y = self.W - 500, self.H - 290
            surface.blit(thumb, (x, y))
            pygame.draw.rect(surface, gfx.GREEN, (x, y, 480, 270), 3)
            gfx.draw_text(surface, "motion mask", 30, (x + 8, y + 6), gfx.WHITE, anchor="topleft")

    @property
    def W(self) -> int:
        return self.size[0]

    @property
    def H(self) -> int:
        return self.size[1]


# --------------------------------------------------------------------------
def load_integrations(app: App) -> list:
    """Optional add-ons that listen to game events. Each is off unless configured."""
    found = []
    if app.config.robot.enabled:
        from .integrations.robot import RobotReactions

        robot = RobotReactions.from_config(app.config.robot)
        app.events.subscribe(robot.on_event)
        found.append(robot)
    return found


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="camcraze", description="Motion-controlled game collection")
    p.add_argument("--config", help="path to config.json")
    p.add_argument("--windowed", action="store_true", help="run in a window instead of fullscreen")
    p.add_argument("--dummy", action="store_true", help="ignore the webcam and use mouse simulation")
    p.add_argument("--debug", action="store_true", help="show the debug overlay")
    p.add_argument("--software", action="store_true", help="use the software renderer instead of the GPU")
    p.add_argument("--monitor", type=int, metavar="N", help="show on monitor N (1 = primary)")
    p.add_argument("--list-monitors", action="store_true", help="list the connected monitors and exit")
    p.add_argument("--game", choices=sorted(GAMES_BY_KEY), help="start a game directly")
    p.add_argument("--frames", type=int, help="quit after N frames (smoke tests)")
    p.add_argument("--log-level", default=os.environ.get("CAMCRAZE_LOG", "INFO"))
    p.add_argument("--version", action="version", version=f"camcraze {__version__}")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", stream=sys.stderr)
    cfg = load_config(args.config)
    if args.windowed:
        cfg.display.fullscreen = False
    if args.debug:
        cfg.debug = True
    if args.software:
        cfg.display.renderer = "software"
    if args.monitor is not None:
        cfg.display.monitor = max(1, args.monitor)
    if args.list_monitors:
        from .engine.display import monitors

        pygame.display.init()
        for i, (w, h) in enumerate(monitors(), 1):
            print(f"monitor {i}: {w}x{h}{'  (primary)' if i == 1 else ''}")
        pygame.display.quit()
        return 0
    log.info("CamCraze %s starting (root=%s)", __version__, cfg.root)
    try:
        app = App(cfg, force_dummy=args.dummy)
        if args.game:
            app.start_game(GAMES_BY_KEY[args.game])
        return app.run(args.frames)
    except Exception:
        log.exception("Fatal error")
        return 1
