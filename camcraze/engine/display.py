"""Screen output.

``gpu`` (default): SDL2 renderer from ``pygame._sdl2.video``.
    * The camera image is uploaded at capture resolution (e.g. 640x360) into a
      streaming texture and scaled to 1920x1080 by the GPU – the CPU never
      touches a full-HD camera image. Dimming/tinting is done via color mod.
    * Game graphics are drawn into a transparent overlay surface that is
      blended on top as a second texture.
    * ``renderer.logical_size`` makes the game always see 1920x1080,
      whatever resolution the TV or monitor runs at (720p, 1080p, 16:10, 4K …);
      other aspect ratios get black bars.
``software``: classic ``display.set_mode`` (fallback for exotic drivers and
    headless tests); the camera image is scaled with OpenCV.

Resolution handling is automatic: games always draw in the logical resolution
(``display.width`` x ``display.height``, default 1920x1080). Fullscreen uses the
desktop resolution of the monitor; a window is sized to fit the desktop and can
be resized freely.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
import pygame

from .config import DisplayConfig

log = logging.getLogger(__name__)

WINDOW_FILL = 0.85  # a window uses at most this fraction of the desktop


def fit_size(content: tuple[int, int], bounds: tuple[int, int], max_scale: float = 1.0) -> tuple[int, int]:
    """Largest size with the aspect ratio of ``content`` that fits into ``bounds``."""
    cw, ch = content
    bw, bh = bounds
    scale = min(bw / cw, bh / ch, max_scale)
    return max(1, int(cw * scale)), max(1, int(ch * scale))


def letterbox(content: tuple[int, int], target: tuple[int, int]) -> pygame.Rect:
    """Centered rectangle inside ``target`` that keeps the aspect ratio of ``content``."""
    w, h = fit_size(content, target, max_scale=float("inf"))
    return pygame.Rect((target[0] - w) // 2, (target[1] - h) // 2, w, h)


WINDOWPOS_CENTERED_MASK = 0x2FFF0000  # SDL_WINDOWPOS_CENTERED_DISPLAY(n) = mask | n


def monitors() -> list[tuple[int, int]]:
    """Desktop sizes of all connected monitors (index 0 = primary)."""
    try:
        return [tuple(s) for s in pygame.display.get_desktop_sizes()]
    except pygame.error:
        return []


def monitor_index(wanted: int, count: int) -> int:
    """0-based SDL display index for the 1-based ``display.monitor`` setting."""
    if count <= 0:
        return 0
    if not 1 <= wanted <= count:
        log.warning("Monitor %d not found (%d connected) – using monitor 1", wanted, count)
        return 0
    return wanted - 1


def desktop_size(index: int = 0) -> tuple[int, int] | None:
    sizes = monitors()
    if not sizes:
        return None
    size = sizes[index] if index < len(sizes) else sizes[0]
    return size if size[0] > 0 else None


class Display:
    def __init__(self, cfg: DisplayConfig, title: str = "CamCraze"):
        self.cfg = cfg
        self.size = (cfg.width, cfg.height)
        self.mode = cfg.renderer
        self._bg_id = -1
        self._bg_size: tuple[int, int] | None = None
        self._cam_tex = None
        self._bg_surface: pygame.Surface | None = None
        self.tint = (255, 255, 255)
        self.has_background = False
        self.monitor = monitor_index(cfg.monitor, len(monitors()))
        self.desktop = desktop_size(self.monitor)
        self.window_size = self._initial_window_size()
        self._scaled_output = False  # software mode: canvas is scaled onto the window
        if self.mode == "gpu":
            try:
                self._init_gpu(title)
            except Exception as exc:
                log.warning("GPU renderer unavailable (%s) – using software mode", exc)
                self.mode = "software"
        if self.mode == "software":
            self._init_software(title)
        log.info("Display: driver=%s monitor=%d desktop=%s window=%s logical=%dx%d mode=%s",
                 pygame.display.get_driver(), self.monitor + 1, self.desktop, self.output_size(),
                 *self.size, self.mode)

    def _initial_window_size(self) -> tuple[int, int]:
        if self.desktop is None:
            return self.size
        if self.cfg.fullscreen:
            return self.desktop
        bounds = (int(self.desktop[0] * WINDOW_FILL), int(self.desktop[1] * WINDOW_FILL))
        return fit_size(self.size, bounds)

    def output_size(self) -> tuple[int, int]:
        """Current size of the real window / screen in pixels."""
        if self.mode == "gpu":
            return tuple(self.window.size)
        return pygame.display.get_surface().get_size()

    def to_logical(self, pos: tuple[int, int]) -> tuple[float, float]:
        """Maps window coordinates (mouse) to logical game coordinates."""
        if not self._scaled_output:
            return pos  # GPU mode: SDL already scales events to the logical size
        box = letterbox(self.size, self.output_size())
        return ((pos[0] - box.x) * self.size[0] / box.w, (pos[1] - box.y) * self.size[1] / box.h)

    # ----------------------------------------------------------------- init
    def _init_gpu(self, title: str) -> None:
        from pygame._sdl2.video import Renderer, Texture, Window

        self._Texture = Texture
        # centered on the chosen monitor; fullscreen then covers exactly that monitor
        pos = WINDOWPOS_CENTERED_MASK | self.monitor
        if self.cfg.fullscreen:
            # native desktop resolution, the GPU scales 1920x1080 to it
            self.window = Window(title, size=self.window_size, position=(pos, pos), fullscreen_desktop=True)
        else:
            self.window = Window(title, size=self.window_size, position=(pos, pos), resizable=True)
        self.renderer = Renderer(self.window, accelerated=-1, vsync=self.cfg.vsync)
        self.renderer.logical_size = self.size
        self.canvas = pygame.Surface(self.size, pygame.SRCALPHA)
        self._overlay_tex = Texture(self.renderer, self.size, streaming=True)
        self._overlay_tex.blend_mode = 1  # SDL_BLENDMODE_BLEND
        if self.cfg.fullscreen:
            pygame.mouse.set_visible(False)

    def _init_software(self, title: str) -> None:
        if self.cfg.fullscreen:
            # SCALED lets SDL scale the logical surface to the desktop resolution
            try:
                self.screen = pygame.display.set_mode(self.size, pygame.SCALED | pygame.FULLSCREEN,
                                                      vsync=int(self.cfg.vsync), display=self.monitor)
            except pygame.error:
                self.screen = pygame.display.set_mode(self.size, pygame.FULLSCREEN, display=self.monitor)
            self.canvas = self.screen
        else:
            # resizable window: draw off-screen in logical size, scale on present
            self.screen = pygame.display.set_mode(self.window_size, pygame.RESIZABLE, display=self.monitor)
            self.canvas = pygame.Surface(self.size)
            self._scaled_output = True
        pygame.display.set_caption(title)
        if self.cfg.fullscreen:
            pygame.mouse.set_visible(False)

    # ------------------------------------------------------------ per frame
    def set_background(self, frame_rgb: np.ndarray | None, frame_id: int) -> None:
        """Camera image (RGB, uint8, C-contiguous) – only uploaded when the id changes."""
        if frame_rgb is None:
            self.has_background = False
            return
        self.has_background = True
        if frame_id == self._bg_id:
            return
        self._bg_id = frame_id
        frame_rgb = np.ascontiguousarray(frame_rgb)
        h, w = frame_rgb.shape[:2]
        if self.mode == "gpu":
            # the texture stores B,G,R,A: converting with OpenCV (SIMD) and uploading 32-bit
            # pixels is about twice as fast as letting SDL convert packed RGB
            bgra = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGRA)
            surf = pygame.image.frombuffer(bgra, (w, h), "BGRA")
            if self._cam_tex is None or self._bg_size != (w, h):
                self._cam_tex = self._Texture(self.renderer, (w, h), streaming=True, scale_quality=1)
                self._bg_size = (w, h)
            self._cam_tex.update(surf)
        else:
            if (w, h) != self.size:
                frame_rgb = cv2.resize(frame_rgb, self.size, interpolation=cv2.INTER_LINEAR)
            if self.tint != (255, 255, 255):
                frame_rgb = (frame_rgb.astype(np.uint16) * np.array(self.tint, np.uint16) >> 8).astype(np.uint8)
            self._bg_surface = pygame.image.frombuffer(np.ascontiguousarray(frame_rgb), self.size, "RGB")

    def begin(self, tint: tuple[int, int, int] = (255, 255, 255)) -> pygame.Surface:
        """Starts a frame and returns the drawing surface (1920x1080)."""
        if self.mode == "software" and tint != self.tint:
            self._bg_id = -1  # software tint must be recomputed
        self.tint = tint
        if self.mode == "gpu":
            self.canvas.fill((0, 0, 0, 0))
        else:
            if self._bg_surface is not None and self.has_background:
                self.canvas.blit(self._bg_surface, (0, 0))
            else:
                self.canvas.fill((10, 10, 20))
        return self.canvas

    def present(self) -> None:
        if self.mode == "gpu":
            r = self.renderer
            r.draw_color = (10, 10, 20, 255)
            r.clear()
            if self._cam_tex is not None and self.has_background:
                self._cam_tex.color = self.tint
                self._cam_tex.draw(dstrect=(0, 0, *self.size))
            self._overlay_tex.update(self.canvas)
            self._overlay_tex.draw(dstrect=(0, 0, *self.size))
            r.present()
        else:
            if self._scaled_output:
                screen = pygame.display.get_surface()
                if screen.get_size() == self.size:
                    screen.blit(self.canvas, (0, 0))
                else:
                    box = letterbox(self.size, screen.get_size())
                    screen.fill((0, 0, 0))
                    screen.blit(pygame.transform.scale(self.canvas, box.size), box)
            pygame.display.flip()

    def screenshot(self) -> pygame.Surface:
        if self.mode == "gpu":
            return self.renderer.to_surface()
        return self.canvas.copy()

    def close(self) -> None:
        if self.mode == "gpu":
            try:
                self.window.destroy()
            except Exception:  # pragma: no cover
                pass
