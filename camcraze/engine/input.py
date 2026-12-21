"""Unified input: keyboard, SDL GameController and raw joysticks → actions."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, auto

import pygame

log = logging.getLogger(__name__)

try:  # pygame-ce: SDL2 GameController API (standard layout via SDL_GAMECONTROLLERCONFIG)
    from pygame._sdl2 import controller as sdl_controller
except Exception:  # pragma: no cover
    sdl_controller = None


class Action(Enum):
    UP = auto()
    DOWN = auto()
    LEFT = auto()
    RIGHT = auto()
    CONFIRM = auto()
    BACK = auto()
    PAUSE = auto()
    MENU = auto()  # Start+Select / Guide → back to main menu (in the menu: quit)
    QUIT = auto()  # window closed / Alt+F4
    DEBUG = auto()


KEYMAP = {
    pygame.K_UP: Action.UP,
    pygame.K_DOWN: Action.DOWN,
    pygame.K_LEFT: Action.LEFT,
    pygame.K_RIGHT: Action.RIGHT,
    pygame.K_RETURN: Action.CONFIRM,
    pygame.K_KP_ENTER: Action.CONFIRM,
    pygame.K_SPACE: Action.CONFIRM,
    pygame.K_ESCAPE: Action.BACK,
    pygame.K_BACKSPACE: Action.BACK,
    pygame.K_p: Action.PAUSE,
    pygame.K_d: Action.DEBUG,
    pygame.K_F12: Action.DEBUG,
    pygame.K_m: Action.MENU,
}

# SDL GameController (unified Xbox layout)
CONTROLLER_MAP = {
    pygame.CONTROLLER_BUTTON_DPAD_UP: Action.UP,
    pygame.CONTROLLER_BUTTON_DPAD_DOWN: Action.DOWN,
    pygame.CONTROLLER_BUTTON_DPAD_LEFT: Action.LEFT,
    pygame.CONTROLLER_BUTTON_DPAD_RIGHT: Action.RIGHT,
    pygame.CONTROLLER_BUTTON_A: Action.CONFIRM,
    pygame.CONTROLLER_BUTTON_B: Action.BACK,
    pygame.CONTROLLER_BUTTON_GUIDE: Action.MENU,
}
CTRL_START = pygame.CONTROLLER_BUTTON_START
CTRL_SELECT = pygame.CONTROLLER_BUTTON_BACK

# Fallback for joysticks without an SDL mapping (common xpad/generic layout)
RAW_CONFIRM = {0}
RAW_BACK = {1}
RAW_SELECT = {6, 8}
RAW_START = {7, 9}
RAW_GUIDE = {10}

AXIS_THRESHOLD = 0.6
REPEAT_DELAY = 0.40
REPEAT_RATE = 0.14


@dataclass
class _Stick:
    direction: Action | None = None
    timer: float = 0.0


@dataclass
class _Device:
    kind: str  # "controller" | "joystick"
    obj: object
    held: set = field(default_factory=set)
    axes: dict = field(default_factory=dict)  # axis -> value (-1..1)
    sticks: dict = field(default_factory=dict)  # pair -> _Stick


class InputHandler:
    def __init__(self) -> None:
        self.devices: dict[int, _Device] = {}
        self._controller_ok = False
        if not pygame.joystick.get_init():
            pygame.joystick.init()
        if sdl_controller is not None:
            try:
                sdl_controller.init()
                self._controller_ok = True
            except Exception as exc:  # pragma: no cover
                log.warning("GameController API unavailable: %s", exc)
        for i in range(pygame.joystick.get_count()):
            self._add_device(i)

    # ------------------------------------------------------------- devices
    def _add_device(self, index: int) -> None:
        try:
            if self._controller_ok and sdl_controller.is_controller(index):
                ctrl = sdl_controller.Controller(index)
                iid = ctrl.as_joystick().get_instance_id()
                if iid not in self.devices:
                    self.devices[iid] = _Device("controller", ctrl)
                    log.info("Controller connected: %s", ctrl.name)
                return
            joy = pygame.joystick.Joystick(index)
            iid = joy.get_instance_id()
            if iid not in self.devices:
                self.devices[iid] = _Device("joystick", joy)
                log.info("Joystick (unmapped) connected: %s", joy.get_name())
        except pygame.error as exc:
            log.warning("Input device %d unusable: %s", index, exc)

    @property
    def device_names(self) -> list[str]:
        out = []
        for d in self.devices.values():
            out.append(d.obj.name if d.kind == "controller" else d.obj.get_name())
        return out

    # -------------------------------------------------------------- events
    def process_event(self, event: pygame.event.Event) -> list[Action]:
        et = event.type
        if et == pygame.QUIT:
            return [Action.QUIT]
        if et == pygame.KEYDOWN:
            if event.key == pygame.K_F4 and event.mod & pygame.KMOD_ALT:
                return [Action.QUIT]
            act = KEYMAP.get(event.key)
            return [act] if act else []

        if et == pygame.JOYDEVICEADDED:
            self._add_device(event.device_index)
            return []
        if et in (pygame.JOYDEVICEREMOVED, getattr(pygame, "CONTROLLERDEVICEREMOVED", -1)):
            dev = self.devices.pop(event.instance_id, None)
            if dev:
                log.info("Input device disconnected")
            return []
        if et == getattr(pygame, "CONTROLLERDEVICEADDED", -1):
            self._add_device(event.device_index)
            return []

        iid = getattr(event, "instance_id", None)
        dev = self.devices.get(iid) if iid is not None else None
        if dev is None:
            return []

        if dev.kind == "controller":
            if et == pygame.CONTROLLERBUTTONDOWN:
                return self._button_down(dev, event.button, CONTROLLER_MAP, {CTRL_START}, {CTRL_SELECT})
            if et == pygame.CONTROLLERBUTTONUP:
                dev.held.discard(event.button)
            elif et == pygame.CONTROLLERAXISMOTION:
                if event.axis in (pygame.CONTROLLER_AXIS_LEFTX, pygame.CONTROLLER_AXIS_LEFTY):
                    dev.axes[event.axis] = event.value / 32767.0
                    return self._update_stick(dev, (pygame.CONTROLLER_AXIS_LEFTX, pygame.CONTROLLER_AXIS_LEFTY))
            return []

        # raw joystick
        if et == pygame.JOYBUTTONDOWN:
            b = event.button
            mapping = {**{x: Action.CONFIRM for x in RAW_CONFIRM}, **{x: Action.BACK for x in RAW_BACK},
                       **{x: Action.MENU for x in RAW_GUIDE}}
            return self._button_down(dev, b, mapping, RAW_START, RAW_SELECT)
        if et == pygame.JOYBUTTONUP:
            dev.held.discard(event.button)
        elif et == pygame.JOYHATMOTION:
            x, y = event.value
            out = []
            if x < 0:
                out.append(Action.LEFT)
            elif x > 0:
                out.append(Action.RIGHT)
            if y > 0:
                out.append(Action.UP)
            elif y < 0:
                out.append(Action.DOWN)
            return out
        elif et == pygame.JOYAXISMOTION and event.axis in (0, 1):
            dev.axes[event.axis] = float(event.value)
            return self._update_stick(dev, (0, 1))
        return []

    def _button_down(self, dev: _Device, button: int, mapping: dict, start: set, select: set) -> list[Action]:
        dev.held.add(button)
        if button in start or button in select:
            other = select if button in start else start
            if dev.held & other:
                return [Action.MENU]
            return [Action.PAUSE] if button in start else []
        act = mapping.get(button)
        return [act] if act else []

    def _stick_direction(self, dev: _Device, pair: tuple[int, int]) -> Action | None:
        x = dev.axes.get(pair[0], 0.0)
        y = dev.axes.get(pair[1], 0.0)
        if max(abs(x), abs(y)) < AXIS_THRESHOLD:
            return None
        if abs(x) >= abs(y):
            return Action.RIGHT if x > 0 else Action.LEFT
        return Action.DOWN if y > 0 else Action.UP

    def _update_stick(self, dev: _Device, pair: tuple[int, int]) -> list[Action]:
        stick = dev.sticks.setdefault(pair, _Stick())
        direction = self._stick_direction(dev, pair)
        if direction != stick.direction:
            stick.direction = direction
            stick.timer = REPEAT_DELAY
            return [direction] if direction else []
        return []

    def update(self, dt: float) -> list[Action]:
        """Auto-repeat for held analog sticks."""
        out: list[Action] = []
        for dev in self.devices.values():
            for stick in dev.sticks.values():
                if stick.direction is None:
                    continue
                stick.timer -= dt
                if stick.timer <= 0:
                    stick.timer += REPEAT_RATE
                    out.append(stick.direction)
        return out
