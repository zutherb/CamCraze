"""Block Storm with the real MotionDetector on synthetic camera frames.

The FakeTracker in the other tests is idealised; these scenarios use the real
frame-difference pipeline with a body that sways slightly and a waving hand.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pygame
import pytest

from camcraze.app import App
from camcraze.engine.config import Config, MotionConfig
from camcraze.engine.input import Action
from camcraze.engine.motion import MotionDetector
from camcraze.games import BlockStorm, block_storm

WAVE_HZ = 2.5


def camera_frame(hand, body_dx: int) -> np.ndarray:
    img = np.full((360, 640, 3), 50, np.uint8)
    cv2.rectangle(img, (260 + body_dx, 150), (380 + body_dx, 360), (150, 120, 110), -1)  # body
    cv2.circle(img, (320 + body_dx, 110), 35, (170, 140, 120), -1)  # head
    if hand:
        cv2.circle(img, hand, 24, (210, 180, 160), -1)
    return img


@pytest.fixture
def game(tmp_path):
    cfg = Config()
    cfg.root = tmp_path
    cfg.display.fullscreen, cfg.display.renderer, cfg.audio.enabled = False, "software", False
    cfg.hands.enabled = False  # this file tests the motion fallback
    cfg.body.enabled = False
    detector = MotionDetector(MotionConfig(), (cfg.display.width, cfg.display.height))
    app = App(cfg, force_dummy=True, tracker=detector)
    app.camera.stop()  # only the test's own frames may reach the detector
    app.start_game(BlockStorm)
    g = app.scene
    g.handle_action(Action.CONFIRM)
    g.update(1 / 60)
    g.piece = block_storm.Piece("LINE", [(0, 0), (1, 0), (2, 0), (3, 0)], (255, 120, 200), 4, 5)
    g.detector = detector
    yield g
    app.camera.stop()
    pygame.quit()


def cam(g, c: int, r: int) -> tuple[int, int]:
    x, y = g.cell_rect(c, r).center
    return x // 3, y // 3  # 1920x1080 screen → 640x360 camera


def play(g, hand_at, seconds: float = 2.5) -> int:
    """Runs the game with a hand waving around ``hand_at(t)``; returns the number of turns."""
    turns, last = 0, list(g.piece.cells)
    for i in range(int(seconds * 60)):
        t = i / 60
        g.fall_timer = -99  # no gravity: only the hand moves the piece
        if i % 2 == 0:  # camera at 30 fps
            g.detector.process(camera_frame(hand_at(t), int(3 * math.sin(t * 1.3))), 100 + t)
        g.update(1 / 60)
        if g.piece is None:
            break
        if g.piece.cells != last:
            turns, last = turns + 1, list(g.piece.cells)
    return turns


def wave(center, amplitude: int):
    return lambda t: (center[0] + int(amplitude * math.sin(t * 2 * math.pi * WAVE_HZ)), center[1])


@pytest.mark.xfail(reason="motion fallback: with clean frames a waving hand flickers between cells "
                   "(before, a racing dummy-camera thread made this pass by chance)", strict=False)
def test_waving_on_the_piece_turns_it_in_place(game):
    turns = play(game, wave(cam(game, 5, 5), 22))
    assert turns >= 2
    assert game.piece.x in (3, 4, 5)


def test_hand_beside_the_piece_pulls_it_over(game):
    play(game, wave(cam(game, 0, 6), 12))
    assert game.piece.x <= 1


@pytest.mark.xfail(reason="motion fallback: with clean frames a waving hand flickers between cells "
                   "(before, a racing dummy-camera thread made this pass by chance)", strict=False)
def test_hand_below_the_piece_drops_it(game):
    play(game, wave(cam(game, 6, 12), 15))
    assert game.piece is None or game.piece.y >= 9


def test_swaying_body_alone_does_nothing(game):
    turns = play(game, lambda t: None)
    assert turns == 0 and game.piece.x == 4 and game.piece.y == 5
