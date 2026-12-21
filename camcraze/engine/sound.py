"""Procedurally generated arcade sounds (numpy + pygame.mixer).

No audio files are needed. Without an audio device everything keeps running silently.
The synthesis functions are pure numpy functions and therefore testable.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 44100
MUSIC_EXTENSIONS = (".ogg", ".mp3", ".wav", ".flac")


# --------------------------------------------------------------------------
# Synthesis building blocks (mono float32 in [-1, 1])
# --------------------------------------------------------------------------
def _t(duration: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    return np.arange(int(duration * sr), dtype=np.float32) / sr


def _phase(freq: np.ndarray | float, n: int, sr: int = SAMPLE_RATE) -> np.ndarray:
    f = np.broadcast_to(np.asarray(freq, dtype=np.float32), (n,))
    return (2 * np.pi * np.cumsum(f) / sr).astype(np.float32)


def _env(n: int, attack: float = 0.005, decay_pow: float = 2.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    a = max(1, int(attack * sr))
    env = np.ones(n, np.float32)
    env[:a] = np.linspace(0, 1, min(a, n), dtype=np.float32)[: min(a, n)]
    if n > a:
        env[a:] = np.linspace(1, 0, n - a, dtype=np.float32) ** decay_pow
    return env


def _square(phase: np.ndarray) -> np.ndarray:
    return np.sign(np.sin(phase)).astype(np.float32)


def _tri(phase: np.ndarray) -> np.ndarray:
    return (2 / np.pi * np.arcsin(np.sin(phase))).astype(np.float32)


def _noise(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1, 1, n).astype(np.float32)


def _lowpass(x: np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    """Simple one-pole low-pass filter (alpha 0..1, larger = brighter)."""
    y = np.empty_like(x)
    a = np.broadcast_to(np.asarray(alpha, np.float32), x.shape)
    acc = 0.0
    for i in range(len(x)):  # short samples → fine
        acc += float(a[i]) * (float(x[i]) - acc)
        y[i] = acc
    return y


def _normalize(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(x))) if x.size else 0.0
    return (x / m * peak).astype(np.float32) if m > 0 else x.astype(np.float32)


def synth_slice() -> np.ndarray:
    n = len(_t(0.2))
    noise = _noise(n, 1)
    # high-pass-ish: differentiated noise, falling brightness
    hp = np.diff(noise, prepend=0.0).astype(np.float32)
    sweep = np.sin(_phase(np.linspace(2400, 500, n), n)) * 0.4
    env = _env(n, 0.01, 3.0)
    return _normalize((hp * 0.7 + sweep) * env, 0.8)


def synth_pop() -> np.ndarray:
    n = len(_t(0.12))
    f = np.geomspace(1100, 180, n)
    tone = np.sin(_phase(f, n))
    click = _noise(n, 2) * np.exp(-np.arange(n) / 80.0)
    return _normalize((tone + click * 0.5) * _env(n, 0.001, 2.5), 0.85)


def synth_boing() -> np.ndarray:
    t = _t(0.5)
    n = len(t)
    f = 180 + 260 * (1 - np.exp(-t * 9)) + 35 * np.sin(2 * np.pi * 14 * t) * np.exp(-t * 4)
    tone = np.sin(_phase(f, n)) + 0.3 * _tri(_phase(f * 2, n))
    return _normalize(tone * _env(n, 0.003, 1.6), 0.8)


def synth_alarm() -> np.ndarray:
    t = _t(0.7)
    n = len(t)
    f = np.where((t // 0.12) % 2 == 0, 880.0, 620.0).astype(np.float32)
    tone = _square(_phase(f, n)) * 0.6 + np.sin(_phase(f * 0.5, n)) * 0.4
    return _normalize(tone * _env(n, 0.005, 0.8), 0.7)


def synth_fanfare() -> np.ndarray:
    notes = [523.25, 659.25, 783.99, 1046.5]
    parts = []
    for i, f in enumerate(notes):
        dur = 0.12 if i < len(notes) - 1 else 0.6
        n = len(_t(dur))
        ph = _phase(f, n)
        tone = _square(ph) * 0.35 + _tri(ph) * 0.5
        if i == len(notes) - 1:  # final chord
            tone = tone + _tri(_phase(f * 1.25, n)) * 0.35 + _tri(_phase(f * 1.5, n)) * 0.3
        parts.append(tone * _env(n, 0.004, 1.2 if i < len(notes) - 1 else 1.8))
    return _normalize(np.concatenate(parts), 0.8)


def synth_click() -> np.ndarray:
    n = len(_t(0.045))
    tone = np.sin(_phase(1500, n)) * 0.7 + _square(_phase(3000, n)) * 0.15
    return _normalize(tone * _env(n, 0.001, 4.0), 0.55)


def synth_beep(freq: float = 880.0, dur: float = 0.14) -> np.ndarray:
    n = len(_t(dur))
    return _normalize(_square(_phase(freq, n)) * 0.4 * _env(n, 0.003, 0.7), 0.5)


def synth_buzz() -> np.ndarray:
    t = _t(0.45)
    n = len(t)
    f = np.linspace(180, 90, n)
    saw = (2 * ((np.cumsum(f) / SAMPLE_RATE) % 1.0) - 1).astype(np.float32)
    return _normalize(saw * _env(n, 0.005, 1.0), 0.6)


def synth_thud() -> np.ndarray:
    n = len(_t(0.22))
    f = np.geomspace(160, 45, n)
    tone = np.sin(_phase(f, n))
    hit = _noise(n, 3) * np.exp(-np.arange(n) / 300.0) * 0.6
    return _normalize((tone + hit) * _env(n, 0.001, 2.0), 0.9)


def synth_whoosh() -> np.ndarray:
    n = len(_t(0.35))
    noise = _noise(n, 4)
    alpha = np.linspace(0.02, 0.35, n) * np.sin(np.linspace(0, np.pi, n))
    return _normalize(_lowpass(noise, alpha + 0.01) * np.sin(np.linspace(0, np.pi, n)), 0.6)


def synth_beat(bpm: float = 120.0, bars: int = 4) -> np.ndarray:
    """Danceable beat loop (kick, snare, hi-hat, bass) used as music fallback."""
    beat = 60.0 / bpm
    total = bars * 4 * beat
    n = int(total * SAMPLE_RATE)
    out = np.zeros(n, np.float32)

    def place(sample: np.ndarray, at: float, gain: float = 1.0) -> None:
        i = int(at * SAMPLE_RATE)
        j = min(n, i + len(sample))
        if i < n:
            out[i:j] += sample[: j - i] * gain

    kn = len(_t(0.25))
    kick = np.sin(_phase(np.geomspace(150, 40, kn), kn)) * _env(kn, 0.001, 2.0)
    sn = len(_t(0.18))
    snare = (_noise(sn, 5) * 0.7 + np.sin(_phase(190, sn)) * 0.4) * _env(sn, 0.001, 3.0)
    hn = len(_t(0.05))
    hat = np.diff(_noise(hn + 1, 6)).astype(np.float32) * _env(hn, 0.0005, 4.0)
    bass_notes = [55.0, 55.0, 65.41, 49.0]  # A1 A1 C2 G1
    for b in range(bars * 4):
        at = b * beat
        place(kick, at, 0.9)
        if b % 2 == 1:
            place(snare, at, 0.55)
        place(hat, at + beat / 2, 0.25)
        place(hat, at, 0.15)
        f = bass_notes[(b // 4) % len(bass_notes)]
        bn = len(_t(beat * 0.45))
        bass = (_square(_phase(f * 2, bn)) * 0.25 + np.sin(_phase(f * 2, bn)) * 0.5) * _env(bn, 0.003, 1.5)
        place(bass, at + beat / 2, 0.6)
    # small pentatonic lead melody
    scale = [440.0, 523.25, 587.33, 659.25, 783.99]
    rng = random.Random(7)
    for step in range(bars * 8):
        if rng.random() < 0.55:
            f = scale[rng.randrange(len(scale))]
            ln = len(_t(beat * 0.4))
            lead = _tri(_phase(f, ln)) * _env(ln, 0.004, 2.0)
            place(lead, step * beat / 2, 0.18)
    return _normalize(out, 0.75)


SYNTHS: dict[str, Callable[[], np.ndarray]] = {
    "slice": synth_slice,
    "pop": synth_pop,
    "boing": synth_boing,
    "alarm": synth_alarm,
    "fanfare": synth_fanfare,
    "click": synth_click,
    "beep": lambda: synth_beep(880, 0.14),
    "go": lambda: synth_beep(1320, 0.3),
    "buzz": synth_buzz,
    "thud": synth_thud,
    "whoosh": synth_whoosh,
}


def to_pcm(mono: np.ndarray, channels: int = 2, bits: int = -16) -> np.ndarray:
    """Converts mono float → integer PCM array in the mixer format."""
    pcm = np.clip(mono, -1.0, 1.0)
    if abs(bits) == 8:
        data = ((pcm * 127) + (128 if bits > 0 else 0)).astype(np.uint8 if bits > 0 else np.int8)
    else:
        data = (pcm * 32767).astype(np.int16)
    if channels > 1:
        data = np.repeat(data[:, None], channels, axis=1)
    return np.ascontiguousarray(data)


# --------------------------------------------------------------------------
# Sound manager
# --------------------------------------------------------------------------
class SoundManager:
    def __init__(self, enabled: bool = True, volume: float = 0.8, music_dir: Path | None = None):
        self.enabled = False
        self.volume = volume
        self.music_dir = music_dir
        self._sounds: dict = {}
        self._beat = None
        self._beat_channel = None
        self._music_mode: str | None = None  # "file" | "beat"
        if not enabled:
            return
        try:
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init(SAMPLE_RATE, -16, 2, 512)
            self._pg = pygame
            freq, bits, channels = pygame.mixer.get_init()
            if freq != SAMPLE_RATE:
                log.info("Mixer runs at %d Hz – resampling sounds", freq)
            self._fmt = (freq, bits, channels)
            pygame.mixer.set_num_channels(16)
            self.enabled = True
        except Exception as exc:  # pragma: no cover - depends on audio device
            log.warning("Audio disabled: %s", exc)
            return
        for name, fn in SYNTHS.items():
            self._sounds[name] = self._make(fn())

    def _make(self, mono: np.ndarray):
        freq, bits, channels = self._fmt
        if freq != SAMPLE_RATE:
            idx = np.linspace(0, len(mono) - 1, int(len(mono) * freq / SAMPLE_RATE))
            mono = np.interp(idx, np.arange(len(mono)), mono).astype(np.float32)
        snd = self._pg.sndarray.make_sound(to_pcm(mono, channels, bits))
        snd.set_volume(self.volume)
        return snd

    def play(self, name: str, volume: float = 1.0) -> None:
        if not self.enabled:
            return
        snd = self._sounds.get(name)
        if snd is None:
            return
        ch = snd.play()
        if ch is not None:
            ch.set_volume(volume)

    # --------------------------------------------------------------- music
    def music_files(self) -> list[Path]:
        if not self.music_dir or not self.music_dir.is_dir():
            return []
        return sorted(p for p in self.music_dir.iterdir()
                      if p.is_file() and p.suffix.lower() in MUSIC_EXTENSIONS)

    def start_music(self) -> None:
        if not self.enabled:
            return
        self.stop_music()
        files = self.music_files()
        random.shuffle(files)
        for path in files:
            try:
                self._pg.mixer.music.load(str(path))
                self._pg.mixer.music.set_volume(self.volume)
                self._pg.mixer.music.play(-1)
                self._music_mode = "file"
                log.info("Music: %s", path.name)
                return
            except Exception as exc:  # pragma: no cover
                log.warning("Cannot play music %s: %s", path, exc)
        if self._beat is None:
            self._beat = self._make(synth_beat())
        self._beat_channel = self._beat.play(loops=-1)
        self._music_mode = "beat"

    def pause_music(self) -> None:
        if not self.enabled:
            return
        if self._music_mode == "file":
            self._pg.mixer.music.pause()
        elif self._music_mode == "beat" and self._beat_channel:
            self._beat_channel.pause()

    def resume_music(self) -> None:
        if not self.enabled:
            return
        if self._music_mode == "file":
            self._pg.mixer.music.unpause()
        elif self._music_mode == "beat" and self._beat_channel:
            self._beat_channel.unpause()

    def stop_music(self) -> None:
        if not self.enabled:
            return
        if self._music_mode == "file":
            self._pg.mixer.music.stop()
        elif self._music_mode == "beat" and self._beat_channel:
            self._beat_channel.stop()
        self._music_mode = None
        self._beat_channel = None
