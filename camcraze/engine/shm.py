"""Shared-memory triple buffer: the newest data from one process to another.

One writer, one reader, no copies and no queue: the writer fills the *back*
slot and publishes it; the reader takes the newest published slot as its
*front* slot and keeps reading it undisturbed until it asks for a newer one.
Only the three slot indices are guarded by a lock (a few microseconds), so
neither side ever waits for the other's work. Old data is simply overwritten –
for camera frames and tracking results only the newest state matters.

A buffer is described by ``fields``: name → (shape, dtype). Every slot holds
one array per field.
"""

from __future__ import annotations

from multiprocessing import shared_memory

import numpy as np

Fields = dict[str, tuple[tuple[int, ...], str]]

_CTRL = 4  # int64: back, middle, front, fresh
_ALIGN = 64


def _layout(fields: Fields) -> tuple[dict[str, tuple[int, tuple[int, ...], np.dtype]], int]:
    offsets, pos = {}, 0
    for name, (shape, dtype) in fields.items():
        dt = np.dtype(dtype)
        pos = (pos + _ALIGN - 1) // _ALIGN * _ALIGN
        offsets[name] = (pos, tuple(shape), dt)
        pos += int(np.prod(shape)) * dt.itemsize
    return offsets, (pos + _ALIGN - 1) // _ALIGN * _ALIGN


class TripleBuffer:
    def __init__(self, fields: Fields, lock, name: str | None = None):
        """``name=None`` creates the shared memory (owner), otherwise attaches to it."""
        self.fields = fields
        self.lock = lock
        self._layout, self._slot_size = _layout(fields)
        size = _ALIGN + 3 * self._slot_size
        self.owner = name is None
        self.shm = shared_memory.SharedMemory(create=self.owner, size=size, name=name)
        self.name = self.shm.name
        self._ctrl = np.ndarray((_CTRL,), np.int64, self.shm.buf, 0)
        if self.owner:
            self._ctrl[:] = (0, 1, 2, 0)
        self._slots = [self._views(i) for i in range(3)]

    def spec(self) -> tuple:
        """What another process needs to attach: pass it to :meth:`attach`."""
        return self.fields, self.lock, self.name

    @classmethod
    def attach(cls, spec: tuple) -> TripleBuffer:
        fields, lock, name = spec
        return cls(fields, lock, name)

    def _views(self, slot: int) -> dict[str, np.ndarray]:
        base = _ALIGN + slot * self._slot_size
        return {name: np.ndarray(shape, dt, self.shm.buf, base + off)
                for name, (off, shape, dt) in self._layout.items()}

    # ------------------------------------------------------------- writer
    def back(self) -> dict[str, np.ndarray]:
        """The slot to fill next (only the writer touches it)."""
        return self._slots[int(self._ctrl[0])]

    def publish(self) -> None:
        with self.lock:
            back, middle = int(self._ctrl[0]), int(self._ctrl[1])
            self._ctrl[0], self._ctrl[1], self._ctrl[3] = middle, back, 1

    # ------------------------------------------------------------- reader
    def latest(self) -> tuple[bool, dict[str, np.ndarray]]:
        """(new?, views of the newest slot). The views stay valid until the next call."""
        with self.lock:
            fresh = bool(self._ctrl[3])
            if fresh:
                front, middle = int(self._ctrl[2]), int(self._ctrl[1])
                self._ctrl[2], self._ctrl[1], self._ctrl[3] = middle, front, 0
            front = int(self._ctrl[2])
        return fresh, self._slots[front]

    # ---------------------------------------------------------- lifecycle
    def close(self) -> None:
        self._slots = []
        self._ctrl = None
        try:
            self.shm.close()
        except BufferError:  # pragma: no cover - a view is still alive somewhere
            pass
        if self.owner:
            try:
                self.shm.unlink()
            except FileNotFoundError:  # pragma: no cover
                pass
