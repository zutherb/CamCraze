"""Process bus: events and commands between the game and its worker processes.

Only *rare* messages travel here – "camera opened", "switched to mouse mode",
"hand tracking slower please", statistics once a second, log records. Data
streams (camera frames, motion, hands, body mask) go through shared memory
(:mod:`camcraze.engine.shm`), where only the newest state counts.

Messages are ``(topic, data)`` with a small dict as data. Each worker has one
duplex pipe to the game process; :class:`ProcessBus` polls all of them once
per frame (never blocking) and calls the handlers subscribed to a topic.
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from typing import Callable

log = logging.getLogger(__name__)

Handler = Callable[[str, dict], None]


class Endpoint:
    """One side of a worker pipe; ``send`` is safe from several threads."""

    def __init__(self, conn):
        self.conn = conn
        self._lock = threading.Lock()

    def send(self, topic: str, **data) -> bool:
        try:
            with self._lock:
                self.conn.send((topic, data))
            return True
        except (OSError, EOFError, BrokenPipeError):
            return False

    def poll(self, limit: int = 100) -> list[tuple[str, dict]]:
        out = []
        try:
            while len(out) < limit and self.conn.poll():
                out.append(self.conn.recv())
        except (OSError, EOFError):
            pass
        return out


class ProcessBus:
    """Game-process side: one endpoint per worker, handlers per topic."""

    def __init__(self):
        self.endpoints: dict[str, Endpoint] = {}
        self._handlers: dict[str, list[Handler]] = defaultdict(list)

    def add(self, worker: str, endpoint: Endpoint) -> None:
        self.endpoints[worker] = endpoint

    def subscribe(self, topic: str, handler: Handler) -> None:
        self._handlers[topic].append(handler)

    def send(self, worker: str, topic: str, **data) -> bool:
        ep = self.endpoints.get(worker)
        return ep.send(topic, **data) if ep else False

    def poll(self) -> None:
        for worker, ep in list(self.endpoints.items()):
            for topic, data in ep.poll():
                for handler in [*self._handlers.get(topic, ()), *self._handlers.get("*", ())]:
                    try:
                        handler(topic, dict(data, worker=worker))
                    except Exception:  # a handler must never break the game loop
                        log.exception("Bus handler failed for %s", topic)


class BusLogHandler(logging.Handler):
    """In a worker: forwards log records to the game process (which writes the log file)."""

    def __init__(self, endpoint: Endpoint):
        super().__init__()
        self.endpoint = endpoint

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.endpoint.send("log", level=record.levelno, name=record.name, message=record.getMessage())
        except Exception:  # pragma: no cover
            pass
