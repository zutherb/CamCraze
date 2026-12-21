"""Local highscores in ``highscores.json`` (written atomically)."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path

log = logging.getLogger(__name__)

MAX_ENTRIES = 5


class Highscores:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict[str, list[dict]] = {}
        self.load()

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self.data = {
                    k: [e for e in v if isinstance(e, dict) and isinstance(e.get("score"), (int, float))]
                    for k, v in raw.items() if isinstance(v, list)
                }
        except FileNotFoundError:
            self.data = {}
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Highscores unreadable (%s) – starting empty", exc)
            self.data = {}

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".highscores", dir=str(self.path.parent))
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self.data, fh, indent=2, ensure_ascii=False)
            os.replace(tmp, self.path)
        except OSError as exc:
            log.warning("Could not save highscores: %s", exc)

    def top(self, game: str) -> list[dict]:
        return list(self.data.get(game, []))

    def best(self, game: str) -> int:
        entries = self.data.get(game)
        return int(entries[0]["score"]) if entries else 0

    def submit(self, game: str, score: int, extra: dict | None = None) -> int | None:
        """Records the score. Returns the rank (1-based) or None."""
        score = int(score)
        if score <= 0:
            return None
        entries = self.data.setdefault(game, [])
        entry = {"score": score, "date": time.strftime("%Y-%m-%d %H:%M")}
        if extra:
            entry.update(extra)
        entries.append(entry)
        entries.sort(key=lambda e: e["score"], reverse=True)
        del entries[MAX_ENTRIES:]
        if entry not in entries:
            return None
        self.save()
        return entries.index(entry) + 1
