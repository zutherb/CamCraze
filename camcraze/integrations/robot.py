"""Robot mascot: a walking robot next to the TV cheers or mourns with the players.

Fully decoupled from the robot's code: CamCraze is just another client of the
robot's public MCP server (JSON-RPC over HTTPS, bearer token) and only uses
the tools ``do_action`` and ``say``. Developed against the PiCrawler MCP server
(https://github.com/zutherb/picrawler, ``services/mcp``), but any MCP server with
those two tools works. All safety stays on the robot: one movement at a time,
battery and obstacle locks, and its own arbiter decide what really happens.

Everything runs on a worker thread; an unreachable robot never slows the game.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import random
import ssl
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .. import __version__
from ..engine.config import RobotConfig
from ..engine.events import GameEvent

log = logging.getLogger(__name__)

PROTOCOL_VERSION = "2025-06-18"
RETRY_AFTER_S = 15.0
SAY_MIN_INTERVAL_S = 10.0  # the robot allows only a few announcements per minute
LIFE_COOLDOWN_S = 6.0


class McpError(Exception):
    pass


# --------------------------------------------------------------------------
# Minimal MCP client (stdlib only)
# --------------------------------------------------------------------------
class McpClient:
    def __init__(self, url: str, token: str, ca_file: str | None = None, timeout: float = 30.0):
        self.url = url
        self.token = token
        self.timeout = timeout
        self.protocol: str | None = None
        self.session: str | None = None
        self._id = 0
        self._ssl = None
        if url.startswith("https"):
            self._ssl = ssl.create_default_context(cafile=ca_file or None)

    @property
    def ready(self) -> bool:
        return self.protocol is not None

    def _post(self, message: dict) -> dict | None:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.token}",
        }
        if self.protocol:
            headers["MCP-Protocol-Version"] = self.protocol
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        req = urllib.request.Request(self.url, json.dumps(message).encode(), headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=self._ssl) as resp:
                session = resp.headers.get("Mcp-Session-Id")
                if session:
                    self.session = session
                body = resp.read().decode("utf-8", "replace")
                if resp.status == 202 or not body.strip():
                    return None
                if "text/event-stream" in (resp.headers.get("Content-Type") or ""):
                    data = [line[5:].strip() for line in body.splitlines() if line.startswith("data:")]
                    body = data[-1] if data else "{}"
                return json.loads(body)
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read()[:200]
            except OSError:
                detail = b""
            raise McpError(f"HTTP {exc.code}: {detail!r}") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise McpError(str(exc)) from exc

    def _request(self, method: str, params: dict) -> dict:
        self._id += 1
        reply = self._post({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
        if not isinstance(reply, dict):
            raise McpError("empty reply")
        if "error" in reply:
            raise McpError(str(reply["error"].get("message", reply["error"])))
        return reply.get("result") or {}

    def initialize(self) -> dict:
        self.protocol = None
        self.session = None
        result = self._request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "camcraze", "version": __version__},
        })
        self.protocol = result.get("protocolVersion", PROTOCOL_VERSION)
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return result

    def call_tool(self, name: str, arguments: dict) -> tuple[bool, str]:
        """Returns (ok, text). Tool errors (e.g. "Busy", body refused) are ok=False, not exceptions."""
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        text = " ".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")
        return not result.get("isError", False), text


# --------------------------------------------------------------------------
# Reactions
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Step:
    tool: str  # "do_action" | "say"
    arg: str  # action name or text


PHRASES = {
    "de": {
        "app_start": ["Ich bin jetzt eure Spielkonsole! Stellt euch vor die Kamera!", "Spielzeit! Ich feuere euch an!"],
        "highscore": ["Wahnsinn! Neuer Rekord mit {score} Punkten!", "Juhu! {score} Punkte, so gut war noch keiner!"],
        "good": ["Gut gemacht! {score} Punkte!", "Stark, {score} Punkte. Das kommt in die Bestenliste!"],
        "lose": ["Oh nein... {score} Punkte. Nächstes Mal klappt es!", "Schade! Komm, noch eine Runde!"],
        "done": ["Das sah lustig aus!", "Ihr seid echte Spiegel-Künstler!"],
        "app_quit": ["Tschüss! Das hat Spaß gemacht!"],
    },
    "en": {
        "app_start": ["I am your game console now! Step in front of the camera!", "Game time! I will cheer for you!"],
        "highscore": ["Amazing! New record with {score} points!", "Yay! {score} points, nobody was ever better!"],
        "good": ["Well done! {score} points!", "Great, {score} points. That makes the leaderboard!"],
        "lose": ["Oh no... {score} points. Next time it will work!", "Too bad! Come on, one more round!"],
        "done": ["That looked funny!", "You are true mirror artists!"],
        "app_quit": ["Bye! That was fun!"],
    },
}

# Actions that keep all feet in place, so the robot may stand on a shelf or cabinet.
# "dance", "push up" and "excited" shift the body and are never sent unless the user
# adds them to robot.actions; walk/turn are not used at all.
SAFE_ACTIONS = ("stand", "sit", "nod", "shake head", "look up", "look down", "look left", "look right")

# Only actions the robot already has – no robot code is needed.
CHOREOGRAPHY: dict[str, list[Step]] = {
    "app_start": [Step("do_action", "stand"), Step("do_action", "nod")],
    "game_start": [Step("do_action", "stand")],
    # joy: bouncing up and down on the spot
    "highscore": [Step("do_action", "look up"), Step("do_action", "sit"), Step("do_action", "stand"),
                  Step("do_action", "sit"), Step("do_action", "stand"), Step("do_action", "nod")],
    "good": [Step("do_action", "nod"), Step("do_action", "sit"), Step("do_action", "stand")],
    # sorrow: head down, shaking it, then sitting down until the next game
    "lose": [Step("do_action", "look down"), Step("do_action", "shake head"), Step("do_action", "sit")],
    "done": [Step("do_action", "nod")],
    "life_lost": [Step("do_action", "shake head")],
    "app_quit": [Step("do_action", "nod"), Step("do_action", "sit")],
}


def plan_for(event: GameEvent, language: str = "de", speak: bool = True,
             rng: random.Random | None = None, allowed=SAFE_ACTIONS) -> tuple[str, list[Step]] | None:
    """(reaction name, steps) for a game event, or None if the robot should not react."""
    rng = rng or random
    if event.type == "game_over":
        key = event.data.get("outcome", "lose")
    elif event.type in ("app_start", "app_quit", "game_start", "life_lost"):
        key = event.type
    else:
        return None
    steps = [s for s in CHOREOGRAPHY.get(key, []) if s.tool != "do_action" or s.arg in allowed]
    phrases = PHRASES.get(language, PHRASES["en"]).get(key)
    if speak and phrases:
        text = rng.choice(phrases).format(score=event.data.get("score", 0))
        steps.insert(0, Step("say", text))  # speech first, it plays while the robot moves
    return key, steps


def _read_token(cfg: RobotConfig) -> str:
    token = os.environ.get("CAMCRAZE_ROBOT_TOKEN", "") or cfg.token
    if not token and cfg.token_file:
        try:
            token = Path(cfg.token_file).expanduser().read_text(encoding="utf-8").strip()
        except OSError as exc:
            log.warning("Robot token file unreadable: %s", exc)
    return token


class RobotReactions:
    """Listens to game events and lets the robot react on its own thread."""

    def __init__(self, client: McpClient, language: str = "de", speak: bool = True, react_to_lives: bool = True,
                 clock=time.monotonic, actions=SAFE_ACTIONS):
        self.client = client
        self.actions = tuple(actions)
        self.language = language
        self.speak = speak
        self.react_to_lives = react_to_lives
        self.clock = clock
        self._queue: queue.Queue = queue.Queue()
        self._last_say = -1e9
        self._last_life = -1e9
        self._retry_at = 0.0
        self._busy = threading.Event()
        self.history: list[tuple[str, str, bool, str]] = []  # (tool, arg, ok, text) – for tests/debugging
        self._thread = threading.Thread(target=self._run, name="robot", daemon=True)
        self._thread.start()

    @classmethod
    def from_config(cls, cfg: RobotConfig) -> "RobotReactions":
        token = _read_token(cfg)
        if not token:
            log.warning("robot.enabled is set but no token is configured – the robot will refuse")
        ca = str(Path(cfg.ca_file).expanduser()) if cfg.ca_file else None
        client = McpClient(cfg.url, token, ca, cfg.timeout_s)
        return cls(client, cfg.language, cfg.speak, cfg.react_to_lives, actions=cfg.actions)

    # ------------------------------------------------------------ events
    def on_event(self, event: GameEvent) -> None:
        if event.type == "life_lost":
            now = self.clock()
            # small reaction only when the robot is idle and not too often
            if (not self.react_to_lives or self._busy.is_set() or not self._queue.empty()
                    or now - self._last_life < LIFE_COOLDOWN_S):
                return
            self._last_life = now
        plan = plan_for(event, self.language, self.speak, allowed=self.actions)
        if plan is None:
            return
        if event.type in ("game_over", "app_quit"):
            self._drain()  # the result matters more than anything still waiting
        self._queue.put(plan)

    def _drain(self) -> None:
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass

    # ------------------------------------------------------------ worker
    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            name, steps = item
            self._busy.set()
            try:
                self._perform(name, steps)
            finally:
                self._busy.clear()

    def _connect(self) -> bool:
        if self.client.ready:
            return True
        if self.clock() < self._retry_at:
            return False
        try:
            info = self.client.initialize()
            log.info("Robot connected: %s", info.get("serverInfo", {}).get("title", self.client.url))
            return True
        except McpError as exc:
            self._retry_at = self.clock() + RETRY_AFTER_S
            log.warning("Robot not reachable (%s) – retrying in %.0f s", exc, RETRY_AFTER_S)
            return False

    def _perform(self, name: str, steps: list[Step]) -> None:
        if not self._connect():
            return
        log.info("Robot reaction: %s", name)
        for step in steps:
            if step.tool == "say":
                now = self.clock()
                if now - self._last_say < SAY_MIN_INTERVAL_S:
                    continue
                self._last_say = now
                self._call("say", {"text": step.arg[:300]}, step.arg)
                continue
            if step.arg not in self.actions:  # never trust the plan alone
                continue
            self._call("do_action", {"name": step.arg}, step.arg)

    def _call(self, tool: str, args: dict, label: str) -> bool:
        try:
            ok, text = self.client.call_tool(tool, args)
        except McpError as exc:
            log.warning("Robot call %s(%s) failed: %s", tool, label, exc)
            self.client.protocol = None  # reconnect next time (e.g. robot restarted)
            self._retry_at = self.clock() + RETRY_AFTER_S
            self.history.append((tool, label, False, str(exc)))
            return False
        if not ok:
            log.info("Robot refused %s(%s): %s", tool, label, text)
        self.history.append((tool, label, ok, text))
        return ok

    # ------------------------------------------------------------- close
    def wait_idle(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._queue.empty() and not self._busy.is_set():
                return True
            time.sleep(0.02)
        return False

    def close(self, timeout: float = 8.0) -> None:
        """Lets the goodbye finish (bounded), then stops the worker."""
        self.wait_idle(timeout)
        self._queue.put(None)
        self._thread.join(timeout=1.0)
