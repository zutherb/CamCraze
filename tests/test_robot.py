"""Robot mascot integration against a fake MCP server (no robot, no network beyond localhost)."""

from __future__ import annotations

import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from camcraze.engine.config import RobotConfig
from camcraze.engine.events import EventBus, GameEvent, outcome_for
from camcraze.games import FruitSlice, FunMirror
from camcraze.integrations.robot import McpClient, McpError, RobotReactions, plan_for

from .test_games import start

TOKEN = "pcmcp_test"


class FakeRobot:
    """Behaves like the PiCrawler MCP server: bearer token, JSON replies, 202 for notifications."""

    def __init__(self, refuse=()):
        self.calls: list[tuple[str, dict]] = []
        self.refuse = set(refuse)
        robot = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                    self.send_response(401)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if "id" not in msg:
                    self.send_response(202)
                    self.end_headers()
                    return
                method = msg["method"]
                if method == "initialize":
                    result = {"protocolVersion": msg["params"]["protocolVersion"],
                              "serverInfo": {"name": "picrawler", "title": "PiCrawler"}}
                else:
                    name, args = msg["params"]["name"], msg["params"]["arguments"]
                    robot.calls.append((name, args))
                    refused = args.get("name") in robot.refuse
                    text = f"The body refused {args.get('name')}." if refused else f"Did {args.get('name')}."
                    result = {"content": [{"type": "text", "text": text}], "isError": refused}
                body = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/mcp"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def actions(self):
        return [a["name"] for t, a in self.calls if t == "do_action"]

    def said(self):
        return [a["text"] for t, a in self.calls if t == "say"]

    def close(self):
        self.server.shutdown()


@pytest.fixture
def robot():
    r = FakeRobot()
    yield r
    r.close()


def reactions(url, **kw):
    return RobotReactions(McpClient(url, TOKEN, timeout=5), **kw)


# ---------------------------------------------------------------- plans
def test_outcomes():
    assert outcome_for(1, True) == "highscore"
    assert outcome_for(3, True) == "good"
    assert outcome_for(None, True) == "lose"
    assert outcome_for(None, False) == "done"


def test_plans_use_only_shelf_safe_actions():
    existing = {"stand", "sit", "nod", "shake head", "look left", "look right", "look up", "look down"}
    for ev in (GameEvent("app_start"), GameEvent("app_quit"), GameEvent("game_start"), GameEvent("life_lost"),
               *[GameEvent("game_over", {"outcome": o, "score": 5}) for o in ("highscore", "good", "lose", "done")]):
        for lang in ("de", "en"):
            _, steps = plan_for(ev, lang, rng=random.Random(1))
            for s in steps:
                if s.tool == "do_action":
                    assert s.arg in existing
                else:
                    assert s.tool == "say" and len(s.arg) <= 300 and "{" not in s.arg


def test_happy_and_sad_choreographies():
    _, happy = plan_for(GameEvent("game_over", {"outcome": "highscore", "score": 420}), "de", rng=random.Random(0))
    assert happy[0].tool == "say" and "420" in happy[0].arg
    assert [s.arg for s in happy[1:]] == ["look up", "sit", "stand", "sit", "stand", "nod"]
    _, sad = plan_for(GameEvent("game_over", {"outcome": "lose", "score": 3}), "en", speak=False)
    assert [s.arg for s in sad] == ["look down", "shake head", "sit"]
    assert plan_for(GameEvent("unknown"), "de") is None


# ---------------------------------------------------------------- client
def test_client_handshake_and_tool_call(robot):
    c = McpClient(robot.url, TOKEN)
    assert c.initialize()["serverInfo"]["name"] == "picrawler"
    assert c.ready
    assert c.call_tool("do_action", {"name": "wave"}) == (True, "Did wave.")


def test_client_wrong_token_raises(robot):
    with pytest.raises(McpError, match="401"):
        McpClient(robot.url, "wrong").initialize()


def test_client_unreachable_raises():
    with pytest.raises(McpError):
        McpClient("http://127.0.0.1:9/mcp", TOKEN, timeout=1).initialize()


# ---------------------------------------------------------------- reactions
def test_highscore_makes_the_robot_cheer(robot):
    r = reactions(robot.url)
    r.on_event(GameEvent("game_over", {"outcome": "highscore", "score": 99}))
    assert r.wait_idle(5)
    assert robot.actions() == ["look up", "sit", "stand", "sit", "stand", "nod"]
    assert "99" in robot.said()[0]
    r.close()


def test_refused_action_does_not_stop_the_reaction():
    robot = FakeRobot(refuse={"sit"})  # e.g. an obstacle lock on the robot
    try:
        r = reactions(robot.url, speak=False)
        r.on_event(GameEvent("game_over", {"outcome": "lose", "score": 1}))
        assert r.wait_idle(5)
        assert robot.actions() == ["look down", "shake head", "sit"]
        assert r.history[-1][2] is False
        r.close()
    finally:
        robot.close()


def test_restricted_action_list_is_enforced(robot):
    r = reactions(robot.url, speak=False, actions=("nod",))  # e.g. robot.actions = ["nod"]
    r.on_event(GameEvent("game_over", {"outcome": "highscore", "score": 1}))
    r.on_event(GameEvent("app_quit"))
    assert r.wait_idle(5)
    assert set(robot.actions()) == {"nod"}
    r.close()


def test_speech_is_rate_limited(robot):
    r = reactions(robot.url)
    for _ in range(3):
        r.on_event(GameEvent("game_over", {"outcome": "lose", "score": 1}))
        r.wait_idle(5)
    assert len(robot.said()) == 1
    r.close()


def test_life_lost_is_throttled(robot):
    now = [100.0]
    r = reactions(robot.url, speak=False, clock=lambda: now[0])
    r.on_event(GameEvent("life_lost", {"lives": 2}))
    r.wait_idle(5)
    r.on_event(GameEvent("life_lost", {"lives": 1}))  # within the cooldown
    r.wait_idle(5)
    assert robot.actions() == ["shake head"]
    now[0] += 10
    r.on_event(GameEvent("life_lost", {"lives": 1}))
    r.wait_idle(5)
    assert robot.actions() == ["shake head", "shake head"]
    r.react_to_lives = False
    now[0] += 10
    r.on_event(GameEvent("life_lost", {"lives": 1}))
    r.wait_idle(5)
    assert len(robot.actions()) == 2
    r.close()


def test_unreachable_robot_never_blocks_the_caller():
    import time

    r = reactions("http://127.0.0.1:9/mcp")
    t0 = time.monotonic()
    for _ in range(20):
        r.on_event(GameEvent("game_over", {"outcome": "good", "score": 1}))
    assert time.monotonic() - t0 < 0.1
    r.close(timeout=2)


def test_token_from_environment(monkeypatch, tmp_path):
    from camcraze.integrations.robot import _read_token

    f = tmp_path / "t"
    f.write_text(" filetoken \n")
    assert _read_token(RobotConfig(token_file=str(f))) == "filetoken"
    monkeypatch.setenv("CAMCRAZE_ROBOT_TOKEN", "envtoken")
    assert _read_token(RobotConfig(token_file=str(f))) == "envtoken"


# ---------------------------------------------------------------- game → events
def test_games_emit_events(app, fake_tracker):
    seen: list[GameEvent] = []
    app.events.subscribe(seen.append)
    game = start(app, FruitSlice)
    assert seen[-1].type == "game_start" and seen[-1].data["game"] == "fruit_slice"
    game.lose_life()
    assert seen[-1].type == "life_lost" and seen[-1].data["lives"] == 2
    game.score = 50
    game.end_round()
    over = seen[-1]
    assert over.type == "game_over" and over.data["outcome"] == "highscore" and over.data["score"] == 50
    game.restart()
    game.handle_action(__import__("camcraze.engine.input", fromlist=["Action"]).Action.CONFIRM)
    game.update(1 / 60)
    game.score = 10
    game.lose_life(), game.lose_life(), game.lose_life()
    assert seen[-1].data["outcome"] == "good" and seen[-1].data["reason"] == "OUT OF LIVES"
    assert [e.type for e in seen].count("life_lost") == 3  # the last life ends the game instead


def test_game_without_score_reports_done(app):
    seen = []
    app.events.subscribe(seen.append)
    game = start(app, FunMirror)
    game.end_round("BYE")
    assert seen[-1].data["outcome"] == "done"


def test_broken_listener_does_not_break_the_game():
    bus = EventBus()
    bus.subscribe(lambda e: 1 / 0)
    got = []
    bus.subscribe(got.append)
    bus.emit("app_start")
    assert got and got[0].type == "app_start"


def test_app_with_robot_enabled(tmp_path, fake_tracker, robot):
    import pygame

    from camcraze.app import App
    from camcraze.engine.config import Config

    cfg = Config()
    cfg.root = tmp_path
    cfg.display.fullscreen, cfg.display.renderer, cfg.audio.enabled = False, "software", False
    cfg.robot.enabled, cfg.robot.url, cfg.robot.token, cfg.robot.speak = True, robot.url, TOKEN, False
    app = App(cfg, force_dummy=True, tracker=fake_tracker)
    try:
        app.integrations[0].wait_idle(5)
        assert robot.actions() == ["stand", "nod"]
    finally:
        app.shutdown()
        pygame.quit()
    assert robot.actions()[-2:] == ["nod", "sit"]  # goodbye
