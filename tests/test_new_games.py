"""Game logic of Punch Pads, Star Catcher, Turbo Runner and Wall Rush."""

from __future__ import annotations

import pytest

from camcraze.engine.input import Action
from camcraze.games import GAMES, PunchPads, StarCatcher, TurboRunner, WallRush
from camcraze.games import punch_pads, star_catcher, turbo_runner, wall_rush
from camcraze.menu import PER_ROW, tile_rects

from .test_games import start


def run(game, seconds, dt=1 / 60):
    for _ in range(int(seconds / dt)):
        game.update(dt)


# ---------------------------------------------------------------- punch pads
def test_pad_scoring_and_difficulty():
    assert punch_pads.pad_points("pad", 1) == 100
    assert punch_pads.pad_points("gold", 10) == 250 * 3
    assert punch_pads.pad_points("mine", 3) == 0
    assert punch_pads.spawn_interval(0) > punch_pads.spawn_interval(60) >= 0.5


def test_punching_a_pad_scores(app, fake_tracker):
    game = start(app, PunchPads)
    pad = game.spawn("pad")
    fake_tracker.hot = [tuple(pad.hitbox())]
    run(game, 0.2)
    assert pad in game.pads  # not armed yet – no lucky hit on spawn
    run(game, 0.3)
    assert pad not in game.pads and game.score == 100 and game.combo == 1


def test_touching_a_mine_costs_a_life(app, fake_tracker):
    game = start(app, PunchPads)
    game.spawn_timer = 99
    mine = game.spawn("mine")
    fake_tracker.hot = [tuple(mine.hitbox())]
    run(game, 0.5)
    assert game.lives == 2 and game.score == 0


def test_missed_pad_breaks_the_combo(app):
    game = start(app, PunchPads)
    game.spawn_timer = 99
    game.combo = 7
    game.spawn("pad")
    run(game, 3.0)
    assert game.combo == 0 and game.misses == 1 and game.lives == 3


# ---------------------------------------------------------------- star catcher
def test_catching_a_star(app, fake_tracker):
    game = start(app, StarCatcher)
    game.spawn_timer = 99
    star = game.spawn("star")
    star.y = game.H * 0.5
    fake_tracker.hot = [tuple(star.hitbox())]
    game.update(1 / 60)
    assert game.caught == 1 and game.score == star_catcher.star_points("star", 1)


def test_stars_above_the_catch_line_cannot_be_caught(app, fake_tracker):
    game = start(app, StarCatcher)
    game.spawn_timer = 99
    star = game.spawn("star")
    fake_tracker.value = 1.0  # motion everywhere
    game.update(1 / 60)
    assert star in game.items


def test_dropped_star_and_cloud_cost_lives(app, fake_tracker):
    game = start(app, StarCatcher)
    game.spawn_timer = 99
    star = game.spawn("star")
    star.y = game.H + 200
    game.update(1 / 60)
    assert game.lives == 2
    cloud = game.spawn("cloud")
    cloud.y = game.H * 0.6
    fake_tracker.hot = [tuple(cloud.hitbox())]
    game.update(1 / 60)
    assert game.lives == 1


def test_dropped_gold_star_is_free(app):
    game = start(app, StarCatcher)
    game.spawn_timer = 99
    game.spawn("gold").y = game.H + 200
    game.update(1 / 60)
    assert game.lives == 3


# ---------------------------------------------------------------- turbo runner
def test_speed_follows_motion():
    assert turbo_runner.target_speed(0.0) == 0
    assert turbo_runner.target_speed(turbo_runner.FULL_MOTION) == turbo_runner.MAX_SPEED
    assert 0 < turbo_runner.target_speed(0.05) < turbo_runner.MAX_SPEED
    assert turbo_runner.jump_height(turbo_runner.JUMP_TIME / 2) > turbo_runner.HURDLE_HEIGHT
    assert turbo_runner.jump_height(0) == turbo_runner.jump_height(turbo_runner.JUMP_TIME) == 0


def test_running_on_the_spot_moves_the_runner(app, fake_tracker):
    game = start(app, TurboRunner)
    game.hurdles = [1000.0]
    fake_tracker.global_value = 0.0
    run(game, 2)
    assert game.distance < 0.1
    fake_tracker.global_value = 0.11
    run(game, 3)
    assert game.speed > 9 and game.distance > 15 and game.score >= int(game.distance)


def test_hurdle_cleared_with_a_jump_and_knocked_without(app, fake_tracker):
    game = start(app, TurboRunner)
    game.hurdles = [game.distance]  # right under the runner, who is on the ground
    game.update(1 / 60)
    assert game.knocked == 1 and game.stumble > 0
    # now jump: upward motion in the upper body zone
    fake_tracker.hot = [tuple(game.jump_zone())]
    fake_tracker.vector = (0.0, -0.8)
    game.update(1 / 60)
    assert game.air_time > 0
    fake_tracker.hot, fake_tracker.vector = [], (0.0, 0.0)
    run(game, turbo_runner.JUMP_TIME / 2)
    game.hurdles = [game.distance]
    game.update(1 / 60)
    assert game.cleared == 1


def test_running_arms_without_upward_motion_do_not_jump():
    assert not turbo_runner.is_jump(0.5, (0.0, 0.2))
    assert not turbo_runner.is_jump(0.05, (0.0, -0.9))
    assert turbo_runner.is_jump(0.2, (0.1, -0.6))


# ---------------------------------------------------------------- wall rush
def test_all_shapes_are_valid_and_have_a_gap():
    for name, rows in wall_rush.SHAPES.items():
        gap = wall_rush.parse_shape(rows)
        assert 0 < len(gap) < wall_rush.COLS * wall_rush.ROWS, name


def test_judge():
    assert wall_rush.judge(0.3, 0.0)
    assert not wall_rush.judge(0.02, 0.0)  # nobody moved in the gap
    assert not wall_rush.judge(0.3, 0.5)  # moved through the wall


def _wall_until_result(game):
    for _ in range(int((game.duration + 0.1) * 60)):
        game.update(1 / 60)
        if game.result is not None:
            return game.result
    raise AssertionError("no result")


def test_moving_only_in_the_gap_passes(app, fake_tracker):
    game = start(app, WallRush)
    fake_tracker.hot = [tuple(game.cell_rect(c, r).inflate(-40, -40)) for c, r in game.gap]
    assert _wall_until_result(game) is True
    assert game.passed == 1 and game.score > 0 and game.lives == 3


def test_moving_everywhere_hits_the_wall(app, fake_tracker):
    game = start(app, WallRush)
    fake_tracker.value = 0.5
    assert _wall_until_result(game) is False
    assert game.lives == 2
    run(game, wall_rush.RESULT_TIME + 0.05)
    assert game.result is None and game.t < 0.2  # next wall is coming


def test_standing_still_fails_too(app):
    game = start(app, WallRush)
    assert _wall_until_result(game) is False


# ---------------------------------------------------------------- menu
def test_menu_tiles_fit_the_screen_and_do_not_overlap():
    rects = tile_rects(len(GAMES), 1920)
    for i, r in enumerate(rects):
        assert 0 <= r.left and r.right <= 1920 and r.bottom <= 1080 - 110
        assert not any(r.colliderect(o) for o in rects[i + 1:])


def test_menu_navigation_between_rows(app):
    menu = app.menu
    menu.selected = 2
    menu.handle_action(Action.DOWN)
    assert menu.selected == 2 + PER_ROW
    menu.selected = 4
    menu.handle_action(Action.DOWN)  # short last row → last game
    assert menu.selected == len(GAMES) - 1
    menu.handle_action(Action.UP)
    assert menu.selected == len(GAMES) - 1 - PER_ROW
    menu.handle_action(Action.UP)
    assert menu.selected == len(GAMES) - 1 - PER_ROW


@pytest.mark.parametrize("cls", [PunchPads, StarCatcher, TurboRunner, WallRush], ids=lambda c: c.key)
def test_new_games_report_results_to_integrations(app, cls):
    seen = []
    app.events.subscribe(seen.append)
    game = start(app, cls)
    game.end_round("TEST")
    assert [e.type for e in seen][-2:] == ["game_start", "game_over"]


# ---------------------------------------------------------------- block storm
from camcraze.games import BlockStorm, block_storm  # noqa: E402


def test_turning_four_times_gives_the_same_piece():
    for _, cells, _, _ in block_storm.PIECES:
        c = block_storm.normalize(cells)
        assert block_storm.turn(block_storm.turn(block_storm.turn(block_storm.turn(c)))) == c


def test_seven_distinct_four_cell_pieces():
    shapes = set()
    for _, cells, _, _ in block_storm.PIECES:
        assert len(cells) == 4
        c = block_storm.normalize(cells)
        shapes.add(min(tuple(c), tuple(block_storm.turn(c)), tuple(block_storm.turn(block_storm.turn(c))),
                       tuple(block_storm.turn(block_storm.turn(block_storm.turn(c))))))
    assert len(shapes) == 7


def test_full_rows_are_cleared_and_scored():
    grid = [[None] * block_storm.COLS for _ in range(block_storm.ROWS)]
    grid[-1] = [(1, 1, 1)] * block_storm.COLS
    grid[-2][0] = (2, 2, 2)
    rows = block_storm.full_rows(grid)
    assert rows == [block_storm.ROWS - 1]
    new = block_storm.clear_rows(grid, rows)
    assert len(new) == block_storm.ROWS and new[-1][0] == (2, 2, 2) and new[0] == [None] * block_storm.COLS
    assert block_storm.row_points(2, 3) == 750
    assert block_storm.fall_interval(1) > block_storm.fall_interval(10) >= 0.12


def test_hand_intent():
    bar = [(4, 3), (5, 3), (6, 3)]  # flat piece in columns 4-6, row 3
    assert block_storm.hand_intent(None, bar) is None
    assert block_storm.hand_intent((5, 3), bar) == "turn"
    assert block_storm.hand_intent((4, 2), bar) == "turn"  # just above it
    assert block_storm.hand_intent((2, 3), bar) == "left"
    assert block_storm.hand_intent((9, 4), bar) == "right"
    assert block_storm.hand_intent((5, 6), bar) == "down"
    assert block_storm.hand_intent((1, 7), bar) == "left"  # low but far beside it


def _bar(game, x=5):
    game.piece = block_storm.Piece("LINE", block_storm.normalize([(0, 0), (1, 0), (2, 0), (3, 0)]),
                                   (255, 120, 200), x, 3)
    game.fall_timer = -99  # no gravity during the test


def test_waving_on_the_piece_turns_it(app, fake_tracker):
    game = start(app, BlockStorm)
    _bar(game, 4)
    fake_tracker.hot = [tuple(game.cell_rect(5, 3))]
    run(game, block_storm.TURN_DWELL + 0.25)
    assert game.piece.cells == [(0, 0), (0, 1), (0, 2), (0, 3)]


def test_turning_survives_a_short_slip(app, fake_tracker):
    game = start(app, BlockStorm)
    _bar(game, 4)
    on, off = [tuple(game.cell_rect(5, 3))], []
    for hot, secs in ((on, 0.2), (off, 0.05), (on, 0.25)):
        fake_tracker.hot = hot
        run(game, secs)
    assert game.piece.cells == [(0, 0), (0, 1), (0, 2), (0, 3)]


def test_waving_far_away_does_nothing(app, fake_tracker):
    game = start(app, BlockStorm)
    _bar(game, 4)
    fake_tracker.hot = [(game.board.right + 600, 900, 50, 50)]
    run(game, 1.0)
    assert game.piece.cells == [(0, 0), (1, 0), (2, 0), (3, 0)] and game.piece.x == 4


def test_piece_walks_to_the_hand_and_then_turns(app, fake_tracker):
    game = start(app, BlockStorm)
    _bar(game, 6)
    fake_tracker.hot = [tuple(game.cell_rect(1, 4))]
    run(game, 1.0)
    assert game.piece.x == 1  # walked left until the hand was on it ...
    run(game, 0.5)
    assert game.piece.cells != [(0, 0), (1, 0), (2, 0), (3, 0)]  # ... and then it turned


def test_hand_below_the_piece_drops_it(app, fake_tracker):
    game = start(app, BlockStorm)
    _bar(game, 4)
    fake_tracker.hot = [tuple(game.cell_rect(5, 8))]
    run(game, block_storm.DROP_DELAY + 0.4)
    assert game.piece.y > 5 and game.score > 0


def test_hold_puts_a_piece_aside_and_swaps_back(app, fake_tracker):
    game = start(app, BlockStorm)
    first = game.piece
    coming = game.next
    fake_tracker.hot = [tuple(game.hold_button.rect)]
    run(game, block_storm.HOLD_DWELL + 0.05)
    assert game.held is first and game.piece is coming
    run(game, block_storm.HOLD_DWELL + 0.05)
    assert game.held is first and game.piece is coming  # only once per piece
    fake_tracker.hot = []
    while game.piece is coming:
        game.step_down()
    second = game.piece
    assert game.hold() and game.piece is first and game.held is second


def test_dropping_pieces_fills_and_clears_a_row(app):
    game = start(app, BlockStorm)
    for x in (0, 4, 8):
        game.piece = block_storm.Piece("LINE", [(0, 0), (1, 0), (2, 0), (3, 0)], (0, 200, 255), x, 0)
        while game.step_down():
            pass
    assert game.clearing == [block_storm.ROWS - 1]
    run(game, 0.5)
    assert game.rows_cleared == 1 and game.score == 100 and game.piece is not None
    assert all(c is None for c in game.grid[-1])


def test_stack_reaching_the_top_ends_the_game(app):
    game = start(app, BlockStorm)
    for r in range(block_storm.ROWS):
        game.grid[r] = [(9, 9, 9)] * (block_storm.COLS - 1) + [None]
    game.piece = None
    game.spawn()
    assert game.state == "over" and game.end_reason == "STACK OVERFLOW"


def test_gamepad_controls(app):
    game = start(app, BlockStorm)
    held = game.piece
    game.handle_action(Action.UP)
    assert game.held is held
    x = game.piece.x
    game.handle_action(Action.RIGHT)
    assert game.piece.x == x + 1
    y = game.piece.y
    game.handle_action(Action.DOWN)
    assert game.piece.y == y + 1
