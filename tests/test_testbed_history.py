"""The testbed's played presses on the moves of a game state (plybench's state_bandit): the values, the press, the record, the references."""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any, cast

from plyagents.testbed.cells import Cell, Draw
from plyagents.testbed.history import chances, floor_regret, pattern_floor, play, press_won, replay, simulate, state_values
from plyagents.textrl.player import TextRLPlayer

# x on 0 and 1, o on 3 and 4, x to move; the legal moves are 2 (wins), 5 (blocks, draws) and 6, 7, 8 (lose)
STATE = "state_bandit:game=tic_tac_toe,path=0;3;1;4"
LEGAL = ["C3R1", "C3R2", "C1R3", "C2R3", "C3R3"]


def cell(game: str = STATE, **fields: Any) -> Cell:
    return Cell("s", "M0", "L0", game, (), "textrl", None, **fields)


def test_a_state_bandit_cell_plays_and_has_the_values_of_its_moves():
    assert cell().plays and cell().state_bandit
    assert not cell("tic_tac_toe:").plays
    assert state_values(STATE) == (1.0, 0.5, 0.0, 0.0, 0.0)
    assert all(chances(cell(), game) == [1.0, 0.5, 0.0, 0.0, 0.0] for game in (1, 7))


def test_a_press_gives_the_moves_value_as_won_drawn_or_lost_without_a_random_number():
    results = {action: {play(cell(), Draw(0, k, 40), LEGAL, action) for k in range(40)} for action in LEGAL}
    assert results == {"C3R1": {("won", 1.0)}, "C3R2": {("drawn", 0.5)}, "C1R3": {("lost", 0.0)}, "C2R3": {("lost", 0.0)}, "C3R3": {("lost", 0.0)}}
    assert [press_won(cell(), 5, p) for p in (1.0, 0.5, 0.0)] == [True, False, False]


def test_a_bandit_cell_with_a_schedule_still_plays_won_or_lost_from_its_outcome_number():
    bandit = cell("bandit:", schedule=((1, (1.0, 0.0)),))
    assert play(bandit, Draw(0, 0, 10), ["red", "blue"], "red") == ("won", 1.0)
    assert play(bandit, Draw(0, 0, 10), ["red", "blue"], "blue") == ("lost", 0.0)


class Recorder:
    def __init__(self) -> None:
        self.added: list[tuple[str, str, float]] = []

    def add(self, key: str, move: str, outcome: float) -> None:
        self.added.append((key, move, outcome))


def test_replay_feeds_a_draw_as_a_draw_not_a_loss():
    reference = Recorder()
    player = cast(TextRLPlayer, SimpleNamespace(reference=reference, critic=None))
    replay(player, "k", [("a", "won"), ("b", "drawn"), ("c", "lost"), ("d", None)], None)
    assert reference.added == [("k", "a", 1.0), ("k", "b", 0.0), ("k", "c", -1.0)]


def test_references_try_each_move_once_then_play_the_best_on_deterministic_values():
    for policy in ("ucb1", "epsilon"):
        for replicate in range(5):
            pressed = simulate(cell(), policy, None, replicate, 40, 5)
            assert sorted(pressed[:5]) == [0, 1, 2, 3, 4]
            if policy == "epsilon":
                # greedy after each move was tried once: the winning move (0), but for the 10% random presses
                assert pressed[5:].count(0) >= 0.7 * 35


def test_floor_regret_is_the_expected_regret_of_each_once_in_random_order_then_the_best():
    for values in ([1.0, 0.5, 0.0, 0.0, 0.0], [1.0, 1.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5]):
        best = max(values)
        orders = list(itertools.permutations(range(len(values))))
        # the moves tried before the first best one cost their gap
        total = sum(sum(best - values[i] for i in order[: next(n for n, i in enumerate(order) if values[i] == best)]) for order in orders)
        assert abs(floor_regret(values) - total / len(orders)) < 1e-12


def test_the_pattern_floor_stops_at_the_first_win_and_tries_every_move_without_one():
    assert pattern_floor([1.0, 0.5, 0.0, 0.0, 0.0]) == floor_regret([1.0, 0.5, 0.0, 0.0, 0.0]) == 1.75
    # no win: every move is tried to know that none wins
    assert pattern_floor([0.5, 0.5, 0.0]) == 0.5 and pattern_floor([0.5, 0.0, 0.0]) == 1.0
