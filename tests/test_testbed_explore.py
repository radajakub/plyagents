"""testbed build explore: the states of the prior pass of expl-5 on tic-tac-toe, against the counts of plybench's census and the solver."""

from __future__ import annotations

from collections import Counter
from typing import Any

from plybench.games.builtins import register_builtin_games
from plybench.registry import Registry

from plyagents.testbed.cells import read_cells
from plyagents.testbed.explore import ACTOR, LEVEL, explore_states, prior_config
from plyagents.testbed.history import chances, state_values

registry = Registry()
register_builtin_games(registry)


def states(immediate: int | None = 12, seed: int = 0) -> dict[str, dict[str, Any]]:
    return explore_states(registry, "tic_tac_toe", True, seed, immediate)[0]


def test_the_classes_and_the_ones_without_an_immediate_win_are_the_counted_ones():
    everything, counts = explore_states(registry, "tic_tac_toe", True, 0, None)
    assert len(everything) == counts["decision_classes"] == 431
    assert counts["by_pattern"] == {"D": 111, "W1": 173, "W1D": 36, "WM": 111}
    assert counts["decision_boards"] == 3191
    assert counts["without_immediate_win"] == 179
    assert counts["without_immediate_win_by_pattern"] == {"D": 111, "W1": 34, "W1D": 17, "WM": 17}
    assert Counter(spec["tags"]["pattern"] for spec in everything.values()) == counts["by_pattern"]


def test_the_default_asks_the_hard_classes_and_twelve_easy_ones_and_a_seed_fixes_them():
    chosen = states()
    assert len(chosen) == 179 + 12
    assert sum(spec["tags"]["immediate_win"] for spec in chosen.values()) == 12
    assert states() == chosen
    assert set(states(seed=1)) != set(chosen)


def test_tags_agree_with_the_solved_values_in_the_legal_order():
    for name, spec in states(None).items():
        tags = spec["tags"]
        assert spec["actions"] == [] and spec["game"].startswith("state_bandit:game=tic_tac_toe,path=")
        values = list(tags["values"].values())
        # the testbed's own values of the state, (Q + 1) / 2 per legal move in listed order
        assert [(value + 1) / 2 for value in values] == list(state_values(spec["game"])), name
        assert tags["legal"] == len(values) and set(tags["best"]) == {move for move, value in tags["values"].items() if value == max(values)}
        assert tags["has_loss"] == (min(values) < 0) and tags["single_best"] == (len(tags["best"]) == 1)
        assert all(value in (-1.0, 0.0, 1.0) and str(value) != "-0.0" for value in values)
        # a decision state: some move is not best
        assert min(values) < max(values)
        assert tags["immediate_win"] <= (max(values) == 1.0)


def test_the_config_is_read_by_the_testbed_as_cells_that_play_with_one_level():
    config = prior_config(registry, "tic_tac_toe", True, 0, 12, 20, ACTOR)
    assert config["samples"] == 20 and config["levels"] == {LEVEL: ",frame=online"} and "replay" not in config
    cells = read_cells(config)
    assert len(cells) == 191 and all(cell.plays and cell.level == LEVEL and cell.memory == "M0" and cell.actions == () for cell in cells)
    for cell in cells:
        assert len(chances(cell, 1)) == config["states"][cell.state]["tags"]["legal"]
