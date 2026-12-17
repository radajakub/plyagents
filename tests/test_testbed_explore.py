"""testbed build explore: the states of the prior pass of expl-5 on tic-tac-toe, against the counts of plybench's census and the solver."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from plybench.analysis.position_sampler import has_immediate_win, sample_positions
from plybench.analysis.positions import census_row, mirror_symmetry
from plybench.cli.shared import build_op
from plybench.core.minimax import solve_position
from plybench.games.builtins import register_builtin_games
from plybench.registry import Registry

from plyagents.testbed.cells import read_cells
from plyagents.testbed.explore import ACTOR, LEVEL, build, explore_states, positions_file, prior_config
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


# --- Connect Four: the states come from a file of solved positions ---

# paths of random Connect Four games that stop with 12 empty cells (a solve takes well under a second)
PATHS_12 = [
    "130543441104004105311366334222",
    "214313334144315113554450266065",
    "362135211652023326613636524455",
    "036300551235155133602212263624",
    "435334351335110454454050010011",
    "313331153454465135464462550200",
    "212422553353364631551520310244",
    "034311146443316356003660004552",
    "325223362022065660033553550016",
    "322236633322634444211644616111",
    "304256254224553335600444502030",
    "232255031335112145523444100002",
    "232253325225334611160051153041",
    "343533554550344166641453160122",
    "033454003124415112003335222520",
    "335264434330242522055535420400",
    "136346343133444114666060011000",
    "355301610110335005225133216220",
]


def position_rows() -> list[dict[str, Any]]:
    rows = []
    for seed, digits in enumerate(PATHS_12):
        path = [int(digit) for digit in digits]
        state = connect_four.new_initial_state()
        for action in path:
            state.apply_action(action)
        avq = solve_position(state)
        census = census_row(state, path, avq, mirror_symmetry)
        values = {str(action): avq.Q(action) for action in state.legal_actions()}
        rows.append(
            {
                "source": "test",
                "seed": seed,
                "swapped": False,
                "moves_left": 12,
                "census": asdict(census),
                "values": values,
                "immediate_win": has_immediate_win(state),
                "seconds": 0.0,
            }
        )
    return rows


connect_four = registry.build_engine(registry.game_config("connect_four:")).game.game


def c4_states(per_pattern: int | None = None, seed: int = 0, immediate: int | None = 0) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    return explore_states(registry, "connect_four", True, seed, immediate, position_rows(), per_pattern)


def test_connect_four_states_are_the_decision_positions_with_the_files_values():
    rows = position_rows()
    decisions = [row for row in rows if row["census"]["decision"]]
    assert decisions, "the fixture has no non-trivial position"
    chosen, counts = c4_states(immediate=None)
    assert len(chosen) == len(decisions) == counts["decision_classes"]
    for name, spec in chosen.items():
        tags = spec["tags"]
        assert spec["game"].startswith("state_bandit:game=connect_four,path=") and name.startswith(tags["pattern"])
        values = list(tags["values"].values())
        # the state bandit's own solve of the position gives the values of the file
        assert [(value + 1) / 2 for value in values] == list(state_values(spec["game"])), name
        assert tags["legal"] == len(values) and tags["boards"] == 1 and min(values) < max(values)


def test_connect_four_per_pattern_caps_the_classes_without_an_immediate_win_and_a_seed_fixes_them():
    everything, counts = c4_states()
    assert counts["control_taken"] == 0
    capped, capped_counts = c4_states(per_pattern=1)
    assert len(capped) <= len(everything) and Counter(spec["tags"]["pattern"] for spec in capped.values()) <= Counter({pattern: 1 for pattern in counts["by_pattern"]})
    assert capped_counts["without_immediate_win"] == counts["without_immediate_win"] and capped_counts["without_immediate_win_taken"] == len(capped)
    assert c4_states(per_pattern=1) == (capped, capped_counts)


def test_connect_four_config_is_read_by_the_testbed():
    config = prior_config(registry, "connect_four", True, 0, 12, 5, ACTOR, position_rows())
    assert config["explore"]["positions"] == len(PATHS_12) and config["explore"]["sources"] == ["test"]
    cells = read_cells(config)
    assert len(cells) == len(config["states"]) and all(cell.plays and cell.state_bandit for cell in cells)


def arguments(path: Path, game: str = "connect_four") -> argparse.Namespace:
    # the sampler's options for a tiny run: random play, positions with 8 empty cells
    return argparse.Namespace(game=game, positions=path, source="random: vs random:", games=6, moves_left=[8], sample_seed=0, max_seconds=10.0)


def test_a_missing_positions_file_is_made_by_the_sampler_and_an_existing_one_is_kept(tmp_path: Path):
    path = tmp_path / "nested" / "positions.jsonl"
    made = positions_file(arguments(path))
    assert path.exists() and len(made) == len(path.read_text().splitlines()) and all(row["moves_left"] == 8 and row["census"]["decision"] for row in made)
    # a second call with other options reads the file and does not change it
    before = path.read_text()
    again = arguments(path)
    again.games = 1
    assert positions_file(again) == made and path.read_text() == before


def test_a_game_that_is_not_solvable_needs_the_positions_option():
    with pytest.raises(SystemExit, match="--positions"):
        build(argparse.Namespace(game="connect_four", positions=None, out=Path("unused")))


def test_the_sampler_in_chunks_gives_the_games_of_one_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("plyagents.testbed.explore.CHUNK", 2)
    made = positions_file(arguments(tmp_path / "chunks.jsonl"))
    whole = sample_positions(build_op().registry, "connect_four:", "random: vs random:", 6, [8], 0, 10.0)
    assert made == [json.loads(json.dumps(asdict(position))) for position in whole.kept]


def test_the_observation_goes_into_the_level_and_the_meta():
    default = prior_config(registry, "connect_four", True, 0, 0, 1, ACTOR, position_rows())
    state = prior_config(registry, "connect_four", True, 0, 0, 1, ACTOR, position_rows(), observation="state")
    assert default["levels"] == {LEVEL: ",frame=online"} and default["explore"]["observation"] == "actions"
    assert state["levels"] == {LEVEL: ",frame=online,observation=state"} and state["explore"]["observation"] == "state"
    assert default["states"] == state["states"]
