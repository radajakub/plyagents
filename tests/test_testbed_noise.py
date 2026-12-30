"""testbed build noise: expl-6's configs from a state-bandit config (synthetic, on a tic-tac-toe state)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from plyagents.testbed.cells import read_cells
from plyagents.testbed.cli import main
from plyagents.testbed.history import chances, noisy_result, playout, playout_seed
from plyagents.testbed.noise import playout_tables

STATE = "state_bandit:game=tic_tac_toe,path=0;3;1;4"


def parent(tmp_path: Path) -> Path:
    spec = {"game": STATE, "actions": [], "memories": {"M0": {"checkpoint": None, "levels": ["S0", "S1", "S1E"]}}, "tags": {"pattern": "W1D"}}
    levels = {level: {"options": ""} for level in ("S0", "S1", "S1E")}
    config = {"samples": 4, "replicates": 2, "baseline": "S1", "actor": "llm[model=x{options}]", "levels": levels, "states": {"s": spec}, "explore": {"pass": "main"}}
    path = tmp_path / "main.json"
    path.write_text(json.dumps(config))
    return path


def test_the_playout_config_keeps_the_states_and_stores_each_press_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    out = tmp_path / "noisy.json"
    monkeypatch.setattr(sys, "argv", ["plyagents-testbed", "build", "noise", "--config", str(parent(tmp_path)), "--playout", "0.5", "--playouts", "50", "--config-out", str(out)])
    main()
    config = json.loads(out.read_text())
    assert list(config["levels"]) == ["S1", "S1E"] and config["states"]["s"]["memories"]["M0"]["levels"] == ["S1", "S1E"]
    assert config["noise"] == {"playout": 0.5, "playouts": 50} and config["explore"]["pass"] == "noisy"
    assert "commit" in str(config["explore"]["built"]) and config["explore"]["built"]["packages"]["plyagents"]
    tables = config["states"]["s"]["playout"]
    # 2 replicates x 4 samples = seed indexes 0 to 7, each with the result of every move, the same as a play-out at that seed
    assert len(tables["results"]) == 8 and all(len(row) == 5 for row in tables["results"])
    assert tables["results"][3] == [playout(STATE, move, 0.5, playout_seed(3, move)) for move in range(5)]
    cell = read_cells(config)[0]
    assert chances(cell, 1) == tables["values"] and [noisy_result(cell, 6, move) for move in range(5)] == tables["results"][6]


def test_the_random_config_needs_no_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out = tmp_path / "noisy.json"
    monkeypatch.setattr(sys, "argv", ["plyagents-testbed", "build", "noise", "--config", str(parent(tmp_path)), "--random", "0.2", "--config-out", str(out)])
    main()
    config = json.loads(out.read_text())
    assert config["noise"] == {"random": 0.2} and "playout" not in config["states"]["s"]
    assert chances(read_cells(config)[0], 1) == [0.9, 0.5, 0.1, 0.1, 0.1]


def test_the_eps_rule_picks_the_largest_eps_that_keeps_the_best_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    # the immediate win wins whatever follows, so every eps keeps it
    monkeypatch.setattr(
        sys, "argv", ["plyagents-testbed", "build", "noise", "--config", str(parent(tmp_path)), "--choose-eps", "0.05", "0.2", "--rule-playouts", "50", "--rule-min", "1"]
    )
    main()
    assert "chosen eps: 0.2" in capsys.readouterr().out


def test_the_build_plans_as_a_scripts_job_with_the_config_as_an_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    out, text = tmp_path / "analysis" / "noisy.json", tmp_path / "analysis" / "noisy_build.txt"
    argv = ["plyagents-testbed", "build", "noise", "--config", str(parent(tmp_path)), "--playout", "0.5", "--playouts", "20", "--config-out", str(out), "--out", str(text)]
    monkeypatch.setattr(sys, "argv", [*argv, "--check", "--json"])
    with pytest.raises(SystemExit) as end:
        main()
    plan = json.loads(capsys.readouterr().out)
    assert end.value.code == 0 and plan["models"] == [] and plan["outputs"] == [str(text), str(out)]
    # the job itself: the config written, the printed values kept in --out and shown at once
    monkeypatch.setattr(sys, "argv", argv)
    main()
    shown = capsys.readouterr().out
    assert json.loads(out.read_text())["noise"] == {"playout": 0.5, "playouts": 20} and "s: expected" in shown and text.read_text() == shown


def test_states_built_in_parallel_are_the_same_as_built_one_by_one():
    # every play-out is seeded by the state, the move and the seed index, so the processes and their order change nothing
    games = {"a": STATE, "b": "state_bandit:game=tic_tac_toe,path=4", "c": "state_bandit:game=tic_tac_toe,path=0;4"}
    assert playout_tables(games, 0.3, 30, list(range(6)), workers=3) == playout_tables(games, 0.3, 30, list(range(6)), workers=1)
    assert list(playout_tables(games, 0.3, 5, [0], workers=2)) == ["a", "b", "c"]
