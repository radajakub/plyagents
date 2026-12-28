"""testbed analyse bandit on state bandits: the classes of expl-5, paired by chain, and the verdict of its pass criterion. The runs are synthetic."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from plybench.common.store import FileStore, use_store

from plyagents.testbed import records
from plyagents.testbed.cells import Draw, read_cells, sample_parts
from plyagents.testbed.cli import main

# x on 0 and 1, o on 3 and 4, x to move: C3R1 wins (1.0), C3R2 draws (0.5), the rest lose (0.0)
STATE = "state_bandit:game=tic_tac_toe,path=0;3;1;4"
LEGAL = ["C3R1", "C3R2", "C1R3", "C2R3", "C3R3"]
SAMPLES, REPLICATES = 8, 3


def pressed(level: str, replicate: int) -> list[str]:
    # synthetic chains: S0 always draws (regret 4.0); S1 draws for replicate + 1 presses, then wins (0.5, 1.0, 1.5); S1E tries every move, then wins (3.5)
    if level == "S0":
        return ["C3R2"] * SAMPLES
    if level == "S1":
        return ["C3R2"] * (replicate + 1) + ["C3R1"] * (SAMPLES - replicate - 1)
    return ["C3R2", "C1R3", "C2R3", "C3R3"] + ["C3R1"] * (SAMPLES - 4)


def write_run(tmp_path: Path) -> list[str]:
    states = {name: {"game": STATE, "actions": [], "memories": {"M0": {"checkpoint": None, "levels": ["S0", "S1", "S1E"]}}, "tags": {"pattern": "W1"}} for name in ("a", "b")}
    levels = {level: {"options": ""} for level in ("S0", "S1", "S1E")}
    config = {"samples": SAMPLES, "replicates": REPLICATES, "replay": True, "baseline": "S1", "actor": "llm[model=x{options}]", "levels": levels, "states": states}
    (tmp_path / "config.json").write_text(json.dumps(config))
    outcome = {"C3R1": "won", "C3R2": "drawn"}
    for cell in read_cells(config):
        for replicate in range(REPLICATES):
            for sample, action in enumerate(pressed(cell.level, replicate)):
                record = {
                    "cell": cell.name,
                    "replicate": replicate,
                    "sample": sample,
                    "game": sample + 1,
                    "legal": LEGAL,
                    "action": action,
                    "outcome": outcome.get(action, "lost"),
                    "u": None,
                }
                records.put(Path("analysis/run"), record, *sample_parts(cell, Draw(replicate, sample, SAMPLES, REPLICATES)))
    return ["plyagents-testbed", "analyse", "bandit", "--config", "config.json", "--results", "analysis/run", "--criterion-classes", "W1"]


def test_the_classes_pair_the_chains_and_give_the_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.chdir(tmp_path)
    use_store(FileStore())
    try:
        monkeypatch.setattr(sys, "argv", [*write_run(tmp_path), "--out", "analysis/run.txt", "--job-report", "report.json"])
        main()
        out = capsys.readouterr().out
        classes = out[out.index("== By class") :]
        # the floor of a class with a win: stop at the first win, (0.5 + 3 x 1.0) / 2
        assert "W1: 2 states; floor (per pattern) 1.75" in classes
        assert "S0 (6 chains): regret 4.00" in classes and "S1E (6 chains): regret 3.50" in classes and "S1 (6 chains): regret 1.00 [" in classes
        # S1 minus S0 per chain: -3.5, -3.0, -2.5 in each state
        s1 = classes[classes.index("   S1 (6 chains)") : classes.index("   S1E (6 chains)")]
        assert "minus S0: -3.00 [" in s1 and "excludes 0" in s1.split("minus S0: ")[1].splitlines()[0]
        assert "every move tried by press 20 in 0.00" in s1 and "S1E (6 chains): regret 3.50 [3.50, 3.50]; every move tried by press 20 in 1.00" in classes
        verdict = out[out.index("== Pass criterion") :]
        assert "2. S1 below S0 (interval below 0) in every class: yes (1 of 1 classes)" in verdict and "   PASS" in verdict
        assert (tmp_path / "analysis/run.txt").read_text() == out and json.loads((tmp_path / "report.json").read_text())["finished"]
    finally:
        use_store(None)


def test_the_verdict_fails_when_the_results_do_not_lower_the_regret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.chdir(tmp_path)
    use_store(FileStore())
    try:
        # the level without results set to S1E: S1 is still below it, but S1E is not below S1, so criterion 2 read against S1 fails
        monkeypatch.setattr(sys, "argv", [*write_run(tmp_path), "--prior-level", "S1", "--criterion-levels", "S1E,S1"])
        main()
        verdict = capsys.readouterr().out.split("== Pass criterion")[1]
        assert "2. S1E below S1 (interval below 0) in every class: no (0 of 1 classes)" in verdict and "   fail" in verdict
    finally:
        use_store(None)


def test_analyse_bandit_plans_as_a_scripts_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.chdir(tmp_path)
    use_store(FileStore())
    try:
        (tmp_path / "config.json").write_text("{}")
        monkeypatch.setattr(
            sys, "argv", ["plyagents-testbed", "analyse", "bandit", "--config", "config.json", "--results", "analysis/run", "--out", "analysis/run.txt", "--check", "--json"]
        )
        with pytest.raises(SystemExit) as stop:
            main()
        plan = json.loads(capsys.readouterr().out)
        assert stop.value.code == 1 and plan["problems"] == ["no samples in analysis/run"] and plan["models"] == [] and plan["outputs"] == ["analysis/run.txt"]
    finally:
        use_store(None)
