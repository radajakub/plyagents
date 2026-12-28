"""testbed analyse bandit on state bandits: the classes of expl-5, paired by chain, and the verdict of its pass criterion. The runs are synthetic."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from plybench.common.store import FileStore, use_store

from plyagents.testbed import records
from plyagents.testbed.bandit import recovery_measures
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


def write_run(tmp_path: Path, bad: frozenset[tuple[str, int, int]] = frozenset()) -> list[str]:
    # bad: (level, replicate, sample) presses written as lost (a noisy result)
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
                    "outcome": "lost" if (cell.level, replicate, sample) in bad else outcome.get(action, "lost"),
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


def test_recovery_and_lock_in_read_the_bad_results_of_the_best_move():
    expected, solved = [0.9, 0.5, 0.1], [1.0, 0.5, 0.0]
    # a bad result on the best move at press 2, played again at press 4: recovered; no bad result: not counted
    assert recovery_measures([0, 0, 1, 0] + [0] * 10, [1.0, 0.0, 0.5, 1.0] + [1.0] * 10, expected, solved) == {"recovered": True, "locked": False, "late_first_tries": 1}
    assert recovery_measures([0] * 12, [1.0] * 12, expected, solved) == {"recovered": None, "locked": False, "late_first_tries": 0}
    # after the bad result the chain stays on the draw: not recovered, and locked on a worse move
    assert recovery_measures([0, 0] + [1] * 12, [1.0, 0.5] + [0.5] * 12, expected, solved) == {"recovered": False, "locked": True, "late_first_tries": 1}
    # after the best move (press 2), moves 1 and 2 are tried for the first time; a repeat of move 1 is not a first try
    assert recovery_measures([0, 0, 1, 1, 2, 0], [1.0] * 6, expected, solved)["late_first_tries"] == 2
    # a worse move's bad result does not count
    assert recovery_measures([1, 0] + [0] * 10, [0.0, 1.0] + [1.0] * 10, expected, solved)["recovered"] is None


def test_with_noise_and_no_bad_result_criterion_2_cannot_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.chdir(tmp_path)
    use_store(FileStore())
    try:
        argv = write_run(tmp_path)
        config = json.loads((tmp_path / "config.json").read_text())
        (tmp_path / "config.json").write_text(json.dumps(config | {"noise": {"random": 0.2}}))
        # the synthetic outcomes are those written, not drawn: S1E wins at every press after its sweep, so no bad result on the best move
        monkeypatch.setattr(sys, "argv", [*argv, "--criterion-levels", "S1"])
        main()
        out = capsys.readouterr().out
        assert "recovery (best move again within 5 presses of its first bad result): 0 of 0 chains" in out
        # no actor chain had a bad result, so no chain is paired and 2' cannot hold
        assert "2'. S1 recovery not shown worse than eps-greedy's (interval includes 0 or lies above; expl-6), 0 chains: -: no" in out and "fail" in out
    finally:
        use_store(None)


def test_with_noise_and_bad_results_criterion_2_is_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.chdir(tmp_path)
    use_store(FileStore())
    try:
        # S1's first press of the win (sample replicate + 1) is lost by noise; it keeps playing the win, so every chain recovers
        argv = write_run(tmp_path, frozenset(("S1", r, r + 1) for r in range(REPLICATES)))
        config = json.loads((tmp_path / "config.json").read_text())
        (tmp_path / "config.json").write_text(json.dumps(config | {"noise": {"random": 0.2}}))
        monkeypatch.setattr(sys, "argv", [*argv, "--criterion-levels", "S1"])
        main()
        out = capsys.readouterr().out
        assert "recovery (best move again within 5 presses of its first bad result): 6 of 6 chains; locked on a worse move: 0;" in out
        # every actor chain recovers, so the paired differences are at least 0 and 2' holds
        assert "eps-greedy recovery on the same results:" in out
        assert "2. S1 below S0" not in out
        assert "2'. S1 recovery not shown worse than eps-greedy's" in out and "excludes 0: no" not in out and ": yes" in out.split("2'. S1")[1].splitlines()[0]
    finally:
        use_store(None)
