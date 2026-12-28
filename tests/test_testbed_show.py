"""testbed show: one line per chain and the chosen presses in full, read from saved samples (synthetic records)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from plybench.common.store import FileStore, use_store

from plyagents.testbed import records
from plyagents.testbed.cli import main

CELL = "W1D_s_M0_S1"


def test_show_prints_the_chains_and_the_chosen_presses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.chdir(tmp_path)
    use_store(FileStore())
    try:
        pressed = {0: [("<C3>", "lost"), ("<C5>", "drawn"), ("<C5>", "drawn")], 1: [("<C3>", "lost"), ("<C4>", "won"), (None, None)]}
        for replicate, presses in pressed.items():
            for sample, (action, outcome) in enumerate(presses):
                # as testbed sample saves a game cell: the step data under "step", the results of a counts level in the prompt
                step = {"reasoning_trace": f"think r{replicate} g{sample + 1}", "full_output": f"answer {action}", "prompt_message": f"Board\nResults: game {sample}\nMove?"}
                record = {"cell": CELL, "replicate": replicate, "game": sample + 1, "action": action, "outcome": outcome, "info": None, "step": step}
                records.put(Path("analysis/run"), record, CELL, f"replicate_{replicate}", f"sample_{sample}.json")
        argv = ["plyagents-testbed", "show", "--results", "analysis/run", "--cells", CELL, "--replicates", "1", "--games", "2-3", "--out", "analysis/show.txt"]
        monkeypatch.setattr(sys, "argv", argv)
        main()
        out = capsys.readouterr().out
        assert f"== {CELL}: 2 chains" in out
        assert "   r0 (W 0, D 2, L 1, F 0): C3:L C5:D C5:D" in out and "   r1 (W 1, D 0, L 1, F 1): C3:L C4:W -:F" in out
        # only replicate 1, games 2 and 3, in full
        assert "think r1 g2" in out and "think r1 g3" in out and "think r1 g1" not in out and "think r0" not in out
        assert "[information line]\nResults: game 1\n[reasoning]\nthink r1 g2\n[answer]\nanswer <C4>" in out
        assert (tmp_path / "analysis/show.txt").read_text() == out
    finally:
        use_store(None)
