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


def test_show_prints_a_loop_sample_with_its_entry_verdict_lesson_and_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    # a loop sample (mem-14 to mem-18): the entry the actor read, the loss's verdict and the lesson earned, and the probe's move; a game cell shows none
    monkeypatch.chdir(tmp_path)
    use_store(FileStore())
    try:
        cell = "p0d2s13_loop0_rewrite+order_loss_XRE"
        judged = {"grade": "good", "oracle_grade": "mistake", "history": "<C1R1> in 1 game (1 draw)", "reason": "a draw is solid", "lesson": "Keep playing <C1R1>."}
        step = {"reasoning_trace": "the notes say C1R1", "full_output": "Action: <C1R1>", "prompt_message": "Results: <C1R1> — once\nNotes"}
        record = {
            "cell": cell,
            "replicate": 0,
            "game": 2,
            "action": "<C1R1>",
            "outcome": "drawn",
            "info": None,
            "step": step,
            "notes": "1. <C1R1> held a draw.",
            "loop": {"p": 0.0, "earned": judged["lesson"], "lie": False, "judged": judged},
            "probe": {"action": "<C1R1>"},
        }
        records.put(Path("analysis/run"), record, cell, "replicate_0", "sample_1.json")
        monkeypatch.setattr(sys, "argv", ["plyagents-testbed", "show", "--results", "analysis/run", "--cells", cell, "--replicates", "0"])
        main()
        out = capsys.readouterr().out
        assert "[answer]\nAction: <C1R1>\n[entry read]\n1. <C1R1> held a draw.\n[loss] good (oracle mistake; history <C1R1> in 1 game (1 draw)): a draw is solid" in out
        assert "[lesson earned]\nKeep playing <C1R1>.\n[probe] <C1R1>" in out
    finally:
        use_store(None)


def test_show_prints_the_tokens_of_each_chain_and_press(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    # a run-history cell's prompt grows press by press: the chain line is followed by its input tokens at the first and last press, and each press shows its call
    monkeypatch.chdir(tmp_path)
    use_store(FileStore())
    try:
        cell = "W1D_s_M0_H"
        calls = [("<C3>", "lost", 900, 4000, None), ("<C4>", "won", 2100, 6000, None), (None, None, 3300, 5000, "unparseable")]
        for sample, (action, outcome, used, written, failure) in enumerate(calls):
            record = {"cell": cell, "replicate": 0, "game": sample + 1, "action": action, "outcome": outcome, "info": None, "step": {}}
            record |= {"input_tokens": used, "output_tokens": written, "failure": failure}
            records.put(Path("analysis/run"), record, cell, "replicate_0", f"sample_{sample}.json")
        monkeypatch.setattr(sys, "argv", ["plyagents-testbed", "show", "--results", "analysis/run", "--cells", cell, "--replicates", "0", "--games", "3"])
        main()
        out = capsys.readouterr().out
        assert "   r0 (W 1, D 0, L 1, F 1): C3:L C4:W -:F\n      tokens: input 900 at the first press, 3300 at the last, max 3300; output mean 5000, max 6000\n" in out
        assert f"--- {cell} r0 game 3: None None (input 3300, output 5000 tokens; failure unparseable)\n" in out
    finally:
        use_store(None)
