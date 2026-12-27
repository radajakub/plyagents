from __future__ import annotations

import asyncio
from collections import Counter
from typing import Any, cast

import numpy as np
import pytest
from plybench.cli.shared import build_op
from plyllm import LLM

from plyagents.testbed.cells import Draw, Loop, read_cells
from plyagents.testbed.memory import chosen, loops
from plyagents.testbed.sampling import _EchoLLM, sample_once
from plyagents.textrl.register import register_players

# the loop's forced exploration (mem-16): code plays a move in place of the actor, which is still asked and whose choice is kept
LEGAL = ["<a>", "<b>", "<c>", "<d>", "<e>"]
# an agreement state of mem-15's gate (tic-tac-toe, 5 legal moves), its oracle lessons as the loop builder writes them
LESSONS = {
    "<C1R1>": "<C1R1> is a best move here: with best play it wins.",
    "<C1R2>": "<C1R2> was a dubious move here: with best play it draws. Better: <C1R1>, <C2R2>, <C1R3>.",
    "<C1R3>": "<C1R3> is a best move here: with best play it wins.",
    "<C2R2>": "<C2R2> is a best move here: with best play it wins.",
    "<C3R3>": "<C3R3> was a dubious move here: with best play it draws. Better: <C1R1>, <C2R2>, <C1R3>.",
}


def test_etc_plays_every_legal_move_once_then_leaves_the_actor() -> None:
    loop = Loop(0.0, (), (), explore="etc")
    for replicate in range(3):
        forced = [loop.forced(Draw(replicate, k, 16), "s", LEGAL) for k in range(16)]
        assert sorted(cast(list[str], forced[:5])) == LEGAL and forced[5:] == [None] * 11
    # seeded by the state and the chain: the same in a rerun, apart between chains and states
    orders = {tuple(Loop(0.0, (), (), explore="etc").forced(Draw(r, k, 16), state, LEGAL) for k in range(5)) for r in range(4) for state in ("s", "t")}
    assert len(orders) > 1
    assert [loop.forced(Draw(1, k, 16), "s", LEGAL) for k in range(5)] == [loop.forced(Draw(1, k, 16), "s", LEGAL) for k in range(5)]


def test_epsilon_forces_about_e_of_the_rounds_with_moves_drawn_uniformly() -> None:
    loop = Loop(0.0, (), (), explore="epsilon[e=0.3]")
    forced = [loop.forced(Draw(r, k, 16), "s", LEGAL) for r in range(200) for k in range(16)]
    played = [move for move in forced if move is not None]
    assert 0.27 < len(played) / len(forced) < 0.33
    assert set(Counter(played)) == set(LEGAL) and min(Counter(played).values()) > 0.15 * len(played)
    assert all(Loop(0.0, (), (), explore="epsilon[e=0]").forced(Draw(0, k, 16), "s", LEGAL) is None for k in range(16))
    assert Loop(0.0, (), ()).forced(Draw(0, 0, 16), "s", LEGAL) is None


@pytest.mark.parametrize("explore", ["eps", "epsilon[e=1.5]", "epsilon[0.3]", "ETC"])
def test_an_unknown_exploration_is_refused(explore: str) -> None:
    with pytest.raises(ValueError, match="unknown loop exploration"):
        Loop(0.0, (), (), explore=explore)


def test_a_forced_move_is_played_and_the_actors_choice_kept() -> None:
    # the echo actor plays the first legal move; ETC's round with another move shows the forced one played, its lesson earned, the step's action its own
    config = {
        "samples": 16,
        "baseline": "E",
        "actor": "llm[model=gemini:gemini-3.5-flash-lite[thinking_enabled=True]{options}]",
        "levels": {"E": ",frame=eval"},
        "replicates": 2,
        "states": {
            "s": {
                "game": "tic_tac_toe:",
                "actions": [1, 5, 2, 7],
                "memories": {"loop0": {"loop": {"p": 0.0, "lessons": LESSONS, "lies": {move: [] for move in LESSONS}, "explore": "etc"}, "levels": ["E"]}},
            }
        },
    }
    (cell,) = read_cells(config)
    op = build_op(concurrency=1)
    echo = _EchoLLM()
    register_players(op.registry, cast(LLM, echo))
    for k in range(5):
        saved = asyncio.run(sample_once(op, cell, Draw(0, k, 16), [], None))
        assert saved["forced"] is True and saved["actor_action"] == saved["legal"][0]
        assert saved["action"] == saved["step"]["action"] == cell.loop.forced(Draw(0, k, 16), "s", saved["legal"])  # type: ignore[union-attr]
        assert saved["loop"]["earned"] == LESSONS[saved["action"]]
    # after the first five rounds the actor plays, and the record has no exploration fields (as before mem-16)
    saved = asyncio.run(sample_once(op, cell, Draw(0, 5, 16), [], None))
    assert "forced" not in saved and "actor_action" not in saved and saved["action"] == saved["legal"][0]


def record(replicate: int, sample: int, action: str, actor: str | None = None) -> dict[str, Any]:
    forced = {"forced": True, "actor_action": actor} if actor is not None else {}
    return forced | {"replicate": replicate, "sample": sample, "action": action, "loop": {"p": 0.0, "earned": None, "lie": False}}


def test_the_analysis_counts_the_actors_choice_not_the_forced_move(capsys: pytest.CaptureFixture[str]) -> None:
    # round 1 forced the best move <a> in both chains while the actor chose <b>; round 2 the actor plays <a> in one chain
    records = {("s", "loop0"): [record(0, 0, "<a>", "<b>"), record(1, 0, "<a>", "<b>"), record(0, 1, "<a>"), record(1, 1, "<b>")]}
    loops(["s"], records, {"s": {"<a>"}}, np.random.default_rng(0))
    out = capsys.readouterr().out
    assert "best per round 1: 0.00" in out and "2: 0.50" in out
    assert "forced rounds 0.50" in out and "chains that played a best move 1.00" in out and "unlocked (the actor's best in the last round at least 0.5) 1 of 1: s 0.50" in out
    assert chosen(record(0, 0, "<a>", "<b>")) == "<b>" and chosen(record(0, 1, "<a>")) == "<a>"
