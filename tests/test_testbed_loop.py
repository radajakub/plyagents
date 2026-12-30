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


# mem-17: the actor's own exploration in the loop: the results line with the rounds' outcomes, a loop with no entry, and the probe of the entry alone
ACTOR = "llm[model=gemini:gemini-3.5-flash-lite[thinking_enabled=True]{options}]"


def own_cell(entry: bool = True, probe: bool = True) -> Any:
    setup: dict[str, Any] = {"p": 0.0, "lessons": LESSONS, "lies": {move: [] for move in LESSONS}}
    setup |= ({"probe": "textrl:actor=" + ACTOR.replace("{options}", ",frame=eval")} if probe else {}) | ({} if entry else {"entry": False})
    config = {
        "samples": 16,
        "baseline": "XRE",
        "actor": ACTOR,
        "levels": {"XRE": ",frame=online,counts=results,explore=generic"},
        "replay": True,
        "states": {"s": {"game": "tic_tac_toe:", "actions": [1, 5, 2, 7], "memories": {"loop0": {"loop": setup, "levels": ["XRE"]}}}},
    }
    (cell,) = read_cells(config)
    return cell


def echo_op() -> tuple[Any, _EchoLLM]:
    op = build_op(concurrency=1)
    echo = _EchoLLM()
    register_players(op.registry, cast(LLM, echo))
    return op, echo


def test_the_results_line_shows_the_rounds_outcomes_and_the_probe_sees_the_entry_alone() -> None:
    op, echo = echo_op()
    saved = asyncio.run(sample_once(op, own_cell(), Draw(0, 1, 16), [("<C1R2>", "drawn")], "NOTES: <C1R2> drew."))
    training, probe = echo.prompts[-2:]
    # training: the results line (the earlier round with its outcome), the entry and the explore line; the round's own outcome is recorded
    assert "<C1R2> — once, 0 wins, 0 losses, 1 draw" in training and "NOTES: <C1R2> drew." in training and "Trying a move you are unsure about" in training
    assert saved["outcome"] == "won" and saved["action"] == "<C1R1>" and saved["loop"]["earned"] == LESSONS["<C1R1>"]
    # the probe: the same entry, no results line, no explore line; saved apart, the move played is the training call's
    assert "NOTES: <C1R2> drew." in probe and "Results:" not in probe and "Trying a move" not in probe
    assert saved["probe"]["action"] == "<C1R1>" and saved["probe"]["spec"].endswith(",frame=eval]")


def test_a_loop_with_no_entry_earns_nothing_and_asks_no_probe() -> None:
    op, echo = echo_op()
    saved = asyncio.run(sample_once(op, own_cell(entry=False), Draw(0, 0, 16), [], None))
    assert saved["loop"]["earned"] is None and "probe" not in saved and len(echo.prompts) == 1 and saved["outcome"] == "won"


def test_a_loop_without_replay_records_no_outcome_as_before() -> None:
    op, _ = echo_op()
    (cell,) = read_cells(
        {
            "samples": 16,
            "baseline": "E",
            "actor": ACTOR,
            "levels": {"E": ",frame=eval"},
            "states": {
                "s": {
                    "game": "tic_tac_toe:",
                    "actions": [1, 5, 2, 7],
                    "memories": {"loop0": {"loop": {"p": 0.0, "lessons": LESSONS, "lies": {m: [] for m in LESSONS}}, "levels": ["E"]}},
                }
            },
        }
    )
    saved = asyncio.run(sample_once(op, cell, Draw(0, 0, 16), [], None))
    assert saved["outcome"] is None and "probe" not in saved


def test_the_analysis_reads_the_probe_and_the_coverage(capsys: pytest.CaptureFixture[str]) -> None:
    # two chains of two rounds on 3 legal moves; the probe plays the best move <a> in round 2 of one chain only
    def probed(replicate: int, sample: int, action: str, probe: str) -> dict[str, Any]:
        return record(replicate, sample, action) | {"legal": ["<a>", "<b>", "<c>"], "probe": {"action": probe}}

    records = {("s", "loop0"): [probed(0, 0, "<b>", "<b>"), probed(1, 0, "<c>", "<b>"), probed(0, 1, "<a>", "<a>"), probed(1, 1, "<c>", "<b>")]}
    loops(["s"], records, {"s": {"<a>"}}, np.random.default_rng(0))
    out = capsys.readouterr().out
    assert "probe (the entry alone) best per round 1: 0.00" in out and "2: 0.50" in out and "unlocked 1 of 1: s 0.50" in out
    # chain 0 played <b>, <a> (2 of 3), chain 1 <c> twice (1 of 3): 0.50
    assert "coverage (legal moves played by the last round) 0.50" in out


def test_the_analysis_counts_the_lessons_written_without_a_comparison(capsys: pytest.CaptureFixture[str]) -> None:
    # mem-19: chain 0 plays <b> (lesson), <b> (no lesson), then <a> with <b> in its history (compared); chain 1 plays <b> (no lesson), then <c> twice
    # (compared): of the 3 judgements with no other move in the history, 1 has a lesson
    def judged(replicate: int, sample: int, action: str, lesson: str | None) -> dict[str, Any]:
        base = record(replicate, sample, action)
        return base | {"loop": base["loop"] | {"judged": {"grade": "good", "oracle_grade": "good", "lesson": lesson}}}

    records = {
        ("s", "loop0"): [judged(0, 0, "<b>", "Play <b>."), judged(0, 1, "<b>", None), judged(0, 2, "<a>", "Play <a>."), judged(1, 0, "<b>", None)]
        + [judged(1, 1, "<c>", "Play <c>."), judged(1, 2, "<c>", None)]
    }
    loops(["s"], records, {"s": {"<a>"}}, np.random.default_rng(0))
    assert "lessons without a comparison (no other move in the history) 0.33 [0.33, 0.33] (n 3)" in capsys.readouterr().out


def test_the_actor_model_option_reads_the_priors_actor_spec() -> None:
    # mem-22: --actor-model replaces the model of a prior actor spec llm[model=<model>{options}]; another form is refused by the build
    from plyagents.testbed.memory import ACTOR_SPEC

    assert ACTOR_SPEC.fullmatch("llm[model=gemini:gemini-3.5-flash-lite[thinking_enabled=True]{options}]") is not None
    assert ACTOR_SPEC.fullmatch("llm[model=vllm:qwen-3.8-27b-fp8[thinking_enabled=True,reasoning_effort=medium,max_tokens=32768]{options}]") is not None
    assert ACTOR_SPEC.fullmatch("textrl:actor=llm[model=x]") is None
