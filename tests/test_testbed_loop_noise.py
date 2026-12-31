from __future__ import annotations

import asyncio
import json
from typing import Any, cast

import pytest
from plybench.analysis.positions import engine_at
from plybench.cli.shared import build_op
from plybench.games.builtins import register_builtin_games
from plybench.registry import Registry
from plyllm import LLM

from plyagents.testbed.cells import Cell, Draw, Loop, Noise, read_cells
from plyagents.testbed.history import RESULTS, bandit_game, game_result, state_game, subtree
from plyagents.testbed.judge import judge_loop_move, loop_history, loss_prompt
from plyagents.testbed.noise import playout_tables
from plyagents.testbed.sampling import _EchoLLM, sample_once
from plyagents.textrl.register import register_players

# mem-23: the closed loop with play-out results: a round's result is one play-out of the move (expl-6's tables), shown to the actor and to the loss
ACTOR = "llm[model=gemini:gemini-3.5-flash-lite[thinking_enabled=True]{options}]"
ACTIONS = [1, 5, 2, 7]
# the oracle lessons of that state as the loop builder writes them (tic-tac-toe, 5 legal moves)
LESSONS = {
    "<C1R1>": "<C1R1> is a best move here: with best play it wins.",
    "<C1R2>": "<C1R2> was a dubious move here: with best play it draws. Better: <C1R1>, <C2R2>, <C1R3>.",
    "<C1R3>": "<C1R3> is a best move here: with best play it wins.",
    "<C2R2>": "<C2R2> is a best move here: with best play it wins.",
    "<C3R3>": "<C3R3> was a dubious move here: with best play it draws. Better: <C1R1>, <C2R2>, <C1R3>.",
}
FIRST, ROUNDS, CHAINS = 16000, 4, 2


def noisy_config(replay: bool = True) -> dict[str, Any]:
    game = state_game("tic_tac_toe:", ACTIONS)
    tables = playout_tables({"s": game}, 0.3, 50, list(range(FIRST, FIRST + ROUNDS * CHAINS)))["s"]
    level = ",frame=online,counts=results,explore=generic" if replay else ",frame=eval"
    return {
        "samples": ROUNDS,
        "first_seed": FIRST,
        "replicates": CHAINS,
        "baseline": "X",
        "actor": ACTOR,
        "levels": {"X": level},
        "noise": {"playout": 0.3, "playouts": 50},
        **({"replay": True} if replay else {}),
        "states": {
            "s": {
                "game": "tic_tac_toe:",
                "actions": ACTIONS,
                "playout": tables,
                "memories": {"loop0": {"loop": {"p": 0.0, "lessons": LESSONS, "lies": {m: [] for m in LESSONS}}, "levels": ["X"]}},
            }
        },
    }


def test_a_loop_state_is_the_state_bandit_of_its_path_with_the_same_legal_order() -> None:
    game = state_game("tic_tac_toe:", ACTIONS)
    assert game == "state_bandit:game=tic_tac_toe,path=1;5;2;7"
    assert bandit_game({"game": "tic_tac_toe:", "actions": ACTIONS}) == game and bandit_game({"game": game}) == game
    # the play-out's move index (the inner state's legal actions) and the loop engine's legal moves at the state are in the same order
    registry = Registry()
    register_builtin_games(registry)
    engine = engine_at(registry, "tic_tac_toe:", ACTIONS)
    assert [move.number for move in engine.game.get_legal_moves(engine.game.get_player())] == list(subtree(game)[0].legal_actions())
    with pytest.raises(ValueError, match="without parameters"):
        state_game("connect_four:rows=5", [0])


def test_a_table_with_a_first_seed_is_read_from_its_first_row() -> None:
    results = ((1.0, 0.0), (0.5, 0.5))
    assert game_result(Noise("playout", 0.2, results=results, first_seed=FIRST), "unused", FIRST + 1, 0) == 0.5
    # expl-6's tables have no first seed: the seed index is the row
    assert game_result(Noise("playout", 0.2, results=results), "unused", 1, 1) == 0.5
    tables = playout_tables({"s": state_game("tic_tac_toe:", ACTIONS)}, 0.3, 10, [FIRST, FIRST + 1])["s"]
    assert tables["first_seed"] == FIRST and "first_seed" not in playout_tables({"s": state_game("tic_tac_toe:", ACTIONS)}, 0.3, 10, [0, 1])["s"]
    (cell,) = read_cells(noisy_config())
    assert cell.noise is not None and cell.noise.first_seed == FIRST and cell.noise.results is not None and len(cell.noise.results) == ROUNDS * CHAINS


def echo_op() -> tuple[Any, _EchoLLM]:
    op = build_op(concurrency=1)
    echo = _EchoLLM()
    register_players(op.registry, cast(LLM, echo))
    return op, echo


@pytest.mark.parametrize("replay", [True, False])
def test_a_noisy_loop_records_the_tables_play_out_as_the_rounds_outcome(replay: bool) -> None:
    (cell,) = read_cells(noisy_config(replay))
    assert cell.noise is not None and cell.noise.results is not None
    op, _ = echo_op()
    legal = list(subtree(state_game("tic_tac_toe:", ACTIONS))[0].legal_actions())
    for replicate in range(CHAINS):
        for sample in range(ROUNDS):
            draw = Draw(replicate, sample, ROUNDS, CHAINS, FIRST)
            saved = asyncio.run(sample_once(op, cell, draw, [], None))
            # the echo actor plays the first legal move: <C1R1>, a best move that wins under best play; the outcome is the table's, not "won"
            number = saved["step"]["legal_numbers"][saved["step"]["legal"].index(saved["action"])]
            assert saved["outcome"] == RESULTS[cell.noise.results[draw.seed_index - FIRST][legal.index(number)]]


def test_the_results_line_shows_a_noisy_outcome() -> None:
    (cell,) = read_cells(noisy_config())
    op, echo = echo_op()
    asyncio.run(sample_once(op, cell, Draw(0, 1, ROUNDS, CHAINS, FIRST), [("<C1R1>", "lost")], None))
    assert "<C1R1> — once, 0 wins, 1 loss" in echo.prompts[-1]


# the loss reads the round's recorded outcome under noise, and the value under best play without it (as before)
LOSS = "llm[model=metacentrum:gpt-oss-120b,inputs=outcome+history]"
JUDGED = {
    "<a>": "<a> is a best move here: with best play it draws.",
    "<b>": "<b> was a mistake here: with best play it loses. Better: <a>.",
}


def judged_cell(noisy: bool) -> Cell:
    noise = Noise("playout", 0.2, results=((0.0, 0.0),)) if noisy else None
    return Cell("s", "loop0_loss", "E", "tictactoe:", (), "textrl", None, loop=Loop(0.0, tuple(JUDGED.items()), (), loss=LOSS), noise=noise)


def judged_sample(action: str, outcome: str | None) -> dict[str, Any]:
    step = {"key": "the board", "action": action, "player": 0, "os_state": "x..", "legal": list(JUDGED), "legal_numbers": [0, 1], "rules": "the rules"}
    return {"action": action, "outcome": outcome, "step": step, "loop": {"p": 0.0, "earned": None, "lie": False}}


def test_the_loss_history_counts_the_recorded_outcomes_under_noise() -> None:
    earlier = [judged_sample("<a>", "lost"), judged_sample("<b>", "won")]
    noisy = loop_history(earlier, JUDGED, noisy=True)
    assert noisy["<a>"].results == {"loss": 1} and noisy["<b>"].results == {"win": 1}
    # without noise: the value under best play, whatever was recorded
    plain = loop_history(earlier, JUDGED)
    assert plain["<a>"].results == {"draw": 1} and plain["<b>"].results == {"loss": 1}


def test_the_loss_is_shown_the_rounds_play_out_and_the_record_keeps_the_value_under_best_play(stub_calls) -> None:
    _, stub, _ = stub_calls([json.dumps({"grade": "good", "reason": "it won", "lesson": ""})] * 2)
    stub.available_providers = ()
    saved, earlier = judged_sample("<b>", "won"), [judged_sample("<a>", "lost")]
    judged = asyncio.run(judge_loop_move(cast(LLM, stub), judged_cell(True), Draw(0, 1, 16), saved, earlier))
    assert judged["outcome"] == 1.0 and judged["best_play"] == -1.0 and judged["oracle_grade"] == "mistake"
    assert judged["history"] == "<a> in 1 games (1 loss)"
    assert "Outcome for the agent: +1" in judged["calls"][0]["prompt_message"]
    # without noise the record has no best_play field and the outcome is the value under best play (as mem-14 to mem-22)
    plain = asyncio.run(judge_loop_move(cast(LLM, stub), judged_cell(False), Draw(0, 1, 16), saved, earlier))
    assert plain["outcome"] == -1.0 and "best_play" not in plain and plain["history"] == "<a> in 1 games (1 draw)"
    assert "Outcome for the agent: +1" in loss_prompt(cast(LLM, stub), judged_cell(True), saved, earlier)
