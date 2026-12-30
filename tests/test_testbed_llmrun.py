"""llmrun as a testbed player (tac expl-5): a level's "spec" plays the run-history baseline on a state bandit; each press is asked with every earlier press of its chain
as one conversation, rebuilt from the saved samples, under the TextRL frame it names."""

from __future__ import annotations

import asyncio
import copy
from typing import Any, cast

import pytest
from plybench.cli.shared import build_op
from plybench.common.enums import GameResults
from plyllm import LLM
from scripted import ScriptedLLM

from plyagents.llmrun.history import Game, Turn, ending
from plyagents.llmrun.register import register_players
from plyagents.testbed.cells import Draw, games_of, read_cells
from plyagents.testbed.sampling import sample_once
from plyagents.textrl.actors.prompt import FRAMES
from plyagents.textrl.enums import FrameLevel

GAME = "state_bandit:game=tic_tac_toe,path=4;0"
SPEC = "llmrun:model=vllm:qwen-3.8-27b-fp8,limit=30000,system=online,observation=state,trace=true"
CONFIG: dict[str, Any] = {
    "samples": 10,
    "replay": True,
    "baseline": "S0",
    "actor": "llm[model=gemini:gemini-3.5-flash-lite{options}]",
    "levels": {"S0": {"options": ",frame=online"}, "H": {"spec": SPEC}},
    "states": {"t": {"game": GAME, "actions": [], "memories": {"M0": {"checkpoint": None, "levels": ["S0", "H"]}}}},
}


def _config(**changes: Any) -> dict[str, Any]:
    config = copy.deepcopy(CONFIG)
    for path, value in changes.items():
        *parents, last = path.split(".")
        node = config
        for key in parents:
            node = node[key]
        node[last] = value
    return config


def _record(action: str | None, outcome: str | None, n: int) -> dict[str, Any]:
    return {"action": action, "outcome": outcome, "step": {"turn": {"user": f"request {n}", "assistant": f"answer {n}"}, "prompt_message": "the whole conversation"}}


def test_a_spec_level_is_llmrun_sequential_and_takes_no_replay():
    textrl, history = read_cells(CONFIG)
    assert history.spec == SPEC and history.run_history and history.sequential and not history.replay and history.checkpoint is None
    assert not textrl.run_history and textrl.spec.startswith("textrl:") and textrl.replay


@pytest.mark.parametrize(
    ("changes", "refused"),
    [
        ({"levels.H": {"spec": SPEC, "options": ",counts=results"}}, "options"),
        ({"levels.H": {"spec": SPEC, "info": {"line": "{history}"}}}, "info"),
        ({"states.t.memories.M0.notes": "notes"}, "memory notes"),
        ({"system": "Play."}, "config system"),
        ({"states.t.game": "tic_tac_toe:"}, "needs a state bandit"),
        ({"levels.H": {"spec": "random:"}}, "llmrun player spec"),
    ],
)
def test_a_spec_level_refuses_what_only_the_textrl_actor_reads(changes, refused):
    with pytest.raises(ValueError, match=refused):
        read_cells(_config(**changes))


def test_the_earlier_presses_become_one_game_each_with_the_kept_turn_and_the_result_a_failed_press_as_my_fail():
    saved = [_record("<C1R2>", "won", 1), _record("<C1R3>", "drawn", 2), _record(None, None, 3), _record("<C2R1>", "lost", 4)]
    games = games_of(saved)
    assert [game.turns for game in games] == [(Turn(f"request {n}", f"answer {n}"),) for n in (1, 2, 3, 4)]
    endings = ["win", "draw", "my fail", "loss"]
    assert [game.ending for game in games] == [f"Result of your previous game: {result}." for result in endings]
    # the same line as a training game's (propose builds it with the same function)
    assert [game.ending for game in games] == [ending(result) for result in (GameResults.WIN, GameResults.DRAW, GameResults.MY_FAIL, GameResults.LOSS)]


def _chain(presses: int) -> tuple[ScriptedLLM, list[dict[str, Any]]]:
    # a chain of the H cell played with the scripted LLM (the first legal move), each press with the games of the presses before it, as the run rebuilds them
    (_, cell) = read_cells(CONFIG)
    op = build_op(concurrency=1)
    stub = ScriptedLLM()
    register_players(op.registry, cast(LLM, stub))
    saved: list[dict[str, Any]] = []
    for k in range(presses):
        saved.append(asyncio.run(sample_once(op, cell, Draw(0, k, 10), [], None, games_of(saved))))
    return stub, saved


def test_press_four_is_asked_with_the_three_earlier_presses_in_order_under_the_online_frame():
    stub, saved = _chain(4)
    messages = saved[3]["step"]["history"]["messages"]
    assert messages[0] == {"role": "system", "content": FRAMES[FrameLevel.ONLINE], "reasoning": None}
    assert stub.systems == [FRAMES[FrameLevel.ONLINE]] * 4
    roles = [message["role"] for message in messages[1:]]
    assert roles == ["user", "assistant"] * 3 + ["user"]
    # each earlier press: its request and answer as kept, and its result in front of the next request; no reasoning, no nested conversation
    for k in range(3):
        assert messages[1 + 2 * k]["content"].endswith(saved[k]["step"]["turn"]["user"])
        assert messages[2 + 2 * k]["content"] == saved[k]["step"]["turn"]["assistant"] == f"Action: {saved[k]['action']}"
        assert messages[3 + 2 * k]["content"].startswith(f"Result of your previous game: {dict(won='win', drawn='draw', lost='loss')[saved[k]['outcome']]}.")
    assert all("[system]" not in message["content"] and message["reasoning"] is None for message in messages)
    assert saved[3]["step"]["history"]["units"] == 4 and saved[3]["step"]["history"]["dropped"] == 0
    assert saved[0]["step"]["history"]["units"] == 1


def test_the_same_draw_gives_the_same_seed_and_the_same_prompt_on_a_rerun():
    first, second = _chain(3), _chain(3)
    assert first[0].seeds == second[0].seeds and len(set(first[0].seeds)) == 3
    assert [record["step"]["history"]["messages"] for record in first[1]] == [record["step"]["history"]["messages"] for record in second[1]]


def test_the_buffer_is_rebuilt_from_games_not_from_the_traced_prompt():
    # a saved press under trace=true records the whole conversation as its prompt; the rebuild reads only the kept turn
    (_, cell) = read_cells(CONFIG)
    op = build_op(concurrency=1)
    stub = ScriptedLLM()
    register_players(op.registry, cast(LLM, stub))
    games = [Game((Turn("request 1", "answer 1"),), "Result of your previous game: loss.")]
    saved = asyncio.run(sample_once(op, cell, Draw(0, 1, 10), [], None, games))
    messages = saved["step"]["history"]["messages"]
    assert [message["content"] for message in messages[2:3]] == ["answer 1"]
    assert messages[3]["content"].startswith("Result of your previous game: loss.\n\n")
