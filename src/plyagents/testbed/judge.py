from __future__ import annotations

import re
from typing import Any

from plybench.trackers.llm_call import LLMCall
from plybench.utils.seed import derive_seed
from plyllm import LLM

from plyagents.testbed.cells import Cell, Draw
from plyagents.textrl.configs.components import Services
from plyagents.textrl.losses.build import ACTOR_LOSSES
from plyagents.textrl.losses.inputs import history_text
from plyagents.textrl.losses.llm_actor import LLMActorLoss
from plyagents.textrl.model.assessment import Assessment
from plyagents.textrl.model.counts import KeyCounts, MoveCounts
from plyagents.textrl.model.step import TextRLStep
from plyagents.textrl.utils.calls import Calls

# the loop's loss (mem-14): the real actor loss of TextRL judges the move a loop sample played, in place of the oracle's lesson, and its lesson is
# what the move earns. The loss sees the step alone (no critic), the outcome of the game continued with best play from the move (its value under best
# play, read from the oracle's lesson of the move in the config, so no solver), and with inputs=history the moves played in the chain's earlier rounds
# and their outcomes, counted as training counts them. The oracle's grade of the same move is saved beside the loss's, so its errors can be counted.
# With the oracle critic (mem-15, a diagnostic, not a learner) the loss is also shown the value under best play of every legal move (inputs=q)

RESULTS = {"wins": 1.0, "draws": 0.0, "loses": -1.0}
ORACLE = re.compile(r"^\S+ (is a best move|was a mistake|was a dubious move) here: with best play it (wins|draws|loses)\.")
GRADES = {"is a best move": "good", "was a mistake": "mistake", "was a dubious move": "dubious"}


def oracle_verdict(lesson: str) -> tuple[str, float]:
    # the oracle's grade of a move and its value under best play (+1, 0, -1), from the oracle's lesson of the move
    match = ORACLE.match(lesson)
    if match is None:
        raise ValueError(f"not an oracle lesson: {lesson!r}")
    return GRADES[match.group(1)], RESULTS[match.group(2)]


# a recorded loop outcome on the loss's scale (the move's value under best play: +1, 0, -1)
VALUES = {"won": 1.0, "drawn": 0.0, "lost": -1.0}


def round_value(record: dict[str, Any], lessons: dict[str, str], noisy: bool = False) -> float:
    # the result the loss is shown for a round: the move's value under best play, or with noise (mem-23) the round's recorded play-out
    return VALUES[record["outcome"]] if noisy else oracle_verdict(lessons[record["action"]])[1]


def loop_history(earlier: list[dict[str, Any]], lessons: dict[str, str], noisy: bool = False) -> KeyCounts:
    # the moves played in the chain's earlier rounds at this state and their outcomes (each a game continued with best play, or with noise one play-out),
    # in the order first played; a failed move played nothing
    counts: dict[str, MoveCounts] = {}
    for record in earlier:
        if record["action"] is not None:
            counts[record["action"]] = counts.get(record["action"], MoveCounts()).plus(round_value(record, lessons, noisy))
    return counts


def loop_assessment(cell: Cell, step: TextRLStep) -> Assessment:
    # what the critic says of the step: nothing without a critic (mem-14); the oracle critic (mem-15) gives every legal move's value under best play,
    # aligned with the step's legal moves, and the state's value (the best of them)
    assert cell.loop is not None
    if cell.loop.critic is None:
        return Assessment(None, "")
    if cell.loop.critic != "oracle":
        raise ValueError(f"unknown loop critic {cell.loop.critic!r}; known: oracle")
    lessons = dict(cell.loop.lessons)
    values = tuple(oracle_verdict(lessons[action])[1] for action in step.legal)
    return Assessment(max(values), "", values)


def loss_model(loss: str) -> str | None:
    # the model the loop's loss calls, for the plan, written as the players' models are
    model = getattr(ACTOR_LOSSES.config(loss).params, "model", None)
    return model.config.to_string() if model is not None else None


def loss_prompt(llm: LLM, cell: Cell, saved: dict[str, Any], earlier: list[dict[str, Any]]) -> str:
    # the loss's system message (before the game's rules) and user message for the move the sample played, without a call (for the dry-run; llm only
    # builds the loss)
    assert cell.loop is not None and cell.loop.loss is not None and saved["action"] is not None
    loss = ACTOR_LOSSES.build(ACTOR_LOSSES.config(cell.loop.loss), Services(llm, lambda game: False))
    assert isinstance(loss, LLMActorLoss), f"the loop's loss {cell.loop.loss!r} is not the LLM actor loss"
    step, lessons = TextRLStep.from_dict(saved["step"]), dict(cell.loop.lessons)
    noisy = cell.noise is not None
    outcome, assessments = round_value(saved, lessons, noisy), [loop_assessment(cell, step)]
    history = {step.key: loop_history(earlier, lessons, noisy)}
    return loss.system_prompt(assessments) + "\n\n" + loss.step_prompt(0, [step], assessments, outcome, history)


async def judge_loop_move(llm: LLM, cell: Cell, draw: Draw, saved: dict[str, Any], earlier: list[dict[str, Any]]) -> dict[str, Any]:
    # the loss's verdict of the move the sample played (saved: the sample as testbed sample saves it; earlier: the chain's samples before it), with
    # the oracle's grade of the same move and what the loss was shown; one call, seeded by the cell, the chain and the round
    assert cell.loop is not None and cell.loop.loss is not None and saved["action"] is not None
    loss = ACTOR_LOSSES.build(ACTOR_LOSSES.config(cell.loop.loss), Services(llm, lambda game: False))
    step = TextRLStep.from_dict(saved["step"])
    lessons = dict(cell.loop.lessons)
    grade, best_play = oracle_verdict(lessons[saved["action"]])
    noisy = cell.noise is not None
    outcome = round_value(saved, lessons, noisy)
    counts = loop_history(earlier, lessons, noisy)
    recorded: list[LLMCall] = []
    calls = Calls(llm, derive_seed(cell.name, draw.replicate, "loss", draw.sample), recorded.append)
    assessment = loop_assessment(cell, step)
    given = await loss.give([step], [assessment], outcome, {step.key: counts}, calls)
    verdict = given.verdicts[0]
    # the critic's values shown, only with a critic, so a mem-14 record keeps its fields
    critic = {"critic": dict(zip(step.legal, assessment.action_values, strict=True))} if assessment.action_values is not None else {}
    return (
        {
            "grade": verdict.grade,
            "reason": verdict.reason,
            "lesson": verdict.lesson or None,
            "oracle_grade": grade,
            "outcome": outcome,
            "history": history_text(counts),
        }
        # with noise (mem-23) the move's value under best play beside the play-out shown, so a lesson drawn from a misleading game can be counted
        | ({"best_play": best_play} if cell.noise is not None else {})
        | critic
        | {"calls": [call.to_dict() for call in recorded]}
    )
