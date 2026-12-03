from __future__ import annotations

from plybench.core.engine import TurnBasedEngine

from plyagents.textrl.losses.oracle import OracleJudge
from plyagents.textrl.model.assessment import Assessment
from plyagents.textrl.model.step import TextRLStep


def lessons(engine: TurnBasedEngine, numbers: dict[str, int]) -> dict[str, str]:
    # the oracle loss's lesson for each legal move, as training writes it
    judge = OracleJudge()
    judge.initialize(engine.game)
    state = engine.game.state
    legal = tuple(numbers)
    out = {}
    for action in legal:
        step = TextRLStep("", action, state.current_player(), str(state), legal, tuple(numbers[a] for a in legal))
        out[action] = judge.judge(step, Assessment(None, "")).lesson
    return out


def without_answer(lesson: str) -> str:
    # a lesson of a non-best move without its "Better: ..." part
    return lesson.split(" Better:")[0]
