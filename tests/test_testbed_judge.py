from __future__ import annotations

import asyncio
import json
from typing import Any, cast

import pytest
from plyllm import LLM

from plyagents.testbed.cells import Cell, Draw, Loop
from plyagents.testbed.judge import judge_loop_move, loop_assessment, loop_history, loss_prompt, oracle_verdict
from plyagents.textrl.model.assessment import Assessment
from plyagents.textrl.model.step import TextRLStep

# the loop's loss (mem-14): the outcome and the true grade come from the oracle's lessons in the config, the history from the chain's earlier samples
LESSONS = {
    "<a>": "<a> is a best move here: with best play it draws.",
    "<b>": "<b> was a mistake here: with best play it loses. Better: <a>.",
    "<c>": "<c> was a dubious move here: with best play it draws. Better: <a>.",
}
LOSS = "llm[model=metacentrum:gpt-oss-120b,inputs=outcome+history]"


LOSS_Q = "llm[model=metacentrum:gpt-oss-120b,inputs=outcome+q+history]"


def cell(loss: str = LOSS, critic: str | None = None) -> Cell:
    return Cell("s", "loop0_loss", "E", "tictactoe:", (), "textrl", None, loop=Loop(0.0, tuple(LESSONS.items()), (), loss=loss, critic=critic))


def sample(action: str | None) -> dict[str, Any]:
    step = {"key": "the board", "action": action, "player": 0, "os_state": "x..", "legal": list(LESSONS), "legal_numbers": [0, 1, 2], "rules": "the rules"}
    return {"action": action, "step": step, "loop": {"p": 0.0, "earned": None, "lie": False}}


def test_the_oracle_lesson_gives_the_grade_and_the_value_under_best_play() -> None:
    assert [oracle_verdict(text) for text in LESSONS.values()] == [("good", 0.0), ("mistake", -1.0), ("dubious", 0.0)]
    with pytest.raises(ValueError):
        oracle_verdict("<a> is fine")


def test_the_history_counts_the_earlier_moves_by_their_outcome_and_skips_a_failed_move() -> None:
    counts = loop_history([sample("<b>"), sample(None), sample("<a>"), sample("<b>")], LESSONS)
    assert list(counts) == ["<b>", "<a>"] and counts["<b>"].results == {"loss": 2} and counts["<a>"].results == {"draw": 1}


def test_the_loss_judges_the_move_with_its_outcome_and_the_earlier_rounds(stub_calls) -> None:
    _, stub, _ = stub_calls([json.dumps({"grade": "good", "reason": "it lost", "lesson": "Play <b> again."})])
    stub.available_providers = ()  # a router without providers: the loss's model is not checked
    judged = asyncio.run(judge_loop_move(cast(LLM, stub), cell(), Draw(0, 2, 16), sample("<b>"), [sample("<a>"), sample("<b>")]))
    # the loss's answer, the oracle's grade of the same move (a mistake, so the loss erred), and what the loss was shown
    assert (judged["grade"], judged["lesson"], judged["oracle_grade"], judged["outcome"]) == ("good", "Play <b> again.", "mistake", -1.0)
    assert judged["history"] == "<a> in 1 games (1 draw); <b> in 1 games (1 loss)"
    prompt = judged["calls"][0]["prompt_message"]
    assert "Move: <b>" in prompt and "Outcome for the agent: -1" in prompt and "<a> in 1 games (1 draw)" in prompt
    # seeded by the cell, the chain and the round
    assert stub.seeds[0] is not None


def test_no_lesson_from_the_loss_earns_nothing(stub_calls) -> None:
    _, stub, _ = stub_calls([json.dumps({"grade": "dubious", "reason": "unclear"})])
    stub.available_providers = ()
    judged = asyncio.run(judge_loop_move(cast(LLM, stub), cell(), Draw(0, 0, 16), sample("<c>"), []))
    assert judged["lesson"] is None and judged["history"] is None and judged["oracle_grade"] == "dubious"


def test_the_dry_run_shows_the_loss_prompt_without_a_call(stub_calls) -> None:
    _, stub, _ = stub_calls([])
    stub.available_providers = ()
    shown = loss_prompt(cast(LLM, stub), cell(), sample("<a>"), [sample("<b>")])
    assert "Move: <a>" in shown and "Outcome for the agent: +0" in shown and "<b> in 1 games (1 loss)" in shown and stub.seeds == []


def test_the_analysis_counts_the_loss_errors_on_five_grades(capsys) -> None:
    # a best move <a>: graded strong (right), mistake (an error); a non-best move <b>: graded good (an error), neutral (no verdict); the prior move is
    # the first round's, <b> (non-best), graded good once of its two judgements
    import numpy as np

    from plyagents.testbed.memory import judged_lines

    def record(action: str, grade: str, oracle: str, lesson: str | None) -> dict[str, Any]:
        return {"action": action, "loop": {"judged": {"grade": grade, "oracle_grade": oracle, "lesson": lesson}}}

    chain = {
        0: record("<b>", "good", "mistake", "Keep <b>."),
        1: record("<a>", "strong", "good", None),
        2: record("<a>", "mistake", "good", "Play <b> instead."),
        3: record("<b>", "neutral", "mistake", "Try <a>."),
    }
    judged_lines(["s"], {"s": {0: chain}}, {"s": {"<a>"}}, np.random.default_rng(0))
    printed = capsys.readouterr().out
    assert "loss errors 0.50" in printed and "neutral or no grade 0.25" in printed and "no lesson 0.25" in printed
    # lessons naming another move: <b> (not best) after <a>, <a> (best) after <b>; errors on the prior's move <b> 1 of 2, on <a> 1 of 2
    assert "a best one 0.50 (n 2)" in printed and "errors on the prior's move 0.50 (n 2)" in printed and "graded good or strong 0.50 (n 2)" in printed


def test_without_a_critic_the_loss_is_shown_no_assessment_and_the_record_has_no_critic(stub_calls) -> None:
    step = TextRLStep.from_dict(sample("<a>")["step"])
    assert loop_assessment(cell(), step) == Assessment(None, "")
    _, stub, _ = stub_calls([json.dumps({"grade": "good", "reason": "drew", "lesson": "Keep <a>."})])
    stub.available_providers = ()
    judged = asyncio.run(judge_loop_move(cast(LLM, stub), cell(), Draw(0, 0, 16), sample("<a>"), []))
    assert "critic" not in judged and "Critic's value" not in judged["calls"][0]["prompt_message"]


def test_the_oracle_critic_shows_the_loss_every_legal_move_value_in_the_order_of_the_legal_moves(stub_calls) -> None:
    # mem-15: the values under best play, read from the lessons; the system message judges against the critic's values (the Q estimand)
    step = TextRLStep.from_dict(sample("<c>")["step"])
    assert loop_assessment(cell(LOSS_Q, "oracle"), step) == Assessment(0.0, "", (0.0, -1.0, 0.0))
    _, stub, _ = stub_calls([json.dumps({"grade": "dubious", "reason": "<a> is as good", "lesson": "Prefer <a>."})])
    stub.available_providers = ()
    judged = asyncio.run(judge_loop_move(cast(LLM, stub), cell(LOSS_Q, "oracle"), Draw(0, 0, 16), sample("<c>"), []))
    assert judged["critic"] == {"<a>": 0.0, "<b>": -1.0, "<c>": 0.0}
    call = judged["calls"][0]
    assert "Critic's value of each move here: <a> +0.00, <b> -1.00, <c> +0.00." in call["prompt_message"]
    assert "if the critic rates it higher than them" in call["system_message"]
    shown = loss_prompt(cast(LLM, stub), cell(LOSS_Q, "oracle"), sample("<c>"), [])
    assert "Critic's value of each move here: <a> +0.00, <b> -1.00, <c> +0.00." in shown


def test_an_unknown_loop_critic_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown loop critic"):
        loop_assessment(cell(LOSS_Q, "tabular"), TextRLStep.from_dict(sample("<a>")["step"]))
