"""The LLM actor's prompt by its options, without a game or an LLM: the system prompt per mode, the experience block from what is shown only, the
optional lines per mode, and the context plybench's adapter receives."""

from __future__ import annotations

from typing import Any, cast

from plyagents.textrl.actors.prompt import CHANGE, EXPERIENCE, EXPLORE, FIRST_TIME, FRAMES, ActorPrompt, results_text, values_text
from plyagents.textrl.enums import CountsLevel, ExploreLevel, FrameLevel
from plyagents.textrl.model.counts import MoveCounts
from plyagents.textrl.model.step import Situation

ACTIONS = ["<button:red>", "<button:blue>"]
RED = MoveCounts().plus(1.0).plus(1.0).plus(-1.0)


def _situation(training: bool, counts: dict[str, MoveCounts] | None = None, values: dict[str, tuple[float, int]] | None = None) -> Situation:
    # only the fields the prompt reads are real
    none = cast(Any, None)
    return Situation("start", none, none, ACTIONS, 0, "", True, training, counts or {}, values or {})


def test_the_texts_of_the_results_and_the_values():
    assert results_text(ACTIONS, {"<button:red>": RED}) == "<button:red> — 3 times, 2 wins, 1 loss (0.67 won); <button:blue> — not tried."
    assert (
        values_text(ACTIONS, {"<button:red>": (0.5, 1)})
        == "Estimated value of each move here (from -1 to +1, higher is better): <button:red> +0.50 (once), <button:blue> not tried."
    )


def test_the_system_prompt_is_the_frame_in_training_the_eval_frame_in_evaluation_or_a_scripts():
    for frame in FrameLevel:
        prompt = ActorPrompt(frame)
        assert (prompt.system_prompt(True), prompt.system_prompt(False)) == (FRAMES[frame], FRAMES[FrameLevel.EVAL])
    assert ActorPrompt(system="You press buttons.").system_prompt(False) == "You press buttons."


def test_the_experience_block_shows_only_what_is_switched_on():
    visited = {"counts": {"<button:red>": RED}, "values": {"<button:red>": (0.33, 3)}}
    # nothing on: no block, whatever the hidden counts and values say
    assert ActorPrompt().experience(_situation(True, **visited), "") is None
    # the notes alone
    assert ActorPrompt().experience(_situation(True, **visited), "press red") == f"{EXPERIENCE}\npress red"
    # results on: "not been here" where none are shown, the results line otherwise; values, results, notes in that order
    results = ActorPrompt(counts=CountsLevel.RESULTS)
    assert results.experience(_situation(True), "") == f"{EXPERIENCE}\n{FIRST_TIME}"
    full = ActorPrompt(counts=CountsLevel.RESULTS, values=True).experience(_situation(False, **visited), "press red")
    assert full == f"{EXPERIENCE}\n{values_text(ACTIONS, visited['values'])}\nResults: {results_text(ACTIONS, visited['counts'])}\npress red"


def test_the_lines_by_mode_and_the_context():
    prompt = ActorPrompt(explore=ExploreLevel.GENERIC, change=True, number=True, instruction="Press blue.")
    training, evaluation = prompt.build(_situation(True), "", 0.25), prompt.build(_situation(False), "", 0.25)
    number = "A number drawn uniformly at random from [0, 1], if you need one: 0.250."
    assert training.lines == {"explore": EXPLORE[ExploreLevel.GENERIC], "change": CHANGE, "number": number, "instruction": "Press blue."}
    assert evaluation.lines == {"explore": None, "change": None, "number": number, "instruction": None}
    assert evaluation.experience is None and evaluation.context == number
    # the experience block and the lines are one blank line apart; the lines one per line
    built = ActorPrompt(counts=CountsLevel.RESULTS, change=True).build(_situation(True), "", None)
    assert built.context == f"{EXPERIENCE}\n{FIRST_TIME}\n\n{CHANGE}" and built.guidance == CHANGE
