"""The LLM actor: with an empty memory its prompt is the llm player's; with an entry the labelled notes sit between the state and
the legal moves; it writes the feedback's lessons through Apply. Trained through the harness with a scripted LLM (F and compress
included), the memory grows within its budget, every learning call is recorded, and a resumed run lands on the same state."""

from __future__ import annotations

import asyncio
import json
import re
from typing import cast

import numpy as np
import pytest
from plybench.app import PlyBench
from plybench.common.enums import ObservationType
from plybench.harness.training.training import TrainingHarness
from plybench.player.learnable import LEARNER_CALLS
from plybench.player.llm_player import LLMPlayer
from plybench.player.output_strategies import TextStrategy
from plybench.trace.load import load_game
from plybench.trace.model import Source
from plybench.trace.text import render
from plyllm import LLM, LLMConfig
from scripted import ScriptedLLM, steps

from plyagents.textrl.actors.build import ACTORS
from plyagents.textrl.actors.llm import LLMActor, LLMActorParams
from plyagents.textrl.actors.prompt import CHANGE, EXPERIENCE, EXPLORE, FIRST_TIME, FRAMES
from plyagents.textrl.apply.truncate import TruncateApply
from plyagents.textrl.backward.base import Backward
from plyagents.textrl.backward.identity import IdentityBackward
from plyagents.textrl.configs.model import ModelSpec
from plyagents.textrl.enums import CountsLevel, ExploreLevel, FrameLevel
from plyagents.textrl.model.assessment import Assessment
from plyagents.textrl.model.counts import MoveCounts
from plyagents.textrl.model.feedback import StepFeedback
from plyagents.textrl.model.flow import Tape
from plyagents.textrl.model.memory import Entry, KeyedMemory
from plyagents.textrl.model.step import Situation, TextRLStep
from plyagents.textrl.player import TextRLPlayer
from plyagents.textrl.register import register_players
from plyagents.textrl.schedulers.constant import ConstantScheduler
from plyagents.textrl.selectors.greedy import Greedy

MODEL = ModelSpec.from_string("metacentrum:gpt-oss-120b[reasoning_effort=low]")


def _scripted() -> ScriptedLLM:
    # as F, a lesson for every step, long enough to fill a budget
    return ScriptedLLM(
        {"_Verdicts": lambda prompt: json.dumps({"verdicts": [{"step": n, "grade": "good", "reason": "fine", "lesson": f"lesson {n} " + "x" * 30} for n in steps(prompt)]})}
    )


def _actor(stub: ScriptedLLM, memory: bool = True, explore: ExploreLevel = ExploreLevel.OFF, counts: CountsLevel = CountsLevel.OFF) -> LLMActor:
    return LLMActor(cast(LLM, stub), MODEL, ObservationType.ACTIONS, TextStrategy(), memory, None, ConstantScheduler(0.25), TruncateApply(), explore, counts)


def _situation(engine, training: bool = False, counts: dict[str, MoveCounts] | None = None, values: dict[str, tuple[float, int]] | None = None) -> Situation:
    os_observation = engine.game.get_observation(0)
    observation = engine.observation_class.from_openspiel(os_observation, engine.interface_transformer)
    legal = [engine.action_class.from_openspiel(move, engine.interface_transformer) for move in engine.game.get_legal_moves(0)]
    return Situation("start", observation, legal, [action.to_llm().string for action in legal], 0, os_observation.state, True, training, counts or {}, values or {})


def test_with_an_empty_memory_the_user_message_is_the_llm_players(tic_tac_toe):
    stub, reference = _scripted(), _scripted()
    actor = _actor(stub)
    actor.initialize(tic_tac_toe.game, tic_tac_toe.prompt_adapter)
    situation = _situation(tic_tac_toe)
    output = asyncio.run(actor.act(situation, Greedy(), np.random.default_rng(0)))
    adapter = tic_tac_toe.prompt_adapter.for_observation_type(actor.observation)
    asyncio.run(LLMPlayer.move(cast(LLM, reference), MODEL.config, adapter, TextStrategy(), situation.observation, situation.legal, label="llm"))

    # the user message adds nothing; the system prompt is the actor's frame (here the eval frame: the situation is not in training)
    assert stub.prompts == reference.prompts and stub.systems == [FRAMES[FrameLevel.EVAL]]
    assert output.action is not None and not (output.data or {}).get("context")
    # a seeded game sends a seed
    assert stub.seeds[0] is not None


def test_the_entry_is_read_between_the_state_and_the_legal_moves(tic_tac_toe):
    stub = _scripted()
    actor = _actor(stub)
    actor.initialize(tic_tac_toe.game, tic_tac_toe.prompt_adapter)
    actor.memory = KeyedMemory({"start": Entry("take the centre")})
    output = asyncio.run(actor.act(_situation(tic_tac_toe), Greedy(), np.random.default_rng(0)))

    prompt = stub.prompts[0]
    assert prompt.index("You play as first player") < prompt.index(f"{EXPERIENCE}\ntake the centre") < prompt.index("legal moves are")
    assert (output.data or {})["context"] == f"{EXPERIENCE}\ntake the centre"


def test_without_memory_it_reads_and_writes_nothing(tic_tac_toe, calls):
    stub = _scripted()
    actor = _actor(stub, memory=False)
    actor.initialize(tic_tac_toe.game, tic_tac_toe.prompt_adapter)
    actor.memory = KeyedMemory({"start": Entry("take the centre")})
    asyncio.run(actor.act(_situation(tic_tac_toe), Greedy(), np.random.default_rng(0)))
    assert EXPERIENCE not in stub.prompts[0]
    assert asyncio.run(actor.propose([TextRLStep("start", "<C2R2>", 0, "s")], [Assessment(None, "")], 1.0, [StepFeedback("good", "", "take it")], calls)) is None


def test_propose_writes_the_lessons_and_commit_applies_them(calls):
    actor = _actor(_scripted())
    steps = [TextRLStep("z", "<C2R2>", 0, "s"), TextRLStep("y", None, 0, "t")]
    feedback = [StepFeedback("good", "fine", "take the centre"), StepFeedback("mistake", "no move")]
    update = asyncio.run(actor.propose(steps, [Assessment(None, "")] * 2, 1.0, feedback, calls))
    assert update is not None and [write.key for write in update.writes] == ["z"]
    assert actor.parse_update(update.to_dict()) == update

    actor.commit(update)
    assert actor.memory.get("z") == Entry("take the centre", 1, {"<C2R2>": 1}, 1, 1)
    assert actor.memory.get("y").visits == 1 and actor.memory.get("y").text == ""


class _Marking(Backward):
    # a backward pass that marks what it writes, to show where propose takes the written text from
    async def local(self, tapes, feedback, calls, role):
        return [f"marked: {verdict.lesson}" if verdict.lesson else None for verdict in feedback]

    def describe(self) -> str:
        return "marks the lessons"


def test_propose_writes_what_the_backward_pass_gives_and_the_identity_writes_the_lessons(calls):
    steps = [TextRLStep("z", "<C2R2>", 0, "s"), TextRLStep("y", None, 0, "t")]
    feedback = [StepFeedback("good", "fine", "take the centre"), StepFeedback("mistake", "no move")]
    identity = asyncio.run(_actor(_scripted()).propose(steps, [Assessment(None, "")] * 2, 1.0, feedback, calls))
    marking = LLMActor(cast(LLM, _scripted()), MODEL, ObservationType.ACTIONS, TextStrategy(), True, None, ConstantScheduler(0.25), TruncateApply(), backward=_Marking())
    marked = asyncio.run(marking.propose(steps, [Assessment(None, "")] * 2, 1.0, feedback, calls))
    assert identity is not None and [(write.key, write.lesson) for write in identity.writes] == [("z", "take the centre")]
    assert marked is not None and [(write.key, write.lesson) for write in marked.writes] == [("z", "marked: take the centre")]
    tapes = [Tape("actor", "z", None, "<C2R2>"), Tape("actor", "y", None, "no valid move")]
    assert asyncio.run(IdentityBackward().local(tapes, [StepFeedback("good", "r", "a", "n"), StepFeedback()], calls, "backward")) == ["a", None]


def _played(n: int, wins: int) -> MoveCounts:
    counts = MoveCounts()
    for game in range(n):
        counts = counts.plus(1.0 if game < wins else -1.0)
    return counts


def test_in_training_the_results_the_notes_and_the_lines_come_in_order(tic_tac_toe):
    stub = _scripted()
    actor = _actor(stub, explore=ExploreLevel.GENERIC, counts=CountsLevel.RESULTS)
    actor.prompt.instruction = "Press <C1R1> with probability 0.2."
    actor.initialize(tic_tac_toe.game, tic_tac_toe.prompt_adapter)
    actor.memory = KeyedMemory({"start": Entry("take the centre")})
    output = asyncio.run(actor.act(_situation(tic_tac_toe, training=True, counts={"<C2R2>": _played(2, 1)}), Greedy(), np.random.default_rng(0)))

    prompt = stub.prompts[0]
    results, notes = prompt.index("Results: <C1R1> — not tried;"), prompt.index("take the centre")
    assert "<C2R2> — 2 times, 1 win, 1 loss (0.50 won)" in prompt
    assert prompt.index(EXPERIENCE) < results < notes < prompt.index(EXPLORE[ExploreLevel.GENERIC]) < prompt.index(actor.prompt.instruction) < prompt.index("legal moves are")
    # the step's context is the experience block, as the feedback is shown it; the lines are kept beside it, by part
    data = output.data or {}
    assert data["context"].startswith(EXPERIENCE) and data["context"].endswith("take the centre") and data["guidance"].endswith(actor.prompt.instruction)
    assert data["guidance_parts"] == {"explore": EXPLORE[ExploreLevel.GENERIC], "change": None, "number": None, "instruction": actor.prompt.instruction}


def test_in_evaluation_the_results_stay_and_the_training_lines_go(tic_tac_toe):
    stub = _scripted()
    actor = _actor(stub, explore=ExploreLevel.GENERIC, counts=CountsLevel.RESULTS)
    actor.prompt.instruction = "Press <C1R1> with probability 0.2."
    actor.initialize(tic_tac_toe.game, tic_tac_toe.prompt_adapter)
    output = asyncio.run(actor.act(_situation(tic_tac_toe, training=False, counts={"<C2R2>": _played(2, 1)}), Greedy(), np.random.default_rng(0)))
    prompt = stub.prompts[0]
    assert "<C2R2> — 2 times, 1 win, 1 loss (0.50 won)" in prompt and EXPLORE[ExploreLevel.GENERIC] not in prompt and actor.prompt.instruction not in prompt
    assert "guidance" not in (output.data or {}) and (output.data or {})["guidance_parts"]["instruction"] is None


def test_the_options_round_trip_and_the_removed_values_are_refused():
    plain = "llm[model=metacentrum:gpt-oss-120b,budget=400]"
    assert ACTORS.config(plain).to_string() == plain and ACTORS.config(plain).path_suffix == ACTORS.config(plain).path_suffix
    config = ACTORS.config("llm[model=metacentrum:gpt-oss-120b,memory=False,explore=generic,counts=results]")
    params = config.params
    assert isinstance(params, LLMActorParams) and params.explore is ExploreLevel.GENERIC and params.counts is CountsLevel.RESULTS and params.frame is FrameLevel.TRAIN
    assert ACTORS.config(config.to_string()) == config and config.path_suffix != ACTORS.config("llm[model=metacentrum:gpt-oss-120b,memory=False]").path_suffix
    for removed in ("counts=stats", "counts=request", "explore=memory"):
        with pytest.raises(ValueError, match="Invalid explore or counts"):
            ACTORS.config(f"llm[model=metacentrum:gpt-oss-120b,{removed}]")
    with pytest.raises(ValueError, match="Invalid frame"):
        ACTORS.config("llm[model=metacentrum:gpt-oss-120b,frame=off]")


def test_the_collection_builds_the_llm_actor_and_needs_a_model(services):
    config = ACTORS.config("llm[model=metacentrum:gpt-oss-120b[reasoning_effort=low],budget=400,apply=compress[model=metacentrum:gpt-oss-120b]]")
    actor = ACTORS.build(config, services)
    assert isinstance(actor, LLMActor) and actor.model == MODEL and actor.budget == 400
    assert config.to_string() == "llm[model=metacentrum:gpt-oss-120b[reasoning_effort=low],budget=400,apply=compress[model=metacentrum:gpt-oss-120b]]"
    with pytest.raises(ValueError, match="needs a model"):
        ACTORS.build(ACTORS.config("llm"), services)


EPOCHS, GAMES, BUDGET = 2, 4, 80
SPEC = f"textrl:actor=llm[model=metacentrum:gpt-oss-120b,budget={BUDGET},apply=compress[model=metacentrum:gpt-oss-120b]],feedback=llm[model=metacentrum:gpt-oss-120b]"


def _harness(stub: ScriptedLLM, spec: str = SPEC) -> TrainingHarness:
    op = PlyBench(LLMConfig())
    # the textrl player again, its LLM components calling the scripted LLM
    register_players(op.registry, cast(LLM, stub))
    uniform = "random:distribution=uniform"
    return TrainingHarness("textrl_llm", op, ["tic_tac_toe:"], [spec], [uniform], [uniform], [f"num_epochs={EPOCHS},num_training_games={GAMES},num_test_games=2"], 1, seed=0)


def _outputs(harness: TrainingHarness) -> tuple[dict, list, list]:
    run = harness.runs[0]
    state = json.loads((harness.path_builder.checkpoint(harness.experiment, run, EPOCHS) / "state.json").read_text())
    games = [harness.path_builder.learner_dir(harness.experiment, run, epoch) / f"game_{game}" for epoch in range(1, EPOCHS + 1) for game in range(1, GAMES + 1)]
    return state, [json.loads((game / "update.json").read_text()) for game in games], [json.loads((game / LEARNER_CALLS).read_text()) for game in games]


def test_a_training_run_learns_records_its_calls_and_resumes_to_the_same_state(tmp_path, monkeypatch):
    for name in ("uninterrupted", "resumed"):
        (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path / "uninterrupted")
    harness = _harness(_scripted())
    asyncio.run(harness.run(sync=True))
    state, updates, calls = _outputs(harness)

    entries = state["actor"]
    assert entries and all(len(entry["text"]) <= BUDGET for entry in entries.values())
    assert any(write["compressed"] == "kept notes" for update in updates for write in update["actor"]["writes"])
    # one F call per game, and the compress calls, each seeded
    assert all(sum(call["role"] == "feedback" for call in game) == 1 for game in calls)
    assert any(call["role"] == "apply" for game in calls for call in game) and all(call["seed"] is not None for game in calls for call in game)

    class _Interrupted(Exception):
        pass

    monkeypatch.chdir(tmp_path / "resumed")
    propose, failed = TextRLPlayer.propose, []

    async def propose_once_interrupted(self: TextRLPlayer, game):
        if game.game_round == 3 and not failed:
            failed.append(game.game_round)
            raise _Interrupted
        return await propose(self, game)

    monkeypatch.setattr(TextRLPlayer, "propose", propose_once_interrupted)
    resumed = _harness(_scripted())
    with pytest.raises(_Interrupted):
        asyncio.run(resumed.run(sync=True))
    asyncio.run(resumed.run(sync=True))
    assert failed == [3] and _outputs(resumed) == (state, updates, calls)


# rung 1: the oracle critic and feedback load the solved game; a game replayed on a resume is proposed without being played
RUNG_1 = "textrl:actor=llm[model=metacentrum:gpt-oss-120b,budget=200],critic=oracle,feedback=oracle"


def test_a_resumed_run_with_oracle_components_lands_on_the_same_state(tmp_path, monkeypatch):
    for name in ("uninterrupted", "resumed"):
        (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path / "uninterrupted")
    harness = _harness(_scripted(), RUNG_1)
    asyncio.run(harness.run(sync=True))
    expected = _outputs(harness)
    # the oracle's lessons name moves; no learning call (oracle feedback, truncate)
    assert any("best move" in entry["text"] for entry in expected[0]["actor"].values())
    assert all(game == [] for game in expected[2])

    class _Interrupted(Exception):
        pass

    monkeypatch.chdir(tmp_path / "resumed")
    propose, failed = TextRLPlayer.propose, []

    async def propose_once_interrupted(self: TextRLPlayer, game):
        if game.game_round == 2 and not failed:
            failed.append(game.game_round)
            raise _Interrupted
        return await propose(self, game)

    monkeypatch.setattr(TextRLPlayer, "propose", propose_once_interrupted)
    resumed = _harness(_scripted(), RUNG_1)
    with pytest.raises(_Interrupted):
        asyncio.run(resumed.run(sync=True))
    asyncio.run(resumed.run(sync=True))
    assert _outputs(resumed) == expected


def _bandit_prompts(tmp_path, monkeypatch, actor: str) -> list[str]:
    # the scripted LLM presses the first button (red) every time; 2 epochs of 3 training games and 2 test games, played in order
    monkeypatch.chdir(tmp_path)
    stub = _scripted()
    op = PlyBench(LLMConfig())
    register_players(op.registry, cast(LLM, stub))
    harness = TrainingHarness(
        "textrl_bandit", op, ["bandit:rules=hidden"], [f"textrl:actor={actor}"], ["none:"], ["none:"], ["num_epochs=2,num_training_games=3,num_test_games=2"], 1, seed=0
    )
    asyncio.run(harness.run(sync=True))
    return stub.prompts


def _red(prompt: str) -> int:
    # how often the prompt says red was pressed; 0 when it lists no result
    match = re.search(r"<button:red> — (once|\d+ times)", prompt)
    return 0 if match is None else 1 if match.group(1) == "once" else int(match.group(1).split()[0])


def test_the_results_shown_at_each_game_are_the_training_games_before_it(tmp_path, monkeypatch):
    # H-stats: no memory, the results as the experience, in training and in the test games; the test games add nothing to the counts
    prompts = _bandit_prompts(tmp_path, monkeypatch, "llm[model=metacentrum:gpt-oss-120b,memory=False,counts=results]")
    # epoch 0: 2 tests; epoch 1: 3 training, 2 tests; epoch 2: 3 training, 2 tests
    assert [_red(prompt) for prompt in prompts] == [0, 0, 0, 1, 2, 3, 3, 3, 4, 5, 6, 6]
    assert FIRST_TIME in prompts[0] and "<button:blue> — not tried" in prompts[-1] and FIRST_TIME not in prompts[-1]


def test_the_explore_line_is_shown_only_in_training_and_the_results_in_both(tmp_path, monkeypatch):
    prompts = _bandit_prompts(tmp_path, monkeypatch, "llm[model=metacentrum:gpt-oss-120b,explore=generic,counts=results]")
    # epoch 0: tests 0-1; epoch 1: training 2-4, tests 5-6; epoch 2: training 7-9, tests 10-11
    training = [2, 3, 4, 7, 8, 9]
    for index, prompt in enumerate(prompts):
        assert (EXPLORE[ExploreLevel.GENERIC] in prompt) == (index in training) and EXPERIENCE in prompt
    assert [_red(prompts[index]) for index in training] == [0, 1, 2, 3, 4, 5]


def test_the_log_feedback_makes_the_entry_the_history_in_order(tmp_path, monkeypatch):
    # H-raw: the actor reads the log of its earlier presses; after t training games its entry has t lines, in order
    monkeypatch.chdir(tmp_path)
    stub = _scripted()
    op = PlyBench(LLMConfig())
    register_players(op.registry, cast(LLM, stub))
    spec = "textrl:actor=llm[model=metacentrum:gpt-oss-120b],feedback=log"
    harness = TrainingHarness("textrl_bandit", op, ["bandit:rules=hidden"], [spec], ["none:"], ["none:"], ["num_epochs=2,num_training_games=3,num_test_games=2"], 1, seed=0)
    asyncio.run(harness.run(sync=True))
    state = json.loads((harness.path_builder.checkpoint(harness.experiment, harness.runs[0], 2) / "state.json").read_text())
    (entry,) = state["actor"].values()
    lines = entry["text"].split("\n")
    assert len(lines) == 6 and all(re.fullmatch(r"Played <button:red>: (win|loss)\.", line) for line in lines)
    # the last training game read the five lines before it; no call besides the actor's
    assert stub.prompts[9].count("Played <button:red>") == 5 and len(stub.prompts) == 12


def _train_games(harness: TrainingHarness, epoch: int) -> list[dict]:
    # the training games of an epoch, in round order
    folder = harness.path_builder.epoch_dir(harness.experiment, harness.runs[0], epoch)
    paths = sorted(folder.rglob("train*/**/game_*.json"), key=lambda path: int(path.stem.split("_")[1]))
    return [json.loads(path.read_text()) for path in paths]


def test_a_training_run_records_what_each_component_read_wrote_and_was_shown(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    harness = _harness(_scripted())
    asyncio.run(harness.run(sync=True))
    _, updates, calls = _outputs(harness)

    # each move: the entry it read with its version, the guidance by parts, the counts at the key, and its call
    games = _train_games(harness, 2)
    # the learner's first move (the opponent may start)
    step = next(step for step in games[1]["steps"] if "key" in step.get("data", {}))
    [read] = step["data"]["read"]
    assert read["memory"] == "actor" and read["key"] == step["data"]["key"] and read["score"] is None and {"found", "text", "visits", "writes"} <= set(read)
    assert step["data"]["guidance_parts"] == {"explore": None, "change": None, "number": None} and "counts" in step["data"]
    assert step["model_string"] == "stub" and step["model_options"]["reasoning_effort"] is None and step["extracted"]

    # each update: the assessment of every step and the feedback, once; every write names its steps, its share and the call that shortened it
    for update, game_calls in zip(updates, calls):
        record = update["record"]
        assert len(record["assessments"]) == len(record["feedback"]["verdicts"]) == len(update["actor"]["visits"])
        assert record["feedback"]["dropped"] == [] and record["feedback"]["inputs"] == {"shown": ["value"]}
        for write in update["actor"]["writes"]:
            assert write["steps"] and write["budget"] == BUDGET and write["keep"] == int((1 - write["alpha"]) * BUDGET)
            if write["call"] is not None:
                call = game_calls[write["call"]]
                assert call["role"] == "apply" and call["about"]["key"] == write["key"] and call["about"]["steps"] == write["steps"]
    assert any(write["call"] is not None for update in updates for write in update["actor"]["writes"])

    # each game's ending: the shaped outcome and the state it was played from
    for game in games:
        [ending] = game["ending"]["players"].values()
        assert ending["outcome"] in (-1.0, 0.0, 1.0) and set(ending["state"]) == {"checkpoint", "before"}


def test_a_saved_game_reads_back_as_components_events_and_memories(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    harness = _harness(_scripted())
    asyncio.run(harness.run(sync=True))
    folder = harness.path_builder.epoch_dir(harness.experiment, harness.runs[0], 2)

    trace = load_game(next(folder.rglob("train*/**/game_2.json")), harness.op.registry)
    [textrl] = [player for player in trace.players.values() if player.key == "textrl"]

    # the components with their models, nested ones by their parent
    models = {component.id: component.model for component in textrl.components}
    assert models["actor"] == models["actor.apply"] == models["feedback"] == "metacentrum:gpt-oss-120b" and models["critic"] is None
    # each move: the key, the entry read, the guidance, then the actor's call with them as inputs
    first_move = [event.component for event in textrl.events if event.phase == "move" and event.step == 1]
    assert first_move == ["key", "actor.memory", "actor.guidance", "actor"]
    actor = next(event for event in textrl.events if event.component == "actor" and event.step == 1)
    sources = {value.name: value.source for value in actor.inputs}
    assert sources["key"] == Source("event", index=0) and sources["context"] is not None and sources["context"].kind == "event"
    assert actor.call is not None and actor.call["model_string"] == "stub"
    # the learning: the feedback's call, every write with the compress call that shortened it, the reference and the state
    learn = [event for event in textrl.events if event.phase == "learn"]
    [feedback] = [event for event in learn if event.component == "feedback"]
    assert feedback.call is not None and feedback.call["role"] == "feedback"
    # each write's gradient from the backward pass of its step (identity: the feedback's lesson), which read the feedback
    writes = [event for event in learn if event.component == "actor.apply"]
    backward = {event.step: event for event in learn if event.component == "actor.backward"}
    assert writes and all(
        event.inputs[1].name == "part" and event.inputs[1].source == Source("event", index=textrl.events.index(backward[event.inputs[2].value[0]])) for event in writes
    )
    assert all(event.inputs[0].source == Source("event", index=textrl.events.index(feedback)) for event in backward.values())
    assert all(event.call["role"] == "apply" for event in writes if event.call is not None)
    assert [event.component for event in learn][-2:] == ["reference", "commit"]
    # the memory as the game started from it: the entries it read are marked with their steps
    [memory] = textrl.memories
    read = {entry.key: entry.read_at for entry in memory.entries if entry.read_at}
    assert memory.memory == "actor" and memory.before is not None and read
    assert json.loads(json.dumps(trace.to_dict()))["players"]

    # a test game: moves only, the memory frozen at the epoch's checkpoint
    test = load_game(next(folder.rglob("test*/**/game_1.json")), harness.op.registry)
    [frozen] = [player for player in test.players.values() if player.key == "textrl"]
    before = frozen.memories[0].before
    assert {event.phase for event in frozen.events} == {"move"} and before is not None and before.endswith("epoch_2/checkpoint")


def test_a_trained_game_prints_its_moves_learning_and_memory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    harness = _harness(_scripted())
    asyncio.run(harness.run(sync=True))
    folder = harness.path_builder.epoch_dir(harness.experiment, harness.runs[0], 2)

    text = render(load_game(next(folder.rglob("train*/**/game_2.json")), harness.op.registry), ["textrl"])

    for shown in (
        "  Components",
        "    actor.apply: compress metacentrum:gpt-oss-120b",
        "  [1] actor.memory",
        "← memory actor: ",
        " Learning",
        "] feedback",
        "call #",
        "  Memory actor, as the game started",
    ):
        assert shown in text
    assert "read at steps [" in text and "not read or written in this game:" in text


def _framed(stub: ScriptedLLM, frame: FrameLevel, **options: bool) -> LLMActor:
    counts = CountsLevel.RESULTS if options.pop("results", False) else CountsLevel.OFF
    explore = ExploreLevel.GENERIC if options.pop("explore", False) else ExploreLevel.OFF
    return LLMActor(cast(LLM, stub), MODEL, ObservationType.ACTIONS, TextStrategy(), True, None, ConstantScheduler(0.25), TruncateApply(), explore, counts, None, frame, **options)


def test_the_frame_sets_the_system_prompt_by_mode_and_a_script_can_replace_it(tic_tac_toe):
    for frame in FrameLevel:
        for training in (True, False):
            stub = _scripted()
            actor = _framed(stub, frame)
            actor.initialize(tic_tac_toe.game, tic_tac_toe.prompt_adapter)
            asyncio.run(actor.act(_situation(tic_tac_toe, training=training), Greedy(), np.random.default_rng(0)))
            assert stub.systems[0] == (FRAMES[frame] if training else FRAMES[FrameLevel.EVAL])
    # a script's system prompt replaces the frame (sample_actor's "system"), and the game's template is not changed for other players sharing it
    stub = _scripted()
    actor = _actor(stub)
    actor.prompt.system = "You press buttons."
    actor.initialize(tic_tac_toe.game, tic_tac_toe.prompt_adapter)
    asyncio.run(actor.act(_situation(tic_tac_toe, training=True), Greedy(), np.random.default_rng(0)))
    assert stub.systems[0] == "You press buttons." and tic_tac_toe.prompt_adapter.system_prompt not in (*FRAMES.values(), "You press buttons.")


def test_the_experience_block_holds_values_results_and_notes_in_order(tic_tac_toe):
    stub = _scripted()
    actor = _framed(stub, FrameLevel.ONLINE, values=True, results=True)
    actor.initialize(tic_tac_toe.game, tic_tac_toe.prompt_adapter)
    # never visited: one line that says so
    asyncio.run(actor.act(_situation(tic_tac_toe, training=True), Greedy(), np.random.default_rng(0)))
    assert f"{EXPERIENCE}\n{FIRST_TIME}" in stub.prompts[0]
    actor.memory = KeyedMemory({"start": Entry("take the centre")})
    situation = _situation(tic_tac_toe, training=False, counts={"<C2R2>": _played(4, 3)}, values={"<C2R2>": (0.5, 4)})
    asyncio.run(actor.act(situation, Greedy(), np.random.default_rng(0)))
    prompt = stub.prompts[1]
    value = prompt.index("Estimated value of each move here (from -1 to +1, higher is better): ")
    results = prompt.index("Results: ")
    assert prompt.index(EXPERIENCE) < value < results < prompt.index("take the centre") < prompt.index("legal moves are")
    assert "<C2R2> +0.50 (4 times)" in prompt and "<C2R2> — 4 times, 3 wins, 1 loss (0.75 won)" in prompt and "<C1R1> not tried" in prompt
    assert FIRST_TIME not in prompt


def test_counts_and_values_not_shown_do_not_reach_the_prompt(tic_tac_toe):
    hidden = {"counts": {"<C2R2>": _played(4, 3)}, "values": {"<C2R2>": (0.5, 4)}}
    # no source on: no experience block, visited or not
    stub = _scripted()
    actor = _framed(stub, FrameLevel.ONLINE)
    actor.reads_memory = False
    actor.initialize(tic_tac_toe.game, tic_tac_toe.prompt_adapter)
    for situation in (_situation(tic_tac_toe, training=True), _situation(tic_tac_toe, training=True, **hidden)):
        asyncio.run(actor.act(situation, Greedy(), np.random.default_rng(0)))
    assert all(EXPERIENCE not in prompt for prompt in stub.prompts)
    # the memory alone, its entry empty: no block either (an empty entry does not say the key is new), whatever the hidden counts and values say
    stub = _scripted()
    actor = _framed(stub, FrameLevel.ONLINE)
    actor.initialize(tic_tac_toe.game, tic_tac_toe.prompt_adapter)
    asyncio.run(actor.act(_situation(tic_tac_toe, training=True, **hidden), Greedy(), np.random.default_rng(0)))
    assert EXPERIENCE not in stub.prompts[0] and FIRST_TIME not in stub.prompts[0]


def test_explore_and_change_are_shown_in_training_only_and_the_number_in_both(tic_tac_toe):
    for training in (True, False):
        stub = _scripted()
        actor = _framed(stub, FrameLevel.ONLINE, explore=True, change=True, number=True)
        actor.initialize(tic_tac_toe.game, tic_tac_toe.prompt_adapter)
        output = asyncio.run(actor.act(_situation(tic_tac_toe, training=training), Greedy(), np.random.default_rng(0)))
        shown = [
            EXPLORE[ExploreLevel.GENERIC] in stub.prompts[0],
            CHANGE in stub.prompts[0],
            "A number drawn uniformly at random from [0, 1], if you need one: " in stub.prompts[0],
        ]
        assert shown == [training, training, True] and "number" in (output.data or {})


def test_the_random_number_comes_from_the_move_seed_and_leaves_the_llm_seed_unchanged(tic_tac_toe):
    numbers, seeds = [], []
    for number in (True, True, False):
        stub = _scripted()
        actor = _framed(stub, FrameLevel.ONLINE, number=number)
        actor.initialize(tic_tac_toe.game, tic_tac_toe.prompt_adapter)
        output = asyncio.run(actor.act(_situation(tic_tac_toe, training=True), Greedy(), np.random.default_rng(7)))
        numbers.append((output.data or {}).get("number"))
        seeds.append(stub.seeds[0])
    # the same game seed gives the same number, and the LLM gets the same seed with and without it
    assert numbers[0] == numbers[1] is not None and 0.0 <= numbers[0] <= 1.0 and numbers[2] is None
    assert seeds[0] == seeds[1] == seeds[2] is not None
    assert f"if you need one: {numbers[0]:.3f}." in _scripted_prompt(tic_tac_toe, 7)


def _scripted_prompt(engine, seed: int) -> str:
    stub = _scripted()
    actor = _framed(stub, FrameLevel.ONLINE, number=True)
    actor.initialize(engine.game, engine.prompt_adapter)
    asyncio.run(actor.act(_situation(engine, training=True), Greedy(), np.random.default_rng(seed)))
    return stub.prompts[0]


def test_the_frame_options_round_trip():
    with pytest.raises(ValueError, match="Invalid frame"):
        ACTORS.config("llm[model=metacentrum:gpt-oss-120b,frame=sometimes]")
    config = ACTORS.config("llm[model=metacentrum:gpt-oss-120b,counts=results,frame=online,values=True,change=True,number=True]")
    assert ACTORS.config(config.to_string()) == config
    params = config.params
    assert isinstance(params, LLMActorParams) and params.frame is FrameLevel.ONLINE and params.values and params.change and params.number
