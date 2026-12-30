"""The run-history baseline (llmrun): one LLM that keeps every game of the run in one conversation. Its spec, the buffer cut from the start to fit the limit, and the
player in plybench's training harness with a scripted LLM: training games are appended, evaluation games are not, and a resumed run lands on the same state."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import cast

import pytest
from plybench.app import PlyBench
from plybench.harness.training.training import TrainingHarness
from plyllm import LLM, FailureKind, LLMCallError, LLMConfig, LLMMessage
from scripted import ScriptedLLM

from plyagents.llmrun.history import FRAME, Cut, Game, System, Turn, estimate, messages, notice, overflow, shrunk, start_of, units
from plyagents.llmrun.params import RunHistoryParams
from plyagents.llmrun.player import RunHistoryPlayer
from plyagents.llmrun.register import register_players
from plyagents.textrl.actors.prompt import FRAMES
from plyagents.textrl.enums import FrameLevel

MODEL = "metacentrum:gpt-oss-120b"
EPOCHS, TRAIN, TEST = 3, 4, 2


def _turn(n: int) -> Turn:
    return Turn(f"request {n}", f"answer {n}")


def test_the_cut_the_telling_and_the_reasoning_are_options_that_read_back():
    spec = "model=vllm:qwen-3.8-27b-fp8[reasoning_effort=low],limit=2000,cut=half,tell=false,reasoning=true"
    params = RunHistoryParams.from_string(spec)
    assert params.cut is Cut.HALF and params.window is None and params.tell is False and params.reasoning is True
    assert RunHistoryParams.from_string(params.to_string()) == params and not set("=,[]") & set(params.path_suffix)
    window = RunHistoryParams.from_string(f"model={MODEL},limit=2000,cut=window,window=20")
    assert window.window == 20 and RunHistoryParams.from_string(window.to_string()) == window and window.path_suffix != params.path_suffix
    text = RunHistoryParams.from_string("model=vllm:qwen-3.8-27b-fp8,limit=2000,reasoning=true,reasoning_text=true")
    assert (
        text.reasoning_text is True
        and RunHistoryParams.from_string(text.to_string()) == text
        and text.path_suffix != RunHistoryParams.from_string(text.to_string().replace(",reasoning_text=True", "")).path_suffix
    )
    with pytest.raises(ValueError, match="needs reasoning=true"):
        RunHistoryParams.from_string(f"model={MODEL},limit=2000,reasoning_text=true")
    plain = RunHistoryParams.from_string(f"model={MODEL},limit=2000")
    assert plain.cut is Cut.FIT and plain.tell is True and plain.reasoning is False and "cut" not in plain.to_string()


def test_the_spec_reads_back_and_the_path_has_no_option_characters():
    params = RunHistoryParams.from_string(f"model={MODEL}[reasoning_effort=low],limit=2000")
    assert params.limit == 2000 and params.chars_per_token == 3.0 and params.checkpoint_path is None
    assert RunHistoryParams.from_string(params.to_string()) == params and params.to_string() == f"model={MODEL}[reasoning_effort=low],limit=2000"
    changed = RunHistoryParams.from_string(f"model={MODEL},limit=2000,chars_per_token=3.5,observation=state").with_checkpoint(Path("results/epoch_1/checkpoint"))
    assert RunHistoryParams.from_string(changed.to_string()) == changed and changed.checkpoint == Path("results/epoch_1/checkpoint")
    assert not set("=,[]") & set(changed.path_suffix) and changed.path_suffix != params.path_suffix
    assert [model.model_name for model in params.models()] == ["gpt-oss-120b"]


@pytest.mark.parametrize(
    ("spec", "refused"),
    [
        (f"model={MODEL}", "need limit"),
        ("limit=100", "need model"),
        (f"model={MODEL},limit=0", "at least 1"),
        (f"model={MODEL},limit=100,chars_per_token=0", "above 0"),
        (f"model={MODEL},limit=100,window=3", "only for it"),
        (f"model={MODEL},limit=100,cut=window", "needs window=N"),
        (f"model={MODEL},limit=100,cut=sometimes", "Invalid llmrun cut"),
        (f"model={MODEL},limit=100,reasoning=true", "only for vllm"),
        (f"model={MODEL},limit=100,color=blue", "Unknown options"),
    ],
)
def test_a_spec_without_a_model_or_a_limit_is_refused(spec, refused):
    with pytest.raises(ValueError, match=refused):
        RunHistoryParams.from_string(spec)


def test_the_buffer_holds_the_games_the_moves_so_far_and_the_request_with_each_ending_in_front_of_the_next_game():
    games = [Game((_turn(1), _turn(2)), "ended A"), Game((_turn(3),), "ended B")]
    buffer = units(games, [_turn(4)], "request 5")
    assert [(unit.before, unit.user, unit.assistant) for unit in buffer] == [
        ("", "request 1", "answer 1"),
        ("", "request 2", "answer 2"),
        ("ended A", "request 3", "answer 3"),
        ("ended B", "request 4", "answer 4"),
        ("", "request 5", None),
    ]


def test_the_oldest_units_are_cut_first_and_the_notice_is_counted_in_the_limit():
    # five answered moves of one game under way, 200 characters each, and a request of 100; at one character per token the limit counts characters. The fixed text is 5
    big = Turn("u" * 100, "a" * 100)
    buffer = units([], [big] * 5, "r" * 100)
    assert start_of(buffer, "fixed", 1200, 1.0) == 0
    # 5 + 100 + 3 * 200 = 705 would keep three answered moves, but the notice takes room too (about 140 and the separator), so two are kept
    assert start_of(buffer, "fixed", 705, 1.0) == 3
    # a run that does not tell has the room: three are kept
    assert start_of(buffer, "fixed", 705, 1.0, tell=False) == 2
    cut = notice(3, 5)
    assert cut == "Note: the conversation was cut at its start to fit its limit. Your first 3 of 5 earlier moves are not shown; the 2 most recent ones follow."
    sent = messages(buffer[3:], "the rules", cut)
    assert [(message.role, len(message.content)) for message in sent] == [
        ("user", len("the rules\n\n") + len(cut) + 2 + 100),
        ("assistant", 100),
        ("user", 100),
        ("assistant", 100),
        ("user", 100),
    ]
    assert sent[0].content.startswith(f"the rules\n\n{cut}\n\n") and messages(buffer, "the rules", "")[0].content == "the rules\n\n" + "u" * 100
    # the ending of a game still sits in front of the first move that follows it, also when the game itself was cut
    games = [Game((big, big, big), "ended"), Game((big,), "ended 2")]
    after = units(games, [], "r" * 100)
    assert [unit.before for unit in after[3:]] == ["ended", "ended 2"]
    assert messages(after[3:], "the rules", notice(3, 4))[0].content == f"the rules\n\n{notice(3, 4)}\n\nended\n\n" + "u" * 100


def test_the_half_cut_drops_the_oldest_half_at_an_overflow_and_the_window_the_last_moves():
    # answered moves of 20 characters and a request of 10, a fixed text of 10 and a limit of 80: the prompt may hold three answered moves and the request
    small = Turn("u" * 10, "a" * 10)
    buffer = units([], [small] * 8, "r" * 10)
    starts = lambda cut, **kw: [start_of(buffer[:now], "f" * 10, 80, 1.0, cut, tell=False, **kw) for now in range(1, len(buffer) + 1)]  # noqa: E731
    assert starts(Cut.FIT) == [0, 0, 0, 0, 1, 2, 3, 4, 5]
    # at an overflow the oldest half of the history goes (the start moves by half of what is shown), and the cut stays until the prompt overflows again
    assert starts(Cut.HALF) == [0, 0, 0, 0, 2, 2, 4, 4, 6]
    assert starts(Cut.WINDOW, window=2) == [0, 0, 0, 1, 2, 3, 4, 5, 6]
    # the window is the last N moves, whatever the limit allows, but a window that does not fit stops the run; the notice is told as for any cut
    assert start_of(buffer, "f" * 10, 10_000, 1.0, Cut.WINDOW, 2) == 6
    with pytest.raises(ValueError, match="last 5 moves do not fit in limit=80"):
        start_of(buffer, "f" * 10, 80, 1.0, Cut.WINDOW, 5, tell=False)
    with pytest.raises(ValueError, match="needs window=N"):
        start_of(buffer, "f" * 10, 80, 1.0, Cut.WINDOW)


def test_the_request_to_answer_is_never_cut_and_a_limit_too_small_for_it_stops_the_run():
    buffer = units([Game((_turn(1),), "ended")], [], "request 2")
    # the fixed text is 5 and the request with the ending in front of it 14
    with pytest.raises(ValueError, match="does not fit in limit=18 "):
        start_of(buffer, "fixed", 18, 1.0)
    with pytest.raises(ValueError, match="does not fit in limit=18 "):
        start_of(buffer, "fixed", 18, 1.0, Cut.HALF)
    assert start_of(buffer, "fixed", 1000, 1.0) == 0 and estimate("abcdefg", 3.0) == 3 and "cut" in FRAME


def test_the_reasoning_of_an_answer_is_in_its_unit_and_goes_back_as_raw_only_when_there_is_some():
    kept = Turn("request", "Action: <a>", "thinking")
    assert Turn.from_dict(kept.to_dict()) == kept and "reasoning" not in Turn("request", "Action: <a>").to_dict()
    buffer = units([], [kept, Turn("request", "Action: <b>")], "request")
    assert buffer[0].text() == "requestthinkingAction: <a>"
    sent = messages(buffer, "rules", "")
    assert [message.raw for message in sent] == [None, {"reasoning": "thinking"}, None, None, None]


def _scripted() -> ScriptedLLM:
    # plays the first legal move of every prompt
    return ScriptedLLM()


def _harness(stub: ScriptedLLM, limit: int, options: str = "", model: str = MODEL) -> TrainingHarness:
    op = PlyBench(LLMConfig())
    register_players(op.registry, cast(LLM, stub))
    spec = f"llmrun:model={model},limit={limit}{options}"
    return TrainingHarness("llmrun", op, ["bandit:p=0.8;0.2"], [spec], ["none:"], ["none:"], [f"num_epochs={EPOCHS},num_training_games={TRAIN},num_test_games={TEST}"], 1, seed=0)


def _state(harness: TrainingHarness, epoch: int) -> dict:
    return json.loads((harness.path_builder.checkpoint(harness.experiment, harness.runs[0], epoch) / "state.json").read_text())


def test_the_player_is_registered_and_trained_games_are_appended_while_tested_games_are_not(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stub = _scripted()
    harness = _harness(stub, 100_000)
    asyncio.run(harness.run(sync=True))
    assert "llmrun" in harness.op.registry.player_keys()

    # the checkpoint of epoch e holds the training games of epochs 1..e, each with its moves and its result; the untrained epoch 0 holds none
    games = [len(_state(harness, epoch)["games"]) for epoch in range(EPOCHS + 1)]
    assert games == [0, TRAIN, 2 * TRAIN, 3 * TRAIN]
    last = _state(harness, EPOCHS)["games"]
    assert all(len(game["turns"]) == 1 and game["ending"].startswith("Result of your previous game: ") for game in last)

    # every request, also of the earlier games in the history, ends with how to answer (without it the first pilot's model dropped the "button:" and played illegal moves)
    assert stub.prompts and all("Action: <button:colour>" in prompt for prompt in stub.prompts)
    # one system prompt for every call, and the ending of the earlier games in front of a game's first request (the first game of the run has none)
    assert len(set(stub.systems)) == 1
    assert any("Result of your previous game" in prompt for prompt in stub.prompts) and not any("Result of your previous game" in prompt for prompt in stub.prompts[:1])


def test_the_system_option_reads_back_and_is_left_out_at_its_default():
    plain = RunHistoryParams.from_string(f"model={MODEL},limit=2000")
    assert plain.system is System.LLM and "system" not in plain.to_string()
    online = RunHistoryParams.from_string(f"model={MODEL},limit=2000,system=online")
    assert online.system is System.ONLINE and RunHistoryParams.from_string(online.to_string()) == online and online.path_suffix != plain.path_suffix
    with pytest.raises(ValueError, match="Invalid llmrun system"):
        RunHistoryParams.from_string(f"model={MODEL},limit=2000,system=train")


@pytest.mark.parametrize(("option", "frame"), [("", None), (",system=online", FRAMES[FrameLevel.ONLINE]), (",system=eval", FRAMES[FrameLevel.EVAL])])
def test_the_system_prompt_is_the_games_own_by_default_and_the_textrl_frame_when_named(tmp_path, monkeypatch, option, frame):
    monkeypatch.chdir(tmp_path)
    stub = _scripted()
    asyncio.run(_harness(stub, 100_000, option).run(sync=True))
    (system,) = set(stub.systems)
    if frame is None:
        # learn-6 as it ran: plybench's LLM player's system prompt, not a TextRL frame
        assert system not in FRAMES.values() and system
    else:
        assert system == frame


def test_a_small_limit_cuts_the_oldest_games_and_records_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stub = _scripted()
    seen: list[list[str]] = []
    generate = stub.generate

    async def recording(model_config, system, messages, output_schema=None, seed=None):
        seen.append([message.content for message in messages])
        return await generate(model_config, system, messages, output_schema, seed)

    stub.generate = recording  # type: ignore[method-assign]
    harness = _harness(stub, 700)
    asyncio.run(harness.run(sync=True))
    sizes = {len(messages) for messages in seen}
    # unlimited it would grow by 2 messages per game up to 2 * 11 + 1 = 23 (a game's request is about 160 characters, the rules and the system prompt about 700); at 700 tokens
    # it stops growing early, and the instructions are in front of every prompt
    assert max(sizes) <= 13 and all(messages[0].startswith("In front of you are 2 buttons") for messages in seen)
    # the history each training move was asked with, from the records of the training games
    data = [step.data or {} for epoch in harness.get_results().epochs if epoch.train is not None for game in epoch.train.games if game is not None for step in game.steps]
    # the model is told of every cut: the notice is in the first message of exactly the prompts that were cut, and the estimate of every prompt is within the limit
    assert all((step["history"]["notice"] is not None) == (step["history"]["dropped"] > 0) for step in data)
    assert all(step["history"]["estimated_tokens"] <= 700 for step in data)
    cut = [messages[0] for messages in seen if len(messages) < 13 and "was cut at its start" in messages[0]]
    assert cut and all("In front of you are 2 buttons" in first and "You play this game many times in a row" in first for first in cut)
    assert data and any(step["history"]["dropped"] > 0 for step in data) and all(step["history"]["sent"] >= 1 and step["history"]["limit"] == 700 for step in data)


def test_a_resumed_run_lands_on_the_same_state(tmp_path, monkeypatch):
    for name in ("whole", "resumed"):
        (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path / "whole")
    whole = _harness(_scripted(), 100_000)
    asyncio.run(whole.run(sync=True))
    expected = _state(whole, EPOCHS)

    monkeypatch.chdir(tmp_path / "resumed")
    propose, failed = RunHistoryPlayer.propose, []

    class _Interrupted(Exception):
        pass

    async def propose_once_interrupted(self: RunHistoryPlayer, game):
        if game.game_round == 3 and not failed:
            failed.append(game.game_round)
            raise _Interrupted
        return await propose(self, game)

    monkeypatch.setattr(RunHistoryPlayer, "propose", propose_once_interrupted)
    resumed = _harness(_scripted(), 100_000)
    with pytest.raises(_Interrupted):
        asyncio.run(resumed.run(sync=True))
    asyncio.run(_harness(_scripted(), 100_000).run(sync=True))
    assert _state(resumed, EPOCHS) == expected


def _recorded(stub: ScriptedLLM) -> list[list[tuple[str, str, dict | None]]]:
    # every prompt the stub is asked: the role, the text and the raw part of each message
    seen: list[list[tuple[str, str, dict | None]]] = []
    generate = stub.generate

    async def recording(model_config, system, messages, output_schema=None, seed=None):
        seen.append([(message.role, message.content, message.raw) for message in messages])
        return await generate(model_config, system, messages, output_schema, seed)

    stub.generate = recording  # type: ignore[method-assign]
    return seen


def _steps(harness: TrainingHarness) -> list[dict]:
    return [step.data or {} for epoch in harness.get_results().epochs if epoch.train is not None for game in epoch.train.games if game is not None for step in game.steps]


@pytest.mark.parametrize(("options", "tell"), [(",cut=half", True), (",cut=window,window=3", True), (",cut=window,window=3,tell=false", False)])
def test_every_cut_policy_cuts_in_the_run_and_tells_the_model_only_when_the_run_tells(tmp_path, monkeypatch, options, tell):
    monkeypatch.chdir(tmp_path)
    stub = _scripted()
    seen = _recorded(stub)
    harness = _harness(stub, 1000, options)
    asyncio.run(harness.run(sync=True))
    told = [prompt for prompt in seen if "was cut at its start" in prompt[0][1]]
    steps = _steps(harness)
    # a cut is told in the first message of the prompts that were cut, and never when the run does not tell
    assert bool(told) is tell
    assert any(step["history"]["dropped"] > 0 for step in steps) and all(step["history"]["cut"] == options.split(",")[1].split("=")[1] for step in steps)
    # a cut is told in the first message of exactly the prompts that were cut, and in none when the run does not tell
    assert all((step["history"]["notice"] is not None) == (tell and step["history"]["dropped"] > 0) for step in steps)
    if "window" in options:
        assert max(len(prompt) for prompt in seen) <= 2 * 3 + 1


def test_the_messages_of_a_move_are_in_its_step_data_only_when_the_run_traces(tmp_path, monkeypatch):
    assert (
        RunHistoryParams.from_string(f"model={MODEL},limit=2000,trace=true").trace is True and "trace" not in RunHistoryParams.from_string(f"model={MODEL},limit=2000").to_string()
    )
    for name, options in (("traced", ",trace=true"), ("plain", "")):
        (tmp_path / name).mkdir()
        monkeypatch.chdir(tmp_path / name)
        stub = _scripted()
        seen = _recorded(stub)
        harness = _harness(stub, 100_000, options)
        asyncio.run(harness.run(sync=True))
        steps = _steps(harness)
        if options:
            # the system message first, then exactly the messages the client got, the last one the request of the move
            assert all(step["history"]["messages"][0]["role"] == "system" for step in steps)
            sent = [[content for _, content, _ in prompt] for prompt in seen]
            assert steps and all([m["content"] for m in step["history"]["messages"][1:]] in sent for step in steps)
        else:
            assert steps and all("messages" not in step["history"] for step in steps)


def test_a_traced_prompt_renders_every_message_with_its_role_and_the_reasoning_of_the_answers():
    from plyagents.llmrun.player import _rendered

    sent = [
        LLMMessage.user("request 1"),
        LLMMessage.assistant("answer 1", (), {"reasoning": "thought 1"}),
        LLMMessage.assistant("answer 2", (), None),
        LLMMessage.user("request 3"),
    ]
    text = _rendered(LLMMessage.system("rules"), sent)
    assert text == "[system]\nrules\n\n[user]\nrequest 1\n\n[assistant]\n<think>\nthought 1\n</think>\nanswer 1\n\n[assistant]\nanswer 2\n\n[user]\nrequest 3"


def test_the_reasoning_is_kept_in_the_conversation_only_when_the_run_keeps_it(tmp_path, monkeypatch):
    from plyllm import LLMResponse, LLMTokens
    from plyllm.response import OutputText, ReasoningTrace

    class Thinking(ScriptedLLM):
        async def generate(self, model_config, system, messages, output_schema=None, seed=None):
            answer = await super().generate(model_config, system, messages, output_schema, seed)
            return LLMResponse(
                provider=model_config.provider,
                model_string="stub",
                tokens=LLMTokens(input_tokens=10, output_tokens=2),
                items=[ReasoningTrace([f"thought {len(self.prompts)}"]), OutputText([answer.output_text])],
                output_text=answer.output_text,
                seed=seed,
            )

    for name, options in (("kept", ",reasoning=true"), ("text", ",reasoning=true,reasoning_text=true"), ("dropped", "")):
        (tmp_path / name).mkdir()
        monkeypatch.chdir(tmp_path / name)
        stub = Thinking()
        seen = _recorded(stub)
        harness = _harness(stub, 100_000, options, "vllm:qwen-3.8-27b-fp8")
        asyncio.run(harness.run(sync=True))
        turns = [turn for game in _state(harness, EPOCHS)["games"] for turn in game["turns"]]
        raws = [raw for prompt in seen for role, _, raw in prompt if role == "assistant"]
        if name == "text":
            # the reasoning is in the checkpoint as before, but in the conversation it is text in front of the answer and no message carries it as a reasoning field
            assert all(turn["reasoning"].startswith("thought ") for turn in turns) and raws and all(raw is None for raw in raws)
            answers = [content for prompt in seen for role, content, _ in prompt if role == "assistant"]
            assert answers and all(content.startswith("Reasoning:\nthought ") and "\n\n" in content for content in answers)
        elif options:
            # every answer of the history carries its own reasoning, in the conversation and in the checkpoint; it is part of what the limit counts
            assert all(turn["reasoning"].startswith("thought ") for turn in turns) and raws and all(raw and raw["reasoning"].startswith("thought ") for raw in raws)
        else:
            assert all("reasoning" not in turn for turn in turns) and raws and all(raw is None for raw in raws)


MESSAGE = (
    "BadRequestError: Error code: 400 - This model's maximum context length is 65536 tokens. However, you requested 32768 output tokens and your prompt contains at least "
    "32769 input tokens, for a total of at least 65537 tokens. Please reduce the length of the input prompt or the number of requested output tokens. (parameter=input_tokens, value=32769)"
)


def test_a_refusal_for_a_context_that_is_too_long_names_the_accepted_size_and_the_real_one_and_the_limit_shrinks_below_the_refused_one():
    # the refusal of the block B job: 32 768 tokens are accepted, the prompt had 32 769
    assert overflow(MESSAGE) == (32768, 32769) and overflow("BadRequestError: Error code: 400 - something else") is None
    # a prompt estimated at 30 000 that was 36 000 in the server's tokens has to be estimated at 30 000 * 32 768 / 36 000 = 27 306
    assert shrunk(30_000, 30_000, 32_768, 36_000) == 27_306
    # a prompt one token too long still moves the limit, so the retry ends
    assert shrunk(30_000, 30_000, 32_768, 32_769) == 29_999 and shrunk(30_000, 20_000, 32_768, 32_769) == 19_999


def _refusing(stub: ScriptedLLM, accepted: int, tokens_per_char: float) -> list[tuple[int, int]]:
    # the server counts tokens_per_char tokens per character and refuses any prompt above accepted tokens, in the words of vLLM; returns (real size, accepted size) of every refusal
    refused: list[tuple[int, int]] = []
    generate = stub.generate

    async def server(model_config, system, messages, output_schema=None, seed=None):
        real = int((len(system.content) + sum(len(message.content) for message in messages)) * tokens_per_char)
        if real > accepted:
            refused.append((real, accepted))
            raise LLMCallError(
                FailureKind.PROVIDER,
                f"BadRequestError: Error code: 400 - This model's maximum context length is {accepted + 50} tokens. However, you requested 50 output tokens and your prompt contains "
                f"at least {real} input tokens, for a total of at least {real + 50} tokens.",
            )
        return await generate(model_config, system, messages, output_schema, seed)

    stub.generate = server  # type: ignore[method-assign]
    return refused


def test_a_prompt_the_server_refuses_as_too_long_is_cut_again_told_and_recorded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stub = _scripted()
    # the estimate (3 characters per token) is far below the server's count (one token per character), and the limit lets the whole history in
    refused = _refusing(stub, 1800, 1.0)
    seen = _recorded(stub)
    harness = _harness(stub, 100_000)
    asyncio.run(harness.run(sync=True))
    steps = _steps(harness)
    assert refused and steps
    # the refusals of the test games are in their records, which the helper does not read
    tested = [step.data or {} for epoch in harness.get_results().epochs for tracker in epoch.tests for game in tracker.games if game is not None for step in game.steps]
    # every prompt the server took fits; the moves it refused first were cut again, told, and carry every refusal with its real size
    assert all(step["history"]["estimated_tokens"] * 3 <= 1800 + 3 for step in steps) and seen
    retried = [step for step in steps + tested if "refused" in step["history"]]
    assert retried and len(refused) == sum(len(step["history"]["refused"]) for step in retried)
    for step in retried:
        history = step["history"]
        assert history["dropped"] > 0 and history["notice"] is not None and history["limit"] == 100_000
        assert all(entry["real_tokens"] > 1800 and entry["limit"] > 0 for entry in history["refused"])
        assert [entry["limit"] for entry in history["refused"]] == sorted((entry["limit"] for entry in history["refused"]), reverse=True)
    # a move the server took at once has no record of refusals
    assert all("refused" not in step["history"] for step in steps if step["history"]["dropped"] == 0)


def test_a_server_that_refuses_a_prompt_for_another_reason_still_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stub = _scripted()

    async def broken(model_config, system, messages, output_schema=None, seed=None):
        raise LLMCallError(FailureKind.PROVIDER, "BadRequestError: Error code: 400 - something else")

    stub.generate = broken  # type: ignore[method-assign]
    with pytest.raises(LLMCallError, match="something else"):
        asyncio.run(_harness(stub, 100_000).run(sync=True))
