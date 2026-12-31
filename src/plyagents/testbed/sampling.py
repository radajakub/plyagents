"""testbed sample: sample the TextRL actor many times in one fixed state, with a fixed memory and an exploration level, and compare
the distributions of its actions.

A cell is a state (a game and the OpenSpiel actions from its start, chance included), a memory (a checkpoint of the TextRL player, a text, or none) and a level
(the actor's options, e.g. `,explore=generic` or `,counts=results`, put into the config's actor spec; or {"options": "...", "instruction": "..."}, which
also shows a free instruction line after the notes, in training; with "info": {"line": "...", "first": "..."} an information line follows it). Every cell is sampled with the seeds 0..N-1,
the same seeds in every cell, in training mode (the mode the instruction and the counts are shown in); a sample is one move of the player, as in a
game seeded with that seed. The config (JSON):

    {"samples": 100, "baseline": "I0", "actor": "llm[model=...{options}]", "levels": {"I0": "", "I1": ",explore=generic"},
     "states": {"<state>": {"game": "bandit:...", "actions": [], "memories": {"M0": {"checkpoint": null, "levels": ["I0", "I1"]}}}}}

With "replicates": R in the config (default 1), every cell is sampled R times over, each replicate with its own seeds and in its own folder. Sample k
of a replicate is game k + 1 of N. The information line is a template with {game}, {games} (N), {counts} (the earlier presses of the replicate per
button, the untried ones last, no outcomes), {tally} (every legal action with its number of earlier presses, in their order, no cue to the untried ones) and {history}
(the earlier presses in order), {u} (a number drawn uniformly from [0, 1] for the sample, 3 decimals, the same in every cell); "first" replaces it in game 1.
With "epoch_games": E in the config (the bandit only), each press is played: code draws it won or lost from the button's win probability in the epoch of
its game (game k in epoch (k - 1) // E + 1, as plybench's training epochs, so a switch falls where it does in a training run) and saves the outcome; then
{stats} (per button: presses, wins, win rate) and {results} (the presses in order with their outcomes) show the earlier games of the replicate, {wstats}
the statistics of its last "window" games (default 20). "schedule": [{"from": 1, "p": [0.8, 0.4]}, {"from": 21, "p": [0.3, 0.7]}, ...] plays the win
probabilities of the buttons (listed order) from each game on, in place of the game's own (any number of switches; the prompt does not show them). With
played presses the job report also draws, per state, the share of blue presses (running mean over 5 games) and the cumulative regret per game, the
replicates of a cell as one series, with UCB1 and epsilon-greedy (0.1), each on all games and on the window, simulated on the same outcome numbers.
A state of a game plays without either: a cell whose game is `state_bandit:game=tic_tac_toe,path=4;0` (plybench) has the moves of that state, and a press
gives the move's value under best play (won, drawn or lost), the same at every press; the references reward a press with that value ((Q + 1) / 2).
With "replay": true the earlier presses of the replicate are fed to the player before each sample, as its own training would have: into its record
(the counts the actor's counts=results shows; a level's "window": N feeds only the last N) and, for a tabular critic, into its action values (all of
them, in order; the critic's step size sets how fast it forgets). A level's "player": ",critic=..." adds to the player's spec. "system": "..." in the config replaces the actor's frame (its system prompt) in every cell. A level whose line uses {counts} or {history} asks
each replicate in order (the replicates in parallel), reading the earlier presses from the saved samples; a failed sample stops its replicate until the
next run. A memory {"notes": "...", "levels": [...]} in place of a checkpoint writes the text as the actor's entry at the state's key (synthetic notes;
each sample records them). "first_seed": S in the config starts the seeds at S (default 0), for fresh samples of states asked before; not with played
presses (the reference policies read the outcome numbers from 0). A memory {"loop": {"p": 0.2, "lessons": {"<move>": "..."}, "lies": {"<move>": ["...", ...]}},
"levels": [...]} closes the loop of training at the state (synthetic notes): each replicate starts with an empty entry, and each sample's move earns the
lesson given for it, or with probability p one of its lies (drawn from the state and the sample's seed, so the cells of a state share the draws); the entry of
sample k is the lessons earned by samples 1..k-1 of its replicate, appended as the code Apply with no budget writes them (one per line). Each sample
records the entry it saw and the lesson it earned.
With "explore" in the loop (mem-16: "etc", every legal move once in the first rounds of a replicate; "epsilon[e=0.3]", a uniformly drawn move with
probability e) code plays the move in place of the actor, which is still asked: the sample keeps its move as "actor_action" with "forced": true, and
the move played earns the lesson.
With "replay" in the config a loop round records the outcome of the move played (its value under best play), so a results line shows the earlier rounds
(mem-17); "entry": false keeps the entry empty (no lesson earned); "probe": "<player spec>" asks a second actor call each round with the entry alone,
saved as "probe" and not played.

A level {"spec": "llmrun:model=...,limit=...,system=online"} plays the run-history baseline (tac learn-6, plyagents llmrun) in place of the TextRL actor, on a state
bandit only: each press of a chain is asked with every earlier press of the chain as one conversation (its request, its answer and its result line, a failed
press as "my fail"), rebuilt from the saved samples, so its cells are sequential. Nothing of the TextRL actor goes with it (options, instruction, info line,
notes, checkpoint, loop, writes, the config's system); the config's replay is not fed to it.

A state {"prompt": {"outcomes": ["0", "1", ...]}, "levels": [...]} in place of a game is prompt-only (tac rand-7): each of its levels holds a "prompt"
template, sent as it is with {u} filled in (no game, no player, no memory) to the config's "model" (plyllm, e.g. vllm:qwen-3.8-27b-fp8:max_tokens=4096)
with the config's "system" (empty by default), seeded by the sample; the last \\boxed{...} of the answer is read as one of the outcomes, anything else is
a failed move. Its samples have the fields of a move ("legal" the outcomes, "action", "u", "failure"), so the analyses read them as any other cell's.

Each sample is saved as its own file, <out>/<state>_<memory>_<level>/sample_<k>.json (replicate_<r>/sample_<k>.json with replicates) (the action, the context and the guidance shown, the prompt,
the reasoning and the output; for a failed move why it failed, the finish reason and whether the answer was cut at the output limit; the tokens and the
LLM seed), and a saved sample is not asked again, so a stopped run continues. A cut answer is a failed move like any other, not asked again. A plyservice scripts job: --check --json prints
the plan and its problems (a memory without an entry for the state's key, counts shown from a checkpoint without counts); --job-report <path> keeps a
report (plybench.report) of the cells with samples left when it starts while it works, and the tables printed at the end are the same: per cell
the share of each action with a 95% Wilson interval and the entropy, and against the cell of the same state and memory at the baseline level the total variation distance (95% bootstrap interval) and
a permutation p-value. The bootstrap interval of a distance is biased away from 0, so whether a level changes the distribution is read from the
permutation test, and the distance is its size.

Examples:
    uv run python scripts/testbed.py sample --config experiments/exploration/part_a.json --out analysis/tac_exploration/part_a --check
    uv run python scripts/testbed.py sample --config experiments/exploration/part_a.json --out analysis/tac_exploration/part_a --dry-run
    uv run python scripts/testbed.py sample --config experiments/exploration/part_a.json --out analysis/tac_exploration/part_a
    uv run python scripts/testbed.py sample --config experiments/exploration/part_a.json --out analysis/tac_exploration/part_a --job-report <path>
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from plybench.analysis.statistics.categorical import compare_samples, entropy_bits
from plybench.analysis.statistics.intervals import wilson_counts_ci
from plybench.app import PlyBench
from plybench.cli.shared import build_op
from plybench.common.enums import Mode
from plybench.core.engine import TurnBasedEngine
from plybench.core.interface import InterfaceAction, InterfaceObservation
from plybench.report import Item, Report, ReportFile, estimate, replicate_series
from plybench.trackers.step_data import StepData
from plybench.utils.seed import derive_seed
from plyllm import LLM, LLMCallError, LLMMessage, LLMResponse, LLMTokens, ModelConfig
from plyllm.response import OutputText
from pydantic import BaseModel, create_model

from plyagents.llmrun.history import FRAME, Game
from plyagents.llmrun.player import RunHistoryPlayer, RunUpdate
from plyagents.llmrun.register import register_players as register_run_history
from plyagents.testbed import records as stored
from plyagents.testbed.cells import Cell, Draw, Press, Writes, earlier_games, earlier_presses, games_of, loop_entry, read_cells, read_sample, sample_parts
from plyagents.testbed.history import chances, info_line, loop_result, play, replay, simulate, uniform, uses_uniform
from plyagents.testbed.judge import judge_loop_move, loss_model, loss_prompt, oracle_verdict
from plyagents.testbed.writes import apply_model, build_entry, loop_written_entry, write_loop_lesson
from plyagents.textrl.actors.llm import LLMActor
from plyagents.textrl.apply.base import SEPARATOR
from plyagents.textrl.apply.build import APPLIES
from plyagents.textrl.model.memory import Entry, KeyedMemory
from plyagents.textrl.player import TextRLPlayer
from plyagents.textrl.register import register_players
from plyagents.textrl.schedulers.build import SCHEDULERS

# the name of a failed move in the tables
FAIL = "fail"


# seconds between two writes of the report while sampling (each costs the bootstrap of every cell)
REPORT_INTERVAL = 30.0


def situation(
    op: PlyBench, cell: Cell, draw: Draw, earlier: list[Press] | None = None, entry: str | None = None, games: list[Game] | None = None
) -> tuple[TurnBasedEngine, TextRLPlayer | RunHistoryPlayer, InterfaceObservation, list[InterfaceAction], str | None]:
    # the cell's state and a fresh player, as a game seeded with the draw's seed index would have them at this move: seeded, in training mode, its memory restored;
    # the instruction followed by the information line, built from the earlier presses of the replicate
    engine = op.registry.build_engine(op.registry.game_config(cell.game))
    engine.reset()
    for action in cell.actions:
        engine.game.state.apply_action(action)
    player = op.registry.build_player(engine.game, op.registry.player_config(cell.spec), "i")
    if isinstance(player, RunHistoryPlayer):
        return run_history_situation(engine, player, draw, games or [])
    if not isinstance(player, TextRLPlayer):
        raise SystemExit(f"{cell.name}: {cell.spec} is not a TextRL player")
    if cell.instruction is not None and not isinstance(player.actor, LLMActor):
        raise SystemExit(f"{cell.name}: an instruction needs the LLM actor")
    if cell.system is not None and isinstance(player.actor, LLMActor):
        player.actor.prompt.system = cell.system
    player.seed(derive_seed(draw.seed_index, player.identifier))
    player.set_mode(Mode.TRAIN)
    player.initialize_policy(engine.game, engine.prompt_adapter)
    pid = engine.game.get_player()
    observation = engine.observation_class.from_openspiel(engine.game.get_observation(pid), engine.interface_transformer)
    notes = entry if cell.loop is not None or cell.writes is not None else cell.notes
    if notes is not None:
        if not isinstance(player.actor, LLMActor):
            raise SystemExit(f"{cell.name}: notes need the LLM actor")
        player.actor.memory = KeyedMemory({player.key(observation): Entry(notes)})
    if cell.replay:
        replay(player, player.key(observation), earlier or [], cell.replay_window)
        if cell.replay_window is not None and isinstance(player.actor, LLMActor):
            player.actor.prompt.results_label = f"Results of the most recent games (at most {cell.replay_window})"
    legal = [engine.action_class.from_openspiel(move, engine.interface_transformer) for move in engine.game.get_legal_moves(pid)]
    info = info_line(cell, draw, earlier or [], [move.to_llm().string for move in legal])
    if cell.instruction is not None and isinstance(player.actor, LLMActor):
        player.actor.prompt.instruction = cell.instruction + (f"\n{info}" if info is not None else "")
    return engine, player, observation, legal, info


def run_history_situation(
    engine: TurnBasedEngine, player: RunHistoryPlayer, draw: Draw, games: list[Game]
) -> tuple[TurnBasedEngine, RunHistoryPlayer, InterfaceObservation, list[InterfaceAction], None]:
    # llmrun at the cell's state: seeded and in training mode as a TextRL player is, its buffer the earlier presses of the chain, one game each, in order
    player.seed(derive_seed(draw.seed_index, player.identifier))
    player.set_mode(Mode.TRAIN)
    player.initialize_policy(engine.game, engine.prompt_adapter)
    for game in games:
        player.commit(RunUpdate(game))
    pid = engine.game.get_player()
    observation = engine.observation_class.from_openspiel(engine.game.get_observation(pid), engine.interface_transformer)
    legal = [engine.action_class.from_openspiel(move, engine.interface_transformer) for move in engine.game.get_legal_moves(pid)]
    return engine, player, observation, legal, None


def render(cell: Cell, draw: Draw) -> str:
    # a prompt cell's text for the sample: {u} replaced, nothing else (the template may hold other braces, e.g. \boxed{})
    assert cell.prompt is not None
    return cell.prompt.template.replace("{u}", f"{uniform(draw):.3f}")


def boxed(text: str, outcomes: tuple[str, ...]) -> str | None:
    # the last \boxed{...} of the answer, if it is one of the outcomes (spaces, case and a \text{...} around it ignored); None otherwise
    found = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    if not found:
        return None
    value = re.sub(r"\\text\{([^{}]*)\}", r"\1", found[-1]).strip().lower()
    return next((outcome for outcome in outcomes if outcome.lower() == value), None)


def decision_schema(field: str, outcomes: tuple[str, ...]) -> type[BaseModel]:
    # the one-field answer of a prompt cell with a schema: the field must hold one of the outcomes
    return create_model("Answer", **{field: (Literal[outcomes], ...)})  # type: ignore[call-overload]


async def prompt_once(llm: LLM, cell: Cell, draw: Draw) -> dict[str, Any]:
    # a prompt cell's sample: the rendered template to the model through plyllm, seeded by the sample; the answer read as an outcome
    assert cell.prompt is not None
    model, prompt = ModelConfig.from_string(cell.prompt.model), render(cell, draw)
    system, messages = LLMMessage.system(cell.system or ""), [LLMMessage.user(prompt)]
    seed = derive_seed(draw.seed_index, "prompt")
    schema = decision_schema(cell.prompt.schema, cell.prompt.outcomes) if cell.prompt.schema is not None else None
    try:
        response, failure = await llm.generate(model, system, messages, output_schema=schema, seed=seed), None
    except LLMCallError as error:
        if error.response is None:
            raise
        response, failure = error.response, error.kind.value
    action = None
    if failure is None and schema is not None:
        try:
            action = getattr(response.resolve_structured_output(schema), cast(str, cell.prompt.schema))
        except ValueError:
            action = None
    elif failure is None:
        action = boxed(response.output_text, cell.prompt.outcomes)
    return {
        "cell": cell.name,
        "sample": draw.sample,
        "replicate": draw.replicate,
        "spec": cell.prompt.model,
        "prompt": prompt,
        "system": cell.system,
        "game": draw.game,
        "u": uniform(draw) if uses_uniform(cell) else None,
        "legal": list(cell.prompt.outcomes),
        "action": action,
        "outcome": None,
        # no \boxed{} with an outcome in the answer is a failed move, as an illegal move is for the actor
        "failure": failure or (None if action is not None else "unparseable"),
        "finish_reason": response.finish_reason,
        "truncated": response.finish_reason in ("length", "max_tokens"),
        "input_tokens": response.tokens.input_tokens,
        "output_tokens": response.tokens.output_tokens,
        "reasoning_tokens": response.tokens.reasoning_tokens,
        "llm_seed": seed,
        "output": response.output_text,
        "reasoning": "\n".join(response.reasoning),
    }


# the loop's outcome of a move by its value under best play
OUTCOMES = {1.0: "won", 0.0: "drawn", -1.0: "lost"}


def loop_outcome(cell: Cell, draw: Draw, legal: list[InterfaceAction], action: str | None) -> str | None:
    # with replay a loop round records the outcome of the move played (won, drawn, lost: its value under best play, from the oracle lesson), so the
    # results line of the next rounds shows it; without replay, or for a failed move, none (as before mem-17). With noise (mem-23) the outcome is one
    # play-out of the move, recorded with or without replay, as the loss reads it
    if cell.loop is None or action is None:
        return None
    if cell.noise is not None:
        return loop_result(cell, draw, next(move.number for move in legal if move.to_llm().string == action))
    if not cell.replay:
        return None
    return OUTCOMES[oracle_verdict(dict(cell.loop.lessons)[action])[1]]


async def probe_once(op: PlyBench, cell: Cell, draw: Draw, entry: str | None) -> dict[str, Any]:
    # mem-17's probe: the actor of the loop's probe spec asked once with the entry alone (no results line, no instruction), seeded as the sample; what
    # the entry would make it play, not played, not judged, not written
    assert cell.loop is not None and cell.loop.probe is not None
    probe = dataclasses.replace(cell, spec=cell.loop.probe, replay=False, info=None, instruction=None)
    engine, player, observation, legal, _ = situation(op, probe, draw, [], entry)
    output = await player(engine.game, observation, legal)
    return {
        "spec": cell.loop.probe,
        "action": output.action.to_llm().string if output.action is not None else None,
        "failure": output.failure.value if output.failure is not None else None,
        "truncated": output.truncated,
        "output_tokens": output.output_tokens,
    }


async def sample_once(op: PlyBench, cell: Cell, draw: Draw, earlier: list[Press] | None = None, entry: str | None = None, games: list[Game] | None = None) -> dict[str, Any]:
    if cell.prompt is not None:
        return await prompt_once(op.llm, cell, draw)
    engine, player, observation, legal, info = situation(op, cell, draw, earlier, entry, games)
    output = await player(engine.game, observation, legal)
    record = StepData.from_output(output, **(output.data or {})).to_dict()
    action = output.action.to_llm().string if output.action is not None else None
    # a loop that explores (mem-16): code's move is played in place of the actor's, which is kept; the loss, the history and the lesson follow the move played
    forced = cell.loop.forced(draw, cell.state, [move.to_llm().string for move in legal]) if cell.loop is not None else None
    explored = {"actor_action": action, "forced": True} if forced is not None else {}
    if forced is not None:
        action, record = forced, record | {"action": forced}
    played = play(cell, draw, [move.to_llm().string for move in legal], action)
    # a loop whose actor sees its results line (mem-17, replay): the round's outcome is the move's value under best play, the value the loss sees
    outcome = played[0] if played is not None else loop_outcome(cell, draw, legal, action)
    earned = cell.loop.earned(draw, cell.state, action) if cell.loop is not None and cell.loop.entry and action is not None else None
    probed = {"probe": await probe_once(op, cell, draw, entry)} if cell.loop is not None and cell.loop.probe is not None and cell.loop.entry else {}
    return (
        explored
        | probed
        | {
            "cell": cell.name,
            "sample": draw.sample,
            "replicate": draw.replicate,
            "spec": cell.spec,
            "instruction": cell.instruction,
            "notes": entry if cell.loop is not None or cell.writes is not None else cell.notes,
            "synthetic_notes": cell.notes is not None or cell.loop is not None or cell.writes is not None,
            # the loop: the lesson this move earned for the next samples of the replicate, and whether it is a lie
            "loop": {"p": cell.loop.p, "earned": earned[0] if earned else None, "lie": earned[1] if earned else None} if cell.loop is not None else None,
            "game": draw.game,
            "info": info,
            "u": uniform(draw) if uses_uniform(cell) else None,
            "legal": [move.to_llm().string for move in legal],
            "action": action,
            "outcome": outcome,
            "win_probability": played[1] if played is not None else None,
            # why the move failed (None when played) and whether the answer was cut at the output limit, so runaway reasoning is counted per cell
            "failure": output.failure.value if output.failure is not None else None,
            "finish_reason": output.finish_reason,
            "truncated": output.truncated,
            "input_tokens": output.input_tokens,
            "output_tokens": output.output_tokens,
            "reasoning_tokens": output.reasoning_tokens,
            "llm_seed": output.llm_seed,
            "step": record,
        }
    )


def problems_of(op: PlyBench, cell: Cell) -> list[str]:
    # what would make the cell measure something else than it says: a memory that does not reach the state, or counts that are not there
    if cell.prompt is not None:
        try:
            ModelConfig.from_string(cell.prompt.model)
        except ValueError as error:
            return [f"{cell.name}: model: {error}"]
        if cell.prompt.schema is not None:
            return []
        return [] if "\\boxed" in cell.prompt.template else [f"{cell.name}: the prompt asks for no \\boxed{{}} answer"]
    if cell.checkpoint is not None and not (cell.checkpoint / "state.json").exists():
        return [f"{cell.name}: no checkpoint at {cell.checkpoint}"]
    try:
        _, player, observation, _, _ = situation(op, cell, Draw(0, 0, 1))
    except (ValueError, TypeError) as error:
        return [f"{cell.name}: {type(error).__name__}: {error}"]
    if isinstance(player, RunHistoryPlayer):
        # no memory, no counts, no writes: nothing of the TextRL checks applies
        return []
    key, problems = player.key(observation), []
    if cell.writes is not None:
        try:
            # parsed here, so a wrong spec shows in the plan rather than when the entries are built
            APPLIES.config(cell.writes.apply)
            SCHEDULERS.config(cell.writes.scheduler)
        except ValueError as error:
            problems.append(f"{cell.name}: writes: {error}")
    actor = player.actor
    if not isinstance(actor, LLMActor):
        return [f"{cell.name}: the actor is not the LLM actor"]
    if cell.checkpoint is not None and not actor.memory.get(key).text:
        problems.append(f"{cell.name}: the checkpoint has no entry for the state's key {key!r}")
    if cell.checkpoint is not None and actor.prompt.counts.value != "off" and not player.reference.before(key):
        problems.append(f"{cell.name}: counts are shown, but the checkpoint holds no counts for the state's key (made before the reference record)")
    return problems


class _EchoLLM:
    # --dry-run: keeps the prompt and plays the first legal move, so the prompts can be read without a call; no configured provider, so building the
    # player does not validate the model against it
    available_providers: list = []

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate(self, model_config, system, messages, output_schema=None, seed=None):
        prompt = messages[-1].content
        if len(messages) > 1 or FRAME in messages[0].content:
            # a conversation (llmrun): every message under its role, so the history it was asked with shows; the move is read from the last request
            self.prompts.append("\n\n".join(f"[{message.role}]\n{message.content}" for message in (system, *messages)))
            text = "Action: " + re.findall(r"<[^>]+>", prompt.split("legal moves are:")[1])[0]
            return LLMResponse(provider=model_config.provider, model_string="echo", tokens=LLMTokens(input_tokens=0, output_tokens=0), items=[OutputText([text])], output_text=text)
        if "\\boxed" in prompt or (output_schema is not None and "legal moves are:" not in prompt):
            # a prompt cell: kept, answered with nothing to read
            self.prompts.append(prompt)
            return LLMResponse(
                provider=model_config.provider, model_string="echo", tokens=LLMTokens(input_tokens=0, output_tokens=0), items=[OutputText(["echo"])], output_text="echo"
            )
        if "legal moves are:" not in prompt:
            # an LLM Apply's call: the notes back unchanged, so the entry shows what reaches the actor without a model
            text = prompt.split("Notes:\n", 1)[-1]
            return LLMResponse(provider=model_config.provider, model_string="echo", tokens=LLMTokens(input_tokens=0, output_tokens=0), items=[OutputText([text])], output_text=text)
        self.prompts.append(prompt)
        text = "Action: " + re.findall(r"<[^>]+>", prompt.split("legal moves are:")[1])[0]
        return LLMResponse(provider=model_config.provider, model_string="echo", tokens=LLMTokens(input_tokens=0, output_tokens=0), items=[OutputText([text])], output_text=text)


def runaway(records: list[dict[str, Any]]) -> dict[str, Any]:
    # answers cut at the output limit and the mean output tokens, over the samples that record them; samples saved before 2026-12-02 do not (unknown, not 0)
    known = [record for record in records if "truncated" in record]
    tokens = [record["output_tokens"] for record in known if record.get("output_tokens") is not None]
    return {"recorded": len(known), "truncated": sum(1 for record in known if record["truncated"]), "output_tokens_mean": float(np.mean(tokens)) if tokens else None}


def status(cells: list[Cell], out: Path, baseline: str) -> dict[str, Any]:
    records = {cell.name: stored.samples(out, cell.name) for cell in cells}
    saved = {name: [record["action"] or FAIL for record in cell_records] for name, cell_records in records.items()}
    tables = []
    for cell in cells:
        actions = saved[cell.name]
        counts = Counter(actions)
        row: dict[str, Any] = {"cell": cell.name, "state": cell.state, "memory": cell.memory, "level": cell.level, "samples": len(actions)}
        row["shares"] = {
            action: {"share": count / len(actions), "low": wilson_counts_ci(count, len(actions)).lower, "high": wilson_counts_ci(count, len(actions)).upper}
            for action, count in counts.most_common()
        }
        row["entropy_bits"] = entropy_bits(counts)
        row |= runaway(records[cell.name])
        base = next((other for other in cells if (other.state, other.memory, other.level) == (cell.state, cell.memory, baseline)), None)
        if base is not None and base is not cell and actions and saved[base.name]:
            row["against"] = base.name
            distance = compare_samples(actions, saved[base.name])
            row |= {"tv": distance.interval.value, "tv_low": distance.interval.lower, "tv_high": distance.interval.upper, "p_permutation": distance.p_value}
        tables.append(row)
    return {"cells": tables}


def running(values: list[float], width: int) -> list[float]:
    # the mean of each value and the width - 1 before it (fewer at the start)
    return [sum(values[max(0, i - width + 1) : i + 1]) / (i + 1 - max(0, i - width + 1)) for i in range(len(values))]


def bandit_series(key: str, games: list[int], pressed: list[int | None], chance: list[list[float]], buttons: int) -> tuple[dict[str, Any], dict[str, Any]]:
    # one run as two series: the share of the last listed button (running mean over 5 games) and the cumulative regret (a failed move as the worse button)
    last = [float(b == buttons - 1) for b in pressed]
    lost = [max(c) - (c[b] if b is not None else min(c)) for c, b in zip(chance, pressed)]
    total = np.cumsum(lost).tolist()
    return {"item": key, "points": [{"x": g, "value": v} for g, v in zip(games, running(last, 5))]}, {"item": key, "points": [{"x": g, "value": v} for g, v in zip(games, total)]}


def add_bandit_lines(result: Report, cells: list[Cell], out: Path, samples: int, replicates: int) -> None:
    # per state with played presses: the share of the last listed button (blue) per game and the cumulative regret, each cell's replicates as one
    # series; the reference policies on the same outcome numbers; a step series marking where the last listed button is the better one
    for state in dict.fromkeys(cell.state for cell in cells if cell.plays):
        state_cells = [cell for cell in cells if cell.state == state and cell.plays]
        presses: list[dict[str, Any]] = []
        regret: list[dict[str, Any]] = []
        groups: dict[str, str | None] = {}
        legal: list[str] | None = None
        for cell in state_cells:
            runs: dict[int, list[dict[str, Any]]] = {}
            for record in stored.samples(out, cell.name):
                runs.setdefault(record.get("replicate", 0), []).append(record)
            for replicate, records in sorted(runs.items()):
                records.sort(key=lambda record: record["game"])
                buttons: list[str] = records[0]["legal"]
                legal = buttons
                games = [record["game"] for record in records]
                pressed = [buttons.index(record["action"]) if record["action"] is not None else None for record in records]
                key = f"{cell.name}/replicate_{replicate}"
                groups[key] = cell.level
                share, cumulative = bandit_series(key, games, pressed, [chances(cell, g) for g in games], len(buttons))
                presses.append(share)
                regret.append(cumulative)
        if legal is None:
            continue
        reference, games = state_cells[0], list(range(1, samples + 1))
        chance = [chances(reference, g) for g in games]
        for policy, label in (("ucb1", "UCB1"), ("epsilon", "epsilon-greedy 0.1")):
            for window in (None, reference.window):
                name = f"{label} ({'all games' if window is None else f'last {window}'})"
                for replicate in range(replicates):
                    key = f"{name}/replicate_{replicate}"
                    groups[key] = name
                    pressed = [int(b) for b in simulate(reference, policy, window, replicate, samples, len(legal))]
                    share, cumulative = bandit_series(key, games, list[int | None](pressed), chance, len(legal))
                    presses.append(share)
                    regret.append(cumulative)
        better = [float(max(range(len(legal)), key=lambda b: c[b]) == len(legal) - 1) for c in chance]
        step = {"group": f"{legal[-1]} is the better button", "replicates": 1, "points": [{"x": g, "value": v} for g, v in zip(games, better)]}
        note = "mean over the replicates with a 95% t interval; the reference policies are simulated on the same outcome numbers per replicate"
        result.add_line(
            f"{state}: {legal[-1]} presses",
            "game",
            f"share of {legal[-1]} (running mean of 5)",
            True,
            replicate_series(presses, groups, True) + [step],
            group=state,
            measure="presses",
            note=note,
        )
        result.add_line(
            f"{state}: cumulative regret", "game", "cumulative regret (win probability)", False, replicate_series(regret, groups, False), group=state, measure="regret", note=note
        )


def report(cells: list[Cell], out: Path, baseline: str, planned: int, samples: int = 0, replicates: int = 1) -> Report:
    # the report of the cells this command samples: one item per cell, a table of the saved samples per cell (the status of every cell, as a cell's
    # baseline may be outside them)
    rows = {row["cell"]: row for row in status(cells, out, baseline)["cells"]}
    result = Report(unit="samples", items=[Item(cell.name, {"cell": cell.name}, planned, rows[cell.name]["samples"]) for cell in cells])
    table = []
    for cell in cells:
        row = rows[cell.name]
        shares = ", ".join(f"{action} {value['share']:.2f} [{value['low']:.2f}, {value['high']:.2f}]" for action, value in row["shares"].items())
        line: dict[str, Any] = {"item": cell.name, "state": cell.state, "memory": cell.memory, "level": cell.level, "samples": row["samples"]}
        line |= {"entropy": row["entropy_bits"], "shares": shares, "against": row.get("against")}
        line |= {"tv": estimate(row["tv"], row["tv_low"], row["tv_high"]) if "tv" in row else None, "p": row.get("p_permutation")}
        line |= {"truncated": f"{row['truncated']} of {row['recorded']}" if row["recorded"] else None, "output_tokens": row["output_tokens_mean"]}
        table.append(line)
    columns = [{"key": "item", "label": "cell", "name": True}] + [{"key": key, "label": key} for key in ("state", "memory", "level")]
    columns += [{"key": "samples", "label": "samples", "digits": 0}, {"key": "entropy", "label": "entropy (bits)", "digits": 2}, {"key": "shares", "label": "actions"}]
    columns += [{"key": "truncated", "label": "cut at the output limit"}, {"key": "output_tokens", "label": "output tokens (mean)", "digits": 0}]
    columns += [{"key": "against", "label": "baseline"}, {"key": "tv", "label": "TV distance", "rate": True}, {"key": "p", "label": "permutation p", "digits": 4}]
    result.add_table(
        "actions per cell",
        columns,
        table,
        note="shares with 95% Wilson intervals; TV distance from the cell of the same state and memory at the baseline level, with a 95% bootstrap interval "
        "(biased away from 0: read whether a level changes the distribution from the permutation p)",
    )
    if any(cell.plays for cell in cells):
        add_bandit_lines(result, cells, out, samples, replicates)
    return result


def print_tables(tables: dict[str, Any]) -> None:
    for row in tables["cells"]:
        shares = ", ".join(f"{action} {value['share']:.2f} [{value['low']:.2f}, {value['high']:.2f}]" for action, value in row["shares"].items())
        against = f"; TV vs {row['against']} {row['tv']:.2f} [{row['tv_low']:.2f}, {row['tv_high']:.2f}], permutation p {row['p_permutation']:.4f}" if "against" in row else ""
        cut = (
            f", cut at the output limit {row['truncated']} of {row['recorded']}, output tokens {row['output_tokens_mean']:.0f}"
            if row["recorded"] and row["output_tokens_mean"] is not None
            else ""
        )
        print(f"{row['cell']}: n {row['samples']}, entropy {row['entropy_bits']:.2f} bits{cut}{against}\n   {shares}")


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True, help="the cells (JSON, see above)")
    parser.add_argument("--out", type=Path, required=True, help="folder of the samples, one file each (relative to the repository: analysis/...)")
    parser.add_argument("--cells", nargs="+", help="only these cells, by name (default: all)")
    parser.add_argument("--concurrency", type=int, default=10, help="requests in flight per provider (default 10)")
    parser.add_argument("--check", action="store_true", help="print the plan (samples planned and left, the models, the output) and its problems, then exit; no calls")
    parser.add_argument("--json", action="store_true", help="with --check: print the plan as JSON")
    parser.add_argument("--job-report", type=Path, help="keep a report (plybench.report) of the cells with samples left while it works, in this JSON file")
    parser.add_argument("--dry-run", action="store_true", help="print the prompt of each cell's first sample, no calls")


async def run(args: argparse.Namespace) -> None:

    config = json.loads(args.config.read_text())
    cells = [cell for cell in read_cells(config) if args.cells is None or cell.name in args.cells]

    op = build_op(concurrency=args.concurrency)
    samples, replicates = int(config["samples"]), int(config.get("replicates", 1))
    first = int(config.get("first_seed", 0))
    if first and any(cell.plays for cell in cells):
        raise SystemExit("first_seed with played presses: the reference policies read the outcome numbers from seed 0")
    planned = [(cell, Draw(r, k, samples, replicates, first)) for cell in cells for r in range(replicates) for k in range(samples)]
    saved = stored.keys(args.out)
    left = [(cell, draw) for cell, draw in planned if "/".join(sample_parts(cell, draw)) not in saved]

    if args.check:
        problems = [problem for cell in cells for problem in problems_of(op, cell)]
        models = sorted({model.to_string() for cell in cells if cell.prompt is None for model in op.registry.player_config(cell.spec).params.models()})
        # a prompt cell's model is its own
        models = sorted(set(models) | {ModelConfig.from_string(cell.prompt.model).to_string() for cell in cells if cell.prompt is not None})
        # an LLM Apply's model too: its calls build the entries
        models = sorted(set(models) | {model for cell in cells if cell.writes is not None for model in [apply_model(cell.writes)] if model is not None})
        # the loop's Apply (mem-13), as a Writes of no lessons for apply_model
        loops = [Writes((), cell.loop.apply, None, cell.loop.scheduler) for cell in cells if cell.loop is not None and cell.loop.apply is not None]
        models = sorted(set(models) | {model for writes in loops for model in [apply_model(writes)] if model is not None})
        # the loop's loss (mem-14)
        models = sorted(set(models) | {model for cell in cells if cell.loop is not None and cell.loop.loss is not None for model in [loss_model(cell.loop.loss)] if model})
        plan_json = {"planned": len(planned), "remaining": len(left), "unit": "samples", "models": models, "outputs": [str(args.out)]}
        print(
            json.dumps(plan_json | {"problems": problems})
            if args.json
            else f"{len(left)} of {len(planned)} samples to ask, {len(cells)} cells, models {models}, into {args.out}; problems: {problems or 'none'}"
        )
        raise SystemExit(1 if problems else 0)

    if args.dry_run:
        echo = _EchoLLM()
        register_players(op.registry, cast(LLM, echo))
        register_run_history(op.registry, cast(LLM, echo))
        for cell in cells:
            # a sequential cell: games 1 to 3 of the first replicate, the earlier presses those of the echo, and the prompt of game 3
            earlier: list[Press] = []
            # llmrun's chain: the samples of the echo so far, as its games
            chain: list[dict[str, Any]] = []
            earned: list[str] = []
            # a built entry with the echo (an LLM Apply keeps the notes), not saved
            built = await build_entry(cast(LLM, echo), cell, cell.writes, args.out, save=False) if cell.writes is not None else None
            # a loop with an Apply (mem-13): each earned lesson written into the entry with the echo
            written: str | None = None
            # a loop with a loss (mem-14): the loss's prompt for the last move is shown too; the echo's lessons stay the oracle's
            judged: list[dict[str, Any]] = []
            shown = ""
            for sample in range(3 if cell.sequential else 1):
                entry = built if cell.writes is not None else written if cell.loop is not None and cell.loop.apply is not None else SEPARATOR.join(earned) or None
                draw = Draw(0, sample, samples, replicates, first)
                games = games_of(chain) if cell.run_history else None
                saved = await (prompt_once(cast(LLM, echo), cell, draw) if cell.prompt is not None else sample_once(op, cell, draw, earlier, entry, games))
                earlier.append((saved["action"], saved["outcome"]))
                chain.append(saved)
                if cell.loop is not None and cell.loop.loss is not None and saved["action"] is not None:
                    shown = loss_prompt(cast(LLM, echo), cell, saved, judged)
                    judged.append(saved)
                if saved.get("loop") is not None and saved["loop"]["earned"] is not None:
                    if cell.loop is not None and cell.loop.apply is not None:
                        written = (await write_loop_lesson(cast(LLM, echo), cell, draw, entry or "", saved["loop"]["earned"], len(earned)))[0] or None
                    earned.append(saved["loop"]["earned"])
            # a loop with a probe (mem-17) asks the probe last: the training prompt is the one before it
            probe = cell.loop is not None and cell.loop.probe is not None and cell.loop.entry
            print(f"\n== {cell.name}\n{echo.prompts[-2] if probe else echo.prompts[-1]}")
            if probe:
                print(f"\n-- the probe's prompt (the entry alone, not played)\n{echo.prompts[-1]}")
            if judged:
                print(f"\n-- the loss's prompt for its last move\n{shown}")
        return

    print(f"{len(cells)} cells, {len(left)} of {len(planned)} samples to ask", flush=True)
    if left:
        stored.start_run(args.out, args.config)
    done, failed = len(planned) - len(left), 0
    # the report's items: the cells with samples left now; its tables cost a bootstrap per cell, so it is written at most every REPORT_INTERVAL seconds
    open_cells = [cell for cell in cells if any(other is cell for other, _ in left)]
    report_file = (
        ReportFile(args.job_report, lambda: report(open_cells, args.out, config["baseline"], samples * replicates, samples, replicates), REPORT_INTERVAL)
        if args.job_report is not None
        else None
    )
    if report_file is not None:
        report_file.write()

    # the built entries of the cells with samples left, before any sample (an LLM Apply's calls; a saved entry is read back)
    entries: dict[str, str] = {}

    async def build(cell: Cell, writes: Writes) -> None:
        entries[cell.name] = await build_entry(op.llm, cell, writes, args.out)

    await asyncio.gather(*(build(cell, cell.writes) for cell in open_cells if cell.writes is not None))
    if entries:
        print(f"{len(entries)} entries built or read back", flush=True)

    async def one(cell: Cell, draw: Draw) -> bool:
        nonlocal done, failed
        try:
            write = None
            if cell.writes is not None:
                entry = entries[cell.name]
            elif cell.loop is not None and cell.loop.apply is not None:
                # the loop's Apply writes the lesson the round before earned (mem-13); the write is saved with this sample
                entry, write = await loop_written_entry(op.llm, args.out, cell, draw)
            else:
                entry = loop_entry(args.out, cell, draw)
            saved = await sample_once(op, cell, draw, earlier_presses(args.out, cell, draw), entry, earlier_games(args.out, cell, draw))
            if write is not None:
                saved["loop"]["write"] = write
            if cell.loop is not None and cell.loop.loss is not None and saved["action"] is not None:
                # the loop's loss judges the move (mem-14); its lesson, or none, is what the move earns in place of the oracle's
                chain = [read_sample(args.out, cell, draw.at(k)) for k in range(draw.sample)]
                judged = await judge_loop_move(op.llm, cell, draw, saved, chain)
                saved["loop"] |= {"earned": judged["lesson"], "lie": False, "judged": judged}
        except Exception as error:
            # left unsaved, so a run again asks it again; the run ends with an error once the others are done
            failed += 1
            print(f"warning: {cell.name}, replicate {draw.replicate}, sample {draw.sample}: {type(error).__name__}: {error}", flush=True)
            return False
        stored.put(args.out, saved, *sample_parts(cell, draw))
        done += 1
        print(f"progress: {done}/{len(planned)}", flush=True)
        if report_file is not None:
            report_file.changed()
        return True

    async def in_order(cell: Cell, draws: list[Draw]) -> None:
        # the samples of one replicate in order; a failure stops it, as the later games would see a history with a gap
        for draw in draws:
            if not await one(cell, draw):
                return

    chains: dict[tuple[Cell, int], list[Draw]] = {}
    for cell, draw in left:
        if cell.sequential:
            chains.setdefault((cell, draw.replicate), []).append(draw)
    tasks = [one(cell, draw) for cell, draw in left if not cell.sequential]
    tasks += [in_order(cell, draws) for (cell, _), draws in chains.items()]

    completed = False
    try:
        await asyncio.gather(*tasks)
        completed = True
    finally:
        if report_file is not None:
            report_file.close(finished=completed and failed == 0)
    print_tables(status(cells, args.out, config["baseline"]))
    if failed:
        raise SystemExit(f"{failed} samples failed; run the same command again to ask them")
