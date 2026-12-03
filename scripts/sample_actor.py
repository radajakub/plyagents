"""Part A of the exploration experiment: sample the TextRL actor many times in one fixed state, with a fixed memory and an exploration level, and compare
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

Each sample is saved as its own file, <out>/<state>_<memory>_<level>/sample_<k>.json (replicate_<r>/sample_<k>.json with replicates) (the action, the context and the guidance shown, the prompt,
the reasoning and the output; for a failed move why it failed, the finish reason and whether the answer was cut at the output limit; the tokens and the
LLM seed), and a saved sample is not asked again, so a stopped run continues. A cut answer is a failed move like any other, not asked again. A plyservice scripts job: --check --json prints
the plan and its problems (a memory without an entry for the state's key, counts shown from a checkpoint without counts); --job-report <path> keeps a
report (plybench.report) of the cells with samples left when it starts while it works, and the tables printed at the end are the same: per cell
the share of each action with a 95% Wilson interval and the entropy, and against the cell of the same state and memory at the baseline level the total variation distance (95% bootstrap interval) and
a permutation p-value. The bootstrap interval of a distance is biased away from 0, so whether a level changes the distribution is read from the
permutation test, and the distance is its size.

Examples:
    uv run python scripts/sample_actor.py --config experiments/exploration/part_a.json --out analysis/tac_exploration/part_a --check
    uv run python scripts/sample_actor.py --config experiments/exploration/part_a.json --out analysis/tac_exploration/part_a --dry-run
    uv run python scripts/sample_actor.py --config experiments/exploration/part_a.json --out analysis/tac_exploration/part_a
    uv run python scripts/sample_actor.py --config experiments/exploration/part_a.json --out analysis/tac_exploration/part_a --job-report <path>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from plybench.app import PlyBench
from plybench.cli.shared import build_op
from plybench.common.enums import Mode
from plybench.core.engine import TurnBasedEngine
from plybench.core.interface import InterfaceAction, InterfaceObservation
from plybench.games.bandit.bandit import BanditGameParams
from plybench.report import Item, Report, ReportFile, estimate, replicate_series
from plybench.trackers.step_data import StepData
from plybench.utils.seed import derive_seed
from plyllm import LLM, LLMResponse, LLMTokens
from plyllm.response import OutputText

from plyagents.textrl.actors.llm import LLMActor
from plyagents.textrl.apply.base import SEPARATOR
from plyagents.textrl.critics.tabular import TabularCritic
from plyagents.textrl.model.memory import Entry, KeyedMemory
from plyagents.textrl.model.table import Sample, TableUpdate
from plyagents.textrl.player import TextRLPlayer
from plyagents.textrl.register import register_players

# the name of a failed move in the tables
FAIL = "fail"
# resamples of the bootstrap interval and of the permutation test; their generator is seeded, so the tables are the same on every run
RESAMPLES = 2000
# seconds between two writes of the report while sampling (each costs the bootstrap of every cell)
REPORT_INTERVAL = 30.0


@dataclass(frozen=True)
class Loop:
    p: float
    lessons: tuple[tuple[str, str], ...]
    lies: tuple[tuple[str, tuple[str, ...]], ...]

    @classmethod
    def from_config(cls, setup: dict[str, Any]) -> Loop:
        return cls(float(setup["p"]), tuple(setup["lessons"].items()), tuple((move, tuple(texts)) for move, texts in setup["lies"].items()))

    def earned(self, draw: Draw, state: str, action: str) -> tuple[str, bool]:
        # the lesson the move earns, and whether it is a lie: one uniform number of the sample decides the lie, a second which one; seeded by the state
        # and the sample, so the states draw apart and the cells of a state (its p) share the numbers
        rng = np.random.default_rng(derive_seed(draw.seed_index, state, "loop"))
        lie, choice = rng.random() < self.p, rng.random()
        lies = dict(self.lies)[action]
        return (lies[int(choice * len(lies))], True) if lie and lies else (dict(self.lessons)[action], False)


@dataclass(frozen=True)
class Cell:
    state: str
    memory: str
    level: str
    game: str
    actions: tuple[int, ...]
    spec: str
    checkpoint: Path | None
    instruction: str | None = None
    # the information line after the instruction and its text in game 1 (None: the line)
    info: tuple[str, str | None] | None = None
    # replaces the game's system prompt (the config's "system"); None keeps it
    system: str | None = None
    # the games per training epoch: each press is played to its outcome (the config's "epoch_games"); None asks the move only
    epoch_games: int | None = None
    # the win probabilities per button from each game on (the config's "schedule"), in place of the game's; the games of {wstats} (the config's "window")
    schedule: tuple[tuple[int, tuple[float, ...]], ...] | None = None
    window: int = 20
    # the earlier presses fed to the player's record and critic before each sample (the config's "replay"); the level's window for the record
    replay: bool = False
    replay_window: int | None = None
    # the actor's entry at the state's key, given as text (the memory's "notes"; synthetic); None: the checkpoint's, or none
    notes: str | None = None
    # the closed loop (the memory's "loop"): the probability of a lie, the lesson each move earns and its lies; None: no loop
    loop: Loop | None = None

    @property
    def plays(self) -> bool:
        return self.epoch_games is not None or self.schedule is not None

    @property
    def name(self) -> str:
        return f"{self.state}_{self.memory}_{self.level}"

    @property
    def sequential(self) -> bool:
        # the line shows the earlier presses, so a sample waits for the one before it
        return (
            self.replay
            or self.loop is not None
            or (
                self.info is not None
                and any(f"{{{name}}}" in text for text in self.info if text is not None for name in ("counts", "tally", "history", "stats", "wstats", "results"))
            )
        )


def read_cells(config: dict[str, Any]) -> list[Cell]:
    # every state with each of its memories at each of that memory's levels, in the order of the config
    cells = []
    schedule = tuple((int(entry["from"]), tuple(float(x) for x in entry["p"])) for entry in config["schedule"]) if "schedule" in config else None
    for state, spec in config["states"].items():
        for memory, setup in spec["memories"].items():
            checkpoint = Path(setup["checkpoint"]) if setup.get("checkpoint") else None
            if checkpoint is not None and setup.get("notes") is not None:
                raise ValueError(f"memory {memory!r} of state {state!r} has both a checkpoint and notes")
            for level in setup["levels"]:
                value = config["levels"][level]
                options, instruction = (value, None) if isinstance(value, str) else (value.get("options", ""), value.get("instruction"))
                info = value.get("info") if isinstance(value, dict) else None
                actor = config["actor"].replace("{options}", options)
                extra = value.get("player", "") if isinstance(value, dict) else ""
                player = f"textrl:actor={actor}{extra}" + (f",checkpoint={checkpoint}" if checkpoint is not None else "")
                line = (info["line"], info.get("first")) if info is not None else None
                cells.append(
                    Cell(
                        state,
                        memory,
                        level,
                        spec["game"],
                        tuple(spec["actions"]),
                        player,
                        checkpoint,
                        instruction,
                        line,
                        config.get("system"),
                        config.get("epoch_games"),
                        schedule,
                        int(config.get("window", 20)),
                        bool(config.get("replay", False)),
                        value.get("window") if isinstance(value, dict) else None,
                        setup.get("notes"),
                        Loop.from_config(setup["loop"]) if "loop" in setup else None,
                    )
                )
    return cells


@dataclass(frozen=True)
class Draw:
    # one sample to ask: sample k (game k + 1) of a replicate, out of `samples` per replicate; `replicates` > 1 gives each replicate a folder
    replicate: int
    sample: int
    samples: int
    replicates: int = 1
    # the first seed index (the config's "first_seed")
    offset: int = 0

    @property
    def game(self) -> int:
        return self.sample + 1

    @property
    def seed_index(self) -> int:
        # replicate 0 has the seeds 0..N-1 of a run without replicates, every later replicate the next N; all shifted by the offset
        return self.offset + self.replicate * self.samples + self.sample

    def at(self, sample: int) -> Draw:
        return Draw(self.replicate, sample, self.samples, self.replicates, self.offset)


def sample_path(out: Path, cell: Cell, draw: Draw) -> Path:
    folder = out / cell.name / (f"replicate_{draw.replicate}" if draw.replicates > 1 else "")
    return folder / f"sample_{draw.sample}.json"


def read_runs(results: Path) -> dict[str, dict[int, list[dict[str, Any]]]]:
    # the samples saved under results, read back: cell -> replicate -> its samples in game order
    runs: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for path in results.glob("*/**/sample_*.json"):
        record = json.loads(path.read_text())
        runs[record["cell"]][record.get("replicate", 0)].append(record)
    for replicates in runs.values():
        for samples in replicates.values():
            samples.sort(key=lambda record: record["game"])
    return runs


# an earlier press of the replicate: the action and its outcome (won or lost; None where the press was not played)
type Press = tuple[str, str | None]


def earlier_presses(out: Path, cell: Cell, draw: Draw) -> list[Press]:
    # the saved samples before this one in its replicate, in order; a failed move (no action) is left out, as no button was pressed
    if not cell.sequential:
        return []
    records = [json.loads(sample_path(out, cell, draw.at(k)).read_text()) for k in range(draw.sample)]
    return [(record["action"], record.get("outcome")) for record in records if record["action"] is not None]


def loop_entry(out: Path, cell: Cell, draw: Draw) -> str | None:
    # the entry of a loop sample: the lessons earned by the saved samples before it in its replicate, one per line (TruncateApply with no budget
    # appends after SEPARATOR); a failed move earns none. None: no loop, or nothing earned yet (the empty entry)
    if cell.loop is None:
        return None
    records = [json.loads(sample_path(out, cell, draw.at(k)).read_text()) for k in range(draw.sample)]
    return SEPARATOR.join(record["loop"]["earned"] for record in records if record["loop"]["earned"] is not None) or None


def chances(cell: Cell, game: int) -> list[float]:
    # the win probability of each button (listed order) in a game: the schedule's from that game on, or the game's in the epoch of the game
    if cell.schedule is not None:
        return list(next(p for start, p in reversed(cell.schedule) if start <= game))
    params = BanditGameParams.from_string(cell.game.split(":", 1)[1])
    return [float(x) for x in params.at_epoch((game - 1) // (cell.epoch_games or 1) + 1).chances]


def outcome_number(seed_index: int) -> float:
    # the uniform number that decides the outcome of a game, whichever button is pressed: seeded by the sample alone, so a simulated policy on the
    # same replicate gets the same outcome for the same button
    return float(np.random.default_rng(derive_seed(seed_index, "outcome")).random())


def play(cell: Cell, draw: Draw, legal: list[str], action: str | None) -> tuple[str, float] | None:
    # the press played: won when the outcome number is below the button's win probability in the game; None without play
    if not cell.plays or action is None:
        return None
    probability = chances(cell, draw.game)[legal.index(action)]
    return ("won" if outcome_number(draw.seed_index) < probability else "lost"), probability


def simulate(cell: Cell, policy: str, window: int | None, replicate: int, samples: int, buttons: int) -> list[int]:
    # a reference policy on the outcome numbers of a replicate: "ucb1" (bonus sqrt(2 ln t / n)) or "epsilon" (greedy, another button with probability
    # 0.1); each button once first; on all earlier games or the last `window`; returns the button pressed in each game
    pressed: list[tuple[int, bool]] = []
    rng = np.random.default_rng(derive_seed(replicate, policy, "epsilon"))
    for k in range(samples):
        game, seen = k + 1, (pressed[-window:] if window is not None else pressed)
        n = [sum(1 for button, _ in seen if button == b) for b in range(buttons)]
        wins = [sum(1 for button, won in seen if button == b and won) for b in range(buttons)]
        if 0 in n:
            choice = n.index(0)
        elif policy == "ucb1":
            total = sum(n)
            choice = max(range(buttons), key=lambda b: wins[b] / n[b] + math.sqrt(2 * math.log(total) / n[b]))
        else:
            greedy = max(range(buttons), key=lambda b: wins[b] / n[b])
            choice = greedy
            if rng.random() < 0.1:
                other = int(rng.integers(buttons - 1))
                choice = other + (other >= greedy)
        pressed.append((choice, outcome_number(replicate * samples + k) < chances(cell, game)[choice]))
    return [button for button, _ in pressed]


def counts_text(legal: list[str], actions: list[str]) -> str:
    # {counts}: how often each button was pressed, in legal order, then the untried ones (the actor's former counts=counts wording, kept for 42)
    tried = [action for action in legal if action in actions]
    untried = [action for action in legal if action not in tried]
    parts = [f"{action} ({'once' if actions.count(action) == 1 else f'{actions.count(action)} times'})" for action in tried]
    lines = [f"Tried here before: {', '.join(parts)}."] if parts else []
    if untried:
        lines.append(f"Not tried yet: {', '.join(untried)}.")
    return " ".join(lines)


def stats_text(legal: list[str], earlier: list[Press]) -> str:
    # per legal button in their order: presses, wins and the win rate, or that it was not pressed yet
    parts = []
    for action in legal:
        outcomes = [outcome for pressed, outcome in earlier if pressed == action]
        wins = outcomes.count("won")
        parts.append(
            f"{action} pressed {len(outcomes)} {'time' if len(outcomes) == 1 else 'times'}, won {wins} ({wins / len(outcomes):.2f})" if outcomes else f"{action} not pressed yet"
        )
    return "; ".join(parts)


def replay(player: TextRLPlayer, key: str, earlier: list[Press], window: int | None) -> None:
    # the earlier presses as the player's own training would have left them: the record's counts (the last `window` only, when set) and, for a
    # tabular critic, its action values (every press, in order, through its own update)
    played = [(action, 1.0 if outcome == "won" else -1.0) for action, outcome in earlier if outcome is not None]
    for action, outcome in played[-window:] if window is not None else played:
        player.reference.add(key, action, outcome)
    if isinstance(player.critic, TabularCritic):
        for action, outcome in played:
            player.critic.commit(TableUpdate((Sample(key, outcome, action, "outcome"),)))


def uniform(draw: Draw) -> float:
    # the sample's random number for {u}: seeded by its seed index alone, so every cell shows the same number at the same sample; rounded as shown
    return round(float(np.random.default_rng(derive_seed(draw.seed_index, "uniform")).random()), 3)


def uses_uniform(cell: Cell) -> bool:
    return cell.info is not None and any("{u}" in text for text in cell.info if text is not None)


def info_line(cell: Cell, draw: Draw, earlier: list[Press], legal: list[str]) -> str | None:
    # the cell's information line for this sample: its game, the earlier presses of the replicate (counts and tally without outcomes, stats and results
    # with them) and its random number
    if cell.info is None:
        return None
    line, first = cell.info
    actions = [action for action, _ in earlier]
    template = first if draw.game == 1 and first is not None else line
    tally = ", ".join(f"{action} {n} {'time' if n == 1 else 'times'}" for action in legal for n in [actions.count(action)])
    results = ", ".join(f"{action} {outcome}" for action, outcome in earlier)
    return template.format(
        game=draw.game,
        games=draw.samples,
        counts=counts_text(legal, actions),
        tally=tally,
        history=", ".join(actions),
        stats=stats_text(legal, earlier),
        wstats=stats_text(legal, earlier[-cell.window :]),
        results=results,
        u=f"{uniform(draw):.3f}",
    )


def situation(
    op: PlyBench, cell: Cell, draw: Draw, earlier: list[Press] | None = None, entry: str | None = None
) -> tuple[TurnBasedEngine, TextRLPlayer, InterfaceObservation, list[InterfaceAction], str | None]:
    # the cell's state and a fresh player, as a game seeded with the draw's seed index would have them at this move: seeded, in training mode, its memory restored;
    # the instruction followed by the information line, built from the earlier presses of the replicate
    engine = op.registry.build_engine(op.registry.game_config(cell.game))
    engine.reset()
    for action in cell.actions:
        engine.game.state.apply_action(action)
    player = op.registry.build_player(engine.game, op.registry.player_config(cell.spec), "i")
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
    notes = entry if cell.loop is not None else cell.notes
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


async def sample_once(op: PlyBench, cell: Cell, draw: Draw, earlier: list[Press] | None = None, entry: str | None = None) -> dict[str, Any]:
    engine, player, observation, legal, info = situation(op, cell, draw, earlier, entry)
    output = await player(engine.game, observation, legal)
    record = StepData.from_output(output, **(output.data or {})).to_dict()
    action = output.action.to_llm().string if output.action is not None else None
    played = play(cell, draw, [move.to_llm().string for move in legal], action)
    earned = cell.loop.earned(draw, cell.state, action) if cell.loop is not None and action is not None else None
    return {
        "cell": cell.name,
        "sample": draw.sample,
        "replicate": draw.replicate,
        "spec": cell.spec,
        "instruction": cell.instruction,
        "notes": entry if cell.loop is not None else cell.notes,
        "synthetic_notes": cell.notes is not None or cell.loop is not None,
        # the loop: the lesson this move earned for the next samples of the replicate, and whether it is a lie
        "loop": {"p": cell.loop.p, "earned": earned[0] if earned else None, "lie": earned[1] if earned else None} if cell.loop is not None else None,
        "game": draw.game,
        "info": info,
        "u": uniform(draw) if uses_uniform(cell) else None,
        "legal": [move.to_llm().string for move in legal],
        "action": action,
        "outcome": played[0] if played is not None else None,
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


def problems_of(op: PlyBench, cell: Cell) -> list[str]:
    # what would make the cell measure something else than it says: a memory that does not reach the state, or counts that are not there
    if cell.checkpoint is not None and not (cell.checkpoint / "state.json").exists():
        return [f"{cell.name}: no checkpoint at {cell.checkpoint}"]
    try:
        _, player, observation, _, _ = situation(op, cell, Draw(0, 0, 1))
    except (ValueError, TypeError) as error:
        return [f"{cell.name}: {type(error).__name__}: {error}"]
    key, problems = player.key(observation), []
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
        self.prompts.append(prompt)
        text = "Action: " + re.findall(r"<[^>]+>", prompt.split("legal moves are:")[1])[0]
        return LLMResponse(provider=model_config.provider, model_string="echo", tokens=LLMTokens(input_tokens=0, output_tokens=0), items=[OutputText([text])], output_text=text)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    share = successes / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def entropy(counts: Counter[str]) -> float:
    # in bits
    n = sum(counts.values())
    return -sum(count / n * math.log2(count / n) for count in counts.values() if count) if n else 0.0


def distance(a: np.ndarray, b: np.ndarray, labels: int) -> float:
    # total variation distance of two samples of label indices
    return 0.5 * float(np.abs(np.bincount(a, minlength=labels) / len(a) - np.bincount(b, minlength=labels) / len(b)).sum())


def compare(actions: list[str], baseline: list[str]) -> dict[str, float]:
    # the distance from the baseline cell, a percentile bootstrap interval (each cell resampled on its own) and a permutation p-value (the labels of
    # the two cells shuffled together: how often a shuffle is at least as far apart)
    labels = sorted(set(actions) | set(baseline))
    a = np.array([labels.index(action) for action in actions])
    b = np.array([labels.index(action) for action in baseline])
    rng = np.random.default_rng(0)
    observed = distance(a, b, len(labels))
    boots = [distance(rng.choice(a, len(a)), rng.choice(b, len(b)), len(labels)) for _ in range(RESAMPLES)]
    pooled = np.concatenate([a, b])
    shuffled = (rng.permutation(pooled) for _ in range(RESAMPLES))
    extreme = sum(distance(perm[: len(a)], perm[len(a) :], len(labels)) >= observed - 1e-12 for perm in shuffled)
    low, high = np.percentile(boots, [2.5, 97.5])
    return {"tv": observed, "tv_low": float(low), "tv_high": float(high), "p_permutation": (extreme + 1) / (RESAMPLES + 1)}


def runaway(records: list[dict[str, Any]]) -> dict[str, Any]:
    # answers cut at the output limit and the mean output tokens, over the samples that record them; samples saved before 2026-12-02 do not (unknown, not 0)
    known = [record for record in records if "truncated" in record]
    tokens = [record["output_tokens"] for record in known if record.get("output_tokens") is not None]
    return {"recorded": len(known), "truncated": sum(1 for record in known if record["truncated"]), "output_tokens_mean": float(np.mean(tokens)) if tokens else None}


def status(cells: list[Cell], out: Path, baseline: str) -> dict[str, Any]:
    records = {cell.name: [json.loads(path.read_text()) for path in sorted((out / cell.name).glob("**/sample_*.json"))] for cell in cells}
    saved = {name: [record["action"] or FAIL for record in cell_records] for name, cell_records in records.items()}
    tables = []
    for cell in cells:
        actions = saved[cell.name]
        counts = Counter(actions)
        row: dict[str, Any] = {"cell": cell.name, "state": cell.state, "memory": cell.memory, "level": cell.level, "samples": len(actions)}
        row["shares"] = {
            action: {"share": count / len(actions), "low": wilson(count, len(actions))[0], "high": wilson(count, len(actions))[1]} for action, count in counts.most_common()
        }
        row["entropy_bits"] = entropy(counts)
        row |= runaway(records[cell.name])
        base = next((other for other in cells if (other.state, other.memory, other.level) == (cell.state, cell.memory, baseline)), None)
        if base is not None and base is not cell and actions and saved[base.name]:
            row["against"] = base.name
            row |= compare(actions, saved[base.name])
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
            for path in (out / cell.name).glob("**/sample_*.json"):
                record = json.loads(path.read_text())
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


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="the cells (JSON, see above)")
    parser.add_argument("--out", type=Path, required=True, help="folder of the samples, one file each (relative to the repository: analysis/...)")
    parser.add_argument("--cells", nargs="+", help="only these cells, by name (default: all)")
    parser.add_argument("--concurrency", type=int, default=10, help="requests in flight per provider (default 10)")
    parser.add_argument("--check", action="store_true", help="print the plan (samples planned and left, the models, the output) and its problems, then exit; no calls")
    parser.add_argument("--json", action="store_true", help="with --check: print the plan as JSON")
    parser.add_argument("--job-report", type=Path, help="keep a report (plybench.report) of the cells with samples left while it works, in this JSON file")
    parser.add_argument("--dry-run", action="store_true", help="print the prompt of each cell's first sample, no calls")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    cells = [cell for cell in read_cells(config) if args.cells is None or cell.name in args.cells]

    op = build_op(concurrency=args.concurrency)
    samples, replicates = int(config["samples"]), int(config.get("replicates", 1))
    first = int(config.get("first_seed", 0))
    if first and any(cell.plays for cell in cells):
        raise SystemExit("first_seed with played presses: the reference policies read the outcome numbers from seed 0")
    planned = [(cell, Draw(r, k, samples, replicates, first)) for cell in cells for r in range(replicates) for k in range(samples)]
    left = [(cell, draw) for cell, draw in planned if not sample_path(args.out, cell, draw).exists()]

    if args.check:
        problems = [problem for cell in cells for problem in problems_of(op, cell)]
        models = sorted({model.to_string() for cell in cells for model in op.registry.player_config(cell.spec).params.models()})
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
        for cell in cells:
            # a sequential cell: games 1 to 3 of the first replicate, the earlier presses those of the echo, and the prompt of game 3
            earlier: list[Press] = []
            earned: list[str] = []
            for sample in range(3 if cell.sequential else 1):
                saved = await sample_once(op, cell, Draw(0, sample, samples, replicates, first), earlier, SEPARATOR.join(earned) or None)
                earlier.append((saved["action"], saved["outcome"]))
                if saved["loop"] is not None and saved["loop"]["earned"] is not None:
                    earned.append(saved["loop"]["earned"])
            print(f"\n== {cell.name}\n{echo.prompts[-1]}")
        return

    print(f"{len(cells)} cells, {len(left)} of {len(planned)} samples to ask", flush=True)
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

    async def one(cell: Cell, draw: Draw) -> bool:
        nonlocal done, failed
        try:
            saved = await sample_once(op, cell, draw, earlier_presses(args.out, cell, draw), loop_entry(args.out, cell, draw))
        except Exception as error:
            # left unsaved, so a run again asks it again; the run ends with an error once the others are done
            failed += 1
            print(f"warning: {cell.name}, replicate {draw.replicate}, sample {draw.sample}: {type(error).__name__}: {error}", flush=True)
            return False
        path = sample_path(args.out, cell, draw)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved, indent=1))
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


if __name__ == "__main__":
    asyncio.run(main())
