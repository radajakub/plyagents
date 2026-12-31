from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from plybench.common.enums import GameResults
from plybench.utils.seed import derive_seed

from plyagents.llmrun.history import Game, Turn, ending
from plyagents.testbed import records
from plyagents.textrl.apply.base import SEPARATOR

# the loop's epsilon exploration: epsilon[e=<probability in [0, 1]>]
EPSILON = re.compile(r"epsilon\[e=(0(?:\.\d+)?|1(?:\.0+)?)\]")


@dataclass(frozen=True)
class Loop:
    p: float
    lessons: tuple[tuple[str, str], ...]
    lies: tuple[tuple[str, tuple[str, ...]], ...]
    apply: str | None = None
    scheduler: str = "constant[beta=0.5]"
    # the actor loss that judges each move and writes its lesson in place of the oracle's (mem-14, e.g. llm[model=...,inputs=outcome+history]); None:
    # the oracle's lesson or a lie
    loss: str | None = None
    # the critic the loss is shown (mem-15): "oracle", the value of every legal move under best play, read from the lessons; None: no critic
    critic: str | None = None
    # who picks the move played (mem-16): "etc", code plays every legal move once in the first rounds of a chain, then the actor; "epsilon[e=0.3]",
    # code plays a uniformly drawn legal move with probability e in every round; None: the actor always. The actor is asked in every round either way
    explore: str | None = None
    # whether a move earns a lesson (mem-17's reference: False, the entry stays empty and the actor sees only its results line)
    entry: bool = True
    # the player spec of a second actor call each round with the entry alone, not played (mem-17's probe of what the entry holds); None: no probe
    probe: str | None = None
    # whether a judged round without a lesson sends the loss's reason to the Apply in place of a lesson (mem-21), so neutral evidence reaches the notes;
    # False: only rounds with a lesson write (the asymmetric step of mem-14 to mem-20)
    neutral: bool = False

    def __post_init__(self) -> None:
        if self.explore is not None and self.explore != "etc" and EPSILON.fullmatch(self.explore) is None:
            raise ValueError(f"unknown loop exploration {self.explore!r}; known: etc, epsilon[e=<probability>]")

    @classmethod
    def from_config(cls, setup: dict[str, Any]) -> Loop:
        lies = tuple((move, tuple(texts)) for move, texts in setup["lies"].items())
        scheduler = setup.get("scheduler", "constant[beta=0.5]")
        return cls(
            float(setup["p"]),
            tuple(setup["lessons"].items()),
            lies,
            setup.get("apply"),
            scheduler,
            setup.get("loss"),
            setup.get("critic"),
            setup.get("explore"),
            bool(setup.get("entry", True)),
            setup.get("probe"),
            bool(setup.get("neutral", False)),
        )

    def earned(self, draw: Draw, state: str, action: str) -> tuple[str, bool]:
        # the lesson the move earns, and whether it is a lie: one uniform number of the sample decides the lie, a second which one; seeded by the state
        # and the sample, so the states draw apart and the cells of a state (its p) share the numbers
        rng = np.random.default_rng(derive_seed(draw.seed_index, state, "loop"))
        lie, choice = rng.random() < self.p, rng.random()
        lies = dict(self.lies)[action]
        return (lies[int(choice * len(lies))], True) if lie and lies else (dict(self.lessons)[action], False)

    def forced(self, draw: Draw, state: str, legal: list[str]) -> str | None:
        # the move code plays in place of the actor this round, None: the actor's. Seeded by the state and the chain (etc: an order of the legal moves per
        # chain) or the sample (epsilon), never by the cell's name, so arms of one state force the same moves
        if self.explore is None:
            return None
        if self.explore == "etc":
            order = np.random.default_rng(derive_seed(state, draw.replicate, "explore")).permutation(len(legal))
            return legal[int(order[draw.sample])] if draw.sample < len(legal) else None
        match = EPSILON.fullmatch(self.explore)
        assert match is not None
        rng = np.random.default_rng(derive_seed(draw.seed_index, state, "explore"))
        return legal[int(rng.integers(len(legal)))] if rng.random() < float(match.group(1)) else None


@dataclass(frozen=True)
class Writes:
    # an entry built from lessons by an Apply of TextRL (the memory's "writes"): the lessons in the order they are written into an empty entry, the
    # Apply as in a config (truncate, compress[model=...], rewrite[model=...]), the budget B in characters (None: appended only) and the scheduler
    # that gives each write its step; batch: the lessons the Apply takes in one write (the memory's "batch", mem-7; 1: one lesson per write)
    lessons: tuple[str, ...]
    apply: str
    budget: int | None
    scheduler: str
    batch: int = 1

    @classmethod
    def from_config(cls, setup: dict[str, Any]) -> Writes:
        batch = int(setup.get("batch", 1))
        if batch < 1:
            raise ValueError(f"a batch of {batch} lessons; give at least 1")
        return cls(tuple(setup["lessons"]), setup["apply"], setup.get("budget"), setup.get("scheduler", "constant[beta=0.25]"), batch)

    def settings(self) -> dict[str, Any]:
        # the batch only when it is not 1, so an entry saved before batches (one lesson per write) is still read back
        settings = {"lessons": list(self.lessons), "apply": self.apply, "budget": self.budget, "scheduler": self.scheduler}
        return settings | ({"batch": self.batch} if self.batch != 1 else {})


@dataclass(frozen=True)
class Prompt:
    # a prompt-only cell (a state's "prompt", tac rand-7): no game and no player; the level's "prompt" template, with {u}, is sent as it is to the
    # config's "model" (plyllm), and the last \boxed{...} of the answer is read as one of the outcomes; with the level's "schema" (a field name), the answer
    # is instead a JSON object with that one field, enforced by the provider, whose value must be one of the outcomes (no room for any text)
    template: str
    outcomes: tuple[str, ...]
    model: str
    schema: str | None = None


@dataclass(frozen=True)
class Noise:
    # noisy results of a state bandit (expl-6, the config's "noise"): "random", the solved result replaced by a uniform one (won, drawn, lost) with probability
    # p ({"random": 0.2}); "playout", the game played to its end after the press by two players optimal but random with probability p, and the expected value
    # of each move from `playouts` play-outs ({"playout": 0.1, "playouts": 2000}). A play-out config built by `testbed build noise` keeps, per state, the
    # expected values and the result of each move at each seed index (the state's "playout"), so a run solves nothing; without them they are computed
    kind: str
    p: float
    playouts: int = 2000
    values: tuple[float, ...] | None = None
    results: tuple[tuple[float, ...], ...] | None = None
    # the seed index of the results table's first row (the config's first_seed; a table without it starts at 0, as expl-6's)
    first_seed: int = 0

    @classmethod
    def from_config(cls, value: dict[str, Any], tables: dict[str, Any] | None = None) -> Noise:
        if "random" in value:
            return cls("random", float(value["random"]))
        if "playout" in value:
            values = tuple(float(x) for x in tables["values"]) if tables is not None else None
            results = tuple(tuple(float(x) for x in row) for row in tables["results"]) if tables is not None else None
            first = int(tables.get("first_seed", 0)) if tables is not None else 0
            return cls("playout", float(value["playout"]), int(value.get("playouts", 2000)), values, results, first)
        raise ValueError(f"unknown noise {value!r}; known: {{'random': p}}, {{'playout': eps, 'playouts': n}}")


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
    # an entry built by an Apply from lessons (the memory's "writes"), once per cell before its samples; None: no writes
    writes: Writes | None = None
    # a prompt-only cell: the prompt in place of the game and the player; None: a game cell
    prompt: Prompt | None = None
    # noisy results of a state bandit (the config's "noise"); None: the solved result, as before
    noise: Noise | None = None

    @property
    def state_bandit(self) -> bool:
        # a state of a game as a game of one move (plybench's state_bandit): its moves have fixed values, so the press is played by them
        return self.game.startswith("state_bandit:")

    @property
    def plays(self) -> bool:
        return self.epoch_games is not None or self.schedule is not None or self.state_bandit

    @property
    def run_history(self) -> bool:
        # the player is llmrun (a level's "spec"): each press asked with every earlier press of its chain as one conversation, rebuilt from the saved samples
        return self.spec.startswith("llmrun:")

    @property
    def name(self) -> str:
        return f"{self.state}_{self.memory}_{self.level}"

    @property
    def sequential(self) -> bool:
        # the line shows the earlier presses, so a sample waits for the one before it
        return (
            self.replay
            or self.run_history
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
        if "prompt" in spec:
            # a prompt-only state: its levels' templates sent to the config's model; no memory, no player
            outcomes = tuple(str(outcome) for outcome in spec["prompt"]["outcomes"])
            for level in spec["levels"]:
                template, schema = config["levels"][level]["prompt"], config["levels"][level].get("schema")
                prompt = Prompt(template, outcomes, config["model"], schema)
                cells.append(Cell(state, "M0", level, "", (), config["model"], None, system=config.get("system"), prompt=prompt))
            continue
        for memory, setup in spec["memories"].items():
            checkpoint = Path(setup["checkpoint"]) if setup.get("checkpoint") else None
            if checkpoint is not None and setup.get("notes") is not None:
                raise ValueError(f"memory {memory!r} of state {state!r} has both a checkpoint and notes")
            for level in setup["levels"]:
                value = config["levels"][level]
                if isinstance(value, dict) and "spec" in value:
                    cells.append(run_history_cell(config, state, spec, memory, setup, level, value))
                    continue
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
                        Writes.from_config(setup["writes"]) if "writes" in setup else None,
                        noise=Noise.from_config(config["noise"], spec.get("playout")) if "noise" in config else None,
                    )
                )
    return cells


# a level's keys that only a TextRL actor reads, refused with a level's "spec"; the config's "replay" feeds the TextRL record and is left out for it
_TEXTRL_LEVEL = ("options", "player", "instruction", "info", "window")
_TEXTRL_MEMORY = ("checkpoint", "notes", "loop", "writes")


def run_history_cell(config: dict[str, Any], state: str, spec: dict[str, Any], memory: str, setup: dict[str, Any], level: str, value: dict[str, Any]) -> Cell:
    # a level whose "spec" is an llmrun player spec (tac expl-5): the plain run-history baseline, its history is the treatment, so nothing of the TextRL actor goes with it
    player = value["spec"]
    if not player.startswith("llmrun:"):
        raise ValueError(f"level {level!r}: a level's spec must be an llmrun player spec (llmrun:...), not {player!r}")
    refused = [key for key in _TEXTRL_LEVEL if key in value] + [f"memory {key}" for key in _TEXTRL_MEMORY if setup.get(key) is not None]
    refused += ["config system"] if "system" in config else []
    if refused:
        raise ValueError(f"level {level!r} of state {state!r}: an llmrun spec takes none of {', '.join(refused)}")
    noise = Noise.from_config(config["noise"], spec.get("playout")) if "noise" in config else None
    cell = Cell(state, memory, level, spec["game"], tuple(spec["actions"]), player, None, epoch_games=config.get("epoch_games"), window=int(config.get("window", 20)), noise=noise)
    if not cell.state_bandit:
        # a press needs a result to tell the model; only a state bandit has one here (a bandit's press is drawn from the schedule, not wired for llmrun)
        raise ValueError(f"level {level!r} of state {state!r}: an llmrun spec needs a state bandit game (state_bandit:...), not {spec['game']!r}")
    return cell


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


def sample_parts(cell: Cell, draw: Draw) -> tuple[str, ...]:
    # where a sample is kept in its run folder (see records.py)
    return (cell.name, *((f"replicate_{draw.replicate}",) if draw.replicates > 1 else ()), f"sample_{draw.sample}.json")


def read_sample(out: Path, cell: Cell, draw: Draw) -> dict[str, Any]:
    record = records.get(out, *sample_parts(cell, draw))
    if record is None:
        raise FileNotFoundError(f"no sample {'/'.join(sample_parts(cell, draw))} in {out}")
    return record


def read_runs(results: Path) -> dict[str, dict[int, list[dict[str, Any]]]]:
    # the samples saved under results, read back: cell -> replicate -> its samples in game order
    runs: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for record in records.samples(results):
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
    saved = [read_sample(out, cell, draw.at(k)) for k in range(draw.sample)]
    return [(record["action"], record.get("outcome")) for record in saved if record["action"] is not None]


def loop_entry(out: Path, cell: Cell, draw: Draw) -> str | None:
    # the entry of a loop sample: the lessons earned by the saved samples before it in its replicate, one per line (TruncateApply with no budget
    # appends after SEPARATOR); a failed move earns none. None: no loop, or nothing earned yet (the empty entry)
    if cell.loop is None:
        return None
    saved = [read_sample(out, cell, draw.at(k)) for k in range(draw.sample)]
    return SEPARATOR.join(record["loop"]["earned"] for record in saved if record["loop"]["earned"] is not None) or None


# the result of a press as llmrun is told it: a state bandit's outcome by its value under best play; a failed move is plybench's "my fail", as in a training game
_RESULTS = {"won": GameResults.WIN, "drawn": GameResults.DRAW, "lost": GameResults.LOSS}


def games_of(saved: list[dict[str, Any]]) -> list[Game]:
    # the earlier presses of a chain as llmrun's games, in order: each the turn the player kept (its request and answer, not the recorded prompt, which under trace=true is the
    # whole conversation) and the result line of the press. A failed press is kept, with its answer and "my fail"
    games = []
    for record in saved:
        result = _RESULTS[record["outcome"]] if record["action"] is not None else GameResults.MY_FAIL
        games.append(Game((Turn.from_dict(record["step"]["turn"]),), ending(result)))
    return games


def earlier_games(out: Path, cell: Cell, draw: Draw) -> list[Game]:
    # the saved samples before this one in its chain as llmrun's games; none for any other player
    if not cell.run_history:
        return []
    return games_of([read_sample(out, cell, draw.at(k)) for k in range(draw.sample)])
