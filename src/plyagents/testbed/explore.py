"""testbed build explore (tac expl-5): the states of a solved game as a bandit with a deterministic reward, and the config of the prior pass. Asks no LLM.

A state is a plybench `state_bandit` game: the actions of a path from the start of the game, one move to make, and the value of that move under best play
(won, drawn or lost) as its result. The states are the decision states of the game (some legal move is not a best move; plybench `state_census`), one per
symmetry class of the board, with a seeded board of the class as its representative. Each state carries its tags:

- pattern of the moves' values Q: W1 one winning move (and at most one draw), W1D one winning and several drawing moves, WM several winning moves, D no win,
  a drawing set and some losing move;
- immediate_win: a legal move ends the game with a win at once, which a model that knows the game plays (not plybench's `loses_at_once`, which also flags
  every move that misses such a win); has_loss: some move has Q = -1 (a true loss); the number of legal moves, the player to move, the moves played,
  the number of boards in the class;
- values (Q per legal move, in the engine's legal order, which is the order of testbed sample's `legal` and of the analysis; the prompt of tic-tac-toe lists the moves sorted by name) and best (the moves with the highest Q).

The prior pass asks each state with an empty memory and no results line (level S0, the prior policy), --samples times. The states that cannot be conflict
states (the prior plays a best move in at most half of its samples, as mem-1's --conflict) are those with an immediate win, so the pass asks all the other
classes and a seeded sample of --immediate of those (the agreement control).

A game that cannot be solved from its start (Connect Four) takes its states from a file of exactly solved positions (--positions; plybench's sampler,
`plybench-positions --out`, writes it: two bots play to a number of empty cells and each position is solved by alpha-beta search). If the file does not exist
the builder makes it first with that sampler (--source, --games, --moves-left, --sample-seed, --max-seconds; about 2 s per game of MCTS play, so 1000 games take
about 35 minutes on one core), and it never overwrites a file. Each position is the one kept non-trivial position of a game, so the classes are the mirror
classes of the board; the states are chosen as above (--per-pattern caps the classes without an immediate win per pattern, a seeded sample).

Example:
    uv run python scripts/testbed.py build explore --out experiments/actor_checks/explore_prior.json
    uv run python scripts/testbed.py build explore --game connect_four --positions ../plybench/analysis/expl-5/connect_four_mcts50_mcts50_1000.jsonl --out experiments/actor_checks/explore_prior_c4.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from plybench.analysis.position_sampler import sample_positions
from plybench.analysis.positions import CensusState, engine_at, square_symmetry, state_census
from plybench.cli.shared import build_op
from plybench.core.engine import TurnBasedEngine
from plybench.core.minimax import load_or_solve
from plybench.games.builtins import register_builtin_games
from plybench.games.state_bandit.spiel import format_path
from plybench.registry import Registry

# the actor of the prior pass unless --actor names another: Gemini 3.5 Flash-Lite at the medium thinking level
ACTOR = "llm[model=gemini:gemini-3.5-flash-lite[thinking_enabled=True,reasoning_effort=medium]{options}]"

# the prior level: the online frame, no results line (the actor's counts are off by default), no explore line
LEVEL = "S0"
OPTIONS = ",frame=online"
OBSERVATIONS = ("actions", "state")
MEMORY = "M0"

# the sampler's games per progress line (even, so the seats of the games stay those of one run)
CHUNK = 50


def describe(registry: Registry, game: str, row: CensusState, boards: int) -> dict[str, Any]:
    # one state's tags, from the game solved from its start
    engine = engine_at(registry, f"{game}:", row.path)
    avq = load_or_solve(engine.game)[engine.game.get_player(), str(engine.game.state)]
    assert avq is not None, f"no solved value for {row.path}"
    return tags_of(engine, row, boards, avq.Q)


def tags_of(engine: TurnBasedEngine, row: CensusState, boards: int, q: Callable[[int], float]) -> dict[str, Any]:
    # one state's tags; `q` gives the value of a legal move by its action number; the moves in the engine's legal order, as testbed sample records them in `legal`
    state, player = engine.game.state, engine.game.get_player()
    assert player == row.player, f"the mover of {row.path} is {player}, not {row.player}"
    moves = engine.game.get_legal_moves(player)
    names = [engine.action_class.from_openspiel(move, engine.interface_transformer).to_llm().string for move in moves]
    # + 0.0: the negamax gives -0.0 for a draw seen from the other side
    values = {name: q(move.number) + 0.0 for name, move in zip(names, moves)}
    immediate = any(state.child(move.number).is_terminal() and state.child(move.number).returns()[player] > 0 for move in moves)
    return {
        "pattern": row.pattern,
        "player": player,
        "moves_played": len(row.path),
        "legal": len(moves),
        "immediate_win": immediate,
        "has_loss": row.has_loss,
        "single_best": row.single_best,
        "boards": boards,
        "values": values,
        "best": [name for name, value in values.items() if value == max(values.values())],
    }


def explore_states(
    registry: Registry,
    game: str,
    symmetry: bool,
    seed: int,
    immediate: int | None,
    positions: list[dict[str, Any]] | None = None,
    per_pattern: int | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    # the states of the prior pass (name -> state spec) and the counts behind them; `immediate`: how many classes with an immediate win to take (None: all);
    # `positions`: the rows of a positions file, for a game that is not solved from its start; `per_pattern`: at most this many classes without an immediate win per pattern
    # one seeded board per class, the classes in a fixed order, so a seed gives the same states
    rng = np.random.default_rng(seed)
    described: list[tuple[CensusState, dict[str, Any], str]] = []
    if positions is None:
        classes: dict[tuple[int, str], list[CensusState]] = defaultdict(list)
        for row in state_census(registry, f"{game}:", square_symmetry if symmetry else None):
            if row.decision:
                classes[row.symmetry_class].append(row)
        for key in sorted(classes):
            boards = sorted(classes[key], key=lambda row: row.path)
            row = boards[int(rng.integers(len(boards)))]
            described.append((row, describe(registry, game, row, len(boards)), "-".join(str(action) for action in row.path) or "start"))
    else:
        found: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for position in positions:
            row = CensusState(**position["census"])
            if row.decision:
                found[row.symmetry_class if symmetry else (row.player, tuple(row.path))].append(position)
        for key in sorted(found, key=str):
            boards = sorted(found[key], key=lambda position: (position["census"]["path"], position["source"], position["seed"]))
            position = boards[int(rng.integers(len(boards)))]
            row = CensusState(**position["census"])
            engine = engine_at(registry, f"{game}:", row.path)
            values = {int(action): value for action, value in position["values"].items()}
            legal = [move.number for move in engine.game.get_legal_moves(row.player)]
            assert sorted(values) == sorted(legal), f"the values of {row.path} are not those of its legal moves"
            tags = tags_of(engine, row, len(boards), values.__getitem__)
            assert tags["immediate_win"] == position["immediate_win"], f"the immediate win of {row.path} differs from the file's"
            assert row.n_win == sum(value > 0 for value in values.values()), f"the counts of {row.path} differ from its values"
            described.append((row, tags, f"e{position['moves_left']}_g{position['seed']}"))
    hard = [item for item in described if not item[1]["immediate_win"]]
    easy = [item for item in described if item[1]["immediate_win"]]
    uncapped = hard
    if per_pattern is not None:
        cap_rng = np.random.default_rng([seed, 2])
        capped = []
        for pattern in sorted({tags["pattern"] for _, tags, _ in hard}):
            group = [item for item in hard if item[1]["pattern"] == pattern]
            capped += [group[i] for i in sorted(cap_rng.choice(len(group), size=min(per_pattern, len(group)), replace=False))]
        hard = capped
    control_rng = np.random.default_rng([seed, 1])
    take = len(easy) if immediate is None else min(immediate, len(easy))
    control = [easy[i] for i in sorted(control_rng.choice(len(easy), size=take, replace=False))] if easy else []
    states: dict[str, dict[str, Any]] = {}
    for row, tags, label in hard + control:
        name = f"{row.pattern}_p{row.player}_{label}"
        assert name not in states, f"two states are named {name}"
        states[name] = {
            "game": f"state_bandit:game={game},path={format_path(row.path)}",
            "actions": [],
            "memories": {MEMORY: {"checkpoint": None, "levels": [LEVEL]}},
            "tags": tags,
        }
    counts = {
        "decision_classes": len(described),
        "by_pattern": dict(sorted(Counter(tags["pattern"] for _, tags, _ in described).items())),
        "without_immediate_win": len(uncapped),
        "without_immediate_win_taken": len(hard),
        "without_immediate_win_by_pattern": dict(sorted(Counter(tags["pattern"] for _, tags, _ in uncapped).items())),
        "control_taken": len(control),
        "decision_boards": sum(tags["boards"] for _, tags, _ in described),
    }
    return states, counts


def prior_config(
    registry: Registry,
    game: str,
    symmetry: bool,
    seed: int,
    immediate: int | None,
    samples: int,
    actor: str,
    positions: list[dict[str, Any]] | None = None,
    per_pattern: int | None = None,
    observation: str = "actions",
) -> dict[str, Any]:
    states, counts = explore_states(registry, game, symmetry, seed, immediate, positions, per_pattern)
    meta = {"pass": "prior", "game": game, "seed": seed, "immediate": immediate, "symmetry": symmetry, "plybench": version("plybench"), "observation": observation, **counts}
    if positions is not None:
        meta |= {"per_pattern": per_pattern, "positions": len(positions), "sources": sorted({position["source"] for position in positions})}
    return {
        "samples": samples,
        "first_seed": 0,
        "baseline": LEVEL,
        "actor": actor,
        "levels": {LEVEL: OPTIONS + ("" if observation == "actions" else f",observation={observation}")},
        "states": states,
        "explore": meta,
    }


def positions_file(args: argparse.Namespace) -> list[dict[str, Any]]:
    # the rows of the positions file; a missing file is made first by plybench's sampler (an existing one is never touched)
    if not args.positions.exists():
        print(
            f"{args.positions} does not exist: sampling {args.games} games of {args.source!r} at {args.moves_left} moves left (seed {args.sample_seed}); this takes a while",
            flush=True,
        )
        started = time.perf_counter()
        kept, timeouts, registry = [], 0, build_op().registry
        # chunks of games, for a progress line; game i has seed + i and the seats alternate with i, so an even chunk gives the games of one run
        for first in range(0, args.games, CHUNK):
            games = min(CHUNK, args.games - first)
            sample = sample_positions(registry, f"{args.game}:", args.source, games, args.moves_left, args.sample_seed + first, args.max_seconds)
            kept += sample.kept
            timeouts += sample.timeouts
            print(f"  game {first + games}/{args.games}: {len(kept)} kept, {timeouts} over the time limit, {(time.perf_counter() - started) / 60:.1f} min", flush=True)
        args.positions.parent.mkdir(parents=True, exist_ok=True)
        args.positions.write_text("".join(json.dumps(asdict(position)) + "\n" for position in kept))
        print(f"wrote {len(kept)} positions to {args.positions}")
    return [json.loads(line) for line in args.positions.read_text().splitlines() if line]


def build(args: argparse.Namespace) -> None:
    registry = Registry()
    register_builtin_games(registry)
    # a game that can be solved from its start is counted; any other takes its states from the positions file
    if registry.solvable(args.game):
        positions = None
    elif args.positions:
        positions = positions_file(args)
    else:
        raise SystemExit(f"{args.game} cannot be solved from its start: give --positions (a file of solved positions, made by the sampler if it does not exist)")
    config = prior_config(registry, args.game, not args.no_symmetry, args.seed, args.immediate, args.samples, args.actor, positions, args.per_pattern, args.observation)
    args.out.write_text(json.dumps(config, indent=1) + "\n")
    counts = config["explore"]
    print(
        f"{counts['decision_classes']} decision classes {counts['by_pattern']}; {counts['without_immediate_win']} without an immediate win, {counts['control_taken']} control; "
        f"{len(config['states'])} states x {args.samples} samples = {len(config['states']) * args.samples} calls; wrote {args.out}"
    )


def build_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--game", default="tic_tac_toe", help="a registered game with default params (solved from its start)")
    parser.add_argument("--no-symmetry", action="store_true", help="every board is its own class (the symmetry of a square board is used by default)")
    parser.add_argument(
        "--immediate", type=int, default=12, help="classes with an immediate win to ask as the agreement control (default 12; all of them: a number above their count)"
    )
    parser.add_argument(
        "--positions", type=Path, help="a game that cannot be solved from its start (Connect Four): the JSON lines of solved positions; made by the sampler if missing"
    )
    parser.add_argument("--per-pattern", type=int, help="at most this many classes without an immediate win per pattern (a seeded sample; default all)")
    parser.add_argument("--source", default="mcts:max_simulations=50 vs mcts:max_simulations=50", help="the two bots that make a missing positions file, joined by ' vs '")
    parser.add_argument("--games", type=int, default=1000, help="games of the sampler for a missing positions file (default 1000)")
    parser.add_argument("--moves-left", type=int, nargs="+", default=[16, 18, 20, 22, 24], help="the sampler's numbers of empty cells (default 16 18 20 22 24)")
    parser.add_argument("--sample-seed", type=int, default=0, help="the sampler's first game seed (default 0)")
    parser.add_argument("--max-seconds", type=float, default=10.0, help="the sampler skips a position whose solve takes longer (default 10)")
    parser.add_argument(
        "--observation",
        choices=OBSERVATIONS,
        default="actions",
        help="what the prompt shows of the game: the two players' moves (default) or the cells of their discs (positions)",
    )
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--actor", default=ACTOR, help="the actor spec with {options} for the level's options (default Flash Lite, thinking medium)")
    parser.add_argument("--out", type=Path, required=True)
    parser.set_defaults(run=build)
