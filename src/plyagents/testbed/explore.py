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

Example:
    uv run python scripts/testbed.py build explore --out experiments/actor_checks/explore_prior.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from plybench.analysis.positions import CensusState, engine_at, square_symmetry, state_census
from plybench.core.minimax import load_or_solve
from plybench.games.builtins import register_builtin_games
from plybench.games.state_bandit.spiel import format_path
from plybench.registry import Registry

# the actor of the prior pass unless --actor names another: Gemini 3.5 Flash-Lite at the medium thinking level
ACTOR = "llm[model=gemini:gemini-3.5-flash-lite[thinking_enabled=True,reasoning_effort=medium]{options}]"

# the prior level: the online frame, no results line (the actor's counts are off by default), no explore line
LEVEL = "S0"
OPTIONS = ",frame=online"
MEMORY = "M0"


def describe(registry: Registry, game: str, row: CensusState, boards: int) -> dict[str, Any]:
    # one state's tags, from the solved game; the moves in the engine's legal order, as testbed sample records them in `legal`
    engine = engine_at(registry, f"{game}:", row.path)
    state, player = engine.game.state, engine.game.get_player()
    avq = load_or_solve(engine.game)[player, str(state)]
    assert avq is not None, f"no solved value for {row.path}"
    moves = engine.game.get_legal_moves(player)
    names = [engine.action_class.from_openspiel(move, engine.interface_transformer).to_llm().string for move in moves]
    # + 0.0: the negamax gives -0.0 for a draw seen from the other side
    values = {name: avq.Q(move.number) + 0.0 for name, move in zip(names, moves)}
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


def explore_states(registry: Registry, game: str, symmetry: bool, seed: int, immediate: int | None) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    # the states of the prior pass (name -> state spec) and the counts behind them; `immediate`: how many classes with an immediate win to take (None: all)
    rows = state_census(registry, f"{game}:", square_symmetry if symmetry else None)
    classes: dict[tuple[int, str], list[CensusState]] = defaultdict(list)
    for row in rows:
        if row.decision:
            classes[row.symmetry_class].append(row)
    # one seeded board per class, the classes in a fixed order, so a seed gives the same states
    rng = np.random.default_rng(seed)
    described: list[tuple[CensusState, dict[str, Any]]] = []
    for key in sorted(classes):
        boards = sorted(classes[key], key=lambda row: row.path)
        row = boards[int(rng.integers(len(boards)))]
        described.append((row, describe(registry, game, row, len(boards))))
    hard = [(row, tags) for row, tags in described if not tags["immediate_win"]]
    easy = [(row, tags) for row, tags in described if tags["immediate_win"]]
    control_rng = np.random.default_rng([seed, 1])
    take = len(easy) if immediate is None else min(immediate, len(easy))
    control = [easy[i] for i in sorted(control_rng.choice(len(easy), size=take, replace=False))] if easy else []
    states: dict[str, dict[str, Any]] = {}
    for row, tags in hard + control:
        name = f"{row.pattern}_p{row.player}_{'-'.join(str(action) for action in row.path) or 'start'}"
        states[name] = {
            "game": f"state_bandit:game={game},path={format_path(row.path)}",
            "actions": [],
            "memories": {MEMORY: {"checkpoint": None, "levels": [LEVEL]}},
            "tags": tags,
        }
    counts = {
        "decision_classes": len(described),
        "by_pattern": dict(sorted(Counter(tags["pattern"] for _, tags in described).items())),
        "without_immediate_win": len(hard),
        "without_immediate_win_by_pattern": dict(sorted(Counter(tags["pattern"] for _, tags in hard).items())),
        "control_taken": len(control),
        "decision_boards": sum(len(boards) for boards in classes.values()),
    }
    return states, counts


def prior_config(registry: Registry, game: str, symmetry: bool, seed: int, immediate: int | None, samples: int, actor: str) -> dict[str, Any]:
    states, counts = explore_states(registry, game, symmetry, seed, immediate)
    meta = {"pass": "prior", "game": game, "seed": seed, "immediate": immediate, "symmetry": symmetry, "plybench": version("plybench"), **counts}
    return {"samples": samples, "first_seed": 0, "baseline": LEVEL, "actor": actor, "levels": {LEVEL: OPTIONS}, "states": states, "explore": meta}


def build(args: argparse.Namespace) -> None:
    registry = Registry()
    register_builtin_games(registry)
    config = prior_config(registry, args.game, not args.no_symmetry, args.seed, args.immediate, args.samples, args.actor)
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
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--actor", default=ACTOR, help="the actor spec with {options} for the level's options (default Flash Lite, thinking medium)")
    parser.add_argument("--out", type=Path, required=True)
    parser.set_defaults(run=build)
