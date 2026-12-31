"""testbed build noise: the configs of expl-6, noisy results on the states of a state-bandit config (no model calls).

From a state-bandit config (expl-5's main run) it writes a config with the same states, actor and seeds, the levels given, and the config's "noise":
- --random P: the solved result replaced by a uniform one (won, drawn, lost) with probability P; nothing is computed.
- --playout EPS: the game played to its end after the press by two players optimal (plybench's solve of each position) but random with probability EPS.
  Per state it computes and stores, under the state's "playout", the expected result of each move (--playouts play-outs) and the result of each move at each
  seed index the run uses (replicates x samples), so a run looks results up and solves nothing.
--choose-eps E1 E2 ... prints, for each EPS, the expected values (--rule-playouts play-outs) and whether the best move by solved value is still the best, then the
largest EPS that keeps it in at least --rule-min states (expl-6's rule), and writes no config.
--choose-eps also takes a loop config (testbed build memory loop; its states through their path, mem-23); a loop's play-out results are built by
`build memory loop --playout`, not here.
As a plyservice scripts job: --out keeps the printed text, --config-out (under analysis/) the config, --check --json the plan.

Example:
    uv run python scripts/testbed.py build noise --config experiments/actor_checks/explore_main_c4_gemini.json --choose-eps 0.05 0.1 0.2
    uv run python scripts/testbed.py build noise --config experiments/actor_checks/explore_main_c4_gemini.json --playout 0.1 --levels S1 S1E --workers 12 \\
        --config-out experiments/actor_checks/explore_noisy_b_c4_gemini.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from plybench.common.provenance import provenance

from plyagents.testbed import jobs
from plyagents.testbed.history import bandit_game, clear_playouts, playout, playout_seed, playout_values, state_values


def best(values: tuple[float, ...] | list[float]) -> set[int]:
    return {i for i, value in enumerate(values) if value == max(values)}


def choose_eps(config: dict[str, Any], candidates: list[float], playouts: int, at_least: int) -> float | None:
    # expl-6's rule: the largest eps for which the best move by solved value is still the best by expected value in at least `at_least` states
    kept: dict[float, int] = {}
    for eps in candidates:
        kept[eps] = 0
        for name, spec in config["states"].items():
            start = time.time()
            game = bandit_game(spec)
            solved, expected = state_values(game), playout_values(game, eps, playouts)
            same = best(expected) <= best(solved) and bool(best(expected))
            kept[eps] += same
            print(f"eps {eps}: {name}: solved {list(solved)} expected {[round(v, 3) for v in expected]} best kept {same} ({time.time() - start:.1f} s)", flush=True)
            clear_playouts()
        print(f"eps {eps}: best move kept in {kept[eps]} of {len(config['states'])} states", flush=True)
    chosen = max((eps for eps, count in kept.items() if count >= at_least), default=None)
    print(f"chosen eps: {chosen} (the largest with the best move kept in at least {at_least} states)")
    return chosen


def state_tables(game: str, eps: float, playouts: int, seeds: list[int]) -> dict[str, Any]:
    # one state's expected values and the result of each move at each seed index; every play-out is seeded by the state, the move and the seed index, so
    # the tables are the same in any process and in any order
    count = len(state_values(game))
    values = playout_values(game, eps, playouts)
    results = [[playout(game, move, eps, playout_seed(seed, move)) for move in range(count)] for seed in seeds]
    clear_playouts()
    # the first row's seed index, when not 0 (a loop's first_seed, mem-23), so expl-6's tables are written as before
    return {"values": list(values), "results": results} | ({"first_seed": seeds[0]} if seeds and seeds[0] != 0 else {})


def _timed_tables(game: str, eps: float, playouts: int, seeds: list[int]) -> tuple[dict[str, Any], float]:
    start = time.time()
    return state_tables(game, eps, playouts, seeds), time.time() - start


def playout_tables(games: dict[str, str], eps: float, playouts: int, seeds: list[int], workers: int = 1) -> dict[str, dict[str, Any]]:
    # the tables of every state, in the order of `games`; with workers > 1 the states are built in that many processes at once (each needs the memory of
    # one solve, about 3 GB for a Connect Four state 24 moves from the end), printed as each one ends
    def shown(name: str, tables: dict[str, Any], seconds: float) -> None:
        print(f"{name}: expected {[round(v, 3) for v in tables['values']]} ({len(tables['results'])} seed indexes, {seconds:.1f} s)", flush=True)

    built: dict[str, dict[str, Any]] = {}
    if workers <= 1:
        for name, game in games.items():
            built[name], seconds = _timed_tables(game, eps, playouts, seeds)
            shown(name, built[name], seconds)
        return built
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(_timed_tables, game, eps, playouts, seeds): name for name, game in games.items()}
        for future in as_completed(futures):
            built[futures[future]], seconds = future.result()
            shown(futures[future], built[futures[future]], seconds)
    return {name: built[name] for name in games}


def build(args: argparse.Namespace) -> None:
    config = json.loads(args.config.read_text())
    if args.choose_eps:
        choose_eps(config, args.choose_eps, args.rule_playouts, args.rule_min)
        return
    if (args.random is None) == (args.playout is None) or args.config_out is None:
        raise SystemExit("give one of --random and --playout, and --config-out")
    levels = {level: config["levels"][level] for level in args.levels}
    states: dict[str, Any] = {}
    seeds = range(int(config.get("first_seed", 0)), int(config.get("first_seed", 0)) + int(config.get("replicates", 1)) * int(config["samples"]))
    for name, spec in config["states"].items():
        memories = {memory: {**setup, "levels": [level for level in setup["levels"] if level in levels]} for memory, setup in spec["memories"].items()}
        states[name] = {**spec, "memories": memories}
    if args.playout is not None:
        games = {name: spec["game"] for name, spec in config["states"].items()}
        for name, tables in playout_tables(games, args.playout, args.playouts, list(seeds), args.workers).items():
            states[name]["playout"] = tables
    noise = {"random": args.random} if args.random is not None else {"playout": args.playout, "playouts": args.playouts}
    # the code that built it (commit, dirty, versions, command): the play-out results depend on plyagents and plybench's solver
    meta = {**config.get("explore", {}), "pass": "noisy", "noise": noise, "parent_config": str(args.config), "built": provenance(["plyagents"])}
    out = {**config, "levels": levels, "states": states, "noise": noise, "explore": meta}
    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    args.config_out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.config_out}: {len(states)} states, levels {list(levels)}, noise {noise}")


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True, help="the state-bandit config whose states, actor and seeds are kept (expl-5's main run)")
    parser.add_argument("--config-out", type=Path, help="the config to write (under analysis/ for a plyservice job; copied to experiments/ by hand)")
    parser.add_argument("--levels", nargs="+", default=["S1", "S1E"], help="the levels kept")
    parser.add_argument("--random", type=float, help="(a): replace the solved result by a uniform one with this probability")
    parser.add_argument("--playout", type=float, help="(b): play the game out, both sides random with this probability")
    parser.add_argument("--playouts", type=int, default=2000, help="(b): play-outs per move for the expected values")
    parser.add_argument("--workers", type=int, default=1, help="(b): build this many states at once, each in its own process (about 3 GB each on Connect Four)")
    parser.add_argument("--choose-eps", type=float, nargs="*", help="print expl-6's rule over these eps and write nothing")
    parser.add_argument("--rule-playouts", type=int, default=500, help="play-outs per move for the rule")
    parser.add_argument("--rule-min", type=int, default=10, help="the rule: the best move kept in at least this many states")
    jobs.arguments(parser)
    parser.set_defaults(run=run)


def run(args: argparse.Namespace) -> None:
    # testbed build noise, also as a plyservice scripts job (jobs.run_as_job): the printed values in --out, the config in --config-out
    jobs.run_as_job(args, build, [args.config], [], [args.config_out] if args.config_out is not None and not args.choose_eps else [])
