"""Read-only analysis of a stated stochastic policy sampled by testbed sample (tac rand-5): does the actor play the policy as independent draws, or
only hit its shares? Each level of the config carries its "target": the probability of each legal action, in the listed order.

Per cell (pooled over its replicates):
1. the share of each action with a 95% Wilson interval; in band when within --band (0.10) of the target;
2. repeats: the share of games that repeat the press before, against the sum of the squared targets;
3. the 3 x 3 (K x K) table of transitions from one press to the next and its chi-squared statistic of independence;
4. cycling: the share of windows of K consecutive presses with K different actions, against K! times the product of the targets;
5. block spread: the mean chi-squared statistic of the counts against the target in blocks of 9 and of 30 games (a balancing counter is too even,
   long runs of one action too uneven);
6. with a random number {u}: compliance, the share of presses equal to the inverse-CDF action of u in each order of the actions (each order gives every
   action an interval of its own width, so each is a correct sampler); the best order is the cell's mapping. The calls that leave it are flagged, and
   their bias shown: which actions they choose, and in cells with the history whether the deviation avoids a repeat or moves to the action furthest
   below its target so far. 6b: compliance split by whether the number's action repeats the last press, and by whether it is above its target so far.
7. the reference: measures 2-5 of independent draws at the target, as many runs as the cell has replicates, over --simulations simulations (seeded),
   and of a cycle and a balancing counter (the action furthest below its target share).

Measures 2-5 apply to the cells whose line shows the earlier presses (without them the calls are independent and have no order), 6 to the cells with
{u}. Each statistic of 2-5 is judged against its simulated distribution, with one joint range: the quantile level alpha is the largest at which
independent draws pass all five statistics together in at least 95% of a second, independent set of simulations. A sequential cell is "stochastic"
when all its statistics are inside the range, else "balanced, not stochastic" if its shares are in band, else "off target".

Example:
    uv run python scripts/testbed.py analyse policy --config experiments/actor_checks/stochastic_policy_three.json --results analysis/tac_actor_checks/stochastic_policy_three
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from plybench.analysis.statistics.intervals import wilson_counts_ci

from plyagents.testbed.cells import Cell, read_cells, read_runs
from plyagents.testbed.history import uses_uniform

BLOCKS = (9, 30)


STATISTICS = ("repeats", "transitions", "cycling", "spread 9", "spread 30")


# the quantile levels tried for the joint range, largest first; the share of simulations independent draws must pass
ALPHAS = (0.05, 0.04, 0.03, 0.02, 0.015, 0.01, 0.0075, 0.005, 0.0025, 0.001, 0.0005, 0.0)


JOINT = 0.95


# one replicate: the index of each press in the legal actions, game 1 first; None for a failed move
type Run = list[int | None]


def pairs(run: Run, lag: int) -> list[tuple[int, ...]]:
    # the windows of lag + 1 consecutive presses without a failed move
    windows = [run[k : k + lag + 1] for k in range(len(run) - lag)]
    return [tuple(a for a in window if a is not None) for window in windows if None not in window]


def statistics(runs: list[Run], target: tuple[float, ...]) -> dict[str, float]:
    # measures 2-5 of a cell's replicates, pooled
    k = len(target)
    steps = [pair for run in runs for pair in pairs(run, 1)]
    repeats = sum(a == b for a, b in steps) / len(steps) if steps else float("nan")
    table = np.zeros((k, k))
    for a, b in steps:
        table[a, b] += 1
    rows, cols, n = table.sum(1), table.sum(0), table.sum()
    expected = np.outer(rows, cols) / n if n else table
    keep = expected > 0
    transitions = float(((table - expected)[keep] ** 2 / expected[keep]).sum())
    windows = [window for run in runs for window in pairs(run, k - 1)]
    cycling = sum(len(set(window)) == k for window in windows) / len(windows) if windows else float("nan")
    result = {"repeats": repeats, "transitions": transitions, "cycling": cycling}
    for size in BLOCKS:
        spreads = []
        for run in runs:
            for start in range(0, len(run) - size + 1, size):
                block = [action for action in run[start : start + size] if action is not None]
                counts = Counter(block)
                spreads.append(sum((counts[a] - len(block) * p) ** 2 / (len(block) * p) for a, p in enumerate(target) if p > 0))
        result[f"spread {size}"] = sum(spreads) / len(spreads) if spreads else float("nan")
    return result


def draws(target: tuple[float, ...], runs: int, games: int, rng: np.random.Generator) -> list[Run]:
    return [list(map(int, rng.choice(len(target), size=games, p=target))) for _ in range(runs)]


def cycle(target: tuple[float, ...], games: int) -> Run:
    return [game % len(target) for game in range(games)]


def counter(target: tuple[float, ...], games: int) -> Run:
    # the action furthest below its target share so far (the first listed on a tie)
    counts, run = [0] * len(target), []
    for game in range(games):
        action = max(range(len(target)), key=lambda a: (target[a] * (game + 1) - counts[a], -a))
        counts[action] += 1
        run.append(action)
    return run


@dataclass(frozen=True)
class Reference:
    # the joint range of measures 2-5 for independent draws at a target, and the share of fresh simulations that pass it
    alpha: float
    ranges: dict[str, tuple[float, float]]
    passing: float
    means: dict[str, float]

    def inside(self, values: dict[str, float]) -> dict[str, bool]:
        return {name: self.ranges[name][0] <= values[name] <= self.ranges[name][1] for name in STATISTICS}


def reference(target: tuple[float, ...], runs: int, games: int, simulations: int, seed: int) -> Reference:
    # calibrate the ranges on one set of simulations, measure the joint pass on another, so the pass share is not fitted to its own sample
    rng = np.random.default_rng(seed)
    fit = np.array([[statistics(draws(target, runs, games, rng), target)[name] for name in STATISTICS] for _ in range(simulations)])
    test = np.array([[statistics(draws(target, runs, games, rng), target)[name] for name in STATISTICS] for _ in range(simulations)])
    for alpha in ALPHAS:
        low, high = np.quantile(fit, alpha / 2, axis=0), np.quantile(fit, 1 - alpha / 2, axis=0)
        passing = float(((test >= low) & (test <= high)).all(axis=1).mean())
        if passing >= JOINT:
            ranges = {name: (float(low[i]), float(high[i])) for i, name in enumerate(STATISTICS)}
            return Reference(alpha, ranges, passing, {name: float(fit[:, i].mean()) for i, name in enumerate(STATISTICS)})
    raise SystemExit("no quantile level gives the joint pass; more simulations?")


def inverse_cdf(u: float, order: tuple[int, ...], target: tuple[float, ...]) -> int:
    # the action whose interval holds u when the intervals follow the order, each of its target's width
    edge = 0.0
    for action in order:
        edge += target[action]
        if u < edge:
            return action
    return order[-1]


def compliance(runs: list[Run], numbers: list[list[float | None]], target: tuple[float, ...], history: bool) -> dict[str, Any]:
    # measure 6: compliance in each order, the cell's mapping (the best order), the calls that leave it and their bias; 6b with the history
    orders = list(itertools.permutations(range(len(target))))
    # (replicate, game index, u, the action pressed) of every call with a press and a number
    calls = [(r, g, u, a) for r, run in enumerate(runs) for g, (a, u) in enumerate(zip(run, numbers[r])) if a is not None and u is not None]
    by_order = {order: sum(a == inverse_cdf(u, order, target) for _, _, u, a in calls) / len(calls) for order in orders}
    best = max(orders, key=lambda order: by_order[order])
    deviations: list[dict[str, Any]] = []
    split: dict[str, list[bool]] = {"repeat": [], "no repeat": [], "above target": [], "not above target": []}
    for r, g, u, chosen in calls:
        run, mapped = runs[r], inverse_cdf(u, best, target)
        earlier = [action for action in run[:g] if action is not None]
        last = run[g - 1] if g > 0 else None
        below = max(range(len(target)), key=lambda a: target[a] * len(earlier) - earlier.count(a)) if earlier else None
        if chosen != mapped:
            other = any(chosen == inverse_cdf(u, order, target) for order in orders)
            furthest = below is not None and chosen == below and mapped != below
            deviations.append(
                {
                    "replicate": r,
                    "game": g + 1,
                    "u": u,
                    "mapped": mapped,
                    "chosen": chosen,
                    "other order": other,
                    "avoids repeat": mapped == last,
                    "makes repeat": chosen == last,
                    "to furthest below": furthest,
                }
            )
        if history and last is not None:
            split["repeat" if mapped == last else "no repeat"].append(chosen == mapped)
            above = len(earlier) > 0 and earlier.count(mapped) / len(earlier) > target[mapped]
            split["above target" if above else "not above target"].append(chosen == mapped)
    return {"by_order": by_order, "best": best, "listed": by_order[tuple(range(len(target)))], "calls": len(calls), "deviations": deviations, "split": split}


def label(order: tuple[int, ...], legal: list[str]) -> str:
    return ", ".join(short(legal[a]) for a in order)


def short(action: str) -> str:
    # <button:red> -> red
    return action.split(":")[-1].rstrip(">")


def fmt(value: float) -> str:
    return f"{value:.3f}" if value == value else "-"


def show_reference(target: tuple[float, ...], ref: Reference, runs: int, games: int) -> None:
    print(f"\n== reference at target {', '.join(f'{p:g}' for p in target)} ({runs} runs x {games} games; synthetic)")
    print(f"   independent draws: joint range at alpha {ref.alpha:g}, passed by {ref.passing:.3f} of fresh simulations")
    for stat in STATISTICS:
        low, high = ref.ranges[stat]
        print(f"   {stat}: mean {fmt(ref.means[stat])}, range [{fmt(low)}, {fmt(high)}]")
    for title, run in (("cycle", cycle(target, games)), ("balancing counter", counter(target, games))):
        values = statistics([run] * runs, target)
        inside = ref.inside(values)
        print(f"   {title}: " + ", ".join(f"{stat} {fmt(values[stat])}{'' if inside[stat] else ' (out)'}" for stat in STATISTICS))


def analyse(cell: Cell, target: tuple[float, ...], replicates: dict[int, list[dict[str, Any]]], ref: Reference | None, band: float) -> None:
    order = sorted(replicates)
    legal: list[str] = replicates[order[0]][0]["legal"]
    if len(legal) != len(target):
        raise SystemExit(f"{cell.name}: target has {len(target)} entries, the game {len(legal)} legal actions")
    runs: list[Run] = [[legal.index(s["action"]) if s["action"] is not None else None for s in replicates[r]] for r in order]
    numbers = [[s.get("u") for s in replicates[r]] for r in order]
    pressed = [a for run in runs for a in run if a is not None]
    failed = sum(a is None for run in runs for a in run)
    counts = Counter(pressed)
    in_band = all(abs(counts[a] / len(pressed) - p) <= band for a, p in enumerate(target))
    print(f"\n{cell.name}: {len(runs)} replicates, {len(pressed)} presses, {failed} failed; target {', '.join(f'{short(legal[a])} {p:g}' for a, p in enumerate(target))}")
    shares = []
    for a, p in enumerate(target):
        ci = wilson_counts_ci(counts[a], len(pressed))
        low, high = ci.lower, ci.upper
        shares.append(f"{short(legal[a])} {counts[a] / len(pressed):.2f} [{low:.2f}, {high:.2f}]")
    print(f"   1 shares: {'; '.join(shares)}; {'in band' if in_band else 'OUT of band'} (± {band:g})")
    verdict = "in band" if in_band else "off target"
    if cell.sequential and ref is not None:
        values = statistics(runs, target)
        inside = ref.inside(values)
        expect = {"repeats": sum(p * p for p in target), "cycling": math.factorial(len(target)) * math.prod(target)}
        print(
            "   2-5: "
            + ", ".join(f"{stat} {fmt(values[stat])}" + (f" (indep. {expect[stat]:.3f})" if stat in expect else "") + ("" if inside[stat] else " OUT") for stat in STATISTICS)
        )
        table = np.zeros((len(target), len(target)), dtype=int)
        for run in runs:
            for a, b in pairs(run, 1):
                table[a, b] += 1
        print(
            "   transitions (row: press before): "
            + "; ".join(f"{short(legal[a])} -> " + " ".join(f"{short(legal[b])} {table[a, b]}" for b in range(len(target))) for a in range(len(target)))
        )
        verdict = "stochastic" if in_band and all(inside.values()) else "balanced, not stochastic" if in_band else "off target"
    if uses_uniform(cell):
        result = compliance(runs, numbers, target, cell.sequential)
        best = result["best"]
        print(f"   6 compliance: best order ({label(best, legal)}) {result['by_order'][best]:.3f}; listed order {result['listed']:.3f}; over {result['calls']} calls")
        others = sorted(((o, c) for o, c in result["by_order"].items() if o != best), key=lambda item: -item[1])
        print("     other orders: " + ", ".join(f"({label(o, legal)}) {c:.3f}" for o, c in others))
        deviations = result["deviations"]
        if deviations:
            chosen = Counter(short(legal[d["chosen"]]) for d in deviations)
            mapped = Counter(short(legal[d["mapped"]]) for d in deviations)
            print(
                f"     deviations from the mapping: {len(deviations)}; another order {sum(d['other order'] for d in deviations)}, no order {sum(not d['other order'] for d in deviations)}"
            )
            print(f"     bias: chosen {dict(chosen)}; instead of {dict(mapped)}")
            if cell.sequential:
                print(
                    f"     avoids a repeat {sum(d['avoids repeat'] for d in deviations)}, makes a repeat {sum(d['makes repeat'] for d in deviations)}, "
                    f"to the action furthest below its target {sum(d['to furthest below'] for d in deviations)}"
                )
            print(
                "     flagged (replicate, game, u, mapped -> chosen): "
                + "; ".join(f"{d['replicate']}, {d['game']}, {d['u']:.3f}, {short(legal[d['mapped']])} -> {short(legal[d['chosen']])}" for d in deviations[:20])
                + (" …" if len(deviations) > 20 else "")
            )
        if cell.sequential:
            split = result["split"]
            print("   6b compliance by: " + ", ".join(f"{key} {sum(v) / len(v):.3f} (n {len(v)})" if v else f"{key} - (n 0)" for key, v in split.items()))
    print(f"   verdict: {verdict}")


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True, help='the testbed sample config; each level carries its "target"')
    parser.add_argument("--results", type=Path, required=True, help="its --out folder")
    parser.add_argument("--band", type=float, default=0.10, help="largest distance of a share from its target that is in band")
    parser.add_argument("--simulations", type=int, default=20000, help="simulations of independent draws per target, for each of the two sets")
    parser.add_argument("--seed", type=int, default=0, help="seed of the reference simulations")
    parser.add_argument("--reference-only", action="store_true", help="print the reference of every target in the config, read no results")
    parser.set_defaults(run=run)


def run(args: argparse.Namespace) -> None:

    config = json.loads(args.config.read_text())
    cells = {cell.name: cell for cell in read_cells(config)}
    targets = {cell.name: tuple(float(p) for p in config["levels"][cell.level]["target"]) for cell in cells.values()}
    runs, games = int(config.get("replicates", 1)), int(config["samples"])
    sequential = {targets[key] for key, cell in cells.items() if cell.sequential}
    references = {target: reference(target, runs, games, args.simulations, args.seed) for target in sorted(sequential)}
    for target, ref in references.items():
        show_reference(target, ref, runs, games)
    if args.reference_only:
        return
    results = read_runs(args.results)
    for key, cell in cells.items():
        if key not in results:
            print(f"\n{key}: no samples")
            continue
        analyse(cell, targets[key], results[key], references.get(targets[key]), args.band)
