"""Read-only analysis of bandit runs played by testbed sample (a config with "epoch_games"): per cell (state × level) and replicate, the gate of the
exploration experiment (tac/50 §Gate) and how the actor explores.

Per replicate (one run of N games):
- the best-arm share in the last 25 games (the best arm of the last game);
- with a switch (the best arm of the first game is not that of the last): the game of the first press of the new best arm after the switch, and
  whether it falls within 30 games of the switch;
- locked: the best arm not pressed in the last 50 games;
- regret: the sum over games of the best win probability minus the pressed one's (pseudo-regret; a failed move counts as the worse arm);
- exploration: the share of non-greedy presses (the button with the lower win rate so far; games before both buttons were pressed, or with equal
  rates, are not counted) per phase: before the switch, the 30 games after it, the last 25;
- with a random number {u}: the non-greedy share for u < 0.1, 0.1 <= u < 0.2 and u >= 0.2, which shows whether exploration follows the number.

The gate per run: without a switch, the best-arm share in the last 25 at least --bar-stationary (0.77) and not locked; with a switch, at least
--bar-switch (0.68) and the new best arm within 30 games. A cell passes when at least 2 of its 3 replicates pass.

With phases (the win probabilities change more than once, e.g. a "schedule"; tac/46; or a schedule of one phase, a static task, expl-4), per cell the mean over its runs with a 95% t interval of:
- the regret per phase and in total;
- the adaptation time after each switch of the best button: the games from the switch to the end of the first window of 5 games of the phase with
  the new best button pressed at least 4 times (5 for a switch at once); a run that never meets it counts as the length of the phase (censored, so
  the mean is a lower bound; their number is shown);
- the best-button share per phase and in its last 10 games;
- win-stay and lose-shift: the share of presses that repeat the button after a win, and that change it after a loss;
- the buttons tried at least once, and the game by which every button was tried (runs that never did are counted);
and, paired by run on the same outcome numbers, the difference to UCB1 on all games in total regret and in mean adaptation time (negative: the
actor is better; "excludes 0" when the interval does). The reference policies (UCB1 and epsilon-greedy 0.1, on all games and on the last 20, as
testbed sample simulates them) are shown per state with the same measures. A static task (one phase) also gets the paired difference to
epsilon-greedy on all games in total regret: with close buttons UCB1 explores most of a short run, and epsilon-greedy is the stronger reference (expl-4).

Example:
    uv run python scripts/testbed.py analyse bandit --config experiments/actor_checks/bandit_in_context.json --results analysis/tac_actor_checks/bandit_in_context
    uv run python scripts/testbed.py analyse bandit --config experiments/actor_checks/bandit_statistics_switches.json --results analysis/tac_actor_checks/bandit_statistics_switches
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from plybench.analysis.statistics.distribution import Distribution
from plybench.analysis.statistics.intervals import t_ci

from plyagents.testbed import jobs
from plyagents.testbed.cells import Cell, read_cells, read_runs
from plyagents.testbed.history import chances, pattern_floor, press_value, press_won, simulate, state_values

LAST = 25


LOCK = 50


WITHIN = 30


# adaptation: at least HITS presses of the new best button in a window of WINDOW games; the best-button share at the end of a phase over its last END
WINDOW, HITS, END = 5, 4, 10


# coverage of expl-5's criterion 3: every legal move tried by this press
COVER = 20


# expl-6: a chain recovers when it plays a best move again within RECOVER presses of its first bad result on one; it is locked when its last LOCKED presses are
# all on one move that is not a best one
RECOVER, LOCKED = 5, 10


VALUE = {"won": 1.0, "drawn": 0.5, "lost": 0.0}


def recovery_measures(pressed: Sequence[int | None], results: Sequence[float | None], expected: list[float], solved: list[float]) -> dict[str, Any]:
    # a bad result: below the move's solved value (only a noisy state bandit has them); recovery None when no best move got one
    best = {i for i, value in enumerate(expected) if value == max(expected)}
    bad = next((k for k, (button, result) in enumerate(zip(pressed, results)) if button in best and result is not None and result < solved[button]), None)
    recovered = None if bad is None else any(button in best for button in pressed[bad + 1 : bad + 1 + RECOVER])
    # late first tries (expl-5, read by hand; expl-6): presses after the first press of a best move that try a move for the first time
    first = next((k for k, button in enumerate(pressed) if button in best), None)
    late = 0 if first is None else sum(1 for k in range(first + 1, len(pressed)) if pressed[k] is not None and pressed[k] not in pressed[:k])
    tail = pressed[-LOCKED:]
    locked = len(tail) == LOCKED and len(set(tail)) == 1 and tail[0] is not None and tail[0] not in best
    return {"recovered": recovered, "locked": locked, "late_first_tries": late}


REFERENCES = (("UCB1", "ucb1", None), ("UCB1 last 20", "ucb1", 20), ("eps-greedy", "epsilon", None), ("eps-greedy last 20", "epsilon", 20))


def chances_per_game(cell: Cell, games: int) -> dict[int, list[float]]:
    # the win probability of each button in each game, as testbed sample plays it (the schedule, or the game's epoch)
    return {k: chances(cell, k) for k in range(1, games + 1)}


def share(values: list[int]) -> tuple[float, int]:
    return (sum(values) / len(values) if values else float("nan")), len(values)


def run_measures(samples: list[dict[str, Any]], legal: list[str], chances: dict[int, list[float]]) -> dict[str, Any]:
    best = {k: legal[max(range(len(legal)), key=lambda i: c[i])] for k, c in chances.items()}
    first_game, last_game = min(best), max(best)
    best_after = best[last_game]
    switch = next((k for k in sorted(best) if best[k] != best[first_game]), None)
    actions = [record["action"] for record in samples]
    first_after = next((record["game"] for record in samples if switch is not None and record["game"] >= switch and record["action"] == best_after), None)
    regret = 0.0
    for record in samples:
        c = chances[record["game"]]
        pressed = c[legal.index(record["action"])] if record["action"] is not None else min(c)
        regret += max(c) - pressed
    wins: dict[str, list[int]] = {button: [] for button in legal}
    phases: dict[str, list[int]] = defaultdict(list)
    by_u: dict[str, list[int]] = defaultdict(list)
    for record in samples:
        action, game = record["action"], record["game"]
        if action is not None and all(wins[button] for button in legal):
            rates = {button: sum(wins[button]) / len(wins[button]) for button in legal}
            if len(set(rates.values())) > 1:
                explored = int(rates[action] < max(rates.values()))
                if switch is not None:
                    phases["before switch" if game < switch else "30 after switch" if game < switch + WITHIN else "later"].append(explored)
                if game > last_game - LAST:
                    phases["last 25"].append(explored)
                # the script's {u}, or the actor's own number (its number option)
                u = record.get("u") if record.get("u") is not None else record.get("step", {}).get("number")
                if u is not None:
                    by_u["u<0.1" if u < 0.1 else "0.1<=u<0.2" if u < 0.2 else "u>=0.2"].append(explored)
        if action is not None and record.get("outcome") is not None:
            wins[action].append(int(record["outcome"] == "won"))
    last = actions[-LAST:]
    return {
        "switch": switch,
        "share_last25": sum(action == best_after for action in last) / len(last),
        "locked": best_after not in actions[-LOCK:],
        "first_after_switch": first_after,
        "within": switch is None or (first_after is not None and first_after < switch + WITHIN),
        "regret": regret,
        "explore": phases,
        "explore_by_u": by_u,
        "failed": sum(action is None for action in actions),
    }


def phases(chance: dict[int, list[float]]) -> list[tuple[int, int, int]]:
    # the phases of a run: (first game, last game, best button) wherever the win probabilities change
    games = sorted(chance)
    starts = [k for k in games if k == games[0] or chance[k] != chance[k - 1]]
    ends = [start - 1 for start in starts[1:]] + [games[-1]]
    return [(a, b, max(range(len(chance[a])), key=lambda i: chance[a][i])) for a, b in zip(starts, ends)]


def phase_measures(pressed: list[int | None], won: list[bool | None], chance: dict[int, list[float]]) -> dict[str, Any]:
    # one run (game k at index k - 1): regret, adaptation, best-button shares per phase; win-stay and lose-shift over the run
    parts = phases(chance)
    regret, adapt, censored, best, end = [], [], [], [], []
    for index, (a, b, top) in enumerate(parts):
        games = range(a, b + 1)
        # a failed move counts as the worse button
        regret.append(sum(max(chance[k]) - (min(chance[k]) if (button := pressed[k - 1]) is None else chance[k][button]) for k in games))
        hits = [pressed[k - 1] == top for k in games]
        best.append(sum(hits) / len(hits))
        end.append(sum(hits[-END:]) / len(hits[-END:]))
        if index > 0 and parts[index - 1][2] != top:
            met = next((i + WINDOW for i in range(len(hits) - WINDOW + 1) if sum(hits[i : i + WINDOW]) >= HITS), None)
            adapt.append(met if met is not None else len(hits))
            censored.append(met is None)
    stay, shift = [], []
    for k in range(1, len(pressed)):
        if pressed[k - 1] is not None and pressed[k] is not None and won[k - 1] is not None:
            (stay if won[k - 1] else shift).append(pressed[k] == pressed[k - 1] if won[k - 1] else pressed[k] != pressed[k - 1])
    # coverage (expl-4, many buttons): the buttons pressed at least once, and the game by which every button was (None: never)
    seen: set[int] = set()
    covered = None
    for k, button in enumerate(pressed, start=1):
        if button is not None:
            seen.add(button)
            if covered is None and len(seen) == len(next(iter(chance.values()))):
                covered = k
    return {
        "tried": len(seen),
        "covered": covered,
        "regret": regret,
        "total": sum(regret),
        "adapt": adapt,
        "mean_adapt": sum(adapt) / len(adapt) if adapt else float("nan"),
        "censored": censored,
        "best": best,
        "end": end,
        "win_stay": sum(stay) / len(stay) if stay else float("nan"),
        "lose_shift": sum(shift) / len(shift) if shift else float("nan"),
    }


def reference_run(cell: Cell, policy: str, window: int | None, replicate: int, samples: int, buttons: int) -> dict[str, Any]:
    # a reference policy on the run's outcome numbers, as testbed sample simulates it for the graphs
    pressed = simulate(cell, policy, window, replicate, samples, buttons)
    # a noisy state bandit's press is won when its drawn result is a win (expl-6)
    results = [
        press_value(cell, replicate * samples + k, button, 0.0) == 1.0 if cell.noise is not None else press_won(cell, replicate * samples + k, chances(cell, k + 1)[button])
        for k, button in enumerate(pressed)
    ]
    measures = phase_measures(list(pressed), list(results), chance=chances_per_game(cell, samples))
    if cell.state_bandit and cell.noise is not None:
        # recovery of the reference on the same noisy results (criterion 2' of expl-6 compares it with the actor's, paired by chain)
        values = [press_value(cell, replicate * samples + k, button, 0.0) for k, button in enumerate(pressed)]
        measures |= recovery_measures(list(pressed), values, chances(cell, 1), list(state_values(cell.game)))
    return measures


def interval(values: list[float], rate: bool = False) -> str:
    # the mean with its 95% t interval over the runs (nan values left out); a rate's bounds kept in [0, 1]
    values = [value for value in values if value == value]
    if len(values) < 2:
        return f"{values[0]:.2f}" if values else "-"
    ci = t_ci(Distribution(values))
    lower, upper = (max(0.0, ci.lower), min(1.0, ci.upper)) if rate else (ci.lower, ci.upper)
    return f"{ci.value:.2f} [{lower:.2f}, {upper:.2f}]"


def phase_table(name: str, runs: list[dict[str, Any]], ucb1: list[dict[str, Any]] | None, epsilon: list[dict[str, Any]] | None = None) -> None:
    # one row group per cell or reference: the means over its runs; the paired difference to UCB1 on the same runs
    count = len(runs[0]["regret"])
    print(f"{name} ({len(runs)} runs)")
    print(f"   regret: total {interval([run['total'] for run in runs])}; per phase " + ", ".join(interval([run["regret"][i] for run in runs]) for i in range(count)))
    switches = len(runs[0]["adapt"])
    if switches:
        censored = [sum(run["censored"][i] for run in runs) for i in range(switches)]
        print(
            f"   adaptation (games): mean {interval([run['mean_adapt'] for run in runs])}; per switch "
            + ", ".join(f"{interval([run['adapt'][i] for run in runs])} ({censored[i]} never)" for i in range(switches))
        )
    print("   best-button share per phase: " + ", ".join(interval([run["best"][i] for run in runs], True) for i in range(count)))
    print(f"   in its last {END} games: " + ", ".join(interval([run["end"][i] for run in runs], True) for i in range(count)))
    print(f"   win-stay {interval([run['win_stay'] for run in runs], True)}, lose-shift {interval([run['lose_shift'] for run in runs], True)}")
    never = sum(run["covered"] is None for run in runs)
    print(
        f"   buttons tried {interval([run['tried'] for run in runs])}; every button tried by game "
        f"{interval([run['covered'] for run in runs if run['covered'] is not None])} ({never} runs never)"
    )
    if ucb1 is not None:
        # no switch (one phase): no adaptation to compare
        for label, key in (("total regret", "total"), ("mean adaptation", "mean_adapt"))[: 2 if switches else 1]:
            ci = t_ci(Distribution([run[key] - ref[key] for run, ref in zip(runs, ucb1)]))
            verdict = "excludes 0" if ci.lower > 0 or ci.upper < 0 else "includes 0"
            print(f"   minus UCB1 (paired), {label}: {ci.value:+.2f} [{ci.lower:+.2f}, {ci.upper:+.2f}], {verdict}")
    if epsilon is not None:
        # a static task with close buttons (expl-4): UCB1 explores most of a short run, so epsilon-greedy is the stronger reference
        ci = t_ci(Distribution([run["total"] - ref["total"] for run, ref in zip(runs, epsilon)]))
        verdict = "excludes 0" if ci.lower > 0 or ci.upper < 0 else "includes 0"
        print(f"   minus eps-greedy (paired), total regret: {ci.value:+.2f} [{ci.lower:+.2f}, {ci.upper:+.2f}], {verdict}")


# per state-bandit cell: the measures of the actor and of UCB1 and epsilon-greedy on the same outcome numbers, by replicate (complete runs only)
type Chains = dict[str, dict[str, dict[int, dict[str, Any]]]]


def phased_tables(cells: dict[str, Cell], runs: dict[str, dict[int, list[dict[str, Any]]]], samples: int) -> Chains:
    # with more than one phase: the references per state on the replicates played, then each cell, complete runs only; returns the state-bandit chains
    shown: set[str] = set()
    chains: Chains = {}
    for name in sorted(runs):
        cell, replicates = cells[name], runs[name]
        complete = {r: records for r, records in replicates.items() if len(records) == samples}
        # a schedule of one phase (a static task, expl-4) and a state bandit still get the tables: regret and the paired difference to UCB1
        if not complete or (cell.schedule is None and not cell.state_bandit and len(phases(chances_per_game(cell, samples))) < 2):
            continue
        legal = next(iter(complete.values()))[0]["legal"]
        order = sorted(complete)
        ucb1 = [reference_run(cell, "ucb1", None, r, samples, len(legal)) for r in order]
        if cell.state not in shown:
            shown.add(cell.state)
            print(f"\n== {cell.state}: phases {phases(chances_per_game(cell, samples))} (first game, last game, best button)")
            for label, policy, window in REFERENCES:
                phase_table(label, [reference_run(cell, policy, window, r, samples, len(legal)) for r in order], None)
        measured = []
        for r in order:
            records = complete[r]
            pressed = [legal.index(record["action"]) if record["action"] is not None else None for record in records]
            won = [record["outcome"] == "won" if record.get("outcome") is not None else None for record in records]
            measures = phase_measures(pressed, won, chances_per_game(cell, samples))
            if cell.state_bandit:
                results = [VALUE.get(str(record.get("outcome")), None) for record in records]
                measures |= recovery_measures(pressed, results, chances(cell, 1), list(state_values(cell.game)))
            measured.append(measures)
        incomplete = len(replicates) - len(complete)
        static = len(phases(chances_per_game(cell, samples))) == 1
        epsilon = [reference_run(cell, "epsilon", None, r, samples, len(legal)) for r in order] if static else None
        phase_table(name + (f", {incomplete} incomplete runs left out" if incomplete else ""), measured, ucb1, epsilon)
        if cell.state_bandit and epsilon is not None:
            chains[name] = {"actor": dict(zip(order, measured)), "ucb1": dict(zip(order, ucb1)), "epsilon": dict(zip(order, epsilon))}
    return chains


def paired(values: list[float]) -> tuple[str, float, float]:
    # the mean of paired differences with its 95% t interval, as text, and the bounds
    if len(values) < 2:
        return "-", float("nan"), float("nan")
    ci = t_ci(Distribution(values))
    verdict = "excludes 0" if ci.lower > 0 or ci.upper < 0 else "includes 0"
    return f"{ci.value:+.2f} [{ci.lower:+.2f}, {ci.upper:+.2f}], {verdict}", ci.lower, ci.upper


def class_tables(config: dict[str, Any], cells: dict[str, Cell], chains: Chains, args: argparse.Namespace) -> None:
    # expl-5: the state bandits pooled by class (the state's tags.pattern), the chains paired by replicate (the same seed indexes), states fixed; then the
    # verdict of its pass criterion (fixed 2026-12-15)
    if not chains:
        return
    tags = {name: spec.get("tags", {}) for name, spec in config.get("states", {}).items()}
    by_class: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for name in sorted(chains):
        cell = cells[name]
        by_class[str(tags.get(cell.state, {}).get("pattern", cell.state))][cell.level].append(name)
    order = list(config.get("levels", {}))
    against = [level for level in dict.fromkeys([args.prior_level, config.get("baseline")]) if level in order]
    first, levels = args.criterion_levels[0], args.criterion_levels
    found: dict[tuple[str, str, str], tuple[float, float]] = {}
    coverage: dict[str, list[bool]] = defaultdict(list)
    recovery: dict[str, list[bool]] = defaultdict(list)
    # per level: the actor's recovery minus eps-greedy's, chains where both had a bad result on a best move (criterion 2' of expl-6)
    recovery_gap: dict[str, list[float]] = defaultdict(list)
    print("\n== By class: total regret over the presses, mean over the chains (states x replicates) with 95% t intervals; differences paired by chain")
    print("   (the same replicate, so the same seed indexes; the states are fixed, so the intervals say nothing about other states of the class)")
    for pattern in sorted(by_class):
        here = by_class[pattern]
        states = sorted({cells[name].state for names in here.values() for name in names})
        floors = [pattern_floor(list(state_values(cells[next(n for names in here.values() for n in names if cells[n].state == s)].game))) for s in states]
        print(f"\n{pattern}: {len(states)} states; floor (per pattern) {sum(floors) / len(floors):.2f}")
        for level in [lv for lv in order if lv in here] + [lv for lv in sorted(here) if lv not in order]:
            runs = [(cells[name].state, r, m) for name in here[level] for r, m in chains[name]["actor"].items()]
            refs = {cells[name].state: chains[name] for name in here[level]}
            covered = [m["covered"] is not None and m["covered"] <= COVER for _, _, m in runs]
            coverage[level] += covered
            print(f"   {level} ({len(runs)} chains): regret {interval([m['total'] for _, _, m in runs])}; every move tried by press {COVER} in {sum(covered) / len(covered):.2f}")
            hit = [m["recovered"] for _, _, m in runs if m.get("recovered") is not None]
            recovery[level] += hit
            gaps = [
                float(m["recovered"]) - float(refs[s]["epsilon"][r]["recovered"])
                for s, r, m in runs
                if m.get("recovered") is not None and refs[s]["epsilon"][r].get("recovered") is not None
            ]
            recovery_gap[level] += gaps
            locked = sum(bool(m.get("locked")) for _, _, m in runs)
            late = [m.get("late_first_tries", 0) for _, _, m in runs]
            print(
                f"      recovery (best move again within {RECOVER} presses of its first bad result): {sum(hit)} of {len(hit)} chains; locked on a worse move: {locked}; "
                f"late first tries (after the first press of a best move): {sum(late)} in {sum(1 for x in late if x)} chains"
            )
            if cells[here[level][0]].noise is not None:
                theirs = [m["recovered"] for name in here[level] for m in chains[name]["epsilon"].values() if m.get("recovered") is not None]
                print(
                    f"      eps-greedy recovery on the same results: {sum(theirs)} of {len(theirs)} chains; actor minus eps-greedy (paired, {len(gaps)} chains): {paired(gaps)[0]}"
                )
            for label, policy in (("eps-greedy", "epsilon"), ("UCB1", "ucb1")):
                text, lower, upper = paired([m["total"] - refs[s][policy][r]["total"] for s, r, m in runs])
                found[(pattern, level, policy)] = (lower, upper)
                print(f"      minus {label}: {text}")
            for other in against:
                if other == level or other not in here:
                    continue
                theirs = {(cells[name].state, r): m for name in here[other] for r, m in chains[name]["actor"].items()}
                text, lower, upper = paired([m["total"] - theirs[(s, r)]["total"] for s, r, m in runs if (s, r) in theirs])
                found[(pattern, level, other)] = (lower, upper)
                print(f"      minus {other}: {text}")
    print("\n== Pass criterion of expl-5 (fixed 2026-12-15)")
    one = {}
    for level in levels:
        held = [found[(c, level, "epsilon")][0] <= 0 for c in args.criterion_classes if (c, level, "epsilon") in found]
        one[level] = len(held) == len(args.criterion_classes) and all(held)
        print(f"   1. {level} not shown worse than eps-greedy (interval includes 0 or lies below) in {', '.join(args.criterion_classes)}: {'yes' if one[level] else 'no'}")
    two = [found[(c, first, args.prior_level)][1] < 0 for c in sorted(by_class) if (c, first, args.prior_level) in found]
    two_holds = len(two) == len(by_class) and all(two)
    # with noisy results criterion 2 is 2' (below); a config without the prior level has nothing to compare
    if config.get("noise") is None:
        print(f"   2. {first} below {args.prior_level} (interval below 0) in every class: {'yes' if two_holds else 'no'} ({sum(two)} of {len(by_class)} classes)")
    for level in levels:
        share = sum(coverage[level]) / len(coverage[level]) if coverage[level] else float("nan")
        print(f"   3. {level}: every move tried by press {COVER} in {share:.2f} of the chains (reported; target 0.80)")
    if config.get("noise") is not None:
        # noisy results (expl-6, option C fixed 2026-12-28): criterion 2 is the actor's recovery not worse than eps-greedy's on the same results, paired by chain
        # (both with a bad result on a best move), pooled over the classes, in place of the comparison to the level without results
        held = {}
        for level in levels:
            text, _, upper = paired(recovery_gap[level])
            held[level] = upper >= 0
            print(
                f"   2'. {level} recovery not shown worse than eps-greedy's (interval includes 0 or lies above; expl-6), {len(recovery_gap[level])} chains: {text}: {'yes' if held[level] else 'no'}"
            )
        passed = all(one.get(level, False) and held[level] for level in levels)
        print(f"   PASS (1 and 2' for every level of {', '.join(levels)})" if passed else "   fail (1 and 2' for every level needed)")
        return
    passed = all(one.get(level, False) for level in levels) and two_holds
    print(f"   PASS (1 for every level of {', '.join(levels)}, and 2)" if passed else "   fail (1 for every level and 2 needed)")


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True, help="the testbed sample config of the runs (the games and epoch_games)")
    parser.add_argument("--results", type=Path, required=True, help="its --out folder")
    parser.add_argument("--bar-stationary", type=float, default=0.77)
    parser.add_argument("--bar-switch", type=float, default=0.68)
    parser.add_argument("--prior-level", default="S0", help="state bandits: the level without results (criterion 2 of expl-5; also paired against)")
    parser.add_argument("--criterion-levels", type=lambda text: text.split(","), default=["S1", "S1E"], help="the levels of criterion 1; the first also of 2")
    parser.add_argument("--criterion-classes", type=lambda text: text.split(","), default=["W1D", "D"], help="the classes of criterion 1")
    jobs.arguments(parser)
    parser.set_defaults(run=run)


def run(args: argparse.Namespace) -> None:
    # testbed analyse bandit, also as a plyservice scripts job (jobs.run_as_job)
    jobs.run_as_job(args, analyse_printed, [args.config], [args.results])


def analyse_printed(args: argparse.Namespace) -> None:

    config = json.loads(args.config.read_text())
    cells = {cell.name: cell for cell in read_cells(config)}
    runs = read_runs(args.results)
    for cell in sorted(runs):
        replicates = runs[cell]
        per = []
        for replicate in sorted(replicates):
            samples = replicates[replicate]
            chance = chances_per_game(cells[cell], len(samples))
            result = run_measures(samples, samples[0]["legal"], chance)
            bar = args.bar_switch if result["switch"] is not None else args.bar_stationary
            result["pass"] = result["share_last25"] >= bar and result["within"] and (result["switch"] is not None or not result["locked"])
            per.append(result)
        passes = sum(result["pass"] for result in per)
        verdict = ("PASS" if passes >= 2 else "fail") if len(per) >= 3 else "n/a"
        print(
            f"{cell}: {verdict} ({passes}/{len(per)}); best-arm share last 25: {', '.join(f'{r["share_last25"]:.2f}' for r in per)}; "
            f"first new best after switch: {', '.join(str(r['first_after_switch']) for r in per)}; locked {sum(r['locked'] for r in per)}; "
            f"regret {sum(r['regret'] for r in per) / len(per):.1f} (mean); failed moves {sum(r['failed'] for r in per)}"
        )
        pooled: dict[str, list[int]] = defaultdict(list)
        pooled_u: dict[str, list[int]] = defaultdict(list)
        for result in per:
            for key, values in result["explore"].items():
                pooled[key] += values
            for key, values in result["explore_by_u"].items():
                pooled_u[key] += values
        explore = ", ".join(f"{key} {share(v)[0]:.2f} (n {len(v)})" for key, v in pooled.items())
        by_u = ", ".join(f"{key} {share(v)[0]:.2f} (n {len(v)})" for key, v in sorted(pooled_u.items()))
        print(f"   non-greedy presses: {explore or '-'}" + (f"; by the number: {by_u}" if by_u else ""))
    chains = phased_tables(cells, runs, int(config.get("samples", 0)))
    class_tables(config, cells, chains, args)
