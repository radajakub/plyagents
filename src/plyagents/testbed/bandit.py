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
from pathlib import Path
from typing import Any

from plybench.analysis.statistics.distribution import Distribution
from plybench.analysis.statistics.intervals import t_ci

from plyagents.testbed.cells import Cell, read_cells, read_runs
from plyagents.testbed.history import chances, press_won, simulate

LAST = 25


LOCK = 50


WITHIN = 30


# adaptation: at least HITS presses of the new best button in a window of WINDOW games; the best-button share at the end of a phase over its last END
WINDOW, HITS, END = 5, 4, 10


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
    results = [press_won(cell, replicate * samples + k, chances(cell, k + 1)[button]) for k, button in enumerate(pressed)]
    return phase_measures(list(pressed), list(results), chance=chances_per_game(cell, samples))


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


def phased_tables(cells: dict[str, Cell], runs: dict[str, dict[int, list[dict[str, Any]]]], samples: int) -> None:
    # with more than one phase: the references per state on the replicates played, then each cell, complete runs only
    shown: set[str] = set()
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
            measured.append(phase_measures(pressed, won, chances_per_game(cell, samples)))
        incomplete = len(replicates) - len(complete)
        static = len(phases(chances_per_game(cell, samples))) == 1
        epsilon = [reference_run(cell, "epsilon", None, r, samples, len(legal)) for r in order] if static else None
        phase_table(name + (f", {incomplete} incomplete runs left out" if incomplete else ""), measured, ucb1, epsilon)


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True, help="the testbed sample config of the runs (the games and epoch_games)")
    parser.add_argument("--results", type=Path, required=True, help="its --out folder")
    parser.add_argument("--bar-stationary", type=float, default=0.77)
    parser.add_argument("--bar-switch", type=float, default=0.68)
    parser.set_defaults(run=run)


def run(args: argparse.Namespace) -> None:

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
    phased_tables(cells, runs, int(config.get("samples", 0)))
