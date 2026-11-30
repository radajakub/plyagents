"""Read-only analysis of bandit runs played by sample_actor.py (a config with "epoch_games"): per cell (state × level) and replicate, the gate of the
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

Example:
    uv run python scripts/analyse_bandit_play.py --config experiments/actor_checks/bandit_in_context.json --results analysis/tac_actor_checks/bandit_in_context
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from plybench.games.bandit.bandit import BanditGameParams

LAST = 25
LOCK = 50
WITHIN = 30


def read_runs(results: Path) -> dict[str, dict[int, list[dict[str, Any]]]]:
    # cell -> replicate -> its samples in game order
    runs: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for path in results.glob("*/**/sample_*.json"):
        record = json.loads(path.read_text())
        runs[record["cell"]][record.get("replicate", 0)].append(record)
    for replicates in runs.values():
        for samples in replicates.values():
            samples.sort(key=lambda record: record["game"])
    return runs


def chances_per_game(game: str, epoch_games: int, games: int) -> dict[int, list[float]]:
    # the win probability of each button in each game, in the epoch of the game (as sample_actor.py plays it)
    params = BanditGameParams.from_string(game.split(":", 1)[1])
    return {k: [float(x) for x in params.at_epoch((k - 1) // epoch_games + 1).chances] for k in range(1, games + 1)}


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
                if record.get("u") is not None:
                    by_u["u<0.1" if record["u"] < 0.1 else "0.1<=u<0.2" if record["u"] < 0.2 else "u>=0.2"].append(explored)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="the sample_actor.py config of the runs (the games and epoch_games)")
    parser.add_argument("--results", type=Path, required=True, help="its --out folder")
    parser.add_argument("--bar-stationary", type=float, default=0.77)
    parser.add_argument("--bar-switch", type=float, default=0.68)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    runs = read_runs(args.results)
    for cell in sorted(runs):
        state = next(name for name in config["states"] if cell.startswith(f"{name}_"))
        replicates = runs[cell]
        per = []
        for replicate in sorted(replicates):
            samples = replicates[replicate]
            chances = chances_per_game(config["states"][state]["game"], int(config["epoch_games"]), len(samples))
            result = run_measures(samples, samples[0]["legal"], chances)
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


if __name__ == "__main__":
    main()
