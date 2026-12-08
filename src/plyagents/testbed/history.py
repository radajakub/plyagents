from __future__ import annotations

import math

import numpy as np
from plybench.games.bandit.bandit import BanditGameParams
from plybench.utils.seed import derive_seed

from plyagents.testbed.cells import Cell, Draw, Press
from plyagents.textrl.critics.tabular import TabularCritic
from plyagents.textrl.model.table import Sample, TableUpdate
from plyagents.textrl.player import TextRLPlayer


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
    if cell.prompt is not None:
        return "{u}" in cell.prompt.template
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
