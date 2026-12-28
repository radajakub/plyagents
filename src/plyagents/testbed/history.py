from __future__ import annotations

import math
from functools import cache

import numpy as np
from plybench.analysis.positions import engine_at
from plybench.games.bandit.bandit import BanditGameParams
from plybench.games.builtins import register_builtin_games
from plybench.registry import Registry
from plybench.utils.seed import derive_seed

from plyagents.testbed.cells import Cell, Draw, Press
from plyagents.textrl.critics.tabular import TabularCritic
from plyagents.textrl.model.table import Sample, TableUpdate
from plyagents.textrl.player import TextRLPlayer


@cache
def state_values(game: str) -> tuple[float, ...]:
    # the value of each legal move of a state bandit (listed order) on the scale of a win probability, (Q + 1) / 2: 1 a win, 0.5 a draw, 0 a loss under best
    # play, which is the mover's return after the move
    registry = Registry()
    register_builtin_games(registry)
    engine = engine_at(registry, game, [])
    state, mover = engine.game.state, engine.game.get_player()
    return tuple((state.child(move.number).returns()[mover] + 1) / 2 for move in engine.game.get_legal_moves(mover))


def floor_regret(values: list[float]) -> float:
    # the expected regret of trying every move once in random order and then the best, over any number of presses of at least the number of moves: a worse move is
    # tried before the first of the m best ones with probability 1 / (m + 1), and costs its gap
    best = max(values)
    best_count = sum(1 for value in values if value == best)
    return sum(best - value for value in values if value < best) / (best_count + 1)


def pattern_floor(values: list[float]) -> float:
    # the floor of expl-5 by pattern (2026-12-27): where a win exists, stop at the first win (floor_regret); with no win, every move must be tried to know
    # that none wins, so the floor is the sum of the gaps
    best = max(values)
    return floor_regret(values) if best == 1.0 else sum(best - value for value in values)


def chances(cell: Cell, game: int) -> list[float]:
    # the win probability of each button (listed order) in a game: the schedule's from that game on, or the game's in the epoch of the game; of a state
    # bandit the value of each move, fixed
    if cell.state_bandit:
        return list(state_values(cell.game))
    if cell.schedule is not None:
        return list(next(p for start, p in reversed(cell.schedule) if start <= game))
    params = BanditGameParams.from_string(cell.game.split(":", 1)[1])
    return [float(x) for x in params.at_epoch((game - 1) // (cell.epoch_games or 1) + 1).chances]


def outcome_number(seed_index: int) -> float:
    # the uniform number that decides the outcome of a game, whichever button is pressed: seeded by the sample alone, so a simulated policy on the
    # same replicate gets the same outcome for the same button
    return float(np.random.default_rng(derive_seed(seed_index, "outcome")).random())


def press_won(cell: Cell, seed_index: int, probability: float) -> bool:
    # whether a press of a button with this win probability wins: the outcome number is below it; of a state bandit the move wins only when it wins under best
    # play (a draw is not won)
    return probability > 0.5 if cell.state_bandit else outcome_number(seed_index) < probability


def play(cell: Cell, draw: Draw, legal: list[str], action: str | None) -> tuple[str, float] | None:
    # the press played: won when the outcome number is below the button's win probability in the game; None without play. A state bandit's move has its
    # value as the result: won, drawn or lost
    if not cell.plays or action is None:
        return None
    probability = chances(cell, draw.game)[legal.index(action)]
    if cell.state_bandit:
        return ("won" if probability > 0.5 else "drawn" if probability == 0.5 else "lost"), probability
    return ("won" if outcome_number(draw.seed_index) < probability else "lost"), probability


def simulate(cell: Cell, policy: str, window: int | None, replicate: int, samples: int, buttons: int) -> list[int]:
    # a reference policy on the outcome numbers of a replicate: "ucb1" (bonus sqrt(2 ln t / n)) or "epsilon" (greedy, another button with probability
    # 0.1); each button once first; on all earlier games or the last `window`; returns the button pressed in each game
    pressed: list[tuple[int, float]] = []
    rng = np.random.default_rng(derive_seed(replicate, policy, "epsilon"))
    for k in range(samples):
        game, seen = k + 1, (pressed[-window:] if window is not None else pressed)
        n = [sum(1 for button, _ in seen if button == b) for b in range(buttons)]
        wins = [sum(reward for button, reward in seen if button == b) for b in range(buttons)]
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
        # the reward of a press: 1 for a win and 0 otherwise; of a state bandit the move's value, so a draw is worth half
        probability = chances(cell, game)[choice]
        pressed.append((choice, probability if cell.state_bandit else float(outcome_number(replicate * samples + k) < probability)))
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
    played = [(action, 1.0 if outcome == "won" else 0.0 if outcome == "drawn" else -1.0) for action, outcome in earlier if outcome is not None]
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
