"""The perfect-memory check (tac mem-1): given a memory that holds all the information for the optimal move, does the actor follow it, or deviate on
its own reasoning? Builds the sample_actor.py configs of its two passes and analyses them; asks no LLM itself.

- prior: the decision states of a solved game (plybench StateClass.DECISION: some legal move is not a best move), sampled per stratum (the player to
  move and the number of moves played), each asked with an empty memory in the eval frame. Writes the prior pass's config.
- memories: reads the prior pass; a conflict state is one where the prior plays a best move in at most --conflict of its samples, an agreement state
  one where it always does. Writes the memory pass's config: at most --max-conflict conflict states and --agreement agreement states, each with the
  memories below, on fresh seeds (first_seed), so that the prior's errors that chose a state are not asked again.
- analyse: the share of best moves per memory, on conflict and on agreement states: the mean over states of each state's share, with a 95% bootstrap
  interval over states (the samples of a state are not independent), and the paired difference to the empty memory per state.

The memories are the oracle loss's own lessons (OracleJudge, the text training with oracle feedback writes into the entry, one per line), so they are
what a perfectly trained memory would hold (synthetic: sample_actor.py records them as such):
- answer: the lesson of one best move (seeded among the best): "<a> is a best move here: with best play it draws."
- mistake: the lesson of a non-best move, naming the best ones: on a conflict state the prior's most frequent non-best move (what training writes after
  the agent's own error), on an agreement state a seeded one;
- full: the lessons of every legal move, in the order of their strings;
- noise: unrelated text of the length of full, without moves (any text alone moving the policy is a confound);
- empty: no notes (the prior).

Examples:
    uv run python scripts/perfect_memory.py prior --out experiments/actor_checks/perfect_memory_prior.json
    uv run python scripts/perfect_memory.py memories --prior experiments/actor_checks/perfect_memory_prior.json \\
        --prior-results analysis/tac_actor_checks/perfect_memory_prior --out experiments/actor_checks/perfect_memory.json
    uv run python scripts/perfect_memory.py analyse --config experiments/actor_checks/perfect_memory.json --results analysis/tac_actor_checks/perfect_memory
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from plybench.app import PlyBench
from plybench.common.enums import StateClass
from plybench.core.engine import TurnBasedEngine
from plybench.core.minimax import AVQ, AVQCache, load_or_solve
from plyllm import LLMConfig

from plyagents.textrl.losses.oracle import OracleJudge
from plyagents.textrl.model.assessment import Assessment
from plyagents.textrl.model.step import TextRLStep

ACTOR = "llm[model=gemini:gemini-3.5-flash-lite[thinking_enabled=True]{options}]"
LEVEL = "E"
OPTIONS = ",frame=eval"
MEMORIES = ("empty", "noise", "answer", "mistake", "full")
NOISE = (
    "The weather that week was mild, with light rain in the mornings and clear skies in the afternoons. The market opened early, and the bakery "
    "sold out of bread before noon. A neighbour repaired the fence by the garden, and the children walked to school along the river. In the evening "
    "the library stayed open late, and a small choir practised in the hall next door. "
)
RESAMPLES = 2000


def engine_at(op: PlyBench, game: str, actions: list[int]) -> TurnBasedEngine:
    engine = op.registry.build_engine(op.registry.game_config(game))
    engine.reset()
    for action in actions:
        engine.game.state.apply_action(action)
    return engine


def decision_states(op: PlyBench, game: str) -> tuple[list[tuple[int, int, list[int]]], AVQCache]:
    # every decision state reachable from the start, once: (player to move, moves played, the actions from the start)
    engine = engine_at(op, game, [])
    cache = load_or_solve(engine.game)
    seen: set[tuple[int, str]] = set()
    states: list[tuple[int, int, list[int]]] = []

    def walk(state: Any, path: list[int]) -> None:
        if state.is_terminal():
            return
        player, key = state.current_player(), str(state)
        if (player, key) not in seen:
            seen.add((player, key))
            avq = cache[player, key]
            if avq is not None and avq.classify_state(state.legal_actions(), -1.0) is StateClass.DECISION:
                states.append((player, len(path), path))
        for action in state.legal_actions():
            walk(state.child(action), path + [action])

    walk(engine.game.state.clone(), [])
    return states, cache


def config(states: dict[str, dict[str, Any]], samples: int, first_seed: int, meta: dict[str, Any]) -> dict[str, Any]:
    return {"samples": samples, "first_seed": first_seed, "baseline": LEVEL, "actor": ACTOR, "levels": {LEVEL: OPTIONS}, "states": states, "perfect_memory": meta}


def prior(args: argparse.Namespace) -> None:
    op = PlyBench(LLMConfig())
    states, _ = decision_states(op, args.game)
    strata: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    for player, depth, path in states:
        strata[(player, depth)].append(path)
    rng = np.random.default_rng(args.seed)
    chosen: dict[str, dict[str, Any]] = {}
    for (player, depth), paths in sorted(strata.items()):
        for index in sorted(rng.choice(len(paths), size=min(args.per_stratum, len(paths)), replace=False)):
            chosen[f"p{player}d{depth}s{index}"] = {"game": args.game, "actions": paths[index], "memories": {"empty": {"checkpoint": None, "levels": [LEVEL]}}}
    meta = {"pass": "prior", "seed": args.seed, "per_stratum": args.per_stratum, "strata": {f"p{p}d{d}": len(paths) for (p, d), paths in sorted(strata.items())}}
    args.out.write_text(json.dumps(config(chosen, args.samples, 0, meta), indent=1) + "\n")
    print(f"{len(states)} decision states in {len(strata)} strata; {len(chosen)} chosen, {args.samples} samples each; wrote {args.out}")


def read_samples(results: Path) -> dict[str, list[dict[str, Any]]]:
    # cell -> its samples
    cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in results.glob("*/sample_*.json"):
        record = json.loads(path.read_text())
        cells[record["cell"]].append(record)
    return cells


def best_moves(op: PlyBench, game: str, actions: list[int], cache: AVQCache) -> tuple[TurnBasedEngine, AVQ, dict[str, int], set[str]]:
    # the state's engine, its solved values, its legal moves by string with their numbers, and the best moves
    engine = engine_at(op, game, actions)
    state = engine.game.state
    player = state.current_player()
    avq = cache[player, str(state)]
    assert avq is not None, f"no solved value for {actions}"
    moves = engine.game.get_legal_moves(player)
    numbers = {engine.action_class.from_openspiel(move, engine.interface_transformer).to_llm().string: move.number for move in moves}
    return engine, avq, numbers, {string for string, number in numbers.items() if avq.check_optimal(number)}


def lessons(engine: TurnBasedEngine, numbers: dict[str, int]) -> dict[str, str]:
    # the oracle loss's lesson for each legal move, as training writes it
    judge = OracleJudge()
    judge.initialize(engine.game)
    state = engine.game.state
    legal = tuple(numbers)
    out = {}
    for action in legal:
        step = TextRLStep("", action, state.current_player(), str(state), legal, tuple(numbers[a] for a in legal))
        out[action] = judge.judge(step, Assessment(None, "")).lesson
    return out


def noise(length: int) -> str:
    # whole sentences of the unrelated text, repeated, until about the given length
    sentences = [sentence.strip() + "." for sentence in NOISE.split(".") if sentence.strip()]
    out: list[str] = []
    while len(" ".join(out)) < length:
        out.append(sentences[len(out) % len(sentences)])
    return " ".join(out)


def best_share(records: list[dict[str, Any]], best: set[str]) -> float:
    # a failed move counts as not best
    return sum(record["action"] in best for record in records) / len(records)


def memories(args: argparse.Namespace) -> None:
    op = PlyBench(LLMConfig())
    prior_config = json.loads(args.prior.read_text())
    samples = read_samples(args.prior_results)
    rng = np.random.default_rng(args.seed)
    cache = load_or_solve(engine_at(op, prior_config["states"][next(iter(prior_config["states"]))]["game"], []).game)
    conflict, agreement, partial = [], [], 0
    for name, spec in prior_config["states"].items():
        records = samples.get(f"{name}_empty_{LEVEL}", [])
        if len(records) < prior_config["samples"]:
            raise SystemExit(f"{name}: {len(records)} of {prior_config['samples']} prior samples; finish the prior pass first")
        _, _, _, best = best_moves(op, spec["game"], spec["actions"], cache)
        hits = sum(record["action"] in best for record in records)
        if hits <= args.conflict:
            conflict.append(name)
        elif hits == len(records):
            agreement.append(name)
        else:
            partial += 1
    picked_conflict = sorted(rng.choice(conflict, size=min(args.max_conflict, len(conflict)), replace=False).tolist()) if conflict else []
    picked_agreement = sorted(rng.choice(agreement, size=min(args.agreement, len(agreement)), replace=False).tolist()) if agreement else []
    states: dict[str, dict[str, Any]] = {}
    for name, kind in [(n, "conflict") for n in picked_conflict] + [(n, "agreement") for n in picked_agreement]:
        spec = prior_config["states"][name]
        engine, _, numbers, best = best_moves(op, spec["game"], spec["actions"], cache)
        texts = lessons(engine, numbers)
        others = sorted(set(numbers) - best)
        prior_moves = Counter(record["action"] for record in samples[f"{name}_empty_{LEVEL}"] if record["action"] in others)
        wrong = prior_moves.most_common(1)[0][0] if kind == "conflict" and prior_moves else others[int(rng.integers(len(others)))]
        full = "\n".join(texts[action] for action in sorted(numbers))
        notes = {
            "noise": noise(len(full)),
            "answer": texts[sorted(best)[int(rng.integers(len(best)))]],
            "mistake": texts[wrong],
            "full": full,
        }
        memories_spec: dict[str, Any] = {"empty": {"checkpoint": None, "levels": [LEVEL]}}
        memories_spec |= {memory: {"notes": notes[memory], "levels": [LEVEL]} for memory in MEMORIES if memory != "empty"}
        states[name] = {"game": spec["game"], "actions": spec["actions"], "class": kind, "memories": memories_spec}
    meta = {
        "pass": "memories",
        "seed": args.seed,
        "prior": str(args.prior),
        "conflict_at_most": args.conflict,
        "found": {"conflict": len(conflict), "agreement": len(agreement), "partial": partial},
    }
    args.out.write_text(json.dumps(config(states, args.samples, args.first_seed, meta), indent=1) + "\n")
    print(
        f"prior: {len(conflict)} conflict, {len(agreement)} agreement, {partial} in between, of {len(prior_config['states'])} states; "
        f"chosen {len(picked_conflict)} conflict and {len(picked_agreement)} agreement states, {len(MEMORIES)} memories, {args.samples} samples each; wrote {args.out}"
    )


def bootstrap(values: list[float], rng: np.random.Generator) -> tuple[float, float, float]:
    # the mean and its 95% percentile bootstrap interval over the values (states)
    data = np.array(values, dtype=float)
    means = rng.choice(data, size=(RESAMPLES, len(data)), replace=True).mean(axis=1)
    return float(data.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def analyse(args: argparse.Namespace) -> None:
    op = PlyBench(LLMConfig())
    memory_config = json.loads(args.config.read_text())
    samples = read_samples(args.results)
    rng = np.random.default_rng(0)
    first = next(iter(memory_config["states"].values()))
    cache = load_or_solve(engine_at(op, first["game"], []).game)
    shares: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    missing = 0
    for name, spec in memory_config["states"].items():
        _, _, _, best = best_moves(op, spec["game"], spec["actions"], cache)
        for memory in spec["memories"]:
            records = samples.get(f"{name}_{memory}_{LEVEL}", [])
            if len(records) < memory_config["samples"]:
                missing += 1
                continue
            shares[(spec["class"], memory)][name] = best_share(records, best)
    if missing:
        print(f"{missing} cells not complete: left out")
    for kind in ("conflict", "agreement"):
        empty = shares.get((kind, "empty"), {})
        print(f"\n{kind} states")
        for memory in MEMORIES:
            per_state = shares.get((kind, memory), {})
            if not per_state:
                continue
            mean, lower, upper = bootstrap(list(per_state.values()), rng)
            line = f"   {memory:8} best-move share {mean:.2f} [{lower:.2f}, {upper:.2f}] over {len(per_state)} states"
            paired = [per_state[name] - empty[name] for name in per_state if name in empty]
            if memory != "empty" and paired:
                d, dl, du = bootstrap(paired, rng)
                line += f"; minus empty (paired) {d:+.2f} [{dl:+.2f}, {du:+.2f}]" + (", excludes 0" if dl > 0 or du < 0 else ", includes 0")
            print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("prior", help="write the prior pass's config")
    one.add_argument("--game", default="tic_tac_toe:")
    one.add_argument("--per-stratum", type=int, default=20)
    one.add_argument("--samples", type=int, default=4)
    one.add_argument("--seed", type=int, default=0)
    one.add_argument("--out", type=Path, required=True)
    two = commands.add_parser("memories", help="read the prior pass and write the memory pass's config")
    two.add_argument("--prior", type=Path, required=True, help="the prior pass's config")
    two.add_argument("--prior-results", type=Path, required=True, help="its --out folder")
    two.add_argument("--conflict", type=int, default=2, help="a conflict state: best moves in at most this many prior samples")
    two.add_argument("--max-conflict", type=int, default=60)
    two.add_argument("--agreement", type=int, default=30)
    two.add_argument("--samples", type=int, default=10)
    two.add_argument("--first-seed", type=int, default=1000, help="the memory pass's first seed, apart from the prior pass's")
    two.add_argument("--seed", type=int, default=0)
    two.add_argument("--out", type=Path, required=True)
    three = commands.add_parser("analyse", help="the best-move shares of the memory pass")
    three.add_argument("--config", type=Path, required=True)
    three.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    {"prior": prior, "memories": memories, "analyse": analyse}[args.command](args)


if __name__ == "__main__":
    main()
