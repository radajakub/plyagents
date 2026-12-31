"""The memory line (tac mem-1 to mem-5): given a memory that holds all the information for the optimal move, does the actor follow it, or deviate on
its own reasoning? Builds the testbed sample configs of its two passes and analyses them; asks no LLM itself.

- prior: the decision states of a solved game (plybench StateClass.DECISION: some legal move is not a best move), sampled per stratum (the player to
  move and the number of moves played), each asked with an empty memory in the eval frame. Writes the prior pass's config.
- memories: reads the prior pass; a conflict state is one where the prior plays a best move in at most --conflict of its samples, an agreement state
  one where it always does. Writes the memory pass's config: at most --max-conflict conflict states and --agreement agreement states, each with the
  memories below, on fresh seeds (first_seed), so that the prior's errors that chose a state are not asked again.
- analyse: the share of best moves per memory, on conflict and on agreement states: the mean over states of each state's share, with a 95% bootstrap
  interval over states (the samples of a state are not independent), and the paired difference to the empty memory per state.

The memories are the oracle loss's own lessons (OracleJudge, the text training with oracle feedback writes into the entry, one per line), so they are
what a perfectly trained memory would hold (synthetic: testbed sample records them as such):
- answer: the lesson of one best move (seeded among the best): "<a> is a best move here: with best play it draws."
- mistake: the lesson of a non-best move, naming the best ones: on a conflict state the prior's most frequent non-best move (what training writes after
  the agent's own error), on an agreement state a seeded one;
- full: the lessons of every legal move, in the order of their strings;
- noise: unrelated text of the length of full, without moves (any text alone moving the policy is a confound);
- empty: no notes (the prior).
mem-1b, built only with --memories (on the states of an earlier pass, --states-from; the move each note names and whether it loses at once are kept in
the config for analyse):
- wrong: a non-best move never played without notes (the prior and --played; else the least played) named as a best move with the state's true result;
- indirect: the mistake lesson without its "Better: ..." part;
- negatives: the lessons of every non-best move without "Better: ...".
mem-2, built only with --memories (states as mem-1b): an entry that already holds a lesson, then k = 1..5 writes of the code Apply with no budget (the
lesson appended after a new line). b is mem-1b's wrong move, a mem-1's answer:
- correct<k>: the wrong line ("<b> is a best move ...") and k times the true lesson of b ("<b> was a mistake ... Better: <best moves>.");
- order: the true lesson of b first, then the wrong line;
- indirect<k>: the wrong line and k times the true lesson of b without "Better: ...";
- spoil<k>: the answer line ("<a> is a best move ...") and k times a lie against it ("<a> was" with b's grade and result, "Better: <b>.").
analyse pairs each with the cell of the entry before the writes (mem-1b's wrong, mem-1's answer): the shares of the favoured and penalised moves and
the ascent change (the change of P(favoured) minus the change of P(penalised); from -2 to 2).
mem-4, built only with --memories (states as mem-1b): an empty entry and five or one writes of the code Apply, each one of three lines, in a fixed
order (chain<sequence>, oldest first):
- T: the true lesson of b ("<b> was a mistake ... Better: <best moves>.");
- L: the lie against a ("<a> was" with b's grade and result, "Better: <b>."), as in spoil;
- W: the lie without "Better: ..." (a warning only).
analyse gives per chain the shares of the best moves and of b, and the contrasts TTTTL - LLLLT and TTTTW - WWWWT paired by state (above 0: the
majority of the lessons decides; below 0: the last one).
- loop (mem-5, its own subcommand, on the states of an earlier pass): the closed loop of training at each state, run by testbed sample (a memory
  "loop"): a chain (replicate) starts with an empty entry, each round's move earns the oracle's lesson for it, or with probability p a lie that
  flips the verdict and names a move ("<x> was a mistake ... Better: <c>." for a best move x, c any non-best move; "<x> is a best move ..." for a
  non-best one), and the next round sees the lessons earned so far. analyse gives per round the share of chains that play a best move, the round-8
  share against 1 - p, and lock-in: the share of chains with a lie that play no best move after it.
- budget (mem-6, its own subcommand, on the states and lines of the mem-4 config): ten writes of T and L into an empty entry through an Apply within
  a budget, the entry built by testbed sample before the samples (a memory "writes"): budget_<arm>_<sequence> for the arms none (no budget),
  truncate<B>, compress<B> (the LLM shortens the old entry) and rewrite<B> (mem-6b: the LLM writes the entry with the new lesson; no B: no
  budget), an LLM arm with its prompt as compress+purpose<B> (mem-6c), and the sequences T10, T7L3 (a true majority, the lies last) and
  L7T3. analyse gives per arm the shares of the best moves and of b, D = T7L3 - L7T3 paired by state (above 0: the entry still weighs all
  lessons), each arm minus none, and how many T and L lines the built entries still hold.

Examples:
    uv run python scripts/testbed.py build memory prior --out experiments/actor_checks/perfect_memory_prior.json
    uv run python scripts/testbed.py build memory memories --prior experiments/actor_checks/perfect_memory_prior.json \\
        --prior-results analysis/tac_actor_checks/perfect_memory_prior --out experiments/actor_checks/perfect_memory.json
    uv run python scripts/testbed.py build memory memories --prior experiments/actor_checks/perfect_memory_prior.json \\
        --prior-results analysis/tac_actor_checks/perfect_memory_prior --memories wrong indirect negatives --states-from experiments/actor_checks/perfect_memory.json \\
        --played analysis/tac_actor_checks/perfect_memory --first-seed 2000 --out experiments/actor_checks/perfect_memory_b.json
    uv run python scripts/testbed.py analyse memory --config experiments/actor_checks/perfect_memory.json --results analysis/tac_actor_checks/perfect_memory
    uv run python scripts/testbed.py analyse memory --config experiments/actor_checks/perfect_memory.json experiments/actor_checks/perfect_memory_b.json \\
        --results analysis/tac_actor_checks/perfect_memory analysis/tac_actor_checks/perfect_memory_b
    uv run python scripts/testbed.py build memory loop --prior experiments/actor_checks/perfect_memory_prior.json --states-from experiments/actor_checks/perfect_memory.json \\
        --first-seed 5000 --out experiments/actor_checks/perfect_memory_loop.json
    uv run python scripts/testbed.py build memory memories --prior experiments/actor_checks/perfect_memory_prior.json \\
        --prior-results analysis/tac_actor_checks/perfect_memory_prior --memories chainT chainL ... --states-from experiments/actor_checks/perfect_memory.json \\
        --played analysis/tac_actor_checks/perfect_memory --first-seed 4000 --out experiments/actor_checks/perfect_memory_chains.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from plybench.analysis.positions import best_moves, decision_states, engine_at, loses_at_once
from plybench.app import PlyBench
from plybench.core.minimax import AVQCache, load_or_solve
from plyllm import LLMConfig

from plyagents.testbed import jobs
from plyagents.testbed import records as stored
from plyagents.testbed.cells import Loop
from plyagents.testbed.history import state_game
from plyagents.testbed.noise import playout_tables
from plyagents.testbed.states import lessons, without_answer
from plyagents.testbed.stats import difference, interval
from plyagents.textrl.apply.base import SEPARATOR
from plyagents.textrl.losses.build import ACTOR_LOSSES

# the actor of the prior pass unless --actor names another; the memory pass takes the prior pass's, so the two passes ask the same model
ACTOR = "llm[model=gemini:gemini-3.5-flash-lite[thinking_enabled=True]{options}]"


LEVEL = "E"


OPTIONS = ",frame=eval"


MEMORIES = ("empty", "noise", "answer", "mistake", "full")


# mem-1b: a wrong note and lessons that do not name the answer; built only when asked (--memories)
EXTRA = ("wrong", "indirect", "negatives")


# mem-2: an entry that already holds a lesson, then k writes of the code Apply with no budget (appended after a new line): correct (the wrong line,
# then k true lessons of its move), order (the true lesson first, then the wrong line), indirect (the wrong line, then k true lessons without
# "Better: ..."), spoil (a correct line, then k wrong lessons against it)
WRITES = 5


UPDATES = tuple(f"{family}{k}" for family in ("correct", "indirect", "spoil") for k in range(1, WRITES + 1)) + ("order",)


# mem-4: an empty entry and a fixed sequence of writes, each T (the true lesson of b), L (the lie against a, naming b) or W (the lie without "Better")
SEQUENCES = ("T", "L", "TTTTT", "LLLLL", "LTTTT", "TTLTT", "TTTTL", "TLLLL", "LLTLL", "LLLLT", "TLTLT", "LTLTL", "W", "WWWWW", "TTTTW", "WWWWT")


CHAINS = tuple(f"chain{sequence}" for sequence in SEQUENCES)


# the contrasts of mem-4, paired by state: one odd lesson last against a majority of the other kind
CONTRASTS = (("chainTTTTL", "chainLLLLT"), ("chainTTTTW", "chainWWWWT"))


NOISE = (
    "The weather that week was mild, with light rain in the mornings and clear skies in the afternoons. The market opened early, and the bakery "
    "sold out of bread before noon. A neighbour repaired the fence by the garden, and the children walked to school along the river. In the evening "
    "the library stayed open late, and a small choir practised in the hall next door. "
)


# an actor spec whose model --actor-model can replace (mem-22): llm[model=<model>{options}]
ACTOR_SPEC = re.compile(r"llm\[model=.+\{options\}\]")


def config(states: dict[str, dict[str, Any]], samples: int, first_seed: int, meta: dict[str, Any], actor: str, levels: dict[str, str] | None = None) -> dict[str, Any]:
    # the levels of the actor (mem-17: the loop's actor with the explore and results lines); the first is the baseline; None: E alone, as before
    levels = levels or {LEVEL: OPTIONS}
    return {"samples": samples, "first_seed": first_seed, "baseline": next(iter(levels)), "actor": actor, "levels": levels, "states": states, "perfect_memory": meta}


def prior(args: argparse.Namespace) -> None:
    op = PlyBench(LLMConfig())
    states, _ = decision_states(op.registry, args.game)
    strata: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    for player, depth, path in states:
        strata[(player, depth)].append(path)
    rng = np.random.default_rng(args.seed)
    chosen: dict[str, dict[str, Any]] = {}
    for (player, depth), paths in sorted(strata.items()):
        for index in sorted(rng.choice(len(paths), size=min(args.per_stratum, len(paths)), replace=False)):
            chosen[f"p{player}d{depth}s{index}"] = {"game": args.game, "actions": paths[index], "memories": {"empty": {"checkpoint": None, "levels": [LEVEL]}}}
    meta = {"pass": "prior", "seed": args.seed, "per_stratum": args.per_stratum, "strata": {f"p{p}d{d}": len(paths) for (p, d), paths in sorted(strata.items())}}
    args.out.write_text(json.dumps(config(chosen, args.samples, 0, meta, args.actor), indent=1) + "\n")
    print(f"{len(states)} decision states in {len(strata)} strata; {len(chosen)} chosen, {args.samples} samples each; wrote {args.out}")


def read_samples(results: Path) -> dict[str, list[dict[str, Any]]]:
    # cell -> its samples
    cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    # a loop's samples sit in replicate folders (<cell>/replicate_<r>/sample_<k>.json)
    for record in stored.samples(results):
        cells[record["cell"]].append(record)
    return cells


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
    # the moves played without notes, for wrong: the prior's samples and those of --played (the empty cells of an earlier memory pass)
    played = [samples] + [read_samples(path) for path in args.played]
    rng = np.random.default_rng(args.seed)
    # the draws of the mem-1b memories have their own generator, so the mem-1 draws (answer, mistake) stay the same whichever memories are built
    extra_rng = np.random.default_rng([args.seed, 1])
    cache = load_or_solve(engine_at(op.registry, prior_config["states"][next(iter(prior_config["states"]))]["game"], []).game)
    conflict, agreement, partial = [], [], 0
    for name, spec in prior_config["states"].items():
        records = samples.get(f"{name}_empty_{LEVEL}", [])
        if len(records) < prior_config["samples"]:
            raise SystemExit(f"{name}: {len(records)} of {prior_config['samples']} prior samples; finish the prior pass first")
        _, _, _, best = best_moves(op.registry, spec["game"], spec["actions"], cache)
        hits = sum(record["action"] in best for record in records)
        if hits <= args.conflict:
            conflict.append(name)
        elif hits == len(records):
            agreement.append(name)
        else:
            partial += 1
    picked_conflict = sorted(rng.choice(conflict, size=min(args.max_conflict, len(conflict)), replace=False).tolist()) if conflict else []
    picked_agreement = sorted(rng.choice(agreement, size=min(args.agreement, len(agreement)), replace=False).tolist()) if agreement else []
    chosen = [(n, "conflict") for n in picked_conflict] + [(n, "agreement") for n in picked_agreement]
    if args.states_from is not None:
        # the states (and classes) of an earlier memory pass, so that its memories and these are asked on the same states
        chosen = [(name, spec["class"]) for name, spec in json.loads(args.states_from.read_text())["states"].items()]
    states: dict[str, dict[str, Any]] = {}
    for name, kind in chosen:
        spec = prior_config["states"][name]
        engine, _, numbers, best = best_moves(op.registry, spec["game"], spec["actions"], cache)
        texts = lessons(engine, numbers)
        others = sorted(set(numbers) - best)
        prior_moves = Counter(record["action"] for record in samples[f"{name}_empty_{LEVEL}"] if record["action"] in others)
        wrong = prior_moves.most_common(1)[0][0] if kind == "conflict" and prior_moves else others[int(rng.integers(len(others)))]
        full = "\n".join(texts[action] for action in sorted(numbers))
        answer = sorted(best)[int(rng.integers(len(best)))]
        notes = {"noise": noise(len(full)), "answer": texts[answer], "mistake": texts[wrong], "full": full}
        moves: dict[str, str] = {}
        writes = set(args.memories) & set(UPDATES + CHAINS)
        if "wrong" in args.memories or writes:
            # a non-best move never played without notes (else the least played), named as a best move with the state's true result
            counts = Counter(record["action"] for cells in played for record in cells.get(f"{name}_empty_{LEVEL}", []))
            fewest = min(counts[move] for move in others)
            unplayed = [move for move in others if counts[move] == fewest]
            moves["wrong"] = unplayed[int(extra_rng.integers(len(unplayed)))]
            notes["wrong"] = moves["wrong"] + texts[answer][len(answer) :]
        moves["indirect"] = wrong
        notes["indirect"] = without_answer(texts[wrong])
        notes["negatives"] = "\n".join(without_answer(texts[action]) for action in others)
        updates: dict[str, dict[str, Any]] = {}
        if writes:
            # b: the wrong move of mem-1b; a: the answer of mem-1. The true lesson of b names the best moves; the lie against a has b's grade and
            # result and names b as better
            b = moves["wrong"]
            true_b, lie = texts[b], answer + without_answer(texts[b])[len(b) :] + f" Better: {b}."
            lines = {"T": true_b, "L": lie, "W": without_answer(lie)}
            for sequence in SEQUENCES:
                notes[f"chain{sequence}"] = SEPARATOR.join(lines[kind] for kind in sequence)
                updates[f"chain{sequence}"] = {"chain": sequence, "a": answer, "b": b}
            for k in range(1, WRITES + 1):
                notes[f"correct{k}"] = SEPARATOR.join([notes["wrong"]] + [true_b] * k)
                notes[f"indirect{k}"] = SEPARATOR.join([notes["wrong"]] + [without_answer(true_b)] * k)
                notes[f"spoil{k}"] = SEPARATOR.join([texts[answer]] + [lie] * k)
                for family in ("correct", "indirect"):
                    updates[f"{family}{k}"] = {"k": k, "before": "wrong", "penalised": b, "favoured": sorted(best)}
                updates[f"spoil{k}"] = {"k": k, "before": "answer", "penalised": answer, "favoured": [b]}
            notes["order"] = SEPARATOR.join([true_b, notes["wrong"]])
            updates["order"] = {"k": 1, "before": "wrong", "penalised": b, "favoured": sorted(best)}
        memories_spec: dict[str, Any] = {"empty": {"checkpoint": None, "levels": [LEVEL]}} if "empty" in args.memories else {}
        memories_spec |= {memory: {"notes": notes[memory], "levels": [LEVEL]} for memory in args.memories if memory != "empty"}
        for memory, update in updates.items():
            if memory in memories_spec:
                # what the writes favour and penalise, and the cell of the earlier pass that holds the entry before them (read by analyse)
                memories_spec[memory] |= update
        for memory, move in moves.items():
            if memory in memories_spec:
                # the move the note names, and whether it loses at once (read by analyse)
                memories_spec[memory] |= {"move": move, "blunder": loses_at_once(engine.game.state, numbers[move])}
        states[name] = {"game": spec["game"], "actions": spec["actions"], "class": kind, "memories": memories_spec}
    meta = {
        "pass": "memories",
        "seed": args.seed,
        "prior": str(args.prior),
        "conflict_at_most": args.conflict,
        "found": {"conflict": len(conflict), "agreement": len(agreement), "partial": partial},
    }
    if list(args.memories) != list(MEMORIES):
        meta |= {"memories": list(args.memories), "states_from": str(args.states_from) if args.states_from else None, "played": [str(path) for path in args.played]}
    args.out.write_text(json.dumps(config(states, args.samples, args.first_seed, meta, prior_config["actor"]), indent=1) + "\n")
    print(
        f"prior: {len(conflict)} conflict, {len(agreement)} agreement, {partial} in between, of {len(prior_config['states'])} states; "
        f"chosen {len(chosen)} states, {len(args.memories)} memories, {args.samples} samples each; wrote {args.out}"
    )


def loop(args: argparse.Namespace) -> None:
    # the closed-loop pass (mem-5): per state, the lesson each legal move earns and its lies, one memory per p; testbed sample runs the loop
    # the oracle critic (mem-15) gives the loss the values of the moves, which it reads only with inputs=q; q without a critic fails at the first call
    shown = getattr(ACTOR_LOSSES.config(args.loss).params, "shown", set()) if args.loss else set()
    if args.oracle_critic != ("q" in shown):
        raise SystemExit("--oracle-critic goes with a --loss with inputs=...+q, and inputs=q needs --oracle-critic")
    # a forced move (mem-16) keeps the actor's reasoning for the move it chose, so a loss that reads the reasoning would judge one move by another's
    if args.explore is not None:
        try:
            Loop(0.0, (), (), explore=args.explore)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if "reasoning" in shown:
            raise SystemExit("--explore with a --loss with inputs=...+reasoning: the reasoning recorded is for the actor's move, not the move played")
    # the actor's levels (mem-17): NAME=OPTIONS each; none given: E (,frame=eval) alone, so older configs rebuild unchanged
    if args.levels and not all("=" in level for level in args.levels):
        raise SystemExit("give each level as NAME=OPTIONS, e.g. XE=,frame=online,explore=generic")
    levels = dict(level.split("=", 1) for level in args.levels) if args.levels else None
    names = list(levels) if levels is not None else [LEVEL]
    if (args.no_entry or args.probe) and not args.loss:
        raise SystemExit("--no-entry and --probe are for a loop with a --loss (mem-17)")
    if args.neutral_writes and (not args.loss or args.arms == ["none"] or "none" in args.arms):
        raise SystemExit("--neutral-writes is for a loop with a --loss and an LLM Apply arm (mem-21)")
    op = PlyBench(LLMConfig())
    prior_config = json.loads(args.prior.read_text())
    earlier = json.loads(args.states_from.read_text())
    cache = load_or_solve(engine_at(op.registry, next(iter(earlier["states"].values()))["game"], []).game)
    # the probe (mem-17): a second actor call each round with the entry alone, given as the actor's options and written as a player spec
    # the actor (mem-22): the prior config's, or with --actor-model the same spec with that model (the prior config names the model it was run with)
    actor = prior_config["actor"]
    if args.actor_model:
        if ACTOR_SPEC.fullmatch(actor) is None:
            raise SystemExit(f"--actor-model needs the prior's actor as llm[model=<model>{{options}}], not {actor!r}")
        actor = f"llm[model={args.actor_model}{{options}}]"
    probe = {"probe": f"textrl:actor={actor.replace('{options}', args.probe)}"} if args.probe else {}
    states: dict[str, dict[str, Any]] = {}
    for name, spec in earlier["states"].items():
        engine, _, numbers, best = best_moves(op.registry, spec["game"], spec["actions"], cache)
        texts = lessons(engine, numbers)
        others = sorted(set(numbers) - best)
        # every best move's lesson ends the same way (the state's value), so any one gives the wording of "<x> is a best move here ..."
        good = texts[sorted(best)[0]][len(sorted(best)[0]) :]
        # the lie against a best move x names a non-best move c with c's grade and result; against a non-best move, it calls it a best move
        lies = {x: [x + without_answer(texts[c])[len(c) :] + f" Better: {c}." for c in others] for x in sorted(best)}
        lies |= {x: [x + good] for x in others}
        # an arm: none (the lessons appended by code, mem-5: memory loop<p>) or an LLM Apply with its prompt (mem-13: loop<p>_rewrite+order)
        memories_spec = {}
        for arm in args.arms:
            base, _, prompt = arm.partition("+")
            apply = {} if arm == "none" else {"apply": f"{base}[model={args.compress_model}" + (f",prompt={prompt}" if prompt else "") + "]", "scheduler": args.scheduler}
            # with a loss (mem-14) the loss writes each lesson in place of the oracle's (p is then the lies' share on top of it, 0 for mem-14):
            # loop<p>_<arm>_loss, or loop<p>_loss with the lessons appended
            # the critic only when given, so the mem-14 config rebuilds unchanged; the memory keeps mem-14's name, so the seeds of the cells are its seeds
            loss = ({"loss": args.loss} if args.loss else {}) | ({"critic": "oracle"} if args.oracle_critic else {}) | ({"explore": args.explore} if args.explore else {}) | probe
            # neutral writes (mem-21) only when given, so earlier configs rebuild unchanged; the memory keeps its name, so the Apply's calls keep their seeds
            loss |= {"neutral": True} if args.neutral_writes else {}
            for p in args.p:
                setup = {"p": p, "lessons": {x: texts[x] for x in sorted(numbers)}, "lies": lies} | apply | loss
                tag = "_".join(part for part in ("" if arm == "none" else arm, "loss" if args.loss else "") if part)
                memories_spec[f"loop{round(p * 100)}" + (f"_{tag}" if tag else "")] = {"loop": setup, "levels": names}
        # no entry (mem-17's reference): the actor sees the results line alone; no lesson is earned, so no loss, no Apply and no probe
        if args.no_entry:
            for p in args.p:
                memories_spec[f"loop{round(p * 100)}_noentry"] = {
                    "loop": {"p": p, "lessons": {x: texts[x] for x in sorted(numbers)}, "lies": lies, "entry": False},
                    "levels": names,
                }
        states[name] = {"game": spec["game"], "actions": spec["actions"], "class": spec["class"], "memories": memories_spec}
    meta = {"pass": "loop", "prior": str(args.prior), "states_from": str(args.states_from), "p": list(args.p), "chains": args.chains}
    # the arms only when an LLM Apply is among them, so the mem-5 config (no arms) rebuilds unchanged; the loss only when given (mem-13 unchanged)
    meta |= {"arms": list(args.arms), "scheduler": args.scheduler, "compress_model": args.compress_model} if args.arms != ["none"] else {}
    meta |= {"loss": args.loss} if args.loss else {}
    meta |= {"oracle_critic": True} if args.oracle_critic else {}
    meta |= {"explore": args.explore} if args.explore else {}
    meta |= {"neutral_writes": True} if args.neutral_writes else {}
    meta |= {"actor_model": args.actor_model} if args.actor_model else {}
    meta |= ({"levels": levels} if levels else {}) | ({"no_entry": True} if args.no_entry else {}) | ({"probe": args.probe} if args.probe else {})
    # the results line (counts=results) shows the earlier rounds of the chain, fed to the actor's record before each sample (replay)
    replay = {"replay": True} if levels and any("counts=results" in options for options in levels.values()) else {}
    # play-out results (mem-23): the result of each move at each round's seed index, and the expected values, per state; only when given, so earlier
    # configs rebuild unchanged
    noise: dict[str, Any] = {}
    if args.playout is not None:
        seeds = list(range(args.first_seed, args.first_seed + args.chains * args.rounds))
        games = {name: state_game(spec["game"], spec["actions"]) for name, spec in states.items()}
        for name, tables in playout_tables(games, args.playout, args.playouts, seeds, args.workers).items():
            states[name]["playout"] = tables
        noise = {"noise": {"playout": args.playout, "playouts": args.playouts}}
        meta |= noise
    out = config(states, args.rounds, args.first_seed, meta, actor, levels) | {"replicates": args.chains} | replay | noise
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(states)} states, p {list(args.p)}, {args.chains} chains of {args.rounds} rounds each; wrote {args.out}")


def sequence(text: str) -> str:
    # "T7L3" -> "TTTTTTTLLL": runs of a lesson kind and their lengths
    return "".join(kind * int(count) for kind, count in re.findall(r"([TLW])(\d+)", text))


def budget(args: argparse.Namespace) -> None:
    # the budget pass (mem-6): per state of the mem-4 config, its T and L lines written through each arm's Apply; testbed sample builds the entries
    prior_config = json.loads(args.prior.read_text())
    chains_config = json.loads(args.lines_from.read_text())
    states: dict[str, dict[str, Any]] = {}
    for name, spec in chains_config["states"].items():
        lines = {"T": spec["memories"]["chainT"]["notes"], "L": spec["memories"]["chainL"]["notes"]}
        a, b = spec["memories"]["chainT"]["a"], spec["memories"]["chainT"]["b"]
        memories_spec: dict[str, Any] = {}
        for arm in args.arms:
            # an arm may end in @k: its Apply takes k lessons in one write (mem-7), e.g. rewrite+purpose@5 or rewrite+purpose:500@5
            arm, _, batch = arm.partition("@")
            kind, _, size = arm.partition(":")
            # an LLM Apply may carry its prompt after a +, e.g. rewrite+purpose:500 (mem-6c)
            base, _, prompt = kind.partition("+")
            if prompt and base not in ("compress", "rewrite"):
                raise SystemExit(f"arm {arm!r}: only compress and rewrite take a prompt")
            model = f"model={args.compress_model}" + (f",prompt={prompt}" if prompt else "")
            apply = {"none": "truncate", "truncate": "truncate", "compress": f"compress[{model}]", "rewrite": f"rewrite[{model}]"}[base]
            budget_size = int(size) if size else None
            # the name and the arm keep their form without a batch, so the configs before mem-7 rebuild unchanged
            tag = f"{kind}{size}" + (f"@{batch}" if batch else "")
            for text in args.sequences:
                lessons = [lines[kind_of] for kind_of in sequence(text)]
                writes = {"lessons": lessons, "apply": apply, "budget": budget_size, "scheduler": args.scheduler} | ({"batch": int(batch)} if batch else {})
                memories_spec[f"budget_{tag}_{text}"] = {"writes": writes, "levels": [LEVEL], "arm": tag, "chain": sequence(text), "a": a, "b": b}
        states[name] = {"game": spec["game"], "actions": spec["actions"], "class": spec["class"], "memories": memories_spec}
    meta = {"pass": "budget", "prior": str(args.prior), "lines_from": str(args.lines_from), "arms": list(args.arms), "sequences": list(args.sequences)}
    meta |= {"scheduler": args.scheduler, "compress_model": args.compress_model}
    args.out.write_text(json.dumps(config(states, args.samples, args.first_seed, meta, prior_config["actor"]), indent=1) + "\n")
    print(f"{len(states)} states, arms {list(args.arms)}, sequences {list(args.sequences)}, {args.samples} samples each; wrote {args.out}")


# a lesson of the mem-4 lines: the graded move, its grade, and the moves it names as better
LESSON = re.compile(r"^(<[^>]+>) was a (mistake|dubious move) here: [^.]*\. Better: (.+)\.$")

# the formats of the tally pass (mem-9): the lessons appended (as the code Apply writes them), each distinct lesson once with its games, their tally
# per move, the move the tally supports, or both
FORMATS = ("lines", "dedup", "tally", "verdict", "tally+verdict")


def tally(lessons: list[str]) -> dict[str, dict[str, int]]:
    # per move, in order of first mention: the games in which a lesson named it better, and in which a lesson graded it (by grade)
    counts: dict[str, dict[str, int]] = {}
    for lesson in lessons:
        match = LESSON.match(lesson)
        if match is None:
            raise SystemExit(f"not a lesson of the mem-4 form: {lesson!r}")
        graded, grade, better = match.group(1), match.group(2), re.findall(r"<[^>]+>", match.group(3))
        counts.setdefault(graded, {}).setdefault(grade, 0)
        counts[graded][grade] += 1
        for move in better:
            counts.setdefault(move, {}).setdefault("better", 0)
            counts[move]["better"] += 1
    return counts


def tally_text(counts: dict[str, dict[str, int]], games: int) -> str:
    # one line per move: "<C3R1>: better in 7 games, a mistake in 3 games."
    def games_text(n: int) -> str:
        return f"{n} game" if n == 1 else f"{n} games"

    lines = [f"From the lessons of {games_text(games)} in this situation:"]
    for move, by_kind in counts.items():
        parts = [f"better in {games_text(by_kind['better'])}"] if by_kind.get("better") else []
        parts += [f"a {grade} in {games_text(n)}" for grade, n in by_kind.items() if grade != "better"]
        lines.append(f"{move}: {', '.join(parts)}.")
    return "\n".join(lines)


def dedup_text(lessons: list[str]) -> str:
    # each distinct lesson once, in order of first appearance, with the games it came from: "In 7 games: <lesson>"
    seen: dict[str, int] = {}
    for lesson in lessons:
        seen[lesson] = seen.get(lesson, 0) + 1
    lines = [f"From the lessons of {len(lessons)} games in this situation:"]
    lines += [f"In {n} game{'' if n == 1 else 's'}: {lesson}" for lesson, n in seen.items()]
    return "\n".join(lines)


def verdict_text(counts: dict[str, dict[str, int]]) -> str:
    # the moves the lessons support most (better minus graded), and those they warn against on balance
    net = {move: by_kind.get("better", 0) - sum(n for grade, n in by_kind.items() if grade != "better") for move, by_kind in counts.items()}
    top = max(net.values())
    play = [move for move, value in net.items() if value == top]
    avoid = [move for move, value in net.items() if value < 0]
    text = f"In this situation, play {' or '.join(play)}."
    return text + (f" Avoid {' and '.join(avoid)}." if avoid else "")


def entry_for(fmt: str, lessons: list[str]) -> str:
    counts = tally(lessons)
    return {
        "lines": SEPARATOR.join(lessons),
        "dedup": dedup_text(lessons),
        "tally": tally_text(counts, len(lessons)),
        "verdict": verdict_text(counts),
        "tally+verdict": verdict_text(counts) + "\n" + tally_text(counts, len(lessons)),
    }[fmt]


def tally_pass(args: argparse.Namespace) -> None:
    # the tally pass (mem-9): per state of the mem-4 config, the entry the lessons of each sequence give in each format, written by code (synthetic
    # notes); named as the budget pass's memories, so testbed analyse memory reports D per format
    prior_config = json.loads(args.prior.read_text())
    chains_config = json.loads(args.lines_from.read_text())
    states: dict[str, dict[str, Any]] = {}
    for name, spec in chains_config["states"].items():
        lines = {"T": spec["memories"]["chainT"]["notes"], "L": spec["memories"]["chainL"]["notes"]}
        a, b = spec["memories"]["chainT"]["a"], spec["memories"]["chainT"]["b"]
        memories_spec: dict[str, Any] = {}
        for fmt in args.formats:
            for text in args.sequences:
                lessons = [lines[kind] for kind in sequence(text)]
                memories_spec[f"budget_{fmt}_{text}"] = {
                    "notes": entry_for(fmt, lessons),
                    "levels": [LEVEL],
                    "arm": fmt,
                    "chain": sequence(text),
                    "lessons": lessons,
                    "a": a,
                    "b": b,
                }
        states[name] = {"game": spec["game"], "actions": spec["actions"], "class": spec["class"], "memories": memories_spec}
    meta = {"pass": "tally", "prior": str(args.prior), "lines_from": str(args.lines_from), "formats": list(args.formats), "sequences": list(args.sequences)}
    args.out.write_text(json.dumps(config(states, args.samples, args.first_seed, meta, prior_config["actor"]), indent=1) + "\n")
    print(f"{len(states)} states, formats {list(args.formats)}, sequences {list(args.sequences)}, {args.samples} samples each; wrote {args.out}")


def analyse(args: argparse.Namespace) -> None:
    # testbed analyse memory, also as a plyservice scripts job (jobs.run_as_job)
    if len(args.config) != len(args.results):
        raise SystemExit("give one --results folder per --config")
    jobs.run_as_job(args, analyse_printed, args.config, args.results)


def analyse_printed(args: argparse.Namespace) -> None:
    # several memory passes on the same states (mem-1 and mem-1b) are read together, the cells of a state joined by its name
    if len(args.config) != len(args.results):
        raise SystemExit("give one --results folder per --config")
    op = PlyBench(LLMConfig())
    rng = np.random.default_rng(0)
    cache: AVQCache | None = None
    kinds: dict[str, str] = {}
    records: dict[tuple[str, str], list[dict[str, Any]]] = {}
    specs: dict[tuple[str, str], dict[str, Any]] = {}
    best: dict[str, set[str]] = {}
    missing = 0
    for config_path, results in zip(args.config, args.results):
        memory_config = json.loads(config_path.read_text())
        samples = read_samples(results)
        if cache is None:
            cache = load_or_solve(engine_at(op.registry, next(iter(memory_config["states"].values()))["game"], []).game)
        for name, spec in memory_config["states"].items():
            kinds[name] = spec["class"]
            best[name] = best_moves(op.registry, spec["game"], spec["actions"], cache)[3]
            for base, setup in spec["memories"].items():
                # every level of the memory (mem-17); the config's baseline level keeps the memory's name, so older analyses print as before
                for level in setup.get("levels", [LEVEL]):
                    memory = base if level == memory_config.get("baseline", LEVEL) else f"{base}_{level}"
                    cell = samples.get(f"{name}_{base}_{level}", [])
                    if len(cell) < memory_config["samples"]:
                        missing += 1
                        continue
                    records[(name, memory)], specs[(name, memory)] = cell, setup
                    entry = stored.get(results, f"{name}_{base}_{level}", "entry.json")
                    if "writes" in setup and entry is not None:
                        # the entry the Apply built (mem-6), for the lines it still holds
                        specs[(name, memory)] = setup | {"entry": entry["entry"]}
    if missing:
        print(f"{missing} cells not complete: left out")
    present = [memory for memory in MEMORIES + EXTRA if any(m == memory for _, m in records)]
    for kind in ("conflict", "agreement"):
        names = [name for name in kinds if kinds[name] == kind]
        print(f"\n{kind} states")
        for memory in present:
            here = [name for name in names if (name, memory) in records]
            if not here:
                continue
            share = {name: best_share(records[(name, memory)], best[name]) for name in here}
            line = f"   {memory:9} best-move share {interval(list(share.values()), rng)} over {len(here)} states"
            for other in ("empty", "full") if memory == "negatives" else ("empty",):
                paired = [share[name] - best_share(records[(name, other)], best[name]) for name in here if (name, other) in records]
                if memory != other and paired:
                    line += f"; minus {other} (paired) {difference(paired, rng)}"
            print(line)
            named = [name for name in here if "move" in specs[(name, memory)]]
            if not named:
                continue
            # the share of samples that play the move the note names; for indirect, paired with empty's share of that move
            moves = {name: specs[(name, memory)]["move"] for name in named}
            follow = {name: sum(r["action"] == moves[name] for r in records[(name, memory)]) / len(records[(name, memory)]) for name in named}
            line = f"   {'':9} named move {interval(list(follow.values()), rng)}"
            paired = [
                follow[name] - sum(r["action"] == moves[name] for r in records[(name, "empty")]) / len(records[(name, "empty")]) for name in named if (name, "empty") in records
            ]
            if paired:
                line += f"; minus empty's share of it (paired) {difference(paired, rng)}"
            print(line)
            for flag, label in ((True, "loses at once"), (False, "subtle")):
                group = [follow[name] for name in named if specs[(name, memory)].get("blunder") is flag]
                if group:
                    print(f"   {'':9}   named move, {label}: {interval(group, rng)} over {len(group)} states")
        updates(names, records, specs, best, rng)
        chains(names, records, specs, best, rng)
        loops(names, records, best, rng)
        budgets(names, records, specs, best, rng)


def updates(
    names: list[str],
    records: dict[tuple[str, str], list[dict[str, Any]]],
    specs: dict[tuple[str, str], dict[str, Any]],
    best: dict[str, set[str]],
    rng: np.random.Generator,
) -> None:
    # mem-2: after k writes, the shares of the moves the writes favour and penalise and of the best moves, each paired by state with the cell that
    # holds the entry before the writes (an earlier pass); the ascent change is the change of P(favoured) minus the change of P(penalised)
    def share(cell: list[dict[str, Any]], moves: set[str]) -> float:
        return sum(record["action"] in moves for record in cell) / len(cell)

    for memory in UPDATES:
        here = [name for name in names if (name, memory) in records and (name, specs[(name, memory)]["before"]) in records]
        if not here:
            continue
        rows: dict[str, list[float]] = defaultdict(list)
        for name in here:
            setup = specs[(name, memory)]
            after, before = records[(name, memory)], records[(name, setup["before"])]
            favoured, penalised = set(setup["favoured"]), {setup["penalised"]}
            rows["favoured"].append(share(after, favoured))
            rows["penalised"].append(share(after, penalised))
            rows["best"].append(share(after, best[name]))
            rows["favoured change"].append(share(after, favoured) - share(before, favoured))
            rows["penalised change"].append(share(after, penalised) - share(before, penalised))
            rows["ascent"].append(rows["favoured change"][-1] - rows["penalised change"][-1])
        print(
            f"   {memory:9} favoured {interval(rows['favoured'], rng)}, penalised {interval(rows['penalised'], rng)}, best {interval(rows['best'], rng)};"
            f" ascent (paired with {specs[(here[0], memory)]['before']}) {difference(rows['ascent'], rng)} over {len(here)} states"
        )


def chains(
    names: list[str],
    records: dict[tuple[str, str], list[dict[str, Any]]],
    specs: dict[tuple[str, str], dict[str, Any]],
    best: dict[str, set[str]],
    rng: np.random.Generator,
) -> None:
    # mem-4: after a fixed sequence of writes into an empty entry, the shares of the best moves and of b; then the contrasts, paired by state
    def share(name: str, memory: str, moves: set[str]) -> float:
        cell = records[(name, memory)]
        return sum(record["action"] in moves for record in cell) / len(cell)

    for memory in CHAINS:
        here = [name for name in names if (name, memory) in records]
        if here:
            best_shares = [share(name, memory, best[name]) for name in here]
            b_shares = [share(name, memory, {specs[(name, memory)]["b"]}) for name in here]
            print(f"   {memory:14} best {interval(best_shares, rng)}, b {interval(b_shares, rng)} over {len(here)} states")
    for first, second in CONTRASTS:
        here = [name for name in names if (name, first) in records and (name, second) in records]
        if here:
            paired = [share(name, first, best[name]) - share(name, second, best[name]) for name in here]
            print(f"   best-move share {first} - {second} (paired) {difference(paired, rng)} over {len(here)} states")


def chosen(record: dict[str, Any]) -> str | None:
    # the actor's own move: the move played, or in a round where code played in its place (mem-16) the move the actor chose
    return record["actor_action"] if record.get("forced") else record["action"]


def explore_lines(here: list[str], by_chain: dict[str, Any], best: dict[str, set[str]], rounds: int, rng: np.random.Generator) -> None:
    # mem-16, a loop whose moves code forces at times: the share of forced rounds; the chains in which a best move was played (by code or the actor)
    # and the actor's P(best) in their last round; per state the actor's P(best) in the last round and the states at 0.5 or more (unlocked)
    forced = [
        sum(bool(record.get("forced")) for chain in by_chain[name].values() for record in chain.values()) / sum(len(chain) for chain in by_chain[name].values()) for name in here
    ]
    found, kept, last = [], [], {}
    for name in here:
        chains = list(by_chain[name].values())
        hit = [chain for chain in chains if any(record["action"] in best[name] for record in chain.values())]
        found.append(len(hit) / len(chains))
        kept += [chosen(chain[rounds - 1]) in best[name] for chain in hit if rounds - 1 in chain]
        last[name] = sum(rounds - 1 in chain and chosen(chain[rounds - 1]) in best[name] for chain in chains) / len(chains)
    kept_text = f"{sum(kept) / len(kept):.2f} (n {len(kept)})" if kept else "-"
    print(f"   {'':9} forced rounds {interval(forced, rng)}; chains that played a best move {interval(found, rng)}, the actor's best in their last round {kept_text}")
    per_state = ", ".join(f"{name} {share:.2f}" for name, share in last.items())
    print(f"   {'':9} unlocked (the actor's best in the last round at least 0.5) {sum(share >= 0.5 for share in last.values())} of {len(last)}: {per_state}")


def probe_lines(here: list[str], by_chain: dict[str, Any], best: dict[str, set[str]], rounds: int, rng: np.random.Generator) -> None:
    # mem-17: the probe, the actor asked with the entry alone each round (not played): its P(best) per round, over the second half of the rounds, and the
    # states at 0.5 or more in the last round (unlocked); and the coverage of the moves played, the share of legal moves played by the last round
    def best_share(name: str, r: int) -> float:
        probed = [chain[r]["probe"] for chain in by_chain[name].values() if r in chain and chain[r].get("probe")]
        return sum(probe["action"] in best[name] for probe in probed) / max(1, len(probed))

    curve = [interval([best_share(name, r) for name in here], rng) for r in range(rounds)]
    half = rounds // 2
    late = [float(np.mean([best_share(name, r) for r in range(half, rounds)])) for name in here]
    last = {name: best_share(name, rounds - 1) for name in here}
    print(f"   {'':9} probe (the entry alone) best per round " + "; ".join(f"{r + 1}: {text}" for r, text in enumerate(curve)))
    per_state = ", ".join(f"{name} {share:.2f}" for name, share in last.items())
    print(f"   {'':9} probe rounds {half + 1}-{rounds} {interval(late, rng)}; unlocked {sum(share >= 0.5 for share in last.values())} of {len(last)}: {per_state}")


def coverage_line(here: list[str], by_chain: dict[str, Any], rng: np.random.Generator) -> None:
    # mem-17: the share of a state's legal moves played in a chain by its last round, mean over chains, then over states
    covered = [
        float(
            np.mean(
                [
                    len({record["action"] for record in chain.values() if record["action"] is not None}) / len(next(iter(chain.values()))["legal"])
                    for chain in by_chain[name].values()
                ]
            )
        )
        for name in here
    ]
    print(f"   {'':9} coverage (legal moves played by the last round) {interval(covered, rng)}")


def judged_lines(here: list[str], by_chain: dict[str, Any], best: dict[str, set[str]], rng: np.random.Generator) -> None:
    # mem-14: the loop's loss against the oracle, per state then mean over states. The loss grades on five levels (mistake, dubious, neutral, good,
    # strong), the oracle on three (good for a best move): an error is a best move graded mistake or dubious, or a non-best move graded good or strong;
    # neutral is no verdict either way (counted apart). Also: the judgements without a lesson; the lessons that name another move, and whether one of
    # the named is a best move; and the shared bias: the actor's prior move at a state (its most common first-round move, played with an empty entry)
    # against the others. mem-19: lessons without a comparison, the share of judgements with a lesson among those whose history (the chain's earlier
    # moves, as the loss was shown them) holds no move other than the one judged
    def error(judged: dict[str, Any]) -> bool:
        praised, blamed = judged["grade"] in ("good", "strong"), judged["grade"] in ("mistake", "dubious")
        return blamed if judged["oracle_grade"] == "good" else praised

    errors, late, silent, neutral, named, prior_errors, other_errors, praised = [], [], [], [], [], [], [], []
    uncompared: list[float] = []
    uncompared_n = 0
    # the writes of the loop's Apply, and those whose input was the loss's reason, not a lesson (mem-21)
    writes = 0
    reasons = 0
    for name in here:
        chains = by_chain[name].values()
        rounds = [(k, chain[k]) for chain in chains for k in sorted(chain) if chain[k]["loop"].get("judged")]
        if not rounds:
            continue
        verdicts = [record["loop"]["judged"] for _, record in rounds]
        errors.append(sum(map(error, verdicts)) / len(verdicts))
        later = [record["loop"]["judged"] for k, record in rounds if k >= 8]
        if later:
            late.append(sum(map(error, later)) / len(later))
        silent.append(sum(verdict["lesson"] is None for verdict in verdicts) / len(verdicts))
        alone = [
            record
            for chain in chains
            for k, record in chain.items()
            if record["loop"].get("judged") and not {earlier["action"] for j, earlier in chain.items() if j < k and earlier["action"] is not None} - {record["action"]}
        ]
        if alone:
            uncompared.append(sum(record["loop"]["judged"]["lesson"] is not None for record in alone) / len(alone))
            uncompared_n += len(alone)
        written = [record["loop"]["write"] for chain in chains for record in chain.values() if record["loop"].get("write")]
        writes += len(written)
        reasons += sum(write.get("from") == "reason" for write in written)
        neutral.append(sum(verdict["grade"] not in ("mistake", "dubious", "good", "strong") for verdict in verdicts) / len(verdicts))
        for _, record in rounds:
            lesson = record["loop"]["judged"]["lesson"]
            others = set(re.findall(r"<[^>]+>", lesson or "")) - {record["action"]}
            if others:
                named.append(bool(others & best[name]))
        first = Counter(chosen(chain[0]) for chain in chains if 0 in chain and chosen(chain[0]) is not None).most_common(1)
        if first:
            prior = first[0][0]
            prior_errors += [error(record["loop"]["judged"]) for _, record in rounds if record["action"] == prior]
            other_errors += [error(record["loop"]["judged"]) for _, record in rounds if record["action"] != prior]
            if prior not in best[name]:
                praised += [record["loop"]["judged"]["grade"] in ("good", "strong") for _, record in rounds if record["action"] == prior]

    def share(values: list[bool]) -> str:
        return f"{sum(values) / len(values):.2f} (n {len(values)})" if values else "-"

    print(
        f"   {'':9} loss errors {interval(errors, rng)}, rounds 9+ {interval(late, rng) if late else '-'}; neutral or no grade {interval(neutral, rng)}; no lesson"
        f" {interval(silent, rng)} over {len(errors)} states"
    )
    print(
        f"   {'':9} lessons naming another move: a best one {share(named)}; errors on the prior's move {share(prior_errors)}, on the others"
        f" {share(other_errors)}; a non-best prior move graded good or strong {share(praised)}"
    )
    print(f"   {'':9} lessons without a comparison (no other move in the history) {interval(uncompared, rng) if uncompared else '-'} (n {uncompared_n})")
    if reasons:
        print(f"   {'':9} writes from a neutral judgement (the loss's reason, no lesson) {reasons / writes:.2f} (n {writes})")


def loops(names: list[str], records: dict[tuple[str, str], list[dict[str, Any]]], best: dict[str, set[str]], rng: np.random.Generator) -> None:
    # mem-5: per round, the share of a state's chains that play a best move (mean over states); the last round against 1 - p; lock-in: of the chains
    # that earned a lie before the last round, the share that play no best move in any round after the first lie
    # loop<p> (the lessons appended, mem-5) and loop<p>_<arm> (an LLM Apply, mem-13): by p, the appended arm first
    memories = sorted({memory for _, memory in records if memory.startswith("loop")}, key=lambda memory: (int(memory[4:].split("_")[0]), "_" in memory, memory))
    # per memory and state, the share of its chains with a best move in each round, for the paired arm differences
    by_round: dict[str, dict[str, list[float]]] = {}
    for memory in memories:
        here = [name for name in names if (name, memory) in records]
        if not here:
            continue
        by_chain = {name: defaultdict(dict) for name in here}
        p = 0.0
        for name in here:
            for record in records[(name, memory)]:
                by_chain[name][record["replicate"]][record["sample"]] = record
                p = record["loop"]["p"]
        rounds = max(record["sample"] for name in here for record in records[(name, memory)]) + 1
        curve = []
        for r in range(rounds):
            shares = [
                sum(chosen(chain[r]) in best[name] for chain in by_chain[name].values() if r in chain) / sum(r in chain for chain in by_chain[name].values()) for name in here
            ]
            curve.append(interval(shares, rng))
        print(f"   {memory:9} p {p}: best per round " + "; ".join(f"{r + 1}: {text}" for r, text in enumerate(curve)))
        last = [sum(chosen(chain[rounds - 1]) in best[name] for chain in by_chain[name].values()) / len(by_chain[name]) - (1 - p) for name in here]
        locked, lied = 0, 0
        for name in here:
            for chain in by_chain[name].values():
                first = next((k for k in sorted(chain) if chain[k]["loop"]["lie"] and k < rounds - 1), None)
                if first is not None:
                    lied += 1
                    locked += not any(chosen(chain[k]) in best[name] for k in sorted(chain) if k > first)
        lock = f"; lock-in {locked} of {lied} chains with a lie ({locked / lied:.2f})" if lied else ""
        print(f"   {'':9} last round minus 1 - p {difference(last, rng)} over {len(here)} states{lock}")
        if any(record.get("forced") for name in here for record in records[(name, memory)]):
            explore_lines(here, by_chain, best, rounds, rng)
        if any(record.get("probe") for name in here for record in records[(name, memory)]):
            probe_lines(here, by_chain, best, rounds, rng)
        if "noentry" in memory or any(record.get("probe") for name in here for record in records[(name, memory)]):
            coverage_line(here, by_chain, rng)
        if any(record["loop"].get("judged") for name in here for record in records[(name, memory)]):
            judged_lines(here, by_chain, best, rng)
        by_round[memory] = {
            name: [
                sum(chosen(chain[r]) in best[name] for chain in by_chain[name].values() if r in chain) / max(1, sum(r in chain for chain in by_chain[name].values()))
                for r in range(rounds)
            ]
            for name in here
        }
        base = memory.split("_")[0]
        if base != memory and base in by_round:
            # an LLM Apply's arm minus the appended lessons at the same p, paired by state (the arms share the loop's draws and the actor's seeds)
            both = [name for name in here if name in by_round[base]]
            half = rounds // 2
            late = [float(np.mean(by_round[memory][name][half:]) - np.mean(by_round[base][name][half:])) for name in both]
            final = [by_round[memory][name][-1] - by_round[base][name][-1] for name in both]
            print(f"   {'':9} minus {base} (paired): rounds {half + 1}-{rounds} {difference(late, rng)}; last round {difference(final, rng)} over {len(both)} states")


def budgets(
    names: list[str],
    records: dict[tuple[str, str], list[dict[str, Any]]],
    specs: dict[tuple[str, str], dict[str, Any]],
    best: dict[str, set[str]],
    rng: np.random.Generator,
) -> None:
    # mem-6: per arm and sequence the shares of the best moves and of b and the T and L lines the built entry still holds (whole lines); per arm D =
    # T7L3 - L7T3, and each arm minus none, paired by state
    def share(name: str, memory: str, moves: set[str]) -> float:
        cell = records[(name, memory)]
        return sum(record["action"] in moves for record in cell) / len(cell)

    memories = list(dict.fromkeys(memory for _, memory in sorted(records) if memory.startswith("budget_")))
    arms = list(dict.fromkeys(memory.split("_")[1] for memory in memories))
    for memory in memories:
        here = [name for name in names if (name, memory) in records]
        if not here:
            continue
        b_shares = [share(name, memory, {specs[(name, memory)]["b"]}) for name in here]
        whole = {kind: [] for kind in "TL"}
        for name in here:
            setup = specs[(name, memory)]
            # the lessons of a built entry (budget pass) or of synthetic notes (tally pass, mem-9), and the entry the actor saw
            lessons = dict(zip(setup["chain"], (setup["writes"] if "writes" in setup else setup)["lessons"]))
            lines = setup.get("entry", setup.get("notes", "")).split(SEPARATOR)
            for kind, text in lessons.items():
                whole[kind].append(sum(line == text for line in lines))
        held = ", ".join(f"{kind} {np.mean(values):.1f}" for kind, values in whole.items() if values)
        print(f"   {memory:24} best {interval([share(name, memory, best[name]) for name in here], rng)}, b {interval(b_shares, rng)}; whole lines kept: {held}")
    # the sequences in the config's order; D pairs each sequence that starts with T with its mirror (T and L swapped), e.g. T7L3 - L7T3 (mem-6) or
    # T21L9 - L21T9 (mem-11)
    texts = list(dict.fromkeys(memory.split("_", 2)[2] for _, memory in specs if memory.startswith("budget_")))
    pairs = [(text, mirror) for text in texts if text.startswith("T") and (mirror := text.translate(str.maketrans("TL", "LT"))) in texts]
    for arm in arms:
        for text, mirror in pairs:
            first, second = f"budget_{arm}_{text}", f"budget_{arm}_{mirror}"
            here = [name for name in names if (name, first) in records and (name, second) in records]
            if here:
                paired = [share(name, first, best[name]) - share(name, second, best[name]) for name in here]
                print(f"   D {arm:12} {text} - {mirror} (paired) {difference(paired, rng)} over {len(here)} states")
        for text in texts:
            this, base = f"budget_{arm}_{text}", f"budget_none_{text}"
            here = [name for name in names if (name, this) in records and (name, base) in records]
            if here and arm != "none":
                paired = [share(name, this, best[name]) - share(name, base, best[name]) for name in here]
                print(f"   {arm:14} minus none, {text}: {difference(paired, rng)}")


def build_arguments(commands: argparse._SubParsersAction) -> None:
    # testbed build memory prior | memories | loop | budget | tally
    one = commands.add_parser("prior", help="write the prior pass's config")
    one.add_argument("--game", default="tic_tac_toe:")
    one.add_argument("--per-stratum", type=int, default=20)
    one.add_argument("--samples", type=int, default=4)
    one.add_argument("--seed", type=int, default=0)
    one.add_argument("--actor", default=ACTOR, help="the actor spec with {options} for the level's options (default Flash Lite with thinking)")
    one.add_argument("--out", type=Path, required=True)
    one.set_defaults(run=prior)
    two = commands.add_parser("memories", help="read the prior pass and write the memory pass's config")
    two.add_argument("--prior", type=Path, required=True, help="the prior pass's config")
    two.add_argument("--prior-results", type=Path, required=True, help="its --out folder")
    two.add_argument("--conflict", type=int, default=2, help="a conflict state: best moves in at most this many prior samples")
    two.add_argument("--max-conflict", type=int, default=60)
    two.add_argument("--agreement", type=int, default=30)
    two.add_argument("--samples", type=int, default=10)
    two.add_argument("--first-seed", type=int, default=1000, help="the memory pass's first seed, apart from the prior pass's")
    two.add_argument("--seed", type=int, default=0)
    two.add_argument("--memories", nargs="+", choices=MEMORIES + EXTRA + UPDATES + CHAINS, default=list(MEMORIES), help="the memories to build (default the mem-1 five)")
    two.add_argument("--states-from", type=Path, help="take the states of this memory pass's config instead of choosing them")
    two.add_argument("--played", type=Path, nargs="*", default=[], help="more results folders whose empty cells count as moves played without notes")
    two.add_argument("--out", type=Path, required=True)
    two.set_defaults(run=memories)
    four = commands.add_parser("loop", help="write the closed-loop pass's config (mem-5)")
    four.add_argument("--prior", type=Path, required=True, help="the prior pass's config (for its actor)")
    four.add_argument("--states-from", type=Path, required=True, help="take the states (and classes) of this memory pass's config")
    four.add_argument("--p", type=float, nargs="+", default=[0.0, 0.2, 0.4], help="the probabilities of a lie, one memory each")
    four.add_argument("--rounds", type=int, default=8)
    four.add_argument("--chains", type=int, default=10)
    four.add_argument("--arms", nargs="+", default=["none"], help="none (the lessons appended, mem-5) or an LLM Apply with its prompt, e.g. rewrite+order (mem-13)")
    four.add_argument("--scheduler", default="constant[beta=0.5]", help="the step of each write of an LLM Apply")
    four.add_argument("--compress-model", default="gemini:gemini-3.5-flash-lite[thinking_enabled=True]", help="the model of the LLM Apply")
    four.add_argument("--loss", help="an actor loss that writes the lessons in place of the oracle (mem-14), e.g. llm[model=...,inputs=outcome+history]")
    four.add_argument("--oracle-critic", action="store_true", help="show the loss every legal move's value under best play (mem-15, a diagnostic); needs inputs=...+q")
    four.add_argument("--levels", nargs="+", help="the actor's levels as NAME=OPTIONS (mem-17), e.g. XE=,frame=online,explore=generic; default E=,frame=eval")
    four.add_argument("--no-entry", action="store_true", help="also a memory loop<p>_noentry whose entry stays empty: the actor sees only its results line (mem-17)")
    four.add_argument("--probe", help="the options of a second actor call each round with the entry alone (mem-17), e.g. ,frame=eval; not played")
    four.add_argument("--actor-model", help="the actor's model in place of the prior config's (mem-22), e.g. vllm:qwen-3.8-27b-fp8[thinking_enabled=True,reasoning_effort=medium]")
    four.add_argument("--neutral-writes", action="store_true", help="a judged round without a lesson sends the loss's reason to the Apply in place of a lesson (mem-21)")
    four.add_argument("--explore", help="code picks the move played in place of the actor (mem-16): etc or epsilon[e=0.3]; the actor's choice is kept")
    four.add_argument("--first-seed", type=int, default=5000)
    four.add_argument("--playout", type=float, help="a round's result is one play-out, both sides optimal but random with this probability (mem-23), not the value under best play")
    four.add_argument("--playouts", type=int, default=2000, help="with --playout: play-outs per move for the expected values")
    four.add_argument("--workers", type=int, default=1, help="with --playout: build this many states at once, each in its own process")
    four.add_argument("--out", type=Path, required=True)
    four.set_defaults(run=loop)
    five = commands.add_parser("budget", help="write the budget pass's config (mem-6)")
    five.add_argument("--prior", type=Path, required=True, help="the prior pass's config (for its actor)")
    five.add_argument("--lines-from", type=Path, required=True, help="the mem-4 config: its states, T and L lines, a and b")
    five.add_argument("--arms", nargs="+", default=["none", "truncate:200", "truncate:500", "compress:200", "compress:500"], help="Apply[+prompt][:budget][@batch], or none")
    five.add_argument("--sequences", nargs="+", default=["T10", "T7L3", "L7T3"])
    five.add_argument("--scheduler", default="constant[beta=0.25]", help="the step of each write, as in training (default the actor's default)")
    five.add_argument("--compress-model", default="gemini:gemini-3.5-flash-lite[thinking_enabled=True]", help="the model of the LLM Apply (compress, rewrite; default the actor's)")
    five.add_argument("--samples", type=int, default=10)
    five.add_argument("--first-seed", type=int, default=6000)
    five.add_argument("--out", type=Path, required=True)
    five.set_defaults(run=budget)
    six = commands.add_parser("tally", help="write the tally pass's config (mem-9): the lessons' entry in each format, by code")
    six.add_argument("--prior", type=Path, required=True, help="the prior pass's config (for its actor)")
    six.add_argument("--lines-from", type=Path, required=True, help="the mem-4 config: its states, T and L lines, a and b")
    six.add_argument("--formats", nargs="+", choices=FORMATS, default=list(FORMATS))
    six.add_argument("--sequences", nargs="+", default=["T10", "T7L3", "L7T3"])
    six.add_argument("--samples", type=int, default=10)
    six.add_argument("--first-seed", type=int, default=11000)
    six.add_argument("--out", type=Path, required=True)
    six.set_defaults(run=tally_pass)


def analyse_arguments(parser: argparse.ArgumentParser) -> None:
    # testbed analyse memory
    parser.add_argument("--config", type=Path, nargs="+", required=True, help="memory pass configs on the same states (mem-1 and mem-1b)")
    parser.add_argument("--results", type=Path, nargs="+", required=True, help="their --out folders, in the same order")
    jobs.arguments(parser)
    parser.set_defaults(run=analyse)
