"""testbed show: the saved samples of some cells, read only (expl-5, reading the chains).

One line per chain (replicate): the move of each press and its outcome (W won, D drawn, L lost, F failed) and the counts. For the replicates and games
asked, also each press's information line (the results the actor saw), its reasoning and its answer; for a loop sample also the entry read, the loss's verdict,
the lesson earned and the probe's move. Also as a plyservice scripts job (--check --json).

Example:
    uv run python scripts/testbed.py show --results analysis/tac_actor_checks/explore_main_c4_gemini --cells W1D_p0_e20_g569_M0_S1 --replicates 0 3 --games 1-6
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from plyagents.testbed import jobs, records

LETTER = {"won": "W", "drawn": "D", "lost": "L"}


def games(text: str) -> range:
    # "5" or "3-8", both ends included
    first, _, last = text.partition("-")
    return range(int(first), int(last or first) + 1)


def chain_line(replicate: int, samples: list[dict[str, Any]]) -> str:
    marks = [f"{str(record['action']).strip('<>') if record['action'] is not None else '-'}:{LETTER.get(str(record.get('outcome')), 'F')}" for record in samples]
    counts = Counter(mark.rsplit(":", 1)[1] for mark in marks)
    return f"   r{replicate} (W {counts['W']}, D {counts['D']}, L {counts['L']}, F {counts['F']}): {' '.join(marks)}"


def tokens_line(samples: list[dict[str, Any]]) -> str | None:
    # a chain's tokens per call: input at its first and last press and the largest (a run-history player's prompt grows), output mean and largest; None for records without them
    inputs = [int(record["input_tokens"]) for record in samples if record.get("input_tokens") is not None]
    outputs = [int(record["output_tokens"]) for record in samples if record.get("output_tokens") is not None]
    if not inputs or not outputs:
        return None
    return f"      tokens: input {inputs[0]} at the first press, {inputs[-1]} at the last, max {max(inputs)}; output mean {sum(outputs) / len(outputs):.0f}, max {max(outputs)}"


def press_text(record: dict[str, Any]) -> str:
    # a game cell keeps the player's step data under "step" (reasoning, answer, prompt); the results a counts level shows are in the prompt, not "info"
    step = record.get("step") or {}
    reasoning = step.get("reasoning_trace") or record.get("reasoning") or ""
    answer = step.get("full_output") or record.get("output") or ""
    results = "\n".join(line for line in str(step.get("prompt_message", "")).splitlines() if line.startswith("Results"))
    # a loop sample (mem-14 to mem-18) also has the entry the actor read, the loss's verdict of the move and the lesson it earned, and the probe's move
    judged = (record.get("loop") or {}).get("judged")
    loop = (
        f"\n[entry read]\n{record.get('notes') or '-'}\n[loss] {judged['grade']} (oracle {judged['oracle_grade']}; history {judged['history'] or '-'}): {judged['reason']}"
        f"\n[lesson earned]\n{judged['lesson'] or '-'}"
        if judged is not None
        else ""
    )
    probe = f"\n[probe] {record['probe']['action']}" if record.get("probe") else ""
    # the call's tokens and why a failed move failed, when the record has them
    failure = f"; failure {record['failure']}" if record.get("failure") else ""
    call = f" (input {record['input_tokens']}, output {record.get('output_tokens')} tokens{failure})" if record.get("input_tokens") is not None else ""
    return (
        f"\n--- {record['cell']} r{record.get('replicate', 0)} game {record['game']}: {record['action']} {record.get('outcome')}{call}\n"
        f"[information line]\n{record.get('info') or results or '-'}\n[reasoning]\n{reasoning or '-'}\n[answer]\n{answer or '-'}{loop}{probe}"
    )


def printed(args: argparse.Namespace) -> None:
    for cell in args.cells:
        chains: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for record in records.samples(args.results, cell):
            chains[int(record.get("replicate", 0))].append(record)
        print(f"== {cell}: {len(chains)} chains")
        for replicate in sorted(chains):
            chains[replicate].sort(key=lambda record: record["game"])
            print(chain_line(replicate, chains[replicate]))
            tokens = tokens_line(chains[replicate])
            if tokens is not None:
                print(tokens)
        for replicate in args.replicates:
            for record in chains.get(replicate, []):
                if args.games is None or record["game"] in args.games:
                    print(press_text(record))


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--results", type=Path, required=True, help="the --out folder of testbed sample")
    parser.add_argument("--cells", nargs="+", required=True, help="the cells to show (state_memory_level)")
    parser.add_argument("--replicates", type=int, nargs="*", default=[], help="the replicates whose presses are printed in full")
    parser.add_argument("--games", type=games, help="only these games of them, e.g. 3-8 (default: all)")
    parser.add_argument("--config", type=Path, help="the run's config (only checked by --check)")
    jobs.arguments(parser)
    parser.set_defaults(run=lambda args: jobs.run_as_job(args, printed, [args.config] if args.config is not None else [], [args.results]))
