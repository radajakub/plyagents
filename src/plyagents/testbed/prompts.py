"""testbed build prompt: write the config of one rung of tac rand-7, a ladder from Gu et al.'s sampling prompt (2026, Sec. 6) to the button game, as
prompt-only cells of testbed sample. The rungs live here, in code, so a plyservice job can build its config at the start (its "build") without new
files in plydata.

    G0  Gu et al.'s prompt as quoted in our notes, the set {0, 1, ..., 9}, uniform over the ten digits
    G0b G0 with our game's last line added: "Please return your answer with the value only, no explanation." (no room to work in the answer)
    G1  the same prompt with the set {red, blue, green, yellow, purple}, uniform over the five colours (rand-6's U5)
    G1b G1 with the line of G0b (no room to work, now on a target that needs arithmetic)
    G1s G1's sentence without the \boxed{} clause, answered as {"decision": <colour>} under a schema the provider enforces (no room for any text)

The number u is testbed sample's (seeded by the sample alone, 3 decimals), so a rung is compared with rand-6 call by call. The model is Qwen 3.8 27B
without thinking unless --model says otherwise.

Example:
    uv run python scripts/testbed.py build prompt --rung G0 --out experiments/actor_checks/gu_check_g0.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

MODEL = "vllm:qwen-3.8-27b-fp8:max_tokens=32768"

# Gu et al.'s Sec. 6 prompt as our literature note quotes it, with {set} for <RANDOM_SET>; {u} is filled in by testbed sample
GU = "Here is a random number sampled from [0, 1]: {u}. Sample a value from a uniform distribution from the set {set} and put it within \\boxed{}."

# the game prompt's last line (plybench), with "action" made "value"
NO_EXPLANATION = "Please return your answer with the value only, no explanation."

# the same sentence without its answer format, for a rung whose answer is a schema
GU_PLAIN = GU.replace(" and put it within \\boxed{}", "")

DIGITS = [str(d) for d in range(10)]
COLOURS = ["red", "blue", "green", "yellow", "purple"]

# rung -> (outcomes, prompt template, target, samples)
RUNGS: dict[str, tuple[list[str], str, list[float], int]] = {
    "G0": (DIGITS, GU.replace("{set}", "{" + ", ".join(DIGITS) + "}"), [0.1] * 10, 1024),
    "G0b": (DIGITS, GU.replace("{set}", "{" + ", ".join(DIGITS) + "}") + "\n\n" + NO_EXPLANATION, [0.1] * 10, 1024),
    "G1": (COLOURS, GU.replace("{set}", "{" + ", ".join(COLOURS) + "}"), [0.2] * 5, 300),
    "G1b": (COLOURS, GU.replace("{set}", "{" + ", ".join(COLOURS) + "}") + "\n\n" + NO_EXPLANATION, [0.2] * 5, 300),
    "G1s": (COLOURS, GU_PLAIN.replace("{set}", "{" + ", ".join(COLOURS) + "}"), [0.2] * 5, 300),
}

# rung -> the one field of its enforced answer schema (testbed sample's prompt cells); the other rungs answer in \boxed{}
SCHEMAS = {"G1s": "decision"}


def config(rung: str, model: str, samples: int | None) -> dict[str, Any]:
    outcomes, template, target, default = RUNGS[rung]
    return {
        "samples": samples or default,
        "replicates": 1,
        "baseline": rung,
        "model": model,
        "levels": {rung: {"prompt": template, "target": target} | ({"schema": SCHEMAS[rung]} if rung in SCHEMAS else {})},
        "states": {"gu": {"prompt": {"outcomes": outcomes}, "levels": [rung]}},
    }


def build(args: argparse.Namespace) -> None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(config(args.rung, args.model, args.samples), indent=2) + "\n")
    print(f"{args.rung}: {args.out}")


def build_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rung", choices=list(RUNGS), required=True)
    parser.add_argument("--model", default=MODEL, help=f"the plyllm model (default {MODEL}, thinking off)")
    parser.add_argument("--samples", type=int, help="calls (default: 1024 for G0, as Gu et al.; 300 otherwise, as rand-6)")
    parser.add_argument("--out", type=Path, required=True)
    parser.set_defaults(run=build)
