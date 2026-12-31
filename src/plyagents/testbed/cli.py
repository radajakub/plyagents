"""The testbed: test one component of TextRL at a time and analyse the samples (src/plyagents/testbed).

    testbed sample --config <cells.json> --out <folder>        sample the actor in fixed states (the cells; --check, --dry-run, --job-report)
    testbed build memory prior | memories | loop | budget | tally   write the configs of the memory line (tac mem-1 to mem-9)
    testbed build prompt --rung G0 ...                          write a rung of the prompt ladder (tac rand-7)
    testbed build explore --out <config.json>                   write the prior pass of exploration on game states (tac expl-5)
    testbed build noise --config <config.json> --random P | --playout EPS   write a config with noisy results (tac expl-6)
    testbed analyse memory | bandit | policy ...               analyse saved samples: the memory line, bandit play (expl), a stated policy (rand)
    testbed show --results <folder> --cells <cell> ...          print saved samples: one line per chain, chosen presses in full (read only)

--notify (before the command: plyagents-testbed --notify sample ...) pushes when the command starts, ends or crashes, with its duration (clankers, NTFY_*
in .env); for runs by hand, or a plyservice job at notify progress that asks for it. Each command's own --help describes its config and measures. Installed as `plyagents-testbed` (also `python scripts/testbed.py`, `python -m plyagents.testbed.cli`). Examples:
    uv run plyagents-testbed sample --config experiments/actor_checks/perfect_memory_loop.json --out analysis/tac_actor_checks/perfect_memory_loop --check
    uv run plyagents-testbed build memory loop --prior experiments/actor_checks/perfect_memory_prior.json \\
        --states-from experiments/actor_checks/perfect_memory.json --out experiments/actor_checks/perfect_memory_loop.json
    uv run plyagents-testbed analyse memory --config experiments/actor_checks/perfect_memory_chains.json --results analysis/tac_actor_checks/perfect_memory_chains
    uv run plyagents-testbed analyse bandit --config experiments/actor_checks/bandit_in_context.json --results analysis/tac_actor_checks/bandit_in_context
    uv run plyagents-testbed analyse policy --config experiments/actor_checks/stochastic_policy_three.json --results analysis/tac_actor_checks/stochastic_policy_three
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import AbstractContextManager, nullcontext

import clankers
from clankers.core.models import describe
from plybench.cli.shared import warn_if_unconfigured

from plyagents.testbed import bandit, explore, memory, noise, policy, prompts, sampling, show


def main() -> None:
    raw = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(prog="plyagents-testbed", description=__doc__, formatter_class=raw)
    parser.add_argument("--notify", action="store_true", help="push when the command starts, ends or crashes (needs NTFY_URL and NTFY_TOPIC)")
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample", help="sample the actor in fixed states", description=sampling.__doc__, formatter_class=raw)
    sampling.arguments(sample)
    build = commands.add_parser("build", help="write the configs of an experiment line").add_subparsers(dest="line", required=True)
    memory.build_arguments(build.add_parser("memory", help="the memory line", description=memory.__doc__, formatter_class=raw).add_subparsers(dest="pass_", required=True))
    explore.build_arguments(build.add_parser("explore", help="the prior pass of exploration on game states (expl-5)", description=explore.__doc__, formatter_class=raw))
    noise.arguments(build.add_parser("noise", help="the configs of expl-6: noisy results on state bandits", description=noise.__doc__, formatter_class=raw))
    prompts.build_arguments(build.add_parser("prompt", help="a rung of the prompt ladder (rand-7)", description=prompts.__doc__, formatter_class=raw))
    show.arguments(commands.add_parser("show", help="print saved samples: the chains and chosen presses in full", description=show.__doc__, formatter_class=raw))
    analyse = commands.add_parser("analyse", help="analyse saved samples").add_subparsers(dest="line", required=True)
    memory.analyse_arguments(analyse.add_parser("memory", help="the memory line", description=memory.__doc__, formatter_class=raw))
    bandit.arguments(analyse.add_parser("bandit", help="bandit play (expl)", description=bandit.__doc__, formatter_class=raw))
    policy.arguments(analyse.add_parser("policy", help="a stated stochastic policy (rand)", description=policy.__doc__, formatter_class=raw))
    args = parser.parse_args()
    # a check or a dry run answers at once: nothing to push
    notify: AbstractContextManager[object] = nullcontext()
    if args.notify and not (getattr(args, "check", False) or getattr(args, "dry_run", False)):
        warn_if_unconfigured()
        label = " ".join(["testbed", args.command, *[str(part) for part in (getattr(args, "line", None), getattr(args, "pass_", None)) if part]])
        notify = clankers.Engage(label, failure=lambda error: f"{label} crashed: {describe(error)}")
    with notify:
        if args.command == "sample":
            asyncio.run(sampling.run(args))
        else:
            args.run(args)


if __name__ == "__main__":
    main()
