"""An analysis of the testbed as a plyservice scripts job: the plan from --check (--json), the printed text also in --out, a report of one item."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from plybench.report import Item, Report

from plyagents.testbed import records


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, help="also write the printed analysis to this text file (under analysis/ for a plyservice job)")
    parser.add_argument("--check", action="store_true", help="print the plan (configs and samples there, the output) and its problems, then exit")
    parser.add_argument("--json", action="store_true", help="with --check: print the plan as JSON")
    parser.add_argument("--job-report", type=Path, help="keep a report (plybench.report) of the analysis in this JSON file")


class Tee(io.StringIO):
    # the printed text kept and shown at once on the stream given (a long job, e.g. testbed build noise, shows its progress in the job's log)
    def __init__(self, shown: TextIO) -> None:
        super().__init__()
        self.shown = shown

    def write(self, text: str) -> int:
        self.shown.write(text)
        return super().write(text)

    def flush(self) -> None:
        self.shown.flush()


def run_as_job(args: argparse.Namespace, printed: Callable[[argparse.Namespace], None], configs: list[Path], results: list[Path], written: Sequence[Path] = ()) -> None:
    # --check (--json) gives the plan (no models; the output is the --out text file) and exits; otherwise the printed analysis goes to stdout and to --out,
    # and --job-report gets a report of one item, the analysis, done when it ends; written: more files the job writes (outputs of the plan)
    if args.check:
        problems = [f"no config {path}" for path in configs if not path.is_file()]
        problems += [f"no samples in {folder}" for folder in results if not records.keys(folder)]
        outputs = ([str(args.out)] if args.out is not None else []) + [str(path) for path in written]
        plan = {"planned": 1, "remaining": 1, "unit": "analyses", "models": [], "outputs": outputs, "problems": problems}
        print(json.dumps(plan) if args.json else f"1 analysis of {len(configs)} configs into {args.out or 'stdout'}; problems: {problems or 'none'}")
        raise SystemExit(1 if problems else 0)
    key = args.out.name if args.out is not None else "analysis"
    if args.job_report is not None:
        Report(unit="analyses", items=[Item(key, {"analysis": key}, 1, 0)]).save(args.job_report)
    text = Tee(sys.stdout)
    with contextlib.redirect_stdout(text):
        printed(args)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text.getvalue())
    if args.job_report is not None:
        Report(unit="analyses", items=[Item(key, {"analysis": key}, 1, 1)], finished=True).save(args.job_report)
