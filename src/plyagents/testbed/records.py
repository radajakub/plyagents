"""The records of a testbed run, kept in the process's store (plybench's `store()`): files under the working directory by default, a database when
PLYBENCH_STORE names one (plystore). A run is a folder `out` of the repository (analysis/<name>): the key prefix of its records, the keys the paths
the files have always had, so old runs copy into a store as they are.

    <out>/<cell>/sample_<k>.json    a sample (replicate_<r>/sample_<k>.json with replicates), written once
    <out>/<cell>/entry.json         the entry of a cell with writes, written once
    <out>/config/<sha256>.json      the config of the run, by the hash of its file: one for every config the run was started with
    <out>/run.jsonl                 one record for every start of the run: the time, the command, the config's hash and path, the code's provenance

A run folder outside the working directory is files under that folder (the file store only)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from plybench.common.provenance import provenance
from plybench.common.store import FileStore, Store, store

SAMPLE = re.compile(r"sample_\d+\.json")


def run_store(out: Path) -> tuple[Store, str]:
    # the store of a run and the key prefix of its folder ("" for the root of a store)
    current = store()
    # the path as written, not resolved: analysis/ and results/ are links into plydata, and the key is the path inside the repository
    absolute = Path(os.path.normpath(out.absolute()))
    try:
        prefix = absolute.relative_to(Path.cwd()).as_posix()
    except ValueError:
        if not isinstance(current, FileStore):
            raise SystemExit(f"{out} is outside the working directory: a run folder is a key of the store, so it must be inside the repository") from None
        return FileStore(out), ""
    return current, "" if prefix == "." else prefix


def _key(prefix: str, parts: tuple[str, ...]) -> str:
    return "/".join(part for part in (prefix, *parts) if part)


def exists(out: Path, *parts: str) -> bool:
    current, prefix = run_store(out)
    return current.exists(_key(prefix, parts))


def get(out: Path, *parts: str) -> Any | None:
    current, prefix = run_store(out)
    return current.get(_key(prefix, parts))


def put(out: Path, value: Any, *parts: str) -> None:
    # written once: a record that is there is not replaced (the store raises: RecordExists of plybench's FileStore, DocumentExists of plystore's)
    current, prefix = run_store(out)
    current.put(_key(prefix, parts), value)


def keys(out: Path) -> set[str]:
    # every record of the run, as keys relative to its folder: one query to see which samples are saved
    current, prefix = run_store(out)
    start = len(prefix) + 1 if prefix else 0
    return {key[start:] for key in current.keys(prefix)}


def samples(out: Path, cell: str | None = None) -> list[dict[str, Any]]:
    # the saved samples of a cell, or of every cell (each in a folder of the run: a sample directly in the run folder is not one), in key order
    current, prefix = run_store(out)
    start = len(prefix) + 1 if prefix else 0
    keys = [key for key in current.keys(_key(prefix, (cell,) if cell else ())) if SAMPLE.fullmatch(key.rsplit("/", 1)[-1]) and (cell is not None or key[start:].count("/") >= 1)]
    found = current.get_many(keys)
    return [found[key] for key in keys if key in found]


def start_run(out: Path, config: Path) -> None:
    # records a start of the run: the config as it was read (once for each hash) and a line of run.jsonl with the command and the code
    current, prefix = run_store(out)
    text = config.read_bytes()
    digest = hashlib.sha256(text).hexdigest()
    # a check, not a catch: older plybench and plystore releases raise exceptions with no shared base for a record that is there
    if not current.exists(_key(prefix, ("config", f"{digest}.json"))):
        current.put(_key(prefix, ("config", f"{digest}.json")), json.loads(text))
    current.append(
        _key(prefix, ("run.jsonl",)),
        {"started": datetime.now(UTC).isoformat(), "command": sys.argv, "config": digest, "config_path": str(config), "provenance": provenance(["plyagents"])},
    )
