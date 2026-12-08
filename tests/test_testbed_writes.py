from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import cast

from plyllm import LLM

from plyagents.testbed.cells import Cell, Writes
from plyagents.testbed.writes import build_entry, entry_path

LESSONS = tuple(f"lesson {n}" for n in range(1, 8))


def cell(writes: Writes) -> Cell:
    return Cell("s", "M0", "L0", "bandit:", (), "textrl", None, writes=writes)


def build(tmp_path: Path, batch: int) -> dict:
    # the code Apply (truncate, no budget) calls no model, so no LLM is needed
    writes = Writes(LESSONS, "truncate", None, "constant[beta=0.5]", batch)
    out = tmp_path / f"batch{batch}"
    asyncio.run(build_entry(cast(LLM, None), cell(writes), writes, out))
    return json.loads(entry_path(out, cell(writes)).read_text())


def test_a_batch_writes_its_lessons_together_and_the_last_batch_is_shorter(tmp_path: Path) -> None:
    saved = build(tmp_path, 5)
    assert [record["lessons"] for record in saved["writes"]] == [list(LESSONS[:5]), list(LESSONS[5:])]
    assert saved["settings"]["batch"] == 5


def test_one_lesson_per_write_keeps_the_records_and_settings_of_before_batches(tmp_path: Path) -> None:
    saved = build(tmp_path, 1)
    assert [record["lesson"] for record in saved["writes"]] == list(LESSONS)
    assert "batch" not in saved["settings"] and all("lessons" not in record for record in saved["writes"])


def test_appended_without_a_budget_the_entry_does_not_depend_on_the_batch(tmp_path: Path) -> None:
    entries = {batch: build(tmp_path, batch)["entry"] for batch in (1, 5, 10)}
    assert entries[1] == entries[5] == entries[10] and all(lesson in entries[1] for lesson in LESSONS)
    assert len(build(tmp_path / "again", 10)["writes"]) == 1


def test_a_batch_below_one_is_refused() -> None:
    try:
        Writes.from_config({"lessons": ["a"], "apply": "truncate", "batch": 0})
    except ValueError:
        return
    raise AssertionError("a batch of 0 was accepted")
