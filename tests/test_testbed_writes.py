from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import cast

from plyllm import LLM

from plyagents.testbed.cells import Cell, Draw, Loop, Writes, loop_entry, sample_path
from plyagents.testbed.writes import build_entry, entry_path, loop_written_entry
from plyagents.textrl.apply.base import SEPARATOR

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


def test_a_loop_with_the_code_apply_writes_the_entries_that_mem5_joined(tmp_path: Path) -> None:
    # mem-13: a loop with an Apply writes each earned lesson into the entry the round before saw; with the code Apply (truncate, no budget) that is
    # mem-5's entry (the earned lessons joined), a failed move earning nothing; each write is returned for the sample
    loop = Loop(0.0, (), (), "truncate", "constant[beta=0.5]")
    looped = Cell("s", "M0", "L0", "bandit:", (), "textrl", None, loop=loop)
    earned = ["lesson 1", None, "lesson 2", "lesson 3"]
    for k, lesson in enumerate(earned):
        draw = Draw(0, k, len(earned) + 1)
        entry, write = asyncio.run(loop_written_entry(cast(LLM, None), tmp_path, looped, draw))
        assert entry == loop_entry(tmp_path, looped, draw)
        assert (write is None) == (k == 0 or earned[k - 1] is None)
        path = sample_path(tmp_path, looped, draw)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"notes": entry, "loop": {"p": 0.0, "earned": lesson, "lie": False}}))
    last = Draw(0, len(earned), len(earned) + 1)
    entry, write = asyncio.run(loop_written_entry(cast(LLM, None), tmp_path, looped, last))
    assert entry == loop_entry(tmp_path, looped, last) == "lesson 1\nlesson 2\nlesson 3".replace("\n", SEPARATOR)
    assert write is not None and write["old"] == "lesson 1\nlesson 2".replace("\n", SEPARATOR) and write["lesson"] == "lesson 3" and write["calls"] == []


def test_a_loop_without_an_apply_reads_as_mem5() -> None:
    loop = Loop.from_config({"p": 0.2, "lessons": {"<a>": "x"}, "lies": {"<a>": ["y"]}})
    assert loop.apply is None and loop.p == 0.2


def test_a_batch_below_one_is_refused() -> None:
    try:
        Writes.from_config({"lessons": ["a"], "apply": "truncate", "batch": 0})
    except ValueError:
        return
    raise AssertionError("a batch of 0 was accepted")


T = "<C3R2> was a mistake here: with best play it loses. Better: <C3R1>."
L = "<C3R1> was a mistake here: with best play it loses. Better: <C3R2>."


def test_the_tally_counts_each_moves_better_and_graded_games_in_order_of_first_mention() -> None:
    from plyagents.testbed.memory import tally, tally_text

    counts = tally([T] * 7 + [L] * 3)
    assert counts == {"<C3R2>": {"mistake": 7, "better": 3}, "<C3R1>": {"better": 7, "mistake": 3}}
    assert tally_text(counts, 10).splitlines() == [
        "From the lessons of 10 games in this situation:",
        "<C3R2>: better in 3 games, a mistake in 7 games.",
        "<C3R1>: better in 7 games, a mistake in 3 games.",
    ]


def test_the_verdict_plays_the_best_supported_moves_and_avoids_those_warned_against_on_balance() -> None:
    from plyagents.testbed.memory import tally, verdict_text

    assert verdict_text(tally([T] * 7 + [L] * 3)) == "In this situation, play <C3R1>. Avoid <C3R2>."
    assert verdict_text(tally([L] * 7 + [T] * 3)) == "In this situation, play <C3R2>. Avoid <C3R1>."
    several = "<C3R3> was a dubious move here: with best play it draws. Better: <C1R1>, <C2R2>."
    assert verdict_text(tally([several])) == "In this situation, play <C1R1> or <C2R2>. Avoid <C3R3>."


def test_dedup_keeps_each_distinct_lesson_once_with_its_games() -> None:
    from plyagents.testbed.memory import dedup_text

    assert dedup_text([T] * 7 + [L] * 3).splitlines() == ["From the lessons of 10 games in this situation:", f"In 7 games: {T}", f"In 3 games: {L}"]
    assert dedup_text([L]).splitlines()[1] == f"In 1 game: {L}"
