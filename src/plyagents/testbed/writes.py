from __future__ import annotations

from pathlib import Path
from typing import Any

from plybench.common.provenance import provenance
from plybench.trackers.llm_call import LLMCall
from plybench.utils.seed import derive_seed
from plyllm import LLM

from plyagents.testbed import records
from plyagents.testbed.cells import Cell, Draw, Writes, read_sample
from plyagents.textrl.apply.build import APPLIES
from plyagents.textrl.configs.components import Services
from plyagents.textrl.schedulers.build import SCHEDULERS
from plyagents.textrl.utils.calls import Calls

# the Apply component: an entry built from a list of lessons by an Apply of TextRL, written one after another into an empty entry as training writes
# them (each write's step from the scheduler, within the budget; with a batch, that many lessons per write), once per cell before its samples. The
# entry, each write and the calls of an LLM Apply (seeded by the cell and the write) are saved beside the samples (<cell>/entry.json), so a run that
# continues samples the same entry


async def write_loop_lesson(llm: LLM, cell: Cell, draw: Draw, old: str, lesson: str, index: int) -> tuple[str, dict[str, Any]]:
    # one write of the loop's Apply (mem-13): the lesson a move earned into the entry that move saw; index: the writes before it in the chain, for the
    # step; the calls seeded by the cell, the chain and the round. Returns the new entry and the write's record (as an entry.json write)
    assert cell.loop is not None and cell.loop.apply is not None
    services = Services(llm, lambda game: False)
    apply = APPLIES.build(APPLIES.config(cell.loop.apply), services)
    scheduler = SCHEDULERS.build(SCHEDULERS.config(cell.loop.scheduler), services)
    recorded: list[LLMCall] = []
    calls = Calls(llm, derive_seed(cell.name, draw.replicate, "apply", draw.sample), recorded.append)
    alpha = scheduler.share(index, index, 1)
    written = await apply.merge(cell.name, old, (lesson,), alpha, None, calls, "apply", (index + 1,), index)
    record = {"old": old, "lesson": lesson, "alpha": alpha, "new": written.new, "changed": written.changed, "calls": [call.to_dict() for call in recorded]}
    return written.new, record


async def loop_written_entry(llm: LLM, out: Path, cell: Cell, draw: Draw) -> tuple[str | None, dict[str, Any] | None]:
    # the entry of a loop sample when the loop has an Apply (mem-13): the lesson the round before earned, written into the entry the round before saw
    # (both saved with its sample); a failed move earned nothing, so the entry stays. Returns the entry (None: empty) and the write (None: no write)
    if draw.sample == 0:
        return None, None
    saved = [read_sample(out, cell, draw.at(k)) for k in range(draw.sample)]
    before = saved[-1]
    text = loop_input(cell, before)
    if text is None:
        return before["notes"], None
    index = sum(loop_input(cell, record) is not None for record in saved[:-1])
    entry, write = await write_loop_lesson(llm, cell, draw, before["notes"] or "", text, index)
    # a write from a neutral judgement (mem-21) says so; a lesson's write is recorded as before
    return entry or None, write | ({"from": "reason"} if before["loop"]["earned"] is None else {})


def loop_input(cell: Cell, record: dict[str, Any]) -> str | None:
    # what a saved round gives the loop's Apply: the lesson it earned; with neutral writes (mem-21), when it earned none, the loss's reason of its
    # judgement; None: nothing to write (no lesson and no neutral writes, a failed move, or a round not judged)
    assert cell.loop is not None
    if record["loop"]["earned"] is not None:
        return record["loop"]["earned"]
    judged = record["loop"].get("judged")
    return judged["reason"] if cell.loop.neutral and judged and judged.get("reason") else None


def read_entry(out: Path, cell: Cell) -> dict[str, Any] | None:
    # the saved entry of a cell with writes (records.py), None when there is none
    return records.get(out, cell.name, "entry.json")


def apply_model(writes: Writes) -> str | None:
    # the model an LLM Apply calls, for the plan, written as the players' models are (plyllm's provider:model:options); None for the code Apply
    model = getattr(APPLIES.config(writes.apply).params, "model", None)
    return model.config.to_string() if model is not None else None


async def build_entry(llm: LLM, cell: Cell, writes: Writes, out: Path, save: bool = True) -> str:
    # the cell's entry: the saved one when there is one (made with the same settings), else written now and, with save, saved
    saved = read_entry(out, cell)
    if saved is not None:
        if saved["settings"] != writes.settings():
            raise SystemExit(f"the entry of {cell.name} in {out} was made with other settings ({saved['settings']}), not {writes.settings()}; use another --out")
        return saved["entry"]
    services = Services(llm, lambda game: False)
    apply = APPLIES.build(APPLIES.config(writes.apply), services)
    scheduler = SCHEDULERS.build(SCHEDULERS.config(writes.scheduler), services)
    entry, written_records = "", []
    for index, start in enumerate(range(0, len(writes.lessons), writes.batch)):
        # one write per batch: its lessons together (the last batch may be shorter); the lessons already written are the ones the notes summarize
        batch = writes.lessons[start : start + writes.batch]
        recorded: list[LLMCall] = []
        calls = Calls(llm, derive_seed(cell.name, "apply", index), recorded.append)
        alpha = scheduler.share(index, index, 1)
        steps = tuple(range(start + 1, start + len(batch) + 1))
        written = await apply.merge(cell.name, entry, batch, alpha, writes.budget, calls, "apply", steps, start)
        record = {"old": entry} | ({"lesson": batch[0]} if writes.batch == 1 else {"lessons": list(batch)})
        record |= {"alpha": alpha, "kept": written.compressed, "new": written.new, "cut": written.cut, "changed": written.changed}
        written_records.append(record | {"calls": [call.to_dict() for call in recorded]})
        entry = written.new
    if save:
        records.put(out, {"settings": writes.settings(), "entry": entry, "writes": written_records, "provenance": provenance(["plyagents"])}, cell.name, "entry.json")
    return entry
