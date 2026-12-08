from __future__ import annotations

import json
from pathlib import Path

from plybench.common.provenance import provenance
from plybench.trackers.llm_call import LLMCall
from plybench.utils.seed import derive_seed
from plyllm import LLM

from plyagents.testbed.cells import Cell, Writes
from plyagents.textrl.apply.build import APPLIES
from plyagents.textrl.configs.components import Services
from plyagents.textrl.schedulers.build import SCHEDULERS
from plyagents.textrl.utils.calls import Calls

# the Apply component: an entry built from a list of lessons by an Apply of TextRL, written one after another into an empty entry as training writes
# them (each write's step from the scheduler, within the budget; with a batch, that many lessons per write), once per cell before its samples. The
# entry, each write and the calls of an LLM Apply (seeded by the cell and the write) are saved beside the samples (<cell>/entry.json), so a run that
# continues samples the same entry


def entry_path(out: Path, cell: Cell) -> Path:
    return out / cell.name / "entry.json"


def apply_model(writes: Writes) -> str | None:
    # the model an LLM Apply calls, for the plan, written as the players' models are (plyllm's provider:model:options); None for the code Apply
    model = getattr(APPLIES.config(writes.apply).params, "model", None)
    return model.config.to_string() if model is not None else None


async def build_entry(llm: LLM, cell: Cell, writes: Writes, out: Path, save: bool = True) -> str:
    # the cell's entry: the saved one when there is one (made with the same settings), else written now and, with save, saved
    path = entry_path(out, cell)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["settings"] != writes.settings():
            raise SystemExit(f"{path} was made with other settings ({saved['settings']}), not {writes.settings()}; use another --out")
        return saved["entry"]
    services = Services(llm, lambda game: False)
    apply = APPLIES.build(APPLIES.config(writes.apply), services)
    scheduler = SCHEDULERS.build(SCHEDULERS.config(writes.scheduler), services)
    entry, records = "", []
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
        records.append(record | {"calls": [call.to_dict() for call in recorded]})
        entry = written.new
    if save:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"settings": writes.settings(), "entry": entry, "writes": records, "provenance": provenance(["plyagents"])}, indent=1))
    return entry
