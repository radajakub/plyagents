"""The records of a testbed run in the store: the keys are the paths the files have always had, in files and in any store."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from plybench.common.store import FileStore, RecordExists, use_store
from plystore import DocumentExists, MemoryStore

from plyagents.testbed import records
from plyagents.testbed.cells import Cell, Draw, read_runs, read_sample, sample_parts
from plyagents.testbed.sampling import FAIL, status

CELL = Cell("s", "M0", "L0", "state_bandit:game=tic_tac_toe,path=0;3;1;4", (), "textrl", None)
OUT = Path("analysis/run")


@pytest.fixture(params=["files", "memory"])
def where(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    # the same checks against files under the working directory and against a store that is not files
    monkeypatch.chdir(tmp_path)
    use_store(FileStore() if request.param == "files" else MemoryStore())
    yield request.param
    use_store(None)


def sample(draw: Draw, action: str | None = "<a>") -> dict:
    return {"cell": CELL.name, "game": draw.sample + 1, "replicate": draw.replicate, "action": action, "outcome": "won", "legal": ["<a>", "<b>"]}


def save(draws: list[Draw]) -> None:
    for draw in draws:
        records.put(OUT, sample(draw, None if draw.sample == 1 else "<a>"), *sample_parts(CELL, draw))


def test_samples_are_kept_by_cell_and_replicate_with_the_keys_of_the_files(where: str, tmp_path: Path):
    draws = [Draw(r, k, 3, 2) for r in range(2) for k in range(3)]
    save(draws)
    assert records.exists(OUT, *sample_parts(CELL, draws[0])) and not records.exists(OUT, CELL.name, "replicate_0", "sample_9.json")
    assert sample_parts(CELL, draws[4]) == (CELL.name, "replicate_1", "sample_1.json")
    assert len(records.samples(OUT, CELL.name)) == 6 and len(records.samples(OUT)) == 6
    runs = read_runs(OUT)
    assert sorted(runs[CELL.name]) == [0, 1] and [record["game"] for record in runs[CELL.name][1]] == [1, 2, 3]
    assert read_sample(OUT, CELL, draws[2])["game"] == 3
    # the single-replicate layout has no replicate folder
    assert sample_parts(CELL, Draw(0, 4, 5)) == (CELL.name, "sample_4.json")
    if where == "files":
        assert (tmp_path / OUT / CELL.name / "replicate_1" / "sample_1.json").is_file()


def test_a_sample_is_written_once_and_a_missing_one_is_an_error(where: str):
    draw = Draw(0, 0, 2)
    records.put(OUT, sample(draw), *sample_parts(CELL, draw))
    with pytest.raises((RecordExists, DocumentExists)):
        records.put(OUT, sample(draw), *sample_parts(CELL, draw))
    with pytest.raises(FileNotFoundError):
        read_sample(OUT, CELL, Draw(0, 1, 2))


def test_status_reads_the_samples_of_every_cell(where: str):
    save([Draw(0, k, 3) for k in range(3)])
    row = status([CELL], OUT, "L0")["cells"][0]
    assert row["cell"] == CELL.name and row["samples"] == 3 and set(row["shares"]) == {"<a>", FAIL}
    assert records.keys(OUT) == {f"{CELL.name}/sample_{k}.json" for k in range(3)}


def test_a_run_folder_under_a_data_link_keeps_the_key_of_its_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # analysis/ is a link into plydata: the key is the path in the repository, not the path the link points to
    repo, data = tmp_path / "repo", tmp_path / "plydata"
    (data / "analysis").mkdir(parents=True)
    repo.mkdir()
    (repo / "analysis").symlink_to(data / "analysis")
    monkeypatch.chdir(repo)
    use_store(MemoryStore())
    try:
        assert records.run_store(Path("analysis/run"))[1] == "analysis/run"
        records.put(Path("analysis/run"), {"a": 1}, CELL.name, "sample_0.json")
        assert records.samples(Path("analysis/run")) == [{"a": 1}]
    finally:
        use_store(None)


def test_every_start_is_a_line_of_run_jsonl_and_a_config_is_kept_once(where: str, tmp_path: Path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"samples": 3}))
    records.start_run(OUT, config)
    records.start_run(OUT, config)
    config.write_text(json.dumps({"samples": 4}))
    records.start_run(OUT, config)
    keys = records.run_store(OUT)[0].keys("analysis/run")
    assert len([key for key in keys if key.startswith("analysis/run/config/")]) == 2
    lines = records.run_store(OUT)[0].read_log("analysis/run/run.jsonl")
    assert len(lines) == 3 and lines[0]["config"] == lines[1]["config"] != lines[2]["config"]
    assert {"started", "command", "config_path", "provenance"} <= set(lines[0]) and "plyagents" in json.dumps(lines[0]["provenance"])


def test_a_run_folder_outside_the_working_directory_is_files_there_or_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    outside = tmp_path / "elsewhere"
    inside = tmp_path / "inside"
    inside.mkdir()
    monkeypatch.chdir(inside)
    use_store(FileStore())
    records.put(outside, {"a": 1}, CELL.name, "sample_0.json")
    assert json.loads((outside / CELL.name / "sample_0.json").read_text()) == {"a": 1}
    use_store(MemoryStore())
    with pytest.raises(SystemExit, match="outside the working directory"):
        records.put(outside, {"a": 1}, CELL.name, "sample_0.json")
    use_store(None)
