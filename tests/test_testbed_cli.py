"""The testbed command line, installed as `plyagents-testbed` (pyproject [project.scripts]) and kept as scripts/testbed.py."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest
from plybench.common.store import FileStore, use_store

from plyagents.testbed import memory, records
from plyagents.testbed.cli import main


@pytest.mark.parametrize(
    "command", [["sample"], ["build", "explore"], ["build", "memory"], ["build", "noise"], ["analyse", "memory"], ["analyse", "bandit"], ["analyse", "policy"], ["show"]]
)
def test_every_command_has_help(command: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(sys, "argv", ["plyagents-testbed", *command, "--help"])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 0 and "usage: plyagents-testbed" in capsys.readouterr().out


def test_the_script_is_a_wrapper_of_the_same_main(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(sys, "argv", ["testbed.py", "sample", "--help"])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path("scripts/testbed.py", run_name="__main__")
    assert stop.value.code == 0 and "--config" in capsys.readouterr().out


def test_analyse_memory_plans_as_a_scripts_job_and_writes_its_output(tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    # plyservice plans a scripts job by --check --json (no models, one output) and appends --job-report; the analysis is stubbed here (it needs samples)
    monkeypatch.chdir(tmp_path)
    use_store(FileStore())
    try:
        (tmp_path / "config.json").write_text("{}")
        base = ["plyagents-testbed", "analyse", "memory", "--config", "config.json", "--results", "analysis/run", "--out", "analysis/run.txt"]
        monkeypatch.setattr(sys, "argv", [*base, "--check", "--json"])
        with pytest.raises(SystemExit) as stop:
            main()
        plan = json.loads(capsys.readouterr().out)
        assert stop.value.code == 1 and plan["problems"] == ["no samples in analysis/run"] and plan["models"] == [] and plan["outputs"] == ["analysis/run.txt"]
        records.put(Path("analysis/run"), {"action": "<a>"}, "cell", "sample_0.json")
        monkeypatch.setattr(sys, "argv", [*base, "--check", "--json"])
        with pytest.raises(SystemExit) as stop:
            main()
        assert stop.value.code == 0 and json.loads(capsys.readouterr().out)["problems"] == []
        monkeypatch.setattr(memory, "analyse_printed", lambda args: print("P(best) 0.90"))
        monkeypatch.setattr(sys, "argv", [*base, "--job-report", "report.json"])
        main()
        assert capsys.readouterr().out == "P(best) 0.90\n" and (tmp_path / "analysis/run.txt").read_text() == "P(best) 0.90\n"
        report = json.loads((tmp_path / "report.json").read_text())
        assert report["finished"] and report["progress"]["done"] == report["progress"]["total"] == 1
    finally:
        use_store(None)
