"""The testbed command line, installed as `plyagents-testbed` (pyproject [project.scripts]) and kept as scripts/testbed.py."""

from __future__ import annotations

import runpy
import sys

import pytest

from plyagents.testbed.cli import main


@pytest.mark.parametrize("command", [["sample"], ["build", "explore"], ["build", "memory"], ["analyse", "bandit"], ["analyse", "policy"]])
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
