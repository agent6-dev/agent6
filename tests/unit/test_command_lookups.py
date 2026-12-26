# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The lookups made with no command running name the program a command's PATH finds.

`partial` leaves a PATH folder it does not show off the commands' PATH. `exec --new`, `check
verify`, the inference behind it and `machine check` searched the operator's whole PATH.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
from typing import Any

import pytest

from agent6.app.machine import check
from agent6.config import model as config_model
from agent6.sandbox import detect
from agent6.tools import dispatch
from agent6.ui.cli import check_cmds, exec_cmds
from tests.unit import test_child_start as child_start
from tests.unit import test_exec_new

# `partial` grants the host's /tmp whole: a folder it does not show lies on this disk.
operator_disk = child_start.operator_disk
host = test_exec_new.host

_SYSTEM = "/usr/bin:/bin"
_PARTIAL = config_model.Config.model_validate(
    {"sandbox": {"isolation": "partial", "network": "host"}}
)


@pytest.fixture
def checkout(operator_disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Enter a checkout with a folder `partial` does not show first on PATH.

    The folder holds an `sh` beside the system's, and a tool no other folder has.
    """
    folder = operator_disk / "venv" / "bin"
    folder.mkdir(parents=True)
    for name in ("sh", "unshown-tool"):
        (folder / name).write_text("#!/bin/sh\n", encoding="utf-8")
        (folder / name).chmod(0o755)
    root = operator_disk / "checkout"
    (root / ".git").mkdir(parents=True)
    monkeypatch.setenv("PATH", f"{folder}:{_SYSTEM}")
    monkeypatch.chdir(root)
    return root


def test_exec_new_opens_the_shell_a_command_finds(
    checkout: pathlib.Path, host: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shell came from the folder the sandbox does not show."""
    monkeypatch.setenv("SHELL", "/operator/sh")
    assert exec_cmds.exec_new(_PARTIAL, checkout, ()) == 5
    assert host["policy"].argv == (shutil.which("sh", path=_SYSTEM),)
    monkeypatch.setenv("SHELL", "/operator/unshown-tool")
    assert exec_cmds.exec_new(_PARTIAL, checkout, ()) == 5
    assert host["policy"].argv == ("/bin/sh",)


@pytest.mark.usefixtures("checkout")
def test_check_verify_resolves_the_gate_as_a_command_does() -> None:
    """The gate's first word resolved to a program its command cannot run."""
    (found,) = check_cmds._doctor_check_verify(_PARTIAL.with_verify_command(("sh", "-c", "true")))
    assert (found.status, found.detail) == (
        "PASS",
        f"resolves to {shutil.which('sh', path=_SYSTEM)}",
    )
    (missing,) = check_cmds._doctor_check_verify(_PARTIAL.with_verify_command(("unshown-tool",)))
    assert (missing.status, missing.detail) == (
        "FAIL",
        "not found on the command PATH: 'unshown-tool'",
    )


def test_an_inferred_gate_names_a_runner_a_command_finds(checkout: pathlib.Path) -> None:
    """The inference with no session took a runner only the unshown folder has."""
    (checkout / "AGENTS.md").write_text("Verify: unshown-tool check\n", encoding="utf-8")
    (row,) = check_cmds._doctor_check_verify(_PARTIAL)
    assert "a run here infers" not in row.detail
    assert "names `unshown-tool check`, and the sandbox has no `unshown-tool`" in row.detail


_MACHINE = """
machine = "lookups"
version = 1
initial = "granted"

[budget]
max_transitions = 10

[config.sandbox]
extra_read_paths = []

[states.granted]
kind = "tool"
command = GRANTED
timeout_s = 5
on = { ok = "narrow", nonzero = "narrow", timeout = "narrow" }

[states.granted.config.sandbox]
extra_read_paths = ["FOLDER"]

[states.narrow]
kind = "tool"
command = NARROW
timeout_s = 5
on = { ok = "done", nonzero = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "done"
"""


@pytest.mark.parametrize(
    ("command", "called_from"),
    [
        (["unshown-tool"], "[states.narrow] command"),
        (["python3", "./scripts/STATE.py"], "scripts/narrow.py in [states.narrow]"),
        (
            ["sh", "-c", "python3 scripts/STATE.py"],
            "scripts/granted.py in [states.narrow], scripts/narrow.py in [states.narrow]",
        ),
    ],
    ids=["command", "script", "script-behind-a-shell"],
)
def test_machine_check_looks_a_tool_up_where_its_state_does(
    checkout: pathlib.Path, monkeypatch: pytest.MonkeyPatch, command: list[str], called_from: str
) -> None:
    """A tool only an unshown folder has passed the check, and its state exited 127."""
    env = dataclasses.replace(detect.probed_environment(), landlock_abi=6)
    monkeypatch.setattr(detect, "probed_environment", lambda: env)
    folder = json.dumps(str(checkout.parent / "venv"))
    text = _MACHINE.replace('"FOLDER"', folder)
    scripts = checkout / "scripts"
    scripts.mkdir()
    for state in ("granted", "narrow"):
        argv = [word.replace("STATE", state) for word in command]
        text = text.replace(state.upper(), json.dumps(argv))
        if command != ["unshown-tool"]:
            (scripts / f"{state}.py").write_text(
                'import subprocess\n\nsubprocess.run(["unshown-tool"])\n'
            )
    machine = checkout / "lookups.asm.toml"
    machine.write_text(text)
    operator = checkout.parent / "operator.toml"
    operator.write_text(f'[sandbox]\nisolation = "partial"\nextra_read_paths = [{folder}]\n')
    warnings = check.check_bundle(machine, checkout, config_paths=(operator,)).warnings
    assert [text.partition(" does not resolve")[0] for text in warnings] == [
        f"`unshown-tool` ({called_from})"
    ]


def test_a_dispatcher_without_a_session_finds_no_program(checkout: pathlib.Path) -> None:
    """A dispatcher that runs no command answered from the host's PATH and adopted a gate."""
    bare = dispatch.ToolDispatcher(root=checkout, config=_PARTIAL, isolation="partial")
    assert not bare.executable_available("unshown-tool")
    assert not bare.adopt_verify_command(("unshown-tool", "check"))
    assert bare.config.harness.verify.command == "auto"
