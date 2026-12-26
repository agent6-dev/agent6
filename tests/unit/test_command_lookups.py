# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The lookups made with no command running name the program a command's PATH finds.

`partial` and `full` leave a PATH folder they do not show off the commands' PATH. `exec --new`,
`check verify`, the inference behind it and `machine check` searched the operator's whole PATH,
and none of them followed a link to a file the commands do not see.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import shutil
import tempfile
from typing import Any

import pytest

from agent6 import kinds
from agent6.app import sandbox_paths
from agent6.app.machine import check
from agent6.config import model as config_model
from agent6.sandbox import detect, tool_paths
from agent6.tools import dispatch, policy
from agent6.ui.cli import check_cmds, exec_cmds
from tests.unit import test_child_start as child_start
from tests.unit import test_exec_new

# `partial` grants the host's /tmp whole: a folder it does not show lies on this disk.
operator_disk = child_start.operator_disk
host = test_exec_new.host

_SYSTEM = "/usr/bin:/bin"


@pytest.fixture(params=["partial", "full"])
def confined(request: pytest.FixtureRequest) -> config_model.Config:
    """Give a config of each level whose commands do not see the operator's whole disk."""
    return config_model.Config.model_validate(
        {"sandbox": {"isolation": request.param, "network": "host"}}
    )


@pytest.fixture
def checkout(operator_disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Enter a checkout with a folder the sandbox does not show first on PATH.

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
    # A host can have `/snap/bin`, which agent6 adds to the PATH and no default grant shows.
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", tuple)
    monkeypatch.chdir(root)
    return root


@pytest.mark.parametrize(
    ("isolation", "grants", "shown"),
    [
        ("full", False, False),
        ("full", True, True),
        ("partial", False, False),
        ("partial", True, True),
        ("none", False, True),
        ("container", False, True),
    ],
)
@pytest.mark.parametrize("resolved", [True, False])
def test_the_commands_path_holds_only_the_folders_a_command_sees(
    checkout: pathlib.Path, isolation: str, grants: bool, shown: bool, resolved: bool
) -> None:
    """Under `full`, a lookup found a program in a folder the jail does not mount."""
    folder = checkout.parent / "venv" / "bin"
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": isolation, "extra_read_paths": [str(folder)] if grants else []}}
    )
    levels: dict[str, kinds.IsolationLevel] = {"full": "full", "partial": "partial"}
    level = levels.get(isolation, "none") if resolved else None
    entries = tool_paths.jail_search_path().split(":")
    assert entries[0] == str(folder)
    search = sandbox_paths.command_search_path(cfg, checkout, selected=level)
    assert search.split(":") == (entries if shown else entries[1:])


def test_full_leaves_a_folder_below_the_hosts_dev_shm_off_the_commands_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The jail mounts its own /dev/shm, and the folder stayed on the PATH of its commands."""
    shm = pathlib.Path("/dev/shm")
    if not os.access(shm, os.W_OK):
        pytest.skip("needs a writable /dev/shm")
    levels: tuple[kinds.IsolationLevel, ...] = ("full", "none")
    with tempfile.TemporaryDirectory(prefix="agent6-path-", dir=shm) as folder:
        monkeypatch.setenv("PATH", f"{folder}:{_SYSTEM}")
        searched = {
            level: sandbox_paths.command_search_path(
                config_model.Config(), tmp_path, selected=level
            ).split(":")
            for level in levels
        }
    assert {level: folder in entries for level, entries in searched.items()} == {
        "full": False,
        "none": True,
    }


def test_full_shows_its_own_dev_pts_and_nothing_below_the_hosts(tmp_path: pathlib.Path) -> None:
    """The jail mounts its own devpts, and a path below the host's read as shown."""
    cfg = config_model.Config()
    grants = policy.resolve_grants(cfg, tmp_path)
    ws = policy.workspace_for(cfg, tmp_path, grants=grants)
    _rows, _masked, access = sandbox_paths._command_rules(cfg, ws, grants, "full", None, 6)
    pts = pathlib.Path("/dev/pts")
    assert (access(pts), access(pts / "0")) == ("rw", "--")


def test_exec_new_opens_the_shell_a_command_finds(
    checkout: pathlib.Path,
    host: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    confined: config_model.Config,
) -> None:
    """The shell came from the folder the sandbox does not show."""
    monkeypatch.setenv("SHELL", "/operator/sh")
    assert exec_cmds.exec_new(confined, checkout, ()) == 5
    assert host["policy"].argv == (shutil.which("sh", path=_SYSTEM),)
    monkeypatch.setenv("SHELL", "/operator/unshown-tool")
    assert exec_cmds.exec_new(confined, checkout, ()) == 5
    assert host["policy"].argv == ("/bin/sh",)


@pytest.mark.usefixtures("checkout")
def test_check_verify_resolves_the_gate_as_a_command_does(confined: config_model.Config) -> None:
    """The gate's first word resolved to a program its command cannot run."""
    (found,) = check_cmds._doctor_check_verify(confined.with_verify_command(("sh", "-c", "true")))
    assert (found.status, found.detail) == (
        "PASS",
        f"resolves to {shutil.which('sh', path=_SYSTEM)}",
    )
    (missing,) = check_cmds._doctor_check_verify(confined.with_verify_command(("unshown-tool",)))
    assert (missing.status, missing.detail) == (
        "FAIL",
        "not found on the command PATH: 'unshown-tool'",
    )


@pytest.fixture
def dangling(checkout: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Name a tool in a PATH folder the sandbox shows, linked to a file it does not show."""
    folder = checkout / "bin"
    folder.mkdir()
    (folder / "linked-tool").symlink_to(checkout.parent / "venv" / "bin" / "unshown-tool")
    monkeypatch.setenv("PATH", f"{folder}:{_SYSTEM}")
    return "linked-tool"


def test_no_lookup_names_a_tool_whose_link_leads_out_of_the_sandbox(
    checkout: pathlib.Path,
    dangling: str,
    host: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    confined: config_model.Config,
) -> None:
    """A run inferred a gate that `check verify` fails, and `exec --new` opened no shell."""
    target = checkout.parent / "venv" / "bin" / "unshown-tool"
    (row,) = check_cmds._doctor_check_verify(confined.with_verify_command((dangling,)))
    assert (row.status, row.detail) == (
        "FAIL",
        f"{checkout / 'bin' / dangling} leads to {target}, which commands cannot see;"
        f" sandbox.tool_paths adds {target.parent}",
    )
    (checkout / "AGENTS.md").write_text(f"Verify: {dangling} check\n", encoding="utf-8")
    (row,) = check_cmds._doctor_check_verify(confined)
    assert "a run here infers" not in row.detail
    assert f"names `{dangling} check`, and the sandbox has no `{dangling}`" in row.detail
    monkeypatch.setenv("SHELL", f"/operator/{dangling}")
    assert exec_cmds.exec_new(confined, checkout, ()) == 5
    assert host["policy"].argv == ("/bin/sh",)


def test_an_inferred_gate_names_a_runner_a_command_finds(
    checkout: pathlib.Path, confined: config_model.Config
) -> None:
    """The inference with no session took a runner only the unshown folder has."""
    (checkout / "AGENTS.md").write_text("Verify: unshown-tool check\n", encoding="utf-8")
    (row,) = check_cmds._doctor_check_verify(confined)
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


@pytest.mark.parametrize("isolation", ["partial", "full"])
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
    checkout: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    isolation: str,
    command: list[str],
    called_from: str,
) -> None:
    """A tool only an unshown folder has passed the check, and its state exited 127."""
    env = dataclasses.replace(detect.probed_environment(), landlock_abi=6, userns_supported=True)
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
    operator.write_text(f'[sandbox]\nisolation = "{isolation}"\nextra_read_paths = [{folder}]\n')
    warnings = check.check_bundle(machine, checkout, config_paths=(operator,)).warnings
    assert [text.partition(" does not resolve")[0] for text in warnings] == [
        f"`unshown-tool` ({called_from})"
    ]


@pytest.mark.parametrize("isolation", ["partial", "full"])
def test_machine_check_follows_a_tools_link_where_its_state_does(
    checkout: pathlib.Path, dangling: str, monkeypatch: pytest.MonkeyPatch, isolation: str
) -> None:
    """A tool linked to a file only the granted state shows passed for the narrow one as well."""
    env = dataclasses.replace(detect.probed_environment(), landlock_abi=6, userns_supported=True)
    monkeypatch.setattr(detect, "probed_environment", lambda: env)
    folder = json.dumps(str(checkout.parent / "venv"))
    command = json.dumps([dangling])
    machine = checkout / "lookups.asm.toml"
    machine.write_text(
        _MACHINE.replace('"FOLDER"', folder).replace("GRANTED", command).replace("NARROW", command)
    )
    operator = checkout.parent / "operator.toml"
    operator.write_text(f'[sandbox]\nisolation = "{isolation}"\nextra_read_paths = [{folder}]\n')
    (warning,) = check.check_bundle(machine, checkout, config_paths=(operator,)).warnings
    assert warning.startswith(f"`{dangling}` ([states.narrow] command) does not resolve")


def test_a_dispatcher_without_a_session_finds_no_program(
    checkout: pathlib.Path, confined: config_model.Config
) -> None:
    """A dispatcher that runs no command answered from the host's PATH and adopted a gate."""
    bare = dispatch.ToolDispatcher(root=checkout, config=confined, isolation="partial")
    assert not bare.executable_available("unshown-tool")
    assert not bare.adopt_verify_command(("unshown-tool", "check"))
    assert bare.config.harness.verify.command == "auto"
