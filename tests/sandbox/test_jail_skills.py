# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A session's commands reach a used skill's folder: the files `use_skill` serves, read-only."""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from typing import Any

import pytest

from agent6 import kinds
from agent6.app.session import runtime as session_runtime
from agent6.config import harness_config
from agent6.config import model as config_model
from agent6.sandbox import detect
from agent6.sessions import event_log, layout
from agent6.tools import operator_prompts

# The `partial` case needs no namespaces: Landlock and seccomp bind without them.
_FULL = pytest.param("full", marks=pytest.mark.needs_namespaces)


@pytest.fixture
def scratch() -> Iterator[pathlib.Path]:
    """A directory no isolation level grants: partial grants the host's /tmp wholesale."""
    base = pathlib.Path("/var/tmp")
    if not (base.is_dir() and os.access(base, os.W_OK)):
        pytest.skip("/var/tmp is not writable here")
    made = pathlib.Path(tempfile.mkdtemp(prefix="agent6-jail-skills-", dir=base)).resolve()
    try:
        yield made
    finally:
        shutil.rmtree(made, ignore_errors=True)


@pytest.fixture(autouse=True)
def _system_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start agent6 with PATH `/usr/bin:/bin`, not the PATH that ran pytest.

    Under `partial`, `python3` cannot read the `pyvenv.cfg` of an ungranted venv first on PATH.
    """
    monkeypatch.setenv("PATH", "/usr/bin:/bin")


def _demo_skill(base: pathlib.Path) -> pathlib.Path:
    """Write a skill with a script, a reference, hidden entries and files beside its folder.

    The hidden entries include an older install's record; the current one sits beside the folder.
    """
    folder = base / "skills" / "demo"
    (folder / "scripts").mkdir(parents=True)
    (folder / "refs").mkdir()
    (folder / "SKILL.md").write_text(
        "---\nname: demo\ndescription: Use when testing.\n---\n\nRun scripts/x.py.\n",
        encoding="utf-8",
    )
    (folder / "scripts" / "x.py").write_text("print('skill script ran')\n", encoding="utf-8")
    tool = folder / "scripts" / "tool.sh"
    tool.write_text("#!/bin/sh\necho tool ran\n", encoding="utf-8")
    tool.chmod(0o755)
    (folder / "refs" / "a.md").write_text("reference\n", encoding="utf-8")
    (folder / "refs" / ".env").write_text("TOKEN=hidden-env\n", encoding="utf-8")
    (folder / ".origin.toml").write_text('url = "hidden-origin"\n', encoding="utf-8")
    (base / "skills" / ".origin").mkdir()
    record = base / "skills" / ".origin" / "demo.toml"
    record.write_text('url = "hidden-record"\n', encoding="utf-8")
    (base / "skills" / "beside.txt").write_text("beside-the-skill\n", encoding="utf-8")
    (base / "secrets.toml").write_text("beside-the-skills\n", encoding="utf-8")
    return folder


def _session_tools(
    root: pathlib.Path,
    cfg: config_model.Config,
    isolation: kinds.IsolationLevel,
    mode: kinds.LoopMode = "run",
    *,
    state: pathlib.Path | None = None,
) -> session_runtime.SessionTools:
    """Build a session's tools the way a run does, its command session included."""
    if isolation == "partial" and detect.probed_environment().landlock_abi < 1:
        pytest.skip("partial isolation requires Landlock")
    session_layout = layout.SessionLayout(state or root.parent / "state", "skills")
    session_layout.session_dir.mkdir(parents=True)
    approve = operator_prompts.ApprovalAnswer("yes", "frontend")
    return session_runtime.build_session_tools(
        cfg,
        cwd=root,
        state_dir=session_layout.state_dir,
        layout=session_layout,
        isolation=isolation,
        mode=mode,
        events=event_log.EventSink(session_layout.logs_path),
        prompts=operator_prompts.OperatorPrompts(approver=lambda _request: approve),
        loop_log=lambda _line: None,
        mcp_manager=None,
        rm_role=harness_config.RoleModel(provider="test", model="test"),
    )


def _config(folder: pathlib.Path, isolation: kinds.IsolationLevel) -> config_model.Config:
    return config_model.Config.model_validate(
        {
            "sandbox": {"isolation": isolation, "run_commands": "allow"},
            "skills": {"extra_dirs": [str(folder.parent)]},
        }
    )


@pytest.mark.parametrize("isolation", [_FULL, "partial"])
def test_a_used_skill_s_scripts_run_and_nothing_else_of_it_opens(
    scratch: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A skill's script could not run: the jail held no path to the skill's folder.

    The folder is reached as `use_skill` serves it: read and execute, no write, no dot entry,
    and nothing that sits beside it.
    """
    folder = _demo_skill(scratch)
    repo = scratch / "repo"
    repo.mkdir()
    dispatcher = _session_tools(repo, _config(folder, isolation), isolation).dispatcher

    def run(*argv: str) -> dict[str, Any]:
        return dispatcher.dispatch("run_command", {"argv": list(argv)}).to_wire()

    try:
        used = dispatcher.dispatch("use_skill", {"name": "demo"}).to_wire()
        script = run("python3", f"{folder}/scripts/x.py")
        tool = run(f"{folder}/scripts/tool.sh")
        reference = run("cat", f"{folder}/refs/a.md")
        kept_out = [
            run("cat", str(path))
            for path in (
                folder / ".origin.toml",
                folder.parent / ".origin" / "demo.toml",
                folder / "refs" / ".env",
                folder.parent / "beside.txt",
                scratch / "secrets.toml",
            )
        ]
        writes = {
            name: run("sh", "-c", f"echo changed >> {folder}/{name}")
            for name in ("SKILL.md", "scripts/x.py", "scripts/new.py", "new.md")
        }
    finally:
        dispatcher.close()
    assert script["returncode"] == 0 and script["stdout"] == "skill script ran\n", script
    assert tool["returncode"] == 0 and tool["stdout"] == "tool ran\n", tool
    assert reference["returncode"] == 0 and reference["stdout"] == "reference\n", reference
    assert used["dir"] == str(folder)
    for result in kept_out:
        assert result["returncode"] != 0, result
        assert "hidden-" not in str(result["stdout"]) and "beside-" not in str(result["stdout"])
    for name in ("SKILL.md", "scripts/x.py", "scripts/new.py"):
        assert writes[name]["returncode"] != 0, writes[name]
    # `full` takes a new file at the folder's top into the jail's own root, never the host's.
    assert not (folder / "new.md").exists() and not (folder / "scripts" / "new.py").exists()
    assert "changed" not in (folder / "SKILL.md").read_text(encoding="utf-8")
    assert "changed" not in (folder / "scripts" / "x.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("isolation", [_FULL, "partial"])
def test_a_skill_file_name_that_is_not_utf8_leaves_commands_running(
    scratch: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The launcher refused a policy naming such a file, so the session could not start."""
    folder = _demo_skill(scratch)
    (folder / os.fsdecode(b"caf\xe9.md")).write_text("latin-1 name\n", encoding="utf-8")
    repo = scratch / "repo"
    repo.mkdir()
    dispatcher = _session_tools(repo, _config(folder, isolation), isolation).dispatcher
    try:
        script = dispatcher.dispatch("run_command", {"argv": ["python3", f"{folder}/scripts/x.py"]})
    finally:
        dispatcher.close()
    wire = script.to_wire()
    assert wire["returncode"] == 0 and wire["stdout"] == "skill script ran\n", wire


@pytest.mark.parametrize("isolation", [_FULL, "partial"])
def test_a_workspace_inside_a_listed_skill_s_folder_stays_writable(
    scratch: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A read-only grant on the workspace's own files stopped commands writing them under `full`."""
    folder = _demo_skill(scratch)
    repo = folder / "work"
    repo.mkdir()
    (repo / "notes.md").write_text("first\n", encoding="utf-8")
    tools = _session_tools(repo, _config(folder, isolation), isolation, state=scratch / "state")
    dispatcher = tools.dispatcher

    def run(*argv: str) -> dict[str, Any]:
        return dispatcher.dispatch("run_command", {"argv": list(argv)}).to_wire()

    try:
        wrote = run("sh", "-c", "echo more >> notes.md")
        script = run("python3", f"{folder}/scripts/x.py")
    finally:
        dispatcher.close()
    assert wrote["returncode"] == 0, wrote
    assert (repo / "notes.md").read_text(encoding="utf-8") == "first\nmore\n"
    assert script["returncode"] == 0 and script["stdout"] == "skill script ran\n", script


@pytest.mark.parametrize("isolation", [_FULL, "partial"])
def test_a_session_without_use_skill_gets_no_grant(
    scratch: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """An ask session's model cannot read a skill, so its commands cannot either."""
    folder = _demo_skill(scratch)
    repo = scratch / "repo"
    repo.mkdir()
    dispatcher = _session_tools(repo, _config(folder, isolation), isolation, "ask").dispatcher
    try:
        read = dispatcher.dispatch("run_command", {"argv": ["cat", f"{folder}/SKILL.md"]})
    finally:
        dispatcher.close()
    wire = read.to_wire()
    assert wire["returncode"] != 0 and "Run scripts" not in str(wire["stdout"]), wire


_CLI = (sys.executable, "-c", "from agent6.ui.cli import entry; raise SystemExit(entry.cli_main())")
_WRITES = "commands can write the skills in"
_WRITES_PART = "commands can write part of the skills in"


def _start_warnings(repo: pathlib.Path, isolation: str, toml: str = "") -> str:
    """Return what `agent6 exec --new -- true` prints on stderr in the repo under the config."""
    if isolation == "partial" and detect.probed_environment().landlock_abi < 1:
        pytest.skip("partial isolation requires Landlock")
    config = repo.parent / "config.toml"
    config.write_text(f'[sandbox]\nisolation = "{isolation}"\n{toml}', encoding="utf-8")
    done = subprocess.run(
        (*_CLI, "--config", str(config), "exec", "--new", "--", "true"),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        cwd=repo,
        check=False,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    return done.stderr


@pytest.mark.parametrize("isolation", [_FULL, "partial"])
def test_a_skills_folder_inside_the_workspace_warns_at_start(
    scratch: pathlib.Path, isolation: str
) -> None:
    """A command rewrote a skill in such a folder silently, and later runs loaded what it wrote."""
    repo = scratch / "repo"
    folder = repo / "myskills"
    folder.mkdir(parents=True)
    err = _start_warnings(repo, isolation, f'[skills]\nextra_dirs = ["{folder}"]\n')
    assert (
        f"[agent6] WARNING: {_WRITES} {folder} (it is inside the workspace): a command can"
        " rewrite a skill, and every later run that lists"
        f" `{folder}` in `skills.extra_dirs` loads it.\n" in err
    )


@pytest.mark.parametrize("isolation", [_FULL, "partial"])
def test_a_store_skill_linked_into_the_workspace_warns_at_start(
    scratch: pathlib.Path, isolation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command rewrote a store skill linked into the workspace, and later runs loaded it."""
    data = scratch / "data"
    store = data / "agent6" / "skills"
    store.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    repo = scratch / "repo"
    real = repo / "myskill"
    real.mkdir(parents=True)
    (real / "SKILL.md").write_text("---\nname: demo\ndescription: d\n---\nbody\n", "utf-8")
    (store / "demo").symlink_to(real)
    err = _start_warnings(repo, isolation)
    assert (
        f"[agent6] WARNING: commands can write the skill in {store / 'demo'}, which resolves to"
        f" {real} (it is inside the workspace): a command can rewrite it, and every later run"
        " loads it.\n" in err
    )


@pytest.mark.needs_namespaces
def test_a_write_grant_over_the_skill_store_warns_at_start(
    scratch: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command could rewrite an installed skill, which every later run loads, with no warning."""
    data = scratch / "data"
    store = data / "agent6" / "skills"
    store.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    repo = scratch / "repo"
    repo.mkdir()
    err = _start_warnings(repo, "full", f'extra_write_paths = ["{data}"]\n')
    assert (
        f"[agent6] WARNING: {_WRITES} {store} (`sandbox.extra_write_paths` covers it): a command"
        " can rewrite a skill, and every later run loads it.\n" in err
    )


@pytest.mark.parametrize("isolation", [_FULL, "partial"])
def test_skills_folders_commands_cannot_write_raise_no_warning(
    scratch: pathlib.Path, isolation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The warning names only a folder commands write: these are read-only grants."""
    monkeypatch.setenv("XDG_DATA_HOME", str(scratch / "data"))
    folder = _demo_skill(scratch).parent
    repo = scratch / "repo"
    repo.mkdir()
    err = _start_warnings(repo, isolation, f'[skills]\nextra_dirs = ["{folder}"]\n')
    assert not re.search(r"commands can write (part of )?the (skills|machines) in", err)


def test_no_jail_has_no_skills_folder_warning(scratch: pathlib.Path) -> None:
    """`none` jails nothing: its own warning says commands reach everything."""
    repo = scratch / "repo"
    folder = repo / "myskills"
    folder.mkdir(parents=True)
    err = _start_warnings(repo, "none", f'[skills]\nextra_dirs = ["{folder}"]\n')
    assert "running UNSANDBOXED" in err
    assert _WRITES not in err


@pytest.mark.parametrize("isolation", [_FULL, "partial"])
def test_a_workspace_inside_a_skills_folder_warns_at_start(
    scratch: pathlib.Path, isolation: str
) -> None:
    """A command rewrote a skill beside its workspace silently, and later runs loaded it."""
    folder = _demo_skill(scratch).parent
    repo = folder / "demo" / "work"
    repo.mkdir()
    err = _start_warnings(repo, isolation, f'[skills]\nextra_dirs = ["{folder}"]\n')
    assert (
        f"[agent6] WARNING: {_WRITES_PART} {folder} (the workspace lies inside it): a command"
        " can rewrite a skill there, and every later run that lists"
        f" `{folder}` in `skills.extra_dirs` loads it.\n" in err
    )


@pytest.mark.needs_namespaces
def test_a_write_grant_on_one_installed_skill_warns_at_start(
    scratch: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command could rewrite the one installed skill granted for writes, with no warning."""
    data = scratch / "data"
    store = data / "agent6" / "skills"
    (store / "one").mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    repo = scratch / "repo"
    repo.mkdir()
    err = _start_warnings(repo, "full", f'extra_write_paths = ["{store / "one"}"]\n')
    assert (
        f"[agent6] WARNING: {_WRITES_PART} {store} (`sandbox.extra_write_paths` entry"
        f" {store / 'one'} lies inside it): a command can rewrite a skill there, and every"
        " later run loads it.\n" in err
    )


@pytest.mark.needs_namespaces
def test_a_write_grant_over_the_installed_machines_warns_at_start(
    scratch: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command could rewrite an installed machine, which a later `machine run` runs unasked."""
    data = scratch / "data"
    machines = data / "agent6" / "machines"
    machines.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    repo = scratch / "repo"
    repo.mkdir()
    # Machines do not depend on skills: the warning holds with skills off.
    toml = f'extra_write_paths = ["{machines}"]\n[skills]\nenabled = false\n'
    err = _start_warnings(repo, "full", toml)
    assert (
        f"[agent6] WARNING: commands can write the machines in {machines}"
        " (`sandbox.extra_write_paths` covers it): a command can rewrite an installed machine,"
        " and every later run of it runs what the command wrote.\n" in err
    )
