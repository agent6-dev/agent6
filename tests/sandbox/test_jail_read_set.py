# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What a jail reads is a list of paths in the config, never where a link leads: real jails.

Every file is made up and lies in a temporary folder that no jail shows by itself. Each command
runs through `agent6 exec --new`, as an operator types it, so nothing starts outside a jail.
"""

from __future__ import annotations

import functools
import json
import os
import pathlib
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Iterator
from typing import Any

import pytest

from agent6 import kinds, paths
from agent6.app.parallel import child_runtime
from agent6.config import layer
from agent6.config import model as config_model
from agent6.sandbox import detect
from agent6.tools import policy
from agent6.ui.cli import entry
from tests import jail_cases, launch_env
from tests.unit import test_children_background as background
from tests.unit import test_children_cli as children_cli

pytestmark = pytest.mark.parametrize("level", jail_cases.CONFINED)

_CLI = (sys.executable, "-c", "from agent6.ui.cli import entry; raise SystemExit(entry.cli_main())")
_SECRET = "made-up secret\n"
# What `cat` says of a file its jail does not show.
_NOT_READABLE = {"full": "No such file or directory", "partial": "Permission denied"}


@pytest.fixture
def disk(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[pathlib.Path]:
    """Provide a folder no level shows, with a made-up home that the commands' PATH names.

    The folder lies outside /tmp, which `partial` grants and `full` replaces.
    """
    if tmp_path.resolve().is_relative_to(policy.HOST_TMP):
        base = pathlib.Path("/var/tmp")
        if not os.access(base, os.W_OK):
            pytest.skip("needs a writable /var/tmp, or --basetemp outside /tmp")
        made = tempfile.TemporaryDirectory(prefix="agent6-read-set-", dir=base)
    else:
        made = None
    root = pathlib.Path(made.name).resolve() if made else tmp_path.resolve()
    (root / "home").mkdir()
    monkeypatch.setenv("HOME", str(root / "home"))
    for name in ("CONFIG", "STATE", "CACHE", "DATA"):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(root / "xdg" / name.lower()))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    try:
        yield root
    finally:
        if made:
            made.cleanup()


def _config(disk: pathlib.Path, level: kinds.IsolationLevel, **sandbox: object) -> pathlib.Path:
    """Write a config file that sets the level and the given `[sandbox]` keys."""
    if level == "partial" and detect.probed_environment().landlock_abi < 1:
        pytest.skip("partial isolation requires Landlock")
    lines = ["[sandbox]", f'isolation = "{level}"']
    lines += [f"{key} = {json.dumps(value, default=str)}" for key, value in sandbox.items()]
    file = disk / f"config-{len(list(disk.glob('config-*')))}.toml"
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return file


def _exec(cwd: pathlib.Path, config: pathlib.Path, *argv: str) -> subprocess.CompletedProcess[str]:
    """Run a command in a fresh jail of the workspace, as `agent6 exec --new` builds it."""
    return subprocess.run(
        [*_CLI, "--config", str(config), "exec", "--new", "--", *argv],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        cwd=cwd,
        check=False,
    )


def _secret(disk: pathlib.Path) -> pathlib.Path:
    """Make a folder of made-up credentials, and return it."""
    folder = disk / "vault" / ".creds"
    folder.mkdir(parents=True)
    (folder / "key").write_text(_SECRET, encoding="utf-8")
    return folder


def _program(file: pathlib.Path, text: str = "#!/bin/sh\necho ran\n") -> pathlib.Path:
    """Write an executable file, and return it."""
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")
    file.chmod(0o755)
    return file


def _workspaces(disk: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Make workspaces A and B and the home's `.local/bin`, and return the three."""
    made = disk / "a", disk / "b", disk / "home" / ".local" / "bin"
    for folder in made:
        folder.mkdir(parents=True)
    return made


def _unread(level: kinds.IsolationLevel, done: subprocess.CompletedProcess[str]) -> None:
    """Require that a `cat` of the secret failed because its jail does not show the file."""
    assert (done.returncode, done.stdout) == (1, ""), done.stderr
    assert _NOT_READABLE[level] in done.stderr


def test_a_granted_folder_that_a_command_made_a_link_refuses_the_next_start(
    level: kinds.IsolationLevel, disk: pathlib.Path
) -> None:
    """A command in workspace C made a granted folder a link, and B's jail read where it led."""
    c, b, creds = disk / "c", disk / "b", _secret(disk)
    (c / "shared").mkdir(parents=True)
    b.mkdir()
    config = _config(disk, level, extra_read_paths=[c / "shared"])
    swapped = _exec(c, config, "sh", "-c", f"rmdir shared && ln -s {creds} shared")
    assert swapped.returncode == 0, swapped.stderr
    read = _exec(b, config, "cat", str(c / "shared" / "key"))
    assert (read.returncode, read.stdout) == (2, ""), read.stderr
    assert read.stderr == (
        f"REFUSING: sandbox.extra_read_paths entry {c / 'shared'} goes through a link you can"
        f" change: {c / 'shared'} -> {creds}. A changed link would decide what commands reach."
        f" Set the entry to the path it leads to: {creds}.\n"
    )


@pytest.mark.parametrize("reader", ["a", "b"])
def test_a_tool_link_into_a_workspace_does_not_aim_the_next_jail(
    level: kinds.IsolationLevel, disk: pathlib.Path, reader: str
) -> None:
    """`~/.local/bin/x` led into workspace A, where a command made its target a link to a secret.

    The next jail, in A or in B, read the folder the link then ended in.
    """
    a, _b, bins = _workspaces(disk)
    creds = _secret(disk)
    (bins / "x").symlink_to(_program(a / "bin" / "x"))
    config = _config(disk, level)
    swapped = _exec(a, config, "ln", "-sf", str(creds / "key"), "bin/x")
    assert swapped.returncode == 0, swapped.stderr
    _unread(level, _exec(disk / reader, config, "cat", str(creds / "key")))


def test_a_tool_link_through_a_folder_outside_does_not_aim_the_next_jail(
    level: kinds.IsolationLevel, disk: pathlib.Path
) -> None:
    """The link led to a link in a third folder, and from there into the workspace."""
    a, b, bins = _workspaces(disk)
    creds = _secret(disk)
    (disk / "outside").mkdir()
    (disk / "outside" / "x").symlink_to(_program(a / "bin" / "x"))
    (bins / "x").symlink_to(disk / "outside" / "x")
    config = _config(disk, level)
    swapped = _exec(a, config, "ln", "-sf", str(creds / "key"), "bin/x")
    assert swapped.returncode == 0, swapped.stderr
    _unread(level, _exec(b, config, "cat", str(creds / "key")))


def test_a_tool_link_aimed_at_a_bin_folder_does_not_open_the_folder_above_it(
    level: kinds.IsolationLevel, disk: pathlib.Path
) -> None:
    """A link that named a program in `vault/bin` let every jail read all of `vault`."""
    a, b, bins = _workspaces(disk)
    vault = _secret(disk).parent
    target = _program(vault / "bin" / "prog")
    (vault / "deep").mkdir()
    (vault / "deep" / "key").write_text(_SECRET, encoding="utf-8")
    (bins / "x").symlink_to(_program(a / "bin" / "x"))
    config = _config(disk, level)
    swapped = _exec(a, config, "ln", "-sf", str(target), "bin/x")
    assert swapped.returncode == 0, swapped.stderr
    _unread(level, _exec(b, config, "cat", str(vault / "deep" / "key")))


@pytest.mark.parametrize("planted", ["the folder", "a link in the folder"])
def test_a_tool_folder_that_is_a_link_into_a_workspace_is_left_out(
    level: kinds.IsolationLevel, disk: pathlib.Path, planted: str
) -> None:
    """`~/.local/bin` was itself a link to `A/bin`, which a command in A could aim anywhere.

    The command made `A/bin` a link to the secret's folder, or dropped a link to the secret
    into it. The entry is left out, and each start says so.
    """
    a, b, bins = _workspaces(disk)
    creds = _secret(disk)
    bins.rmdir()
    (a / "bin").mkdir()
    bins.symlink_to(a / "bin", target_is_directory=True)
    config = _config(disk, level)
    # The command, the name in the tool folder that then leads to the secret, the folder's end.
    script, through, leads_to = {
        "the folder": (f"rmdir bin && ln -s {creds} bin", bins / "key", creds),
        "a link in the folder": (f"ln -s {creds / 'key'} bin/new", bins / "new", a / "bin"),
    }[planted]
    swapped = _exec(a, config, "sh", "-c", script)
    assert swapped.returncode == 0, swapped.stderr
    for file in (creds / "key", through):
        _unread(level, read := _exec(b, config, "cat", str(file)))
    assert (
        "[agent6] WARNING: sandbox.tool_paths default entry ~/.local/bin is not granted: it goes"
        f" through a link you can change: {bins} -> {a / 'bin'}. To run its programs in the"
        f" jail, put {leads_to} in its place in sandbox.tool_paths, and add it to PATH.\n"
    ) in read.stderr


def test_a_link_a_command_made_in_a_writable_tool_folder_does_not_aim_the_next_jail(
    level: kinds.IsolationLevel, disk: pathlib.Path
) -> None:
    """`~/.local/bin` was a write grant, and a command made the link to the secret itself."""
    a, b, bins = _workspaces(disk)
    creds = _secret(disk)
    config = _config(disk, level, extra_write_paths=[bins])
    made = _exec(a, config, "ln", "-s", str(creds / "key"), str(bins / "x"))
    assert made.returncode == 0, made.stderr
    _unread(level, _exec(b, config, "cat", str(creds / "key")))


def test_a_tool_link_through_tmp_does_not_aim_the_next_jail(
    level: kinds.IsolationLevel, disk: pathlib.Path, host_tmp_path: pathlib.Path
) -> None:
    """The link led through the host's `/tmp`, which every `partial` command writes."""
    a, b, bins = _workspaces(disk)
    creds = _secret(disk)
    (bins / "x").symlink_to(_program(host_tmp_path / "x"))
    swapped = _exec(
        a, _config(disk, "partial"), "ln", "-sf", str(creds / "key"), str(host_tmp_path / "x")
    )
    assert swapped.returncode == 0, swapped.stderr
    _unread(level, _exec(b, _config(disk, level), "cat", str(creds / "key")))


def test_a_tool_link_through_a_workspaces_home_does_not_aim_the_next_jail(
    level: kinds.IsolationLevel, disk: pathlib.Path
) -> None:
    """The link led into the persistent HOME of A's `partial` commands, and B's jail followed."""
    a, b, bins = _workspaces(disk)
    creds = _secret(disk)
    (bins / "x").symlink_to(paths.jail_cache_home(paths.checkout_root(a)) / "x")
    made = _exec(a, _config(disk, "partial"), "sh", "-c", f'ln -s {creds / "key"} "$HOME/x"')
    assert made.returncode == 0, made.stderr
    assert (bins / "x").resolve() == creds / "key", "the command wrote the home the link names"
    _unread(level, _exec(b, _config(disk, level), "cat", str(creds / "key")))


_PYTHON3 = pathlib.Path("/usr/bin/python3")


def _uv_python(home: pathlib.Path) -> pathlib.Path:
    """Lay out a Python where uv installs one: a stand-in that runs the system's interpreter."""
    if not _PYTHON3.exists():
        pytest.skip(f"needs {_PYTHON3}, which every jail shows")
    store = home / ".local" / "share" / "uv" / "python"
    return _program(
        store / "cpython-3.13-linux" / "bin" / "python3.13", f'#!/bin/sh\nexec {_PYTHON3} "$@"\n'
    )


@pytest.mark.parametrize("installer", ["uv", "pipx"])
def test_a_tool_that_an_installer_linked_runs_with_no_grant(
    level: kinds.IsolationLevel, disk: pathlib.Path, installer: str
) -> None:
    """A tool of uv or pipx runs in any workspace: the default list holds its folders.

    uv's tool runs on uv's Python, pipx's on the system's.
    """
    _a, b, bins = _workspaces(disk)
    share = disk / "home" / ".local" / "share"
    venv = share / "uv" / "tools" / "x" if installer == "uv" else share / "pipx" / "venvs" / "x"
    python = _uv_python(disk / "home")
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(python if installer == "uv" else _PYTHON3)
    tool = _program(venv / "bin" / "x", f"#!{venv / 'bin' / 'python'}\nprint('ran')\n")
    (bins / "x").symlink_to(tool)
    ran = _exec(b, _config(disk, level), "x")
    assert (ran.returncode, ran.stdout) == (0, "ran\n"), ran.stderr


def test_a_workspace_venv_on_uvs_python_runs_with_no_grant(
    level: kinds.IsolationLevel, disk: pathlib.Path
) -> None:
    """`.venv/bin/python` led into uv's Python store, which a jail showed only through a shim.

    With no link to that Python in `~/.local/bin`, the interpreter did not start.
    """
    _a, b, _bins = _workspaces(disk)
    (b / ".venv" / "bin").mkdir(parents=True)
    (b / ".venv" / "bin" / "python").symlink_to(_uv_python(disk / "home"))
    ran = _exec(b, _config(disk, level), ".venv/bin/python", "-c", "print(1)")
    assert (ran.returncode, ran.stdout) == (0, "1\n"), ran.stderr


def test_a_hand_made_link_runs_in_its_own_workspace_alone(
    level: kinds.IsolationLevel, disk: pathlib.Path
) -> None:
    """A link from `~/.local/bin` into workspace A ran in every jail, wherever A's commands led it.

    A's own jail shows the program. Another workspace's does not, its start says nothing of the
    link, and `check sandbox` lists it.
    """
    a, b, bins = _workspaces(disk)
    target = _program(a / "tools" / "mytool")
    (bins / "mytool").symlink_to(target)
    config = _config(disk, level)
    own = _exec(a, config, "mytool")
    assert (own.returncode, own.stdout) == (0, "ran\n"), own.stderr
    other = _exec(b, config, "mytool")
    assert (other.returncode, other.stdout) == (2, ""), other.stderr
    assert _NOT_READABLE[level] in other.stderr
    warnings = [line for line in other.stderr.splitlines() if "WARNING" in line]
    assert not [line for line in warnings if "mytool" in line]
    row = (
        f"    --  tool     {bins / 'mytool'}  (not readable in the jail: leads to {target};"
        " add its folder to sandbox.tool_paths)\n"
    )
    checks = {
        cwd: subprocess.run(
            [*_CLI, "--config", str(config), "check", "sandbox"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            cwd=cwd,
            check=False,
        ).stdout
        for cwd in (a, b)
    }
    assert row in checks[b], checks[b]
    assert str(bins / "mytool") not in checks[a], checks[a]


def _agent6_as_a_uv_tool(home: pathlib.Path, checkout: pathlib.Path) -> None:
    """Lay agent6 out as `uv tool install` does: uv's Python, the tool's venv, the link on PATH.

    The Python is a copy of the one that runs the tests, with no link to it in `~/.local/bin`.
    The venv finds agent6 and what it imports in the checkout, which has to be the workspace.
    """
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    base, packages = pathlib.Path(sys.base_prefix), pathlib.Path(sysconfig.get_paths()["purelib"])
    if not packages.is_relative_to(checkout) or not (base / "lib" / version / "os.py").exists():
        pytest.skip("needs the tests' environment inside the checkout, and a Python of one prefix")
    store = home / ".local" / "share" / "uv" / "python" / f"c{version}-linux"
    (store / "bin").mkdir(parents=True)
    shutil.copy2(base / "bin" / version, store / "bin" / version)
    unused = shutil.ignore_patterns(
        "__pycache__", "ensurepip", "idlelib", "site-packages", "test", "tkinter", "turtledemo"
    )
    shutil.copytree(base / "lib" / version, store / "lib" / version, ignore=unused, symlinks=True)
    venv = home / ".local" / "share" / "uv" / "tools" / "agent6"
    site = venv / "lib" / version / "site-packages"
    site.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(f"home = {store / 'bin'}\n", encoding="utf-8")
    (site / "agent6.pth").write_text(f"{checkout / 'src'}\n{packages}\n", encoding="utf-8")
    (venv / "bin").mkdir()
    (venv / "bin" / "python").symlink_to(store / "bin" / version)
    script = f"#!{venv / 'bin' / 'python'}\nimport sys\n\nfrom agent6.ui.cli import entry\n\n"
    tool = _program(venv / "bin" / "agent6", script + "sys.exit(entry.cli_main())\n")
    (home / ".local" / "bin").mkdir(parents=True)
    (home / ".local" / "bin" / "agent6").symlink_to(tool)


def test_agent6_installed_as_a_uv_tool_starts_itself_in_its_jail(
    level: kinds.IsolationLevel, disk: pathlib.Path
) -> None:
    """`agent6 exec --new agent6 --version` failed: the jail did not show the tool's Python.

    uv links a tool's `bin/python` into its Python store, which a jail showed only where
    `~/.local/bin` held a link to that Python.
    """
    checkout = pathlib.Path(__file__).resolve().parents[2]
    _agent6_as_a_uv_tool(disk / "home", checkout)
    version = subprocess.run([*_CLI, "--version"], capture_output=True, text=True, check=True)
    ran = _exec(checkout, _config(disk, level), "agent6", "--version")
    assert (ran.returncode, ran.stdout) == (0, version.stdout), ran.stderr
    assert version.stdout.strip()


def test_a_child_does_not_read_what_its_parent_aimed_a_tool_link_at(
    level: kinds.IsolationLevel,
    disk: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One run was enough: the parent repointed a tool link's target, and its child read the secret.

    `~/.local/bin/x` leads into the parent's workspace. The child works in a clone of its own.
    """
    _a, _b, bins = _workspaces(disk)
    creds = _secret(disk)
    repo = disk / "repo"
    background._init_repo(repo)
    (bins / "x").symlink_to(_program(repo / "bin" / "x"))
    monkeypatch.chdir(repo)
    monkeypatch.setattr(
        child_runtime,
        "run_child_to_completion",
        functools.partial(child_runtime.run_child_to_completion, poll_interval_s=0.01),
    )

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        turn = children_cli._turn(body)
        if "PARENT:" in children_cli._first_task(body):
            return [
                ("run_command", {"argv": ["ln", "-sf", str(creds / "key"), "bin/x"]}),
                ("parallel", {"task": "CHILD: read the key"}),
                ("read_background", {"id": "parent-AAAAAA-p1-l1", "wait_s": 120}),
                [("update_task", {"id": "0002", "status": "passed"}), launch_env.FINISH],
            ][min(turn, 3)]
        if turn == 0:
            return ("run_command", {"argv": ["cat", str(creds / "key")]})
        return launch_env.FINISH

    with launch_env.scripted_provider(reply_for=reply) as (url, _calls):
        cfg = config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "openai", "base_url": url}},
                "models": {"default": {"model": "p/m"}},
                "git": {"worktree": {"base_dir": str(disk / "clones")}},
                "sandbox": {"isolation": level, "run_commands": "allow"},
                "harness": {"parallel": {"tool": True}, "verify": {"command": []}},
                "review": {"when": "never"},
            }
        )
        config = disk / "run.toml"
        config.write_text(layer.materialize(cfg, explicit_leaves=frozenset()), encoding="utf-8")
        options = ["--config", str(config), "run", "--auto-approve"]
        code = entry.cli_main([*options, "--session-id", "parent-AAAAAA", "PARENT: split"])
    said = capsys.readouterr()
    assert code == 0, said.out + said.err
    assert (repo / "bin" / "x").resolve() == creds / "key", "the parent's command aimed the link"
    child = paths.state_dir(repo) / "sessions" / "runs" / "parent-AAAAAA-p1-l1"
    rows = [json.loads(line) for line in (child / "logs.jsonl").read_text().splitlines()]
    (ran,) = (row for row in rows if row["type"] == "tool.result" and row["name"] == "run_command")
    assert _SECRET not in ran["stdout_tail"]
    assert _NOT_READABLE[level] in json.dumps(ran)
