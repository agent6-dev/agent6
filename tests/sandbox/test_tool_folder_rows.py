# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The rows `agent6 check sandbox` gives a tool folder, against what a command in the jail sees.

The launcher binds no tool folder below a system root, and `full` replaces most of two of them:
/dev with its own nodes, /etc with the folders it binds.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import tempfile
from collections.abc import Iterator

import pytest

from agent6 import kinds
from agent6.app import sandbox_paths
from agent6.config import model as config_model
from agent6.sandbox import detect, jail
from agent6.tools import policy
from tests import jail_cases

_SHM = pathlib.Path("/dev/shm")
# What `full` mounts in place of the host's folder: these rows say nothing of the host's files.
_JAILS_OWN = {"full": (_SHM, pathlib.Path("/tmp")), "partial": ()}


@pytest.fixture
def shm() -> Iterator[pathlib.Path]:
    """Provide a folder of this test's own below the host's /dev/shm."""
    if not os.access(_SHM, os.W_OK):
        pytest.skip("needs a writable /dev/shm")
    with tempfile.TemporaryDirectory(prefix="agent6-tool-rows-", dir=_SHM) as made:
        yield pathlib.Path(made)


@dataclasses.dataclass(frozen=True, slots=True)
class _Seen:
    """What agent6 says of a file's folder, and what a command gets.

    Attributes:
        rows: The rows open to commands at the folder or above it, less the jail's own folders.
        opened: The command opened the file.
        own: The rows of the jail's own folders there.
    """

    rows: tuple[sandbox_paths.Row, ...]
    opened: bool
    own: tuple[sandbox_paths.Row, ...]


def _look(
    root: pathlib.Path,
    level: kinds.IsolationLevel,
    file: pathlib.Path,
    argv: tuple[str, ...],
    cfg: config_model.Config | None = None,
) -> _Seen:
    """Read the rows for a file's folder and run a command on the file in a jail of the level."""
    if level == "partial" and detect.probed_environment().landlock_abi < 1:
        pytest.skip("partial isolation requires Landlock")
    root.mkdir()
    cfg = cfg or config_model.Config()
    grants = policy.resolve_grants(cfg, root)
    ws = policy.workspace_for(cfg, root, grants=grants)
    abi = detect.probe_landlock_abi()
    above = [
        row
        for row in sandbox_paths.command_rows(cfg, ws, grants, level, None, abi)
        if row.mode != "--" and file.parent.is_relative_to(row.path)
    ]
    built = policy.jail_policy(root, cfg, level, argv, network="none", grants=grants)
    return _Seen(
        tuple(row for row in above if row.path not in _JAILS_OWN[level]),
        jail.run_in_jail(built).returncode == 0,
        tuple(row for row in above if row.path in _JAILS_OWN[level]),
    )


def _tool(folder: pathlib.Path) -> pathlib.Path:
    folder.mkdir(parents=True, exist_ok=True)
    tool = folder / "gate-tool"
    tool.write_text("#!/bin/sh\n", encoding="utf-8")
    tool.chmod(0o755)
    return tool


def _link(home: pathlib.Path, target: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make a HOME whose `.local/bin` links a tool to the target."""
    link = home / ".local" / "bin" / "gate-tool"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")


def _listed(
    level: kinds.IsolationLevel, *folders: pathlib.Path, **sandbox: object
) -> config_model.Config:
    """Return a config at the level whose `sandbox.tool_paths` are these folders."""
    listed = {"isolation": level, "tool_paths": [str(folder) for folder in folders], **sandbox}
    return config_model.Config.model_validate({"sandbox": listed})


@pytest.mark.parametrize("level", jail_cases.CONFINED)
@pytest.mark.parametrize(("below", "opened"), [("tmp", True), ("shm", False)])
def test_a_listed_tool_folder_has_a_row_only_where_a_command_opens_it(
    request: pytest.FixtureRequest,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
    below: str,
    opened: bool,
) -> None:
    """A tool folder below /dev/shm read `ro`, where the launcher binds none."""
    install = request.getfixturevalue("host_tmp_path" if below == "tmp" else "shm") / "opt"
    tool = _tool(install / "bin")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    seen = _look(tmp_path / "ws", level, tool, (str(tool),), _listed(level, tool.parent))
    assert (bool(seen.rows), seen.opened) == (opened, opened), seen.rows


@pytest.mark.parametrize("level", jail_cases.CONFINED)
@pytest.mark.parametrize(("below", "opened"), [("tmp", True), ("shm", False)])
def test_a_home_bin_folder_has_a_row_only_where_a_command_opens_it(
    request: pytest.FixtureRequest,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
    below: str,
    opened: bool,
) -> None:
    """A HOME below /dev/shm keeps its own `.local/bin` out of the jail."""
    home = request.getfixturevalue("host_tmp_path" if below == "tmp" else "shm") / "home"
    tool = _tool(home / ".local" / "bin")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    seen = _look(tmp_path / "ws", level, tool, (str(tool),))
    assert (bool(seen.rows), seen.opened) == (opened, opened), seen.rows


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_a_tool_folder_whose_install_root_holds_the_config_folder_has_no_row(
    tmp_path: pathlib.Path,
    shm: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
) -> None:
    """The config folder in the install root made a folder no command opens read `ro`."""
    tool = _tool(shm / "opt" / "bin")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(shm / "opt" / "xdg"))
    _link(tmp_path / "home", tool, monkeypatch)
    seen = _look(tmp_path / "ws", level, tool, (str(tool),))
    assert (seen.rows, seen.opened) == ((), False)


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_a_tool_directly_in_dev_shm_adds_nothing_to_the_jails_own_row(
    tmp_path: pathlib.Path,
    shm: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
) -> None:
    """The row of the jail's private /dev/shm named a tool of the host's.

    The link leads through one in HOME, which refuses the wider grant.
    """
    tool = _tool(shm).rename(_SHM / f"{shm.name}-tool")
    try:
        home = tmp_path / "home"
        home.mkdir()
        (home / "mem").symlink_to(_SHM)
        _link(home, home / "mem" / tool.name, monkeypatch)
        seen = _look(tmp_path / "ws", level, tool, (str(tool),))
    finally:
        tool.unlink()
    assert (seen.rows, seen.opened) == ((), False)
    assert [(row.tag, row.note) for row in seen.own] == (
        [("", "private shared memory, gone at teardown")] if level == "full" else []
    )


@pytest.mark.parametrize("level", jail_cases.CONFINED)
@pytest.mark.parametrize("file", ["/etc/passwd", "/etc/fonts/fonts.conf"])
def test_a_link_into_etc_has_a_row_only_where_a_command_opens_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
    file: str,
) -> None:
    """`full` binds two folders of /etc, and a link to any other file there read `ro`.

    The link leads through one in HOME, which refuses the wider grant.
    """
    target = pathlib.Path(file)
    if not os.access(target, os.R_OK):
        pytest.skip(f"no readable {file} on this host")
    home = tmp_path / "home"
    home.mkdir()
    (home / "conf").symlink_to(target.parent)
    _link(home, home / "conf" / target.name, monkeypatch)
    seen = _look(tmp_path / "ws", level, target, ("cat", file))
    opened = level == "partial" or target.parent.name == "fonts"
    assert (bool(seen.rows), seen.opened) == (opened, opened), seen.rows


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_a_listed_tool_folder_below_usr_has_a_true_row(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, level: kinds.IsolationLevel
) -> None:
    """Both levels show /usr, so the row of a tool folder there is true and names its key."""
    # /usr/bin where the host merges /bin into it, else /bin, which has a system row as well.
    shell = pathlib.Path("/bin/sh").resolve()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    cfg = _listed(level, shell.parent)
    seen = _look(tmp_path / "ws", level, shell, (str(shell), "-c", "true"), cfg)
    assert seen.opened
    (row,) = (row for row in seen.rows if row.path == shell.parent)
    assert (row.mode, row.tag.split(",")[-1]) == ("ro", "tool")
    assert "sandbox.tool_paths" in row.note


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_a_granted_tool_folder_below_dev_shm_keeps_its_row(
    tmp_path: pathlib.Path,
    shm: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
) -> None:
    """The launcher binds a read grant after its own /dev/shm, so commands open the folder."""
    tool = _tool(shm / "opt" / "bin")
    monkeypatch.setenv("HOME", str(shm / "opt" / "home"))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    cfg = _listed(level, tool.parent, extra_read_paths=[str(tool.parent)])
    seen = _look(tmp_path / "ws", level, tool, (str(tool),), cfg)
    assert seen.opened
    (row,) = seen.rows
    assert (row.mode, row.path, row.tag) == ("ro", tool.parent, "tool")
    assert row.note == "sandbox.tool_paths; sandbox.extra_read_paths"
