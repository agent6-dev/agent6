# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What agent6 says of a tool on PATH, against a command that runs it in the jail.

`agent6 check verify` looked at the tool's folder alone. A link there can lead to a file, or
through another link, that the jail does not show. A start says nothing of such a link.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import tempfile
from collections.abc import Iterator

import pytest

from agent6 import kinds
from agent6.app import confine, sandbox_paths
from agent6.app import reporter as app_reporter
from agent6.config import model as config_model
from agent6.config import sandbox_config
from agent6.sandbox import detect, jail
from agent6.tools import policy
from agent6.ui.cli import check_cmds
from tests import jail_cases, link_env

pytestmark = pytest.mark.parametrize("level", jail_cases.CONFINED)

_SHM = pathlib.Path("/dev/shm")


@pytest.fixture
def disk(tmp_path: pathlib.Path) -> Iterator[pathlib.Path]:
    """Provide a folder no level shows: outside /dev/shm, and /tmp, which `partial` grants."""
    if not tmp_path.resolve().is_relative_to(policy.HOST_TMP):
        yield tmp_path.resolve()
        return
    base = pathlib.Path("/var/tmp")
    if not os.access(base, os.W_OK):
        pytest.skip("needs a writable /var/tmp, or --basetemp outside /tmp")
    with tempfile.TemporaryDirectory(prefix="agent6-lookup-", dir=base) as made:
        yield pathlib.Path(made).resolve()


@pytest.fixture
def shm() -> Iterator[pathlib.Path]:
    """Provide a folder of this test's own below the host's /dev/shm."""
    if not os.access(_SHM, os.W_OK):
        pytest.skip("needs a writable /dev/shm")
    with tempfile.TemporaryDirectory(prefix="agent6-lookup-", dir=_SHM) as made:
        yield pathlib.Path(made)


@pytest.fixture
def bins(disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Enter a checkout under a HOME whose `.local/bin` is on PATH, and return that folder."""
    home = disk / "home"
    folder = home / ".local" / "bin"
    folder.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    for name in ("CONFIG", "STATE", "CACHE", "DATA"):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(disk / "xdg" / name.lower()))
    monkeypatch.setenv("PATH", f"{folder}:/usr/bin:/bin")
    (disk / "checkout").mkdir()
    monkeypatch.chdir(disk / "checkout")
    return folder


def _tool(folder: pathlib.Path, says: str = "ran") -> pathlib.Path:
    folder.mkdir(parents=True, exist_ok=True)
    tool = folder / "gate-tool"
    tool.write_text(f"#!/bin/sh\necho {says}\n", encoding="utf-8")
    tool.chmod(0o755)
    return tool


@dataclasses.dataclass(frozen=True, slots=True)
class _Told:
    """What agent6 and the jail say of one gate.

    Attributes:
        status: The status of `check verify`.
        detail: Its text.
        warnings: The warnings of a start about programs on PATH.
        stdout: What the command printed; None when it did not start.
    """

    status: str
    detail: str
    warnings: list[str]
    stdout: str | None


def _ask(
    level: kinds.IsolationLevel,
    word: str = "gate-tool",
    *reads: pathlib.Path,
    tools: tuple[pathlib.Path, ...] = (),
) -> _Told:
    """Ask the check, a start and a command in a jail of the level about one gate.

    Args:
        level: The isolation level.
        word: The gate's first word.
        *reads: The read grants.
        tools: The folders added to the default `sandbox.tool_paths`.

    Returns:
        What agent6 and the jail said.
    """
    env = detect.probed_environment()
    if level == "partial" and env.landlock_abi < 1:
        pytest.skip("partial isolation requires Landlock")
    root = pathlib.Path.cwd()
    sandbox = {
        "isolation": level,
        "extra_read_paths": [str(path) for path in reads],
        "tool_paths": [*sandbox_config.DEFAULT_TOOL_PATHS, *map(str, tools)],
    }
    cfg = config_model.Config.model_validate({"sandbox": sandbox}).with_verify_command((word,))
    (row,) = check_cmds._doctor_check_verify(cfg)
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    confine.warn_sandbox_gaps(level, env, cfg, root=root, reporter=reporter)
    grants = policy.resolve_grants(cfg, root)
    search = sandbox_paths.command_search_path(cfg, root, grants, level)
    built = policy.jail_policy(
        root, cfg, level, (word,), network="none", search_path=search, grants=grants
    )
    result = jail.run_in_jail(built)
    return _Told(
        row.status,
        row.detail,
        [line.removeprefix("[agent6] WARNING: ") for line in said if "gate-tool" in line],
        None if result.exec_failed else result.stdout,
    )


def _grantable(link: pathlib.Path, target: pathlib.Path) -> _Told:
    """Return what agent6 says of a link to a target whose folder a tool path shows."""
    return _Told(
        "FAIL",
        f"{link} leads to {target}, which commands cannot see;"
        f" sandbox.tool_paths adds {target.parent}",
        [],
        None,
    )


def _movable(link: pathlib.Path, target: pathlib.Path) -> _Told:
    """Return what agent6 says of a link to a target whose folder it never says to grant."""
    return _Told(
        "FAIL",
        f"{link} leads to {target}, which commands cannot see;"
        " move the target into its own subdirectory",
        [],
        None,
    )


def test_a_link_out_of_the_jail_fails_the_check(
    level: kinds.IsolationLevel, bins: pathlib.Path, disk: pathlib.Path
) -> None:
    """The check passed, with `resolves to`."""
    target = _tool(disk / "opt" / "bin")
    link = bins / "gate-tool"
    link.symlink_to(target)
    assert _ask(level) == _grantable(link, target)
    # The advice works.
    assert _ask(level, tools=(target.parent,)) == _Told("PASS", f"resolves to {link}", [], "ran\n")


@pytest.mark.parametrize("where", ["home", "xdg/config/agent6", "xdg/state/agent6/repo"])
def test_a_link_into_home_or_a_private_folder_says_to_move_the_target(
    level: kinds.IsolationLevel, bins: pathlib.Path, disk: pathlib.Path, where: str
) -> None:
    """The check passed. No text may tell the operator to open $HOME or a private folder."""
    target = _tool(disk / where)
    link = bins / "gate-tool"
    link.symlink_to(target)
    assert _ask(level) == _movable(link, target)


@pytest.mark.parametrize("folder", ["", "links"])
def test_a_chain_runs_where_the_level_shows_what_it_needs(
    level: kinds.IsolationLevel, bins: pathlib.Path, disk: pathlib.Path, folder: str
) -> None:
    """`full` needs each link of a chain. `partial` follows one it cannot read to a file it can.

    The last file's folder is a tool folder, and the check passed on that alone.
    """
    target = _tool(disk / "opt" / "tools" / "bin")
    shown = (target.parent,)
    middle = disk / "links" / "gate-tool"
    middle.parent.mkdir()
    link = bins / "gate-tool"
    if folder:
        # The second link is a folder on the way, and lies in $HOME.
        middle = bins.parents[1] / folder
        middle.symlink_to(target.parent)
        link.symlink_to(middle / target.name)
    else:
        middle.symlink_to(target)
        link.symlink_to(middle)
    if level == "partial":
        assert _ask(level, tools=shown) == _Told("PASS", f"resolves to {link}", [], "ran\n")
        return
    assert _ask(level, tools=shown) == (_movable if folder else _grantable)(link, middle)
    if not folder:
        assert _ask(level, tools=(*shown, middle.parent)).stdout == "ran\n"


def test_a_second_copy_later_on_path_passes_and_is_named(
    level: kinds.IsolationLevel,
    bins: pathlib.Path,
    disk: pathlib.Path,
    shm: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A command goes on to the next folder, and the check named the copy it cannot start."""
    hidden = _tool(shm / "bin", "hidden")
    link = bins / "gate-tool"
    link.symlink_to(hidden)
    second = _tool(disk / "second", "second")
    monkeypatch.setenv("PATH", f"{bins}:{second.parent}:/usr/bin:/bin")
    assert _ask(level, "gate-tool", second.parent) == _Told(
        "PASS", f"resolves to {second}", [], "second\n"
    )


def test_a_path_folder_is_searched_where_the_level_shows_each_link_to_it(
    level: kinds.IsolationLevel,
    bins: pathlib.Path,
    disk: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`full` kept a folder on the commands' PATH that a link it does not show leads to."""
    tool = _tool(disk / "opt" / "bin")
    middle = disk / "links" / "bin"
    middle.parent.mkdir()
    middle.symlink_to(tool.parent)
    folder = pathlib.Path.cwd() / "tools"
    folder.symlink_to(middle)
    monkeypatch.setenv("PATH", f"{folder}:/usr/bin:/bin")
    by_name = _ask(level, "gate-tool", tool.parent)
    by_path = _ask(level, str(folder / tool.name), tool.parent)
    if level == "partial":
        ran = _Told("PASS", f"resolves to {folder / tool.name}", [], "ran\n")
        assert (by_name, by_path) == (ran, ran)
        return
    assert by_name == _Told("FAIL", "not found on the command PATH: 'gate-tool'", [], None)
    assert by_path == dataclasses.replace(_grantable(folder / tool.name, middle), warnings=[])


@pytest.mark.parametrize("linked", [False, True])
def test_a_link_into_a_read_grant_runs(
    level: kinds.IsolationLevel,
    bins: pathlib.Path,
    shm: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    linked: bool,
) -> None:
    """A linked grant has its configured name in a `full` jail, and that name is no link there."""
    real = _tool(shm / "tool-1.2" / "bin").parents[1]
    grant = real
    if linked:
        grant = shm / "tool"
        grant.symlink_to(real, target_is_directory=True)
        link_env.system_links(monkeypatch, grant)
    link = bins / "gate-tool"
    link.symlink_to(grant / "bin" / "gate-tool")
    assert _ask(level, "gate-tool", grant) == _Told("PASS", f"resolves to {link}", [], "ran\n")


def test_a_link_inside_a_linked_grant_to_its_real_name_runs_where_that_name_shows(
    level: kinds.IsolationLevel,
    bins: pathlib.Path,
    shm: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`full` binds a linked grant at its configured name alone, and the check read the host's."""
    target = _tool(shm / "tool-1.2" / "libexec")
    grant = shm / "tool"
    grant.symlink_to(shm / "tool-1.2", target_is_directory=True)
    link_env.system_links(monkeypatch, grant)
    link = bins / "gate-tool"
    link.symlink_to(grant / "gate-tool")
    (shm / "tool-1.2" / "gate-tool").symlink_to(target)
    expected = _Told("PASS", f"resolves to {link}", [], "ran\n")
    assert _ask(level, "gate-tool", grant) == (
        expected if level == "partial" else _grantable(link, target)
    )


def test_a_tool_in_a_listed_folder_passes_with_the_same_words(
    level: kinds.IsolationLevel, bins: pathlib.Path, disk: pathlib.Path
) -> None:
    """An installer's layout: the shim leads into a versioned folder through a link beside it.

    The link beside it lies in the listed folder, where the jail resolves it.
    """
    root = disk / "data" / "versions"
    _tool(root / "tool-1.2.3" / "bin")
    (root / "tool-1.2").symlink_to("tool-1.2.3", target_is_directory=True)
    link = bins / "gate-tool"
    link.symlink_to(os.path.relpath(root / "tool-1.2" / "bin" / "gate-tool", bins))
    assert _ask(level, tools=(root,)) == _Told("PASS", f"resolves to {link}", [], "ran\n")


@pytest.mark.parametrize("word", ["./gate-tool", "bin/gate-tool"])
def test_a_word_with_a_slash_is_followed_from_the_checkout(
    level: kinds.IsolationLevel, bins: pathlib.Path, shm: pathlib.Path, word: str
) -> None:
    """A gate named by its path is not looked up on PATH, where another copy runs."""
    _tool(bins, "on PATH")
    target = _tool(shm / "bin")
    link = pathlib.Path.cwd() / word
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(target)
    told = _ask(level, word)
    assert told == dataclasses.replace(_grantable(link, target), warnings=[])
    link.unlink()
    _tool(link.parent)
    assert _ask(level, word) == _Told("PASS", f"resolves to {word}", [], "ran\n")


def test_a_path_the_jail_does_not_show_is_not_found(
    level: kinds.IsolationLevel, bins: pathlib.Path, disk: pathlib.Path
) -> None:
    """The check resolved a gate's absolute path on the host, where no command looks."""
    hidden = _tool(disk / "elsewhere")
    assert _ask(level, str(hidden)) == _Told(
        "FAIL", f"not found on the command PATH: {str(hidden)!r}", [], None
    )
