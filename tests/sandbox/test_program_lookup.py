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
from collections.abc import Collection, Iterator

import pytest

from agent6 import kinds
from agent6.app import confine, sandbox_paths
from agent6.app import reporter as app_reporter
from agent6.config import model as config_model
from agent6.config import sandbox_config
from agent6.sandbox import detect, jail, tool_paths
from agent6.tools import policy
from agent6.ui.cli import check_cmds
from tests import jail_cases, link_env

pytestmark = pytest.mark.parametrize("level", jail_cases.CONFINED)

_SHM = pathlib.Path("/dev/shm")
_READ = "sandbox.extra_read_paths"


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


def _config(
    level: kinds.IsolationLevel,
    word: str = "gate-tool",
    *,
    reads: Collection[pathlib.Path] = (),
    tools: Collection[str | pathlib.Path] = sandbox_config.DEFAULT_TOOL_PATHS,
    hide: Collection[pathlib.Path] = (),
) -> config_model.Config:
    """Return a config of the level with a one-word gate and these paths granted or hidden."""
    sandbox = {
        "isolation": level,
        "extra_read_paths": [str(path) for path in reads],
        "tool_paths": [str(path) for path in tools],
        "hide_paths": [str(path) for path in hide],
    }
    return config_model.Config.model_validate({"sandbox": sandbox}).with_verify_command((word,))


def _warnings(level: kinds.IsolationLevel, cfg: config_model.Config, naming: str) -> list[str]:
    """Return the warnings of a start in this checkout that hold a text."""
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    env, root = detect.probed_environment(), pathlib.Path.cwd()
    confine.warn_sandbox_gaps(level, env, cfg, root=root, reporter=reporter)
    return [line.removeprefix("[agent6] WARNING: ") for line in said if naming in line]


def _run(
    level: kinds.IsolationLevel, cfg: config_model.Config, word: str = "gate-tool"
) -> str | None:
    """Return what a program prints in a jail of the level; None when it does not start."""
    root = pathlib.Path.cwd()
    grants = policy.resolve_grants(cfg, root)
    search = sandbox_paths.command_search_path(cfg, root, grants, level)
    built = policy.jail_policy(
        root, cfg, level, (word,), network="none", search_path=search, grants=grants
    )
    result = jail.run_in_jail(built)
    return None if result.exec_failed else result.stdout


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
    cfg = _config(
        level, word, reads=reads, tools=[*sandbox_config.DEFAULT_TOOL_PATHS, *map(str, tools)]
    )
    (row,) = check_cmds._doctor_check_verify(cfg)
    return _Told(row.status, row.detail, _warnings(level, cfg, "gate-tool"), _run(level, cfg, word))


def _grantable(link: pathlib.Path, target: pathlib.Path, key: str = "sandbox.tool_paths") -> _Told:
    """Return what agent6 says of a link to a target whose folder a key shows."""
    return _Told(
        "FAIL",
        f"{link} leads to {target}, which commands cannot see; {key} adds {target.parent}",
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


def test_the_key_that_the_check_names_for_a_program_in_dev_shm_works(
    level: kinds.IsolationLevel, bins: pathlib.Path, shm: pathlib.Path
) -> None:
    """The check named `sandbox.tool_paths`, and failed with the same words once it was set."""
    target = _tool(shm / "bin")
    link = bins / "gate-tool"
    link.symlink_to(target)
    assert _ask(level) == _grantable(link, target, _READ)
    granted = _ask(level, "gate-tool", target.parent)
    assert granted == _Told("PASS", f"resolves to {link}", [], "ran\n")


def test_a_link_to_a_snap_program_has_the_reason_in_place_of_a_key(
    level: kinds.IsolationLevel,
    bins: pathlib.Path,
    disk: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check said to add `/snap/bin`, and no snap program starts with it added."""
    target = _tool(disk / "snap" / "bin")
    monkeypatch.setattr(tool_paths, "SNAP_BINS", (target.parent,))
    link = bins / "gate-tool"
    link.symlink_to(target)
    assert _ask(level) == _Told(
        "FAIL",
        f"{link} leads to {target}, which commands cannot see;"
        " snap programs do not start in a jail",
        [],
        None,
    )


@pytest.mark.parametrize("entry", ["hidden", "hidden/bin", "hidden/bin/gate-tool", ""])
def test_a_link_to_a_program_that_the_jail_hides_gets_no_advice(
    level: kinds.IsolationLevel, bins: pathlib.Path, disk: pathlib.Path, entry: str
) -> None:
    """The check and the link's row said to add its folder, which shows none of the program.

    With another path hidden, the advice stays: a tool folder shows the program.
    """
    target = _tool(disk / "hidden" / "bin")
    link = bins / "gate-tool"
    link.symlink_to(target)
    (disk / "other").mkdir()
    cfg = _config(level, hide=[disk / (entry or "other")])
    (verify,) = check_cmds._doctor_check_verify(cfg)
    lookup = sandbox_paths.program_lookup(cfg, pathlib.Path.cwd(), selected=level)
    rows = sandbox_paths._hidden_tool_rows(lookup.hidden_tools())
    remedy = "" if entry else f"; sandbox.tool_paths adds {target.parent}"
    assert (verify.status, verify.detail) == (
        "FAIL",
        f"{link} leads to {target}, which commands cannot see{remedy}",
    )
    note = "" if entry else "; add its folder to sandbox.tool_paths"
    assert [row for row in rows if row.path == link] == [
        sandbox_paths.Row("--", link, f"not readable in the jail: leads to {target}{note}", "tool")
    ]
    assert _run(level, cfg) is None


@pytest.mark.parametrize("index", [0, 1])
def test_a_link_to_the_link_of_a_snap_program_does_not_pass(
    level: kinds.IsolationLevel,
    bins: pathlib.Path,
    disk: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    index: int,
) -> None:
    """`partial` passed it for its last file: each snap program is a link to `/usr/bin/snap`.

    No jail runs here: the stand-in's program is no snap, and would start.
    """
    folders = [disk / "snap" / "bin", disk / "snapd" / "snap" / "bin"]
    monkeypatch.setattr(tool_paths, "SNAP_BINS", tuple(folders))
    snap = folders[index]
    snap.mkdir(parents=True)
    (snap / "gate-tool").symlink_to("/usr/bin/true")
    link = bins / "gate-tool"
    link.symlink_to(snap / "gate-tool")
    (row,) = check_cmds._doctor_check_verify(_config(level))
    assert (row.status, row.detail) == (
        "FAIL",
        f"{link} leads to {snap / 'gate-tool'}, which commands cannot see;"
        " snap programs do not start in a jail",
    )
    lookup = sandbox_paths.program_lookup(_config(level), pathlib.Path.cwd(), selected=level)
    assert lookup.find(str(snap / "gate-tool")) is None
    # Where commands see the folder, the last file decides, as for any other link.
    (row,) = check_cmds._doctor_check_verify(_config(level, reads=[snap]))
    assert (row.status, row.detail) == ("PASS", f"resolves to {link}")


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
        expected if level == "partial" else _grantable(link, target, _READ)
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
    assert told == _grantable(link, target, _READ)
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


@dataclasses.dataclass(frozen=True, slots=True)
class _Folder:
    """What agent6 and the jail say of a PATH folder that holds the gate.

    Attributes:
        mode: The mode of its row under PATH.
        searched: The commands' PATH names it, as the operator's PATH spells it.
        warnings: The warnings of a start that name it.
        stdout: What the gate printed when a command started it by name; None when none did.
    """

    mode: str
    searched: bool
    warnings: list[str]
    stdout: str | None


_SHOWN = _Folder("ro", searched=True, warnings=[], stdout="ran\n")


def _unshown(folder: pathlib.Path) -> _Folder:
    """Return what is said of a folder that the level does not show."""
    warning = (
        f"Commands cannot run programs from {folder} on PATH; add the folder of their"
        " installation to sandbox.tool_paths."
    )
    return _Folder("--", searched=False, warnings=[warning], stdout=None)


def _look(
    level: kinds.IsolationLevel,
    folder: pathlib.Path,
    cfg: config_model.Config,
    monkeypatch: pytest.MonkeyPatch,
) -> _Folder:
    """Put a folder first on PATH, and ask agent6 and a jail of the level about it."""
    monkeypatch.setenv("PATH", f"{folder}:/usr/bin:/bin")
    lookup = sandbox_paths.program_lookup(cfg, pathlib.Path.cwd(), selected=level)
    (row,) = (row for row in lookup.folders if row.path == folder)
    return _Folder(
        row.mode,
        str(folder) in lookup.search_path.split(":"),
        _warnings(level, cfg, str(folder)),
        _run(level, cfg),
    )


def _rows(
    level: kinds.IsolationLevel, cfg: config_model.Config, *paths: pathlib.Path
) -> list[sandbox_paths.Row]:
    """Return the rows of `check sandbox` for these paths among the commands' grants."""
    root = pathlib.Path.cwd()
    grants = policy.resolve_grants(cfg, root)
    ws = policy.workspace_for(cfg, root, grants=grants)
    rows = sandbox_paths.command_rows(cfg, ws, grants, level, None, detect.probe_landlock_abi())
    return [row for row in rows if row.path in paths]


@pytest.mark.parametrize("linked", [True, False])
def test_a_home_spelled_through_a_system_link_keeps_its_tool_folder_on_path(
    level: kinds.IsolationLevel,
    bins: pathlib.Path,
    disk: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    linked: bool,
) -> None:
    """Both levels showed `~/.local/bin`, and cut it from the PATH where a link led to HOME."""
    _tool(bins)
    home = bins.parents[1]
    if linked:
        home = disk / "srv" / "you"
        home.parent.mkdir()
        home.symlink_to(bins.parents[1], target_is_directory=True)
        link_env.system_links(monkeypatch, home)
        monkeypatch.setenv("HOME", str(home))
    assert _look(level, home / ".local" / "bin", _config(level), monkeypatch) == _SHOWN


@pytest.mark.usefixtures("bins")
def test_a_read_grant_spelled_through_a_system_link_stays_on_path(
    level: kinds.IsolationLevel, disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`partial` has a rule at the folder a grant leads to, and the check asked for its name."""
    _tool(disk / "opt" / "tool-1.2" / "bin")
    link = disk / "opt" / "tool"
    link.symlink_to("tool-1.2", target_is_directory=True)
    link_env.system_links(monkeypatch, link)
    folder = link / "bin"
    cfg = _config(level, reads=[folder], tools=[])
    assert _look(level, folder, cfg, monkeypatch) == _SHOWN


@pytest.mark.usefixtures("bins")
@pytest.mark.parametrize("key", ["reads", "tools"])
def test_the_users_own_link_to_a_granted_folder_stays_on_path_at_partial(
    level: kinds.IsolationLevel,
    disk: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
) -> None:
    """A command at `partial` follows a link it cannot read. `full` does not show the link."""
    granted = _tool(disk / "opt" / "bin").parent
    folder = disk / "mine"
    folder.symlink_to(granted, target_is_directory=True)
    cfg = _config(level, reads=[granted]) if key == "reads" else _config(level, tools=[granted])
    expected = _SHOWN if level == "partial" else _unshown(folder)
    assert _look(level, folder, cfg, monkeypatch) == expected


@dataclasses.dataclass(frozen=True, slots=True)
class _Nested:
    """A folder whose system link leads out of it, to the folder that holds the gate.

    Attributes:
        outer: The folder that holds the link.
        link: The link.
        folder: The gate's folder, spelled through the link.
        real: The folder the link leads to.
    """

    outer: pathlib.Path
    link: pathlib.Path
    folder: pathlib.Path
    real: pathlib.Path

    def kept_out(self, key: str, entry: pathlib.Path) -> str:
        """Return the refusal of a start at `full` that grants the outer folder and the entry."""
        return (
            f"{key} entry {entry} goes through a link inside the granted folder {self.outer}:"
            f" {self.link} -> {self.real}. A jail shows the link, and no mount goes through one."
            f" Add the path it leads to: {entry.resolve()}."
        )


@pytest.fixture
def nested(bins: pathlib.Path, disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> _Nested:
    """Make `a/link -> b` with the gate in `b/bin`."""
    outer, real = disk / "a", disk / "b"
    outer.mkdir()
    _tool(real / "bin")
    link = outer / "link"
    link.symlink_to(real, target_is_directory=True)
    link_env.system_links(monkeypatch, link)
    return _Nested(outer, link, link / "bin", real)


@pytest.mark.parametrize(
    "entries", [("outer", "folder"), ("folder", "outer"), ("outer", "link"), ("link", "outer")]
)
def test_a_grant_through_a_link_inside_another_is_not_shown_at_full(
    level: kinds.IsolationLevel,
    nested: _Nested,
    monkeypatch: pytest.MonkeyPatch,
    entries: tuple[str, str],
) -> None:
    """`full` shows the outer folder with its link, and no mount goes through one.

    The folder read `ro` and stayed on the PATH, `check verify` passed its program, and the start
    ran with the grant missing.
    """
    reads = [getattr(nested, name) for name in entries]
    cfg = _config(level, reads=reads)
    told = _look(level, nested.folder, cfg, monkeypatch)
    refusal = confine.config_refusal(cfg, level, pathlib.Path.cwd())
    by_path = _ask(level, str(nested.folder / "gate-tool"), *reads)
    if level == "partial":
        assert (told, refusal) == (_SHOWN, None)
        assert (by_path.status, by_path.stdout) == ("PASS", "ran\n")
        return
    assert (told.mode, told.searched, told.stdout) == ("--", False, None)
    (entry,) = (path for path in reads if path != nested.outer)
    assert refusal == nested.kept_out(_READ, entry)
    gate, target = nested.folder / "gate-tool", nested.real / "bin" / "gate-tool"
    assert by_path == _grantable(gate, target)


@pytest.mark.parametrize("entries", [("outer", "folder", "real"), ("folder",)])
def test_a_grant_through_a_link_is_shown_by_its_own_mount_or_its_targets(
    level: kinds.IsolationLevel,
    nested: _Nested,
    monkeypatch: pytest.MonkeyPatch,
    entries: tuple[str, ...],
) -> None:
    """The jail's copy of the link leads to a granted folder, or no other grant holds the link."""
    reads = [getattr(nested, name) for name in entries]
    assert _look(level, nested.folder, _config(level, reads=reads), monkeypatch) == _SHOWN


@pytest.mark.usefixtures("bins")
def test_a_grant_through_a_link_that_stays_in_the_outer_grant_is_shown(
    level: kinds.IsolationLevel, disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`a/cur -> a/v2`: the outer folder shows where the link leads."""
    outer = disk / "a"
    _tool(outer / "v2" / "bin")
    (outer / "cur").symlink_to("v2", target_is_directory=True)
    link_env.system_links(monkeypatch, outer / "cur")
    folder = outer / "cur" / "bin"
    cfg = _config(level, reads=[outer, folder])
    assert _look(level, folder, cfg, monkeypatch) == _SHOWN


@pytest.mark.usefixtures("bins")
def test_a_link_inside_a_grant_that_is_itself_a_link_leads_on_by_the_jails_names(
    level: kinds.IsolationLevel, disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`tool -> tool-1.2` and `cur -> v2`: `full` shows `tool/v2`, and nothing at `tool-1.2`."""
    _tool(disk / "opt" / "tool-1.2" / "v2" / "bin")
    outer = disk / "opt" / "tool"
    outer.symlink_to("tool-1.2", target_is_directory=True)
    (disk / "opt" / "tool-1.2" / "cur").symlink_to("v2", target_is_directory=True)
    link_env.system_links(monkeypatch, outer, disk / "opt" / "tool-1.2" / "cur")
    folder = outer / "cur" / "bin"
    cfg = _config(level, reads=[outer, folder])
    assert _look(level, folder, cfg, monkeypatch) == _SHOWN
    assert confine.config_refusal(cfg, level, pathlib.Path.cwd()) is None
    (row,) = _rows(level, cfg, folder if level == "full" else folder.resolve())
    assert row.mode == "ro"


@pytest.mark.usefixtures("bins")
def test_a_link_met_inside_another_links_target_is_no_name_on_the_way(
    level: kinds.IsolationLevel, disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The launcher walks the entry's own names, and none of them lies in the other grant.

    `link -> t` and `t/m -> b`: the entry `link/m/bin` has its mount beside that of `t`.
    """
    _tool(disk / "b" / "bin")
    (disk / "t").mkdir()
    (disk / "t" / "m").symlink_to(disk / "b", target_is_directory=True)
    (disk / "links").mkdir()
    link = disk / "links" / "link"
    link.symlink_to(disk / "t", target_is_directory=True)
    link_env.system_links(monkeypatch, link, disk / "t" / "m")
    folder = link / "m" / "bin"
    cfg = _config(level, reads=[folder, disk / "t"])
    assert _look(level, folder, cfg, monkeypatch) == _SHOWN


@pytest.mark.usefixtures("bins")
def test_a_tool_folder_that_no_jail_mounts_keeps_no_other_grant_out(
    level: kinds.IsolationLevel,
    disk: pathlib.Path,
    shm: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launcher binds no tool folder below /dev, so no jail shows the link in this one."""
    _tool(disk / "b" / "bin")
    outer = shm / "a"
    outer.mkdir()
    (outer / "link").symlink_to(disk / "b", target_is_directory=True)
    link_env.system_links(monkeypatch, outer / "link")
    folder = outer / "link" / "bin"
    cfg = _config(level, reads=[folder], tools=[outer])
    assert _look(level, folder, cfg, monkeypatch) == _SHOWN


def test_a_default_tool_folder_that_is_a_link_inside_a_grant_is_not_shown_at_full(
    level: kinds.IsolationLevel,
    bins: pathlib.Path,
    disk: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`~/.cargo` is a read grant and `~/.cargo/bin` a system link: the tool row read `ro`."""
    _tool(disk / "b" / "bin")
    cargo = bins.parents[1] / ".cargo"
    cargo.mkdir()
    folder = cargo / "bin"
    folder.symlink_to(disk / "b" / "bin", target_is_directory=True)
    link_env.system_links(monkeypatch, folder)
    cfg = _config(level, reads=[cargo])
    told, (row,) = _look(level, folder, cfg, monkeypatch), _rows(level, cfg, folder)
    expected = (_SHOWN, "ro") if level == "partial" else (_unshown(folder), "--")
    assert (told, row.mode) == expected


def test_a_tool_folder_through_a_link_inside_a_grant_is_not_shown_at_full(
    level: kinds.IsolationLevel, nested: _Nested, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`check verify` took the entry for a mount, and passed a program no command starts."""
    cfg = _config(level, reads=[nested.outer], tools=[nested.folder])
    told = _look(level, nested.folder, cfg, monkeypatch)
    refusal = confine.config_refusal(cfg, level, pathlib.Path.cwd())
    by_path = _ask(level, str(nested.folder / "gate-tool"), nested.outer, tools=(nested.folder,))
    if level == "partial":
        assert (told, refusal) == (_SHOWN, None)
        assert (by_path.status, by_path.stdout) == ("PASS", "ran\n")
        return
    assert (told.mode, told.searched, told.stdout) == ("--", False, None)
    assert refusal == nested.kept_out("sandbox.tool_paths", nested.folder)
    gate, target = nested.folder / "gate-tool", nested.real / "bin" / "gate-tool"
    assert by_path == _grantable(gate, target)


def test_a_default_tool_folder_behind_the_users_link_is_skipped_with_one_warning(
    level: kinds.IsolationLevel,
    bins: pathlib.Path,
    disk: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No level grants the folder it leads to, and the PATH warning names it no second time."""
    real = _tool(disk / "dotfiles" / "bin").parent
    bins.rmdir()
    bins.symlink_to(real, target_is_directory=True)
    assert _look(level, bins, _config(level), monkeypatch) == _Folder(
        "--",
        searched=False,
        warnings=[
            "sandbox.tool_paths default entry ~/.local/bin is not granted: it goes through a link"
            f" you can change: {bins} -> {real}. To run its programs in the jail, put {real} in"
            " its place in sandbox.tool_paths, and add it to PATH."
        ],
        stdout=None,
    )


@pytest.mark.usefixtures("bins")
def test_a_path_folder_that_is_a_link_to_an_ungranted_folder_stays_out(
    level: kinds.IsolationLevel, disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither level shows where the link leads."""
    folder = disk / "mine"
    folder.symlink_to(_tool(disk / "opt" / "bin").parent, target_is_directory=True)
    assert _look(level, folder, _config(level), monkeypatch) == _unshown(folder)


@pytest.mark.usefixtures("bins")
@pytest.mark.parametrize("spelled", ["tool", "tool-1.2"])
@pytest.mark.parametrize("key", ["reads", "tools"])
def test_a_hidden_folder_below_a_linked_grant_is_not_shown(
    level: kinds.IsolationLevel,
    disk: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    spelled: str,
) -> None:
    """`tool -> tool-1.2` is granted and its `bin` hidden: `tool/bin` read `ro` under PATH.

    The launcher masks a hidden path at every name that a mount shows it by.
    """
    if level == "partial":
        pytest.skip("`partial` refuses a hidden path in a grant at the start")
    real, link = disk / "opt" / "tool-1.2", disk / "opt" / "tool"
    _tool(real / "bin")
    _tool(real / "libexec")
    link.symlink_to("tool-1.2", target_is_directory=True)
    link_env.system_links(monkeypatch, link)
    hide = [disk / "opt" / spelled / "bin"]
    if key == "reads":
        cfg = _config(level, reads=[link], tools=[], hide=hide)
    else:
        cfg = _config(level, tools=[link], hide=hide)
    assert confine.config_refusal(cfg, level, pathlib.Path.cwd()) is None
    told = _look(level, link / "bin", cfg, monkeypatch)
    assert told == _Folder("--", searched=False, warnings=[], stdout=None)
    (verify,) = check_cmds._doctor_check_verify(cfg)
    assert (verify.status, verify.detail) == (
        "FAIL",
        "not found on the command PATH: 'gate-tool'",
    )
    # The table of hidden paths names it once, and the folder beside it is shown.
    assert _rows(level, cfg, link / "bin", real / "bin") == [
        sandbox_paths.Row("--", real / "bin", "hidden")
    ]
    assert _look(level, link / "libexec", cfg, monkeypatch) == _SHOWN


@pytest.fixture
def usr(bins: pathlib.Path, disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Stand a folder in for `/usr`, whose link `local` leads to the gate's `var/bin`."""
    _tool(disk / "var" / "bin")
    usr = disk / "usr"
    usr.mkdir()
    (usr / "local").symlink_to("../var", target_is_directory=True)
    monkeypatch.setattr(tool_paths, "SYSTEM_BINDS", (usr,))
    return usr


@pytest.fixture
def system(usr: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Make the link `local` in the stand-in for `/usr` one of the system's."""
    link_env.system_links(monkeypatch, usr / "local")
    return usr


def _defaults(usr: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Name the stand-in's `local` where the default tool folders name `/usr/local`."""
    local = str(usr / "local")
    listed = [entry.replace("/usr/local", local) for entry in sandbox_config.DEFAULT_TOOL_PATHS]
    monkeypatch.setattr(sandbox_config, "DEFAULT_TOOL_PATHS", tuple(listed))
    return listed


def test_a_tool_folder_behind_a_link_in_a_system_folder_is_granted_where_it_leads(
    level: kinds.IsolationLevel,
    disk: pathlib.Path,
    system: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launcher got no such folder, and its program started neither by name nor by path."""
    if level == "full":
        pytest.skip("a `full` jail has the host's own /usr, not this stand-in")
    folder = system / "local" / "bin"
    cfg = _config(level, tools=[folder])
    assert _look(level, folder, cfg, monkeypatch) == _SHOWN
    for spelled in (folder, disk / "var" / "bin"):
        assert _run(level, cfg, str(spelled / "gate-tool")) == "ran\n", spelled


def test_a_path_folder_beside_a_granted_one_behind_the_same_link_stays_out(
    level: kinds.IsolationLevel,
    disk: pathlib.Path,
    system: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The link was taken for a folder that `full` makes, and the row under PATH turned `ro`."""
    (disk / "var" / "data").mkdir()
    folder = system / "local" / "bin"
    cfg = _config(level, reads=[system / "local" / "data"], tools=[])
    assert _look(level, folder, cfg, monkeypatch) == _unshown(folder)


def test_usr_local_as_a_link_of_the_systems_is_a_tool_folder(
    level: kinds.IsolationLevel,
    disk: pathlib.Path,
    system: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No jail showed the programs of `/usr/local/bin` where the system links the folder away."""
    if level == "full":
        pytest.skip("a `full` jail has the host's own /usr, not this stand-in")
    local = system / "local"
    cfg = _config(level, tools=_defaults(system, monkeypatch))
    assert _look(level, local / "bin", cfg, monkeypatch) == _SHOWN
    note = f"sandbox.tool_paths; configured as {local}"
    assert _rows(level, cfg, local, disk / "var") == [
        sandbox_paths.Row("ro", disk / "var", note, "tool")
    ]


@pytest.mark.parametrize("granted", [False, True])
def test_usr_local_as_a_link_of_the_users_is_skipped_and_its_row_says_what_is_shown(
    level: kinds.IsolationLevel,
    disk: pathlib.Path,
    usr: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    granted: bool,
) -> None:
    """The row read `ro` beside `not granted`: the access of `/usr`, which holds the link.

    The stand-in is a read grant, because a jail shows the host's `/usr` and not this one.
    """
    local, real = usr / "local", disk / "var"
    cfg = _config(
        level,
        reads=[usr, real] if granted else [usr],
        tools=_defaults(usr, monkeypatch),
    )
    skipped = (
        f"sandbox.tool_paths default entry {local} is not granted: it goes through a link you can"
        f" change: {local} -> {real}. To run its programs in the jail, put {real} in its place in"
        " sandbox.tool_paths."
    )
    told = _SHOWN if granted else _unshown(local / "bin")
    assert _look(level, local / "bin", cfg, monkeypatch) == told
    assert _warnings(level, cfg, str(local)) == [skipped, *told.warnings]
    note = f"sandbox.tool_paths: not granted, it goes through a link you can change, to {real}"
    assert _rows(level, cfg, local) == [
        sandbox_paths.Row("ro" if granted else "--", local, note, "tool")
    ]


@pytest.mark.parametrize("leaves", [True, False])
def test_a_read_grant_below_a_system_folder_reads_by_the_links_the_jail_has(
    level: kinds.IsolationLevel,
    disk: pathlib.Path,
    usr: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    leaves: bool,
) -> None:
    """`usr/out -> x` and `x/back -> usr/real`: the folder read `ro`, and its program passed.

    The launcher makes no mount for a read grant below a system folder. A `full` jail has the link
    `usr/out` as it is, and `x` is not in it. A link that stays below `usr` leads on.
    """
    real = _tool(usr / "real" / "bin").parents[1]
    if leaves:
        links = [usr / "out", disk / "x" / "back"]
        (disk / "x").mkdir()
        links[0].symlink_to(disk / "x", target_is_directory=True)
        links[1].symlink_to(real, target_is_directory=True)
        grant = usr / "out" / "back"
    else:
        links = [usr / "in"]
        links[0].symlink_to("real", target_is_directory=True)
        grant = usr / "in"
    link_env.system_links(monkeypatch, *links)
    cfg = _config(level, reads=[grant], tools=[])
    monkeypatch.setenv("PATH", f"{grant / 'bin'}:/usr/bin:/bin")
    lookup = sandbox_paths.program_lookup(cfg, pathlib.Path.cwd(), selected=level)
    (folder,) = (row for row in lookup.folders if row.path == grant / "bin")
    (verify,) = check_cmds._doctor_check_verify(cfg)
    shown = level == "partial" or not leaves
    assert (folder.mode, verify.status) == (("ro", "PASS") if shown else ("--", "FAIL"))
    note = f"{_READ}, leads to {real}"
    if level == "partial":
        grant, note = real, f"{_READ}, configured as {grant}"
    assert _rows(level, cfg, grant) == [sandbox_paths.Row("ro", grant, note)]


def test_a_missing_usr_local_has_no_grant_row_or_warning(
    level: kinds.IsolationLevel, usr: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A default entry that does not exist is left out without a word."""
    (usr / "local").unlink()
    cfg = _config(level, tools=_defaults(usr, monkeypatch))
    grants = policy.resolve_grants(cfg, pathlib.Path.cwd())
    assert usr / "local" not in (path for path, _real in grants.tools)
    assert (grants.skipped, _rows(level, cfg, usr / "local")) == ((), [])
    assert _warnings(level, cfg, str(usr)) == []
