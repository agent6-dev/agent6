# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A link in a granted path is followed only where the system keeps the user from changing it.

No test here starts a jail: the start refuses before one is built. The levels are the config's.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Mapping, Sequence

import pytest

from agent6 import kinds
from agent6.app import confine
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sandbox import detect, jail
from agent6.tools import policy
from agent6.ui.cli import check_sandbox, exec_cmds
from tests import link_env

_LEVELS = ("full", "partial")


def _refusal(key: str, entry: object, link: object, target: object, real: object) -> str:
    return (
        f"{key} entry {entry} goes through a link you can change: {link} -> {target}."
        " A changed link would decide what commands reach. Set the entry to the path it leads"
        f" to: {real}."
    )


def _config(level: str, key: str, *entries: str) -> config_model.Config:
    """Return a config that lists the entries under a sandbox key or the key of server `notes`."""
    table, _, leaf = key.rpartition(".")
    if table == "sandbox":
        return config_model.Config.model_validate(
            {"sandbox": {"isolation": level, leaf: list(entries)}}
        )
    server = {"command": ["notes-server"], "sandbox": {leaf: list(entries)}}
    return config_model.Config.model_validate(
        {"sandbox": {"isolation": level}, "mcp": {"enabled": True, "servers": {"notes": server}}}
    )


def _grants(cfg: config_model.Config, root: pathlib.Path) -> policy.Grants:
    """Resolve the config's grants, with those of server `notes` where the config has it."""
    if (server := cfg.mcp.servers.get("notes")) is None:
        return policy.resolve_grants(cfg, root)
    return session_setup.mcp_server_grants(cfg, root, server, "notes")


@pytest.fixture
def home(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Make a home whose `data` is the user's own link to a folder of another disk."""
    home = tmp_path / "home" / "you"
    home.mkdir(parents=True)
    (tmp_path / "mnt" / "big" / "data").mkdir(parents=True)
    (home / "data").symlink_to(tmp_path / "mnt" / "big" / "data", target_is_directory=True)
    (tmp_path / "ws").mkdir()
    monkeypatch.setenv("HOME", str(home))
    # No entry of these tests lies in a region a session writes, wherever pytest keeps its files.
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    return home


@pytest.mark.parametrize("level", [*_LEVELS, "none"])
@pytest.mark.parametrize(
    "key",
    [
        "sandbox.extra_read_paths",
        "sandbox.extra_write_paths",
        "mcp.servers.notes.sandbox.extra_read_paths",
        "mcp.servers.notes.sandbox.extra_write_paths",
    ],
)
def test_an_entry_through_a_link_in_the_home_refuses_the_start(
    tmp_path: pathlib.Path, home: pathlib.Path, level: kinds.IsolationLevel, key: str
) -> None:
    """The start followed the user's own link, and bound whatever it named that day."""
    big = tmp_path / "mnt" / "big" / "data"
    entry = "~/data" if key.startswith("mcp.") else str(home / "data")
    cfg = _config(level, key, entry)
    said = _refusal(key, entry, home / "data", big, big)
    assert confine.config_refusal(cfg, level, tmp_path / "ws") == said
    grants = _grants(cfg, tmp_path / "ws")
    assert (grants.read, grants.write, grants.dropped) == ((), (), ())
    assert grants.stopped == (policy.StoppedGrant(key, entry, home / "data", big, big),)
    # The advice works: the path the entry leads to has no link.
    advised = _config(level, key, str(big))
    assert confine.config_refusal(advised, level, tmp_path / "ws") is None
    assert _grants(advised, tmp_path / "ws").stopped == ()


@pytest.mark.parametrize("level", _LEVELS)
def test_a_link_met_inside_another_links_target_is_found(
    tmp_path: pathlib.Path,
    home: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
) -> None:
    """The system's link leads into a folder where the next part is a link of the user's."""
    store = tmp_path / "store"
    (store / "v2" / "lib").mkdir(parents=True)
    (store / "current").symlink_to("v2", target_is_directory=True)
    system = tmp_path / "sys" / "opt"
    system.parent.mkdir()
    system.symlink_to(store, target_is_directory=True)
    link_env.system_links(monkeypatch, system)
    entry = str(system / "current" / "lib")
    cfg = _config(level, "sandbox.extra_read_paths", entry)
    assert confine.config_refusal(cfg, level, tmp_path / "ws") == _refusal(
        "sandbox.extra_read_paths", entry, store / "current", store / "v2", store / "v2" / "lib"
    )


@pytest.mark.parametrize("level", _LEVELS)
def test_a_link_of_roots_in_a_folder_the_user_cannot_write_is_followed(
    tmp_path: pathlib.Path,
    home: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
) -> None:
    """`/opt/tool -> /opt/tool-1.2`, as root made it: the grant stands, under both names."""
    real, link = tmp_path / "opt" / "tool-1.2", tmp_path / "opt" / "tool"
    real.mkdir(parents=True)
    link.symlink_to(real.name, target_is_directory=True)
    link_env.system_links(monkeypatch, link)
    cfg = _config(level, "sandbox.extra_read_paths", str(link))
    assert confine.config_refusal(cfg, level, tmp_path / "ws") is None
    grants = policy.resolve_grants(cfg, tmp_path / "ws")
    assert (grants.read, grants.stopped, grants.dropped) == (((link, real),), (), ())


@pytest.mark.parametrize("level", _LEVELS)
@pytest.mark.parametrize("users", ["link", "folder"])
def test_a_link_stops_the_walk_where_root_does_not_own_it_and_its_folder(
    tmp_path: pathlib.Path,
    home: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
    users: str,
) -> None:
    """Root's link in the user's folder, and the user's link in root's folder, both stop it."""
    real, link = tmp_path / "opt" / "tool-1.2", tmp_path / "opt" / "tool"
    real.mkdir(parents=True)
    link.symlink_to(real, target_is_directory=True)
    owned = {"link": link.parent, "folder": link}[users]
    link_env.own(monkeypatch, root={owned}, unwritable={link.parent})
    cfg = _config(level, "sandbox.extra_read_paths", str(link))
    assert policy.resolve_grants(cfg, tmp_path / "ws").stopped == (
        policy.StoppedGrant("sandbox.extra_read_paths", str(link), link, real, real),
    )


@pytest.mark.parametrize("level", _LEVELS)
def test_a_link_of_roots_in_a_folder_os_access_calls_writable_stops_the_walk(
    tmp_path: pathlib.Path,
    home: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
) -> None:
    """Root owns the link and the folder, and the user can replace the link all the same."""
    real, link = tmp_path / "opt" / "tool-1.2", tmp_path / "opt" / "tool"
    real.mkdir(parents=True)
    link.symlink_to(real, target_is_directory=True)
    link.parent.chmod(0o755)
    link_env.own(monkeypatch, root={link, link.parent}, writable={link.parent})
    cfg = _config(level, "sandbox.extra_read_paths", str(link))
    assert confine.config_refusal(cfg, level, tmp_path / "ws") == _refusal(
        "sandbox.extra_read_paths", link, link, real, real
    )


@pytest.mark.parametrize("level", _LEVELS)
def test_a_folder_with_the_group_write_bit_is_judged_by_os_access(
    tmp_path: pathlib.Path,
    home: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
) -> None:
    """`root:staff` with the group write bit is no folder of a user outside the group."""
    real, link = tmp_path / "opt" / "tool-1.2", tmp_path / "opt" / "tool"
    real.mkdir(parents=True)
    link.symlink_to(real, target_is_directory=True)
    link.parent.chmod(0o775)
    link_env.own(monkeypatch, root={link, link.parent}, unwritable={link.parent})
    cfg = _config(level, "sandbox.extra_read_paths", str(link))
    assert confine.config_refusal(cfg, level, tmp_path / "ws") is None
    assert policy.resolve_grants(cfg, tmp_path / "ws").read == ((link, real),)


@pytest.mark.parametrize("level", _LEVELS)
def test_a_run_as_root_follows_no_link(
    tmp_path: pathlib.Path,
    home: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
) -> None:
    """Root owns every folder of its own workspace, and its jail writes them: no proof there."""
    real, link = tmp_path / "opt" / "tool-1.2", tmp_path / "opt" / "tool"
    real.mkdir(parents=True)
    link.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(os, "getuid", lambda: 0)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    # What the kernel answers root for a folder of root's: writable.
    link_env.own(monkeypatch, root={link, link.parent}, writable={link.parent})
    cfg = _config(level, "sandbox.extra_read_paths", str(link))
    assert policy.resolve_grants(cfg, tmp_path / "ws").stopped == (
        policy.StoppedGrant("sandbox.extra_read_paths", str(link), link, real, real),
    )


def test_a_link_names_its_target_from_the_folder_it_lies_in(
    tmp_path: pathlib.Path, home: pathlib.Path
) -> None:
    """The arrow's second path is absolute, whatever the link's own text."""
    (home / "near").symlink_to("../../mnt/big/data", target_is_directory=True)
    big = tmp_path / "mnt" / "big" / "data"
    assert policy.walk_links(home / "near" / "x") == policy.LinkStop(home / "near", big)


def test_the_walk_gives_up_at_the_forty_first_link(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kernel follows 40 links and no more, so a chain cannot keep a start walking."""
    links = [tmp_path / f"link-{index}" for index in range(41)]
    (tmp_path / "end").mkdir()
    for link, target in zip(links, [*links[1:], tmp_path / "end"], strict=True):
        link.symlink_to(target)
    link_env.system_links(monkeypatch, *links)
    assert policy.walk_links(links[1]) == tmp_path / "end"
    assert policy.walk_links(links[0]) == policy.LinkStop(links[40], tmp_path / "end")


@pytest.mark.parametrize("level", _LEVELS)
def test_the_systems_own_link_is_followed(
    tmp_path: pathlib.Path, home: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """`/bin` on a merged `/usr` is root's link in `/`, and a grant through it stands."""
    link, root = pathlib.Path("/bin"), pathlib.Path("/")
    if not link.is_symlink():
        pytest.skip("/bin is no link on this host")
    if (link.lstat().st_uid, root.lstat().st_uid) != (0, 0) or os.access(root, os.W_OK):
        pytest.skip("this host shows /bin or / as another user's, or / as writable")
    cfg = _config(level, "sandbox.extra_read_paths", "/bin")
    assert confine.config_refusal(cfg, level, tmp_path / "ws") is None
    assert policy.resolve_grants(cfg, tmp_path / "ws").read == ((link, link.resolve()),)


@pytest.mark.parametrize("level", _LEVELS)
def test_the_link_rule_comes_before_the_region_rule(
    tmp_path: pathlib.Path, home: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """An entry in the workspace through a link there was dropped with a warning, and ran."""
    workspace, outside = tmp_path / "ws", tmp_path / "outside"
    outside.mkdir()
    (workspace / "out").symlink_to(outside, target_is_directory=True)
    (workspace / "plain").mkdir()
    cfg = _config(
        level, "sandbox.extra_read_paths", str(workspace / "out"), str(workspace / "plain")
    )
    grants = policy.resolve_grants(cfg, workspace)
    assert [stopped.link for stopped in grants.stopped] == [workspace / "out"]
    # With no link on its way, an entry inside the workspace keeps its warning.
    (dropped,) = grants.dropped
    assert (dropped.path, dropped.region) == (workspace / "plain", workspace)
    assert dropped.line() == (
        f"sandbox.extra_read_paths entry {workspace / 'plain'} is not granted on its own: it"
        f" sits inside {workspace}, which jailed commands write, so a command could point it"
        f" anywhere. What it holds stays reachable as part of {workspace}."
    )


@pytest.fixture
def nested(tmp_path: pathlib.Path, home: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `a`, whose system links `link` and `cur` lead to `b` and to `a/v2`."""
    for folder in ("a/v2/bin", "b/bin"):
        (tmp_path / folder).mkdir(parents=True)
    link, cur = tmp_path / "a" / "link", tmp_path / "a" / "cur"
    link.symlink_to("../b", target_is_directory=True)
    cur.symlink_to("v2", target_is_directory=True)
    link_env.system_links(monkeypatch, link, cur)


_READ, _TOOL, _SERVER = (
    "sandbox.extra_read_paths",
    "sandbox.tool_paths",
    "mcp.servers.notes.sandbox.extra_read_paths",
)


def _lists(
    base: pathlib.Path, lists: Mapping[str, Sequence[str]], level: str = "full"
) -> config_model.Config:
    """Return a config with these entries below `base`: `read`, `tool`, `write` and `server`."""
    names = {"read": "extra_read_paths", "tool": "tool_paths", "write": "extra_write_paths"}
    listed = {
        key: [entry if entry.startswith("~") else str(base / entry) for entry in entries]
        for key, entries in lists.items()
    }
    sandbox = {names[key]: entries for key, entries in listed.items() if key in names}
    server = {"command": ["notes"], "sandbox": {"extra_read_paths": listed.get("server", [])}}
    mcp = {"enabled": "server" in lists, "servers": {"notes": server}}
    return config_model.Config.model_validate(
        {"sandbox": {"isolation": level, **sandbox}, "mcp": mcp}
    )


def _kept_out(base: pathlib.Path, key: str, entry: str = "a/link/bin", add: str = "b/bin") -> str:
    return (
        f"{key} entry {base / entry} goes through a link inside the granted folder {base / 'a'}:"
        f" {base / 'a' / 'link'} -> {base / 'b'}. A jail shows the link, and no mount goes through"
        f" one. Add the path it leads to: {base / add}."
    )


@pytest.mark.usefixtures("nested")
@pytest.mark.parametrize(
    ("key", "lists"),
    [
        (_READ, {"read": ("a", "a/link/bin")}),
        (_READ, {"read": ("a/link/bin", "a")}),
        (_TOOL, {"read": ("a",), "tool": ("a/link/bin",)}),
        (_TOOL, {"tool": ("a/link/bin", "a")}),
        # The outer folder is the server's own, and then one of every jail.
        (_SERVER, {"server": ("a", "a/link/bin")}),
        (_SERVER, {"server": ("a/link/bin",), "read": ("a",)}),
        # The commands' jail mounts the entry, and the server's does not.
        (_READ, {"read": ("a/link/bin",), "server": ("a",)}),
    ],
)
def test_a_grant_that_a_link_inside_another_keeps_out_refuses_the_start(
    tmp_path: pathlib.Path, key: str, lists: dict[str, tuple[str, ...]]
) -> None:
    """The start ran with the grant missing, and nothing said so. The advice works."""
    said = confine.config_refusal(_lists(tmp_path, lists), "full", tmp_path / "ws")
    assert said == _kept_out(tmp_path, key)
    under = {_READ: "read", _TOOL: "tool", _SERVER: "server"}[key]
    added = {**lists, under: (*lists[under], "b/bin")}
    replaced = {**lists, under: [e.replace("a/link/bin", "b/bin") for e in lists[under]]}
    for advised in (added, replaced):
        assert confine.config_refusal(_lists(tmp_path, advised), "full", tmp_path / "ws") is None


@pytest.mark.usefixtures("nested")
@pytest.mark.parametrize("entries", [("a", "a/link"), ("a/link", "a")])
def test_an_entry_that_is_the_link_itself_is_kept_out_too(
    tmp_path: pathlib.Path, entries: tuple[str, str]
) -> None:
    """The last name counts: the mount point is the link."""
    said = confine.config_refusal(_lists(tmp_path, {"read": entries}), "full", tmp_path / "ws")
    assert said == _kept_out(tmp_path, _READ, "a/link", "b")


def test_the_nearest_granted_folder_that_holds_the_link_is_named(
    tmp_path: pathlib.Path, home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The link is the first one from `/`, and its target is read from the folder it lies in."""
    (tmp_path / "a" / "in").mkdir(parents=True)
    (tmp_path / "b" / "c").mkdir(parents=True)
    outer, inner = tmp_path / "a" / "in" / "link", tmp_path / "b" / "next"
    outer.symlink_to("../../b", target_is_directory=True)
    inner.symlink_to("c", target_is_directory=True)
    link_env.system_links(monkeypatch, outer, inner)
    entry = outer / "next"
    cfg = _lists(tmp_path, {"read": ("a", "a/in", "a/in/link/next")})
    assert confine.config_refusal(cfg, "full", tmp_path / "ws") == (
        f"{_READ} entry {entry} goes through a link inside the granted folder"
        f" {tmp_path / 'a' / 'in'}: {outer} -> {tmp_path / 'b'}. A jail shows the link, and no"
        f" mount goes through one. Add the path it leads to: {tmp_path / 'b' / 'c'}."
    )


@pytest.mark.usefixtures("nested")
@pytest.mark.parametrize(
    "lists",
    [
        {"read": ("a", "a/link/bin", "b")},
        {"read": ("a", "a/cur/bin")},
        {"read": ("a",), "write": ("a/link/bin",)},
    ],
    ids=["another-grant-shows-it", "the-outer-grant-shows-it", "a-write-grant"],
)
def test_a_grant_whose_folder_is_shown_and_a_write_grant_do_not_refuse(
    tmp_path: pathlib.Path, lists: dict[str, tuple[str, ...]]
) -> None:
    """The jail's own copy of the link leads to a folder it shows. A write is the launcher's."""
    assert confine.config_refusal(_lists(tmp_path, lists), "full", tmp_path / "ws") is None


def test_a_link_that_stays_in_a_grant_spelled_through_a_link_does_not_refuse(
    tmp_path: pathlib.Path, home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The jail has the outer folder at `tool`, so `tool/cur -> v2` leads to `tool/v2` there."""
    (tmp_path / "tool-1.2" / "v2").mkdir(parents=True)
    (tmp_path / "tool").symlink_to("tool-1.2", target_is_directory=True)
    (tmp_path / "tool-1.2" / "cur").symlink_to("v2", target_is_directory=True)
    link_env.system_links(monkeypatch, tmp_path / "tool", tmp_path / "tool-1.2" / "cur")
    cfg = _lists(tmp_path, {"read": ("tool", "tool/cur")})
    assert confine.config_refusal(cfg, "full", tmp_path / "ws") is None


def test_a_link_inside_the_target_of_another_link_does_not_refuse(
    tmp_path: pathlib.Path, home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`link -> t` and `t/m -> b`: no name of `link/m/bin` lies in the grant of `t`."""
    (tmp_path / "b" / "bin").mkdir(parents=True)
    (tmp_path / "t").mkdir()
    (tmp_path / "links").mkdir()
    link, inner = tmp_path / "links" / "link", tmp_path / "t" / "m"
    link.symlink_to(tmp_path / "t", target_is_directory=True)
    inner.symlink_to(tmp_path / "b", target_is_directory=True)
    link_env.system_links(monkeypatch, link, inner)
    cfg = _lists(tmp_path, {"read": ("links/link/m/bin", "t")})
    assert confine.config_refusal(cfg, "full", tmp_path / "ws") is None


@pytest.mark.parametrize("listed", [False, True])
def test_a_default_tool_entry_behind_a_link_in_a_grant_does_not_refuse(
    tmp_path: pathlib.Path, home: pathlib.Path, monkeypatch: pytest.MonkeyPatch, listed: bool
) -> None:
    """`agent6 config add` writes the default's entries into the config. Its warning stays."""
    (tmp_path / "b" / "bin").mkdir(parents=True)
    (home / ".cargo").mkdir()
    folder = home / ".cargo" / "bin"
    folder.symlink_to(tmp_path / "b" / "bin", target_is_directory=True)
    link_env.system_links(monkeypatch, folder)
    lists = {"read": (str(home / ".cargo"),), **({"tool": ("~/.cargo/bin",)} if listed else {})}
    assert confine.config_refusal(_lists(tmp_path, lists), "full", tmp_path / "ws") is None


@pytest.mark.usefixtures("nested")
@pytest.mark.parametrize(
    ("level", "isolation"), [("partial", "partial"), ("container", "none"), ("none", "none")]
)
def test_a_grant_through_a_link_inside_another_stands_off_full(
    tmp_path: pathlib.Path, level: str, isolation: kinds.IsolationLevel
) -> None:
    """No other level mounts a grant."""
    cfg = _lists(tmp_path, {"read": ("a", "a/link/bin")}, level)
    assert confine.config_refusal(cfg, isolation, tmp_path / "ws") is None


@pytest.fixture
def full_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve `full` on any host, and fail the test where a jail or a command starts."""
    found = detect.Environment(
        in_container=False,
        container_signals=(),
        kernel=detect.KernelInfo(raw="6.14.0", major=6, minor=14),
        userns_supported=True,
        landlock_abi=8,
        seccomp_arch_supported=True,
        sandbox_available=True,
    )
    monkeypatch.setattr(detect, "probed_environment", lambda: found)

    def started(*_args: object) -> None:
        pytest.fail("a command ran")

    monkeypatch.setattr(exec_cmds, "run_attached", started)


@pytest.mark.usefixtures("nested", "full_host")
def test_exec_ends_with_the_refusal_and_runs_nothing(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 exec --new` ran with the grant missing."""
    cfg = _lists(tmp_path, {"read": ("a", "a/link/bin")})
    assert exec_cmds.exec_new(cfg, tmp_path / "ws", ("true",)) == 2
    assert capsys.readouterr().err.strip() == f"REFUSING: {_kept_out(tmp_path, _READ)}"


@pytest.mark.usefixtures("nested", "full_host")
def test_check_sandbox_shows_the_refusal_as_it_shows_the_others(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report said that every explicit setting works."""

    def answered(built: kinds.JailPolicy) -> kinds.CommandResult:
        rc = 2 if built.argv[0].endswith("getent") else 0
        return kinds.CommandResult(built.argv, returncode=rc, stdout="", stderr="", duration_s=0.0)

    monkeypatch.setattr(jail, "run_in_jail", answered)
    monkeypatch.chdir(tmp_path / "ws")
    said = _kept_out(tmp_path, _READ)
    rows = check_sandbox.check_sandbox_section(_lists(tmp_path, {"read": ("a", "a/link/bin")}))
    assert f"[FAIL] a run would refuse: {said}\n" in capsys.readouterr().out
    (row,) = (row for row in rows if row.name == "sandbox.refusal")
    assert (row.status, row.detail) == ("FAIL", f"a run would refuse: {said}")
