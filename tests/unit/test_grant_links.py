# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A link in a granted path is followed only where the system keeps the user from changing it.

No test here starts a jail: the start refuses before one is built. The levels are the config's.
"""

from __future__ import annotations

import os
import pathlib

import pytest

from agent6 import kinds
from agent6.app import confine
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.tools import policy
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
