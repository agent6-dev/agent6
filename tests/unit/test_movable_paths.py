# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A name that a command could give another meaning hides and protects nothing at `full`.

A mask pins the name it lies on and no folder above it. After `mv conf conf2` the next start showed
the hidden `conf/app.env` at `conf2/app.env`. A changed link in the name of an entry did the same.
"""

from __future__ import annotations

import pathlib
import subprocess
from typing import Any, Literal

import pytest

from agent6 import kinds, paths
from agent6.app import confine
from agent6.app import reporter as app_reporter
from agent6.app.parallel import launch as child_launch
from agent6.app.session import runtime as session_runtime
from agent6.config import model as config_model
from agent6.sandbox import detect, tool_paths
from agent6.tools import policy as tools_policy
from agent6.tools import target_policy
from agent6.ui.cli import exec_cmds
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper
from tests import git_layouts, link_env, linked_worktree_env
from tests.unit import test_skill_folders

# Pytest keeps its files in the host's /tmp by default, which `partial` grants.
home_outside_tmp = test_skill_folders.home_outside_tmp

_KEY = "sandbox.extra_write_paths"


def _cfg(**sandbox: Any) -> config_model.Config:
    return config_model.Config.model_validate({"sandbox": {"isolation": "full", **sandbox}})


def _served(grant: pathlib.Path, **sandbox: Any) -> config_model.Config:
    """Return a config whose write grant is that of an MCP server."""
    server = {"command": ["notes"], "sandbox": {"extra_write_paths": [str(grant)]}}
    return config_model.Config.model_validate(
        {
            "sandbox": {"isolation": "full", **sandbox},
            "mcp": {"enabled": True, "servers": {"notes": server}},
        }
    )


@pytest.fixture
def disk(tmp_path: pathlib.Path) -> pathlib.Path:
    """Make the workspace `ws`, and `you`, a folder that a test grants for writes."""
    base = tmp_path.resolve()
    for folder in ("ws/conf/keys", "you/a/ws", "you/data/keys"):
        (base / folder).mkdir(parents=True)
    for file in ("ws/app.env", "ws/conf/app.env", "you/data/app.env"):
        (base / file).write_text("made up\n", encoding="utf-8")
    return base


def _refusal(cfg: config_model.Config, root: pathlib.Path) -> str | None:
    return confine.check_hide_paths_support(cfg, "full", root)


@pytest.mark.parametrize(
    ("path", "writable", "pinned", "moves"),
    [
        ("/ws/a", ["/ws"], [], None),
        ("/ws/a/b", ["/ws"], [], ("/ws/a", "/ws")),
        ("/ws/a/b/c", ["/ws"], [], ("/ws/a", "/ws")),
        # Inside a hidden or a protected folder, which is judged in the path's place.
        ("/ws/a/b/c", ["/ws"], ["/ws/a"], None),
        ("/ws/.git/hooks/x", ["/ws"], ["/ws/.git", "/ws/.git/hooks"], None),
        ("/ws/a/b/c", ["/ws"], ["/ws/a/b"], ("/ws/a", "/ws")),
        # A workspace directly below a write grant, and two levels below one.
        ("/you/ws/a", ["/ws", "/you/ws", "/you"], [], None),
        ("/you/ws", ["/you/ws", "/you"], [], None),
        ("/you/a/ws/f", ["/you/a/ws", "/you"], [], ("/you/a", "/you")),
        ("/you/a/ws/f/g", ["/you/a/ws", "/you"], [], ("/you/a", "/you")),
        ("/you/a/ws", ["/you/a/ws", "/you"], [], ("/you/a", "/you")),
        # A write grant inside a write grant, the outer one named first.
        ("/d/e/f", ["/d", "/d/e"], [], None),
        ("/d/x/e/f", ["/d", "/d/x/e"], [], ("/d/x", "/d")),
        ("/d/x/e/f/g", ["/d", "/d/x/e"], [], ("/d/x", "/d")),
        ("/d/e/f/g", ["/d", "/d/e"], [], ("/d/e/f", "/d/e")),
        # No writable folder holds the path: `/ws2` only starts with the name of one.
        ("/srv/a/b", ["/ws"], [], None),
        ("/ws2/a/b", ["/ws"], [], None),
        ("/ws", ["/ws"], [], None),
        ("/a/b", [], [], None),
    ],
)
def test_a_path_keeps_its_name_only_directly_below_each_writable_folder(
    path: str, writable: list[str], pinned: list[str], moves: tuple[str, str] | None
) -> None:
    for order in (writable, writable[::-1]):
        found = confine.movable_folder(
            pathlib.Path(path), [*map(pathlib.Path, order)], [*map(pathlib.Path, pinned)]
        )
        assert found == (None if moves is None else tuple(map(pathlib.Path, moves)))


def test_the_first_link_that_commands_can_change_is_named_with_its_target(
    disk: pathlib.Path,
) -> None:
    ws, outer = disk / "ws", disk / "outer"
    (ws / "cur").symlink_to("conf")
    (ws / "conf/deep").symlink_to(disk / "you")
    outer.symlink_to(ws / "cur")
    (disk / "loop").symlink_to(disk / "loop")
    stop = tools_policy.LinkStop(ws / "cur", ws / "conf")
    for name in (ws / "cur", ws / "cur/app.env", ws / "cur/deep/x", outer / "app.env"):
        assert confine.changeable_link(name, [ws], []) == stop, name
    # A link that lies outside every writable folder, or inside a pinned one, does not count.
    assert confine.changeable_link(outer / "app.env", [], []) is None
    assert confine.changeable_link(ws / "conf/deep/x", [ws], [ws / "conf"]) is None
    assert confine.changeable_link(outer / "deep", [disk / "you"], []) is None
    # A walk that gives up at a loop met no link that commands can change.
    assert confine.changeable_link(disk / "loop", [ws], []) is None
    assert confine.changeable_link(ws / "app.env", [ws], []) is None


def _entry_refused(
    entry: pathlib.Path, folder: pathlib.Path, advice: str, real: pathlib.Path | None = None
) -> str:
    said = f"{entry}" if real is None else f"{entry} ({real})"
    return (
        f"sandbox.hide_paths entry {said} lies below a folder that commands can rename: {folder}."
        f" A renamed folder would show the entry under a new name. {advice}"
    )


@pytest.mark.parametrize(
    ("name", "kind"),
    [("app.env", "file"), ("keys", "folder"), ("absent.env", "file"), ("absent/x.env", "file")],
)
def test_an_entry_below_a_folder_of_the_workspace_refuses_and_names_the_folder_to_set(
    disk: pathlib.Path, name: str, kind: str
) -> None:
    """The start worked, and `mv conf conf2` showed the file to the next one."""
    ws, folder = disk / "ws", disk / "ws/conf"
    entry = folder / name
    advice = f"Set the entry to {folder}, or keep the {kind} outside {ws}."
    assert _refusal(_cfg(hide_paths=[str(entry)]), ws) == _entry_refused(entry, folder, advice)
    assert _refusal(_cfg(hide_paths=[str(folder)]), ws) is None
    assert _refusal(_cfg(hide_paths=[str(entry), str(folder)]), ws) is None


@pytest.mark.parametrize("served", [False, True])
def test_an_entry_below_a_folder_of_a_write_grant_refuses(disk: pathlib.Path, served: bool) -> None:
    """An MCP server's grant counts too: the model drives the server through its calls."""
    you, folder = disk / "you", disk / "you/data"
    entry = folder / "app.env"
    hide = {"hide_paths": [str(entry)]}
    cfg = _served(you, **hide) if served else _cfg(extra_write_paths=[str(you)], **hide)
    advice = f"Set the entry to {folder}, or keep the file outside {you}."
    assert _refusal(cfg, disk / "ws") == _entry_refused(entry, folder, advice)


def test_an_entry_shows_its_real_name_where_a_link_outside_the_writable_folders_leads(
    disk: pathlib.Path,
) -> None:
    (disk / "alias").symlink_to(disk / "ws")
    entry, real = disk / "alias/conf/app.env", disk / "ws/conf/app.env"
    advice = f"Set the entry to {real.parent}, or keep the file outside {disk / 'ws'}."
    said = _refusal(_cfg(hide_paths=[str(entry)]), disk / "ws")
    assert said == _entry_refused(entry, real.parent, advice, real)


def test_a_folder_that_holds_the_workspace_or_a_grant_is_not_the_one_to_set(
    disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A start refuses an entry that holds one of them, so the advice names no such entry."""
    you, ws = disk / "you", disk / "you/a/ws"
    keep = f"Keep the file outside {you}."
    # Beside the workspace, in it, and below a folder of it.
    for name in ("notes.env", "ws/app.env", "ws/conf/app.env"):
        entry = you / "a" / name
        cfg = _cfg(extra_write_paths=[str(you)], hide_paths=[str(entry)])
        assert _refusal(cfg, ws) == _entry_refused(entry, you / "a", keep)
    # The jail's persistent HOME, and a skill's folder, which commands read.
    monkeypatch.setenv("XDG_CACHE_HOME", str(you / "cache"))
    entry = you / "cache/x/app.env"
    cfg = _cfg(extra_write_paths=[str(you)], hide_paths=[str(entry)], home="cache")
    assert _refusal(cfg, disk / "ws") == _entry_refused(entry, you / "cache", keep)
    entry = you / "data/app.env"
    cfg = _cfg(extra_write_paths=[str(you)], hide_paths=[str(entry)])
    said = confine.check_hide_paths_support(
        cfg, "full", disk / "ws", extra_reads=[(you / "data/keys", "skill notes")]
    )
    assert said == _entry_refused(entry, you / "data", keep)


def test_an_entry_in_a_folder_that_cannot_be_read_refuses_too(disk: pathlib.Path) -> None:
    """A command that may write above the folder renames it, whatever its mode."""
    entry, folder = disk / "ws/conf/keys/app.env", disk / "ws/conf"
    folder.chmod(0)
    try:
        said = _refusal(_cfg(hide_paths=[str(entry)]), disk / "ws")
    finally:
        folder.chmod(0o755)
    advice = f"Set the entry to {folder}, or keep the file outside {disk / 'ws'}."
    assert said == _entry_refused(entry, folder, advice)


def test_the_persistent_home_is_a_folder_that_commands_write(
    disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(disk / "cache"))
    home = paths.jail_cache_home(disk / "ws")
    entry = home / ".npm/_auth"
    advice = f"Set the entry to {home / '.npm'}, or keep the file outside {home}."
    said = _refusal(_cfg(home="cache", hide_paths=[str(entry)]), disk / "ws")
    assert said == _entry_refused(entry, home / ".npm", advice)
    assert _refusal(_cfg(hide_paths=[str(entry)]), disk / "ws") is None


def test_a_grant_pins_no_name_in_the_jail_of_a_server_that_does_not_hold_it(
    disk: pathlib.Path,
) -> None:
    """The commands hold `you/data` and a server `you`: in its own jail it can rename `data`."""
    you, entry = disk / "you", disk / "you/data/app.env"
    both = {"extra_write_paths": [str(you / "data")], "hide_paths": [str(entry)]}
    keep = f"Keep the file outside {you}."
    said = _refusal(_served(you, **both), disk / "ws")
    assert said == _entry_refused(entry, you / "data", keep)
    assert _refusal(_cfg(**both), disk / "ws") is None
    # Where each jail can rename a folder, the outermost is named: the other one could not be set.
    both["hide_paths"] = [str(entry := you / "data/keys/app.env")]
    said = _refusal(_served(you, **both), disk / "ws")
    assert said == _entry_refused(entry, you / "data", keep)


def _link_refused(entry: pathlib.Path, link: str, advice: str) -> str:
    return (
        f"sandbox.hide_paths entry {entry} goes through a link that commands can change: {link}."
        f" A changed link would show the entry. {advice}"
    )


def test_an_entry_through_a_link_that_commands_can_change_refuses(disk: pathlib.Path) -> None:
    """The start worked, and the entry was readable at its real name once the link was changed."""
    ws, you = disk / "ws", disk / "you"
    (ws / "cur").symlink_to("conf")
    (ws / "env").symlink_to("app.env")
    (you / "env").symlink_to(ws / "app.env")
    (ws / "far").symlink_to(you / "a")
    (ws / "gone").symlink_to(disk / "nothing")
    (disk / "alias").symlink_to(ws / "cur")
    to_folder = f"Set the entry to the folder that holds what it leads to: {ws / 'conf'}."
    to_file = f"Set the entry to the path it leads to: {ws / 'app.env'}."
    cur = f"{ws / 'cur'} -> {ws / 'conf'}"
    grant = {"extra_write_paths": [str(you)]}
    for entry, link, advice, proposed in [
        (ws / "cur/app.env", cur, to_folder, ws / "conf"),
        # The entry is itself a link.
        (ws / "env", f"{ws / 'env'} -> {ws / 'app.env'}", to_file, ws / "app.env"),
        # A link in a write grant, and one met inside the target of a link that no command changes.
        (you / "env", f"{you / 'env'} -> {ws / 'app.env'}", to_file, ws / "app.env"),
        (disk / "alias/app.env", cur, to_folder, ws / "conf"),
        # To a place that no command writes, though nothing is there.
        (
            ws / "gone",
            f"{ws / 'gone'} -> {disk / 'nothing'}",
            f"Set the entry to the path it leads to: {disk / 'nothing'}.",
            disk / "nothing",
        ),
    ]:
        cfg = _cfg(hide_paths=[str(entry)], **grant)
        assert _refusal(cfg, ws) == _link_refused(entry, link, advice)
        assert _refusal(_cfg(hide_paths=[str(proposed)], **grant), ws) is None
    # Where no entry can be set, the advice is that of an entry below a folder.
    root = you / "a/ws"
    (root / "up").symlink_to(you / "a")
    entry = root / "up/notes.env"
    said = _refusal(_cfg(hide_paths=[str(entry)], **grant), root)
    link = f"{root / 'up'} -> {you / 'a'}"
    assert said == _link_refused(entry, link, f"Keep the file outside {you}.")


def test_an_entry_that_no_command_can_move_starts(disk: pathlib.Path) -> None:
    ws, you = disk / "ws", disk / "you"
    (disk / "alias").symlink_to(ws)
    (ws / ".git/hooks").mkdir(parents=True)
    writes = {"extra_write_paths": [str(you / "data")]}
    for hide in (
        [ws / "app.env"],
        [ws / "absent.env"],
        [ws / "conf", ws / "conf/keys/app.env"],
        [ws / ".git/hooks/x"],
        [you / "data/app.env"],
        [disk / "alias/app.env"],
        [disk / "srv/deep/down.env"],
    ):
        assert _refusal(_cfg(hide_paths=[*map(str, hide)], **writes), ws) is None, hide
    # A read grant moves nothing: a deep entry that it alone shows keeps its name.
    reads = _cfg(extra_read_paths=[str(you)], hide_paths=[str(you / "data/app.env")])
    assert _refusal(reads, ws) is None


def test_an_entry_in_the_folder_that_holds_the_git_dir_keeps_its_name(
    tmp_path: pathlib.Path,
) -> None:
    """`full` binds the whole folder read-only for the git dir, so no command renames it."""
    ws = git_layouts.make(tmp_path, "several levels down").workspace
    entry = ws / "build/keys/app.env"
    entry.parent.mkdir()
    entry.touch()
    assert _refusal(_cfg(hide_paths=[str(entry)]), ws) is None
    advice = f"Set the entry to {ws / 'build'}, or keep the file outside {ws}."
    said = _refusal(_cfg(hide_paths=[str(entry)], protect_git="off"), ws)
    assert said == _entry_refused(entry, ws / "build", advice)


def test_partial_and_none_judge_an_entry_as_before(disk: pathlib.Path) -> None:
    ws = disk / "ws"
    (ws / "cur").symlink_to("conf")
    for name in ("conf/app.env", "cur/app.env"):
        cfg = _cfg(hide_paths=[str(ws / name)])
        said = confine.check_hide_paths_support(cfg, "partial", ws)
        assert said is not None and "which overlaps" in said, said
        assert confine.check_hide_paths_support(cfg, "none", ws) is None


_FULL_HOST = detect.Environment(
    in_container=False,
    container_signals=(),
    kernel=detect.KernelInfo(raw="6.14.0", major=6, minor=14),
    userns_supported=True,
    landlock_abi=8,
    seccomp_arch_supported=True,
    sandbox_available=True,
)


@pytest.fixture
def full_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve `full` on any host, and fail the test when a start goes on to a jail."""

    def ran(*_args: object) -> None:
        pytest.fail("a command ran")

    monkeypatch.setattr(detect, "probed_environment", lambda: _FULL_HOST)
    monkeypatch.setattr(exec_cmds, "run_attached", ran)


@pytest.mark.usefixtures("full_host")
@pytest.mark.parametrize("case", ["folder", "link", "protect_git"])
def test_a_refused_start_runs_no_command(
    disk: pathlib.Path, case: str, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = disk / "you/a/ws" if case == "protect_git" else disk / "ws"
    (disk / "ws/cur").symlink_to("conf")
    cfg = {
        "folder": _cfg(hide_paths=[str(ws / "conf/app.env")]),
        "link": _cfg(hide_paths=[str(ws / "cur/app.env")]),
        "protect_git": _cfg(extra_write_paths=[str(disk / "you")], protect_git="on"),
    }[case]
    want = confine.config_refusal(cfg, "full", ws)
    assert want is not None
    assert exec_cmds.exec_new(cfg, ws, ("true",)) == 2
    assert capsys.readouterr().err.strip() == f"REFUSING: {want}"


def _warned(
    cfg: config_model.Config,
    root: pathlib.Path,
    isolation: Literal["full", "partial", "none"] = "full",
) -> list[str]:
    """Return what a start says of names that commands can move."""
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    confine.warn_sandbox_gaps(isolation, _FULL_HOST, cfg, root=root, reporter=reporter)
    start = "[agent6] WARNING: "
    assert all(line.startswith(start) for line in said), said
    lines = [line.removeprefix(start) for line in said]
    return [line for line in lines if "rename" in line or "can change the link" in line]


@pytest.fixture
def private(disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Make agent6's two private folders below `you`, as they lie in a home."""
    you = disk / "you"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(you / ".config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(you / ".local/state"))
    for folder in paths.private_dirs():
        folder.mkdir(parents=True)
    return you


def _private_moves(folder: pathlib.Path, held: pathlib.Path, region: pathlib.Path, key: str) -> str:
    another = (
        " A command could also put another config in its place, which every later run loads, hooks"
        " and MCP servers included."
        if held == paths.global_config_dir()
        else ""
    )
    return (
        f"jailed commands can rename {folder}, which holds {held}, because it sits inside {region}"
        f" ({key}). Every command a later run starts could then read what agent6 keeps there"
        f" (provider keys, transcripts, notes, run history).{another} Grant the folders below"
        f" {region} that commands write."
    )


@pytest.mark.parametrize("key", [_KEY, "mcp.servers.notes.sandbox.extra_write_paths"])
def test_a_write_grant_two_levels_above_a_private_folder_warns_once(
    private: pathlib.Path, key: str
) -> None:
    """After `mv .config .config2` a later run showed the keys at the new name."""
    cfg = _cfg(extra_write_paths=[str(private)]) if key == _KEY else _served(private)
    ws = private.parent / "ws"
    assert confine.config_refusal(cfg, "full", ws) is None
    config, state = paths.private_dirs()
    assert _warned(cfg, ws) == [
        _private_moves(private / ".config", config, private, key),
        _private_moves(private / ".local", state, private, key),
    ]


@pytest.mark.parametrize("key", [_KEY, "mcp.servers.notes.sandbox.extra_write_paths"])
def test_a_grant_behind_a_link_in_a_system_folder_is_named_as_configured(
    private: pathlib.Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """The jail has the grant at the path it leads to, which no key lists."""
    usr, ws = private.parent / "usr", private.parent / "ws"
    usr.mkdir()
    entry = usr / "local"
    entry.symlink_to(private, target_is_directory=True)
    link_env.system_links(monkeypatch, entry)
    monkeypatch.setattr(tool_paths, "SYSTEM_BINDS", (usr,))
    cfg = _cfg(extra_write_paths=[str(entry)]) if key == _KEY else _served(entry)
    config, state = paths.private_dirs()
    assert _warned(cfg, ws) == [
        _private_moves(private / ".config", config, entry, key),
        _private_moves(private / ".local", state, entry, key),
    ]
    if key == _KEY:
        said = confine.check_write_grants_outside_git_dir(cfg, ws, private)
        assert said is not None
        assert said.startswith(f"{key} entry {entry} lies inside the repository git dir {private},")


def test_a_private_folder_that_keeps_its_name_draws_no_warning(private: pathlib.Path) -> None:
    ws = private.parent / "ws"
    above = [str(private / ".config"), str(private / ".local/state")]
    assert _warned(_cfg(extra_write_paths=above), ws) == []
    assert _warned(_cfg(extra_read_paths=[str(private)]), ws) == []
    home = _cfg(extra_write_paths=[str(private)])
    assert _warned(home, ws, "none") == []
    assert not [line for line in _warned(home, ws, "partial") if "rename" in line]


def test_a_private_folder_behind_a_link_in_a_write_grant_warns_of_the_link(
    disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed link decides what a later run takes as its config folder."""
    you, real = disk / "you", disk / "dotfiles/agent6"
    real.mkdir(parents=True)
    (you / ".config").mkdir()
    link = you / ".config/agent6"
    link.symlink_to(real)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(link.parent))
    # Once for the folder and the grant, also where the grant lets commands move what it leads to.
    for grant, target in ((link.parent, real), (you, you / "data/keys/agent6")):
        link.unlink()
        link.symlink_to(target)
        target.mkdir(exist_ok=True)
        assert _warned(_cfg(extra_write_paths=[str(grant)]), disk / "ws") == [
            f"jailed commands can change the link {link} -> {target}, because it sits inside"
            f" {grant} ({_KEY}). A later run would then take what the link leads to as agent6's"
            f" folder. Grant the folders below {grant} that commands write."
        ]


_VARIABLES = ("XDG_CONFIG_HOME", "XDG_STATE_HOME")
# Each `sandbox.isolation` that names a level, with what a start resolves it to.
_LEVELS: dict[str, kinds.IsolationLevel] = {
    "full": "full",
    "partial": "partial",
    "none": "none",
    "container": "none",
}


def _through(
    ws: pathlib.Path,
    link: pathlib.Path,
    target: pathlib.Path,
    variable: str,
    level: kinds.IsolationLevel = "full",
) -> str:
    commands = "commands" if level == "none" else "jailed commands"
    return (
        f"{commands} can change the link {link} -> {target}, because it sits inside the"
        f" workspace {ws}. A later run would then take what the link leads to as agent6's folder."
        f" Set {variable} to a path that does not go through the workspace."
    )


@pytest.mark.parametrize("isolation", _LEVELS)
@pytest.mark.parametrize("variable", _VARIABLES)
@pytest.mark.parametrize("at", ["dot", "conf/dot", "dot/agent6"])
def test_a_private_folder_behind_a_link_in_the_workspace_warns_once_at_every_level(
    disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch, variable: str, at: str, isolation: str
) -> None:
    """Below `full` the start said nothing, and a command could choose what a later run loads."""
    ws, dotfiles = disk / "ws", disk / "dotfiles"
    (dotfiles / "agent6").mkdir(parents=True)
    link = ws / at
    own = link.name == "agent6"
    link.parent.mkdir(exist_ok=True)
    target = dotfiles / "agent6" if own else dotfiles
    link.symlink_to(target, target_is_directory=True)
    monkeypatch.setenv(variable, str(link.parent if own else link))
    cfg, level = _cfg(isolation=isolation), _LEVELS[isolation]
    assert confine.config_refusal(cfg, level, ws) is None
    assert _warned(cfg, ws, level) == [_through(ws, link, target, variable, level)]
    # The advice works.
    monkeypatch.setenv(variable, str(dotfiles))
    assert _warned(cfg, ws, level) == []


def test_both_private_folders_behind_one_link_in_the_workspace_warn_beside_a_grant(
    disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each line names a cause of its own: the workspace, and a grant that holds the link too."""
    ws, dotfiles = disk / "ws", disk / "dotfiles"
    dotfiles.mkdir()
    link = ws / "dot"
    link.symlink_to(dotfiles, target_is_directory=True)
    for variable in _VARIABLES:
        monkeypatch.setenv(variable, str(link))
    granted = (
        f"jailed commands can change the link {link} -> {dotfiles}, because it sits inside {disk}"
        f" ({_KEY}). A later run would then take what the link leads to as agent6's folder. Grant"
        f" the folders below {disk} that commands write."
    )
    said = _warned(_cfg(extra_write_paths=[str(disk)], protect_git="off"), ws)
    assert [line for line in said if "can change the link" in line] == [
        line
        for variable in _VARIABLES
        for line in (_through(ws, link, dotfiles, variable), granted)
    ]


def test_a_link_that_a_mount_keeps_from_commands_warns_only_below_full(
    disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`full` binds `.git` read-only and masks a hidden folder, and no other level does."""
    ws, dotfiles = disk / "ws", disk / "dotfiles"
    dotfiles.mkdir()
    (ws / ".git").mkdir()
    for folder, hidden, isolations in (
        (".git", (), tuple(_LEVELS)),
        # `partial` and `container` refuse a start that hides a folder of the workspace.
        ("conf", (str(ws / "conf"),), ("full", "none")),
    ):
        link = ws / folder / "dot"
        link.symlink_to(dotfiles, target_is_directory=True)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(link))
        for isolation in isolations:
            level = _LEVELS[isolation]
            warned = _warned(_cfg(isolation=isolation, hide_paths=hidden), ws, level)
            said = _through(ws, link, dotfiles, "XDG_CONFIG_HOME", level)
            assert warned == ([] if isolation == "full" else [said]), (folder, isolation)


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_link_outside_the_workspace_draws_no_warning(
    disk: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: str
) -> None:
    """A config folder behind a link of the home, as a dotfiles manager makes it."""
    (disk / "dotfiles").mkdir()
    (disk / "dot").symlink_to(disk / "dotfiles", target_is_directory=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(disk / "dot"))
    assert _warned(_cfg(isolation=isolation), disk / "ws", _LEVELS[isolation]) == []


@pytest.mark.parametrize("key", [_KEY, "mcp.servers.notes.sandbox.extra_write_paths"])
def test_a_grant_that_lets_commands_move_the_workspace_defeats_git_protection(
    disk: pathlib.Path, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command put another `.git` where the workspace was, and git on the host used it."""
    you, folder = disk / "you", disk / "you/a"
    below, beside = folder / "ws", you / "data"
    entry = disk / "alias"
    entry.symlink_to(you, target_is_directory=True)
    link_env.system_links(monkeypatch, entry)
    for word in ("auto", "on"):
        cfg = _granting(key, entry, protect_git=word)
        assert confine.config_refusal(cfg, "full", below) == (
            f"sandbox.protect_git = '{word}' requires a workspace that commands cannot move, but"
            f" {key} entry {entry} holds it below a folder that commands can rename: {folder}."
            f" Grant the folders below {entry} that commands write, or set sandbox.protect_git ="
            " 'off' to let commands write .git."
        )
        # Directly below the grant the workspace is a mount, which no command renames.
        assert confine.config_refusal(cfg, "full", beside) is None
        assert _warned(cfg, beside) == []
    auto = _granting(key, entry)
    assert _warned(auto, below) == []
    model = auto.model_dump(mode="python")
    model["git"]["control"] = "model"
    for silent in (
        _granting(key, entry, protect_git="off"),
        config_model.Config.model_validate(model),
    ):
        assert confine.config_refusal(silent, "full", below) is None
        assert _warned(silent, below) == []
    on = _granting(key, entry, protect_git="on", isolation="partial")
    said = confine.check_protect_git_support(on, "partial", below)
    assert said is not None and "to bind-remount .git" in said


def _git(cwd: pathlib.Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


@pytest.fixture
def repository(disk: pathlib.Path, home_outside_tmp: None) -> pathlib.Path:
    """Make a repository two levels below `you`, with one commit."""
    repo = disk / "you/a/repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "first")
    return repo


def _elsewhere(
    repo: pathlib.Path, checkout: pathlib.Path, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Make a checkout of the repository as a linked worktree, a session's clone or a child's."""
    if kind == "linked worktree":
        _git(repo, "worktree", "add", "-q", "--detach", str(checkout))
        return
    _git(repo.parent, "clone", "-q", str(repo), str(checkout))
    if kind == "session clone":
        (checkout / ".git" / paths.SESSION_CLONE_ORIGIN).write_text(f"{repo}\n", encoding="utf-8")
        record = paths.session_clone_record(repo, checkout)
        record.parent.mkdir(parents=True, exist_ok=True)
        record.touch()
        return
    launched = child_launch.ChildLaunch(
        worktree=checkout,
        record_state=paths.state_dir(repo),
        repository=repo,
        session_id="co-p1-l1",
        task="work",
        standing_dir=None,
        config=checkout.parent / "config.toml",
        settings=kinds.ModelSettings(kinds.ModelRoute("p", "m")),
        driver_role="worker",
        parent="co",
        group="co-p1",
        number=1,
    )
    file = child_launch.write(checkout.parent / "launch", launched)
    monkeypatch.setenv(child_launch.ENV, str(file))


_KINDS = ("linked worktree", "session clone", "child")
_CHECKOUT = "this session's checkout"
_COVERED = f"the repository of {_CHECKOUT}"
# What a command could change with a write on a checkout, and with one in a git dir.
_ALL_OF_IT = "its files and its .git, which git on this host uses"
_READ_THERE = "what git on this host reads there"
_TO_OFF = ", or set sandbox.protect_git = 'off' to let commands write .git"


def _covers(warned: list[str]) -> list[str]:
    return [line for line in warned if _CHECKOUT in line]


def _covering(
    key: str, grant: pathlib.Path, path: pathlib.Path, called: str, change: str
) -> tuple[str, str]:
    """Return the reason to refuse and the partial warning of a grant that covers a path."""
    advice = f"Grant the folders below {grant} that commands write"
    return (
        f"{key} entry {grant} covers {path}, {called}. {advice}",
        f"jailed commands can write {path}, {called}, because {grant} ({key}) covers it. A command"
        f" could change {change}. {advice}.",
    )


def _within(key: str, grant: pathlib.Path, path: pathlib.Path, called: str) -> tuple[str, str]:
    """Return the reason to refuse and the partial warning of a grant in a path that git reads."""
    return (
        f"{key} entry {grant} lets commands write in {path}, {called}. Remove the entry",
        f"jailed commands can write in {path}, {called}, because of {grant} ({key}). A command"
        f" could change {_READ_THERE}. Remove the entry.",
    )


def _repository_refusal(word: str, reason: str, *, to_off: bool = True) -> str:
    """Return the refusal, with the step to `off` where a session can start with it."""
    return (
        f"sandbox.protect_git = '{word}' requires a repository that commands cannot write, but"
        f" {reason}{_TO_OFF if to_off else ''}."
    )


def _all_warned(cfg: config_model.Config, root: pathlib.Path, level: Any) -> list[str]:
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    confine.warn_sandbox_gaps(level, _FULL_HOST, cfg, root=root, reporter=reporter)
    return [line.removeprefix("[agent6] WARNING: ") for line in said]


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("at", ["you/a", "you", "you/a/repo"])
@pytest.mark.parametrize("key", [_KEY, "mcp.servers.notes.sandbox.extra_write_paths"])
def test_a_write_grant_that_covers_the_repository_of_a_checkout_elsewhere_follows_protect_git(
    disk: pathlib.Path,
    repository: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    at: str,
    key: str,
) -> None:
    """Commands could write all of the repository, `.git` included, and nothing said so."""
    checkout, grant = disk / "trees/one", disk / at
    checkout.parent.mkdir()
    _elsewhere(repository, checkout, kind, monkeypatch)

    said = _covering(key, grant, repository, _COVERED, _ALL_OF_IT)
    _follows_protect_git(key, grant, checkout, *said)
    # Below `full` the word refuses for the level, as before.
    cfg = _granting(key, grant, protect_git="on", isolation="partial")
    reason = confine.check_protect_git_support(cfg, "partial", checkout)
    assert reason is not None and "to bind-remount .git" in reason


def _granting(key: str, grant: pathlib.Path, **sandbox: Any) -> config_model.Config:
    """Return a config whose one write grant stands under the key."""
    if key == _KEY:
        return _cfg(extra_write_paths=[str(grant)], **sandbox)
    return _served(grant, **sandbox)


def _follows_protect_git(
    key: str,
    grant: pathlib.Path,
    root: pathlib.Path,
    reason: str,
    warned: str,
    *,
    to_off: bool = True,
) -> None:
    """Check what a start in the workspace says of the grant under each `protect_git`."""
    for word in ("auto", "on"):
        cfg = _granting(key, grant, protect_git=word)
        refused = _repository_refusal(word, reason, to_off=to_off)
        assert confine.config_refusal(cfg, "full", root) == refused
    auto = _granting(key, grant)
    assert _covers(_all_warned(auto, root, "full")) == []
    partial = _granting(key, grant, isolation="partial")
    assert confine.config_refusal(partial, "partial", root) is None
    assert _covers(_all_warned(partial, root, "partial")) == [warned]
    assert _covers(_all_warned(_granting(key, grant, isolation="none"), root, "none")) == []
    # Without `.git` to protect nothing is said.
    model = auto.model_dump(mode="python")
    model["git"]["control"] = "model"
    off = _granting(key, grant, protect_git="off")
    for silent in (off, config_model.Config.model_validate(model)):
        assert confine.config_refusal(silent, "full", root) is None
        assert _covers(_all_warned(silent, root, "full")) == []


@pytest.mark.parametrize("key", [_KEY, "mcp.servers.notes.sandbox.extra_write_paths"])
def test_a_write_grant_that_covers_the_repository_of_a_subfolder_follows_protect_git(
    disk: pathlib.Path, repository: pathlib.Path, key: str
) -> None:
    """The start took the subfolder for the repository: `on` started, and `auto` said nothing."""
    root, above = repository / "build", disk / "you/a"
    root.mkdir()

    said = _covering(key, repository, repository, _COVERED, _ALL_OF_IT)
    _follows_protect_git(key, repository, root, *said)
    _refuses_move_first(key, above, root)
    warned = _covering(key, above, repository, _COVERED, _ALL_OF_IT)[1]
    partial = _granting(key, above, isolation="partial")
    assert _covers(_all_warned(partial, root, "partial")) == [warned]


def _refuses_move_first(key: str, grant: pathlib.Path, root: pathlib.Path) -> None:
    """A grant that covers the checkout also lets commands move a folder above the workspace."""
    for word in ("auto", "on"):
        said = confine.config_refusal(_granting(key, grant, protect_git=word), "full", root)
        moves = f"sandbox.protect_git = '{word}' requires a workspace that commands cannot move"
        assert said is not None and said.startswith(moves)


@pytest.mark.parametrize("kind", [*_KINDS, "subfolder"])
@pytest.mark.parametrize("at", [".git", ".git/objects"])
@pytest.mark.parametrize("key", [_KEY, "mcp.servers.notes.sandbox.extra_write_paths"])
def test_a_write_grant_in_the_git_dir_of_the_repository_follows_protect_git(
    disk: pathlib.Path,
    repository: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    at: str,
    key: str,
) -> None:
    """Such a grant covers no repository, so `on` started, and `auto` said nothing."""
    root, git_dir, grant = disk / "trees/one", repository / ".git", repository / at
    if kind == "subfolder":
        root = repository / "build"
        root.mkdir()
    else:
        root.parent.mkdir()
        _elsewhere(repository, root, kind, monkeypatch)
    reason, warned = _within(key, grant, git_dir, f"the git dir of {_COVERED}")
    if kind == "linked worktree":
        # An entry of `sandbox` refuses under every word, a server's grant follows the word.
        for word in ("auto", "off", "on"):
            cfg = _granting(key, grant, protect_git=word)
            expected = None if word == "off" else _repository_refusal(word, reason)
            if key == _KEY:
                expected = linked_worktree_env.refused(grant, git_dir)
            for recorded in (None, git_dir):
                assert (
                    confine.config_refusal(cfg, "full", root, worktree_git_dir=recorded) == expected
                )
        if key == _KEY:
            return
    _follows_protect_git(key, grant, root, reason, warned)


@pytest.mark.parametrize(
    ("kind", "at"),
    [
        *((kind, at) for kind in _KINDS for at in (".", ".git")),
        ("child", ".git/objects"),
        ("session clone", ".git/objects"),
    ],
)
@pytest.mark.parametrize("key", [_KEY, "mcp.servers.notes.sandbox.extra_write_paths"])
def test_a_write_grant_on_the_checkout_of_a_subfolder_follows_protect_git(
    disk: pathlib.Path,
    repository: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    at: str,
    key: str,
) -> None:
    """The start judged the repository alone: a command could point the checkout at another one."""
    checkout, above = disk / "trees/one", disk / "trees"
    above.mkdir()
    _elsewhere(repository, checkout, kind, monkeypatch)
    root, grant = checkout / "build", checkout / at
    root.mkdir()
    if at == ".":
        refused, warned = _covering(key, grant, checkout, _CHECKOUT, _ALL_OF_IT)
    else:
        noun = ".git file" if kind == "linked worktree" else "git dir"
        refused, warned = _within(key, grant, checkout / ".git", f"the {noun} of {_CHECKOUT}")
    _follows_protect_git(key, grant, root, refused, warned)
    _refuses_move_first(key, above, root)
    # A grant that covers both is named for each, the checkout first.
    partial = _granting(key, disk, isolation="partial")
    assert _covers(_all_warned(partial, root, "partial")) == [
        _covering(key, disk, path, called, _ALL_OF_IT)[1]
        for path, called in ((checkout, _CHECKOUT), (repository, _COVERED))
    ]


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("word", ["auto", "on"])
def test_a_grant_that_reaches_no_git_of_a_subfolder_starts_without_a_warning(
    disk: pathlib.Path,
    repository: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    word: str,
) -> None:
    """A folder beside the workspace, one in it, a read grant, and a server that is off."""
    checkout = disk / "trees/one"
    checkout.parent.mkdir()
    _elsewhere(repository, checkout, kind, monkeypatch)
    root = checkout / "build"
    root.mkdir()
    off = _served(checkout, protect_git=word).model_dump(mode="python")
    off["mcp"]["servers"]["notes"]["enabled"] = False
    for cfg in (
        _cfg(extra_write_paths=[str(checkout / "docs")], protect_git=word),
        _cfg(extra_write_paths=[str(root / "out")], protect_git=word),
        _cfg(extra_read_paths=[str(checkout)], protect_git=word),
        config_model.Config.model_validate(off),
    ):
        assert confine.config_refusal(cfg, "full", root) is None
        assert _covers(_all_warned(cfg, root, "full")) == []


def test_a_clone_marker_alone_leaves_the_clone_its_own_repository(
    disk: pathlib.Path, repository: pathlib.Path
) -> None:
    """Anyone can write the marker: only the repository's own record makes it the clone's origin."""
    clone, root = disk / "trees/one", disk / "trees/one/build"
    _git(disk, "clone", "-q", str(repository), str(clone))
    (clone / ".git" / paths.SESSION_CLONE_ORIGIN).write_text(f"{repository}\n", encoding="utf-8")
    root.mkdir()
    named = _cfg(extra_write_paths=[str(repository)], protect_git="on")
    assert confine.config_refusal(named, "full", root) is None
    assert _covers(_all_warned(named, root, "full")) == []
    refused, warned = _covering(_KEY, clone, clone, _COVERED, _ALL_OF_IT)
    _follows_protect_git(_KEY, clone, root, refused, warned)


_BARE = "linked worktree of a bare repository"
# Its `.git` is a file that names no linked worktree.
_NO_WORKTREE = ("absolute git file", "relative git file", "submodule")
_APART = (*_NO_WORKTREE, _BARE, "link")


def _apart(repo: pathlib.Path, disk: pathlib.Path, kind: str) -> tuple[pathlib.Path, pathlib.Path]:
    """Make a checkout whose git dir lies elsewhere, both as git makes them; return the two."""
    tree, git_dir = disk / "super/tree", disk / "store/one.git"
    for folder in (tree.parent, git_dir.parent / "other"):
        folder.mkdir(parents=True)
    if kind == "submodule":
        _git(tree.parent, "init", "-q", "-b", "main")
        file = ("-c", "protocol.file.allow=always")
        _git(tree.parent, *file, "submodule", "add", "-q", str(repo), tree.name)
        return tree, tree.parent / ".git/modules" / tree.name
    if kind == _BARE:
        _git(disk, "clone", "-q", "--bare", str(repo), str(git_dir))
        _git(disk, "--git-dir", str(git_dir), "worktree", "add", "-q", "--detach", str(tree))
        return tree, git_dir
    _git(disk, "init", "-q", "-b", "main", "--separate-git-dir", str(git_dir), str(tree))
    pointer = tree / ".git"
    if kind == "relative git file":
        pointer.write_text("gitdir: ../../store/one.git\n", encoding="utf-8")
    elif kind == "link":
        pointer.unlink()
        pointer.symlink_to(git_dir)
    return tree, git_dir


@pytest.mark.parametrize("kind", _APART)
@pytest.mark.parametrize("folder", [".", "build"])
@pytest.mark.parametrize("reach", ["in the git dir", "around it", "moves the workspace"])
def test_a_refused_grant_advises_off_only_where_a_session_can_start_with_it(
    disk: pathlib.Path, repository: pathlib.Path, kind: str, folder: str, reach: str
) -> None:
    """In a submodule `off` led to a second refusal, whose advice was to set `auto` again."""
    tree, git_dir = _apart(repository, disk, kind)
    root = tree / folder
    root.mkdir(exist_ok=True)
    controls = target_policy.effective_controls(_cfg(protect_git="off"), "full")
    linked = paths.linked_worktree_git_dir(root)
    starts = session_runtime.git_file_refusal(root, controls, linked) is None
    assert starts is (folder == "build" or kind not in _NO_WORKTREE)
    grant = {"in the git dir": git_dir, "around it": git_dir.parent}.get(reach, disk)
    step = f"Grant the folders below {grant} that commands write"
    if grant == git_dir:
        step = "Remove the entry"
    for word in ("auto", "on"):
        said = confine.config_refusal(_served(grant, protect_git=word), "full", root)
        assert said is not None and said.endswith(f". {step}{_TO_OFF if starts else ''}."), said
        assert ("a workspace that commands cannot move" in said) is (grant == disk)


@pytest.mark.parametrize("kind", _APART)
@pytest.mark.parametrize("at", [".", "objects"])
@pytest.mark.parametrize("folder", [".", "build"])
@pytest.mark.parametrize("key", [_KEY, "mcp.servers.notes.sandbox.extra_write_paths"])
def test_a_write_grant_in_a_git_dir_elsewhere_follows_protect_git(
    disk: pathlib.Path, repository: pathlib.Path, kind: str, at: str, folder: str, key: str
) -> None:
    """The start took `.git` for the git dir, whatever it named, and said nothing of the real one.

    A file of git's makes no linked worktree: only the entry in a bare repository, of which the
    checkout is one, refuses under every word.
    """
    tree, git_dir = _apart(repository, disk, kind)
    root, grant = tree / folder, git_dir / at
    root.mkdir(exist_ok=True)
    if kind == _BARE and key == _KEY:
        said = linked_worktree_env.refused(grant, git_dir)
        for word in ("auto", "off", "on"):
            cfg = _granting(key, grant, protect_git=word)
            assert confine.config_refusal(cfg, "full", root) == said
        return
    said = _within(key, grant, git_dir, f"the git dir of {_COVERED}")
    to_off = folder == "build" or kind not in _NO_WORKTREE
    _follows_protect_git(key, grant, root, *said, to_off=to_off)


@pytest.mark.parametrize(
    ("kind", "up"), [*((kind, 0) for kind in _APART), ("submodule", 1), ("submodule", 2)]
)
@pytest.mark.parametrize("folder", [".", "build"])
@pytest.mark.parametrize("key", [_KEY, "mcp.servers.notes.sandbox.extra_write_paths"])
def test_a_write_grant_that_covers_a_git_dir_elsewhere_follows_protect_git(
    disk: pathlib.Path, repository: pathlib.Path, kind: str, up: int, folder: str, key: str
) -> None:
    """Only a grant in the git dir was judged. The one around it lets commands write all of it."""
    tree, git_dir = _apart(repository, disk, kind)
    root, grant = tree / folder, git_dir.parents[up]
    root.mkdir(exist_ok=True)
    called = f"the git dir of {_COVERED}"
    if up == 2 and folder == "build":
        # The superproject also holds the submodule, below which commands can move the workspace.
        _refuses_move_first(key, grant, root)
        partial = _granting(key, grant, isolation="partial")
        warned = _covers(_all_warned(partial, root, "partial"))
        assert warned == [
            _covering(key, grant, tree, _COVERED, _ALL_OF_IT)[1],
            _covering(key, grant, git_dir, called, _READ_THERE)[1],
        ]
        return
    said = _covering(key, grant, git_dir, called, _READ_THERE)
    to_off = folder == "build" or kind not in _NO_WORKTREE
    _follows_protect_git(key, grant, root, *said, to_off=to_off)


def test_a_write_grant_around_the_git_dir_inside_a_checkout_follows_protect_git(
    disk: pathlib.Path, repository: pathlib.Path
) -> None:
    """A `.git` link can lead to a deeper folder, which a grant covers without the checkout."""
    root, git_dir = repository / "build", repository / "store/git"
    root.mkdir()
    git_dir.parent.mkdir()
    (repository / ".git").rename(git_dir)
    (repository / ".git").symlink_to(git_dir)
    said = _covering(_KEY, git_dir.parent, git_dir, f"the git dir of {_COVERED}", _READ_THERE)
    _follows_protect_git(_KEY, git_dir.parent, root, *said)
    # A grant of the checkout covers the git dir with it, and is named once.
    whole = _covering(_KEY, repository, repository, _COVERED, _ALL_OF_IT)
    _follows_protect_git(_KEY, repository, root, *whole)
    # A server's grant of the checkout does not stand for the commands' own grant of the git dir.
    server = "mcp.servers.notes.sandbox.extra_write_paths"
    both = _served(repository, extra_write_paths=[str(git_dir.parent)])
    whole = _covering(server, repository, repository, _COVERED, _ALL_OF_IT)
    assert confine.config_refusal(both, "full", root) == _repository_refusal("auto", whole[0])
    partial = _served(repository, extra_write_paths=[str(git_dir.parent)], isolation="partial")
    assert _covers(_all_warned(partial, root, "partial")) == [whole[1], said[1]]


@pytest.mark.parametrize("kind", _APART)
@pytest.mark.parametrize("word", ["auto", "on"])
def test_a_grant_that_reaches_no_git_dir_elsewhere_starts_without_a_warning(
    disk: pathlib.Path, repository: pathlib.Path, kind: str, word: str
) -> None:
    """A folder beside the git dir, a read grant of it, and a grant that agent6 drops."""
    tree, git_dir = _apart(repository, disk, kind)
    beside = git_dir.parent / "other"
    beside.mkdir(exist_ok=True)
    for grants in (
        {"extra_write_paths": [str(beside)]},
        {"extra_read_paths": [str(git_dir)]},
        {"extra_write_paths": [str(tree / ".git" if kind != "link" else tree / "docs")]},
    ):
        cfg = _cfg(protect_git=word, **grants)
        assert confine.config_refusal(cfg, "full", tree) is None, grants
        assert _covers(_all_warned(cfg, tree, "full")) == [], grants


@pytest.mark.parametrize("folder", [".", "build"])
def test_a_grant_that_covers_a_linked_worktree_of_a_bare_repository_calls_it_the_checkout(
    disk: pathlib.Path, repository: pathlib.Path, folder: str
) -> None:
    """No checkout of the repository exists to stand for it, and the worktree is not one."""
    tree, _git_dir = _apart(repository, disk, _BARE)
    root = tree / folder
    root.mkdir(exist_ok=True)
    if folder == ".":
        cfg = _cfg(extra_write_paths=[str(tree.parent)], protect_git="on")
        assert confine.config_refusal(cfg, "full", root) is None
        assert _covers(_all_warned(cfg, root, "full")) == []
        return
    _follows_protect_git(_KEY, tree, root, *_covering(_KEY, tree, tree, _CHECKOUT, _ALL_OF_IT))


@pytest.mark.parametrize("backend", ["git", "gitoxide"])
@pytest.mark.parametrize("kind", ["absolute git file", "relative git file", "submodule"])
def test_each_git_backend_finds_the_git_dir_that_a_git_file_names(
    disk: pathlib.Path, repository: pathlib.Path, kind: str, backend: Any
) -> None:
    """Under `gitoxide` agent6 starts no git, and an answer that only git gives ends the start."""
    if backend == "gitoxide" and not helper.HELPER.is_file():
        pytest.skip("the agent6-gitoxide helper is not built")
    tree, git_dir = _apart(repository, disk, kind)
    with git_policy.use(git_policy.GitPolicy(backend=backend)):
        assert git_read.separate_git_dir(tree) == git_dir
        said = confine.config_refusal(_granting(_KEY, git_dir, protect_git="on"), "full", tree)
        reason = _within(_KEY, git_dir, git_dir, f"the git dir of {_COVERED}")[0]
        assert said == _repository_refusal("on", reason, to_off=False)
        # A file that names no git dir leaves nothing to judge.
        (tree / ".git").write_text(f"gitdir: {disk / 'nowhere'}\n", encoding="utf-8")
        assert git_read.separate_git_dir(tree) is None
        gone = _granting(_KEY, disk / "nowhere", protect_git="on")
        assert confine.config_refusal(gone, "full", tree) is None


@pytest.mark.parametrize("line", ["[core]\n\tworktree = /usr\n", "[core\n"])
def test_a_config_that_a_command_wrote_does_not_hide_a_git_dir_elsewhere(
    disk: pathlib.Path, repository: pathlib.Path, line: str
) -> None:
    """With `core.worktree` elsewhere, or a line git cannot read, agent6's git answers nothing."""
    tree, git_dir = _apart(repository, disk, "absolute git file")
    with (git_dir / "config").open("a", encoding="utf-8") as config:
        config.write(line)
    said = confine.config_refusal(_granting(_KEY, git_dir, protect_git="on"), "full", tree)
    reason = _within(_KEY, git_dir, git_dir, f"the git dir of {_COVERED}")[0]
    assert said == _repository_refusal("on", reason, to_off=False)


def test_a_grant_in_the_git_dir_behind_a_clone_of_a_linked_worktree_follows_protect_git(
    disk: pathlib.Path, repository: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run --worktree` in a linked worktree clones it, and the clone's origin has a `.git` file."""
    linked, clone = disk / "trees/linked", disk / "trees/one"
    linked.parent.mkdir()
    _elsewhere(repository, linked, "linked worktree", monkeypatch)
    _elsewhere(linked, clone, "session clone", monkeypatch)
    for path, called in (
        (repository / ".git", f"the git dir of {_COVERED}"),
        (linked / ".git", f"the .git file of {_COVERED}"),
    ):
        _follows_protect_git(_KEY, path, clone, *_within(_KEY, path, path, called))
    git_dir = repository / ".git", f"the git dir of {_COVERED}"
    said = _covering(_KEY, repository, *git_dir, _READ_THERE)
    _follows_protect_git(_KEY, repository, clone, *said)


def test_a_rewritten_git_file_does_not_choose_the_git_dir_that_a_start_judges(
    disk: pathlib.Path, repository: pathlib.Path
) -> None:
    """Commands can write the file at `partial`: a recorded git dir stands, whatever it names."""
    checkout, git_dir, other = disk / "trees/one", repository / ".git", disk / "you/data"
    checkout.parent.mkdir()
    _git(repository, "worktree", "add", "-q", "--detach", str(checkout))
    planted = disk / "planted"
    planted.mkdir()
    (planted / "commondir").write_text(f"{other}\n", encoding="utf-8")
    (checkout / ".git").write_text(f"gitdir: {planted}\n", encoding="utf-8")
    kept, named = git_dir / "objects", other / "keys"
    # The one that the session recorded, then the one in the checkout's own record.
    for recorded in (git_dir, None):
        if recorded is None:
            paths.write_git_exposure(checkout, paths.GitExposure("partial", git_dir))
        for grant, said in ((kept, linked_worktree_env.refused(kept, git_dir)), (named, None)):
            cfg = _cfg(extra_write_paths=[str(grant)])
            assert confine.check_write_grants_outside_git_dir(cfg, checkout, recorded) == said
        key = "mcp.servers.notes.sandbox.extra_write_paths"
        reason = _within(key, kept, git_dir, f"the git dir of {_COVERED}")[0]
        for word in ("auto", "on"):
            for grant, said in ((kept, _repository_refusal(word, reason)), (named, None)):
                cfg = _served(grant, protect_git=word)
                assert confine.check_protect_git_support(cfg, "full", checkout, recorded) == said


def test_a_grant_that_covers_the_repository_is_named_before_those_in_a_linked_git_dir(
    disk: pathlib.Path, repository: pathlib.Path
) -> None:
    """The entries of `sandbox` stand first among the grants, and only the server's covers it."""
    root, git_dir = repository / "build", disk / "store"
    root.mkdir()
    (repository / ".git").rename(git_dir)
    (repository / ".git").symlink_to(git_dir)
    inside = [str(git_dir / name) for name in ("refs", "objects")]
    partial = _served(repository, extra_write_paths=inside, isolation="partial")
    warned = _covers(_all_warned(partial, root, "partial"))
    of_git_dir = f"jailed commands can write in {git_dir}, the git dir of {_COVERED}, because of"
    starts = [
        f"jailed commands can write {repository}, {_COVERED}, because {repository} (",
        *(f"{of_git_dir} {path} (" for path in inside),
    ]
    assert len(warned) == len(starts) and all(map(str.startswith, warned, starts)), warned
    for word in ("auto", "on"):
        cfg = _served(repository, extra_write_paths=inside, protect_git=word)
        said = confine.config_refusal(cfg, "full", root)
        assert said is not None and f" entry {repository} covers {repository}, " in said


@pytest.mark.parametrize("word", ["auto", "on"])
def test_a_grant_covering_an_external_git_dir_is_named_before_one_inside_it(
    disk: pathlib.Path, repository: pathlib.Path, word: str
) -> None:
    """The command jail's narrower grant came first even when a server could replace the dir."""
    tree, git_dir = _apart(repository, disk, "absolute git file")
    grant = git_dir.parent
    cfg = _served(grant, extra_write_paths=[str(git_dir / "objects")], protect_git=word)
    key = "mcp.servers.notes.sandbox.extra_write_paths"
    reason, _ = _covering(key, grant, git_dir, f"the git dir of {_COVERED}", _READ_THERE)
    refused = _repository_refusal(word, reason, to_off=False)
    assert confine.config_refusal(cfg, "full", tree) == refused


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("word", ["auto", "on"])
def test_a_repository_that_no_write_grant_covers_starts_without_a_warning(
    disk: pathlib.Path,
    repository: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    word: str,
) -> None:
    """A grant beside the repository, as the advice says, one inside it, and a read grant."""
    checkout = disk / "trees/one"
    checkout.parent.mkdir()
    _elsewhere(repository, checkout, kind, monkeypatch)
    (repository / "build").mkdir()
    beside = _cfg(extra_write_paths=[str(disk / "you/data")], protect_git=word)
    inside = _cfg(extra_write_paths=[str(repository / "build")], protect_git=word)
    read = _cfg(extra_read_paths=[str(disk / "you")], protect_git=word)
    for cfg in (beside, inside, read):
        assert confine.config_refusal(cfg, "full", checkout) is None
        assert _covers(_all_warned(cfg, checkout, "full")) == []
    # In the repository itself its commands write the workspace anyway, a mount that none renames.
    # The jail protects its `.git`, and drops a grant of it.
    monkeypatch.delenv(child_launch.ENV, raising=False)
    for at in ("you/a", "you/a/repo", "you/a/repo/.git"):
        own = _cfg(extra_write_paths=[str(disk / at)], protect_git=word)
        assert confine.config_refusal(own, "full", repository) is None
        assert _covers(_all_warned(own, repository, "full")) == []


_OWN_KINDS = ("linked worktree", "session clone")


def _copied(cfg: config_model.Config, repo: pathlib.Path, to: pathlib.Path) -> config_model.Config:
    """Return the config that a run in a checkout of its own gets."""
    return cfg.with_hidden_in_checkout(repo, to)


@pytest.mark.parametrize("kind", _OWN_KINDS)
@pytest.mark.parametrize("key", [_KEY, "mcp.servers.notes.sandbox.extra_write_paths"])
def test_a_copied_entry_below_a_grant_names_the_entry_the_checkout_and_the_grant(
    disk: pathlib.Path,
    repository: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    key: str,
) -> None:
    """The refusal named a path that nobody wrote, and said to keep it outside the cache."""
    cache, checkout = disk / "cache", disk / "cache/agent6/worktrees/one"
    checkout.parent.mkdir(parents=True)
    (repository / ".env").touch()
    _elsewhere(repository, checkout, kind, monkeypatch)
    entry = str(repository / ".env")

    def cfg(grant: pathlib.Path) -> config_model.Config:
        if key == _KEY:
            return _cfg(extra_write_paths=[str(grant)], hide_paths=[entry])
        return _served(grant, hide_paths=[entry])

    assert _refusal(_copied(cfg(cache), repository, checkout), checkout) == (
        f"sandbox.hide_paths entry {entry} also covers this session's checkout, but its copy"
        f" {checkout / '.env'} lies below a folder that commands can rename: {cache / 'agent6'}. A"
        f" renamed folder would show the copy under a new name. Grant the folders below {cache}"
        f" ({key}) that commands write."
    )
    # The step works. In the repository itself nothing covers the entry.
    (cache / "uv").mkdir()
    assert _refusal(_copied(cfg(cache / "uv"), repository, checkout), checkout) is None
    assert _refusal(cfg(cache), repository) is None


@pytest.mark.usefixtures("home_outside_tmp")
@pytest.mark.parametrize("kind", _OWN_KINDS)
@pytest.mark.parametrize(("name", "what"), [("app.env", "file"), ("held", "folder")])
def test_a_copied_entry_deep_in_the_checkout_gets_the_advice_of_the_repository(
    disk: pathlib.Path,
    repository: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    name: str,
    what: str,
) -> None:
    """No grant is to blame: a command can rename the folder in any workspace."""
    checkout = disk / "trees/one"
    checkout.parent.mkdir()
    _elsewhere(repository, checkout, kind, monkeypatch)
    entry = repository / "conf/keys" / name
    copy = checkout / "conf/keys" / name
    for place in (entry, copy):
        place.parent.mkdir(parents=True)
        place.mkdir() if what == "folder" else place.touch()
    cfg = _copied(_cfg(hide_paths=[str(entry)]), repository, checkout)
    advice = f"Set the entry to {repository / 'conf'}, or keep the {what} outside {repository}."
    assert _refusal(cfg, checkout) == (
        f"sandbox.hide_paths entry {entry} also covers this session's checkout, but its copy"
        f" {copy} lies below a folder that commands can rename: {checkout / 'conf'}. A renamed"
        f" folder would show the copy under a new name. {advice}"
    )
    assert confine.check_hide_paths_support(cfg, "partial", checkout) == (
        f"sandbox.hide_paths entry {entry} also covers this session's checkout, and its copy"
        f" {copy} overlaps {str(checkout)!r} (the workspace). Hiding a path that overlaps a grant"
        " requires sandbox.isolation = 'full', but this run resolved to 'partial'. Set"
        " sandbox.isolation = 'full', drop the entry, or move one of the two."
    )
    # The step works, in the checkout and in the repository, whose own refusal gives it too.
    better = _cfg(hide_paths=[str(repository / "conf")])
    assert _refusal(_copied(better, repository, checkout), checkout) is None
    assert _refusal(better, repository) is None
    said = _refusal(_cfg(hide_paths=[str(entry)]), repository)
    assert said == _entry_refused(entry, repository / "conf", advice)


@pytest.mark.parametrize("kind", _OWN_KINDS)
def test_an_entry_of_the_operators_in_a_checkout_elsewhere_is_no_copy(
    disk: pathlib.Path, repository: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """No other entry repeats it, so it is named as written."""
    checkout = disk / "trees/one"
    checkout.parent.mkdir()
    _elsewhere(repository, checkout, kind, monkeypatch)
    entry, other = checkout / "conf/keys/app.env", disk / "you/data/app.env"
    advice = f"Set the entry to {checkout / 'conf'}, or keep the file outside {checkout}."
    said = _refusal(_cfg(hide_paths=[str(other), str(entry)]), checkout)
    assert said == _entry_refused(entry, checkout / "conf", advice)


def test_an_entry_in_the_repository_of_a_subfolder_is_no_copy(
    disk: pathlib.Path, repository: pathlib.Path
) -> None:
    """Its checkout is the repository, where no entry is hidden again, whatever another ends in."""
    root, folder = repository / "build", repository / "conf"
    root.mkdir()
    entry, other = folder / "keys/app.env", disk / "other/conf/keys/app.env"
    cfg = _cfg(extra_write_paths=[str(repository)], hide_paths=[str(other), str(entry)])
    advice = f"Set the entry to {folder}, or keep the file outside {repository}."
    assert _refusal(cfg, root) == _entry_refused(entry, folder, advice)
