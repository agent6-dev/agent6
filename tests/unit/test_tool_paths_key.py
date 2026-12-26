# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`sandbox.tool_paths`: the folders of programs a jail binds, named in the config.

No test here starts a jail. The levels are the config's.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from agent6 import kinds
from agent6.app import confine, reporter, sandbox_paths
from agent6.config import layer, sandbox_config, validation
from agent6.config import model as config_model
from agent6.sandbox import detect, tool_paths
from agent6.tools import policy, target_policy
from agent6.ui.cli import check_render
from agent6.viewmodel import config_view

_LEVELS = ("full", "partial")
_KEY = "sandbox.tool_paths"


def _cfg(level: str = "full", **sandbox: object) -> config_model.Config:
    return config_model.Config.model_validate({"sandbox": {"isolation": level, **sandbox}})


def _env() -> detect.Environment:
    return detect.Environment(
        in_container=False,
        container_signals=(),
        kernel=detect.KernelInfo(raw="6.14.0", major=6, minor=14),
        userns_supported=True,
        landlock_abi=6,
        seccomp_arch_supported=True,
        sandbox_available=True,
    )


@pytest.fixture
def home(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Make a home and a workspace of the test's own, with no fixed PATH folder of the host's."""
    home = tmp_path / "home" / "you"
    home.mkdir(parents=True)
    (tmp_path / "ws").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", tuple)
    # No folder of these tests lies in a region a session writes, wherever pytest keeps its files.
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    return home


def _own(folders: tuple[pathlib.Path, ...], home: pathlib.Path) -> list[pathlib.Path]:
    """Return the folders below the test's home: the host can have an `/opt/pipx` of its own."""
    return [folder for folder in folders if folder.is_relative_to(home)]


def test_the_default_is_where_uv_pipx_and_cargo_put_programs_and_usr_local() -> None:
    assert config_model.Config().sandbox.tool_paths == (
        "/opt/pipx",
        "/usr/local",
        "~/.cargo/bin",
        "~/.local/bin",
        "~/.local/share/pipx",
        "~/.local/share/uv/python",
        "~/.local/share/uv/tools",
    )
    assert list(sandbox_config.DEFAULT_TOOL_PATHS) == sorted(sandbox_config.DEFAULT_TOOL_PATHS)


@pytest.mark.parametrize(
    ("entry", "said"),
    [
        ("tools/bin", "sandbox.tool_paths must be absolute or start with '~': 'tools/bin'"),
        ("/opt/../etc", "sandbox.tool_paths must not contain '..': '/opt/../etc'"),
        ("~/../other", "sandbox.tool_paths must not contain '..': '~/../other'"),
        ("~agent6-no-such-user/bin", "  - sandbox.tool_paths: no user named in"),
    ],
)
def test_an_entry_the_load_refuses(tmp_path: pathlib.Path, entry: str, said: str) -> None:
    """An entry is absolute or starts with `~`, has no `..` and names a user that exists."""
    file = tmp_path / "config.toml"
    file.write_text(f"[sandbox]\ntool_paths = [{json.dumps(entry)}]\n", encoding="utf-8")
    with pytest.raises(validation.ConfigError) as refused:
        config_model.load_config(file)
    assert said in str(refused.value)


def test_an_entry_in_a_private_folder_is_refused_at_load(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool folder inside agent6's config folder would show `secrets.toml` to every jail."""
    private = tmp_path / "xdg" / "agent6"
    private.mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path))
    file = tmp_path / "config.toml"
    file.write_text('[sandbox]\ntool_paths = ["~/xdg/agent6/bin"]\n', encoding="utf-8")
    with pytest.raises(validation.ConfigError, match="agent6-private dir") as refused:
        config_model.load_config(file)
    assert "tool_paths" in str(refused.value)


def test_config_show_prints_the_list_with_its_origin(tmp_path: pathlib.Path) -> None:
    default = json.loads(config_view.render_show(layer.load_effective(tmp_path), as_json=True))
    assert (default[_KEY]["value"], default[_KEY]["source"]) == (
        list(sandbox_config.DEFAULT_TOOL_PATHS),
        "default",
    )
    file = tmp_path / "tools.toml"
    file.write_text('[sandbox]\ntool_paths = ["/srv/tools", "~/.local/bin"]\n', encoding="utf-8")
    shown = json.loads(
        config_view.render_show(layer.load_effective(tmp_path, (file,)), as_json=True)
    )
    assert (shown[_KEY]["value"], shown[_KEY]["source"]) == (
        ["/srv/tools", "~/.local/bin"],
        f"flag ({file})",
    )


@pytest.mark.parametrize("level", _LEVELS)
def test_a_jail_binds_each_entry_that_exists_and_the_file_tools_read_none(
    tmp_path: pathlib.Path,
    home: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    level: kinds.IsolationLevel,
) -> None:
    """An entry that does not exist has no grant, no row and no warning."""
    (home / ".local" / "bin").mkdir(parents=True)
    (home / ".cargo" / "bin").mkdir(parents=True)
    # A resolver file of the test's own: a host has several, and a jail without a network none.
    resolver = tmp_path / "resolv.conf"
    resolver.touch()
    monkeypatch.setattr(policy, "_HOST_NETWORK_FILES", (str(resolver),))
    cfg = _cfg(level)
    grants = policy.resolve_grants(cfg, tmp_path / "ws")
    bound = [home / ".cargo" / "bin", home / ".local" / "bin"]
    assert _own(tuple(path for path, _real in grants.tools), home) == bound
    assert (grants.read, grants.dropped, grants.stopped, grants.skipped) == ((), (), (), ())
    built = policy.jail_policy(tmp_path / "ws", cfg, level, ("true",), grants=grants)
    assert _own(built.tool_paths, home) == bound
    # No tool folder is a read grant. A `partial` jail is on the host's network, and reads the file.
    assert built.extra_ro_paths == ((resolver,) if level == "partial" else ())
    assert built.grant_sources == ()
    assert policy.workspace_for(cfg, tmp_path / "ws", grants=grants).read_roots == ()
    rows = [row.path for row in sandbox_paths._tool_rows(grants)]
    assert _own(tuple(rows), home) == bound
    said: list[str] = []
    output = reporter.Reporter(out=said.append, err=said.append)
    confine.warn_sandbox_gaps(level, _env(), cfg, root=tmp_path / "ws", reporter=output)
    assert not [line for line in said if "tool_paths" in line or ".local" in line]


@pytest.mark.usefixtures("home")
@pytest.mark.parametrize("level", _LEVELS)
def test_usr_local_as_a_folder_adds_a_row_and_nothing_to_the_jail(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], level: kinds.IsolationLevel
) -> None:
    """Every jail shows it with `/usr`, so the launcher is told nothing of it."""
    folder = pathlib.Path("/usr/local")
    if not policy.is_folder(folder):
        pytest.skip("/usr/local is no folder on this host")
    cfg, root = _cfg(level), tmp_path / "ws"
    grants = policy.resolve_grants(cfg, root)
    built = policy.jail_policy(root, cfg, level, ("true",), grants=grants)
    assert folder not in (
        *built.tool_paths,
        *(path for pair in built.grant_sources for path in pair),
    )
    ws = policy.workspace_for(cfg, root, grants=grants)
    rows = sandbox_paths.command_rows(cfg, ws, grants, level, None, 6)
    check_render.rows([row for row in rows if row.path == folder])
    assert capsys.readouterr().out == "    ro  tool     /usr/local  (sandbox.tool_paths)\n"


@pytest.mark.parametrize("level", _LEVELS)
@pytest.mark.parametrize("held", ["the workspace", "a write grant"])
def test_an_entry_the_commands_already_write_gets_no_grant_and_no_warning(
    tmp_path: pathlib.Path, home: pathlib.Path, level: kinds.IsolationLevel, held: str
) -> None:
    """A read-only bind over a folder the session writes would take the write away."""
    inside = tmp_path / "ws" / "tools" if held == "the workspace" else tmp_path / "cache" / "bin"
    inside.mkdir(parents=True)
    writes: list[str] = [] if held == "the workspace" else [str(tmp_path / "cache")]
    cfg = _cfg(level, tool_paths=[str(inside)], extra_write_paths=writes)
    grants = policy.resolve_grants(cfg, tmp_path / "ws")
    assert (grants.tools, grants.dropped, grants.stopped, grants.skipped) == ((), (), (), ())
    assert confine.config_refusal(cfg, level, tmp_path / "ws") is None


@pytest.mark.parametrize("level", _LEVELS)
@pytest.mark.parametrize("written_by", ["the default", "config add"])
def test_a_default_entry_through_a_link_of_the_users_is_skipped_with_one_warning(
    tmp_path: pathlib.Path, home: pathlib.Path, level: kinds.IsolationLevel, written_by: str
) -> None:
    """`~/.local/bin` as a link into a dotfiles checkout: the start goes on without the folder.

    `agent6 config add` writes the default's entries into the user's file with the new one.
    """
    dotfiles = home / "dotfiles" / "bin"
    dotfiles.mkdir(parents=True)
    (home / ".local").mkdir()
    (home / ".local" / "bin").symlink_to(dotfiles, target_is_directory=True)
    (tmp_path / "srv").mkdir()
    listed = [*sandbox_config.DEFAULT_TOOL_PATHS, str(tmp_path / "srv")]
    cfg = _cfg(level) if written_by == "the default" else _cfg(level, tool_paths=listed)
    assert confine.config_refusal(cfg, level, tmp_path / "ws") is None
    grants = policy.resolve_grants(cfg, tmp_path / "ws")
    assert _own(tuple(path for path, _real in grants.tools), home) == []
    assert grants.stopped == ()
    assert grants.skipped == (
        policy.StoppedGrant(_KEY, "~/.local/bin", home / ".local" / "bin", dotfiles, dotfiles),
    )
    said: list[str] = []
    output = reporter.Reporter(out=said.append, err=said.append)
    confine.warn_sandbox_gaps(level, _env(), cfg, root=tmp_path / "ws", reporter=output)
    assert [line for line in said if "tool_paths" in line] == [
        "[agent6] WARNING: sandbox.tool_paths default entry ~/.local/bin is not granted: it goes"
        f" through a link you can change: {home / '.local' / 'bin'} -> {dotfiles}. To run its"
        f" programs in the jail, put {dotfiles} in its place in sandbox.tool_paths."
    ]
    said.clear()
    confine.warn_sandbox_gaps("none", _env(), _cfg("none"), root=tmp_path / "ws", reporter=output)
    assert not [line for line in said if "tool_paths" in line]


def test_a_default_entry_that_does_not_exist_behind_a_link_has_no_warning(
    tmp_path: pathlib.Path, home: pathlib.Path
) -> None:
    """`~/.local` as a link: of the four entries below it, the start names the one that exists."""
    (tmp_path / "disk" / "local" / "bin").mkdir(parents=True)
    (home / ".local").symlink_to(tmp_path / "disk" / "local", target_is_directory=True)
    grants = policy.resolve_grants(_cfg(), tmp_path / "ws")
    assert [left_out.entry for left_out in grants.skipped] == ["~/.local/bin"]
    assert grants.stopped == ()


def test_the_warning_says_to_add_the_folder_to_path_where_the_fixed_path_names_the_entry(
    tmp_path: pathlib.Path, home: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The jail's PATH names `~/.local/bin`, which is not there: its programs need a new entry."""
    dotfiles = home / "dotfiles" / "bin"
    dotfiles.mkdir(parents=True)
    (home / ".local").mkdir()
    (home / ".local" / "bin").symlink_to(dotfiles, target_is_directory=True)
    monkeypatch.setattr(tool_paths, "_tool_bin_dirs", lambda: (home / ".local" / "bin",))
    said: list[str] = []
    output = reporter.Reporter(out=said.append, err=said.append)
    confine.warn_sandbox_gaps("full", _env(), _cfg(), root=tmp_path / "ws", reporter=output)
    # One warning for the folder: no second line says that a read grant adds it.
    assert [line for line in said if ".local" in line] == [
        "[agent6] WARNING: sandbox.tool_paths default entry ~/.local/bin is not granted: it goes"
        f" through a link you can change: {home / '.local' / 'bin'} -> {dotfiles}. To run its"
        f" programs in the jail, put {dotfiles} in its place in sandbox.tool_paths, and add it to"
        " PATH."
    ]


@pytest.mark.parametrize("level", [*_LEVELS, "none"])
def test_an_entry_of_the_operators_through_a_link_refuses_the_start(
    tmp_path: pathlib.Path, home: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """A folder the operator listed is refused as a read grant is, under its own key."""
    real, link = tmp_path / "srv" / "tools-1.2", tmp_path / "srv" / "tools"
    real.mkdir(parents=True)
    link.symlink_to(real, target_is_directory=True)
    cfg = _cfg(level, tool_paths=[str(link)])
    assert confine.config_refusal(cfg, level, tmp_path / "ws") == (
        f"sandbox.tool_paths entry {link} goes through a link you can change: {link} -> {real}."
        " A changed link would decide what commands reach. Set the entry to the path it leads"
        f" to: {real}."
    )
    assert policy.resolve_grants(cfg, tmp_path / "ws").tools == ()


def test_the_home_folder_as_a_tool_folder_warns_for_the_commands_alone(
    home: pathlib.Path,
) -> None:
    """`~` in the list shows every jail the credentials other tools keep under it."""
    assert confine.home_grant_warnings(_cfg(tool_paths=["~"])) == (
        "sandbox.tool_paths grants '~', your home directory: the run's commands can read what is"
        " under it, the credentials other tools keep there included. Under sandbox.isolation ="
        " 'full', sandbox.hide_paths hides the paths you list.",
    )
    assert confine.home_grant_warnings(_cfg()) == ()


def test_the_effective_controls_have_a_row_for_the_key() -> None:
    """Each target says what the folders are to its commands."""
    listed = ("/srv/tools",)

    def row(controls: tuple[kinds.EffectiveControl, ...]) -> tuple[object, str, str]:
        (found,) = (control for control in controls if control.leaf == _KEY)
        assert found.configured == listed
        return found.effective, found.behaviour, found.owner

    cfg = _cfg(tool_paths=list(listed))
    for level in _LEVELS:
        assert row(target_policy.effective_controls(cfg, level)) == (
            listed,
            "read-only folders of programs for commands",
            "agent6",
        )
    assert row(target_policy.effective_controls(cfg, "none")) == (
        listed,
        "not used; commands are unconfined",
        "unsupported",
    )
    contained = _cfg("container", tool_paths=list(listed))
    assert row(target_policy.container_controls(contained)) == (
        listed,
        "not used; commands see the container's mounts",
        "container",
    )
