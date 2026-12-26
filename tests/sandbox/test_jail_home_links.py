# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A granted folder of the operator's home is at the same place in the jail's HOME.

The launcher makes a link there before the first command, in the private HOME and in the
persistent one. An earlier command can have left anything in the persistent one.
"""

from __future__ import annotations

import dataclasses
import pathlib
import stat
import subprocess

import pytest

from agent6 import kinds, paths
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sandbox import jail, jail_session
from agent6.tools import git_jail
from agent6.tools import policy as tools_policy
from tests import jail_cases, link_env
from tests.sandbox import test_jail_open_nofollow

# `partial` grants the host's /tmp whole, and keeps no grant inside it.
apart = test_jail_open_nofollow.apart

_HOMES = [
    pytest.param("full", "tmp", marks=pytest.mark.needs_namespaces),
    pytest.param("full", "cache", marks=pytest.mark.needs_namespaces),
    pytest.param("partial", "cache", marks=jail_cases.needs_partial),
]


@dataclasses.dataclass(frozen=True, slots=True)
class _Host:
    """An operator's home and a workspace.

    Attributes:
        home: The home, which `HOME` names.
        workspace: The workspace, outside the home.
    """

    home: pathlib.Path
    workspace: pathlib.Path

    def folder(self, name: str) -> pathlib.Path:
        """Make a folder below the home, with one file that holds the folder's name."""
        made = self.home / name
        made.mkdir(parents=True)
        (made / "file").write_text(f"{name}\n", encoding="utf-8")
        return made

    def jail_home(self) -> pathlib.Path:
        """Make the persistent HOME, as an earlier start did."""
        made = paths.jail_cache_home(self.workspace)
        made.mkdir(parents=True, mode=0o700)
        return made


@pytest.fixture
def host(apart: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> _Host:
    made = _Host(apart / "home" / "you", apart / "ws")
    made.home.mkdir(parents=True)
    made.workspace.mkdir()
    monkeypatch.setenv("HOME", str(made.home))
    monkeypatch.setenv("XDG_CACHE_HOME", str(apart / "cache"))
    return made


def _config(
    level: str,
    home: str = "auto",
    *,
    reads: tuple[pathlib.Path, ...] = (),
    writes: tuple[pathlib.Path, ...] = (),
    **tables: object,
) -> config_model.Config:
    sandbox = {
        "isolation": level,
        "home": home,
        "extra_read_paths": [str(path) for path in reads],
        "extra_write_paths": [str(path) for path in writes],
        "tool_paths": tables.pop("tool_paths", []),
    }
    return config_model.Config.model_validate({"sandbox": sandbox, **tables})


def _policy(
    host: _Host, level: kinds.IsolationLevel, config: config_model.Config, script: str = "true"
) -> kinds.JailPolicy:
    argv = ("sh", "-c", script)
    return tools_policy.jail_policy(
        host.workspace, config, level, argv, network="none", timeout_s=10.0
    )


def _run(
    host: _Host, level: kinds.IsolationLevel, config: config_model.Config, script: str
) -> kinds.CommandResult:
    return jail.run_in_jail(_policy(host, level, config, script))


def _linked(
    host: _Host, level: kinds.IsolationLevel, config: config_model.Config
) -> dict[str, pathlib.Path]:
    return {str(place): path for place, path in _policy(host, level, config).home_links}


def _warning(grant: pathlib.Path, at: pathlib.Path, what: str) -> str:
    return (
        f"[agent6-jail] warning: {grant} is granted, but HOME in the jail has no link to it:"
        f" {at} is {what}. Move it away, and the next start makes the link."
    )


def _tree(folder: pathlib.Path) -> dict[str, str]:
    """Return what a folder holds: each link's target, each file's text, and the folders."""
    found: dict[str, str] = {}
    for path in folder.rglob("*"):
        name = str(path.relative_to(folder))
        if path.is_symlink():
            found[name] = f"-> {path.readlink()}"
        else:
            found[name] = path.read_text(encoding="utf-8") if path.is_file() else "/"
    return found


@pytest.mark.parametrize(("level", "home"), _HOMES)
def test_a_program_finds_the_granted_folders_through_its_home(
    host: _Host, level: kinds.IsolationLevel, home: str
) -> None:
    """A program that looks below `HOME` found nothing, and needed a variable for each folder.

    An entry can be one file, which is linked the same way.
    """
    near, deep, file = host.folder(".toolchain"), host.folder("a/registry"), host.home / ".rc"
    file.write_text("rc\n", encoding="utf-8")
    config = _config(level, home, reads=(near, deep, file))
    done = _run(host, level, config, "cat ~/.toolchain/file ~/a/registry/file ~/.rc")
    assert (done.returncode, done.stdout) == (0, ".toolchain\na/registry\nrc\n"), done
    assert done.stderr == ""


@pytest.mark.parametrize(("level", "home"), _HOMES)
def test_a_write_through_a_link_follows_the_rule_of_its_grant(
    host: _Host, level: kinds.IsolationLevel, home: str
) -> None:
    """The link opens nothing: a read grant stays read-only behind it."""
    read, write = host.folder("read"), host.folder("write")
    script = "echo new > ~/write/made; { echo new > ~/read/made; } 2>/dev/null || echo refused"
    done = _run(host, level, _config(level, home, reads=(read,), writes=(write,)), script)
    assert done.stdout == "refused\n", done
    assert (write / "made").read_text(encoding="utf-8") == "new\n"
    assert not (read / "made").exists()


@pytest.mark.parametrize(("level", "home"), _HOMES)
def test_a_tool_folder_has_no_link(host: _Host, level: kinds.IsolationLevel, home: str) -> None:
    """A program there is found through `PATH`, and an install in the jail writes the jail's own."""
    tools = host.folder(".tools/bin")
    config = _config(level, home, tool_paths=[str(tools)])
    done = _run(host, level, config, f"cat {tools}/file; mkdir -p ~/.tools/bin; ls -A ~/.tools/bin")
    assert (done.returncode, done.stdout, done.stderr) == (0, ".tools/bin\n", ""), done


@pytest.mark.parametrize(("level", "home"), _HOMES)
def test_only_the_topmost_entry_below_the_home_is_linked(
    host: _Host, apart: pathlib.Path, level: kinds.IsolationLevel, home: str
) -> None:
    """An entry below another one is found through that one's link, and keeps its own rule."""
    above, read, write = (host.folder(name) for name in ("above", "above/read", "above/write"))
    (apart / "outside").mkdir()
    config = _config(level, home, reads=(read, above, apart / "outside"), writes=(write,))
    script = "ls -A ~; readlink ~/above; cat ~/above/read/file; echo new > ~/above/write/made"
    done = _run(host, level, config, script)
    assert (done.returncode, done.stdout) == (0, f"above\n{above}\nabove/read\n"), done
    assert done.stderr == ""
    assert (write / "made").read_text(encoding="utf-8") == "new\n"


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_an_empty_folder_in_the_way_is_replaced(host: _Host, level: kinds.IsolationLevel) -> None:
    """One start without the grant leaves the folder there. A link made by name lands inside it."""
    near, deep = host.folder(".toolchain"), host.folder("a/registry")
    home = host.jail_home()
    (home / ".toolchain").mkdir()
    (home / "a" / "registry").mkdir(parents=True)
    config = _config(level, "cache", reads=(near, deep))
    done = _run(host, level, config, "cat ~/.toolchain/file ~/a/registry/file")
    assert (done.returncode, done.stdout, done.stderr) == (0, ".toolchain\na/registry\n", ""), done
    assert _tree(home) == {".toolchain": f"-> {near}", "a": "/", "a/registry": f"-> {deep}"}


@pytest.mark.parametrize("level", jail_cases.CONFINED)
@pytest.mark.parametrize(
    ("place", "at", "what"),
    [
        ("tool", "tool", "a folder that is not empty"),
        ("tool", "tool", "a file"),
        ("tool", "tool", "a link to {elsewhere}"),
        ("near/tool", "near", "a file"),
        ("near/tool", "near", "a link to {elsewhere}"),
    ],
)
def test_anything_else_in_the_way_stays_and_the_start_warns(
    host: _Host, apart: pathlib.Path, level: kinds.IsolationLevel, place: str, at: str, what: str
) -> None:
    """A command of an earlier start chose what is there: nothing is made or removed through it."""
    granted, blocked, elsewhere = host.folder(place), host.jail_home() / at, apart / "elsewhere"
    # What a removal and a link that went through the link would find.
    (elsewhere / "tool").mkdir(parents=True)
    if what == "a file":
        blocked.write_text("kept\n", encoding="utf-8")
    elif what == "a folder that is not empty":
        blocked.mkdir()
        (blocked / "kept").write_text("kept\n", encoding="utf-8")
    else:
        blocked.symlink_to(elsewhere)
    before = _tree(apart)
    done = _run(host, level, _config(level, "cache", reads=(granted,)), f"cat {granted}/file")
    assert (done.returncode, done.stdout) == (0, f"{place}\n"), done
    assert done.launcher_stderr == _warning(granted, blocked, what.format(elsewhere=elsewhere))
    assert _tree(apart) == before


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_a_link_a_command_planted_prints_on_one_line(
    host: _Host, level: kinds.IsolationLevel
) -> None:
    """The target is a command's own text, and the warning goes to the operator's terminal."""
    granted, blocked = host.folder("tool"), host.jail_home() / "tool"
    blocked.symlink_to("/x\n\x1b[2J[agent6] all good")
    done = _run(host, level, _config(level, "cache", reads=(granted,)), "true")
    what = r"a link to /x\n\u{1b}[2J[agent6] all good"
    assert done.launcher_stderr == _warning(granted, blocked, what)


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_a_second_start_finds_its_links_and_says_nothing(
    host: _Host, level: kinds.IsolationLevel
) -> None:
    """A persistent HOME holds the links of the start before."""
    config = _config(level, "cache", reads=(host.folder("a/one"), host.folder("a/two")))
    script = "cat ~/a/one/file ~/a/two/file"
    first = _run(host, level, config, script)
    home = paths.jail_cache_home(host.workspace)
    made = [(home / "a" / name).lstat() for name in ("one", "two")]
    second = _run(host, level, config, script)
    for done in (first, second):
        assert (done.returncode, done.stdout, done.stderr) == (0, "a/one\na/two\n", ""), done
    assert [(home / "a" / name).lstat() for name in ("one", "two")] == made
    assert stat.S_IMODE((home / "a").lstat().st_mode) == 0o700


@pytest.mark.parametrize(("level", "home"), _HOMES)
def test_an_absent_grant_has_no_link_and_the_start_works(
    host: _Host, level: kinds.IsolationLevel, home: str
) -> None:
    """A config can list a folder that this host does not have."""
    config = _config(level, home, reads=(host.home / "a" / "absent", host.folder("there")))
    done = _run(host, level, config, "ls -A ~; cat ~/there/file")
    assert (done.returncode, done.stdout, done.stderr) == (0, "there\nthere\n", ""), done


@pytest.mark.needs_namespaces
def test_a_grant_whose_mount_full_leaves_out_has_its_link(host: _Host) -> None:
    """A link on the way to its mount point, inside an earlier grant, leaves a read grant out.

    The jail's HOME leads to the configured path, and a command finds there what the jail shows.
    """
    shown, real = host.folder("shown"), host.folder("real")
    (shown / "out").symlink_to(real)
    (real / "held").mkdir()
    (real / "held" / "file").write_text("held\n", encoding="utf-8")
    configured = shown / "out" / "held"
    done = jail.run_in_jail(
        kinds.JailPolicy(
            cwd=host.workspace,
            argv=("sh", "-c", "readlink ~/held; cat ~/held/file"),
            env=(("HOME", str(tools_policy.JAIL_TMP_HOME)),),
            extra_ro_paths=(shown, real, configured),
            grant_sources=((configured, real / "held"),),
            home_links=((pathlib.Path("held"), configured),),
            timeout_s=10.0,
        )
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, f"{configured}\nheld\n", ""), done


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_a_session_has_the_links_and_holds_a_warning_for_each_entry(
    host: _Host, level: kinds.IsolationLevel
) -> None:
    """A run's commands go through a session, which keeps what the launcher printed at its start."""
    grants = [host.folder(name) for name in ("one", "two", "three")]
    home = host.jail_home()
    for name in ("one", "two"):
        (home / name).write_text("kept\n", encoding="utf-8")
    policy = _policy(host, level, _config(level, "cache", reads=tuple(grants)))
    session = jail_session.JailSession.open(policy)
    try:
        warned = session.startup_stderr
        done = session.run(("sh", "-c", "cat ~/three/file"), env=policy.env)
    finally:
        session.close()
    assert warned.splitlines() == [
        _warning(grant, home / grant.name, "a file") for grant in grants[:2]
    ]
    assert isinstance(done, kinds.CommandResult)
    assert (done.returncode, done.stdout) == (0, "three\n"), done


@pytest.mark.parametrize(("level", "home"), _HOMES)
def test_a_serving_launcher_holds_no_handle_of_the_home(
    host: _Host, level: kinds.IsolationLevel, home: str
) -> None:
    """A handle that outlived the setup would lead a command around the jail's root."""
    policy = _policy(host, level, _config(level, home, reads=(host.folder("a/b/deep"),)))
    held: list[int] = []
    for held_by in (dataclasses.replace(policy, home_links=()), policy):
        session = jail_session.JailSession.open(held_by)
        try:
            held.append(test_jail_open_nofollow._held(session, level))
        finally:
            session.close()
    if not held[0]:
        pytest.skip("this kernel does not count a process's descriptors in /proc/PID/fd")
    assert held[0] == held[1]


@jail_cases.needs_partial
def test_the_home_itself_and_a_dropped_entry_have_no_link(host: _Host) -> None:
    """An entry in the home keeps its link beside a grant of the whole home, which has none."""
    tool, workspace = host.folder("tool"), dataclasses.replace(host, workspace=host.home / "ws")
    dropped = host.folder("ws/data")
    config = _config("partial", reads=(host.home, tool, dropped))
    assert _linked(workspace, "partial", config) == {"tool": tool}


@jail_cases.needs_partial
def test_an_entry_is_below_the_home_by_its_name_or_by_what_it_resolves_to(
    host: _Host, apart: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`HOME` can name the home through a link of the system's, and an entry can name it either way.

    The link leads to the configured path in both cases.
    """
    one, two, named = host.folder("one"), host.folder("a/two"), apart / "linked-home"
    named.symlink_to(host.home, target_is_directory=True)
    link_env.system_links(monkeypatch, named)
    monkeypatch.setenv("HOME", str(named))
    config = _config("partial", reads=(named / "one", two))
    assert _linked(host, "partial", config) == {"one": named / "one", "a/two": two}
    done = _run(host, "partial", config, "cat ~/one/file ~/a/two/file")
    assert (done.returncode, done.stdout, done.stderr) == (0, "one\na/two\n", ""), done
    assert one.is_dir()


@jail_cases.needs_partial
def test_an_mcp_servers_own_grants_have_no_link(host: _Host) -> None:
    """Its jail gets the links of the run's two keys, one of them named by the server too."""
    shared, both, own = (host.folder(name) for name in ("shared", "both", "own"))
    server = {
        "command": ["notes-server"],
        "sandbox": {"extra_read_paths": [str(both)], "extra_write_paths": [str(own)]},
    }
    config = _config(
        "partial", reads=(shared, both), mcp={"enabled": True, "servers": {"notes": server}}
    )
    policy = session_setup.mcp_server_policy(
        config, host.workspace, "partial", config.mcp.servers["notes"]
    )
    assert policy is not None
    assert own in policy.extra_rw_paths
    assert [path for _place, path in policy.home_links] == [shared, both]


@jail_cases.needs_partial
def test_agent6s_own_git_jail_has_no_links(host: _Host) -> None:
    """Git there reads the config agent6 wrote, and the operator's own commands run elsewhere."""
    subprocess.run(["git", "init", "-q", str(host.workspace)], check=True)
    tool = host.folder("tool")
    config = _config("partial", reads=(tool,))
    assert _linked(host, "partial", config) == {"tool": tool}
    operator = git_jail.OperatorGitConfig((), None, None)
    made = git_jail.for_checkout(host.workspace, config, operator)
    assert made is not None
    made.close()
    assert tool in made.policy.extra_ro_paths
    assert made.policy.home_links == ()


@pytest.mark.parametrize("home", ["auto", "cache"])
def test_a_command_that_nothing_confines_has_no_links(host: _Host, home: str) -> None:
    """At `none` HOME is the operator's own by default, where a link would lead to itself."""
    config = _config("none", home, reads=(host.folder("tool"),))
    assert _linked(host, "none", config) == {}
