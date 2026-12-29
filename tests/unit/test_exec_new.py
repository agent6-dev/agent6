# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 exec --new`: the argument forms, the shell choice, the refusals and the policy built."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shlex
import signal
from typing import Any

import pytest

from agent6 import child_env, kinds
from agent6.app import sandbox_paths
from agent6.config import model as config_model
from agent6.sandbox import detect, jail, jail_launcher, jail_network, tool_paths
from agent6.sessions import lock
from agent6.tools import policy as tools_policy
from agent6.ui.cli import entry, exec_cmds
from agent6.viewmodel import listing
from tests import child_env as repositories
from tests import linked_worktree_env


@pytest.mark.parametrize("isolation", ["none", "partial", "full"])
def test_exec_policy_command_temp(tmp_path: pathlib.Path, isolation: kinds.IsolationLevel) -> None:
    """Exec grants a private command temp directory except with the jail's own /tmp."""
    with exec_cmds.exec_policy(tmp_path, config_model.Config(), isolation, ("true",)) as policy:
        if isolation == "full":
            assert "TMPDIR" not in dict(policy.env)
            return
        temp = pathlib.Path(dict(policy.env)["TMPDIR"])
        assert temp.is_dir()
        assert temp in policy.extra_rw_paths
        with exec_cmds.exec_policy(tmp_path, config_model.Config(), isolation, ("true",)) as other:
            assert dict(other.env)["TMPDIR"] != str(temp)
        assert temp.is_dir()
    assert not temp.exists()


@pytest.mark.parametrize("isolation", ["partial", "full"])
def test_an_argument_not_in_utf8_is_refused_before_the_launcher(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The launcher refused the command's JSON with an escape error that named no argument."""
    argv = ("printf", "%s\n", os.fsdecode(b"a\xffb"))
    with (
        pytest.raises(
            jail_launcher.JailUnavailableError, match=r"^argument 2 \(a\\xffb\) is not UTF-8"
        ),
        exec_cmds.exec_policy(tmp_path, config_model.Config(), isolation, argv),
    ):
        pass


def test_an_unsandboxed_command_takes_an_argument_not_in_utf8(tmp_path: pathlib.Path) -> None:
    """A command run without the launcher gets its bytes as given."""
    argv = ("printf", "%s\n", os.fsdecode(b"a\xffb"))
    with exec_cmds.exec_policy(tmp_path, config_model.Config(), "none", argv) as policy:
        assert policy.argv == argv


def test_exec_grants_the_skill_files_a_run_s_commands_reach(tmp_path: pathlib.Path) -> None:
    """`exec` built a jail without the skill folders its run's commands hold."""
    folder = tmp_path / "skills" / "demo"
    (folder / "scripts").mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: demo\ndescription: Use when testing.\n---\n", encoding="utf-8"
    )
    (folder / "scripts" / "x.py").write_text("print('x')\n", encoding="utf-8")
    (folder / ".origin.toml").write_text("", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    cfg = config_model.Config.model_validate({"skills": {"extra_dirs": [str(folder.parent)]}})
    with exec_cmds.exec_policy(repo, cfg, "full", ("true",)) as policy:
        granted = [path for path in policy.extra_ro_paths if path.is_relative_to(folder)]
    assert granted == [folder / "SKILL.md", folder / "scripts"]


@pytest.fixture
def dispatched(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Record what the dispatcher hands `exec_new` and `exec_in_session`."""
    calls: dict[str, Any] = {}

    def _exec_new(cfg: Any, cwd: pathlib.Path, argv: tuple[str, ...]) -> int:
        calls.update(form="new", argv=argv)
        return 0

    def _exec_in_session(
        layout: Any, cfg: Any, cwd: pathlib.Path, argv: tuple[str, ...], **kwargs: object
    ) -> int:
        calls.update(form="session", argv=argv)
        return 0

    def _effective(*_args: Any, **_kwargs: Any) -> Any:
        return type("E", (), {"config": None, "explicit_leaves": frozenset({"sandbox.home"})})()

    def _resolve(target: str) -> object:
        return object()

    monkeypatch.setattr("agent6.ui.cli.exec_cmds.exec_new", _exec_new)
    monkeypatch.setattr("agent6.ui.cli.net_cmds.exec_in_session", _exec_in_session)
    monkeypatch.setattr("agent6.ui.cli.common.resolve_target", _resolve)
    monkeypatch.setattr("agent6.config.layer.load_effective", _effective)
    return calls


@pytest.mark.parametrize("fresh", [False, True])
def test_disable_sandbox_reaches_the_executed_policy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, fresh: bool
) -> None:
    """Both exec forms carry the explicit opt-out into the command's real policy."""
    from agent6.sessions import layout as sessions_layout
    from agent6.ui.cli import common

    monkeypatch.chdir(tmp_path)
    layout = sessions_layout.SessionLayout(tmp_path / "state", "test-session")

    def target(_target: str) -> sessions_layout.SessionLayout:
        return layout

    def live(_directory: pathlib.Path) -> bool:
        return True

    monkeypatch.setattr(common, "resolve_target", target)
    monkeypatch.setattr(listing, "session_is_live", live)
    seen: list[kinds.JailPolicy] = []

    def attached(policy: kinds.JailPolicy, *_args: object, **_kwargs: object) -> int:
        temp = pathlib.Path(dict(policy.env)["TMPDIR"])
        assert temp.is_dir()
        assert temp in policy.extra_rw_paths
        seen.append(policy)
        return 0

    monkeypatch.setattr(exec_cmds, "run_attached", attached)
    argv = ["exec", "--disable-sandbox", *(["--new"] if fresh else [layout.session_id])]
    assert entry.main([*argv, "--", "true"]) == 0
    assert len(seen) == 1
    assert seen[0].isolation == "none"
    assert seen[0].network == "host"
    assert not pathlib.Path(dict(seen[0].env)["TMPDIR"]).exists()


def test_new_takes_the_command_verbatim(dispatched: dict[str, Any]) -> None:
    assert entry.main(["exec", "--new", "ls", "-la"]) == 0
    assert dispatched == {
        "form": "new",
        "argv": ("ls", "-la"),
    }


def test_new_without_a_command_asks_for_the_shell(dispatched: dict[str, Any]) -> None:
    assert entry.main(["exec", "--new"]) == 0
    assert dispatched["form"] == "new" and dispatched["argv"] == ()


def test_new_drops_one_leading_separator(dispatched: dict[str, Any]) -> None:
    assert entry.main(["exec", "--new", "--", "git", "log", "--", "p"]) == 0
    assert dispatched["argv"] == ("git", "log", "--", "p")


def test_new_with_a_session_is_refused_naming_both_forms(
    dispatched: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert entry.main(["exec", "--new", "brave-otter", "--", "ls"]) == 2
    err = capsys.readouterr().err
    assert "agent6 exec --new -- CMD..." in err and "agent6 exec ID -- CMD..." in err
    assert dispatched == {}


def test_new_after_the_command_belongs_to_the_command(dispatched: dict[str, Any]) -> None:
    assert entry.main(["exec", "ls", "--new"]) == 0
    assert dispatched == {"form": "session", "argv": ("ls", "--new")}


def _shell_on_path(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str) -> str:
    shell = tmp_path / name
    shell.write_text("#!/bin/sh\n", encoding="utf-8")
    shell.chmod(0o755)

    def _path() -> str:
        return str(tmp_path)

    monkeypatch.setattr(tool_paths, "jail_search_path", _path)
    return str(shell)


def _host_lookup(root: pathlib.Path) -> sandbox_paths.ProgramLookup:
    return sandbox_paths.program_lookup(config_model.Config(), root, selected="none")


def test_shell_is_the_operators_when_the_jail_path_holds_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    on_path = _shell_on_path(tmp_path, monkeypatch, "zsh")
    monkeypatch.setenv("SHELL", "/somewhere/else/zsh")
    assert exec_cmds.resolve_shell(_host_lookup(tmp_path)) == on_path


def test_shell_falls_back_to_sh(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A `$SHELL` the jail's PATH lacks, or none at all, opens /bin/sh, never a 127."""
    _shell_on_path(tmp_path, monkeypatch, "zsh")
    monkeypatch.setenv("SHELL", "/opt/fish/bin/fish")
    assert exec_cmds.resolve_shell(_host_lookup(tmp_path)) == "/bin/sh"
    monkeypatch.delenv("SHELL")
    assert exec_cmds.resolve_shell(_host_lookup(tmp_path)) == "/bin/sh"


class _FakeNet:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A host where `full` works, with the spawn and the session network recorded."""
    seen: dict[str, Any] = {"nets": []}
    env = dataclasses.replace(
        detect.environment(),
        sandbox_available=True,
        seccomp_arch_supported=True,
        userns_supported=True,
        landlock_abi=4,
    )

    def _env() -> detect.Environment:
        return env

    def _run(policy: kinds.JailPolicy, session_net: Any = None) -> int:
        seen.update(policy=policy, session_net=session_net)
        seen["open_during_run"] = session_net is not None and not session_net.closed
        return 5

    def _open() -> _FakeNet:
        net = _FakeNet()
        seen["nets"].append(net)
        return net

    monkeypatch.delenv("AGENT6_DISABLE_SANDBOX", raising=False)
    monkeypatch.setattr(detect, "probed_environment", _env)
    monkeypatch.setattr(exec_cmds, "run_attached", _run)
    monkeypatch.setattr(jail_network.SessionNetwork, "open", staticmethod(_open))
    return seen


def test_new_builds_the_policy_a_runs_command_gets(
    tmp_path: pathlib.Path, host: dict[str, Any]
) -> None:
    """The policy is `jail_policy`'s for the same config, unbounded, on a network of its own."""
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {
                "isolation": "full",
                "hide_paths": [str(tmp_path / "private")],
                "extra_read_paths": [str(tmp_path / "ro")],
                "memory_limit_mib": 512,
            }
        }
    )
    argv = ("ls", "-la")
    assert exec_cmds.exec_new(cfg, tmp_path, argv) == 5
    search = sandbox_paths.command_search_path(cfg, tmp_path, selected="full")
    want = tools_policy.jail_policy(tmp_path, cfg, "full", argv, timeout_s=0.0, search_path=search)
    assert host["policy"] == want
    assert (want.isolation, want.network, want.timeout_s) == ("full", "session", 0.0)
    assert want.hide_paths == (tmp_path / "private",)
    (net,) = host["nets"]
    assert host["session_net"] is net and host["open_during_run"] and net.closed


def test_new_on_the_host_network_opens_no_session_network(
    tmp_path: pathlib.Path, host: dict[str, Any]
) -> None:
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "full", "network": "host"}})
    assert exec_cmds.exec_new(cfg, tmp_path, ("true",)) == 5
    assert host["policy"].network == "host"
    assert host["session_net"] is None and host["nets"] == []


def test_new_names_the_shell_and_the_isolation(
    tmp_path: pathlib.Path,
    host: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    shell = _shell_on_path(tmp_path, monkeypatch, "zsh")
    monkeypatch.setenv("SHELL", shell)
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "full", "network": "host"}})
    assert exec_cmds.exec_new(cfg, tmp_path, ()) == 5
    assert host["policy"].argv == (shell,)
    assert f"[agent6] {shell} in a fresh sandbox, isolation full." in capsys.readouterr().err


def test_new_refuses_what_a_run_refuses(
    tmp_path: pathlib.Path, host: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """An explicit network the level cannot give refuses as a run does, before any spawn."""
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "partial", "network": "session"}}
    )
    assert exec_cmds.exec_new(cfg, tmp_path, ("true",)) == 2
    err = capsys.readouterr().err
    assert "REFUSING: sandbox.network = 'session' requires sandbox.isolation = 'full'" in err
    assert "policy" not in host


def _writing(isolation: str, grant: pathlib.Path, **sandbox: Any) -> config_model.Config:
    return config_model.Config.model_validate(
        {"sandbox": {"isolation": isolation, "extra_write_paths": [str(grant)], **sandbox}}
    )


@pytest.mark.parametrize("protect", ["auto", "off", "on"])
@pytest.mark.parametrize("at", [".git", ".git/objects"])
def test_new_refuses_a_write_grant_in_the_git_dir_of_a_linked_worktree(
    tmp_path: pathlib.Path,
    host: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    protect: str,
    at: str,
) -> None:
    """`agent6 run` refused the grant, and `exec --new` built a jail with it."""
    repo, checkout = linked_worktree_env.linked_worktree(tmp_path)
    cfg = _writing("full", repo / at, protect_git=protect)
    assert exec_cmds.exec_new(cfg, checkout, ("true",)) == 2
    said = linked_worktree_env.refused(repo / at, repo / ".git")
    assert capsys.readouterr().err == f"REFUSING: {said}\n"
    assert "policy" not in host


def test_new_refuses_a_folder_below_the_top_of_its_checkout(
    tmp_path: pathlib.Path, host: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """`exec --new` starts at the top of a checkout, as a run does."""
    _repo, checkout = linked_worktree_env.linked_worktree(tmp_path)
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "full"}})
    assert exec_cmds.exec_new(cfg, checkout / "src", ("true",)) == 2
    assert capsys.readouterr().err == (
        "REFUSING: agent6 starts at the repository's top level, and this is a subdirectory of"
        f" {checkout}. Run it from there.\n"
    )
    assert "policy" not in host


@pytest.mark.parametrize("isolation", ["auto", "full"])
def test_new_refuses_a_grant_of_the_repository_before_opening_a_jail(
    tmp_path: pathlib.Path, host: dict[str, Any], capsys: pytest.CaptureFixture[str], isolation: str
) -> None:
    """A grant of the repository passed the check of entries in its git dir."""
    repo, checkout = linked_worktree_env.linked_worktree(tmp_path)
    assert exec_cmds.exec_new(_writing(isolation, repo), checkout, ("true",)) == 2
    assert capsys.readouterr().err == f"REFUSING: {linked_worktree_env.covered(repo)}\n"
    assert host == {"nets": []}


def test_new_with_a_write_grant_in_the_git_dir_of_a_linked_worktree_runs_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command ran, and left its marker in the repository's git dir."""
    monkeypatch.setattr(tools_policy, "HOST_TMP", tmp_path / "host-tmp")
    repo, checkout = linked_worktree_env.linked_worktree(tmp_path)
    (repo / "notes").mkdir()
    for at, code in ((".git", 2), (".git/objects", 2), ("notes", 0)):
        marker = repo / at / "marker"
        argv = ("/bin/sh", "-c", f"echo made >{shlex.quote(str(marker))}")
        assert exec_cmds.exec_new(_writing("none", repo / at), checkout, argv) == code, at
        assert marker.exists() is (code == 0), at


@pytest.mark.parametrize("linked", [True, False])
def test_new_gives_its_command_no_read_grant_of_a_git_dir_that_it_finds(
    tmp_path: pathlib.Path, host: dict[str, Any], linked: bool
) -> None:
    """The start finds the git dir for a refusal alone: no session recorded a grant of it.

    A hidden path that holds the git dir would refuse a jail that grants it.
    """
    if linked:
        repo, checkout = linked_worktree_env.linked_worktree(tmp_path)
        git_dir = repo / ".git"
    else:
        git_dir, checkout = tmp_path / "store/one.git", tmp_path / "one"
        git_dir.parent.mkdir()
        repositories.git(tmp_path, "init", "-q", "--separate-git-dir", str(git_dir), str(checkout))
    cfg = _writing("full", tmp_path / "notes", hide_paths=[str(git_dir.parent)])
    assert exec_cmds.exec_new(cfg, checkout, ("true",)) == 5
    policy = host["policy"]
    assert git_dir not in (*policy.extra_ro_paths, *policy.extra_rw_paths)


def test_new_refuses_a_workspace_under_a_hidden_path(
    tmp_path: pathlib.Path, host: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """`exec --new` built a jail for a workspace under a `sandbox.hide_paths` entry."""
    workspace = tmp_path / "repo"
    workspace.mkdir()
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "full", "hide_paths": [str(tmp_path)]}}
    )
    assert exec_cmds.exec_new(cfg, workspace, ("true",)) == 2
    err = capsys.readouterr().err
    assert f"REFUSING: the workspace {str(workspace)!r} is under {str(tmp_path)!r}" in err
    assert "policy" not in host


def test_new_warns_about_a_grant_of_the_home_directory(
    tmp_path: pathlib.Path,
    host: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`exec --new` would run its command under a `$HOME` grant without the warning a run prints."""
    monkeypatch.setenv("HOME", str(tmp_path))
    workspace = tmp_path / "repo"
    workspace.mkdir()
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "full", "extra_write_paths": [str(tmp_path)]}}
    )
    assert exec_cmds.exec_new(cfg, workspace, ("true",)) == 5
    err = capsys.readouterr().err
    assert f"[agent6] WARNING: sandbox.extra_write_paths grants {str(tmp_path)!r}" in err
    assert "your home directory: the run's commands and file tools can read and write" in err


def test_new_refuses_a_level_the_host_lacks(
    tmp_path: pathlib.Path,
    host: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _unavailable(_requested: str, _env: detect.Environment) -> kinds.IsolationLevel:
        raise detect.IsolationUnavailableError("full is not available here")

    monkeypatch.setattr(detect, "resolve_isolation", _unavailable)
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "full"}})
    assert exec_cmds.exec_new(cfg, tmp_path, ("true",)) == 2
    assert "REFUSING: full is not available here" in capsys.readouterr().err
    assert "policy" not in host


def test_new_unsandboxed_says_nothing_is_confined(
    tmp_path: pathlib.Path, host: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "none"}})
    assert exec_cmds.exec_new(cfg, tmp_path, ("true",)) == 5
    assert host["policy"].isolation == "none" and host["nets"] == []
    assert "running UNSANDBOXED (sandbox.isolation = none)" in capsys.readouterr().err


def test_new_unsandboxed_gets_the_env_an_unsandboxed_command_gets(
    tmp_path: pathlib.Path, host: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under isolation none the command sees this process's env minus the provider keys.

    Nor does it see git's repository location: started by a git hook, its git used that one.
    """
    monkeypatch.setenv("GIT_DIR", "/elsewhere/.git")
    monkeypatch.setenv("EXEC_NEW_PROBE", "visible")
    monkeypatch.setenv("EXEC_NEW_KEY", "secret")
    monkeypatch.setattr("agent6.child_env._provider_key_env", {"EXEC_NEW_KEY"})
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "none"}})
    assert exec_cmds.exec_new(cfg, tmp_path, ("true",)) == 5
    plain = tools_policy.jail_policy(
        tmp_path, cfg, "none", ("true",), timeout_s=0.0, search_path=tool_paths.jail_search_path()
    )
    want = child_env.without_provider_keys({**os.environ, **dict(plain.env)})
    del want["GIT_DIR"]
    got = dict(host["policy"].env)
    temp = pathlib.Path(got.pop("TMPDIR"))
    assert temp in host["policy"].extra_rw_paths
    want.pop("TMPDIR", None)
    assert got == want
    assert want["EXEC_NEW_PROBE"] == "visible" and "EXEC_NEW_KEY" not in want


class _Ended:
    """A command that already exited 0, as `run_attached` reads one."""

    def __init__(self) -> None:
        self.popen = self

    def wait(self) -> int:
        return 0

    def close(self) -> frozenset[int]:
        return frozenset()


@pytest.fixture
def on_a_terminal(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """Stdin and stdout read as terminals; the spawned argv is recorded and nothing runs."""
    spawned: list[tuple[str, ...]] = []

    def _spawn(policy: kinds.JailPolicy, **_stdio: Any) -> _Ended:
        spawned.append(policy.argv)
        return _Ended()

    def _relay(_master: int, _proc: Any) -> None:
        return None

    def _isatty(fd: int) -> bool:
        return fd in (0, 1)

    monkeypatch.setattr(jail, "spawn_in_jail", _spawn)
    monkeypatch.setattr("agent6.ui.cli.exec_cmds._relay", _relay)
    monkeypatch.setattr(os, "isatty", _isatty)
    return spawned


@pytest.mark.needs_pty
def test_on_a_terminal_the_command_gets_the_pty_as_its_controlling_terminal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, on_a_terminal: list[tuple[str, ...]]
) -> None:
    """The command runs as given, on a pty that is its controlling terminal.

    A `setsid --ctty --wait` wrapper made job control depend on util-linux in the sandbox.
    `agent6 exec --new CMD 2> FILE` on a terminal writes the command's stderr to FILE.
    """
    stdio: list[dict[str, Any]] = []

    def _spawn(policy: kinds.JailPolicy, **given: Any) -> _Ended:
        on_a_terminal.append(policy.argv)
        stdio.append(given)
        return _Ended()

    monkeypatch.setattr(jail, "spawn_in_jail", _spawn)
    assert exec_cmds.run_attached(_unsandboxed(tmp_path, "true")) == 0
    assert on_a_terminal == [("/bin/sh", "-c", "true")]
    [given] = stdio
    assert given["controlling_terminal"] is True
    assert given["stdin"] == given["stdout"] and given["stdin"] is not None
    assert given["stderr"] is None


def _unsandboxed(tmp_path: pathlib.Path, script: str) -> kinds.JailPolicy:
    return kinds.JailPolicy(
        cwd=tmp_path, argv=("/bin/sh", "-c", script), isolation="none", timeout_s=0.0
    )


def test_run_attached_streams_through_the_callers_stdio(
    tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Off a terminal the command writes the caller's stdout and stderr itself."""
    code = exec_cmds.run_attached(_unsandboxed(tmp_path, "echo out; echo err >&2; exit 7"))
    captured = capfd.readouterr()
    assert (code, captured.out, captured.err) == (7, "out\n", "err\n")


def test_run_attached_reports_a_signal_as_128_plus_it(tmp_path: pathlib.Path) -> None:
    before = signal.getsignal(signal.SIGTERM)
    assert exec_cmds.run_attached(_unsandboxed(tmp_path, "kill -TERM $$")) == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) is before


def test_new_holds_the_workspace_lease_while_its_command_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`exec --new` holds the checkout's lease while its command lives: no pack starts under it."""
    seen: list[bool] = []

    def _attached(policy: Any, session_net: Any = None) -> int:
        del policy, session_net
        seen.append(lock.exclude_workspace(tmp_path) is None)  # a pack cannot take it now
        return 5

    monkeypatch.setattr(exec_cmds, "run_attached", _attached)
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "none"}})
    assert exec_cmds.exec_new(cfg, tmp_path, ("true",)) == 5
    assert seen == [True]


def _exit_five(*_a: object, **_k: object) -> int:
    return 5


def test_new_refuses_while_pack_writes_the_checkout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A command cannot start under a pack being written; the refusal said REFUSING twice."""
    writing = lock.exclude_workspace(tmp_path)
    assert writing is not None
    monkeypatch.setattr(exec_cmds, "run_attached", _exit_five)
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "none"}})
    assert exec_cmds.exec_new(cfg, tmp_path, ("true",)) == 2
    assert capsys.readouterr().err == (
        f"REFUSING: agent6 pack is writing {tmp_path}; wait for it to finish, then start again.\n"
    )
    lock.release_single_writer(writing)
