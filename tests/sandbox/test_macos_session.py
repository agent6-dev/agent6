"""macOS uses the local supervisor without a Linux sandbox."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
from collections.abc import Iterator
from unittest import mock

import pytest

from agent6 import evidence, host_path, kinds, paths
from agent6.app import confine, preflight, reporter
from agent6.app.session import runtime
from agent6.config import model as config_model
from agent6.sandbox import (
    container_install,
    detect,
    jail,
    jail_jobs,
    jail_launcher,
    jail_session,
    jail_spawn,
    jail_sweep,
)
from agent6.tools import git_jail, target_policy
from agent6.ui.cli import check_cmds, check_sandbox, preflight_prompts, steer_tty
from tests.sandbox import conftest

_HOST_PLATFORM = sys.platform


@pytest.fixture
def mac_platform() -> Iterator[None]:
    """Set `sys.platform` to macOS, and drop what the cached Landlock probe answered there.

    The patch is its own: the shared `monkeypatch` restores the platform only after this teardown.
    """
    detect.probe_landlock_abi.cache_clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "platform", "darwin")
        yield
    detect.probe_landlock_abi.cache_clear()


@pytest.fixture
def darwin(
    mac_platform: None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
    """Exercise the Mac package layout with the host's real supervisor."""
    if _HOST_PLATFORM == "darwin":
        binary = jail_launcher.macos_supervisor()
        assert binary is not None
    elif _HOST_PLATFORM == "linux":
        binary = jail_launcher.require_jail_binary().resolve()
    else:
        pytest.skip("requires the Linux or macOS command supervisor")
    package = tmp_path / "sandbox"
    bundled = package / "_bin" / "agent6-launcher"
    bundled.parent.mkdir(parents=True)
    bundled.symlink_to(binary)
    (bundled.parent / "agent6-jail-aarch64").symlink_to(binary)
    monkeypatch.setattr(jail_launcher, "__file__", str(package / "jail_launcher.py"))
    monkeypatch.delenv("AGENT6_JAIL_BIN", raising=False)
    monkeypatch.delenv("AGENT6_DISABLE_SANDBOX", raising=False)
    monkeypatch.setattr(
        jail_launcher, "locate_jail_binary", mock.Mock(side_effect=AssertionError("Linux lookup"))
    )
    monkeypatch.setattr(
        jail_spawn.Spawner, "open", mock.Mock(side_effect=AssertionError("git spawner"))
    )
    return bundled


def _serve(root: pathlib.Path, binary: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    start = f"{root}/bin:/usr/bin"
    monkeypatch.setenv("PATH", start)
    (root / ".git").mkdir()
    host_path.drop_workspace(root)
    cfg = config_model.Config()
    selected = runtime.select_isolation(
        cfg, cwd=root, confirm_unconfined=lambda *_: True, reporter=reporter.STDIO_REPORTER
    )
    assert selected == "none"
    access = runtime.prepare_local_execution(cfg, root, selected)
    try:
        session = access.session
        assert session._proc.args == [str(binary)]
        assert session.target is not None and session.target.transport == "local"
        assert dict(session.target.environment.variables)["PATH"].startswith(f"{start}:")
        assert session.target.launcher_instance and not session.spawn
        with git_jail.opener(cfg)(root) as opened:
            assert opened is None
        result = session.run(("/bin/echo", "served"))
        assert isinstance(result, kinds.CommandResult) and result.ok and result.stdout == "served\n"
    finally:
        assert not access.close()


@pytest.mark.parametrize("override", [False, True])
def test_auto_prepares_only_the_native_supervisor(
    darwin: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, override: bool
) -> None:
    """The override is a path, even without a slash, and the launcher inherits no environment."""
    monkeypatch.chdir(tmp_path)
    binary = darwin
    if override:
        binary = tmp_path / "my launcher"
        darwin.rename(binary)
        monkeypatch.setenv("AGENT6_JAIL_BIN", binary.name)
    with mock.patch.object(jail.subprocess, "Popen", wraps=jail.subprocess.Popen) as spawn:
        _serve(tmp_path, binary, monkeypatch)
    calls = [c for c in spawn.call_args_list if c.args[0] == [str(binary)]]
    assert len(calls) == 1 and calls[0].kwargs["env"] == {}


@pytest.mark.skipif(sys.platform != "darwin", reason="requires the installed macOS supervisor")
def test_installed_macos_supervisor_serves_a_command(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AGENT6_JAIL_BIN", raising=False)
    monkeypatch.delenv("AGENT6_DISABLE_SANDBOX", raising=False)
    _serve(
        tmp_path,
        pathlib.Path(jail_launcher.__file__).resolve().parent / "_bin" / "agent6-launcher",
        monkeypatch,
    )


@pytest.mark.parametrize(
    "failure", ["missing", "permissions", "format", "interpreter", "handshake"]
)
def test_unusable_supervisor_names_the_path_and_remedy_without_fallback(
    darwin: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """A broken override cannot fall through to the bundle, nor the bundle to a Linux binary."""
    binary = darwin
    if failure == "missing":
        binary.unlink()
    else:
        binary = tmp_path / "override"
        monkeypatch.setenv("AGENT6_JAIL_BIN", str(binary))
        binary.write_text(
            {
                "permissions": "#!/bin/sh\n",
                "format": "not executable",
                "interpreter": "#!/no/such/interpreter\n",
                "handshake": "#!/bin/sh\nread -r policy\necho '{}'\n",
            }[failure]
        )
        binary.chmod(0o600 if failure == "permissions" else 0o700)
    before = jail_sweep.live_launchers.copy()
    with pytest.raises(jail_launcher.JailUnavailableError) as info:
        runtime.prepare_local_execution(config_model.Config(), tmp_path, "none").close()
    text = str(info.value)
    assert str(binary) in text and "install" in text.lower() and "AGENT6_JAIL_BIN" in text
    if failure == "handshake":
        assert "handshake" in text
    assert jail_sweep.live_launchers == before


@pytest.mark.parametrize("missing", [False, True])
def test_check_identifies_the_unconfined_supervisor(
    darwin: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    missing: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    if missing:
        darwin.unlink()
    checks = check_sandbox.check_sandbox_section(config_model.Config())
    output = capsys.readouterr().out
    assert str(darwin) in output and "no sandbox" in output
    if missing:
        assert any(row.status == "FAIL" and str(darwin) in row.detail for row in checks)
    else:
        assert "commands run unconfined" in output


@pytest.mark.parametrize(("level", "status", "code"), [("auto", "FAIL", 1), ("none", "WARN", 0)])
def test_check_and_startup_name_local_access_before_autorun(
    darwin: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    level: str,
    status: str,
    code: int,
) -> None:
    """A working supervisor neither passes the jail check nor bypasses confirmation."""
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "settings.toml"
    config.write_text(f'[sandbox]\nisolation = "{level}"\nrun_commands = "allow"\n')
    assert check_cmds._cmd_check((config,), section="sandbox") == code
    check = capsys.readouterr().out
    assert f"[{status}] jail: no jail to probe" in check
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": level, "run_commands": "allow"}}
    )
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(steer_tty, "tty_prompt", mock.Mock(return_value="n"))
    with pytest.raises(preflight.SessionRefusedError):
        runtime.select_isolation(
            cfg,
            cwd=tmp_path,
            confirm_unconfined=preflight_prompts.confirm_unconfined_autorun,
            reporter=reporter.STDIO_REPORTER,
        )
    startup = capsys.readouterr().err
    assert "UNSANDBOXED" in startup and "AUTO-APPROVED" in startup
    if level == "auto":
        assert "'auto' resolved to 'none'" in startup
    for key in ("sandbox.protect_git", "sandbox.network"):
        warning = next(line for line in startup.splitlines() if key in line)
        assert "sandbox.isolation = 'full' on Linux" in warning
    for text in (check, startup):
        assert "macOS has no local sandbox" in text
        assert "commands have your filesystem, process and network access" in text
        assert "jailed commands" not in text
    assert "inside the private /tmp" not in check


@pytest.mark.parametrize(("level", "mechanism"), [("full", "namespaces"), ("partial", "Landlock")])
def test_linux_isolation_refuses_before_the_local_handshake(
    darwin: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    level: str,
    mechanism: str,
) -> None:
    """An explicit Linux level refuses with the same choices at check and startup."""
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": level}})
    with mock.patch.object(jail_session.JailSession, "open", side_effect=AssertionError("started")):
        checks = check_sandbox.check_sandbox_section(cfg)
        with pytest.raises(preflight.SessionRefusedError):
            runtime.select_isolation(
                cfg,
                cwd=tmp_path,
                confirm_unconfined=lambda *_: pytest.fail("prompted"),
                reporter=reporter.STDIO_REPORTER,
            )
    assert checks[0].status == "FAIL"
    output = capsys.readouterr()
    for text in (output.out, output.err):
        assert f"sandbox.isolation = '{level}'" in text
        assert "macOS" in text and mechanism in text and "seccomp" in text
        assert "'auto'" in text and "'none'" in text
        assert "'container'" in text and "Linux container" in text and "on Linux" in text


@pytest.mark.parametrize("entry", ["session", "background", "once", "spawn"])
def test_local_cap_refuses_before_starting_any_process(
    darwin: pathlib.Path, tmp_path: pathlib.Path, entry: str
) -> None:
    """Neither an unavailable launcher nor the direct subprocess paths can hide a lost cap."""
    darwin.unlink()
    policy = kinds.JailPolicy(
        cwd=tmp_path, argv=("/bin/true",), isolation="none", network="host", memory_limit_mib=128
    )
    with (
        mock.patch.object(
            jail.subprocess, "Popen", side_effect=AssertionError("started a process")
        ),
        pytest.raises(jail_launcher.JailUnavailableError) as info,
    ):
        if entry == "session":
            jail_session.JailSession.open(policy)
        elif entry == "background":
            jail_jobs.start_in_jail(policy, outcome_dir=tmp_path / "job")
        elif entry == "once":
            jail.run_in_jail(policy)
        else:
            jail.spawn_in_jail(policy)
    text = str(info.value)
    assert "sandbox.memory_limit_mib" in text and "-1" in text and "Linux" in text


def test_uncapped_direct_commands_need_no_supervisor(
    darwin: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    darwin.unlink()
    policy = kinds.JailPolicy(cwd=tmp_path, argv=("/bin/echo", "direct"), isolation="none")
    assert jail.run_in_jail(policy).stdout == "direct\n"
    child = jail.spawn_in_jail(policy, stdout=subprocess.PIPE)
    try:
        assert child.popen.communicate(timeout=10)[0] == b"direct\n"
    finally:
        child.close()


def test_check_and_startup_refuse_the_same_local_cap(
    darwin: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = config_model.Config.model_validate({"sandbox": {"memory_limit_mib": 128}})
    checks = check_sandbox.check_sandbox_section(cfg)
    output = capsys.readouterr().out
    refusal = confine.startup_refusal(cfg, "none", tmp_path)
    assert refusal and "sandbox.memory_limit_mib" in refusal
    assert any(row.status == "FAIL" and refusal in row.detail for row in checks)
    assert "per-process data-segment cap" not in output


def test_only_the_container_controls_claim_a_memory_cap(darwin: pathlib.Path) -> None:
    """The refused local cap must not look like an effective Linux limit."""
    local = config_model.Config.model_validate({"sandbox": {"memory_limit_mib": 128}})
    container = config_model.Config.model_validate(
        {"sandbox": {"isolation": "container", "memory_limit_mib": 128}}
    )
    leaf = "sandbox.memory_limit_mib"
    cap = next(c for c in target_policy.effective_controls(local, "none") if c.leaf == leaf)
    assert cap.configured == 128 and cap.effective != 128
    assert cap.owner == "unsupported" and "macOS" in cap.reason
    assert "RLIMIT_DATA" not in cap.behaviour
    inside = next(c for c in target_policy.container_controls(container) if c.leaf == leaf)
    assert inside.effective == 128 and inside.owner == "agent6" and not inside.reason


def test_supervision_does_not_promise_descendant_cleanup(
    darwin: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Leaving the group and killing its worker are distinct limits on local cleanup."""
    monkeypatch.chdir(tmp_path)
    cfg = config_model.Config()
    check_sandbox.check_sandbox_section(cfg)
    level = runtime.select_isolation(
        cfg, cwd=tmp_path, confirm_unconfined=lambda *_: True, reporter=reporter.STDIO_REPORTER
    )
    output = capsys.readouterr()
    controls = target_policy.effective_controls(cfg, level)
    isolation = next(c for c in controls if c.leaf == "sandbox.isolation")
    assert isolation.owner == "unsupported"
    for text in (output.out, output.err, isolation.behaviour):
        assert "no local sandbox" in text and "command supervisor" in text
        assert "leave the command's process group" in text
        assert "worker" in text and "whole group running" in text


@pytest.mark.parametrize("level", ["auto", "none", "container"])
def test_check_and_startup_distinguish_host_git_from_commands(
    darwin: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    level: str,
) -> None:
    """Selecting a container moves commands, not agent6's own git, off the Mac."""
    monkeypatch.chdir(tmp_path)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": level}, "container": {"exec": ["/usr/bin/env", "-i"]}}
    )
    check_sandbox.check_sandbox_section(cfg)
    runtime.select_isolation(
        cfg, cwd=tmp_path, confirm_unconfined=lambda *_: True, reporter=reporter.STDIO_REPORTER
    )
    output = capsys.readouterr()
    assert evidence.GIT_WRITABLE in output.out
    for text in (output.out, output.err):
        if level == "container":
            assert "commands run inside the selected container" in text
        assert "agent6's own git runs on the macOS host, outside any jail." in text


def test_startup_does_not_promise_a_local_memory_cap(
    darwin: pathlib.Path, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime.select_isolation(
        config_model.Config(),
        cwd=tmp_path,
        confirm_unconfined=lambda *_: True,
        reporter=reporter.STDIO_REPORTER,
    )
    warning = capsys.readouterr().err
    assert "UNSANDBOXED" in warning and "no memory cap" in warning


def test_only_the_linux_container_accepts_the_cap_on_a_mac(
    mac_platform: None,
    target: conftest.Target,
    static_launcher: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The container's internal `none` must not trigger a local refusal or launcher lookup."""
    root = target.discovery.target.host_root
    monkeypatch.delenv("AGENT6_JAIL_BIN")
    monkeypatch.setattr(container_install, "_BIN", tmp_path)
    (tmp_path / f"agent6-jail-{os.uname().machine}").symlink_to(static_launcher)
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"isolation": "container", "memory_limit_mib": 128},
            "container": {"exec": target.discovery.exec},
        }
    )
    selected = runtime.select_isolation(
        cfg, cwd=root, confirm_unconfined=lambda *_: False, reporter=reporter.STDIO_REPORTER
    )
    assert selected == "none"
    access = runtime.prepare_container_execution(
        cfg,
        root,
        runtime.container_options(cfg),
        state_dir=paths.state_dir(root),
        session_id="container-run",
        execution_id="e1",
    )
    try:
        result = access.session.run(("/bin/sh", "-c", "ulimit -d"))
        assert isinstance(result, kinds.CommandResult) and result.stdout.strip() == "131072"
        with git_jail.opener(cfg)(root) as opened:
            assert opened is None
    finally:
        assert not access.close()
    # The same numeric limit is unsupported for local execution on this host.
    local = config_model.Config.model_validate(
        {"sandbox": {"isolation": "none", "memory_limit_mib": 128}}
    )
    assert confine.startup_refusal(local, selected, root)
