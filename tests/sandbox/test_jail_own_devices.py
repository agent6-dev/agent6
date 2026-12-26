# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A `sandbox.extra_device_paths` entry that a `full` jail covers with a device of its own.

The launcher binds the entries, then mounts its own /dev/shm and /dev/pts over them and makes its
own /dev/ptmx. `partial` mounts nothing: a grant there opens the host's device.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import stat
import sys
from collections.abc import Iterator

import pytest

from agent6 import kinds
from agent6.app import confine, preflight, sandbox_paths
from agent6.app import reporter as app_reporter
from agent6.app.session import runtime as session_runtime
from agent6.config import model as config_model
from agent6.sandbox import detect, jail, jail_launcher
from agent6.tools import policy
from tests import jail_cases

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs the /dev/pts of Linux")

_REMOVE = "Remove the entry."
_OR_PARTIAL = (
    "Remove the entry, or set sandbox.isolation = 'partial', which grants the host's device."
)
_PTMX = "/dev/ptmx"
# In a container /dev/ptmx is a link, which the launcher takes for a device at no level.
_PTMX_IS_A_DEVICE = os.path.lexists(_PTMX) and stat.S_ISCHR(os.lstat(_PTMX).st_mode)


@pytest.fixture
def terminal() -> Iterator[str]:
    """Provide the path of a live terminal of the host."""
    master, slave = os.openpty()
    try:
        yield os.ttyname(slave)
    finally:
        os.close(master)
        os.close(slave)


def _config(*entries: str, **sandbox: str) -> config_model.Config:
    return config_model.Config.model_validate(
        {"sandbox": {"extra_device_paths": list(entries), **sandbox}}
    )


def _refusal(entry: str, own: str, change: str) -> str:
    return (
        f"sandbox.extra_device_paths: commands cannot open {entry} at sandbox.isolation = 'full',"
        f" because the jail has its own {own}. {change}"
    )


def _opens(
    root: pathlib.Path, level: kinds.IsolationLevel, device: str, *, granted: bool = True
) -> bool:
    """Return whether a command in a jail of the level opens the device for reads and writes."""
    if level == "partial" and detect.probed_environment().landlock_abi < 1:
        pytest.skip("partial isolation requires Landlock")
    cfg = _config(device) if granted else _config()
    argv = ("sh", "-c", f"exec 3<>{device}")
    built = policy.jail_policy(root, cfg, level, argv, network="none")
    return jail.run_in_jail(built).returncode == 0


@pytest.mark.needs_pty
@pytest.mark.parametrize("prefix", ["/dev/pts/", "/dev//pts/", "/dev/./pts/"])
def test_full_refuses_a_terminal_and_names_the_level_that_grants_it(
    tmp_path: pathlib.Path, terminal: str, prefix: str
) -> None:
    """The run started, and its commands got `No such file` for the granted terminal."""
    entry = prefix + pathlib.Path(terminal).name
    assert confine.config_refusal(_config("/dev/null", entry), "full", tmp_path) == _refusal(
        terminal, "/dev/pts", _OR_PARTIAL
    )


def test_full_refuses_its_own_ptmx(tmp_path: pathlib.Path) -> None:
    """No command of the run started: `rootfs setup failed: File exists`."""
    change = _OR_PARTIAL if _PTMX_IS_A_DEVICE else _REMOVE
    refusal = confine.config_refusal(_config(_PTMX), "full", tmp_path)
    assert refusal == _refusal(_PTMX, _PTMX, change)


@pytest.mark.parametrize("entry", ["/dev/pts/ptmx", "/dev/pts", "/dev/shm"])
def test_full_refuses_what_partial_does_not_open_either(tmp_path: pathlib.Path, entry: str) -> None:
    """/dev/pts/ptmx opened the jail's own terminals under the name of the host's.

    The host keeps its own closed, and a folder is no device, so no level is named as the way.
    """
    own = "/dev/pts" if entry.startswith("/dev/pts") else "/dev/shm"
    assert confine.config_refusal(_config(entry), "full", tmp_path) == _refusal(entry, own, _REMOVE)


def test_a_run_is_refused_before_its_session_is_made(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run made its session, and each command failed in it."""
    host = dataclasses.replace(detect.probed_environment(), userns_supported=True)
    monkeypatch.setattr(detect, "probed_environment", lambda: host)
    said: list[str] = []

    def unasked(_level: str, _cfg: config_model.Config) -> bool:
        raise AssertionError("a refused run asks nothing")

    with pytest.raises(preflight.SessionRefusedError):
        session_runtime.select_isolation(
            _config("/dev/pts/ptmx", isolation="full"),
            cwd=tmp_path,
            confirm_unconfined=unasked,
            reporter=app_reporter.Reporter(out=said.append, err=said.append),
        )
    assert said == [f"REFUSING: {_refusal('/dev/pts/ptmx', '/dev/pts', _REMOVE)}"]


@pytest.mark.needs_pty
@pytest.mark.parametrize("isolation", ["partial", "none", "container"])
def test_no_other_level_refuses_a_terminal(
    tmp_path: pathlib.Path, terminal: str, isolation: str
) -> None:
    """`full` alone has devices of its own."""
    level: kinds.IsolationLevel = "partial" if isolation == "partial" else "none"
    cfg = _config(terminal, "/dev/pts/ptmx", _PTMX, isolation=isolation)
    assert confine.config_refusal(cfg, level, tmp_path) is None


@pytest.mark.needs_pty
@pytest.mark.parametrize(("level", "modes"), [("full", []), ("partial", ["rw"])])
def test_check_sandbox_lists_a_terminal_only_where_the_level_grants_it(
    tmp_path: pathlib.Path, terminal: str, level: kinds.IsolationLevel, modes: list[str]
) -> None:
    """`check sandbox` listed a terminal as `rw` at `full`."""
    cfg = _config(terminal)
    grants = policy.resolve_grants(cfg, tmp_path)
    ws = policy.workspace_for(cfg, tmp_path, grants=grants)
    rows = sandbox_paths.command_rows(cfg, ws, grants, level, None, 6)
    assert [row.mode for row in rows if row.path == pathlib.Path(terminal)] == modes


@pytest.mark.needs_namespaces
@pytest.mark.needs_pty
def test_a_command_at_full_opens_no_device_the_refusal_names(
    tmp_path: pathlib.Path, terminal: str
) -> None:
    """The refusal's reason holds in the jail the config would have started."""
    assert not _opens(tmp_path, "full", terminal)
    with pytest.raises(jail_launcher.JailUnavailableError):
        _opens(tmp_path, "full", _PTMX)
    # The jail's own, whatever the host's mode: no entry grants it here.
    assert _opens(tmp_path, "full", "/dev/pts/ptmx", granted=False)


@pytest.mark.parametrize("level", [jail_cases.PARTIAL])
@pytest.mark.needs_pty
def test_a_command_at_partial_opens_each_device_the_refusal_says_it_grants(
    tmp_path: pathlib.Path, terminal: str, level: kinds.IsolationLevel
) -> None:
    """The refusal sends the operator to `partial` for these entries alone."""
    for device in (terminal, _PTMX) if _PTMX_IS_A_DEVICE else (terminal,):
        refusal = confine.config_refusal(_config(device), "full", tmp_path)
        assert refusal is not None and refusal.endswith(_OR_PARTIAL)
        assert not _opens(tmp_path, level, device, granted=False)
        assert _opens(tmp_path, level, device)


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_a_device_the_jail_has_no_copy_of_still_opens(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """The check refuses only what the jail's own devices cover."""
    fuse = "/dev/fuse"
    if not os.access(fuse, os.R_OK | os.W_OK):
        pytest.skip("no /dev/fuse this user opens")
    assert confine.config_refusal(_config(fuse), level, tmp_path) is None
    assert _opens(tmp_path, level, fuse)


@pytest.mark.parametrize("level", jail_cases.CONFINED)
def test_a_terminal_the_host_lacks_keeps_the_launchers_refusal(
    tmp_path: pathlib.Path, level: kinds.IsolationLevel
) -> None:
    """The way out of a mistyped terminal is its name, not another level."""
    missing = "/dev/pts/999999"
    assert confine.config_refusal(_config(missing), level, tmp_path) is None
    with pytest.raises(
        jail_launcher.JailUnavailableError, match=f"extra_device path {missing} is not present"
    ):
        _opens(tmp_path, level, missing)
