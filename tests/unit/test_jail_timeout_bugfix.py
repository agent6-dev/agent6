# SPDX-License-Identifier: Apache-2.0
"""A launcher that hangs past the timeout is killed with its process group and reads as rc 124.

A fake launcher script backgrounds a process that inherits the stdout pipe and blocks, so
communicate() never sees EOF.
"""

from __future__ import annotations

import pathlib
import select
import stat
import subprocess
import time
from typing import Any

import pytest

from agent6 import kinds
from agent6.sandbox import jail, jail_launcher
from agent6.sessions import process


@pytest.mark.parametrize("timed_out", [False, True])
def test_launcher_result_preserves_timeout_fact(timed_out: bool) -> None:
    """The launcher distinguishes its deadline from a child's own exit 124."""
    result = jail.result_from_json({"returncode": 124, "timed_out": timed_out}, ("sh",), 1.0)
    assert result.returncode == 124
    assert result.timed_out is timed_out


def _write_fake_launcher(tmp_path: pathlib.Path) -> pathlib.Path:
    script = tmp_path / "fake-jail.sh"
    script.write_text("#!/bin/sh\nsleep 600 &\necho $!\nwait\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC | stat.S_IRUSR)
    return script


def test_jail_timeout_returns_124_and_kills_group(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jail, "_LAUNCHER_GRACE_S", 0.25)
    fake = _write_fake_launcher(tmp_path)
    monkeypatch.setattr(jail_launcher, "locate_jail_binary", lambda: fake)

    def policy_spec(policy: kinds.JailPolicy) -> dict[str, object]:
        return {}

    monkeypatch.setattr(jail_launcher, "policy_spec", policy_spec)

    # The fake launcher has no PID namespace, so it runs as `partial`, the level that sweeps.
    policy = kinds.JailPolicy(
        cwd=tmp_path,
        argv=("/bin/true",),
        isolation="partial",
        network="none",
        timeout_s=0.25,
    )

    collect = jail._launcher_result
    pid: int | None = None

    def after_fork(launcher: subprocess.Popen[bytes], *args: Any) -> kinds.CommandResult:
        nonlocal pid
        assert launcher.stdout is not None
        assert select.select([launcher.stdout], [], [], 5)[0], "launcher did not fork"
        pid = int(launcher.stdout.readline())
        return collect(launcher, *args)

    monkeypatch.setattr(jail, "_launcher_result", after_fork)
    start = time.monotonic()
    result = jail.run_in_jail(policy)
    elapsed = time.monotonic() - start

    # Must return the documented timeout contract, not raise.
    assert result.returncode == 124
    assert result.timed_out
    assert result.argv == ("/bin/true",)
    # Bounded: must not block for the full 600s sleep.
    assert elapsed < 30.0

    assert pid is not None and not process.pid_alive(pid), "grandchild still alive after group kill"
