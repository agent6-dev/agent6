# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""How the launcher waits for a command's end."""

from __future__ import annotations

import pathlib
import time

import pytest

from agent6 import kinds
from agent6.sandbox import jail, jail_launcher, jail_session
from tests import jail_cases


def _policy(root: pathlib.Path, isolation: kinds.IsolationLevel, script: str) -> kinds.JailPolicy:
    argv = ("/bin/sh", "-c", script)
    return kinds.JailPolicy(
        cwd=root, argv=argv, isolation=isolation, network="none", timeout_s=30.0
    )


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_launcher_started_with_sigchld_ignored_still_reads_the_exit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, isolation: kinds.IsolationLevel
) -> None:
    """An inherited SIG_IGN let the kernel reap every command before the launcher read its exit.

    A one-off launch and a session command then both read as rc 127.
    """
    wrapper = tmp_path / "launcher-sigchld-ignored"
    wrapper.write_text(
        "#!/bin/sh\n"
        f'exec /usr/bin/env --ignore-signal=CHLD {jail_launcher.require_jail_binary()} "$@"\n'
    )
    wrapper.chmod(0o755)
    monkeypatch.setenv("AGENT6_JAIL_BIN", str(wrapper))
    root = tmp_path / "workspace"
    root.mkdir()
    policy = _policy(root, isolation, "echo hi; exit 3")
    once = jail.run_in_jail(policy)
    assert (once.returncode, once.stdout.strip()) == (3, "hi"), once
    session = jail_session.JailSession.open(policy)
    try:
        served = session.run(policy.argv, timeout_s=30.0)
    finally:
        session.close()
    assert isinstance(served, kinds.CommandResult)
    assert (served.returncode, served.stdout.strip()) == (3, "hi"), served


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_grandchild_holding_the_pipe_ends_the_capture_two_seconds_later(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The command's end is its own exit, never the end of its pipes.

    A process that left the command's group keeps stdout open; the capture gives up 2 s after
    the exit and says why, instead of waiting for that process.
    """
    # The command waits until the process has left its group: the group's kill would end it.
    script = (
        "setsid sh -c 'echo $$ > left; exec sleep 60' &"
        " until [ -s left ]; do sleep 0.01; done; echo done"
    )
    start = time.monotonic()
    res = jail.run_in_jail(_policy(tmp_path, isolation, script))
    elapsed = time.monotonic() - start
    assert (res.returncode, res.stdout.strip()) == (0, "done"), res
    assert "output capture ended early: a process still holds its pipe" in res.stderr, res
    assert 2.0 <= elapsed < 20.0, elapsed
