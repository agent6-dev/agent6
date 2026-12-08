# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A jailed command signals only the processes of its own jail.

Under `partial` the launcher's Landlock scope (ABI 6, Linux 6.12) holds the line; under `full`
the PID namespace hides every process outside the jail.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import time

import pytest

from agent6 import kinds
from agent6.config import model as config_model
from agent6.sandbox import detect, jail_session
from agent6.tools import policy

_LEVELS = [pytest.param("full", marks=pytest.mark.needs_namespaces), "partial"]


def _session(root: pathlib.Path, isolation: kinds.IsolationLevel) -> jail_session.JailSession:
    """Open a run's session with the policy a run's commands get, on no network of their own."""
    if isolation == "partial" and (abi := detect.probe_landlock_abi()) < 6:
        pytest.skip(f"Landlock ABI 6 (Linux 6.12) scopes signals; this kernel has ABI {abi}")
    network: kinds.NetworkMode = "none" if isolation == "full" else "host"
    built = policy.jail_policy(root, config_model.Config(), isolation, (), network=network)
    return jail_session.JailSession.open(built)


def _run(session: jail_session.JailSession, script: str) -> kinds.CommandResult:
    res = session.run(("/bin/sh", "-c", script), timeout_s=30.0)
    assert isinstance(res, kinds.CommandResult), "a run with no check-in always completes"
    return res


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_command_cannot_signal_the_agent_or_a_host_process(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """Neither the agent (signal 0) nor another host process (SIGTERM) can be reached."""
    session = _session(tmp_path, isolation)
    host = subprocess.Popen(("sleep", "60"))
    try:
        res = _run(
            session,
            f"kill -TERM {host.pid}; host=$?; kill -0 {os.getpid()}; echo $host $?",
        )
        time.sleep(0.2)
        assert host.poll() is None, "the host process died: the command's SIGTERM landed"
        assert res.stdout.split() == ["1", "1"], res
        if isolation == "partial":
            assert res.stderr.count("Operation not permitted") == 2, res.stderr
    finally:
        session.close()
        host.kill()
        host.wait()


@pytest.mark.parametrize("isolation", _LEVELS)
def test_a_command_can_stop_an_earlier_background_job(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The scope is the launcher's, not a job's: a later command stops a server started earlier."""
    session = _session(tmp_path, isolation)
    marker = tmp_path / "server.pid"
    try:
        handle = session.start_background(("/bin/sh", "-c", f"echo $$ > {marker}; exec sleep 60"))
        deadline = time.monotonic() + 5
        while not (marker.exists() and marker.read_text().strip()):
            assert time.monotonic() < deadline, "the server never wrote its pid"
            time.sleep(0.02)
        res = _run(session, f"kill -TERM {marker.read_text().strip()}")
        assert res.returncode == 0, res.stderr
        deadline = time.monotonic() + 5
        status = session.status_background(handle)
        while status.running and time.monotonic() < deadline:
            time.sleep(0.02)
            status = session.status_background(handle)
        assert (status.running, status.returncode) == (False, 143), status
    finally:
        session.close()
