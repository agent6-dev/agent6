# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Which launches sweep the agent's children after a jailed command."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

# A fresh process: whether one is a subreaper lasts for its life, and the test process may be.
_PROBE = """
import pathlib, subprocess, sys

from agent6 import kinds
from agent6.sandbox import jail, jail_sweep

root = pathlib.Path(sys.argv[1])
scans = []
scan = jail_sweep.own_children


def counted():
    scans.append(1)
    return scan()


jail_sweep.own_children = counted


def policy(isolation, *argv):
    return kinds.JailPolicy(
        cwd=root, argv=argv, isolation=isolation, network="none", timeout_s=30.0
    )


def close_a_running_command(isolation):
    child = jail.spawn_in_jail(
        policy(isolation, "/bin/sh", "-c", "echo up; exec sleep 60"),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert child.stdout.readline() == b"up\\n"
    assert child.close() == frozenset()


assert jail.run_in_jail(policy("full", "/bin/true")).returncode == 0
close_a_running_command("full")
print("scans under full:", len(scans))
assert jail.run_in_jail(policy("partial", "/bin/true")).returncode == 0
print("scans after partial:", len(scans))
close_a_running_command("full")
print("children left:", sorted(scan()))
"""


@pytest.mark.needs_namespaces
def test_a_full_launch_scans_only_in_a_process_that_adopts_orphans(
    tmp_path: pathlib.Path,
) -> None:
    """Under `full` every launch read each `/proc/<pid>/stat` before and after the command.

    The PID namespace ends every process with the launcher, so the scans only cost time. A
    process that a `partial` launch made a subreaper still scans: it adopts the dead init of a
    `full` launcher it killed, which stayed a zombie for the life of the process.
    """
    done = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    lines = dict(line.split(": ", 1) for line in done.stdout.splitlines())
    assert lines["scans under full"] == "0"
    assert int(lines["scans after partial"]) > 0
    assert lines["children left"] == "[]"
