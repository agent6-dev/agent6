# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The one-shot `none` path: a plain subprocess that still keeps the policy's resource caps."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import time

import pytest

from agent6 import kinds
from agent6.sandbox import capture, jail, jail_jobs
from tests import jail_cases

_CAPS = [pytest.param(64, marks=jail_cases.needs_memory_cap), 0]


@pytest.mark.parametrize("cap_mib", _CAPS)
def test_the_one_shot_none_path_applies_the_memory_cap(
    tmp_path: pathlib.Path, cap_mib: int
) -> None:
    """`memory_limit_mib` bounds a one-shot command under `none` as the launcher bounds the run's.

    The plain subprocess ran with no rlimit, so a machine tool state or a workspace setup
    command under `none` allocated past the cap the `none` warning says still applies.
    """
    result = jail.run_in_jail(
        kinds.JailPolicy(
            cwd=tmp_path,
            argv=(sys.executable, "-c", "bytearray(400 << 20)"),
            isolation="none",
            network="host",
            memory_limit_mib=cap_mib,
            timeout_s=60.0,
        )
    )
    if cap_mib:
        assert result.returncode != 0 and "MemoryError" in result.stderr
    else:
        assert result.returncode == 0


def _one_shot(
    cwd: pathlib.Path,
    script: str,
    *,
    isolation: kinds.IsolationLevel = "none",
    timeout_s: float = 60.0,
) -> kinds.CommandResult:
    """Run a shell script to its result, with no session."""
    policy = kinds.JailPolicy(
        cwd=cwd,
        argv=("sh", "-c", script),
        isolation=isolation,
        network="host",
        timeout_s=timeout_s,
    )
    return jail.run_in_jail(policy)


@pytest.mark.parametrize(
    "isolation", ["none", pytest.param("partial", marks=jail_cases.needs_partial)]
)
def test_a_one_shot_command_keeps_the_head_and_the_tail_of_a_flood(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """`none` held all of a command's output: 200 MB of it added 380 MB of memory.

    The launcher keeps the first and the last 4 MiB of both streams together, in whole reads.
    """
    flood, read = 24 << 20, 64 << 10
    result = _one_shot(
        tmp_path,
        f"printf START; head -c {flood} /dev/zero | tr '\\0' x; printf END; printf said >&2;"
        " exit 7",
        isolation=isolation,
    )
    assert result.returncode == 7, "the command runs to its end"
    assert result.stdout.startswith("STARTx") and result.stdout.endswith("xEND")
    (gap,) = capture.GAP.finditer(result.stdout)
    kept = len(result.stdout) - len("\n" + gap[0])
    assert kept + int(gap[1]) == len("START") + flood + len("END")
    assert abs(kept - (8 << 20)) <= 2 * read
    assert result.stderr == "said", "a stream that lost nothing carries no marker"


def test_a_one_shot_none_command_keeps_what_it_wrote_before_its_timeout(
    tmp_path: pathlib.Path,
) -> None:
    result = _one_shot(tmp_path, "printf early; printf late >&2; exec sleep 30", timeout_s=1.0)
    assert (result.returncode, result.timed_out) == (124, True)
    assert (result.stdout, result.stderr) == ("early", "late")


def test_a_one_shot_none_command_that_never_stops_writing_meets_its_timeout(
    tmp_path: pathlib.Path,
) -> None:
    result = _one_shot(tmp_path, "exec yes", timeout_s=1.0)
    assert (result.returncode, result.timed_out) == (124, True)
    assert 1.0 <= result.duration_s < 10.0


@pytest.mark.parametrize("timeout_s", [0.0, 30.0])
def test_a_one_shot_none_command_that_closes_its_output_still_runs_to_its_end(
    tmp_path: pathlib.Path, timeout_s: float
) -> None:
    result = _one_shot(tmp_path, "exec >&- 2>&-; sleep 0.3; exit 3", timeout_s=timeout_s)
    assert (result.returncode, result.timed_out) == (3, False)


@pytest.mark.parametrize("cap_mib", _CAPS)
def test_the_detached_none_path_applies_the_memory_cap(
    tmp_path: pathlib.Path, cap_mib: int
) -> None:
    """`memory_limit_mib` bounds a background command under `none` as it bounds a one-shot one.

    The detached `Popen` set no rlimit, so `run_command(background=true)` under `none` ran past
    the cap when no jail session served the run.
    """
    job = jail_jobs.start_in_jail(
        kinds.JailPolicy(
            cwd=tmp_path,
            argv=(sys.executable, "-c", "bytearray(400 << 20)"),
            isolation="none",
            network="host",
            memory_limit_mib=cap_mib,
            timeout_s=60.0,
        ),
        outcome_dir=tmp_path / "outcome",
    )
    deadline = time.monotonic() + 60
    while (status := job.status()).running and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not status.running
    assert (status.returncode != 0) is bool(cap_mib)
    assert job.stop() == ""
    assert job.close() == ""


@pytest.mark.parametrize("cap_mib", _CAPS)
def test_a_child_spawned_at_the_none_level_gets_the_memory_cap(
    tmp_path: pathlib.Path, cap_mib: int
) -> None:
    """`memory_limit_mib` bounds a long-lived child under `none` as it bounds a one-shot one.

    The spawner's `none` path set no rlimit, so an MCP server spawned under
    `sandbox.isolation = "none"` allocated past the cap the `none` warning says still applies.
    """
    child = jail.spawn_in_jail(
        kinds.JailPolicy(
            cwd=tmp_path,
            argv=(sys.executable, "-c", "bytearray(400 << 20)"),
            isolation="none",
            network="host",
            memory_limit_mib=cap_mib,
            timeout_s=60.0,
        ),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        returncode = child.popen.wait(timeout=60)
    finally:
        child.close()
    assert (returncode != 0) is bool(cap_mib)
