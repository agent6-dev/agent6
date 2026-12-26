# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The launcher's exec mode: the command's terminal, its exit code and a failed start."""

from __future__ import annotations

import os
import pathlib
import pty
import re
import select
import signal
import subprocess
import time

import pytest

from agent6 import kinds
from agent6.sandbox import jail
from agent6.ui.cli import exec_cmds
from tests import jail_cases


def _policy(cwd: pathlib.Path, isolation: kinds.IsolationLevel, script: str) -> kinds.JailPolicy:
    return kinds.JailPolicy(
        cwd=cwd, argv=("/bin/sh", "-c", script), isolation=isolation, network="host", timeout_s=0.0
    )


def _read_until(fd: int, pattern: bytes, timeout_s: float = 20.0) -> bytes:
    """Return the pty's output up to the first match of the pattern, failing at the timeout."""
    seen = b""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ready = select.select([fd], [], [], 0.1)[0]
        if not ready:
            continue
        try:
            chunk = os.read(fd, 65536)
        except OSError:
            break
        seen += chunk
        if re.search(pattern, seen):
            return seen
    pytest.fail(f"never saw {pattern!r} in {seen!r}")


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_the_command_runs_in_the_foreground_of_its_controlling_terminal(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """The command reads its terminal, survives Ctrl-Z, and Ctrl-C ends it with 130.

    Left in a background group of the terminal, the command stops at its first read and the
    interrupt ends the launcher. A stop nothing resumes leaves the command stopped for good.
    """
    master, slave = pty.openpty()
    try:
        proc = jail.spawn_in_jail(
            _policy(tmp_path, isolation, "read line; echo GOT-$line; exec sleep 30"),
            stdin=slave,
            stdout=slave,
            stderr=slave,
            controlling_terminal=True,
        )
    finally:
        os.close(slave)
    try:
        os.write(master, b"typed\n")
        _read_until(master, rb"GOT-typed")
        os.write(master, b"\x1a")
        time.sleep(0.5)
        os.write(master, b"\x03")
        assert proc.popen.wait(timeout=20) == 128 + signal.SIGINT
    finally:
        left = proc.close()
        os.close(master)
    assert not left


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_command_that_lost_the_foreground_reads_its_terminal_again(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A command whose child took the terminal's foreground and died still reads the terminal.

    The launcher answered the terminal's stop with SIGCONT alone. Still in a background group,
    the command stopped again at the same read, and the two looped until the command was killed.
    """
    taker = (
        "import os, signal; signal.signal(signal.SIGTTOU, signal.SIG_IGN); "
        "os.setpgid(0, 0); os.tcsetpgrp(0, os.getpgrp())"
    )
    script = f'python3 -c "{taker}"; echo TAKEN; read line; echo GOT-$line'
    master, slave = pty.openpty()
    try:
        proc = jail.spawn_in_jail(
            _policy(tmp_path, isolation, script),
            stdin=slave,
            stdout=slave,
            stderr=slave,
            controlling_terminal=True,
        )
    finally:
        os.close(slave)
    try:
        _read_until(master, rb"TAKEN")
        os.write(master, b"typed\n")
        _read_until(master, rb"GOT-typed", timeout_s=10.0)
        assert proc.popen.wait(timeout=20) == 0
    finally:
        left = proc.close()
        os.close(master)
    assert not left


@pytest.mark.parametrize("isolation", jail_cases.CONFINED)
def test_a_command_a_signal_ended_exits_128_plus_the_signal(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel
) -> None:
    """A command SIGTERM ended reports 143; every signal read as 137."""
    proc = jail.spawn_in_jail(
        _policy(tmp_path, isolation, "kill -TERM $$"),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert proc.popen.wait(timeout=20) == 128 + signal.SIGTERM
    finally:
        proc.close()


@pytest.mark.parametrize("isolation", ["none", *jail_cases.CONFINED])
@pytest.mark.parametrize(
    ("program", "reason"),
    [
        ("nosuchcmd", "No such file or directory (os error 2)"),
        ("./plain.txt", "Permission denied (os error 13)"),
    ],
)
def test_a_program_that_cannot_start_is_named_at_every_level(
    tmp_path: pathlib.Path,
    capfd: pytest.CaptureFixture[str],
    isolation: kinds.IsolationLevel,
    program: str,
    reason: str,
) -> None:
    """Unsandboxed it read as a crash of agent6, with exit 1; a launcher named no program."""
    (tmp_path / "plain.txt").write_text("text\n", encoding="utf-8")
    policy = kinds.JailPolicy(
        cwd=tmp_path, argv=(program, "arg"), isolation=isolation, network="host", timeout_s=0.0
    )
    assert exec_cmds.run_attached(policy) == 2
    assert capfd.readouterr().err.endswith(f": {program}: execution failed: {reason}\n")
