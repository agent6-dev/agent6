# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The reachability note fires on the second consecutive exec failure of a host binary.

A nonzero exit, an absent binary, a different binary or a later call draws none.
"""

from __future__ import annotations

import os
import pathlib
import shutil

import pytest

from agent6 import host_path
from agent6.harness import guards, loop_state
from agent6.sessions import journal
from agent6.tools import results


def _exec(*, exec_failed: bool) -> results.ExecResult:
    return results.ExecResult(
        returncode=127, stdout="", stderr="not executable", duration_s=0.0, exec_failed=exec_failed
    )


def test_the_second_exec_failure_of_a_host_binary_draws_one_note(tmp_path: pathlib.Path) -> None:
    """Finding an executable on the host says nothing about why run_command failed to start it."""
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    binary = tmp_path / "local-tool"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o700)
    argv = {"argv": [str(binary)]}
    assert guards.unreachable_tool(state, "run_command", argv, _exec(exec_failed=True)) is None
    note = guards.unreachable_tool(state, "run_command", argv, _exec(exec_failed=True))
    assert note is not None
    assert note.text == (
        f'<harness topic="tool">`{binary}` is an executable file on this machine.'
        " `run_command` failed to start it twice in a row.</harness>"
    )
    assert note.event == journal.JailToolUnreachable(binary=str(binary))
    assert note.log == (
        f"LOOP: {binary} is executable on the host; run_command failed to start it twice in a row"
    )
    assert state.reach.warned is True
    assert guards.unreachable_tool(state, "run_command", argv, _exec(exec_failed=True)) is None


@pytest.mark.parametrize("executable", [False, True])
def test_a_dropped_path_entry_can_explain_exec_failures_without_running_the_tool(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, executable: bool
) -> None:
    """Only an executable in the dropped directory draws a note, never a host launch."""
    (tmp_path / ".git").mkdir()
    directory = tmp_path / "bin"
    directory.mkdir()
    binary = directory / "workspace-only"
    marker = tmp_path / "ran"
    binary.write_text(f'#!/bin/sh\n: > "{marker}"\n')
    binary.chmod(0o700 if executable else 0o600)
    monkeypatch.setenv(host_path.SKIPPED_ENV, "")
    monkeypatch.setenv("PATH", os.pathsep.join([str(directory), "/usr/bin"]))
    host_path.drop_workspace(tmp_path)
    assert host_path.skipped_entries() == [str(directory)]
    assert shutil.which(binary.name) is None

    state = loop_state.LoopState(original_task="t", tool_calls=0)
    argv = {"argv": [binary.name]}
    notes = [
        guards.unreachable_tool(state, "run_command", argv, _exec(exec_failed=True))
        for _ in range(3)
    ]
    assert [n is not None for n in notes] == [False, executable, False]
    assert os.environ["PATH"] == "/usr/bin"
    assert not marker.exists()


def test_a_nonzero_exit_an_absent_binary_or_another_tool_is_no_reach_problem() -> None:
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    exited = {"argv": ["sh", "-c", "exit 1"]}
    for _ in range(3):
        assert (
            guards.unreachable_tool(state, "run_command", exited, _exec(exec_failed=False)) is None
        )
    missing = {"argv": ["no-such-binary-on-this-host"]}
    for _ in range(3):
        assert (
            guards.unreachable_tool(state, "run_command", missing, _exec(exec_failed=True)) is None
        )
    assert (
        guards.unreachable_tool(
            state, "read_file", {"path": "x"}, results.RawResult({"content": ""})
        )
        is None
    )
