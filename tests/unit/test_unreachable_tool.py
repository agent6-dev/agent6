# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The sandbox-reachability note fires on the second consecutive jail exec failure of a host binary.

A nonzero exit, an absent binary, a different binary or a later call draws none.
"""

from __future__ import annotations

import pathlib

from agent6.harness import guards, loop_state
from agent6.sessions import journal
from agent6.tools import results


def _exec(*, exec_failed: bool) -> results.ExecResult:
    return results.ExecResult(
        returncode=127, stdout="", stderr="not executable", duration_s=0.0, exec_failed=exec_failed
    )


def test_the_second_exec_failure_of_a_host_binary_draws_one_note(tmp_path: pathlib.Path) -> None:
    """An executable outside PATH says nothing about the cause of the sandbox failures."""
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    binary = tmp_path / "local-tool"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o700)
    argv = {"argv": [str(binary)]}
    assert guards.unreachable_tool(state, "run_command", argv, _exec(exec_failed=True)) is None
    note = guards.unreachable_tool(state, "run_command", argv, _exec(exec_failed=True))
    assert note is not None
    assert note.text == (
        f'<harness topic="tool">`{binary}` is an executable file on this machine, and the sandbox'
        " has failed to execute it twice in a row.</harness>"
    )
    assert note.event == journal.JailToolUnreachable(binary=str(binary))
    assert note.log == f"LOOP: sandbox tool unreachable: {binary} exists on host, fails in jail"
    assert state.reach.warned is True
    assert guards.unreachable_tool(state, "run_command", argv, _exec(exec_failed=True)) is None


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
