# SPDX-License-Identifier: Apache-2.0
"""Task notices on the provider wire and in the run journal."""

from __future__ import annotations

import pathlib

import pytest

from tests.unit import test_opening_task as opening
from tests.unit import test_operator_bridges_in_a_turn as bridges


@pytest.mark.parametrize(
    ("interval", "expected"), [(None, [20]), (0, []), (5, [5, 10, 15]), (1, [1, 2, 3])]
)
def test_stuck_notices(tmp_path: pathlib.Path, interval: int | None, expected: list[int]) -> None:
    """Count completed turns from first focus and stop after three notices."""
    settings = {} if interval is None else {"task_stuck_notice_after_turns": interval}
    run = opening._Run(tmp_path, **settings)
    add = bridges._tool_call("add_task", {"title": "Write parser"}, "add")
    reads = [
        bridges._tool_call("read_file", {"path": "README.md", "limit": n}, f"read-{n}")
        for n in range(1, 22)
    ]
    assert run.play(add, *reads) == "max_turns"
    assert "Current task (0002)" in run.calls[1]
    assert [row["turns"] for row in run.events("nudge.task_stuck")] == expected
    assert run.calls[-1].count("without concluding it") == len(expected)
    for n in expected:
        unit = "turn" if n == 1 else "turns"
        text = f"You have spent {n} {unit} on the current task (0002: Write parser)"
        assert text not in run.calls[n]
        assert text in run.calls[n + 1]
