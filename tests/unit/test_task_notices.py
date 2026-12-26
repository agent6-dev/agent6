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


@pytest.mark.parametrize(("after", "expected"), [(None, 3), (0, 0), (1, 1), (5, 5)])
def test_settled_notice(tmp_path: pathlib.Path, after: int | None, expected: int) -> None:
    """An edit arms one notice after the configured number of read-only turns."""
    settings = {} if after is None else {"settled_notice_after_turns": after}
    run = opening._Run(tmp_path, **settings)
    edit = bridges._tool_call("apply_edit", {"path": "parser.py", "new_string": "pass\n"}, "edit")
    assert run.play(edit, *(opening._read(i) for i in range(7))) == "max_turns"
    assert (tmp_path / "repo" / "parser.py").read_text() == "pass\n"
    events = run.events("nudge.verify_settled")
    if not expected:
        assert not events
        assert '<harness topic="settled">' not in run.calls[-1]
        return
    assert [(e["idle"], e["turn"]) for e in events] == [(expected, expected + 1)]
    unit = "turn" if expected == 1 else "turns"
    text = (
        f'<harness topic="settled">The last {expected} {unit} changed nothing; '
        "finish_session ends the run.</harness>"
    )
    assert text not in run.calls[expected]
    assert text in run.calls[expected + 1]
    assert run.calls[-1].count(text) == 1


@pytest.mark.parametrize(("setting", "returns"), [(None, 3), (0, 0), (1, 1), (5, 5)])
def test_task_finish_retries(tmp_path: pathlib.Path, setting: int | None, returns: int) -> None:
    """A title cannot turn a model task into an operator task."""
    settings = {} if setting is None else {"task_finish_retries": setting}
    run = opening._Run(tmp_path, **settings)
    add = bridges._tool_call("add_task", {"title": "Parser (queued by the operator)"}, "add")
    assert run.play(add, *(opening._finish(i) for i in range(7))) == "finish_session"
    assert len(run.calls) == returns + 2
    assert [e["turn"] for e in run.events("finish.refused.tasks")] == list(range(2, returns + 2))
    assert run.calls[-1].count("finish_session deferred:") == returns
    if setting is None:
        assert "the run ends once the list is clear, or on the 4th call." in run.calls[-1]
    elif returns:
        assert f"{returns} for model-created tasks" in run.calls[-1]


@pytest.mark.parametrize(("setting", "returns"), [(0, 3), (1, 3), (5, 5)])
def test_mixed_finish_limits(tmp_path: pathlib.Path, setting: int, returns: int) -> None:
    """Handover releases the queue before the model adds another task."""
    run = opening._Run(tmp_path, task_finish_retries=setting)
    add = bridges._tool_call("add_task", {"title": "Parser"}, "add")
    assert (
        run.play(opening._finish(1), add, *(opening._finish(i) for i in range(3, 10)), queue_at=0)
        == "finish_session"
    )
    assert [e["turn"] for e in run.events("finish.refused.tasks")] == list(range(3, returns + 3))
    text = run.calls[-1]
    assert text.count("- 0003: Parser") == setting
    assert text.count("(queued by the operator)") == 3
    assert f"{setting} for model-created tasks, 3 for operator-queued tasks" in text


def test_queue_still_returns_three_finishes(tmp_path: pathlib.Path) -> None:
    run = opening._Run(tmp_path, task_finish_retries=0)
    assert run.play(*(opening._finish(i) for i in range(5)), queue_at=0) == "finish_session"
    assert [e["turn"] for e in run.events("finish.refused.tasks")] == [2, 3, 4]
