# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A steer a child has not taken yet shows in its parent's roster."""

from __future__ import annotations

import pathlib

import pytest

from agent6.harness.parallel import admission
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.parallel import work as child_work
from agent6.sessions import ipc_steer
from agent6.tools import child_tools, schema
from agent6.viewmodel.session import status as session_status
from tests.unit import test_child_questions as asked
from tests.unit import test_steer_child as steering


def _running(
    tmp_path: pathlib.Path, *, answers: bool = False
) -> tuple[parallel_dispatch.ParallelDispatcher, asked._Children, str, pathlib.Path]:
    """A run with one child that has reported its start."""
    dispatcher, children = asked._dispatcher(tmp_path, answers=answers)
    (sid,) = asked._start(dispatcher, "count the apples")
    return dispatcher, children, sid, asked._journal(dispatcher, sid)


def _take(directory: pathlib.Path, text: str) -> None:
    """Take the steer in the slot as the child does at its turn boundary, and journal it."""
    assert ipc_steer.take_steer_answer(directory) is not None
    ipc_steer.clear_steer_request(directory)
    ipc_steer.promote_queued_steer(directory)
    with (directory / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.write(f'{{"type": "steer.parent", "chars": {len(text)}, "text": "{text}"}}\n')


def test_a_steer_shows_until_the_child_takes_it(tmp_path: pathlib.Path) -> None:
    """The state says the steer waits; after the boundary the transcript holds it instead."""
    dispatcher, _children, sid, directory = _running(tmp_path)
    sent = child_work.steer(dispatcher, sid, "\nalso count the pears\nand the plums")
    assert sent == f"[parallel] child {sid}: steer queued for another turn, if any."
    line = asked._line(dispatcher, sid)
    assert line.state == "running · steer queued, not yet delivered: also count the pears"
    assert line.running
    assert line.line() == (
        f"[{sid}] attempt 1 · running · steer queued, not yet delivered: also count the pears:"
        " count the apples"
    )
    assert line.to_wire()["state"] == line.state
    # Every reader of the state compares it without the note: the child runs and holds the end.
    assert child_work.unmerged(dispatcher) == ((sid, "running"),)
    roster = child_work.roster(dispatcher)
    assert child_tools.addressed(schema.ReadBackgroundInput(wait_s=1), roster)
    # The operator's own line is built from the same words over the whole text, heading too.
    pending = session_status.queued_steer(directory)
    assert pending == (
        "PARENT STEERING (an instruction from the run that started this child):\n"
        "\nalso count the pears\nand the plums",
        0,
    )
    assert session_status.queued_steer_note(*pending).startswith(
        "steer queued, not yet delivered: PARENT STEERING (an instruction"
    )

    _take(directory, "also count the pears")
    assert asked._line(dispatcher, sid).state == "running"
    tail = child_tools._transcript(tmp_path / "state", sid, 20)
    assert tail.splitlines()[-1] == "parent: also count the pears"
    dispatcher.close(3)


def test_two_steers_show_the_first_and_count_the_second(tmp_path: pathlib.Path) -> None:
    dispatcher, _children, sid, directory = _running(tmp_path)
    child_work.steer(dispatcher, sid, "count the pears")
    child_work.steer(dispatcher, sid, "count the plums")
    child_work.steer(dispatcher, sid, "count the figs")
    assert asked._line(dispatcher, sid).state == (
        "running · steer queued, not yet delivered: count the pears (+2 more queued)"
    )
    _take(directory, "count the pears")
    assert asked._line(dispatcher, sid).state == (
        "running · steer queued, not yet delivered: count the plums (+1 more queued)"
    )
    dispatcher.close(3)


def test_the_note_follows_a_child_that_waits_on_a_question(tmp_path: pathlib.Path) -> None:
    """The note comes after whichever state the child has, and no reader mistakes it."""
    dispatcher, _children, sid, _directory = _running(tmp_path, answers=True)
    asked._journal(dispatcher, sid, asked._question(3))
    assert child_work.steer(dispatcher, sid, "count the pears") == (
        f"[parallel] child {sid} waits on question-3; the steer is delivered after question-3"
        " is answered."
    )
    line = asked._line(dispatcher, sid)
    assert line.state == (
        "waiting on question-3 · steer queued, not yet delivered: count the pears"
    )
    assert line.running
    assert child_work.unmerged(dispatcher) == ((sid, "waiting on question-3"),)
    # A second steer reads the same state: the note did not hide the question.
    assert "waits on question-3" in child_work.steer(dispatcher, sid, "count the plums")
    dispatcher.close(3)


def test_the_note_follows_a_stopping_child(tmp_path: pathlib.Path) -> None:
    dispatcher, _children = asked._dispatcher(tmp_path, answers=False)
    dispatcher.child_spawner = steering._Running()
    (sid,) = asked._start(dispatcher, "count the apples")
    asked._journal(dispatcher, sid)
    child_work.steer(dispatcher, sid, "count the pears")
    admission.stop(dispatcher, sid, "cancelled by parent")
    assert asked._line(dispatcher, sid).state == (
        "stopping · steer queued, not yet delivered: count the pears"
    )


def test_an_ended_child_shows_no_steer(tmp_path: pathlib.Path) -> None:
    """A steer the child never took stays on disk; the roster says how the child ended."""
    dispatcher, children, sid, directory = _running(tmp_path)
    child_work.steer(dispatcher, sid, "count the pears")
    children.end(sid)
    assert ipc_steer.steer_request_pending(directory)
    assert asked._line(dispatcher, sid).state == "ended, task pending"
    dispatcher.close(3)


@pytest.mark.parametrize(
    ("steer", "shown"),
    [
        ("exit", ""),
        ("  \n", ""),
        ("x" * 200, "steer queued, not yet delivered: " + "x" * 79 + "\u2026"),
        (
            "count every pear in the orchard and the plums behind the barn and the figs by the"
            " old stone wall too",
            "steer queued, not yet delivered: count every pear in the orchard and the plums"
            " behind the barn and the figs by\u2026",
        ),
    ],
)
def test_the_text_is_cut_as_a_task_is_and_a_verb_is_no_instruction(
    tmp_path: pathlib.Path, steer: str, shown: str
) -> None:
    """An operator's steer shows too: its first line, cut at a word within 80 characters."""
    dispatcher, _children, sid, directory = _running(tmp_path)
    ipc_steer.submit_steer(directory, steer)
    assert asked._line(dispatcher, sid).state == " · ".join(filter(None, ("running", shown)))
    dispatcher.close(3)
