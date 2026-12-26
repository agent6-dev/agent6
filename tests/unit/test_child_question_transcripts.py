# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A child's question in the child's transcript, in its parent's, and on the child's row."""

from __future__ import annotations

import io
import json
import os
import pathlib
import time
from typing import Any

import pytest

from agent6.sessions import child_dispatch, process
from agent6.ui.cli import console_render, sessions_children
from agent6.ui.tui import dashboard_children
from agent6.viewmodel import children, transcript, transcript_style
from tests import launch_env

CHILD = "atlas-p1-l1"
_KEEP: dict[str, Any] = {"question": "Keep the cache?", "options": []}
_PORT: dict[str, Any] = {"question": "Which port?", "options": ["80", "8080"]}


def _call(call_id: int, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool.call", "name": name, "args_preview": args, "call_id": call_id}


def _result(call_id: int, name: str, summary: str) -> dict[str, Any]:
    row = {"type": "tool.result", "name": name, "ok": True, "summary": summary}
    return {**row, "call_id": call_id}


def _prompt(number: int, asked: dict[str, Any], *, wait: bool) -> dict[str, Any]:
    row = {"type": "question.prompt", "id": f"question-{number}", "questions": [asked]}
    return {**row, "call_id": number, "wait": wait}


def _answer(question: str, answer: str, source: str, by: str) -> dict[str, Any]:
    """Return a `question.answer` row; `by` is "" where the journal names no answerer."""
    row = {"type": "question.answer", "id": question, "answers": [answer], "source": source}
    return {**row, "unseen": False, **({"answered_by": by} if by else {})}


# The child queues question-1, then waits on question-2.
_ASKED: list[dict[str, Any]] = [
    _call(1, "ask_user", {"questions": [_KEEP], "wait": False}),
    _prompt(1, _KEEP, wait=False),
    _result(1, "ask_user", "queued"),
    _call(2, "ask_user", {"questions": [_PORT]}),
    _prompt(2, _PORT, wait=True),
]


def _printed(rows: list[dict[str, Any]]) -> list[str]:
    """Return the lines the web and the TUI draw for a journal's rows."""
    return [
        "".join(text for text, _style in line)
        for item in transcript.fold_transcript(rows)
        for line in transcript_style.item_lines(item, detail="collapsed")
    ]


def _console(rows: list[dict[str, Any]]) -> list[str]:
    """Return the lines `agent6 run` and `agent6 attach` print for the rows, fed one by one."""
    out = io.StringIO()
    view = console_render.ConsoleView(out)
    for row in rows:
        view.feed(row)
    view.close()
    return out.getvalue().splitlines()


@pytest.mark.parametrize(
    ("source", "by", "words"),
    [
        ("parent", "parent", " by parent"),
        ("frontend", "", ""),  # the operator beat the parent; a journal from before the field
    ],
)
def test_the_childs_transcript_says_when_its_parent_answered(
    source: str, by: str, words: str
) -> None:
    """A late answer read `question-1 answered: yes`, the operator's words, whoever gave it."""
    queued = [
        "── question-1 queued: Keep the cache? ──",
        "→ ask_user  Keep the cache?",
        "  └ queued",
    ]
    assert _printed(_ASKED) == [*queued, "→ ask_user  Which port?  · awaiting answer"]

    answered = [
        *_ASKED,
        _answer("question-2", "8080", source, by),
        _result(2, "ask_user", f"1/1 answered{words}"),
        _answer("question-1", "yes", "late", by),
    ]
    settled = [
        "→ ask_user  Which port?",
        f"  └ 1/1 answered{words}",
        f"── question-1 answered{words}: yes ──",
    ]
    assert _printed(answered) == [*queued, *settled]
    assert _console(answered)[-3:] == [f"  {line}" for line in settled]


@pytest.mark.parametrize("beaten", [False, True])
def test_the_parents_transcript_holds_the_question_the_call_and_the_answer(beaten: bool) -> None:
    """The rows read in the one form of every child activity; the call says who was first."""
    activity = {"type": "parallel.child_activity", "child": CHILD, "detail": "question-2"}
    said = "already answered from another surface" if beaten else "answered"
    rows = [
        {**activity, "activity": "asked"},
        _call(3, "answer_child", {"id": CHILD, "question": "question-2", "answers": ["8080"]}),
        _result(3, "answer_child", f"child {CHILD} question-2: {said}"),
        {**activity, "activity": "answered"},
    ]
    shown = [
        f"── child {CHILD} asked: question-2 ──",
        f"→ answer_child  id={CHILD}",
        f"  └ child {CHILD} question-2: {said}",
        f"── child {CHILD} answered: question-2 ──",
    ]
    assert _printed(rows) == shown
    assert _console(rows) == [f"  {line}" for line in shown]


@pytest.mark.parametrize(
    ("asked", "status"),
    [(_ASKED[3:], "waiting · question 2m"), (_ASKED[:3], "running · 1 question pending")],
    ids=["waiting", "queued"],
)
def test_the_childs_row_shows_its_status_and_no_word_of_the_question(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    asked: list[dict[str, Any]],
    status: str,
) -> None:
    """`asked` and `answered` are rows of the parent's transcript alone."""
    runs, at = tmp_path / "sessions" / "runs", time.time() - 150
    start = {"type": "session.start", "mode": "run", "user_task": "write the port"}
    activity = {"type": "parallel.child_activity", "child": CHILD, "activity": "asked"}
    for name, rows in (("atlas", [activity]), (CHILD, asked)):
        (runs / name).mkdir(parents=True)
        journal = "".join(json.dumps({**row, "ts": at}) + "\n" for row in [start, *rows])
        (runs / name / "logs.jsonl").write_text(journal, encoding="utf-8")
        process.write_worker_pid(runs / name, os.getpid())
    launch_env.dispatched(runs / CHILD, parent="atlas", parent_answers=True)
    record = child_dispatch.DispatchRecord(
        identity="atlas-p1",
        source="model",
        owner="exec-1",
        turn=1,
        base="a" * 40,
        spec="",
        children=(
            child_dispatch.ChildRecord(
                session_id=CHILD, number=1, task="write the port", submitted=True, reported=True
            ),
        ),
        state="running",
    )
    child_dispatch.write_record(runs / "atlas", record, now=at)

    (row,) = children.children_of(runs / "atlas")
    assert row.status_label == status
    assert str(dashboard_children.child_cells(row)[2]) == status
    sessions_children.print_children(sessions_children.read_children(runs / "atlas", tips=None))
    printed = capsys.readouterr().out.splitlines()[1]
    assert printed == f"  atlas-p1 attempt 1  {CHILD}  {status}  ?"  # no model is recorded
