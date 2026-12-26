# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A finish that did not end the session shows as a call that says why; an accepted one does not."""

from __future__ import annotations

import io
import json
import pathlib
from typing import Any

import pytest

from agent6.sessions import journal, journal_gates, journal_operator
from agent6.ui.acp import model as acp_model
from agent6.ui.acp import updates
from agent6.ui.cli import console_render
from agent6.ui.web import model as web_model
from agent6.viewmodel import transcript, transcript_items
from tests.unit import test_opening_task as opening
from tests.unit import test_operator_bridges_in_a_turn as bridges

_START: dict[str, Any] = {"type": "session.start", "user_task": "t", "mode": "run"}
_CALL: dict[str, Any] = {"type": "model.call", "actor": "worker"}
_STOP: dict[str, Any] = {"type": "session.stop", "reason": "finish_session"}


def _finish(call_id: int, *, ok: bool = True, summary: str = "ok") -> list[dict[str, Any]]:
    name = {"name": "finish_session", "call_id": call_id}
    return [
        _CALL,
        {"type": "tool.call", **name, "args_preview": {"summary": "All done."}},
        {"type": "tool.result", **name, "ok": ok, "summary": summary},
    ]


def _row(event: journal.Event) -> dict[str, Any]:
    return {"type": event.TYPE, **event.model_dump(mode="json", exclude_none=True)}


def _calls(rows: list[dict[str, Any]]) -> list[transcript_items.TranscriptItem]:
    return [item for item in transcript.fold_transcript(rows) if item.kind == "tool"]


def test_a_finish_sent_back_for_open_tasks_shows_on_a_real_journal(tmp_path: pathlib.Path) -> None:
    """The conversation showed only the model's repeated words, and no sign of a refusal."""
    run = opening._Run(tmp_path)
    add = bridges._tool_call("add_task", {"title": "Parser"}, "add")
    assert run.play(add, *(opening._finish(i) for i in range(5))) == "finish_session"
    rows = [json.loads(line) for line in run.session.logs_path.read_text().splitlines()]
    assert len(run.events("finish.refused.tasks")) == 3
    added, *finishes = _calls(rows)
    assert added.name == "add_task"
    assert [(i.name, i.ok, i.detail) for i in finishes] == [
        ("finish_session", False, "refused: tasks are open")
    ] * 3
    # The fourth is the one that ended the run: only its end line says so.
    assert [i.kind for i in transcript.fold_transcript(rows)][-1] == "done"


@pytest.mark.parametrize(
    ("event", "why"),
    [
        (
            journal_gates.FinishRefusedChildren(turn=1, children=("a", "c"), trigger="x"),
            "pending children: a, c",
        ),
        (
            journal_gates.FinishRefusedContract(turn=1, problems=("no `result`", "bad")),
            "the result does not fit its schema: no `result`; bad",
        ),
        (
            journal_gates.FinishRefusedMetric(turn=1, nudges_used=1, budget_remaining=0.62),
            "62% of the metric run's budget is left",
        ),
        (
            journal_gates.FinishRefusedReview(turn=1, ending="finish_session"),
            "the review panel rejected it",
        ),
        (
            journal_gates.FinishRefusedTasks(turn=1, nudges_used=1, trigger="finish_session"),
            "tasks are open",
        ),
        (
            journal_gates.FinishRefusedVerify(turn=1, nudges_used=1, trigger="finish_session"),
            "the gate did not certify the tree",
        ),
        (
            journal_operator.StandingResumed(reason="finish_session", task_id="0002", turn=1),
            "the standing goal goes on",
        ),
    ],
)
def test_each_refusal_is_the_calls_result_on_every_surface(event: journal.Event, why: str) -> None:
    rows = [_START, *_finish(1), _row(event), *_finish(2), _STOP]
    (item,) = _calls(rows)
    assert (item.arg, item.ok, item.detail) == ("All done.", False, f"refused: {why}")
    out = io.StringIO()
    view = console_render.ConsoleView(out, color=False)
    for row in rows:
        view.feed(row)
    (web,) = [e for e in web_model.conversation_items(rows) if e["kind"] == "tool"]
    sent: list[acp_model.Update] = []
    here = pathlib.Path()
    updates.replay(rows, session_id="s", cwd=here, objects_dir=here, notify=sent.append)
    (call,) = [u for u in sent if isinstance(u, acp_model.ToolCallUpdate)]
    assert (call.status, call.title) == ("failed", "finish_session All done.")
    shown = out.getvalue()
    assert shown.count("finish_session") == 1
    for text in (shown, str(web["lines"]), call.text):
        assert f"refused: {why}" in text


def test_a_finish_the_dispatcher_refused_shows_its_error() -> None:
    """A finish with bad arguments matched no call, so its error was dropped."""
    rows = [_START, *_finish(1, ok=False, summary="summary: Field required"), *_finish(2), _STOP]
    (item,) = _calls(rows)
    assert (item.ok, item.detail) == (False, "summary: Field required")


def test_a_finish_the_session_outlived_without_a_refusal_says_so() -> None:
    """A queued task or a late answer takes over after a finish, and no row says why."""
    side = {"type": "model.call", "actor": "summarizer"}
    (item,) = _calls([_START, *_finish(1), side, *_finish(2), _STOP])
    assert (item.ok, item.detail) == (True, "the session went on")
    out = io.StringIO()
    view = console_render.ConsoleView(out, color=False)
    for row in [_START, *_finish(1), _CALL]:
        view.feed(row)
    assert "finish_session  All done." in out.getvalue()


def test_an_accepted_finish_or_one_cut_off_shows_no_call() -> None:
    """The end line says how the session ended; a new execution starts clean."""
    side = {"type": "model.call", "actor": "summarizer"}
    resumed = {"type": "session.resume", "mode": "run"}
    for rows in (
        [_START, *_finish(1), side, _STOP],
        [_START, *_finish(1), resumed, _CALL],
        [_START, *_finish(1)[:2], resumed, _CALL],
    ):
        assert not _calls(rows)
    assert not [i for i in transcript.fold_transcript([_START, *_finish(1)], worker_dead=True)][1:]


def test_a_refused_end_without_a_finish_call_is_a_marker() -> None:
    """A silent finish has no call to settle, so the refusal names the end it refused."""
    tasks = journal_gates.FinishRefusedTasks(turn=1, nudges_used=1, trigger="silent_finish")
    review = journal_gates.FinishRefusedReview(turn=1, ending="metric_plateau")
    standing = journal_operator.StandingResumed(reason="no_progress", task_id="0002", turn=1)
    rows = [_START, _CALL, _row(tasks), _row(review), _row(standing)]
    assert [i.body for i in transcript.fold_transcript(rows)[1:]] == [
        "silent_finish refused: tasks are open",
        "metric_plateau refused: the review panel rejected it",
    ]
