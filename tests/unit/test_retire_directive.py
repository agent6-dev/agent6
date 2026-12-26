# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`/retire <task id>`: the operator drops a task from a live run's graph.

The model has `update_task`; the operator had nothing, on any surface. A task
is named by the id `/tasks` prints, which is the run's own count: `/retire 2`.
An id this run does not hold is refused with the ids it does.
"""

from __future__ import annotations

import json
import pathlib

from agent6 import directive
from agent6.graph import curator as graph_curator
from agent6.graph import models
from agent6.harness import loop
from agent6.sessions import ipc_requests
from agent6.sessions import layout as sessions_layout
from agent6.ui import directive_actions
from agent6.viewmodel import format
from tests.unit.test_task_queue_drain import (
    _take_requests,
    _workflow,
)


def _graph(
    tmp_path: pathlib.Path,
) -> tuple[graph_curator.GraphCurator, pathlib.Path, str, list[str], loop.Harness]:
    layout = sessions_layout.SessionLayout(state_dir=tmp_path / ".agent6", session_id="run1")
    curator = graph_curator.GraphCurator(layout)
    root = curator.add_subtask(
        models.AddSubtaskIntent(
            parent_id=None, draft=models.TaskNodeDraft(title="the run", created_by="user")
        )
    ).id
    actors: tuple[tuple[str, models.NodeActor], ...] = (
        ("the model's own", "worker"),
        ("queued by the operator", "user"),
    )
    kids = [
        curator.add_subtask(
            models.AddSubtaskIntent(
                parent_id=root, draft=models.TaskNodeDraft(title=title, created_by=by)
            )
        ).id
        for title, by in actors
    ]
    from agent6.sessions import event_log

    sink = event_log.EventSink(layout.session_dir / "logs.jsonl")
    return curator, layout.session_dir, root, kids, _workflow(curator, sink)


def test_the_grammar_takes_the_id() -> None:
    assert directive.parse_retire("/retire 01M2ABC") == "01M2ABC"
    assert directive.parse_retire("/retire") == ""
    assert directive.parse_retire("/retirement of the parser") is None


def test_it_is_offered_only_on_a_live_run() -> None:
    assert "/retire" in {c.name for c in directive.commands_for("steer")}
    assert "/retire" not in {c.name for c in directive.commands_for("resume")}


def test_a_full_id_retires_at_the_next_turn(tmp_path: pathlib.Path) -> None:
    curator, session_dir, root, kids, wf = _graph(tmp_path)

    did, said = directive_actions.act_on_directive(session_dir, f"/retire {kids[0]}") or (False, "")

    assert did and "the model's own" in said
    assert [r.text for r in ipc_requests.drain_requests(session_dir)] == [kids[0]]
    del curator, root, wf


def test_the_id_is_the_runs_own_count(tmp_path: pathlib.Path) -> None:
    """The id is the run's own count.

    A task is `1`, `2`, `3` within its run, which is what an operator reads off `/tasks` and types
    back.
    """
    _curator, session_dir, root, kids, _wf = _graph(tmp_path)
    assert [root, *kids] == ["0001", "0002", "0003"]
    assert [format.short_task_id(nid) for nid in kids] == ["2", "3"]

    did, said = directive_actions.act_on_directive(session_dir, "/retire 2") or (False, "")

    assert did and "the model's own" in said
    assert [r.text for r in ipc_requests.drain_requests(session_dir)] == [kids[0]]


def test_the_padded_id_works_too(tmp_path: pathlib.Path) -> None:
    """Whichever form a listing or a log showed."""
    _curator, session_dir, _root, kids, _wf = _graph(tmp_path)

    did, _said = directive_actions.act_on_directive(session_dir, f"/retire {kids[1]}") or (
        False,
        "",
    )

    assert did and [r.text for r in ipc_requests.drain_requests(session_dir)] == [kids[1]]


def test_an_unknown_id_is_refused_with_the_ones_that_exist(tmp_path: pathlib.Path) -> None:
    _curator, session_dir, _root, _kids, _wf = _graph(tmp_path)

    did, said = directive_actions.act_on_directive(session_dir, "/retire 9") or (True, "")

    assert not did
    assert "no task '9' here" in said
    assert "1 the run" in said and "2 the model's own" in said
    assert [r.text for r in ipc_requests.drain_requests(session_dir)] == []


def test_a_bare_directive_retires_nothing(tmp_path: pathlib.Path) -> None:
    _curator, session_dir, _root, _kids, _wf = _graph(tmp_path)

    did, said = directive_actions.act_on_directive(session_dir, "/retire") or (True, "")

    assert not did and "/retire needs the task" in said


def test_the_loop_retires_what_the_operator_named(tmp_path: pathlib.Path) -> None:
    """Including a task the operator queued, which `update_task` refuses to the model.

    The curator is the operator's own route.
    """
    curator, session_dir, root, kids, wf = _graph(tmp_path)
    for task_id in kids:
        directive_actions.act_on_directive(session_dir, f"/retire {task_id}")

    _take_requests(wf, root)

    assert [curator.nodes()[k].status for k in kids] == ["obsolete", "obsolete"]
    assert [r.text for r in ipc_requests.drain_requests(session_dir)] == []


def test_an_id_that_vanished_is_logged_and_skipped(tmp_path: pathlib.Path) -> None:
    curator, session_dir, root, kids, wf = _graph(tmp_path)
    ipc_requests.queue_request(session_dir, "retire", "01MISSINGMISSINGMISSINGMIS")

    _take_requests(wf, root)

    assert [curator.nodes()[k].status for k in kids] == ["pending", "pending"]
    # The composer said "retiring"; the refusal is the event that takes it back.
    events = [
        json.loads(line)
        for line in (session_dir / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    refused = [e for e in events if e.get("type") == "task.request_refused"]
    assert [(e["kind"], e["text"]) for e in refused] == [("retire", "01MISSINGMISSINGMISSINGMIS")]
    assert refused[0]["error"]


def test_a_long_refused_request_marks_its_cut(tmp_path: pathlib.Path) -> None:
    """The refusal record cuts the request's text at 200 characters and marks the cut."""
    _curator, session_dir, root, _kids, wf = _graph(tmp_path)
    ipc_requests.queue_request(session_dir, "retire", "X" * 300)

    _take_requests(wf, root)

    events = [
        json.loads(line)
        for line in (session_dir / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    (refused,) = [e for e in events if e.get("type") == "task.request_refused"]
    assert refused["text"] == "X" * 199 + "…"
