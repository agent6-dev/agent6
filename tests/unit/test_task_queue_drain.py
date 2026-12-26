# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A queued task joins the graph without steering the run.

The next model call sees the queue count even before the opening job ends.
"""

from __future__ import annotations

import functools
import json
import pathlib
from typing import Any
from unittest import mock

import pytest

from agent6 import paths
from agent6.config import model as config_model
from agent6.graph import curator as graph_curator
from agent6.graph import models
from agent6.harness import (
    driver_parts,
    loop,
    loop_conversation,
    loop_prepare,
    loop_state,
    loop_steer,
    operator_bridge,
    run_chain,
)
from agent6.harness.tasks import focus as dag_focus
from agent6.sessions import event_log, ipc_requests
from agent6.sessions import layout as sessions_layout
from agent6.ui import directive_actions
from agent6.ui.cli import entry
from tests import harness_env

SPEC = "Add a --json flag\n\nSame fields as the table, keyed by name."


def _workflow(curator: graph_curator.GraphCurator, sink: event_log.EventSink) -> loop.Harness:
    """A loop with only what the drain reads wired: the graph and the journal."""
    return loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(
                pathlib.Path("/tmp"), ref=None, branch=None, fallback_parent=None, per_turn=False
            ),
            config=config_model.Config(),
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _msg: None,
        curator=curator,
        events=sink,
        bridge=operator_bridge.OperatorBridge(
            take_requests=lambda: ipc_requests.drain_requests(sink.path.parent)
        ),
    )


def _take_requests(wf: loop.Harness, root: str | None) -> None:
    loop_steer.take_requests(
        wf,
        loop_state.LoopState(original_task="t", tool_calls=0, root_task_id=root),
        loop_conversation.Conversation(),
    )


def _state(root: str) -> loop_state.LoopState:
    return loop_state.LoopState(original_task="t", tool_calls=0, root_task_id=root, system="")


def _run_dir(tmp_path: pathlib.Path) -> tuple[graph_curator.GraphCurator, event_log.EventSink, str]:
    layout = sessions_layout.SessionLayout(state_dir=tmp_path / ".agent6", session_id="run1")
    curator = graph_curator.GraphCurator(layout)
    root = curator.add_subtask(
        models.AddSubtaskIntent(
            parent_id=None, draft=models.TaskNodeDraft(title="the run", created_by="user")
        )
    )
    return curator, event_log.EventSink(layout.session_dir / "logs.jsonl"), root.id


def _events(sink: event_log.EventSink) -> list[dict[str, Any]]:
    if not sink.path.exists():
        return []
    return [json.loads(line) for line in sink.path.read_text(encoding="utf-8").splitlines()]


def test_a_queued_task_lands_under_the_root_whole(tmp_path: pathlib.Path) -> None:
    curator, sink, root = _run_dir(tmp_path)
    ipc_requests.queue_request(sink.path.parent, "task", SPEC)
    ipc_requests.queue_request(sink.path.parent, "task", "second thing")
    wf = _workflow(curator, sink)

    _take_requests(wf, root)

    children = [curator.nodes()[cid] for cid in curator.get(root).children]
    assert [c.title for c in children] == ["Add a --json flag", "second thing"]
    assert [c.created_by for c in children] == ["user", "user"]
    # The title is the first line; the operator's whole text is kept beside it.
    assert children[0].rationale == SPEC
    assert children[1].rationale == ""


def test_the_graph_and_attach_show_the_queued_request_but_no_root_rationale(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    layout = sessions_layout.SessionLayout(paths.state_dir(tmp_path), "queue")
    curator = graph_curator.GraphCurator(layout)
    wf = _workflow(curator, event_log.EventSink(layout.logs_path))
    root = wf.operator_tasks.seed_root("Opening job")
    assert root is not None
    ok, message = directive_actions.submit_composer_line(layout.session_dir, f"/task {SPEC}")
    assert ok, message
    _take_requests(wf, root)

    assert entry.main(["attach", "queue", "--json"]) == 0
    opening, queued = json.loads(capsys.readouterr().out)["tasks"]
    assert queued["rationale"] == SPEC
    assert opening["rationale"] == ""
    assert entry.main(["sessions", "graph", "queue"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[2].endswith("Opening job")
    assert lines[3].endswith("Add a --json flag  (queued by the operator)")
    assert lines[4:] == ["           " + line for line in SPEC.splitlines()]


def test_the_drain_takes_each_task_once(tmp_path: pathlib.Path) -> None:
    curator, sink, root = _run_dir(tmp_path)
    ipc_requests.queue_request(sink.path.parent, "task", "only once")
    wf = _workflow(curator, sink)
    state = _state(root)

    _take_requests(wf, state.root_task_id)
    _take_requests(wf, state.root_task_id)

    assert len(curator.get(root).children) == 1


def test_a_queued_task_is_journalled_for_the_surfaces(tmp_path: pathlib.Path) -> None:
    """A queued task arrives as a transcript line and a graph snapshot before the model reads it."""
    curator, sink, root = _run_dir(tmp_path)
    ipc_requests.queue_request(sink.path.parent, "task", "note it")
    wf = _workflow(curator, sink)

    _take_requests(wf, root)

    kinds = [e["type"] for e in _events(sink)]
    assert "task.queued" in kinds
    assert "graph.update" in kinds
    queued = next(e for e in _events(sink) if e["type"] == "task.queued")
    assert queued["title"] == "note it"


def test_an_empty_queue_journals_nothing(tmp_path: pathlib.Path) -> None:
    curator, sink, root = _run_dir(tmp_path)
    wf = _workflow(curator, sink)

    _take_requests(wf, root)

    assert _events(sink) == []


@pytest.mark.parametrize(
    ("request_text", "extra"), [("Add a --json flag", ""), (SPEC, SPEC + "\n")]
)
def test_the_banner_gives_an_operator_task_its_full_text(
    tmp_path: pathlib.Path, request_text: str, extra: str
) -> None:
    """The operator's words stay outside both notices, with a one-line request shown once."""
    curator, sink, root = _run_dir(tmp_path)
    ipc_requests.queue_request(sink.path.parent, "task", request_text)
    wf = _workflow(curator, sink)
    _take_requests(wf, root)
    curator.update_status(models.UpdateStatusIntent(id=root, new_status="passed"))
    conversation = loop_conversation.Conversation()
    loop_prepare.maybe_surface_current_task(wf, conversation, _state(root))

    assert conversation.to_wire()[0]["content"][0]["text"] == (
        '<harness topic="focus">Current task (0002):</harness> Add a --json flag\n'
        f'{extra}<harness topic="focus">The operator queued this task. '
        "Only the operator can mark it skipped or obsolete.</harness>"
    )


def test_the_banner_leaves_the_models_own_tasks_alone(tmp_path: pathlib.Path) -> None:
    curator, _, root = _run_dir(tmp_path)
    node = curator.add_subtask(
        models.AddSubtaskIntent(
            parent_id=root,
            draft=models.TaskNodeDraft(
                title="Add a --json flag", rationale="my own note", created_by="worker"
            ),
        )
    )
    assert dag_focus.current_task_banner(node.id, node) == (
        f'<harness topic="focus">Current task ({node.id}): Add a --json flag</harness>'
    )


def test_a_parked_run_takes_a_queued_task_and_continues(tmp_path: pathlib.Path) -> None:
    """A `/task` typed into a parked interactive run wakes it instead of waiting for a steer."""
    curator, sink, root = _run_dir(tmp_path)
    wf = _workflow(curator, sink)
    taken: list[int] = []

    def _take() -> list[ipc_requests.OperatorRequest]:
        taken.append(1)
        return (
            [ipc_requests.OperatorRequest("task", "add a --json flag")] if len(taken) == 1 else []
        )

    wf.bridge = operator_bridge.OperatorBridge(take_requests=_take)
    harness_env.rebuild(wf)

    result = loop_steer.park_for_steer(
        wf,
        mock.MagicMock(),
        _state(root),
        turn=2,
        reason="quiet",
    )

    assert result is None
    assert [n.title for n in curator.nodes().values() if n.created_by == "user"] == [
        "the run",
        "add a --json flag",
    ]
    types = [e["type"] for e in _events(sink)]
    assert types[-3:] == ["task.queued", "graph.update", "loop.parked.resumed"]
