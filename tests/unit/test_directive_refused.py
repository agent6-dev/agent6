# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A directive that the loop refuses at a turn boundary is a row the conversation shows."""

from __future__ import annotations

import functools
import pathlib
from typing import Any
from unittest import mock

import pytest

from agent6.app import reporter as app_reporter
from agent6.app import undo
from agent6.app.session import prepare
from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    loop,
    loop_conversation,
    loop_state,
    loop_steer,
    operator_bridge,
    run_chain,
)
from agent6.harness.tasks import operator_tasks
from agent6.sessions import ipc_requests, journal
from agent6.ui import directive_actions
from agent6.viewmodel import transcript, transcript_text
from tests.unit import test_session_role as roles
from tests.unit.test_driver_change import (  # noqa: F401  # fixtures
    Endpoint,
    endpoint,
    picking,
    run,
    said,
)
from tests.unit.test_driver_change import journal as rows
from tests.unit.test_session_role import repo  # noqa: F401  # fixture


def _harness(
    tmp_path: pathlib.Path, emitted: list[dict[str, Any]], **arguments: Any
) -> loop.Harness:
    """Return a harness that keeps the rows it writes."""
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=config_model.Config(),
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            execution_id="execution", verify_withheld=False, last_verification=None
        ),
        logger=lambda _line: None,
        **arguments,
    )

    def keep(event: journal.Event) -> None:
        emitted.append({"type": event.TYPE, **event.model_dump()})

    wf.emit = keep  # pyrefly: ignore[method-assign]
    return wf


def _refused(emitted: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """Return the kind, the text and the error of each refusal row."""
    return [
        (row["kind"], row["text"], row["error"])
        for row in emitted
        if row["type"] == "directive.refused"
    ]


def test_a_refused_pick_is_a_row_on_every_surface(
    endpoint: Endpoint,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The refusal of a pick was a log line alone: the operator's conversation showed nothing."""
    endpoint.script.append(picking("s-AAAAAA", {"model": "tiny"}))
    endpoint.script.append(picking("s-AAAAAA", {"model": "deep", "effort": "bogus"}))
    assert run("s-AAAAAA") == 0
    (first, second) = _refused(rows("s-AAAAAA"))
    assert first[:2] == ("model", "tiny") and first[2].startswith('"tiny": no such role (roles:')
    assert second[:2] == ("model", "deep, effort bogus")
    line = f"model request refused (tiny): {first[2]}"
    assert said(capsys).count(line) == 1  # the headless log
    fold = transcript.TranscriptFold()  # the terminal UI, the web and ACP
    markers = [i.body for row in rows("s-AAAAAA") for i in fold.feed(row) if i.kind == "marker"]
    assert markers.count(line) == 1


@pytest.mark.parametrize(
    ("mode", "text", "error"),
    [
        ("run", "maximize", ""),
        ("plan", "minimize -- wc -l", "a plan session has no metric"),
        ("ask", "off", "an ask session has no metric"),
    ],
)
def test_a_metric_the_loop_cannot_apply_is_a_row(
    tmp_path: pathlib.Path, mode: Any, text: str, error: str
) -> None:
    """A `/metric` that does not parse was a log line, and one outside a run was nothing."""
    emitted: list[dict[str, Any]] = []
    requests = [ipc_requests.OperatorRequest("metric", text)]
    wf = _harness(
        tmp_path,
        emitted,
        mode=mode,
        plan_output_path=tmp_path / "plan.md",
        bridge=operator_bridge.OperatorBridge(take_requests=lambda: [requests.pop()]),
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    assert loop_steer.take_requests(wf, state, loop_conversation.Conversation()) is False
    ((kind, typed, why),) = _refused(emitted)
    assert (kind, typed) == ("metric", text)
    assert why == error if error else why  # a run's reason is the parser's own text


def test_a_metric_that_applies_writes_no_refusal(tmp_path: pathlib.Path) -> None:
    """Only a refusal is a refusal row."""
    emitted: list[dict[str, Any]] = []
    requests = [ipc_requests.OperatorRequest("metric", "off")]
    wf = _harness(
        tmp_path,
        emitted,
        bridge=operator_bridge.OperatorBridge(take_requests=lambda: [requests.pop()]),
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    assert loop_steer.take_requests(wf, state, loop_conversation.Conversation()) is True
    assert _refused(emitted) == []


@pytest.mark.parametrize("kind", ["task", "standing", "retire"])
def test_a_graph_request_of_a_session_without_a_graph_is_a_row(kind: Any) -> None:
    """A session whose graph has no root took the request and said nothing at all."""
    emitted: list[dict[str, Any]] = []

    def keep(event: journal.Event) -> None:
        emitted.append({"type": event.TYPE, **event.model_dump()})

    tasks = operator_tasks.OperatorTasks(
        curator=mock.MagicMock(),
        log=lambda _line: None,
        emit=keep,
        emit_graph_snapshot=lambda: None,
    )
    assert tasks.apply_request(None, ipc_requests.OperatorRequest(kind, "add a flag")) is False
    assert _refused(emitted) == [(kind, "add a flag", "this session has no task graph")]


def test_a_refused_undo_is_a_row_and_an_undo_that_forks_is_none(tmp_path: pathlib.Path) -> None:
    """The reason of a refused `/undo` was printed by the reporter alone."""
    emitted: list[dict[str, Any]] = []
    answers: list[tuple[str, str] | str] = ["no operator message to take back"]
    wf = _harness(
        tmp_path, emitted, bridge=operator_bridge.OperatorBridge(undo_forker=lambda: answers[0])
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    assert loop_steer.steer_outcome(wf, "undo", 1, state) is None
    assert _refused(emitted) == [("undo", "", "no operator message to take back")]
    answers[0] = ("fork-AAAAAA", "the message")
    ended = loop_steer.steer_outcome(wf, "undo", 1, state)
    assert ended is not None and ended.reason == "undone"
    assert len(_refused(emitted)) == 1


def test_the_forker_hands_the_loop_the_reason_and_does_not_print_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a running session the row says why; the reporter does not say it a second time."""
    printed: list[str] = []

    def refuse(*_args: object, reporter: app_reporter.Reporter, **_kw: object) -> None:
        reporter.error("the session has no message to undo")

    monkeypatch.setattr(undo, "undo_fork", refuse)
    reporter = app_reporter.Reporter(out=printed.append, err=printed.append)
    step = prepare.undo_forker((), "s-AAAAAA", cwd=tmp_path, reporter=reporter)
    assert step() == "the session has no message to undo"
    assert printed == []

    def fork(*_args: object, reporter: app_reporter.Reporter, **_kw: object) -> tuple[str, str]:
        reporter.note("forked")
        return ("fork-AAAAAA", "the message")

    monkeypatch.setattr(undo, "undo_fork", fork)
    assert step() == ("fork-AAAAAA", "the message")
    assert len(printed) == 1 and "forked" in printed[0]


def test_the_metric_command_names_the_session_that_has_no_metric(tmp_path: pathlib.Path) -> None:
    """`/metric needs a live session` was false in a live plan."""
    for bucket, reason in (
        ("plans", "a plan session has no metric"),
        ("asks", "an ask session has no metric"),
    ):
        session = tmp_path / bucket / "s-AAAAAA"
        session.mkdir(parents=True)
        assert directive_actions._metric(session, "off", ()) == (False, reason)


def test_the_line_drops_its_parentheses_without_a_text() -> None:
    """The form is one for every directive: `KIND request refused (TEXT): REASON`."""
    body = transcript_text.directive_refused_body
    assert body({"kind": "pin", "text": "", "error": "nothing to pin"}) == (
        "pin request refused: nothing to pin"
    )
    assert body({"kind": "task", "text": "add a flag", "error": "no such task"}) == (
        "task request refused (add a flag): no such task"
    )
    assert roles.directory().name == "s-AAAAAA"
