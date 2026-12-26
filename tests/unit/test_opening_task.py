# SPDX-License-Identifier: Apache-2.0
"""The opening job owns the run until a finish releases the operator's queue."""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
from typing import Any
from unittest import mock

import pytest

from agent6.config import model as config_model
from agent6.graph import curator
from agent6.harness import (
    driver_parts,
    loop,
    loop_conversation,
    loop_snapshot,
    loop_state,
    operator_bridge,
    provider_call,
    run_chain,
)
from agent6.providers import provider_types
from agent6.sessions import event_log, ipc, ipc_requests, layout
from agent6.tools import dispatch, results
from tests.unit import test_harness
from tests.unit import test_operator_bridges_in_a_turn as bridges

_OPENING = "Implement parse_csv_row in csvrow.py: split one CSV line on commas."
_QUEUED = "Add a --json flag to the stats report"
_SUMMARY = "parse_csv_row is implemented in csvrow.py. The task is done."


def _read(n: int) -> provider_types.ProviderResponse:
    return bridges._tool_call("read_file", {"path": "README.md"}, f"read-{n}")


def _pass(task: str) -> provider_types.ProviderResponse:
    return bridges._tool_call("update_task", {"id": task, "status": "passed"}, f"pass-{task}")


def _finish(n: int) -> provider_types.ProviderResponse:
    return bridges._tool_call("finish_session", {"summary": _SUMMARY}, f"finish-{n}")


def _two_calls(
    first: provider_types.ProviderResponse, second: provider_types.ProviderResponse
) -> provider_types.ProviderResponse:
    return dataclasses.replace(
        first,
        tool_uses=first.tool_uses + second.tool_uses,
        raw={"content": first.raw["content"] + second.raw["content"]},
    )


def _prose() -> provider_types.ProviderResponse:
    return provider_types.ProviderResponse(
        text=_SUMMARY,
        tool_uses=(),
        stop_reason="end_turn",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [{"type": "text", "text": _SUMMARY}]},
    )


class _Run:
    """Drive the real dispatcher and capture the notices on each provider request."""

    def __init__(
        self, tmp_path: pathlib.Path, *, went_quiet_max_nudges: int = 4, **role: object
    ) -> None:
        repo = tmp_path / "repo"
        head = bridges._repo(repo)
        self.session = layout.SessionLayout(tmp_path / "state", "opening-job")
        self.graph = curator.GraphCurator(self.session)
        self.calls: list[str] = []
        self.result: loop_snapshot.SessionResult | None = None
        self.provider = mock.MagicMock()
        events = event_log.EventSink(self.session.logs_path)
        config = config_model.Config.model_validate(
            {
                "models": {"default": {"decompose": "off", **role}},
                "sandbox": {"isolation": "none"},
                "harness": {"went_quiet_max_nudges": went_quiet_max_nudges},
            }
        )
        self.worker = loop.Harness(
            build_parts=functools.partial(
                driver_parts.assemble,
                chain=run_chain.RunChain(repo, ref="refs/agent6/run", fallback_parent=head),
                config=config,
                provider=self.provider,
                call=provider_call.CallSettings(retry_count=0),
            ),
            dispatcher=dispatch.ToolDispatcher(
                root=repo, config=config, curator=self.graph, events=events, isolation="none"
            ),
            logger=lambda _msg: None,
            events=events,
            curator=self.graph,
            bridge=operator_bridge.OperatorBridge(
                take_requests=lambda: ipc_requests.drain_requests(self.session.session_dir)
            ),
        )

    def play(self, *replies: provider_types.ProviderResponse, queue_at: int = -1) -> str:
        """Queue before the first call (0) or during a turn's dispatch (1 onward)."""
        self.worker.max_turns = len(replies)
        if queue_at == 0:
            ipc_requests.queue_request(self.session.session_dir, "task", _QUEUED)

        def respond(
            *, messages: list[dict[str, Any]], **_kw: Any
        ) -> provider_types.ProviderResponse:
            self.calls.append(
                "\n".join(
                    block["text"]
                    for message in messages
                    if message["role"] == "user"
                    for block in message["content"]
                    if block["type"] == "text"
                )
            )
            return replies[len(self.calls) - 1]

        self.provider.call.side_effect = respond
        execute = self.worker.dispatcher.dispatch

        def during_dispatch(*args: Any, **kwargs: Any) -> results.ToolResult:
            if len(self.calls) == queue_at:
                ipc_requests.queue_request(self.session.session_dir, "task", _QUEUED)
            return execute(*args, **kwargs)

        with mock.patch.object(self.worker.dispatcher, "dispatch", during_dispatch):
            self.result = self.worker.run(_OPENING)
            return self.result.reason

    def events(self, kind: str) -> list[dict[str, Any]]:
        rows = map(json.loads, self.session.logs_path.read_text().splitlines())
        return [row for row in rows if row["type"] == kind]

    def stop_after_first_tool(self, *, now: bool) -> None:
        request = ipc.StopRequest(execution="turn", now=now)
        self.worker.bridge = dataclasses.replace(
            self.worker.bridge,
            stop=lambda: request if self.calls and self.events("tool.result") else None,
        )


@pytest.mark.parametrize("queue_at", [1, 0], ids=["during-dispatch", "before-first-call"])
def test_queued_work_waits_even_without_model_subtasks(
    tmp_path: pathlib.Path, queue_at: int
) -> None:
    run = _Run(tmp_path)
    assert run.play(*(_read(i) for i in range(4)), queue_at=queue_at) == "max_turns"
    assert not run.events("task.surfaced")
    assert all(_QUEUED not in call for call in run.calls)
    assert "operator-queued tasks=1" in run.calls[queue_at]
    assert run.graph.cursor() == "0001"
    assert run.graph.get("0001").status == "in_progress"
    assert run.graph.get("0002").status == "pending"
    assert run.graph.get("0002").depends_on == ("0001",)


@pytest.mark.parametrize("status", ["passed", "skipped", "obsolete"])
def test_root_update_cannot_release_the_queue(tmp_path: pathlib.Path, status: str) -> None:
    """A model-written root status must not release the queue before an accepted finish."""
    run = _Run(tmp_path)
    add = bridges._tool_call("add_task", {"title": "Write parse_csv_row"}, "add")
    update = bridges._tool_call("update_task", {"id": "0001", "status": status}, "update")
    run.play(_two_calls(add, update), _pass("0003"), _finish(3), _read(4), queue_at=0)
    assert "Current task (0003)" in run.calls[1]
    assert _QUEUED not in run.calls[2]
    assert "Current task (0002)" in run.calls[3]
    assert run.graph.get("0001").notes == _SUMMARY


def test_passing_the_last_model_subtask_does_not_release_the_queue(tmp_path: pathlib.Path) -> None:
    run = _Run(tmp_path)
    add = bridges._tool_call(
        "add_task",
        {"title": "Write parse_csv_row", "acceptance": "parse_csv_row('a,b') == ['a', 'b']"},
        "add",
    )
    run.play(add, _read(2), _read(3), _read(4), _pass("0002"), _finish(6), _read(7), queue_at=2)
    assert "Current task (0002)" in run.calls[1]
    assert "operator-queued tasks=1" in run.calls[2]
    assert run.graph.get("0002").status == "passed"
    assert _QUEUED not in run.calls[5]
    assert "Current task (0003)" in run.calls[6]
    assert run.graph.get("0001").notes == _SUMMARY
    assert not run.events("finish.refused.tasks")


def test_a_prose_finish_hands_over_without_refusing(tmp_path: pathlib.Path) -> None:
    run = _Run(tmp_path)
    reason = run.play(_read(1), _read(2), _read(3), _prose(), _pass("0002"), _finish(6), queue_at=1)
    assert not run.events("finish.refused.tasks")
    assert reason == "finish_session"
    assert _QUEUED not in run.calls[3]
    notice = (
        '<harness topic="task">0001 passed. 1 task queued by the operator is pending:\n'
        f"- 0002: {_QUEUED}</harness>"
    )
    assert run.calls[4].index(notice) < run.calls[4].index("Current task (0002)")
    assert run.graph.get("0001").notes == _SUMMARY
    assert run.graph.get("0002").status == "passed"


def test_a_task_waking_a_park_does_not_wait_for_another_finish(tmp_path: pathlib.Path) -> None:
    run = _Run(tmp_path)
    run.worker.interactive = True

    def take_requests() -> list[ipc_requests.OperatorRequest]:
        if run.events("loop.parked") and not run.events("loop.parked.resumed"):
            ipc_requests.queue_request(run.session.session_dir, "task", _QUEUED)
        return ipc_requests.drain_requests(run.session.session_dir)

    run.worker.bridge = operator_bridge.OperatorBridge(take_requests=take_requests)
    run.play(_read(1), _read(2), _read(3), _prose(), _read(5))
    assert run.events("loop.parked.resumed")
    assert "Current task (0002)" in run.calls[4]
    assert run.graph.get("0001").status == "passed"


@pytest.mark.parametrize("now", [True, False], ids=["immediate", "after-turn"])
def test_only_an_immediate_stop_preempts_handover(tmp_path: pathlib.Path, now: bool) -> None:
    """A stop after finish_session dispatch can still leave the opening job for resume."""
    run = _Run(tmp_path)
    run.stop_after_first_tool(now=now)
    assert run.play(_finish(1), queue_at=0) == "steer_abort"
    root = run.graph.get("0001")
    assert root.status == ("in_progress" if now else "passed")
    assert root.notes == ("" if now else _SUMMARY)
    assert run.graph.get("0002").status == "pending"


def test_stop_between_tools_publishes_the_added_task(tmp_path: pathlib.Path) -> None:
    """The last graph update before the stop includes the completed add_task."""
    run = _Run(tmp_path)
    run.stop_after_first_tool(now=True)
    add = bridges._tool_call("add_task", {"title": "Write parse_csv_row"}, "add")
    assert run.play(_two_calls(add, _read(1))) == "steer_abort"
    assert [event["name"] for event in run.events("tool.call")] == ["add_task"]
    assert run.graph.get("0002").title == "Write parse_csv_row"
    assert run.events("graph.update")[-1]["nodes"]["0002"]["title"] == "Write parse_csv_row"


def test_stop_between_tools_counts_only_the_dispatched_call(tmp_path: pathlib.Path) -> None:
    """The result and resume snapshot exclude the tool that the stop prevented."""
    run = _Run(tmp_path)
    run.stop_after_first_tool(now=True)
    snapshot = run.session.session_dir / "loop_state.json"
    run.worker.resume_state_path = snapshot
    assert run.play(_two_calls(_read(1), _read(2))) == "steer_abort"
    assert len(run.events("tool.result")) == 1
    saved = loop_snapshot.load_session_snapshot(snapshot)
    assert run.result is not None
    assert (run.result.tool_calls, saved.tool_calls) == (1, 1)


def test_handover_takes_a_task_queued_during_finish_dispatch(tmp_path: pathlib.Path) -> None:
    """A task queued during finish_session reaches the next turn without a resume."""
    run = _Run(tmp_path)
    assert run.play(_finish(1), _read(2), queue_at=1) == "max_turns"
    assert run.graph.get("0001").notes == _SUMMARY
    assert "Current task (0002)" in run.calls[1]
    assert _QUEUED in run.calls[1]


def test_handover_on_the_last_turn_reaches_the_resumed_call(tmp_path: pathlib.Path) -> None:
    run = _Run(tmp_path)
    run.worker.resume_state_path = run.session.session_dir / "resume.json"
    assert run.play(_finish(1), queue_at=0) == "max_turns"
    run.provider.call.side_effect = [_read(2)]
    run.worker.resume(steer="Keep going")
    messages = str(run.provider.call.call_args.kwargs["messages"])
    assert "Current task (0002)" in messages
    assert '<harness topic="task">0001 passed.' in messages


def test_handover_keeps_the_full_finish_patience_for_the_queue(tmp_path: pathlib.Path) -> None:
    run = _Run(tmp_path)
    ipc_requests.queue_request(run.session.session_dir, "task", "Write tests")
    reason = run.play(*(_finish(n) for n in range(5)), queue_at=0)
    assert [row["turn"] for row in run.events("finish.refused.tasks")] == [2, 3, 4]
    assert reason == "finish_session"
    assert len(run.calls) == 5
    assert (
        "0001 passed. 2 tasks queued by the operator are pending:\n"
        f"- 0002: Write tests\n- 0003: {_QUEUED}"
    ) in run.calls[1]


def test_standing_absorbs_silence_before_handover(tmp_path: pathlib.Path) -> None:
    """An empty turn is neither a finish nor a reason to lose the standing goal."""
    run = _Run(tmp_path, went_quiet_max_nudges=0)
    run.worker.standing_goal = "Keep testing"
    run.play(dataclasses.replace(_prose(), text="", raw={"content": []}), _read(2))
    assert len(run.calls) == 2 and "Keep testing" in run.calls[1]
    assert run.graph.get("0001").status == "in_progress"
    assert run.graph.get("0002").depends_on == ("0001",)
    assert [row["reason"] for row in run.events("standing.resumed")] == ["went_quiet"]


def test_standing_absorbs_plateau_before_handover(tmp_path: pathlib.Path) -> None:
    run = _Run(tmp_path)
    run.worker.standing_goal = "Keep testing"
    run.play(_read(1))
    state = loop_state.LoopState(original_task=_OPENING, root_task_id="0001", tool_calls=1)
    turn = test_harness._turn(stops=[test_harness._plateau_stop()])
    conv = loop_conversation.Conversation()
    run.worker.standing.absorb_soft_stop(state, turn, conv)
    assert not turn.stops and "Keep testing" in str(conv.to_wire())
    assert run.graph.get("0001").status == "in_progress"


def test_standing_starts_after_the_opening_then_reenters(tmp_path: pathlib.Path) -> None:
    run = _Run(tmp_path)
    run.worker.standing_goal = "Keep testing"
    run.play(_finish(1), _finish(2), _read(3))
    assert "Keep testing" not in run.calls[0]
    assert "Current task (0002): Keep testing" in run.calls[1]
    assert run.graph.get("0002").depends_on == ("0001",)
    assert run.graph.get("0001").status == "passed"
    assert [row["turn"] for row in run.events("standing.resumed")] == [2]


def test_a_model_task_blocks_handover_until_it_passes(tmp_path: pathlib.Path) -> None:
    run = _Run(tmp_path)
    add = bridges._tool_call("add_task", {"title": "Write parse_csv_row"}, "add")
    run.play(add, _finish(2), _pass("0003"), _finish(4), _read(5), queue_at=0)
    assert "Current task (0003)" in run.calls[1]
    assert [row["turn"] for row in run.events("finish.refused.tasks")] == [2]
    assert _QUEUED not in run.calls[3]
    assert "Current task (0002)" in run.calls[4]


@pytest.mark.parametrize("source", ["src/agent6/harness/tasks/operator_tasks.py"])
def test_queue_descriptions_quote_the_operator_count(source: str) -> None:
    """The label excludes subtasks queued by the model."""
    text = (pathlib.Path(__file__).resolve().parents[2] / source).read_text(encoding="utf-8")
    assert "`operator-queued tasks=N`" in text
