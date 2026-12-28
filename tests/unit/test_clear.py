"""Observe a clear between a worker request and the one that reads its tool results."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import pathlib
import re
from typing import Any
from unittest import mock

import httpx2
import pytest

from agent6 import budget, directive, kinds, paths
from agent6.app import execution_harness, role_providers
from agent6.config import model as config_model
from agent6.graph import curator, models
from agent6.harness import loop_conversation, loop_snapshot, nudges, operator_bridge
from agent6.harness.compaction import window
from agent6.prompts import compaction, loop
from agent6.providers import anthropic, provider_types, transport
from agent6.sessions import event_log, ipc, ipc_approvals, ipc_questions, journal_context, layout
from agent6.tools import dispatch, mcp_client, mcp_search, operator_prompts, results, schema
from agent6.ui import directive_actions
from agent6.ui.cli import fork
from agent6.viewmodel import events, log_line, transcript, wire
from tests import mcp_peer
from tests.unit import test_claude_code_provider as claude
from tests.unit import test_context_compaction as drops
from tests.unit import test_fork_checkpoint as checkpoints
from tests.unit import test_harness

_TASK = "Fix the parser.\nPreserve spacing."
_NOTICE = "The earlier history was left out without a summary."
_GRAPH_NOTICE = (
    '<harness topic="restart">The task graph survives compaction. '
    "list_tasks returns the current task statuses.</harness>"
)


def _drive(
    directory: pathlib.Path,
    *,
    endpoint: bool = False,
    signed: bool = True,
    compact: bool = False,
    during_tools: bool = False,
    read_session: bool = True,
    keep: int = -1,
    chars: int = 80000,
    provider: Any = None,
    log_lines: list[str] | None = None,
    head: str = "",
    graph: curator.GraphCurator | None = None,
) -> list[dict[str, Any]]:
    if not (directory / "manifest.json").exists():
        (directory / "manifest.json").write_text('{"mode":"run"}')
    history = loop_conversation.Conversation()
    if endpoint and signed:
        history.adopt({"type": "compaction", "content": "Old summary"}, (), "Prior restart")
    else:
        history.restart("Old summary", quotes=("Older instruction",))
    history.notice("Newer instruction", origin="operator")
    history.assistant(
        [
            {"type": "thinking", "thinking": "Old reasoning", "signature": "sig"},
            {"type": "text", "text": "Old dialogue"},
        ]
    )
    drops._reads(history, "Old evidence")
    snap = directory / "loop_state.json"
    log = directory / "logs.jsonl"
    verify = ("pytest",)
    snap.write_text(
        test_harness._resume_snapshot(
            messages=history.to_wire(snapshot=True),
            pins=["Binding pin"],
            original_task=_TASK,
            head_sha=head,
            verify_command=verify,
            last_verify_ok=True,
            review_rejections_total=1,
        ).model_dump_json()
    )
    calls: list[dict[str, Any]] = []
    steer: list[str] = []
    ledger = budget.BudgetTracker(max_usd=-1, max_tokens_fallback=1000, max_plan_points=-1)
    ledger.record(
        route=kinds.ModelRoute("test", "unpriced"),
        input_tokens=17,
        output_tokens=3,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )
    children = mock.MagicMock()
    children.running.return_value = 1
    children.queued.return_value = 2
    children.settle.return_value = False
    children.close.return_value = ((), ())
    helper = mock.Mock()
    config = config_model.Config().with_verify_command(verify)
    if isinstance(provider, anthropic.AnthropicProvider):
        config = config_model.Config.model_validate(
            {
                "providers": {"test": {"backend": "anthropic", "extra_body": provider.extra_body}},
                "models": {"default": {"model": f"test/{provider.model}"}},
            }
        ).with_verify_command(verify)
    if provider is not None:
        provider = role_providers.InstrumentedProvider(
            provider, "worker", "model", "test", None, ledger
        )
    dispatcher = mock.MagicMock(
        config=config, last_verification=None, execution_id="new", verify_withheld=False
    )
    dispatcher.dag_available = graph is not None
    offered = {"read_file", "list_tasks"} if dispatcher.dag_available else {"read_file"}
    if read_session:
        offered.add("read_session")
    dispatcher.available_tool_names.return_value = offered

    def withheld(name: str, _policy: str | None = None) -> bool:
        return name not in offered

    dispatcher.tool_is_withheld.side_effect = withheld

    def dispatch(name: str, args: dict[str, Any], **kwargs: Any) -> results.RawResult:
        if during_tools:
            if graph is not None:
                current = graph.cursor()
                assert current is not None
                graph.update_status(models.UpdateStatusIntent(id=current, new_status="passed"))
            assert ipc.request_clear(directory)
        return results.RawResult({"content": f"Unread evidence: {args['path']}"})

    dispatcher.dispatch.side_effect = dispatch
    pending = tuple(
        operator_prompts.QuestionRequest(
            key, (schema.UserQuestion(question=text),), None, wait=False
        )
        for key, text in (("q1", "Answered?"), ("q2", "Outstanding?"))
    )
    prompts = operator_prompts.OperatorPrompts(session_dir=directory, pending=pending)

    prior_log: bytes = b""

    def worker(**kwargs: Any) -> provider_types.ProviderResponse:
        nonlocal prior_log
        if isinstance(kwargs.get("compaction"), provider_types.Summarize):
            assert during_tools
            return dataclasses.replace(
                test_harness._resp("Signed summary"),
                summary_block={"type": "compaction", "content": "Signed summary"},
                stop_reason="compaction",
            )
        calls.append(kwargs)
        if len(calls) == 1:
            prior_log = log.read_bytes()
            assert prior_log
            if not during_tools:
                assert directive_actions.submit_composer_line(directory, "/clear")[0]
            if compact:
                assert directive_actions.submit_composer_line(
                    directory, "/compact Keep this focus"
                )[0]
            assert ipc_questions.write_question_answers(directory, "q1", ["Late answer"])
            if not during_tools:
                steer.append("Unread instruction")
        else:
            assert log.read_bytes().startswith(prior_log)
            assert wf.tool_turn is not None
            state = wf.tool_turn[1]
            assert state.spiral.call_streak == 1 and state.gates.review_rejections == 1
            if graph is not None and not during_tools:
                assert state.focus.turns_on_task == 1
            children.close.assert_not_called()
        if provider:
            return provider.call(**kwargs)
        if len(calls) == 1:
            return test_harness._tool_resp("read_file", {"path": "new.py"}, tool_id="toolu_new")
        return test_harness._resp("Done")

    sink = event_log.EventSink(log)
    if log_lines is not None:
        sink.subscribe(functools.partial(execution_harness.headless_marker, log=log_lines.append))
    wf = test_harness._wf(
        root=pathlib.Path.cwd() if head else None,
        fallback_parent=head or None,
        curator=graph,
        config=config,
        media_input=role_providers.input_capabilities(config, config.models.resolve("worker")),
        logger=log_lines.append if log_lines is not None else test_harness._silent,
        provider=mock.Mock(call=worker),
        dispatcher=dispatcher,
        events=sink,
        budget=ledger,
        resume_state_path=snap,
        state_dir=directory,
        prompts=prompts,
        max_turns=2,
        compaction=window.CompactionSettings(
            endpoint=provider_types.EndpointCompaction(writes_summary=endpoint),
            keep_operator_messages=keep,
            keep_recent_chars=chars,
            summarizer="helper",
            helper=helper,
        ),
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: bool(steer),
            steer_prompt=lambda: steer[0],
            steer_clear=steer.clear,
            compact_requested=lambda: ipc.read_compact_request(directory),
            compact_clear=lambda: ipc.clear_compact_request(directory),
            clear_requested=lambda: ipc.clear_requested(directory),
            take_clear=lambda: ipc.take_clear_request(directory),
        ),
    )
    wf.metrics.change(directive.parse_metric_spec("maximize -- score"))
    with mock.patch.object(wf, "parallel", children):
        wf.resume(steer="Continue here.")
    helper.call.assert_not_called()
    assert len(calls) == 2
    assert not ipc.clear_requested(directory)
    assert ipc.read_compact_request(directory) is None
    return calls


@pytest.mark.parametrize("offered", [False, True])
def test_clear_names_the_journal_and_its_limit_only_when_readable(
    tmp_path: pathlib.Path, offered: bool
) -> None:
    """The next request after a clear must not promise full command output."""
    _, after = _drive(tmp_path, read_session=offered)
    assert any(t.name == "read_session" for t in after["tools"]) == offered
    messages = str(after["messages"])
    assert _NOTICE in messages
    if offered:
        assert f'read_session with id "{tmp_path.name}".' in messages
        assert "Tool results in read_session are summaries, not full command output." in messages
    else:
        assert "read_session" not in messages and "full command output" not in messages


def test_headless_clear_reports_both_outcomes(tmp_path: pathlib.Path) -> None:
    lines: list[str] = []
    _drive(tmp_path, compact=True, log_lines=lines)
    assert [line for line in lines if "compaction refused" in line] == [
        "[agent6] compaction refused: /clear superseded /compact"
    ]
    assert [line for line in lines if "context cleared" in line] == [
        "[agent6] context cleared: 11 messages dropped; kept the task, 1 pin, "
        "4 of your messages. The session continues."
    ]


def test_clear_attribution_requires_the_recorded_reason(tmp_path: pathlib.Path) -> None:
    _drive(tmp_path)
    (row,) = (e for e in _events(tmp_path) if e["type"] == "compact.cleared")
    (marker,) = transcript.fold_transcript([row])
    assert "context cleared:" in marker.body
    (started,) = transcript.fold_transcript([{**row, "reason": "task"}])
    assert started.body == marker.body.replace("cleared:", "cleared at task start:")
    del row["reason"]
    for other in (row, {**row, "reason": "unknown"}):
        (unattributed,) = transcript.fold_transcript([other])
        assert unattributed.body == marker.body
        assert unattributed.body in log_line.format_log_line(other)
    assert isinstance(events.parse_event(row), events.RawEvent)
    recorded = events.parse_event({**row, "reason": "task"})
    assert isinstance(recorded, journal_context.CompactCleared) and recorded.reason == "task"


@pytest.mark.parametrize("missing", [True, False])
@pytest.mark.parametrize("command", ["clear", "compact"])
def test_marker_cannot_bypass_lineage(tmp_path: pathlib.Path, missing: bool, command: str) -> None:
    child = layout.SessionLayout(state_dir=tmp_path, session_id="source-AAAA11-p1-l1")
    child.ensure()
    directory = child.session_dir
    if not missing:
        child.manifest_path.write_text('{"parallel":{"parent":"source-AAAA11"}}')
    history = loop_conversation.Conversation()
    history.notice(_TASK, origin="operator")
    drops._reads(history, "Old evidence")
    drops._reads(history, "More evidence")
    snap = directory / "loop_state.json"
    snap.write_text(
        test_harness._resume_snapshot(
            original_task=_TASK, messages=history.to_wire(snapshot=True)
        ).model_dump_json()
    )
    worker = mock.Mock()
    worker.call.return_value = test_harness._resp("Done")
    wf = test_harness._wf(
        config=config_model.Config(),
        provider=worker,
        resume_state_path=snap,
        max_turns=1,
        events=event_log.EventSink(directory / "logs.jsonl"),
        bridge=operator_bridge.OperatorBridge(
            compact_requested=lambda: ipc.read_compact_request(directory),
            compact_clear=lambda: ipc.clear_compact_request(directory),
            take_clear=lambda: ipc.take_clear_request(directory),
            clear_requested=lambda: ipc.clear_requested(directory),
        ),
    )
    (directory / f"{command}.request").touch()
    wf.resume(steer="Continue")
    assert "Old evidence" in str(worker.call.call_args.kwargs["messages"])
    assert not (directory / f"{command}.request").exists()
    assert not any(
        e["type"] in ("compact.cleared", "compact.summarize.call") for e in _events(directory)
    )


def test_context_requires_parent_manifest(tmp_path: pathlib.Path) -> None:
    for command in ("clear", "compact"):
        assert not directive_actions.submit_composer_line(tmp_path, f"/{command}")[0]
        assert not (tmp_path / f"{command}.request").exists()


def test_child_has_no_context_buttons(tmp_path: pathlib.Path) -> None:
    (tmp_path / "manifest.json").write_text('{"parallel":{"parent":"source-AAAA11"}}')
    actions = wire.manifest_header(tmp_path)["session_actions"]
    assert actions["resume"] and not actions["clear"] and not actions["compact"]


def _events(directory: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (directory / "logs.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("endpoint", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_clear_with_signed_thinking(tmp_path: pathlib.Path, endpoint: bool, strict: bool) -> None:
    binding = {"prefix_mismatch_behavior": "error"}
    extra = {"thinking": {"type": "adaptive", "block_binding": binding}} if strict else {}
    provider = anthropic.AnthropicProvider(
        "test", "claude-sonnet-5-5", effort="high", extra_body=extra
    )
    bodies: list[dict[str, Any]] = []
    lines: list[str] = []
    thinking = {"type": "thinking", "thinking": "Unread reasoning", "signature": "bound"}
    tool = {"type": "tool_use", "name": "read_file", "id": "toolu_new", "input": {"path": "new.py"}}

    def post(url: str, *, content: bytes, **kwargs: Any) -> httpx2.Response:
        bodies.append(json.loads(content))
        first = len(bodies) == 1
        return httpx2.Response(
            200,
            json={
                "content": [thinking, tool] if first else [{"type": "text", "text": "Done"}],
                "stop_reason": "tool_use" if first else "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    with mock.patch.object(transport, "http_post", post):
        _drive(tmp_path, provider=provider, endpoint=endpoint, log_lines=lines)
    before, after = bodies
    messages = after["messages"]
    assert "toolu_new" in str(messages) and "Unread evidence" in str(messages)
    events = _events(tmp_path)
    saved = (tmp_path / "loop_state.json").read_text()
    if strict:
        assert after["thinking"]["block_binding"] == binding
        assert _NOTICE not in str(messages) and "Old evidence" in str(messages)
        assert "bound" in str(messages) and "bound" in saved and "Old evidence" in saved
        assert any(
            e["type"] == "compact.refused" and "prefix_mismatch_behavior" in e["reason"]
            for e in events
        )
        assert not any(e["type"] == "compact.cleared" for e in events)
    else:
        assert "block_binding" not in after["thinking"]
        assert "Old evidence" in str(before) and _NOTICE in str(messages)
        # Account for every block on the wire, including the operator's two deliveries.
        if endpoint:
            assert messages[0]["content"][0]["text"] == _TASK
            messages = messages[1:]
        restart, call, result, answers, steer, presence, questions, budget_line, queue = (
            block for message in messages for block in message["content"]
        )
        assert (_TASK in restart["text"]) is not endpoint
        assert call["id"] == result["tool_use_id"] == "toolu_new"
        assert answers["text"] == (
            "OPERATOR ANSWERS (to questions asked earlier):\nq1\n  Q: Answered?\n  A: Late answer"
        )
        assert steer["text"] == (
            "OPERATOR STEERING (a mid-run instruction from the operator):\nUnread instruction"
        )
        assert re.fullmatch(
            r'<harness topic="budget">this execution: date=\d{4}-\d\d-\d\d; turn=2/2; '
            r"elapsed=0 min; fallback tokens=20/1000; "
            r"context tokens=about \d+/1000000 \(0%\)</harness>",
            budget_line["text"],
        )
        assert [b["text"] for b in (presence, questions, queue)] == [
            '<harness topic="presence">OPERATOR PRESENCE: no front-end or terminal attached; '
            "away mode unset.</harness>",
            '<harness topic="questions">QUESTIONS PENDING (asked earlier, no answer yet):\n'
            "q2: Outstanding?</harness>",
            '<harness topic="queue">running children=1; queued children=2; '
            "running background commands=0; operator-queued tasks=0; awaiting mark=0</harness>",
        ]
        assert "Unread reasoning" not in str(messages) and "Unread reasoning" not in saved
        assert any("WARNING" in line and "thinking" in line for line in lines)


@pytest.mark.parametrize("truncated", [False, True], ids=["endpoint", "truncated"])
@pytest.mark.parametrize(
    ("mode", "dag", "suffix"),
    [
        pytest.param("run", True, "\n\n" + _GRAPH_NOTICE, id="run"),
        pytest.param("plan", True, "\n\n" + _GRAPH_NOTICE, id="plan"),
        ("run", False, ""),
        ("plan", False, ""),
        ("ask", True, ""),
        ("read_only", True, ""),
        ("reviewer", True, ""),
    ],
)
def test_restart_only_names_the_graph_with_dag_tools(
    truncated: bool, mode: kinds.LoopMode, dag: bool, suffix: str
) -> None:
    """An endpoint summary and a truncation both leave the graph outside the history."""
    task = None if truncated else _TASK
    head = (
        f'<harness topic="restart">{_NOTICE}</harness>'
        if truncated
        else '<harness topic="restart">Continue from the endpoint summary above.</harness>'
        f"\n\nTASK (the goal, verbatim):\n{_TASK}"
    )
    notice = compaction.context_restart_notice(
        mode, endpoint_task=task, truncated=truncated, dag_available=dag
    )
    assert notice == head + suffix


@pytest.mark.parametrize("endpoint", [False, True])
def test_clear_restarts_without_a_summary(tmp_path: pathlib.Path, endpoint: bool) -> None:
    before, after = _drive(tmp_path, compact=True, endpoint=endpoint)
    assert before["system"] == after["system"]
    assert before["tools"] == after["tools"]
    messages = after["messages"]
    text = "\n".join(block.get("text", "") for m in messages for block in m["content"])
    assert _NOTICE in text and text.count(_TASK) == 1
    assert "list_tasks" not in text and "task graph" not in text
    for kept in (
        "Binding pin",
        "Newer instruction",
        "VERIFICATION",
        "maximize -- score",
        "Unread instruction",
        "OPERATOR ANSWERS",
        "Late answer",
        "QUESTIONS PENDING",
        "Outstanding?",
        "OPERATOR PRESENCE",
        "fallback tokens=20/1000",
        "running children=1",
    ):
        assert kept in text, kept
    assert "Old " not in str(messages)
    assert "toolu_new" in str(messages) and "Unread evidence" in str(messages)
    events = _events(tmp_path)
    (cleared,) = [row for row in events if row["type"] == "compact.cleared"]
    assert (cleared["reason"], cleared["task_id"]) == ("operator", "")
    assert cleared["dropped_messages"] > 0 and cleared["dropped_chars"] > 0
    assert cleared["kept_messages"] >= 2
    assert any(row["type"] == "compact.refused" and "/clear" in row["reason"] for row in events)


@pytest.mark.parametrize("endpoint", [False, True])
@pytest.mark.parametrize(("keep", "chars"), [(0, 80000), (-1, 0)])
def test_clear_reserves_task_even_without_quotes(
    tmp_path: pathlib.Path, endpoint: bool, keep: int, chars: int
) -> None:
    _, after = _drive(tmp_path, endpoint=endpoint, keep=keep, chars=chars)
    assert sum(b.get("text", "").count(_TASK) for m in after["messages"] for b in m["content"]) == 1
    messages = str(after["messages"])
    assert "Preserve spacing." in messages and "Binding pin" in messages
    assert "Newer instruction" not in messages and "Older instruction" not in messages
    assert "Unread instruction" in messages and "Late answer" in messages


def test_endpoint_clear_drops_a_local_restart(tmp_path: pathlib.Path) -> None:
    _, after = _drive(tmp_path, endpoint=True, signed=False)
    assert "Old summary" not in str(after["messages"])
    assert "Preserve spacing." in str(after["messages"])


def test_clear_during_tools_removes_the_endpoint_instruction(tmp_path: pathlib.Path) -> None:
    _, after = _drive(tmp_path, endpoint=True, compact=True, during_tools=True)
    assert [e["type"] for e in _events(tmp_path) if e["type"].startswith("compact.")][-4:] == [
        "compact.requested",
        "compact.summarize.call",
        "compact.summarize.done",
        "compact.cleared",
    ]
    text = str(after["messages"])
    assert "Unread evidence" in text and _NOTICE in text and "Signed summary" not in text
    assert "Continue from the endpoint summary above." not in text


@pytest.mark.parametrize("endpoint", [False, True])
@pytest.mark.parametrize("advance", [False, True])
def test_clear_restates_focus_and_queue(
    tmp_path: pathlib.Path, advance: bool, endpoint: bool
) -> None:
    session = layout.SessionLayout(state_dir=tmp_path, session_id="source-AAAA11")
    session.ensure()
    graph = curator.GraphCurator(session)
    parent = None
    for title in ("Root", "First task", "Queued task"):
        node = graph.add_subtask(
            models.AddSubtaskIntent(
                parent_id=parent, draft=models.TaskNodeDraft(title=title, created_by="user")
            )
        )
        parent = parent or node.id
    before, after = _drive(
        session.session_dir, graph=graph, during_tools=advance, endpoint=endpoint
    )
    assert str(after["messages"]).count(_GRAPH_NOTICE) == 1
    for call, changed in ((before, False), (after, advance)):
        text = str(call["messages"])
        assert text.count('<harness topic="focus">Current task') == 1
        assert ("Queued task" if changed else "First task") in text
        if not changed:
            assert "operator-queued tasks=1" in text
    assert len(graph.nodes()) == 3


@pytest.mark.parametrize("during_summary", [False, True])
def test_clear_keeps_loads_and_rebuilds_the_next_offer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, during_summary: bool
) -> None:
    """The first request after clear sees both a surviving load and a new denial."""
    (tmp_path / "manifest.json").write_text("{}")
    path = tmp_path / "loop_state.json"
    path.write_text(test_harness._resume_snapshot(next_turn=1).model_dump_json())
    cfg = config_model.Config.model_validate({"mcp": {"tool_search_threshold": 1}})
    calls: list[dict[str, Any]] = []
    counted: list[int] = []
    meter = window.context_meter
    name = "mcp__s__read_file"
    search = "mcp_tool_search"

    def count(*args: Any, prefix_chars: int, **kwargs: Any) -> nudges.ContextMeter | None:
        counted.append(prefix_chars)
        return meter(*args, prefix_chars=prefix_chars, **kwargs)

    monkeypatch.setattr(window, "context_meter", count)

    def worker(**kwargs: Any) -> provider_types.ProviderResponse:
        calls.append(kwargs)
        if len(calls) == 1:
            return test_harness._tool_resp(search, {"query": name}, tool_id="find")
        if len(calls) == 2:
            if during_summary:
                assert ipc.request_compact(tmp_path, focus="files")
            else:
                assert ipc.request_clear(tmp_path)
            return test_harness._tool_resp("read_file", {"path": "manifest.json"}, tool_id="read")
        if during_summary and len(calls) == 3:
            assert ipc.request_clear(tmp_path)
            return test_harness._resp("Too late")
        return test_harness._resp("Done")

    def take_clear() -> bool:
        if not ipc.take_clear_request(tmp_path):
            return False
        ipc_approvals.set_session_deny(tmp_path, "mcp.old")
        return True

    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        tools = [{"name": "read.file"}, {"name": "extra"}]
        peer.answers["tools/list"] = lambda _: (200, {"result": {"tools": tools}})
        old = dataclasses.replace(peer.spec, name="old")
        with contextlib.closing(mcp_client.MCPManager.start([old, peer.spec])) as manager:
            d = dispatch.ToolDispatcher(
                root=tmp_path, config=cfg, mcp_manager=manager, session_dir=tmp_path
            )
            wf = test_harness._wf(
                config=cfg,
                dispatcher=d,
                provider=mock.Mock(call=worker),
                max_turns=3,
                resume_state_path=path,
                events=event_log.EventSink(tmp_path / "logs.jsonl"),
                compaction=window.CompactionSettings(keep_recent_turns=0),
                bridge=operator_bridge.OperatorBridge(
                    compact_requested=lambda: ipc.read_compact_request(tmp_path),
                    compact_clear=lambda: ipc.clear_compact_request(tmp_path),
                    clear_requested=lambda: ipc.clear_requested(tmp_path),
                    take_clear=take_clear,
                ),
            )
            wf.resume(steer="Continue")
            assert len(calls) == (4 if during_summary else 3)
            assert "mcp__old__" in calls[1]["tools"][-2].description
            after = calls[-1]
            assert _NOTICE in str(after["messages"]) and search not in str(after["messages"])
            assert [t.name for t in after["tools"][-2:]] == [search, name]
            assert "mcp__old__" not in after["tools"][-2].description
            assert counted == [
                window.request_prefix_chars(sent["system"], sent["tools"])
                for sent in (*calls[:2], after)
            ]
            checkpoint = loop_snapshot.load_session_snapshot(tmp_path / "checkpoints/0003.json")
            assert search not in str(checkpoint.messages)
            assert [key.tool_name for key in checkpoint.mcp_loaded_tools] == ["read.file"]
            resumed = test_harness._wf(
                config=cfg,
                dispatcher=d,
                provider=mock.Mock(call=worker),
                max_turns=1,
                resume_state_path=path,
            )
            resumed.resume(steer="Resume")
            assert calls[-1]["tools"] == after["tools"]
            assert search not in str(calls[-1]["messages"])


def test_a_denial_during_a_clear_reaches_the_prompt_and_the_tools_together(
    tmp_path: pathlib.Path,
) -> None:
    """The rebuilt tools dropped `run_command` under a prompt that says to commit with it."""
    (tmp_path / "manifest.json").write_text("{}")
    path = tmp_path / "loop_state.json"
    path.write_text(test_harness._resume_snapshot(next_turn=1).model_dump_json())
    cfg = config_model.Config.model_validate(
        {"git": {"control": "model"}, "sandbox": {"run_commands": "ask"}}
    )
    calls: list[dict[str, Any]] = []

    def worker(**kwargs: Any) -> provider_types.ProviderResponse:
        calls.append(kwargs)
        if len(calls) == 1:
            assert ipc.request_clear(tmp_path)
        return test_harness._tool_resp("read_file", {"path": "manifest.json"})

    def take_clear() -> bool:
        if not ipc.take_clear_request(tmp_path):
            return False
        ipc_approvals.set_session_deny(tmp_path, ipc_approvals.COMMAND_SCOPE)
        return True

    test_harness._wf(
        config=cfg,
        dispatcher=dispatch.ToolDispatcher(root=tmp_path, config=cfg, session_dir=tmp_path),
        provider=mock.Mock(call=worker),
        max_turns=3,
        resume_state_path=path,
        events=event_log.EventSink(tmp_path / "logs.jsonl"),
        bridge=operator_bridge.OperatorBridge(
            clear_requested=lambda: ipc.clear_requested(tmp_path), take_clear=take_clear
        ),
    ).resume(steer="Continue")
    assert _NOTICE in str(calls[1]["messages"])
    assert [
        (loop.MODEL_GIT_RULE in call["system"], "run_command" in {t.name for t in call["tools"]})
        for call in calls
    ] == [(True, True), (True, True), (False, False)]


def test_clear_with_nothing_to_drop_is_refused(tmp_path: pathlib.Path) -> None:
    """A refused clear keeps the MCP loads too, even while their server is away."""
    (tmp_path / "manifest.json").write_text("{}")
    snap = tmp_path / "loop_state.json"
    load = mcp_search.Identity(origin="config", server_name="s", tool_name="read.file")
    snap.write_text(test_harness._resume_snapshot(mcp_loaded_tools=(load,)).model_dump_json())
    worker = mock.Mock()
    worker.call.return_value = test_harness._resp()
    wf = test_harness._wf(
        provider=worker,
        events=event_log.EventSink(tmp_path / "logs.jsonl"),
        resume_state_path=snap,
        max_turns=1,
        bridge=operator_bridge.OperatorBridge(take_clear=lambda: ipc.take_clear_request(tmp_path)),
    )
    assert ipc.request_clear(tmp_path)
    wf.resume(steer="Continue")
    worker.call.assert_called_once()
    assert _NOTICE not in str(worker.call.call_args.kwargs["messages"])
    assert any(
        row["type"] == "compact.refused" and "/clear" in row["reason"] for row in _events(tmp_path)
    )
    assert loop_snapshot.load_session_snapshot(snap).mcp_loaded_tools == (load,)


@pytest.mark.parametrize("summary", ["", "Summary that arrived too late"])
def test_clear_during_worker_summary(tmp_path: pathlib.Path, summary: str) -> None:
    (tmp_path / "manifest.json").write_text("{}")
    history = loop_conversation.Conversation()
    history.notice(_TASK, origin="operator")
    drops._reads(history, "Old evidence", "More evidence")
    snap = tmp_path / "loop_state.json"
    snap.write_text(
        test_harness._resume_snapshot(
            original_task=_TASK, messages=history.to_wire(snapshot=True)
        ).model_dump_json()
    )
    calls: list[str] = []
    helper = mock.Mock()
    helper.call.return_value = test_harness._resp("Fallback summary")

    def worker(**kwargs: Any) -> provider_types.ProviderResponse:
        calls.append(str(kwargs["messages"]))
        if len(calls) == 1:
            assert ipc.request_clear(tmp_path)
            return test_harness._resp(summary)
        return test_harness._resp("Done")

    assert ipc.request_compact(tmp_path, focus="files")
    wf = test_harness._wf(
        config=config_model.Config(),
        provider=mock.Mock(call=worker),
        resume_state_path=snap,
        max_turns=1,
        events=event_log.EventSink(tmp_path / "logs.jsonl"),
        compaction=window.CompactionSettings(
            helper=helper, helper_context_tokens=100000, keep_recent_turns=0
        ),
        bridge=operator_bridge.OperatorBridge(
            compact_requested=lambda: ipc.read_compact_request(tmp_path),
            compact_clear=lambda: ipc.clear_compact_request(tmp_path),
            clear_requested=lambda: ipc.clear_requested(tmp_path),
            take_clear=lambda: ipc.take_clear_request(tmp_path),
        ),
    )
    wf.resume(steer="Continue")
    helper.call.assert_not_called()
    before, after = calls
    assert "Old evidence" in before and "Old evidence" not in after and _NOTICE in after
    assert not ipc.clear_requested(tmp_path)
    assert [
        e["type"]
        for e in _events(tmp_path)
        if e["type"] in ("compact.summarize.call", "compact.summarize.done", "compact.cleared")
    ] == ["compact.summarize.call", "compact.cleared"]


def test_claude_code_respawns_after_a_clear(tmp_path: pathlib.Path) -> None:
    binary, cap = claude._install(
        tmp_path,
        {
            "turns": [
                [
                    claude._round(
                        tool_uses=[
                            {"id": "toolu_new", "name": "read_file", "input": {"path": "new.py"}}
                        ]
                    ),
                    claude._round(text="done"),
                ]
            ]
        },
    )
    provider = claude._provider(binary)
    try:
        _drive(tmp_path, provider=provider)
        first, second = claude._spawns(cap)
        assert not claude._alive(first["pid"]) and claude._alive(second["pid"])
        before, after = claude._user_texts(cap)
        assert "Old evidence" in before and "Old " not in after
        assert _NOTICE in after and "Unread evidence" in after
        assert "This session continues an earlier one" not in after
    finally:
        provider.close()


def test_fork_before_a_clear_holds_the_whole_conversation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    head = checkpoints._git_repo(repo)
    monkeypatch.chdir(repo)
    state = paths.state_dir(repo)
    src = checkpoints._seed_source_run(state, "source-AAAA11", head_sha=head, turns=(1,))
    _drive(src.session_dir, head=head)
    worker = mock.Mock()
    worker.call.return_value = test_harness._resp()
    wf = test_harness._wf(
        provider=worker, resume_state_path=src.session_dir / "loop_state.json", max_turns=1
    )
    wf.resume(steer="Resume")
    resumed = str(worker.call.call_args.kwargs["messages"])
    assert _NOTICE in resumed and "Old evidence" not in resumed
    assert (
        fork._cmd_fork((), src.session_id, at_turn=5, new_session_id="kid-CCCC33", no_run=True) == 0
    )
    dst = layout.SessionLayout(state_dir=state, session_id="kid-CCCC33")
    original = str(loop_snapshot.load_session_snapshot(dst.checkpoint_path(0)).messages)
    assert "Old evidence" in original and "Old dialogue" in original and _NOTICE not in original
