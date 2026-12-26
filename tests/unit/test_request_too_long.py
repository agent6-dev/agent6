"""Exercise length refusals from the wire through the worker's next send."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any
from unittest import mock

import pytest

from agent6 import budget, kinds
from agent6.app import execution_harness, role_providers
from agent6.graph import curator, models
from agent6.harness import loop_conversation, loop_drive, operator_bridge, provider_call
from agent6.harness.compaction import driver, window
from agent6.providers import (
    anthropic,
    claude_code,
    openai,
    provider_types,
    stream_lifecycle,
    transport,
)
from agent6.sessions import event_log, ipc, journal_context
from agent6.sessions import layout as sessions_layout
from agent6.tools import results
from agent6.viewmodel import events, log_line, transcript
from tests.unit import (
    test_claude_code_provider,
    test_harness,
    test_openai_provider,
    test_openai_streaming,
    test_responses_provider,
)
from tests.unit import test_compaction_writers as writers

_LENGTH = {"code": "context_length_exceeded", "message": "context full"}
_PROMPT = {"type": "invalid_request_error", "message": "prompt is too long: 9000 tokens"}
_SIZE = {"type": "request_too_large", "message": "request exceeds size limit"}


@pytest.mark.parametrize(
    ("backend", "error", "status"),
    [
        ("openai", _LENGTH, 400),
        ("responses", _LENGTH, 400),
        ("anthropic", _PROMPT, 400),
        ("anthropic", _SIZE, 413),
    ],
)
@pytest.mark.parametrize("route", ["http", "setup", "body", "stream"])
def test_length_refusal_survives_the_transport(
    backend: str, error: dict[str, str], status: int, route: str
) -> None:
    """A length refusal ends the logical call without a transport retry or adaptation."""
    frame: dict[str, Any] = {"error": error}
    if backend == "anthropic":
        provider = anthropic.AnthropicProvider(api_key="sk-test", model="claude-test")
        frame["type"] = "error"
    elif backend == "responses":
        provider = test_responses_provider._provider()
        frame["status"] = "failed"
        if route == "stream":
            frame = {"type": "response.failed", "response": frame}
    else:
        provider = openai.OpenAIProvider(api_key="sk-test", model="m")
    code = status if route in ("http", "setup") else 200
    stream = test_openai_streaming._FakeStreamResponse(
        status_code=code,
        lines=["event: error", *test_openai_streaming._chunk(frame)],
        error_body=json.dumps(frame),
    )
    with (
        mock.patch.object(
            transport, "http_post", return_value=test_openai_provider._fake_response(frame, code)
        ) as post,
        mock.patch.object(stream_lifecycle, "http_stream", return_value=stream) as sse,
        pytest.raises(provider_types.ProviderError, match=error["message"]) as caught,
    ):
        provider.call(
            system="s",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=print if route in ("setup", "stream") else None,
        )
    assert sse.call_count + post.call_count == 1
    assert caught.value.status_code == status and caught.value.fatal
    assert isinstance(caught.value, provider_types.RequestTooLongError)


def test_length_refusal_requires_the_specific_code_or_typed_prefix() -> None:
    """A status, incidental mention, media error or output cap is not a length refusal."""
    for status, error in (
        (400, {"message": "prompt is too long"}),
        (422, {"type": "invalid_request_error", "message": "system prompt is too long"}),
        (413, "Request Entity Too Large"),
        (413, {"code": "image_too_large"}),
        (400, {"type": "invalid_request_error", "message": "max_tokens is too large"}),
        (400, {"code": "max_output_tokens"}),
    ):
        assert not provider_types.refuses_request_length(error, status)
    assert provider_types.refuses_request_length(json.dumps({"error": _LENGTH}), 422)


@pytest.mark.parametrize("kind", ["error", "response.done"])
def test_length_refusal_in_a_responses_terminal_event(kind: str) -> None:
    frame = (
        {"type": kind, **_LENGTH}
        if kind == "error"
        else {"type": kind, "response": {"status": "failed", "error": _LENGTH}}
    )
    stream = test_openai_streaming._FakeStreamResponse(
        status_code=200, lines=test_openai_streaming._chunk(frame)
    )
    with (
        mock.patch.object(stream_lifecycle, "http_stream", return_value=stream),
        pytest.raises(provider_types.ProviderError, match="context full") as caught,
    ):
        test_responses_provider._provider().call(
            system="s", messages=[{"role": "user", "content": "go"}], text_delta_callback=print
        )
    assert caught.value.fatal and isinstance(caught.value, provider_types.RequestTooLongError)


class _Dispatcher(test_harness._StubDispatcher):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def dispatch(
        self, name: str, raw_input: dict[str, Any], *, origin: object = None
    ) -> results.ToolResult:
        self.calls.append(name)
        return results.RawResult({"value": "unread result"})


@pytest.mark.parametrize("endpoint", [False, True])
@pytest.mark.parametrize("again", [False, True])
def test_worker_compacts_once_without_repeating_tools(
    tmp_path: pathlib.Path, endpoint: bool, again: bool
) -> None:
    """A resend has fresh identity, usage and history, but belongs to the same turn."""
    dispatcher = _Dispatcher()
    worker = mock.MagicMock()
    worker.call.side_effect = [
        test_harness._tool_resp("read_file", {"path": "."}),
        provider_types.RequestTooLongError(
            "first refusal", usage=provider_types.ProviderUsage(33, 0, 0, 0)
        ),
        provider_types.RequestTooLongError(
            "second refusal", usage=provider_types.ProviderUsage(14, 0, 0, 0)
        )
        if again
        else test_harness._tool_resp("finish_session", {"summary": "done"}, tool_id="finish"),
    ]
    helper = writers.Writer(writers.response("short handoff"))
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    tracker = budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    snapshot = tmp_path / "snapshot.json"
    harness = test_harness._wf(
        root=tmp_path,
        dispatcher=dispatcher,
        max_turns=2,
        events=sink,
        resume_state_path=snapshot,
        provider=role_providers.InstrumentedProvider(worker, "worker", "m", "p", sink, tracker),
        compaction=window.CompactionSettings(
            helper=helper,
            helper_context_tokens=200000,
            keep_recent_turns=1,
            endpoint=provider_types.EndpointCompaction(endpoint, endpoint),
        ),
    )
    conv = loop_conversation.Conversation()
    conv.notice("original task", origin="operator")
    conv.assistant([{"type": "text", "text": "EARLY " + "x" * 5000}])
    conv.notice("operator steer", origin="operator")
    result = loop_drive.drive_loop(
        harness,
        system="s",
        conversation=conv,
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="original task",
    )
    rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
    assert not [e for e in rows if e["type"] in ("provider.fatal", "provider.retry")]
    assert result.reason == ("provider_error" if again else "finish_session")
    if again:
        assert "second refusal" in result.summary
    assert dispatcher.calls == (["read_file"] if again else ["read_file", "finish_session"])
    assert worker.call.call_count == 3 and len(helper.calls) == 1
    assert "EARLY" in str(helper.calls[0]["messages"])
    resent = str(worker.call.call_args.kwargs["messages"])
    assert "EARLY" not in resent and "cache_control" in resent
    for text in ("original task", "short handoff", "operator steer", "unread result"):
        assert text in resent
    assert "short handoff" in snapshot.read_text()
    settled = [e for e in rows if e["type"] == "model.result"]
    assert len({e["model_call_id"] for e in settled}) == 3
    assert [e["input_tokens"] for e in settled] == [1, 33, 14 if again else 1]
    done = [e for e in rows if e["type"] == "compact.summarize.done"]
    assert [(e["reason"], e["writer"]) for e in done] == [("too_long", "helper")]
    refused = [e for e in rows if e["type"] == "compact.too_long"]
    expected = [(False, "first refusal")]
    lines = ["Request too long. Compacting once."]
    if again:
        expected.append((True, "second refusal"))
        lines.append("Request still too long after compaction.")
    assert [(e["compacted"], e["error"]) for e in refused] == expected
    assert all(isinstance(events.parse_event(e), journal_context.CompactTooLong) for e in refused)
    assert [item.body for item in transcript.fold_transcript(refused)] == lines
    for row, line in zip(refused, lines, strict=True):
        assert line in log_line.format_log_line(row)
    logged: list[str] = []
    for row in rows:
        execution_harness.headless_marker(row, log=logged.append)
    assert logged[0] == f"[agent6] {lines[0]}"
    assert "context compacted:" in logged[1]
    if again:
        assert logged[2] == f"[agent6] {lines[1]}"


@pytest.mark.parametrize("review", [False, True])
def test_a_refused_claude_code_session_is_summarized_and_resent_once(
    tmp_path: pathlib.Path, review: bool
) -> None:
    """Each retry sent the whole history to a new Claude Code session."""
    finish = {"name": "finish_session", "input": {"summary": "done"}}
    refusal = {"text": "Prompt is too long", "over_chars": 5000}
    (tmp_path / "helper").mkdir()
    binary, worker = test_claude_code_provider._install(
        tmp_path, {"synthetic_error": refusal, "turns": [[{"tool_uses": [finish]}]]}
    )
    summarizer, helper = test_claude_code_provider._install(
        tmp_path / "helper", {"turns": [[{"text": "short handoff"}]]}
    )
    provider = test_claude_code_provider._provider(binary)
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    harness = test_harness._wf(
        root=tmp_path,
        provider=provider,
        dispatcher=_Dispatcher(),
        max_turns=2,
        events=sink,
        call=provider_call.CallSettings(retry_count=1, retry_delay_s=0),
        contract=kinds.ConversationContract("s", "task", 2) if review else None,
        mode="reviewer" if review else "run",
        compaction=window.CompactionSettings(
            helper=test_claude_code_provider._provider(summarizer),
            helper_context_tokens=200000,
            keep_recent_turns=0,
            endpoint=claude_code.ENDPOINT_COMPACTION,
        ),
    )
    result = loop_drive.drive_loop(
        harness,
        system="s",
        conversation=writers.history(),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="task",
    )
    provider.close()
    rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
    assert not [e for e in rows if e["type"] in ("provider.fatal", "provider.retry")]
    refused = [e for e in rows if e["type"] == "compact.too_long"]
    done = [e for e in rows if e["type"] == "compact.summarize.done"]
    sent = test_claude_code_provider._user_texts(worker)
    assert "EARLY" in sent[0]
    if review:
        assert result.reason == "provider_error" and "Prompt is too long" in result.summary
        assert len(sent) == 1 and not refused and not done
        return
    assert result.reason == "finish_session"
    assert [e["error"] for e in refused] == ["claude result error: Prompt is too long"]
    assert [(e["reason"], e["writer"]) for e in done] == [("too_long", "helper")]
    assert rows.index(refused[0]) < rows.index(done[0])
    assert "EARLY" in test_claude_code_provider._user_texts(helper)[0]
    assert len(test_claude_code_provider._spawns(worker)) == len(sent) == 2
    assert "EARLY" not in sent[1] and "short handoff" in sent[1]


@pytest.mark.parametrize(
    "case", ["task", "failed", "too_long", "larger", "stop", "spent", "review", "summary"]
)
def test_length_refusal_without_a_resend(tmp_path: pathlib.Path, case: str) -> None:
    """Neither a side call nor a failed, interrupted or non-shrinking restart buys another send."""
    tracker = budget.BudgetTracker(max_usd=1, max_tokens_fallback=-1, max_plan_points=-1)
    stopped = False

    def summarize(**kwargs: Any) -> provider_types.ProviderResponse:
        nonlocal stopped
        if case == "too_long":
            raise provider_types.RequestTooLongError("helper refused")
        if case == "spent":
            tracker.record(
                route=kinds.ModelRoute("p", "m"),
                input_tokens=10,
                output_tokens=5,
                cache_read_tokens=0,
                cache_write_tokens=0,
                cost_usd=2,
            )
        stopped = case == "stop"
        return writers.response({"failed": "", "larger": "x" * 100000}.get(case, "handoff"))

    refusal = provider_types.RequestTooLongError("worker refused")
    provider = mock.MagicMock()
    # An endpoint summary follows the reply inside turn_provider_call.
    provider.call.side_effect = [writers.response(), refusal] if case == "summary" else [refusal]
    helper = mock.MagicMock()
    helper.call.side_effect = summarize
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    harness = test_harness._wf(
        root=tmp_path,
        provider=provider,
        dispatcher=_Dispatcher(),
        events=sink,
        budget=tracker,
        bridge=operator_bridge.OperatorBridge(
            stop=lambda: ipc.StopRequest(execution="e", now=True) if stopped else None
        ),
        contract=kinds.ConversationContract("s", "task", 1) if case == "review" else None,
        mode="reviewer" if case == "review" else "run",
        compaction=window.CompactionSettings(
            helper=helper,
            helper_context_tokens=200000,
            keep_recent_turns=1,
            summarize_at_chars=100 if case == "summary" else 1000000,
            endpoint=provider_types.EndpointCompaction(writes_summary=case == "summary"),
        ),
    )
    conv = writers.history() if case != "task" else loop_conversation.Conversation()
    if case == "task":
        conv.notice("task", origin="operator")
    result = loop_drive.drive_loop(
        harness,
        system="s",
        conversation=conv,
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="task",
    )
    rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
    assert not [e for e in rows if e["type"] in ("provider.fatal", "provider.retry")]
    side = case in ("review", "summary")
    assert len([e for e in rows if e["type"] == "compact.too_long"]) == (0 if side else 1)
    assert provider.call.call_count == (2 if case == "summary" else 1)
    assert helper.call.call_count == (0 if side or case == "task" else 1)
    assert result.reason == {"stop": "steer_abort", "spent": "budget_exhausted"}.get(
        case, "provider_error"
    )
    if result.reason == "provider_error":
        assert "worker refused" in result.summary
        assert not any(e["type"] == "compact.summarize.done" for e in rows)


@pytest.mark.parametrize("keep", [0, window.KEEP_RECENT_CHARS])
def test_forced_local_restart_carries_the_prior_endpoint_summary_to_the_helper(keep: int) -> None:
    """A signed summary belongs at the head of its request, never inside the replayed tail."""
    conv = loop_conversation.Conversation()
    conv.adopt({"type": "compaction", "content": "prior progress " * 500}, [], "task")
    conv.assistant([{"type": "text", "text": "answer"}])
    conv.notice("next", origin="operator")
    worker = writers.Writer(writers.response())
    helper = writers.Writer(writers.response("progress so far"))
    turn = writers.context(worker, helper, [], conversation=conv, pins=("a pin",))
    turn = dataclasses.replace(
        turn, settings=dataclasses.replace(turn.settings, keep_recent_chars=keep)
    )
    compactor = driver.Endpoint(tier2_floor_chars=1000000)
    assert compactor.too_long(turn)
    assert not worker.calls and "prior progress" in str(helper.calls[0]["messages"])
    wire = str(conv.to_wire())
    assert "prior progress" not in wire
    assert all(text in wire for text in ("progress so far", "a pin", "next"))


def test_larger_summary_preserves_history_and_open_tasks(tmp_path: pathlib.Path) -> None:
    """A rejected restart must not apply the helper's check-off."""
    graph = curator.GraphCurator(
        sessions_layout.SessionLayout(state_dir=tmp_path, session_id="run")
    )
    for parent, title in ((None, "Root"), ("0001", "Check this")):
        graph.add_subtask(
            models.AddSubtaskIntent(
                parent_id=parent, draft=models.TaskNodeDraft(title=title, created_by="worker")
            )
        )
    nodes = graph.nodes()
    summary = "x" * 100000 + '\n```checkoff\n{"completed_ids": ["0002"]}\n```'
    helper = writers.Writer(writers.response(summary))
    events_seen: list[Any] = []
    turn = dataclasses.replace(
        writers.context(writers.Writer(writers.response()), helper, events_seen), curator=graph
    )
    before = turn.conversation.to_wire()
    assert not driver.Tiered().too_long(turn)
    assert "Check this" in str(helper.calls[0])
    assert turn.conversation.to_wire() == before and graph.nodes() == nodes
    assert (
        journal_context.CompactSummarizeFailed(
            error="summary did not shorten the request", writer="helper"
        )
        in events_seen
    )
