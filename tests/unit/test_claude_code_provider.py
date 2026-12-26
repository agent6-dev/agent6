# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The claude_code provider against `fake_claude.py`.

The stand-in speaks the stream-json protocol in the exact line order Claude Code 2.1.251 uses:
argv and environment, the MCP handshake, one round per call with the tool calls answered by
the next call, the continuation rule, the restart replay, plan-metered budgeting, and every
failure mapped to ProviderError.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import dataclasses
import io
import json
import os
import pathlib
import select
import subprocess
import sys
import tempfile
import time
from collections.abc import Generator
from typing import IO, Any, get_args
from unittest import mock

import pytest

from agent6 import budget as agent6_budget
from agent6 import kinds, portable
from agent6.app import role_providers
from agent6.config import model as config_model
from agent6.harness import loop_conversation, loop_drive, operator_bridge, result_fit
from agent6.harness.compaction import window
from agent6.prompts import compaction, notices
from agent6.providers import (
    claude_code,
    claude_code_session,
    claude_code_wire,
    provider_calls,
    provider_types,
    stream_lifecycle,
)
from agent6.sessions import event_log
from agent6.viewmodel import transcript_render
from tests.unit import test_harness

FAKE = pathlib.Path(__file__).with_name("fake_claude.py")
TOOLS = [
    provider_types.ToolDefinition(
        name="read_file",
        description="Read a file.",
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    ),
    provider_types.ToolDefinition(
        name="finish_session",
        description="Finish.",
        input_schema={
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "result": {"anyOf": [{"type": "object"}, {"type": "null"}]},
            },
            "additionalProperties": False,
        },
    ),
]
USER0: list[dict[str, Any]] = [
    {"role": "user", "content": [{"type": "text", "text": "TASK:\nwrite hello"}]}
]
_IMAGE = kinds.MediaAttachment(b"x", "image/png", "")
_NOTICE = loop_conversation.Notice(notices.render(notices.Topic.VERIFY, "the gate is red"))
_STEER = loop_conversation.Notice(
    "OPERATOR STEERING (a mid-run instruction from the operator):\nstop here", "operator"
)
_PARENT_STEER = loop_conversation.Notice(f"{operator_bridge.PARENT_STEERING}\nstop here", "parent")


def _install(tmp_path: pathlib.Path, scenario: dict[str, Any]) -> tuple[str, pathlib.Path]:
    """Install the fake as `<tmp>/bin/claude`.

    The stub carries the scenario and capture paths itself; the provider's curated env passes
    nothing else.
    """
    scen = tmp_path / "scenario.json"
    scen.write_text(json.dumps(scenario), encoding="utf-8")
    cap = tmp_path / "capture.jsonl"
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    stub = bindir / "claude"
    stub.write_text(
        f"#!/bin/sh\nFAKE_CLAUDE_SCENARIO={scen} FAKE_CLAUDE_CAPTURE={cap}"
        f' exec {sys.executable} {FAKE} "$@"\n',
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return str(stub), cap


def _rescenario(tmp_path: pathlib.Path, scenario: dict[str, Any]) -> None:
    (tmp_path / "scenario.json").write_text(json.dumps(scenario), encoding="utf-8")


def _captured(cap: pathlib.Path) -> list[dict[str, Any]]:
    if not cap.exists():
        return []
    return [json.loads(line) for line in cap.read_text(encoding="utf-8").splitlines() if line]


def _spawns(cap: pathlib.Path) -> list[dict[str, Any]]:
    return [c for c in _captured(cap) if "argv" in c]


def _stdin(cap: pathlib.Path) -> list[dict[str, Any]]:
    return [c["stdin"] for c in _captured(cap) if "stdin" in c]


def _user_texts(cap: pathlib.Path) -> list[str]:
    return [
        "".join(b.get("text", "") for b in line["message"]["content"])
        for line in _stdin(cap)
        if line.get("type") == "user"
    ]


def _tool_answers(cap: pathlib.Path) -> list[list[dict[str, Any]]]:
    out: list[list[dict[str, Any]]] = []
    for line in _stdin(cap):
        rpc = ((line.get("response") or {}).get("response") or {}).get("mcp_response") or {}
        result = rpc.get("result") or {}
        if "content" in result:
            out.append(result["content"])
    return out


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _budget() -> agent6_budget.BudgetTracker:
    return agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)


def _provider(binary: str, **kw: Any) -> claude_code.ClaudeCodeProvider:
    options: dict[str, Any] = {"budget": _budget(), **kw}
    return claude_code.ClaudeCodeProvider(model="claude-haiku-4-5", binary=binary, **options)


def _round(**kw: Any) -> dict[str, Any]:
    return kw


def _usage(inp: int, out: int, read: int = 0, create: int = 0) -> dict[str, int]:
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": create,
    }


def test_argv_is_operator_config_only_and_the_private_dir_is_removed_on_close(
    tmp_path: pathlib.Path,
) -> None:
    binary, cap = _install(tmp_path, {"turns": [[_round(text="hi")]]})
    provider = _provider(binary, effort="low")
    system = "SYSTEM TEXT SECRET_SYS"
    provider.call(
        system=system,
        messages=[{"role": "user", "content": [{"type": "text", "text": "TASK SECRET_TASK"}]}],
        tools=TOOLS,
    )
    spawn = _spawns(cap)[0]
    argv = spawn["argv"]
    prompt_file = pathlib.Path(argv[argv.index("--system-prompt-file") + 1])
    assert (binary, *argv) == claude_code_wire.claude_argv(
        binary, "claude-haiku-4-5", "low", prompt_file
    )
    assert all("SECRET_SYS" not in a and "SECRET_TASK" not in a for a in argv)
    assert spawn["system_prompt"] == claude_code_wire.system_text(system, container=False)
    assert spawn["system_prompt_mode"] == 0o600
    assert spawn["cwd_entries"] == ["system_prompt.txt"]
    assert pathlib.Path(spawn["cwd"]).name.startswith("agent6-claude-")
    assert _user_texts(cap) == ["TASK SECRET_TASK"]  # a one-message history is verbatim
    assert _alive(spawn["pid"])  # a tool-passing call keeps its session
    provider.close()
    assert not _alive(spawn["pid"])
    assert not pathlib.Path(spawn["cwd"]).exists()


@pytest.mark.parametrize("isolation", ["full", "container"])
def test_the_prompt_file_tells_claude_codes_own_note_from_the_run(
    tmp_path: pathlib.Path, isolation: str
) -> None:
    """The prompt file ends with a paragraph on Claude Code's own environment note.

    Claude Code tells the model that its private cwd is the primary working directory and is not
    a git repository; a model took that directory for the workspace. Its platform, shell and OS
    version are the host's, where the commands of a container run do not run.
    """
    binary, cap = _install(tmp_path, {"turns": [[_round(text="one")], [_round(text="two")]]})
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    cfg = config_model.Config.model_validate(
        {
            "providers": {"claude": {"backend": "claude_code", "binary": binary}},
            "models": {"default": {"model": "claude/claude-haiku-4-5"}},
            "sandbox": {"isolation": isolation},
        }
    )
    provider = role_providers.build_role_provider(
        cfg, "worker", transcript_sink=sink, budget=_budget()
    )
    first = provider.call(system="WORKER PROMPT", messages=USER0, tools=TOOLS)
    history = [
        *USER0,
        {"role": "assistant", "content": first.raw["content"]},
        {"role": "user", "content": [{"type": "text", "text": "go on"}]},
    ]
    assert provider.call(system="WORKER PROMPT", messages=history, tools=TOOLS).text == "two"
    provider.call(system="SIDE PROMPT", messages=USER0, tools=None)
    provider_calls.close_provider(provider)

    worker, side = _spawns(cap)  # the worker's second round continued its process
    paragraph = (
        "This run's working directory is the workspace. The environment note that Claude Code adds"
        " to this conversation names another directory as the primary working directory: a"
        " temporary directory that agent6 starts Claude Code in. Whether that temporary directory"
        " is a git repository says nothing about the workspace."
    )
    if isolation == "container":
        paragraph += (
            " This run's commands run in a container. The platform, shell and OS version in that"
            " note describe the host."
        )
    assert worker["system_prompt"] == f"WORKER PROMPT\n\n{paragraph}"
    assert side["system_prompt"] == f"SIDE PROMPT\n\n{paragraph}"
    recorded = transcript_render.load_transcripts(tmp_path / "transcripts")
    assert [t["request"]["body"]["system"] for t in recorded] == [
        worker["system_prompt"],
        worker["system_prompt"],
        side["system_prompt"],
    ]


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-opus-5-6", "claude-opus-6", "opus"])
def test_claude_argv_requests_summarized_thinking_but_for_an_old_model(model: str) -> None:
    """An unlisted model or a bare family name got no flag, so its thinking was not shown."""
    prompt = pathlib.Path("system_prompt.txt")
    opus = claude_code_wire.claude_argv("claude", model, "high", prompt)
    haiku = claude_code_wire.claude_argv("claude", "claude-haiku-4-5", "high", prompt)
    assert "--thinking-display" in opus
    assert opus[opus.index("--thinking-display") + 1] == "summarized"
    assert "--thinking-display" not in haiku


def test_the_child_is_kept_out_of_the_escapee_sweep(tmp_path: pathlib.Path) -> None:
    """The persistent child is kept out of the escapee sweep.

    Spawned in its own session, it matches the escapee shape unless registered.
    """
    from agent6.sandbox import jail_sweep

    binary, cap = _install(tmp_path, {"turns": [[_round(text="hi")]]})
    provider = _provider(binary)
    provider.call(
        system="s",
        messages=[{"role": "user", "content": [{"type": "text", "text": "t"}]}],
        tools=TOOLS,
    )
    pid = _spawns(cap)[0]["pid"]
    assert pid in jail_sweep.own_detached
    provider.close()


def test_child_env_is_curated(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDECODE",
        "CLAUDE_CODE_SESSION_ID",
        "CLAUDE_CODE_USE_BEDROCK",
        "DBUS_SESSION_BUS_ADDRESS",
        "XDG_RUNTIME_DIR",
    ):
        monkeypatch.setenv(name, "leak")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "cc-config"))
    binary, cap = _install(tmp_path, {})
    _provider(binary).call(system="s", messages=USER0, tools=None)
    env = _spawns(cap)[0]["env"]
    assert not any(v == "leak" for v in env.values())
    assert "HOME" in env and "PATH" in env
    assert env["CLAUDE_CONFIG_DIR"] == str(tmp_path / "cc-config")
    for name, value in claude_code_wire.CLAUDE_CODE_ENV.items():
        assert env[name] == value


def test_a_line_nested_deeply_is_an_error_and_the_reader_lives(tmp_path: pathlib.Path) -> None:
    """A tool_use line nested 100,000 deep killed the reader thread; the round idled out."""
    tool_use = {"id": "t1", "name": "read_file", "input": {"path": "a"}, "deep_input": 100_000}
    binary, _cap = _install(tmp_path, {"turns": [[_round(tool_uses=[tool_use])]]})
    provider = _provider(binary, stream_limits=kinds.StreamLimits(idle_timeout_s=10.0))
    try:
        unreadable = (
            "claude wrote an unreadable JSON line:"
            " the value is nested 100004 levels deep; the limit is 100"
        )
        with pytest.raises(provider_types.ProviderError, match=unreadable):
            provider.call(system="s", messages=USER0, tools=TOOLS)
    finally:
        provider.close()


def test_handshake_answers_mcp_initialize_first_and_advertises_tools_verbatim(
    tmp_path: pathlib.Path,
) -> None:
    binary, cap = _install(tmp_path, {"turns": [[_round(text="hi")]]})
    provider = _provider(binary)
    provider.call(system="s", messages=USER0, tools=TOOLS)
    lines = _stdin(cap)
    kinds = [line["type"] for line in lines]
    # Our initialize, the MCP initialize answer, the user message, then the ack and tools/list.
    assert kinds[:3] == ["control_request", "control_response", "user"]
    listing = lines[4]["response"]["response"]["mcp_response"]["result"]["tools"]
    assert listing == [
        {"name": td.name, "description": td.description, "inputSchema": td.input_schema}
        for td in TOOLS
    ]
    provider.close()


def test_malformed_inline_frame_is_reported_instead_of_stranding_the_reader(
    tmp_path: pathlib.Path,
) -> None:
    # Long enough for the fake binary to start on a loaded box; a stranded reader still
    # ends on this timeout, with the other message.
    limits = kinds.StreamLimits(first_token_timeout_s=10.0)
    binary, cap = _install(tmp_path, {"malformed_initialize": True})

    with pytest.raises(provider_types.ProviderError, match="invalid stream-json message"):
        _provider(binary, stream_limits=limits).call(system="s", messages=USER0, tools=TOOLS)

    assert not _alive(_spawns(cap)[0]["pid"])


def test_account_email_is_scrubbed_and_never_recorded(tmp_path: pathlib.Path) -> None:
    email = "leak@example.test"
    binary, _ = _install(
        tmp_path,
        {
            "account_email": email,
            "turns": [[_round(thinking=f"user is {email}", text=f"Hi {email}, done")]],
        },
    )
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    provider = _provider(binary, transcript_sink=sink)
    resp = provider.call(system="s", messages=USER0, tools=None)
    assert resp.text == "Hi <operator-email>, done"
    assert resp.raw["content"][0]["thinking"] == "user is <operator-email>"
    for path in (tmp_path / "transcripts").glob("*.json"):
        assert email not in path.read_text(encoding="utf-8")
    assert "Leak Org" not in json.dumps(resp.raw)


def test_local_transcript_keeps_the_call_id_without_an_http_request_id(
    tmp_path: pathlib.Path,
) -> None:
    """A local process records its logical call identity without inventing an HTTP attempt."""
    binary, _ = _install(tmp_path, {"turns": [[_round(text="ok")]]})
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    inner = _provider(binary, transcript_sink=sink.for_actor("worker"))
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    provider = role_providers.InstrumentedProvider(
        inner=inner,
        actor="worker",
        model="claude-haiku-4-5",
        provider_name="claude",
        events=events,
        budget=_budget(),
    )
    provider.call(system="s", messages=USER0)
    provider.close()
    rows = [json.loads(line) for line in events.path.read_text().splitlines()]
    (call,) = [row for row in rows if row["type"] == "model.call"]
    (path,) = (tmp_path / "transcripts").glob("*.json")
    transcript = json.loads(path.read_text())
    assert transcript["actor"] == call["actor"] == "worker"
    assert transcript["model_call_id"] == call["model_call_id"]
    assert transcript["request_id"] == ""
    assert transcript["response"]["model"] == "claude-haiku-4-5-20251001"
    assert all(
        row["served_model"] == "claude-haiku-4-5-20251001"
        for row in rows
        if row["type"] in ("model.attempt", "model.result")
    )
    assert not any(row["type"] == "provider.request" for row in rows)


def test_a_cut_process_round_keeps_the_model_from_message_start(tmp_path: pathlib.Path) -> None:
    binary, _ = _install(
        tmp_path,
        {"init": {"model": "init-alias"}, "turns": [[_round(text="ok")]], "die_in_round": 1},
    )
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    with pytest.raises(provider_types.ProviderError, match="exited") as exc:
        _provider(binary, transcript_sink=sink).call(system="s", messages=USER0)
    assert exc.value.serving.model == "claude-haiku-4-5-20251001"
    (path,) = (tmp_path / "transcripts").glob("*.json")
    record = json.loads(path.read_text())
    assert record["request"]["body"]["model"] == "claude-haiku-4-5"
    assert record["outcome"] == "failed" and record["response"]["model"] == exc.value.serving.model


def test_system_init_audit_refuses_a_foreign_tool_or_an_api_key(tmp_path: pathlib.Path) -> None:
    binary, cap = _install(
        tmp_path,
        {"init": {"tools": ["read_file", "finish_session", "Bash"]}},
    )
    provider = _provider(binary)
    with pytest.raises(provider_types.ProviderError, match="extra: Bash") as exc:
        provider.call(system="s", messages=USER0, tools=TOOLS)
    assert exc.value.fatal
    assert not _alive(_spawns(cap)[0]["pid"])
    _rescenario(tmp_path, {"init": {"apiKeySource": "ANTHROPIC_API_KEY"}})
    with pytest.raises(provider_types.ProviderError, match="API key source") as exc:
        provider.call(system="s", messages=USER0, tools=TOOLS)
    assert exc.value.fatal


def test_a_cli_that_lists_prefixed_names_is_told_to_update(tmp_path: pathlib.Path) -> None:
    """A CLI that ignores `CLAUDE_AGENT_SDK_MCP_NO_PREFIX` stops the run with the remedy."""
    binary, _ = _install(
        tmp_path,
        {"init": {"tools": ["mcp__agent6__read_file", "mcp__agent6__finish_session"]}},
    )
    with pytest.raises(provider_types.ProviderError) as exc:
        _provider(binary).call(system="s", messages=USER0, tools=TOOLS)
    assert str(exc.value) == (
        "The installed Claude Code lists agent6's tools under prefixed names, so it does not"
        " honour `CLAUDE_AGENT_SDK_MCP_NO_PREFIX`. Update Claude Code."
    )
    assert exc.value.fatal


def test_a_tool_called_by_the_name_agent6s_prompts_use_reaches_agent6(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest
) -> None:
    """A tool called by the name agent6's prompts use reaches agent6 as a `tools/call`.

    Without `CLAUDE_AGENT_SDK_MCP_NO_PREFIX` the CLI lists `mcp__agent6__read_file`, and a
    model that follows the prompt's `read_file` gets "No such tool available" instead.
    """
    binary, cap = _install(
        tmp_path,
        {
            "turns": [
                [
                    _round(tool_uses=[{"id": "toolu_1", "name": "read_file", "input": {}}]),
                    _round(text="done"),
                ]
            ]
        },
    )
    provider = _provider(binary)
    request.addfinalizer(provider.close)
    first = provider.call(system="s", messages=USER0, tools=TOOLS)
    assert first.refused == {}
    provider.call(
        system="s",
        messages=[
            *USER0,
            {"role": "assistant", "content": first.raw["content"]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "R1"}],
            },
        ],
        tools=TOOLS,
    )
    assert _tool_answers(cap) == [[{"type": "text", "text": "R1"}]]


@pytest.mark.parametrize(
    ("capture", "output", "read", "write"),
    [("tool", 1000, 0, 9235), ("thinking", 1000, 8868, 366), ("text-to-result", 250, 723, 382)],
)
def test_a_cut_ends_the_process_after_the_rounds_plan_reading(
    tmp_path: pathlib.Path, capture: str, output: int, read: int, write: int
) -> None:
    """The CLI starts a second round without a result, which made the provider retry the first."""
    path = pathlib.Path(__file__).with_name("data") / f"claude-cut-{capture}.jsonl"
    lines = _captured(path)
    tools = [dataclasses.replace(TOOLS[0], name=name) for name in lines[0]["tools"]]
    first = next(line["message"] for line in lines if line["type"] == "assistant")
    binary, cap = _install(tmp_path, {"replay": path.read_text(encoding="utf-8")})
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    budget = _budget()
    provider = _provider(binary, budget=budget, transcript_sink=sink)
    streamed: list[str] = []
    try:
        reply = provider.call(
            system="s",
            messages=USER0,
            tools=tools,
            text_delta_callback=streamed.append,
            thinking_delta_callback=streamed.append,
        )
        (spawn,) = _spawns(cap)
        assert not _alive(spawn["pid"])
        assert not pathlib.Path(spawn["cwd"]).exists()
        assert (reply.stop_reason, reply.cut_call) == ("max_tokens", capture == "tool")
        assert not reply.tool_uses and reply.cost_usd is None
        assert reply.raw["id"] == "msg_test_1"
        assert reply.raw["content"] == first["content"]
        assert reply.text == first["content"][0].get("text", "")
        snap = budget.snapshot()
        assert snap.plan_latest is not None
        window_read = snap.plan_latest.binding
        assert (window_read.name, window_read.used_percent) == ("seven_day", 50)
        (usage,) = snap.per_model.values()
        assert usage.calls == 1
        for counts in (reply, usage):
            assert (counts.input_tokens, counts.output_tokens) == (2, output)
            assert (counts.cache_read_tokens, counts.cache_write_tokens) == (read, write)
        _rescenario(tmp_path, {})
        history = [*USER0, {"role": "assistant", "content": reply.raw["content"]}, *USER0]
        assert provider.call(system="s", messages=history, tools=tools).text == "DONE"
        assert len(_spawns(cap)) == 2
    finally:
        provider.close()
    records = [
        file.read_text(encoding="utf-8") for file in (tmp_path / "transcripts").glob("*.json")
    ]
    assert len(records) == 2
    for record in [*records, cap.read_text(encoding="utf-8"), "".join(streamed)]:
        assert "Output token limit hit" not in record
        assert "neighboring slots" not in record


@pytest.mark.parametrize("cut_call", [False, True])
def test_a_complete_call_in_a_cut_round_needs_no_cli_verdict(
    tmp_path: pathlib.Path, cut_call: bool
) -> None:
    """Built lines: a cut after a complete call, with or without another call in progress."""

    def stream(kind: str, **fields: Any) -> dict[str, Any]:
        return {"type": "stream_event", "event": {"type": kind, **fields}}

    complete = {"id": "first", "name": "read_file", "input": {"path": "a"}}
    block = {"type": "tool_use", **complete}
    lines = [
        {
            "type": "system",
            "subtype": "init",
            "tools": [t.name for t in TOOLS],
            "apiKeySource": "none",
        },
        stream("message_start", message={"id": "msg"}),
        stream("content_block_start", index=0, content_block={**block, "input": {}}),
        {"type": "assistant", "message": {"content": [block]}},
        stream("content_block_stop", index=0),
    ]
    if cut_call:
        second: dict[str, Any] = {**block, "id": "second", "input": {}}
        lines.append(stream("content_block_start", index=1, content_block=second))
    stop = "model_context_window_exceeded"
    lines += [
        stream("message_delta", delta={"stop_reason": stop}, usage=_usage(10, 25)),
        stream("message_stop"),
        # Waiting for tools/call would consume the second reading as well.
        *(
            {
                "type": "rate_limit_event",
                "rate_limit_info": {
                    "unifiedWindows": {"five_hour": {"utilization": value, "resetsAt": 1800000000}},
                },
            }
            for value in (0.3, 0.4)
        ),
        stream("message_start"),
    ]
    binary, cap = _install(tmp_path, {"replay": "".join(json.dumps(line) + "\n" for line in lines)})
    budget = _budget()
    provider = _provider(binary, budget=budget)
    try:
        reply = provider.call(system="s", messages=USER0, tools=TOOLS)
        assert (reply.stop_reason, reply.cut_call) == (stop, cut_call)
        assert reply.tool_uses == (complete,)
        assert reply.raw["content"] == [block]
        plan = budget.snapshot().plan_latest
        assert plan is not None and plan.binding.used_percent == 30
        assert not _alive(_spawns(cap)[0]["pid"])
    finally:
        provider.close()


def test_an_extra_round_without_a_cut_is_still_an_error(tmp_path: pathlib.Path) -> None:
    binary, _ = _install(tmp_path, {"turns": [[_round(text="one"), _round(text="two")]]})
    with pytest.raises(provider_types.ProviderError, match="started another round"):
        _provider(binary).call(system="s", messages=USER0, tools=TOOLS)


def test_tool_round_returns_at_message_stop_with_bare_names_and_plan_metered_budget(
    tmp_path: pathlib.Path,
) -> None:
    binary, cap = _install(
        tmp_path,
        {
            "rate_limit": {"five_hour": 0.32, "seven_day": 0.51},
            "turns": [
                [
                    _round(
                        thinking="think",
                        tool_uses=[{"id": "toolu_1", "name": "read_file", "input": {"path": "a"}}],
                        usage=_usage(1200, 40, read=300),
                    )
                ]
            ],
        },
    )
    provider = _provider(binary)
    resp = provider.call(system="s", messages=USER0, tools=TOOLS)
    assert resp.stop_reason == "tool_use"
    assert resp.tool_uses == ({"id": "toolu_1", "name": "read_file", "input": {"path": "a"}},)
    assert resp.raw["content"] == [
        {"type": "thinking", "thinking": "think", "signature": "sig"},
        {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a"}},
    ]
    assert (resp.input_tokens, resp.output_tokens, resp.cache_read_tokens) == (1200, 40, 300)
    assert resp.cost_usd is None
    assert _tool_answers(cap) == []  # the CLI is still blocked on tools/call
    budget = provider.budget
    assert budget is not None
    assert budget.estimate_usd() == (0.0, False)
    snap = budget.snapshot()
    assert snap.plan_latest is not None
    windows = {w.name: (w.used_percent, w.window_minutes) for w in snap.plan_latest.windows}
    assert windows == {"five_hour": (32.0, 300), "seven_day": (51.0, 10080)}
    assert snap.plan_latest.binding.name == "seven_day"
    assert snap.input_total == 1200 and snap.output_total == 40
    provider.close()


def _two_calls(
    tmp_path: pathlib.Path, *results: str, **scenario: Any
) -> tuple[claude_code.ClaudeCodeProvider, pathlib.Path, list[dict[str, Any]]]:
    """Run a round of two tool calls; return the history that answers them with the results."""
    ids = ("toolu_1", "toolu_2")
    calls = [{"id": i, "name": "read_file", "input": {"path": "a"}} for i in ids]
    turns = [[_round(tool_uses=calls), _round(text="after")]]
    binary, cap = _install(tmp_path, {"turns": turns, **scenario})
    provider = _provider(binary)
    first = provider.call(system="s", messages=USER0, tools=TOOLS)
    answers = [
        {"type": "tool_result", "tool_use_id": i, "content": text}
        for i, text in zip(ids, results, strict=True)
    ]
    history = [
        *USER0,
        {"role": "assistant", "content": first.raw["content"]},
        {"role": "user", "content": answers},
    ]
    return provider, cap, history


def test_a_turn_without_texts_sends_its_answers_alone_and_in_order(tmp_path: pathlib.Path) -> None:
    provider, cap, history = _two_calls(tmp_path, "R1", "R2")
    before = len(_stdin(cap))
    second = provider.call(system="s", messages=history, tools=TOOLS)
    assert second.text == "after" and second.stop_reason == "end_turn"
    assert [line["type"] for line in _stdin(cap)[before:]] == ["control_response"] * 2
    assert _tool_answers(cap) == [
        [{"type": "text", "text": "R1"}],
        [{"type": "text", "text": "R2"}],
    ]
    assert len(_spawns(cap)) == 1  # no respawn
    provider.close()


def test_a_changed_prompt_starts_a_new_child_on_a_history_that_extends_the_old_ones(
    tmp_path: pathlib.Path,
) -> None:
    """The live child holds the prompt of its start, so rules that changed need a new child."""
    provider, cap, history = _two_calls(tmp_path, "R1", "R2")
    provider.call(system="other rules", messages=history, tools=TOOLS)
    first, second = _spawns(cap)
    assert not _alive(first["pid"])
    assert second["system_prompt"] == claude_code_wire.system_text("other rules", container=False)
    assert _user_texts(cap)[-1] == claude_code_wire.result_text(
        claude_code_wire.render_history(history)
    )
    provider.close()


def _deliver(
    provider: claude_code.ClaudeCodeProvider,
    conv: loop_conversation.Conversation,
    said: list[loop_conversation.Notice],
) -> provider_types.ProviderResponse:
    """Add the notices to the history and make the call a run on this provider makes."""
    for notice in said:
        conv.notice(notice.text, origin=notice.origin, images=notice.images)
    harness = test_harness._wf(
        provider=provider,
        compaction=window.CompactionSettings(endpoint=claude_code.ENDPOINT_COMPACTION),
    )
    return loop_drive._send_worker_request(harness, conv, TOOLS, test_harness._state(system="s"), 1)


@pytest.mark.parametrize(
    ("said", "marked"),
    [
        ([_NOTICE], True),
        ([_STEER], False),
        ([_PARENT_STEER], False),
        ([_NOTICE, _STEER, loop_conversation.Notice("a third text")], False),
        ([dataclasses.replace(_STEER, images=(_IMAGE,)), _NOTICE], False),
    ],
    ids=["notice", "steer", "parent", "notice-steer-notice", "image-notice"],
)
def test_the_turns_texts_go_in_one_line_marked_when_the_user_wrote_none_of_them(
    tmp_path: pathlib.Path, said: list[loop_conversation.Notice], marked: bool
) -> None:
    """Claude Code presented every notice as a message of the user's.

    The line goes just before the last answer. In an answer its texts read as the command's own
    output: a child distrusted its parent's steer.
    """
    provider, cap, history = _two_calls(tmp_path, "R1", "R2")
    before = len(_stdin(cap))
    conv = loop_conversation.Conversation.from_wire(history)
    second = _deliver(provider, conv, said)
    assert second.text == "after" and second.stop_reason == "end_turn"
    sent = _stdin(cap)[before:]
    assert [line["type"] for line in sent] == ["control_response", "user", "control_response"]
    assert sent[1]["message"] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "\n\n".join(notice.text for notice in said)},
            *(loop_conversation.image_block(image) for notice in said for image in notice.images),
        ],
    }
    assert sent[1].get("isSynthetic") is (True if marked else None)
    assert _tool_answers(cap) == [
        [{"type": "text", "text": "R1"}],
        [{"type": "text", "text": "R2"}],
    ]
    assert len(_spawns(cap)) == 1  # no respawn

    # The first line of a process holds the task as well, so it is never marked.
    provider.call(system="resumed", messages=conv.to_wire(origins=True), tools=TOOLS)
    assert len(_spawns(cap)) == 2
    replay = next(line for line in reversed(_stdin(cap)) if line["type"] == "user")
    assert "isSynthetic" not in replay
    assert all(json.dumps(replay).count(json.dumps(n.text)[1:-1]) == 1 for n in said)
    provider.close()


def test_every_text_the_operator_or_the_parent_did_not_write_is_marked() -> None:
    """A new origin is not the user's until it is named here; no origin is the harness's."""
    session = mock.MagicMock(consumed=(), pending=())

    def marked(text: str, origin: loop_conversation.NoticeOrigin = "harness") -> bool:
        conv = loop_conversation.Conversation()
        conv.notice(text, origin=origin)
        tail = claude_code_session.continuation(session, conv.to_wire(origins=True))
        assert tail is not None
        return "isSynthetic" in tail.said.user_line()

    origins = [o for part in get_args(loop_conversation.NoticeOrigin) for o in get_args(part)]
    assert {o for o in origins if not marked("said", o)} == {"operator", "parent"}
    # The harness delivers the block of a run's `--pin`, which quotes the operator.
    assert marked(compaction.pinned_block(["never rebase"]))


def test_the_persist_threshold_counts_each_result_without_the_turns_texts(
    tmp_path: pathlib.Path,
) -> None:
    """A result at the threshold was refused for the notice beside it."""
    provider, cap, history = _two_calls(tmp_path, "R1", "x" * 50_000)
    history[-1]["content"].append({"type": "text", "text": "NOTICE"})
    assert provider.call(system="s", messages=history, tools=TOOLS).text == "after"
    assert _tool_answers(cap)[-1] == [{"type": "text", "text": "x" * 50_000}]
    provider.close()


def test_prose_round_reads_result_then_a_notice_is_a_user_message_and_a_popped_turn_continues(
    tmp_path: pathlib.Path,
) -> None:
    binary, cap = _install(
        tmp_path,
        {"turns": [[_round(text="first")], [_round(text="second")], [_round(text="third")]]},
    )
    provider = _provider(binary)
    first = provider.call(system="s", messages=USER0, tools=TOOLS)
    assert first.text == "first"
    history = [
        *USER0,
        {"role": "assistant", "content": first.raw["content"]},
        {"role": "user", "content": [{"type": "text", "text": "nudge"}]},
    ]
    assert provider.call(system="s", messages=history, tools=TOOLS).text == "second"
    # The loop popped the quiet "second" turn and nudged again.
    history.append({"role": "user", "content": [{"type": "text", "text": "nudge2"}]})
    assert provider.call(system="s", messages=history, tools=TOOLS).text == "third"
    assert _user_texts(cap) == ["TASK:\nwrite hello", "nudge", "nudge2"]
    assert len(_spawns(cap)) == 1
    provider.close()


def test_non_continuation_restarts_with_the_rendered_history(tmp_path: pathlib.Path) -> None:
    binary, cap = _install(tmp_path, {"turns": [[_round(text="ok")]]})
    provider = _provider(binary)
    provider.call(system="s", messages=USER0, tools=TOOLS)
    resumed = [
        *USER0,
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hidden", "signature": "x"},
                {"type": "tool_use", "id": "toolu_x", "name": "read_file", "input": {"path": "a"}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_x", "content": "R"}],
        },
    ]
    pid_before = _spawns(cap)[0]["pid"]
    provider.call(system="s", messages=resumed, tools=TOOLS)
    assert len(_spawns(cap)) == 2 and not _alive(pid_before)
    assert _user_texts(cap)[-1] == claude_code_wire.result_text(
        claude_code_wire.render_history(resumed)
    )
    assert "hidden" not in _user_texts(cap)[-1]
    provider.call(
        system="s",
        messages=[
            *resumed,
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
            {"role": "user", "content": [{"type": "text", "text": "n"}]},
        ],
        tools=TOOLS[:1],
    )
    assert len(_spawns(cap)) == 3  # the tool list changed
    provider.call(system="other", messages=USER0, tools=TOOLS[:1])
    assert len(_spawns(cap)) == 4  # the system prompt changed
    provider.close()


def test_changed_tool_definition_restarts_the_session(tmp_path: pathlib.Path) -> None:
    binary, cap = _install(tmp_path, {"turns": [[_round(text="first")], [_round(text="second")]]})
    provider = _provider(binary)
    first = provider.call(system="s", messages=USER0, tools=TOOLS)
    changed_tools = [
        provider_types.ToolDefinition(
            name="read_file",
            description="Read one UTF-8 file.",
            input_schema=TOOLS[0].input_schema,
        ),
        TOOLS[1],
    ]
    history = [
        *USER0,
        {"role": "assistant", "content": first.raw["content"]},
        {"role": "user", "content": [{"type": "text", "text": "continue"}]},
    ]

    provider.call(system="s", messages=history, tools=changed_tools)

    assert len(_spawns(cap)) == 2
    provider.close()


def test_live_context_past_the_window_reserve_restarts(tmp_path: pathlib.Path) -> None:
    binary, cap = _install(
        tmp_path,
        {"turns": [[_round(text="a", usage=_usage(5000, 10))], [_round(text="b")]]},
    )
    provider = _provider(binary, context_tokens=20_000)  # reserve 16_384 -> 3_616 left
    first = provider.call(system="s", messages=USER0, tools=TOOLS)
    history = [
        *USER0,
        {"role": "assistant", "content": first.raw["content"]},
        {"role": "user", "content": [{"type": "text", "text": "n"}]},
    ]
    provider.call(system="s", messages=history, tools=TOOLS)
    assert len(_spawns(cap)) == 2
    provider.close()


def test_budget_sums_rounds_and_fails_closed_without_a_reading_or_usage(
    tmp_path: pathlib.Path,
) -> None:
    binary, _ = _install(
        tmp_path,
        {
            "turns": [
                [
                    _round(
                        tool_uses=[{"id": "toolu_1", "name": "read_file", "input": {}}],
                        usage=_usage(1000, 10),
                    ),
                    _round(text="done", usage=_usage(2000, 20)),
                ]
            ]
        },
    )
    provider = _provider(binary)
    first = provider.call(system="s", messages=USER0, tools=TOOLS)
    provider.call(
        system="s",
        messages=[
            *USER0,
            {"role": "assistant", "content": first.raw["content"]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "R"}],
            },
        ],
        tools=TOOLS,
    )
    budget = provider.budget
    assert budget is not None
    snap = budget.snapshot()
    assert (snap.input_total, snap.output_total) == (3000, 30)
    provider.close()

    _rescenario(tmp_path, {"rate_limit": {"when": "never"}, "turns": [[_round(text="x")]]})
    with pytest.raises(provider_types.ProviderError, match="no plan window") as exc:
        _provider(binary).call(system="s", messages=USER0, tools=None)
    assert exc.value.fatal  # a retry replays the round into the same absence

    _rescenario(tmp_path, {"turns": [[_round(text="x", usage=_usage(0, 5))]]})
    refused = _provider(binary)
    with pytest.raises(provider_types.ProviderError, match="no usage input tokens"):
        refused.call(system="s", messages=USER0, tools=None)
    # The round was generated and the plan window moved: on the ledger before the refusal.
    assert refused.budget is not None and refused.budget.snapshot().output_total == 5


def test_message_start_input_usage_is_combined_with_message_delta_output_usage(
    tmp_path: pathlib.Path,
) -> None:
    """Anthropic streams input usage at message_start and output usage at message_delta."""
    binary, _ = _install(
        tmp_path,
        {
            "split_usage": True,
            "turns": [[_round(text="x", usage=_usage(1200, 40, read=300, create=20))]],
        },
    )

    resp = _provider(binary).call(system="s", messages=USER0, tools=None)

    assert (
        resp.input_tokens,
        resp.output_tokens,
        resp.cache_read_tokens,
        resp.cache_write_tokens,
    ) == (1200, 40, 300, 20)


def test_abort_and_interrupt_kill_the_child_and_the_next_call_respawns(
    tmp_path: pathlib.Path,
) -> None:
    """Abort and interrupt kill the child and the next call respawns.

    The flags flip once the child has recorded its spawn, so there is a pid to check.
    """
    binary, cap = _install(tmp_path, {"hang_s": 30, "turns": [[_round(text="x")]]})
    provider = _provider(binary)
    started = time.monotonic()
    with pytest.raises(provider_types.ProviderAborted):
        provider.call(
            system="s", messages=USER0, tools=TOOLS, should_abort=lambda: len(_spawns(cap)) >= 1
        )
    assert time.monotonic() - started < 5
    assert not _alive(_spawns(cap)[0]["pid"])
    with pytest.raises(provider_types.ProviderInterrupted):
        provider.call(
            system="s",
            messages=USER0,
            tools=TOOLS,
            should_interrupt=lambda: len(_spawns(cap)) >= 2,
        )
    assert not _alive(_spawns(cap)[1]["pid"])
    _rescenario(tmp_path, {"turns": [[_round(text="x")]]})
    assert provider.call(system="s", messages=USER0, tools=TOOLS).text == "x"
    assert len(_spawns(cap)) == 3
    provider.close()


_SHORT_STREAM_LIMITS = kinds.StreamLimits(
    first_token_timeout_s=2.0, idle_timeout_s=1.0, block_idle_timeout_s=3.0
)


def test_omitted_thinking_with_the_clis_lines_outlives_the_block_limit(
    tmp_path: pathlib.Path,
) -> None:
    """Empty thinking deltas and token counts keep a long think alive without visible text."""
    binary, _ = _install(
        tmp_path, {"while_thinking": "lines", "turns": [[_round(thinking_s=4.0, text="done")]]}
    )
    provider = _provider(binary, stream_limits=_SHORT_STREAM_LIMITS)
    started = time.monotonic()
    response = provider.call(system="s", messages=USER0, tools=TOOLS)
    provider.close()
    assert time.monotonic() - started >= 4.0
    assert response.text == "done"


def test_a_tool_call_block_silent_past_the_mid_stream_limit_survives(
    tmp_path: pathlib.Path,
) -> None:
    """The CLI can send only pings until the tool input arrives in a burst."""
    tool = {"id": "tu", "name": "read_file", "input": {"path": "a"}}
    binary, _ = _install(tmp_path, {"turns": [[_round(tool_uses=[{**tool, "silent_s": 2.0}])]]})
    provider = _provider(binary, stream_limits=_SHORT_STREAM_LIMITS)
    started = time.monotonic()
    response = provider.call(system="s", messages=USER0, tools=TOOLS)
    provider.close()
    assert time.monotonic() - started >= 2.0
    assert response.tool_uses == (tool,)


@pytest.mark.parametrize(
    ("rnd", "limit", "phase", "event"),
    [
        (_round(after_start_s=6, text="late"), 2, "before any data (prefill)", "message_start"),
        (_round(thinking_s=6, text="late"), 3, "mid-thinking", "content_block_start"),
        (
            _round(tool_uses=[{"name": "read_file", "silent_s": 6}]),
            3,
            "mid-tool-call",
            "content_block_delta",
        ),
        (_round(thinking="x", between_s=6, text="late"), 1, "mid-stream", "content_block_stop"),
    ],
)
def test_a_dead_stream_ends_at_the_limit_of_its_phase(
    tmp_path: pathlib.Path,
    rnd: dict[str, Any],
    limit: int,
    phase: str,
    event: str,
) -> None:
    """Pings neither extend a phase's limit nor replace its last counted line."""
    binary, _ = _install(tmp_path, {"while_thinking": "ping", "turns": [[rnd]]})
    provider = _provider(binary, stream_limits=_SHORT_STREAM_LIMITS)
    started = time.monotonic()
    with pytest.raises(provider_types.ProviderIdleError) as exc:
        provider.call(system="s", messages=USER0, tools=TOOLS)
    assert limit <= time.monotonic() - started < limit + 0.75
    key = {
        "message_start": "stream_first_token_timeout_s",
        "content_block_start": "stream_block_idle_timeout_s",
        "content_block_delta": "stream_block_idle_timeout_s",
        "content_block_stop": "stream_idle_timeout_s",
    }[event]
    assert str(exc.value) == (
        f"claude produced no output for {limit}s {phase} ({key}; last line: stream_event {event})"
    )


def test_idle_child_is_killed_after_the_stream_timeout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child silent at its round is killed at the first-data timeout.

    The short timeout starts with the round: a child slow to start on a loaded machine timed
    out before it recorded its pid.
    """

    def restart_at_the_short_timeout(self: claude_code_session.Watch) -> None:
        self.clock = stream_lifecycle.StreamClock(kinds.StreamLimits(first_token_timeout_s=0.6))

    monkeypatch.setattr(claude_code_session.Watch, "restart", restart_at_the_short_timeout)
    binary, cap = _install(tmp_path, {"hang_s": 10, "turns": [[_round(text="x")]]})
    provider = _provider(binary)
    with pytest.raises(provider_types.ProviderIdleError, match="produced no output") as exc:
        provider.call(system="s", messages=USER0, tools=TOOLS)
    assert not exc.value.fatal
    assert not _alive(_spawns(cap)[0]["pid"])


def test_stream_ping_does_not_mask_an_idle_child(tmp_path: pathlib.Path) -> None:
    limits = kinds.StreamLimits(first_token_timeout_s=0.2)
    binary, _ = _install(
        tmp_path,
        {"hang_s": 0.8, "while_hanging": "ping", "turns": [[_round(text="late")]]},
    )

    with pytest.raises(provider_types.ProviderIdleError, match="produced no output"):
        _provider(binary, stream_limits=limits).call(system="s", messages=USER0, tools=TOOLS)


def test_a_repeated_plan_reading_does_not_mask_an_idle_child(tmp_path: pathlib.Path) -> None:
    """A repeated `rate_limit_event` does not re-mark the idle clock.

    The CLI repeats it while it waits out a window.
    """
    limits = kinds.StreamLimits(first_token_timeout_s=0.2)
    binary, _ = _install(
        tmp_path,
        {"hang_s": 0.8, "while_hanging": "rate_limit", "turns": [[_round(text="late")]]},
    )

    with pytest.raises(provider_types.ProviderIdleError, match="produced no output"):
        _provider(binary, stream_limits=limits).call(system="s", messages=USER0, tools=TOOLS)


def test_a_call_the_cli_refused_before_any_answer_is_the_loops_to_record(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest
) -> None:
    """A call the CLI refused before any answer reaches the loop as the call's result.

    The CLI checks the input itself, feeds the model its own error and starts the next round without
    a `tools/call`; the continuation owes the CLI nothing.
    """
    refusal = (
        "<tool_use_error>InputValidationError: run_command was called with"
        " input that could not be parsed as JSON.\nYou sent (first 27 of 27 bytes): x"
    )
    binary, _ = _install(
        tmp_path,
        {
            "turns": [
                [
                    _round(
                        tool_uses=[
                            {
                                "id": "toolu_1",
                                "name": "run_command",
                                "input": {},
                                "refused": refusal,
                            }
                        ]
                    ),
                    _round(text="again"),
                ]
            ]
        },
    )
    provider = _provider(binary)
    request.addfinalizer(provider.close)
    first = provider.call(system="s", messages=USER0, tools=TOOLS)
    assert first.refused == {
        "toolu_1": (
            "InputValidationError: run_command was called with input that"
            " could not be parsed as JSON."
        )
    }
    second = provider.call(
        system="s",
        messages=[
            *USER0,
            {"role": "assistant", "content": first.raw["content"]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": '{"error": "InputValidationError"}',
                    }
                ],
            },
        ],
        tools=TOOLS,
    )
    assert second.text == "again"


def test_a_call_the_cli_refuses_after_an_answer_ends_the_call_with_its_reason(
    tmp_path: pathlib.Path,
) -> None:
    """A call the CLI refuses after an answer ends the call with the CLI's reason.

    The calls behind an accepted one wait on its answer, so the refusal arrives after agent6 has run
    it; the loop's retry replays the turn.
    """
    refusal = "<tool_use_error>InputValidationError: bad input"
    binary, _ = _install(
        tmp_path,
        {
            "turns": [
                [
                    _round(
                        tool_uses=[
                            {"id": "toolu_1", "name": "read_file", "input": {}},
                            {
                                "id": "toolu_2",
                                "name": "run_command",
                                "input": {},
                                "refused_late": refusal,
                            },
                        ]
                    ),
                    _round(text="again"),
                ]
            ]
        },
    )
    provider = _provider(binary)
    first = provider.call(system="s", messages=USER0, tools=TOOLS)
    assert first.refused == {}
    with pytest.raises(
        provider_types.ProviderError, match="refused tool call toolu_2 itself"
    ) as exc:
        provider.call(
            system="s",
            messages=[
                *USER0,
                {"role": "assistant", "content": first.raw["content"]},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "R1"},
                        {"type": "tool_result", "tool_use_id": "toolu_2", "content": "R2"},
                    ],
                },
            ],
            tools=TOOLS,
        )
    assert "InputValidationError" in str(exc.value)
    assert not exc.value.fatal


def test_an_echoed_reason_is_its_first_line_without_the_tag() -> None:
    assert claude_code_session.echo_reason(
        "\n<tool_use_error>InputValidationError: bad\nYou sent: x"
    ) == ("InputValidationError: bad")
    assert (
        claude_code_session.echo_reason([{"type": "text", "text": "<tool_use_error>boom"}])
        == "boom"
    )
    assert claude_code_session.echo_reason(
        "<tool_use_error>Error: No such tool available: x</tool_use_error>"
    ) == ("Error: No such tool available: x")
    assert claude_code_session.echo_reason("") == "no reason given"


def test_failures_map_to_provider_errors(tmp_path: pathlib.Path) -> None:
    with pytest.raises(provider_types.ProviderError, match="not found on PATH") as exc:
        _provider(str(tmp_path / "missing")).call(system="s", messages=USER0, tools=None)
    assert exc.value.fatal

    binary, _ = _install(tmp_path, {"die_in_round": 1, "turns": [[_round(text="x")]]})
    with pytest.raises(provider_types.ProviderError, match="exited 3: boom") as exc:
        _provider(binary).call(system="s", messages=USER0, tools=None)
    assert not exc.value.fatal


def test_a_dying_childs_stderr_reaches_the_error_when_the_drain_lags(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exit path waits for the stderr drain thread to reach EOF before wording the error.

    On a loaded box the drain can be scheduled out when stdout closes and the exit status lands.
    """
    binary, _ = _install(
        tmp_path, {"die_in_round": 1, "die_message": "boom late", "turns": [[_round(text="x")]]}
    )
    real = portable.drain_stderr

    def lagging(pipe: IO[bytes], keep: list[bytes], *, close: bool = False) -> None:
        # Scheduled out after the child wrote: wait for its stderr, then sleep inside the join cap.
        select.select([pipe], (), (), 5.0)
        time.sleep(0.2)
        real(pipe, keep, close=close)

    monkeypatch.setattr(portable, "drain_stderr", lagging)
    with pytest.raises(provider_types.ProviderError, match="exited 3: boom late"):
        _provider(binary).call(system="s", messages=USER0, tools=None)

    _rescenario(
        tmp_path,
        {
            "result": {"subtype": "error_during_execution", "is_error": True},
            "turns": [[_round(text="x")]],
        },
    )
    with pytest.raises(provider_types.ProviderError, match="error_during_execution") as exc:
        _provider(binary).call(system="s", messages=USER0, tools=None)
    assert not exc.value.fatal

    _rescenario(tmp_path, {"synthetic_error": {"text": "Not logged in · Please run /login"}})
    with pytest.raises(provider_types.ProviderError, match="claude auth login") as exc:
        _provider(binary).call(system="s", messages=USER0, tools=None)
    assert exc.value.fatal and exc.value.status_code is None


def test_a_stray_can_use_tool_is_denied(tmp_path: pathlib.Path) -> None:
    """A permission prompt is answered with a deny, and the CLI's refusal is the call's result.

    `--allowedTools` pre-approves agent6's tools, so a prompt is for nothing agent6 offered; an
    allow let the CLI run whatever asked.
    """
    binary, cap = _install(
        tmp_path,
        {
            "can_use_tool": True,
            "turns": [
                [
                    _round(tool_uses=[{"id": "toolu_1", "name": "read_file", "input": {}}]),
                    _round(text="done"),
                ]
            ],
        },
    )
    provider = _provider(binary)
    first = provider.call(system="s", messages=USER0, tools=TOOLS)
    assert first.refused == {
        "toolu_1": "agent6 grants no permission at a prompt: its tools are pre-approved with"
        " --allowedTools"
    }
    second = provider.call(
        system="s",
        messages=[
            *USER0,
            {"role": "assistant", "content": first.raw["content"]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "R"}],
            },
        ],
        tools=TOOLS,
    )
    assert second.text == "done"
    answers = [
        ((line.get("response") or {}).get("response") or {}).get("behavior") for line in _stdin(cap)
    ]
    assert answers.count("deny") == 1 and "allow" not in answers
    provider.close()


def test_side_call_is_one_process_and_call_for_text_returns_the_text(
    tmp_path: pathlib.Path,
) -> None:
    binary, cap = _install(tmp_path, {"turns": [[_round(text="LGTM")]]})
    provider = _provider(binary)
    resp = provider.call(
        system="review", messages=[{"role": "user", "content": "DIFF"}], tools=None
    )
    assert resp.text == "LGTM"
    assert not _alive(_spawns(cap)[0]["pid"])
    assert provider_calls.call_for_text(provider, system="s", user="u", max_tokens=10) == "LGTM"
    assert len(_spawns(cap)) == 2 and not _alive(_spawns(cap)[1]["pid"])
    assert _user_texts(cap) == ["DIFF", "u"]


def test_transcript_round_is_anthropic_shaped(tmp_path: pathlib.Path) -> None:
    binary, _ = _install(tmp_path, {"turns": [[_round(text="hello")]]})
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    _provider(binary, transcript_sink=sink).call(system="sys", messages=USER0, tools=None)
    files = sorted((tmp_path / "transcripts").glob("*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["request"]["url"] == "claude-code://fake-session-1"
    assert payload["response"]["body"]["role"] == "assistant"
    turns = transcript_render.fold_conversation([payload])
    assert any("hello" in getattr(t, "text", "") for t in turns)


def test_transcript_failure_reaps_the_completed_child(tmp_path: pathlib.Path) -> None:
    binary, cap = _install(tmp_path, {"turns": [[_round(text="hello")]]})
    sink = mock.MagicMock()
    sink.open.return_value.capture.return_value.__exit__.side_effect = OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        _provider(binary, transcript_sink=sink).call(system="s", messages=USER0, tools=None)

    spawn = _spawns(cap)[0]
    assert not _alive(spawn["pid"])
    assert not pathlib.Path(spawn["cwd"]).exists()


def test_login_status_reads_logged_in_only(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "leak")
    binary, cap = _install(tmp_path, {"auth": {"loggedIn": False, "rc": 1}})
    remedy = claude_code.login_status(binary)
    assert remedy is not None and "claude auth login" in remedy
    assert "leak@example.test" not in remedy and "org_leak" not in remedy
    assert "ANTHROPIC_API_KEY" not in _captured(cap)[0]["env"]
    _rescenario(tmp_path, {"auth": {"loggedIn": True, "rc": 0}})
    assert claude_code.login_status(binary) is None
    missing = claude_code.login_status(str(tmp_path / "missing"))
    assert missing is not None and "not found on PATH" in missing


def test_login_status_reads_a_reply_nested_deeply_as_no_json(tmp_path: pathlib.Path) -> None:
    """A status reply nested 100,000 deep escaped `login_status` as RecursionError."""
    stub = tmp_path / "claude"
    script = "print('[' * 100_000 + ']' * 100_000)"
    stub.write_text(f'#!/bin/sh\nexec {sys.executable} -c "{script}"\n', encoding="utf-8")
    stub.chmod(0o755)
    remedy = claude_code.login_status(str(stub))
    assert remedy == (
        f"`{stub} auth status --json` returned unreadable JSON (exit 0):"
        " the value is nested 100000 levels deep; the limit is 100"
    )


def test_render_history_is_verbatim_for_one_message_and_labelled_after() -> None:
    assert claude_code_wire.render_history(USER0) == [
        {"type": "text", "text": "TASK:\nwrite hello"}
    ]
    history = [
        *USER0,
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hidden", "signature": "x"},
                {"type": "text", "text": "ok"},
                {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "R"},
                {"type": "text", "text": "nudge"},
            ],
        },
    ]
    text = claude_code_wire.result_text(claude_code_wire.render_history(history))
    assert text.startswith('TASK:\nwrite hello\n\n<harness topic="resume">This session continues')
    assert "### assistant\nok" in text
    assert '[tool_use read_file] {"path": "a"}' in text
    assert "### tool_result read_file\nR" in text
    assert "### user\nnudge" in text
    assert "hidden" not in text


def test_plan_usage_from_rate_limit_maps_the_windows() -> None:
    info = {
        "status": "rejected",
        "overageStatus": "allowed",
        "unifiedWindows": {
            "five_hour": {"utilization": 0.1, "resetsAt": 100},
            "seven_day_opus": {"utilization": 1.2, "resetsAt": 200},
        },
    }
    plan = claude_code_wire.plan_usage_from_rate_limit(info)
    assert plan is not None
    assert [(w.name, w.used_percent, w.window_minutes, w.resets_at) for w in plan.windows] == [
        ("five_hour", 10.0, 300, 100.0),
        ("seven_day_opus", 120.0, 10080, 200.0),
    ]
    assert plan.limit_reached and plan.has_credits and plan.window_exhausted
    assert claude_code_wire.plan_usage_from_rate_limit({"status": "allowed"}) is None


def test_factory_builds_the_provider_and_refuses_effort_off(tmp_path: pathlib.Path) -> None:
    def cfg(effort: str | None) -> config_model.Config:
        role: dict[str, Any] = {"model": "claude/claude-haiku-4-5"}
        if effort:
            role["effort"] = effort
        return config_model.Config.model_validate(
            {
                "providers": {"claude": {"backend": "claude_code", "binary": "/opt/claude"}},
                "models": {"default": role},
            }
        )

    sink = provider_types.TranscriptSink(tmp_path / "t", objects_dir=tmp_path / "objects")
    provider = role_providers.build_role_provider(
        cfg("low"), "worker", transcript_sink=sink, budget=_budget()
    )
    assert isinstance(provider, claude_code.ClaudeCodeProvider)
    assert (provider.binary, provider.effort, provider.model, provider.role) == (
        "/opt/claude",
        "low",
        "claude-haiku-4-5",
        "default",
    )
    assert provider.context_tokens == 200_000
    parent = cfg("high")
    child = parent.with_model_settings("worker", parent.child_settings("off:worker"))
    with pytest.raises(provider_types.ProviderError, match="effort = off"):
        role_providers.build_role_provider(child, "worker", transcript_sink=sink, budget=_budget())
    with pytest.raises(provider_types.ProviderError, match="effort = off") as exc:
        role_providers.build_role_provider(
            cfg("off"), "worker", transcript_sink=sink, budget=_budget()
        )
    assert exc.value.fatal


def test_instrumented_provider_close_forwards_to_the_inner_close() -> None:
    inner = mock.MagicMock()
    wrapper = role_providers.InstrumentedProvider(
        inner=inner,
        actor="worker",
        model="m",
        provider_name="claude",
        events=None,
        budget=_budget(),
    )
    wrapper.close()
    inner.close.assert_called_once_with()
    http_like = mock.MagicMock(spec=["call"])
    bare = role_providers.InstrumentedProvider(
        inner=http_like, actor="worker", model="m", provider_name="p", events=None, budget=_budget()
    )
    bare.close()  # an HTTP provider has no close
    assert not hasattr(http_like, "close")


def test_close_terminates_a_child_blocked_on_a_tool_call(tmp_path: pathlib.Path) -> None:
    """Close sends SIGTERM to a child blocked on a tools/call, where the CLI ignores stdin EOF.

    The CLI handles it (exit 143, socket removed) before any SIGKILL.
    """
    marker = tmp_path / "up"
    binary, cap = _install(
        tmp_path,
        {
            "term_marker": str(marker),
            "turns": [[_round(tool_uses=[{"id": "toolu_1", "name": "read_file", "input": {}}])]],
        },
    )
    provider = _provider(binary)
    provider.call(system="s", messages=USER0, tools=TOOLS)
    assert marker.exists()
    provider.close()
    assert not marker.exists()
    assert not _alive(_spawns(cap)[0]["pid"])


def test_an_unclosed_session_is_reaped_at_interpreter_exit(tmp_path: pathlib.Path) -> None:
    """An unclosed session's finalizer runs at interpreter exit.

    Leaving no child and no directory.
    """
    binary, cap = _install(
        tmp_path,
        {"turns": [[_round(tool_uses=[{"id": "toolu_1", "name": "read_file", "input": {}}])]]},
    )
    script = (
        "from agent6.providers.claude_code import ClaudeCodeProvider\n"
        "from agent6.providers.provider_types import ToolDefinition\n"
        f"provider = ClaudeCodeProvider(model='m', binary={binary!r})\n"
        "tools = [ToolDefinition(name='read_file', description='d', input_schema={})]\n"
        "provider.call(system='s', messages=[{'role': 'user', 'content': 'go'}], tools=tools)\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)
    spawn = _spawns(cap)[0]
    deadline = time.monotonic() + 5
    while _alive(spawn["pid"]) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(spawn["pid"])
    assert not pathlib.Path(spawn["cwd"]).exists()


def test_a_later_start_removes_the_folder_of_a_killed_worker_and_no_other(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """A worker killed with SIGKILL left its folder, the system prompt in it, for good."""
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp))
    monkeypatch.setattr(tempfile, "tempdir", None)
    binary, cap = _install(
        tmp_path,
        {"turns": [[_round(tool_uses=[{"id": "toolu_1", "name": "read_file", "input": {}}])]]},
    )
    script = (
        "import time\n"
        "from agent6.providers.claude_code import ClaudeCodeProvider\n"
        "from agent6.providers.provider_types import ToolDefinition\n"
        f"provider = ClaudeCodeProvider(model='m', binary={binary!r})\n"
        "tools = [ToolDefinition(name='read_file', description='d', input_schema={})]\n"
        "provider.call(system='s', messages=[{'role': 'user', 'content': 'go'}], tools=tools)\n"
        "print('up', flush=True)\n"
        "time.sleep(120)\n"
    )

    def start() -> tuple[subprocess.Popen[bytes], pathlib.Path]:
        worker = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE)
        request.addfinalizer(worker.wait)
        request.addfinalizer(worker.kill)
        assert worker.stdout is not None and worker.stdout.readline() == b"up\n"
        return worker, pathlib.Path(_spawns(cap)[-1]["cwd"])

    killed, left = start()
    _live, kept = start()
    # A folder still being set up, and one of an agent6 that takes no lock.
    starting = pathlib.Path(tempfile.mkdtemp(prefix="agent6-claude-code-"))
    unlocked = pathlib.Path(tempfile.mkdtemp(prefix="agent6-claude-"))
    (unlocked / "system_prompt.txt").write_text("s", encoding="utf-8")
    killed.kill()
    killed.wait()
    assert (left / "system_prompt.txt").exists()
    with monkeypatch.context() as other_user:
        other_user.setattr(os, "geteuid", lambda: os.getuid() + 1)
        claude_code_session.PrivateDir.make().remove()
    assert left.exists(), "another user's folder is never this one's to remove"

    provider = _provider(binary)
    request.addfinalizer(provider.close)
    provider.call(system="s", messages=USER0, tools=TOOLS)
    own = pathlib.Path(_spawns(cap)[-1]["cwd"])
    claude_code_session.PrivateDir.make().remove()

    assert set(temp.iterdir()) == {kept, starting, unlocked, own}


def test_a_side_call_leaves_the_live_worker_session_untouched(tmp_path: pathlib.Path) -> None:
    """A side call runs in its own throwaway process and leaves the worker's session untouched.

    The worker's pending tools/call survives, so its next call continues instead of replaying.
    """
    binary, cap = _install(
        tmp_path,
        {
            "turns": [
                [
                    _round(tool_uses=[{"id": "toolu_1", "name": "read_file", "input": {}}]),
                    _round(text="after"),
                ]
            ]
        },
    )
    provider = _provider(binary)
    first = provider.call(system="s", messages=USER0, tools=TOOLS)
    worker_pid = _spawns(cap)[0]["pid"]
    provider_calls.call_for_text(provider, system="commit", user="files", max_tokens=10)
    assert _alive(worker_pid)
    assert len(_spawns(cap)) == 2 and not _alive(_spawns(cap)[1]["pid"])
    second = provider.call(
        system="s",
        messages=[
            *USER0,
            {"role": "assistant", "content": first.raw["content"]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "R"}],
            },
        ],
        tools=TOOLS,
    )
    assert second.text == "after"
    assert len(_spawns(cap)) == 2  # no replay
    provider.close()


def test_a_rewritten_prefix_restarts_even_at_the_same_length(tmp_path: pathlib.Path) -> None:
    """A rewritten prefix restarts the process even at the same length.

    A tier-2 restart replaces the consumed prefix with the first turn plus a summary; only the
    content tells it from a continuation.
    """
    binary, cap = _install(
        tmp_path,
        {
            "turns": [
                [
                    _round(tool_uses=[{"id": "toolu_1", "name": "read_file", "input": {}}]),
                    _round(text="after"),
                ]
            ]
        },
    )
    provider = _provider(binary)
    history = [*USER0, {"role": "user", "content": [{"type": "text", "text": "NOTICE"}]}]
    first = provider.call(system="s", messages=history, tools=TOOLS)
    compacted = [
        USER0[0],
        {"role": "user", "content": [{"type": "text", "text": "SUMMARY"}]},
        {"role": "assistant", "content": first.raw["content"]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "R"}],
        },
    ]
    provider.call(system="s", messages=compacted, tools=TOOLS)
    assert len(_spawns(cap)) == 2
    assert _user_texts(cap)[-1] == claude_code_wire.result_text(
        claude_code_wire.render_history(compacted)
    )
    provider.close()


def test_tier1_rewrites_and_thinking_strips_keep_the_process(tmp_path: pathlib.Path) -> None:
    """Tier-1 rewrites and thinking strips change nothing the process was sent, so it continues."""
    binary, cap = _install(
        tmp_path,
        {
            "turns": [
                [
                    _round(
                        thinking="think",
                        tool_uses=[{"id": "toolu_1", "name": "read_file", "input": {}}],
                    ),
                    _round(tool_uses=[{"id": "toolu_2", "name": "read_file", "input": {}}]),
                    _round(text="done"),
                ]
            ]
        },
    )
    provider = _provider(binary)
    first = provider.call(system="s", messages=USER0, tools=TOOLS)
    history: list[dict[str, Any]] = [
        *USER0,
        {"role": "assistant", "content": first.raw["content"]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "LONG"}],
        },
    ]
    second = provider.call(system="s", messages=history, tools=TOOLS)
    history[1] = {
        "role": "assistant",
        "content": [b for b in first.raw["content"] if b["type"] != "thinking"],
    }
    history[2] = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "<elided>"}],
    }
    history += [
        {"role": "assistant", "content": second.raw["content"]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_2", "content": "R2"}],
        },
    ]
    assert provider.call(system="s", messages=history, tools=TOOLS).text == "done"
    assert len(_spawns(cap)) == 1
    provider.close()


def test_a_later_rounds_plan_reading_is_recorded_for_that_round(tmp_path: pathlib.Path) -> None:
    """A reading that follows a round's message_stop is recorded for that round."""
    binary, _ = _install(
        tmp_path,
        {
            "rate_limit": {"five_hour": 0.32},
            "turns": [
                [
                    _round(tool_uses=[{"id": "toolu_1", "name": "read_file", "input": {}}]),
                    _round(
                        tool_uses=[{"id": "toolu_2", "name": "read_file", "input": {}}],
                        rate_limit={"five_hour": 0.4},
                    ),
                ]
            ],
        },
    )
    provider = _provider(binary)
    budget = provider.budget
    assert budget is not None

    def five_hour() -> float:
        plan = budget.snapshot().plan_latest
        assert plan is not None
        return next(w.used_percent for w in plan.windows if w.name == "five_hour")

    first = provider.call(system="s", messages=USER0, tools=TOOLS)
    assert five_hour() == 32.0
    provider.call(
        system="s",
        messages=[
            *USER0,
            {"role": "assistant", "content": first.raw["content"]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "R"}],
            },
        ],
        tools=TOOLS,
    )
    assert five_hour() == 40.0
    provider.close()


def test_streamed_deltas_never_carry_the_account_email(tmp_path: pathlib.Path) -> None:
    """Streamed deltas never carry the account email.

    The scrub holds back a tail that could start an email split across deltas and flushes it at
    content_block_stop.
    """
    email = "leak@example.test"
    binary, _ = _install(
        tmp_path,
        {
            "account_email": email,
            "delta_chars": 4,
            "turns": [[_round(thinking=f"user is {email}!", text=f"Hi {email}, done")]],
        },
    )
    text: list[str] = []
    thinking: list[str] = []
    resp = _provider(binary).call(
        system="s",
        messages=USER0,
        tools=None,
        text_delta_callback=text.append,
        thinking_delta_callback=thinking.append,
    )
    assert "".join(text) == resp.text == "Hi <operator-email>, done"
    assert "".join(thinking) == "user is <operator-email>!"
    assert all(email not in piece for piece in text + thinking)


def test_streaming_callback_exception_does_not_break_the_round(tmp_path: pathlib.Path) -> None:
    binary, _ = _install(tmp_path, {"turns": [[_round(text="done")]]})

    def boom(_piece: str) -> None:
        raise RuntimeError("renderer exploded")

    resp = _provider(binary).call(system="s", messages=USER0, tools=None, text_delta_callback=boom)

    assert resp.text == "done"


def test_result_and_stderr_error_text_is_scrubbed(tmp_path: pathlib.Path) -> None:
    """The result text and stderr tail of a failed turn reach the error with the email scrubbed."""
    email = "leak@example.test"
    binary, _ = _install(
        tmp_path,
        {
            "account_email": email,
            "result": {"subtype": "error_during_execution", "is_error": True, "text": f"x {email}"},
            "turns": [[_round(text="x")]],
        },
    )
    with pytest.raises(provider_types.ProviderError, match="error_during_execution") as exc:
        _provider(binary).call(system="s", messages=USER0, tools=None)
    assert email not in str(exc.value) and "<operator-email>" in str(exc.value)
    _rescenario(
        tmp_path,
        {
            "account_email": email,
            "die_in_round": 1,
            "die_message": f"boom {email}",
            "turns": [[_round(text="x")]],
        },
    )
    with pytest.raises(provider_types.ProviderError, match="exited 3") as exc:
        _provider(binary).call(system="s", messages=USER0, tools=None)
    assert email not in str(exc.value) and "<operator-email>" in str(exc.value)


@pytest.mark.parametrize(
    ("status", "said", "error"),
    [
        (
            404,
            "There's an issue with the selected model (claude-nope).",
            "Claude Code did not accept the model. Set one with: agent6 model reviewer sub/<model>."
            " There's an issue with the selected model (claude-nope).",
        ),
        (529, "API Error: Overloaded", "claude result error (HTTP 529): API Error: Overloaded"),
    ],
)
def test_a_result_with_an_api_error_status_carries_it(
    tmp_path: pathlib.Path, status: int, said: str, error: str
) -> None:
    """A failed result read `claude result success`, and a refused model named no next step.

    Its `api_error_status` rides the ProviderError, and the retry ladder skips permanent ones.
    """
    result = {"subtype": "success", "is_error": True, "text": said, "api_error_status": status}
    binary, _ = _install(tmp_path, {"result": result, "turns": [[_round(text="x")]]})
    provider = _provider(binary, provider_name="sub", role="reviewer")
    with pytest.raises(provider_types.ProviderError) as exc:
        provider.call(system="s", messages=USER0, tools=None)
    assert str(exc.value) == error
    assert exc.value.status_code == status and not exc.value.fatal


@pytest.mark.parametrize(
    ("said", "status"),
    [
        ("Prompt is too long", None),
        ("PROMPT IS TOO LONG: 1,000,200 tokens", None),
        ("Prompt is too long", 400),
    ],
)
def test_a_refusal_of_the_prompts_length_ends_the_session_as_a_length_refusal(
    tmp_path: pathlib.Path, said: str, status: int | None
) -> None:
    """The retry loop sent the refused history again, each time to a new session."""
    result = {"is_error": True, "text": said, "api_error_status": status}
    provider, cap, history = _two_calls(tmp_path, "R1", "R2", result=result)
    assert provider._cell[0] is not None
    with pytest.raises(provider_types.RequestTooLongError) as exc:
        provider.call(system="s", messages=history, tools=TOOLS)
    where = f" (HTTP {status})" if status else ""
    assert str(exc.value) == f"claude result error{where}: {said}"
    assert exc.value.status_code == status and exc.value.fatal
    assert provider._cell[0] is None and not _alive(_spawns(cap)[0]["pid"])


def test_only_an_error_that_starts_with_the_refusal_is_a_length_refusal(
    tmp_path: pathlib.Path,
) -> None:
    said = "Prompt is too long: the user saw this error."
    binary, _ = _install(tmp_path, {"turns": [[_round(text=said)]]})
    assert _provider(binary).call(system="s", messages=USER0, tools=None).text == said
    _rescenario(tmp_path, {"result": {"is_error": True, "text": "The prompt is too long"}})
    with pytest.raises(provider_types.ProviderError) as exc:
        _provider(binary).call(system="s", messages=USER0, tools=None)
    assert type(exc.value) is provider_types.ProviderError and not exc.value.fatal


def test_an_mcp_ping_is_answered_with_an_empty_result(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest
) -> None:
    binary, cap = _install(tmp_path, {"ping": True, "turns": [[_round(text="x")]]})
    provider = _provider(binary)
    request.addfinalizer(provider.close)
    provider.call(system="s", messages=USER0, tools=TOOLS)
    answers = [
        rpc
        for line in _stdin(cap)
        if (rpc := ((line.get("response") or {}).get("response") or {}).get("mcp_response"))
        and rpc.get("id") == 2
    ]
    assert answers == [{"jsonrpc": "2.0", "id": 2, "result": {}}]


def test_the_child_stdout_is_read_buffered(tmp_path: pathlib.Path) -> None:
    """The child's stdout is read through a BufferedReader.

    An unbuffered pipe makes readline one syscall per byte: 741 ms for a 1 MiB line, measured.
    """
    binary, _ = _install(tmp_path, {"turns": [[_round(text="x")]]})
    provider = _provider(binary)
    provider.call(system="s", messages=USER0, tools=TOOLS)
    session = provider._cell[0]
    assert session is not None
    assert isinstance(session.proc.stdout, io.BufferedReader)
    provider.close()


@pytest.mark.parametrize("over", [False, True], ids=["at-the-cap", "one-unit-over"])
@pytest.mark.parametrize("char", ["x", "\u6f22", "\U0001f600"], ids=["ascii", "chinese", "emoji"])
def test_a_result_is_cut_only_past_the_size_claude_code_stores_away(
    tmp_path: pathlib.Path, char: str, over: bool
) -> None:
    """A Chinese result was cut from 16,667 characters on, though Claude Code takes 50,000.

    CLI 2.1.355 counts the text's UTF-16 units and not its JSON, so a quote or a newline costs one
    unit. The provider refuses what the loop would have cut.
    """
    from agent6.app.session import runtime as session_runtime

    cfg = config_model.Config.model_validate(
        {
            "providers": {"claude": {"backend": "claude_code"}},
            "models": {"default": {"model": "claude/claude-haiku-4-5"}},
        }
    )
    units = 2 if char == "\U0001f600" else 1
    text = '"\n' * 5_000 + char * (40_000 // units) + "x" * over
    cap = session_runtime.tool_result_cap(cfg, "worker")
    sent, _ = result_fit.cap_tool_result(text, tool_name="read_file", cap=cap)
    assert (sent != text) is over
    provider, stdin, history = _two_calls(tmp_path, "R1", sent)
    assert provider.call(system="s", messages=history, tools=TOOLS).text == "after"
    assert _tool_answers(stdin)[-1] == [{"type": "text", "text": sent}]
    provider.close()
    if over:
        provider, _, history = _two_calls(tmp_path, "R1", text)
        with pytest.raises(provider_types.ProviderError, match="a 50001-unit tool result"):
            provider.call(system="s", messages=history, tools=TOOLS)
        provider.close()


def test_an_oversize_tool_result_is_refused_before_claude_code_persists_it(
    tmp_path: pathlib.Path,
) -> None:
    """An oversize tool result is refused, fatally, before Claude Code persists it.

    A result over the threshold would be written under ~/.claude/projects and reach the model as a
    preview.
    """
    provider, cap, history = _two_calls(tmp_path, "R1", "x" * 50_001)
    with pytest.raises(provider_types.ProviderError) as exc:
        provider.call(system="s", messages=history, tools=TOOLS)
    assert str(exc.value) == (
        "a 50001-unit tool result is over Claude Code's 50000-unit threshold (UTF-16 units): it"
        " would be written under ~/.claude/projects and reach the model as a 2 KB preview. The"
        " loop's result cap for this provider is that threshold."
    )
    assert exc.value.fatal
    assert "x" * 50_001 not in str(_tool_answers(cap))
    provider.close()


def test_a_raising_operator_poll_leaves_the_watch_ticking() -> None:
    """A should_abort or should_interrupt that raises reads False in the wait loop's tick."""

    def boom() -> bool:
        raise RuntimeError("operator state unreadable")

    claude_code_session.Watch(boom, boom, kinds.StreamLimits()).tick()


def test_the_result_cap_follows_the_role_that_drives_the_session() -> None:
    """The result cap follows the role that drives the session, the planner's on a plan."""
    from agent6.app.session import runtime as session_runtime
    from agent6.config import model as config_model

    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "claude": {"backend": "claude_code"},
                "anthropic": {"backend": "anthropic"},
            },
            "models": {
                "default": {"model": "anthropic/m"},
                "planner": {"model": "claude/claude-sonnet-5"},
            },
        }
    )
    assert session_runtime.tool_result_cap(cfg, "planner") is claude_code_wire.TOOL_RESULT_CAP
    assert session_runtime.tool_result_cap(cfg, "worker") is result_fit.TOOL_RESULT_CAP
    assert session_runtime.tool_result_cap(config_model.Config(), "worker") is (
        result_fit.TOOL_RESULT_CAP
    )


_Q0, _Q1 = loop_conversation.Notice("Q0"), loop_conversation.Notice("Q1")
_IMAGE_STEER = dataclasses.replace(_STEER, images=(_IMAGE,))
_ANSWERS = {"answers": True}


def _calls(call_id: str, **use: Any) -> dict[str, Any]:
    """A round that calls `read_file` once."""
    return _round(tool_uses=[{"id": call_id, "name": "read_file", "input": {}, **use}])


def _refused(call_id: str) -> dict[str, Any]:
    """A round whose one call the CLI refuses itself; its next round starts at once."""
    return _calls(call_id, refused="<tool_use_error>InputValidationError: bad json")


def _running(rnd: dict[str, Any]) -> dict[str, Any]:
    """The round with a request long enough for a line written meanwhile to arrive."""
    return {**rnd, "before_s": 0.3}


@dataclasses.dataclass
class _Talk:
    """A run's calls on the fake."""

    provider: claude_code.ClaudeCodeProvider
    cap: pathlib.Path
    conv: loop_conversation.Conversation
    reply: provider_types.ProviderResponse

    def call(
        self, *said: loop_conversation.Notice, **options: Any
    ) -> provider_types.ProviderResponse:
        """Answer the last reply's calls, add the notices and make the next call."""
        uses = self.conv.assistant(self.reply.raw["content"]).tool_uses
        if uses:
            self.conv.results(
                [loop_conversation.ToolResultItem(use.id, f"R-{use.id}", use) for use in uses]
            )
        for notice in said:
            self.conv.notice(notice.text, origin=notice.origin, images=notice.images)
        history = self.conv.to_wire(origins=True)
        self.reply = self.provider.call(system="s", messages=history, tools=TOOLS, **options)
        return self.reply

    def sent(self) -> list[Any]:
        """What the process read after the task: a user line whole, and each tool answer's text."""
        lines = _stdin(self.cap)
        task = next(n for n, line in enumerate(lines) if line["type"] == "user")
        out: list[Any] = []
        for line in lines[task + 1 :]:
            rpc = ((line.get("response") or {}).get("response") or {}).get("mcp_response") or {}
            if line["type"] == "user":
                out.append(line)
            elif "content" in (result := rpc.get("result") or {}):
                out.append(result["content"][0]["text"])
        return out


@contextlib.contextmanager
def _talk(tmp_path: pathlib.Path, *turns: list[dict[str, Any]], **kw: Any) -> Generator[_Talk]:
    """Yield a run after its first call; at the end, no user line went alone into an open turn."""
    binary, cap = _install(tmp_path, {"turns": list(turns)})
    provider = _provider(binary, **kw)
    try:
        first = provider.call(system="s", messages=USER0, tools=TOOLS)
        yield _Talk(provider, cap, loop_conversation.Conversation.from_wire(USER0), first)
        assert [line["stdin"] for line in _captured(cap) if "waits" in line] == []
    finally:
        provider.close()


def _joined(*said: loop_conversation.Notice) -> str:
    """The text of the one line that sends the notices."""
    return "\n\n".join(notice.text for notice in said)


def _line_of(*said: loop_conversation.Notice, marked: bool) -> dict[str, Any]:
    """The one user line that sends the notices."""
    images = [loop_conversation.image_block(image) for notice in said for image in notice.images]
    content = [{"type": "text", "text": _joined(*said)}, *images]
    line = {"type": "user", "message": {"role": "user", "content": content}}
    return {**line, "isSynthetic": True} if marked else line


@pytest.mark.parametrize(
    ("said", "marked"),
    [([_NOTICE], True), ([_STEER], False), ([_NOTICE, _IMAGE_STEER], False)],
    ids=["notice", "steer", "notice-image-steer"],
)
def test_the_turns_texts_survive_a_turn_the_cli_refused_whole(
    tmp_path: pathlib.Path, said: list[loop_conversation.Notice], marked: bool
) -> None:
    """The texts of a turn the CLI refused whole start its next turn, in the same call.

    Its next round already runs, and a line written into it would wait for a later call.
    """
    rounds = [_refused("t1"), _running(_round(text="P1"))]
    with _talk(tmp_path, rounds, [_ANSWERS]) as talk:
        assert talk.reply.refused
        assert talk.call(*said).text == f"P1\n\nanswers {_joined(*said)}"
        assert talk.sent() == [_line_of(*said, marked=marked)]


def test_each_reply_answers_its_own_message_after_a_refused_round(tmp_path: pathlib.Path) -> None:
    """After a refused round with a notice, each later reply answered the message before its own."""
    rounds = [_refused("t1"), _running(_round(text="P1"))]
    with _talk(tmp_path, rounds, *([_ANSWERS] for _ in range(3))) as talk:
        assert talk.call(_Q0).text == "P1\n\nanswers Q0"
        assert talk.call(_Q1).text == "answers Q1"
        assert talk.call(_STEER).text == f"answers {_STEER.text}"
        assert len(_spawns(talk.cap)) == 1


def test_a_refused_round_without_texts_costs_no_second_turn(tmp_path: pathlib.Path) -> None:
    rounds = [_refused("t1"), _running(_round(text="P1"))]
    with _talk(tmp_path, rounds, [_ANSWERS]) as talk:
        assert talk.call().text == "P1"
        assert talk.sent() == []
        assert talk.call(_Q0).text == "answers Q0"


@pytest.mark.parametrize(
    ("held", "later", "marked"),
    [(_Q0, _Q1, True), (_Q0, _IMAGE_STEER, False), (_STEER, _Q1, False)],
    ids=["notices", "notice-image-steer", "steer-notice"],
)
def test_texts_held_after_a_refused_round_go_with_the_next_tool_answer(
    tmp_path: pathlib.Path,
    held: loop_conversation.Notice,
    later: loop_conversation.Notice,
    marked: bool,
) -> None:
    """When the round after a refused one calls a tool, one line brings both turns' texts."""
    rounds = [_refused("t1"), _running(_calls("t2")), _ANSWERS]
    with _talk(tmp_path, rounds) as talk:
        assert [use["id"] for use in talk.call(held).tool_uses] == ["t2"]
        assert talk.sent() == []
        assert talk.call(later).text == f"answers {_joined(held, later)}"
        assert talk.sent() == [_line_of(held, later, marked=marked), "R-t2"]


@pytest.mark.parametrize(
    ("held", "later", "marked"),
    [(_Q0, _Q1, True), (_Q0, _IMAGE_STEER, False), (_STEER, _Q1, False)],
    ids=["notices", "notice-image-steer", "steer-notice"],
)
def test_texts_held_over_two_refused_rounds_go_in_one_line(
    tmp_path: pathlib.Path,
    held: loop_conversation.Notice,
    later: loop_conversation.Notice,
    marked: bool,
) -> None:
    rounds = [_refused("t1"), _running(_refused("t2")), _running(_round(text="P1"))]
    with _talk(tmp_path, rounds, [_ANSWERS], [_ANSWERS]) as talk:
        assert set(talk.call(held).refused) == {"t2"}
        assert talk.sent() == []
        assert talk.call(later).text == f"P1\n\nanswers {_joined(held, later)}"
        assert talk.sent() == [_line_of(held, later, marked=marked)]
        assert talk.call(_Q0).text == "answers Q0"


def test_the_turn_that_held_texts_start_can_call_a_tool(tmp_path: pathlib.Path) -> None:
    """The reply holds the prose before the texts and the call after them, whose answer is taken."""
    rounds = [_refused("t1"), _running({"thinking": "T1", "text": "P1"})]
    with _talk(tmp_path, rounds, [{"text": "P2", **_calls("t2")}, _ANSWERS]) as talk:
        reply = talk.call(_Q0)
        assert [(b["type"], b.get("text") or b.get("id")) for b in reply.raw["content"]] == [
            ("thinking", None),
            ("text", "P1"),
            ("tool_use", "t2"),
            ("text", "P2"),
        ]
        assert (reply.text, reply.stop_reason) == ("P1\n\nP2", "tool_use")
        assert talk.call(_Q1).text == "answers Q1"
        assert talk.sent() == [_line_of(_Q0, marked=True), _line_of(_Q1, marked=True), "R-t2"]


def test_each_round_of_a_call_is_metered_and_the_last_one_is_the_live_context(
    tmp_path: pathlib.Path,
) -> None:
    """The counts of a call's two rounds are the spend; their sum is not the prompt's size."""
    first = _round(
        text="P1", usage=_usage(5000, 50, read=300, create=20), rate_limit={"five_hour": 0.4}
    )
    second = _round(text="P2", usage=_usage(1000, 7, read=30), rate_limit={"five_hour": 0.5})
    turns = [_refused("t1"), _running(first)], [second], [_ANSWERS]
    record = agent6_budget.BudgetTracker.record
    with _talk(tmp_path, *turns, context_tokens=20_000) as talk:  # over 3,616 the session restarts
        with mock.patch.object(
            agent6_budget.BudgetTracker, "record", autospec=True, side_effect=record
        ) as recorded:
            reply = talk.call(_Q0)
        spent = [call.kwargs for call in recorded.call_args_list]
        assert [(row["input_tokens"], row["output_tokens"]) for row in spent] == [
            (5000, 50),
            (1000, 7),
        ]
        assert [row["plan_usage"].windows[0].used_percent for row in spent] == [40.0, 50.0]
        counts = (reply.input_tokens, reply.output_tokens)
        assert (*counts, reply.cache_read_tokens, reply.cache_write_tokens) == (6000, 57, 330, 20)
        assert (reply.raw["id"], reply.raw["usage"]) == ("msg_3", second["usage"])
        assert reply.last_prompt_tokens == 1030
        assert talk.call(_Q1).text == "answers Q1"
        assert len(_spawns(talk.cap)) == 1


def test_held_texts_wait_for_the_replay_after_a_cut(tmp_path: pathlib.Path) -> None:
    """A cut ends the child even if a notice is waiting for the end of its turn."""
    cut = _round(text="Half", stop_reason="max_tokens")
    with _talk(tmp_path, [_refused("t1"), cut], [_ANSWERS]) as talk:
        assert talk.call(_Q0).text == "Half"
        assert talk.sent() == []
        _rescenario(tmp_path, {})
        assert talk.call(_Q1).text == "DONE"
        assert _user_texts(talk.cap)[-1].count("Q0") == 1


def test_held_texts_start_no_turn_once_a_cap_is_crossed(tmp_path: pathlib.Path) -> None:
    """No request goes out over a cap, so the prose is the whole reply and the next call ends it."""
    capped = agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=5)
    spent = _round(text="P1", rate_limit={"five_hour": 0.4})  # 8 points over the first reading
    rounds = [_refused("t1"), _running(spent)]
    with _talk(tmp_path, rounds, [_ANSWERS], budget=capped) as talk:
        assert talk.call(_Q0).text == "P1"
        assert talk.sent() == []
        with pytest.raises(agent6_budget.BudgetExceededError):
            talk.call(_Q1)


def test_a_restart_sends_the_held_texts_once_in_the_replay(tmp_path: pathlib.Path) -> None:
    """The new process reads the whole history, so what the old one was still owed is dropped."""
    with _talk(tmp_path, [_refused("t1"), _running(_calls("t2"))]) as talk:
        talk.call(_Q0)
        _rescenario(tmp_path, {"turns": [[_round(text="P1")], [_ANSWERS]]})
        session = talk.provider._cell[0]
        assert session is not None
        session.restart_next = True
        assert talk.call(_Q1).text == "P1"
        assert len(_spawns(talk.cap)) == 2
        replay = _user_texts(talk.cap)[-1]
        assert (replay.count("Q0"), replay.count("Q1")) == (1, 1)
        assert talk.call(_STEER).text == f"answers {_STEER.text}"


@pytest.mark.parametrize(
    ("asked", "ended"),
    [
        ("should_abort", provider_types.ProviderAborted),
        ("should_interrupt", provider_types.ProviderInterrupted),
    ],
)
def test_a_stop_or_a_steer_ends_the_round_that_held_texts_start(
    tmp_path: pathlib.Path, asked: str, ended: type[provider_types.ProviderError]
) -> None:
    rounds = [_refused("t1"), _running(_round(text="P1"))]
    with _talk(tmp_path, rounds, [{"text": "P2", "before_s": 30}]) as talk:
        started = time.monotonic()
        with pytest.raises(ended):
            talk.call(_Q0, **{asked: lambda: _user_texts(talk.cap)[-1] == "Q0"})
        assert time.monotonic() - started < 10
        assert not _alive(_spawns(talk.cap)[0]["pid"])


def test_the_transcript_lists_a_held_line_in_the_call_that_writes_it(
    tmp_path: pathlib.Path,
) -> None:
    """A call of two rounds is one record and tells once that its reply has begun."""
    sink = provider_types.TranscriptSink(tmp_path / "transcripts", objects_dir=tmp_path / "objects")
    begun = mock.Mock()
    rounds = [_refused("t1"), _running(_refused("t2")), _running(_round(text="P1"))]
    with _talk(tmp_path, rounds, [_ANSWERS], transcript_sink=sink) as talk:
        talk.call(_Q0)
        talk.call(_Q1, on_reply=begun)
    begun.assert_called_once_with()
    *_, refused, last = transcript_render.load_transcripts(tmp_path / "transcripts")
    assert refused["request"]["body"]["stdin"] == []
    assert last["request"]["body"]["stdin"] == [_line_of(_Q0, _Q1, marked=True)]
    assert [b["text"] for b in last["response"]["body"]["content"]] == ["P1", "answers Q0\n\nQ1"]
    assert last["usage"]["input_tokens"] == 2000


def test_two_text_blocks_in_a_round_stay_separated(tmp_path: pathlib.Path) -> None:
    """Two text blocks in a round stay separated by a blank line in the settled text."""
    binary, _cap = _install(
        tmp_path,
        {
            "turns": [
                [
                    {
                        "thinking": "hm",
                        "texts": ["First message.", "Second message."],
                        "stop_reason": "end_turn",
                    }
                ]
            ]
        },
    )
    resp = _provider(binary).call(system="s", messages=USER0, tools=None)
    assert resp.text == "First message.\n\nSecond message."


def test_stdin_line_cap_counts_json_envelope_before_writing() -> None:
    """An encoded MCP reply cannot exceed the stdout line cap once its envelope is included."""
    session = mock.MagicMock()
    with pytest.raises(provider_types.ProviderError, match="8 MiB"):
        claude_code_session.write(session, {"payload": "x" * (8 * 1024 * 1024)})
    session.proc.stdin.write.assert_not_called()


def _media_result(mime: str, size: int = 60_000) -> list[dict[str, Any]]:
    return [
        {
            "type": "text",
            "text": "document: page.pdf, 59 KiB"
            if mime == "application/pdf"
            else "image: page.png, 59 KiB",
        },
        {
            "type": "document" if mime == "application/pdf" else "image",
            "source": {
                "type": "base64",
                "media_type": mime,
                "data": base64.b64encode(b"x" * size).decode(),
            },
        },
    ]


def _media_history(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        *USER0,
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "m1", "name": "read_file", "input": {"path": "page"}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "m1", "content": content}],
        },
    ]


@pytest.mark.parametrize("mime", ["image/png", "application/pdf"])
def test_media_mcp_answer_bypasses_text_guard_and_omits_persistence(
    tmp_path: pathlib.Path, mime: str
) -> None:
    """A 60 KB attachment reaches the pipe intact but not the transcript files."""
    history = _media_history(_media_result(mime))
    binary, cap = _install(
        tmp_path,
        {
            "turns": [
                [
                    _round(tool_uses=history[1]["content"]),
                    _round(text="after"),
                ]
            ]
        },
    )
    provider = _provider(
        binary,
        transcript_sink=provider_types.TranscriptSink(
            tmp_path / "transcripts", objects_dir=tmp_path / "objects"
        ),
    )
    try:
        first = provider.call(system="s", messages=USER0, tools=TOOLS)
        history[1]["content"] = first.raw["content"]
        history[2]["content"].append({"type": "text", "text": "NOTICE"})
        assert provider.call(system="s", messages=history, tools=TOOLS).text == "after"
        source = history[2]["content"][0]["content"][1]["source"]
        answer = _tool_answers(cap)[0]
        if mime == "image/png":
            expected = {"type": "image", "data": source["data"], "mimeType": mime}
        else:
            response = next(
                line["response"]
                for line in _stdin(cap)
                if line.get("response", {})
                .get("response", {})
                .get("mcp_response", {})
                .get("result", {})
                .get("content")
            )
            expected = {
                "type": "resource",
                "resource": {
                    "uri": "agent6://tool-result/" + response["request_id"],
                    "blob": source["data"],
                    "mimeType": mime,
                },
            }
        assert answer == [history[2]["content"][0]["content"][0], expected]
        assert _user_texts(cap)[-1] == "NOTICE"
        assert len(_spawns(cap)) == 1
        text = "\n".join(path.read_text() for path in (tmp_path / "transcripts").glob("*.json"))
        assert source["data"] not in text
        assert "payload_omitted" in text
    finally:
        provider.close()


@pytest.mark.parametrize("mime", ["image/png", "application/pdf"])
def test_respawn_replays_media_and_content_changes_invalidate_continuation(
    tmp_path: pathlib.Path, mime: str
) -> None:
    """Retained media replays as native blocks; media edits and removal restart the child."""
    binary, cap = _install(tmp_path, {"turns": [[_round(text="ok")], [_round(text="again")]]})
    provider = _provider(binary)
    history = _media_history(_media_result(mime))
    try:
        provider.call(system="s", messages=history, tools=TOOLS)
        provider.call(system="different", messages=history, tools=TOOLS)
        content = [
            line["message"]["content"] for line in _stdin(cap) if line.get("type") == "user"
        ][-1]
        assert content[-1] == history[2]["content"][0]["content"][1]
        assert "page" in content[0]["text"] and "m1" in content[0]["text"]
        changed = copy.deepcopy(history)
        changed[2]["content"][0]["content"][0]["text"] = "corrected label"
        changed += [
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
            {"role": "user", "content": "continue"},
        ]
        provider.call(system="different", messages=changed, tools=TOOLS)
        assert len(_spawns(cap)) == 3
        changed[2]["content"][0]["content"] = "corrected label"
        changed += [
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
            {"role": "user", "content": "continue"},
        ]
        provider.call(system="different", messages=changed, tools=TOOLS)
        assert len(_spawns(cap)) == 4
        content = [
            line["message"]["content"] for line in _stdin(cap) if line.get("type") == "user"
        ][-1]
        assert all(part["type"] == "text" for part in content)
    finally:
        provider.close()


@pytest.mark.parametrize("continuing", [False, True])
def test_media_line_cap_refuses_before_writing_to_fake(
    tmp_path: pathlib.Path, continuing: bool
) -> None:
    """An 8 MiB payload plus its envelope is refused on both replay and MCP delivery."""
    history = _media_history(_media_result("application/pdf", 6 * 1024 * 1024))
    binary, cap = _install(
        tmp_path, {"turns": [[_round(tool_uses=history[1]["content"]), _round(text="after")]]}
    )
    provider = _provider(binary)
    try:
        if continuing:
            provider.call(system="s", messages=USER0, tools=TOOLS)
        with pytest.raises(provider_types.ProviderError, match="8 MiB line cap"):
            provider.call(system="s", messages=history, tools=TOOLS)
        assert not _tool_answers(cap)
        assert len(_user_texts(cap)) == int(continuing)
    finally:
        provider.close()


@pytest.mark.parametrize("change", ["remove", "label", "payload"])
def test_media_skeleton_detects_result_content_changes(change: str) -> None:
    """Media removal or replacement invalidates the child's consumed history."""
    original = _media_history(_media_result("image/png"))
    changed = copy.deepcopy(original)
    if change == "remove":
        changed[2]["content"][0]["content"] = "image omitted"
    elif change == "label":
        changed[2]["content"][0]["content"][0]["text"] = "changed"
    else:
        changed[2]["content"][0]["content"][1]["source"]["data"] = "eA=="
    assert claude_code_wire.history_skeleton(changed) != claude_code_wire.history_skeleton(original)


def test_text_block_results_keep_the_single_mcp_text_shape(tmp_path: pathlib.Path) -> None:
    """A text-only content array keeps the same joined MCP text as a string result."""
    history = _media_history([{"type": "text", "text": "one"}, {"type": "text", "text": "two"}])
    binary, cap = _install(
        tmp_path, {"turns": [[_round(tool_uses=history[1]["content"]), _round(text="after")]]}
    )
    provider = _provider(binary)
    try:
        provider.call(system="s", messages=USER0, tools=TOOLS)
        provider.call(system="s", messages=history, tools=TOOLS)
        assert _tool_answers(cap) == [[{"type": "text", "text": "one\ntwo"}]]
    finally:
        provider.close()
