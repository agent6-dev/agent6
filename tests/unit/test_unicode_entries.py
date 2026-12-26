# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Text that enters a run or a session is valid Unicode where it enters.

A split surrogate pair joins into its character; a lone surrogate reads U+FFFD.
"""

from __future__ import annotations

import functools
import itertools
import json
import os
import pathlib
import subprocess
from typing import Any
from unittest import mock

import pytest

from agent6 import operator_input, paths
from agent6.app import preflight, resume_record, run_preflight
from agent6.app import resume as app_resume
from agent6.app import run as app_run
from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    loop,
    loop_conversation,
    operator_bridge,
    provider_call,
    run_chain,
)
from agent6.harness.compaction import window as compaction_window
from agent6.providers import anthropic, openai, provider_types
from agent6.sessions import ipc, ipc_questions, ipc_requests, ipc_steer
from agent6.sessions import layout as sessions_layout
from agent6.tools import dispatch, results
from agent6.ui import spawn
from tests.unit.test_anthropic_streaming import FakeStreamResponse

_IDS = itertools.count()


def _resp(text: str = "", **call: Any) -> provider_types.ProviderResponse:
    uses = ({"id": f"t{next(_IDS)}", **call},) if call else ()
    blocks = [{"type": "tool_use", **u} for u in uses] or [{"type": "text", "text": text}]
    return provider_types.ProviderResponse(
        text=text,
        tool_uses=uses,
        stop_reason="tool_use" if uses else "end_turn",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": blocks},
    )


def _ask(tmp_path: pathlib.Path, *replies: provider_types.ProviderResponse) -> tuple[Any, Any]:
    """Drive an ask session that snapshots its state, as a run does, over scripted replies."""
    repo, session = tmp_path / "repo", tmp_path / "session"
    repo.mkdir()
    session.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "none", "run_commands": "deny"}}
    )
    provider = mock.MagicMock()
    provider.call.side_effect = list(replies)
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(repo, ref=None, fallback_parent=None, per_turn=False),
            config=cfg,
            provider=provider,
            call=provider_call.CallSettings(retry_count=0, retry_delay_s=0.0),
            compaction=compaction_window.CompactionSettings(),
        ),
        dispatcher=dispatch.ToolDispatcher(
            root=repo, config=cfg, isolation="none", mode="ask", session_dir=session
        ),
        logger=lambda _m: None,
        resume_state_path=session / "loop_state.json",
        bridge=operator_bridge.OperatorBridge(),
        mode="ask",
        max_turns=5,
    )
    return wf.run("look around"), provider


def test_a_reply_with_lone_surrogates_runs_and_answers(tmp_path: pathlib.Path) -> None:
    """A tool call's arguments holding a lone surrogate crashed the run at the turn marker."""
    result, provider = _ask(
        tmp_path,
        _resp(name="read_file", input={"path": "hi \ud800 there.txt"}),
        _resp("done \ud800 here"),
    )
    assert (result.reason, result.summary) == ("answered", "done \ufffd here")
    sent = provider.call.call_args_list[-1].kwargs["messages"]
    calls = [b for m in sent if m["role"] == "assistant" for b in m["content"]]
    assert calls[0]["input"] == {"path": "hi \ufffd there.txt"}
    snapshot = (tmp_path / "session" / "loop_state.json").read_text(encoding="utf-8")
    assert "hi \ufffd there.txt" in snapshot


def test_a_tool_result_with_a_lone_surrogate_reaches_the_model_valid(
    tmp_path: pathlib.Path,
) -> None:
    """An MCP result or a name not in UTF-8 crashed the run at the result's cap, then its repeat."""
    text = "x" * 600 + " \ud800 tail"
    mcp = results.RawResult({"content": [{"type": "text", "text": text}]})
    call = {"name": "read_file", "input": {"path": "a.txt"}}
    with mock.patch.object(dispatch.ToolDispatcher, "dispatch", return_value=mcp):
        result, provider = _ask(tmp_path, _resp(**call), _resp(**call), _resp("done"))
    assert result.reason == "answered"
    sent = provider.call.call_args_list[-1].kwargs["messages"]
    answers = [
        b["content"]
        for m in sent
        if m["role"] == "user"
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "tool_result"
    ]
    assert len(answers) == 2 and " \ufffd tail" in answers[0] and "repeated" in answers[1]


def test_a_pair_split_across_two_deltas_is_one_character() -> None:
    """Each delta held half of a pair, so the reply held two lone surrogates a write refused."""
    frames: list[dict[str, Any]] = [
        {"choices": [{"index": 0, "delta": {"content": "done \ud83d"}}]},
        {"choices": [{"index": 0, "delta": {"content": "\ude00 here"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
    ]
    lines = [line for f in frames for line in ("data: " + json.dumps(f), "")]
    provider = openai.OpenAIProvider(api_key="k", model="m")
    with mock.patch(
        "agent6.providers.stream_lifecycle.http_stream",
        return_value=FakeStreamResponse(status_code=200, lines=[*lines, "data: [DONE]", ""]),
    ):
        resp = provider.call(
            system="s",
            messages=[{"role": "user", "content": "hi"}],
            text_delta_callback=lambda _s: None,
        )
    assert resp.text == "done \U0001f600 here"
    assert json.dumps(resp.raw, ensure_ascii=False).encode("utf-8")


def test_a_thinking_block_with_a_split_pair_replays_as_the_model_wrote_it(
    tmp_path: pathlib.Path,
) -> None:
    """A thinking pair split across deltas crashed the turn marker; joined, it replays as sent."""
    events: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"message": {"usage": {"input_tokens": 1}}}),
        (
            "content_block_start",
            {"index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        ),
        (
            "content_block_delta",
            {"index": 0, "delta": {"type": "thinking_delta", "thinking": "a \ud83d"}},
        ),
        (
            "content_block_delta",
            {"index": 0, "delta": {"type": "thinking_delta", "thinking": "\ude00 b"}},
        ),
        (
            "content_block_delta",
            {"index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
        ),
        ("content_block_stop", {"index": 0}),
        (
            "content_block_start",
            {
                "index": 1,
                "content_block": {
                    "type": "tool_use",
                    "id": "tu_1",
                    "name": "read_file",
                    "input": {},
                },
            },
        ),
        (
            "content_block_delta",
            {"index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"path": "."}'}},
        ),
        ("content_block_stop", {"index": 1}),
        ("message_delta", {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 1}}),
        ("message_stop", {}),
    ]
    lines = [
        line
        for kind, data in events
        for line in (f"event: {kind}", f"data: {json.dumps(data)}", "")
    ]
    with mock.patch(
        "agent6.providers.stream_lifecycle.http_stream",
        return_value=FakeStreamResponse(status_code=200, lines=lines),
    ):
        reply = anthropic.AnthropicProvider(api_key="k", model="m", effort="high").call(
            system="s",
            messages=[{"role": "user", "content": "x"}],
            text_delta_callback=lambda _s: None,
        )
    result, provider = _ask(tmp_path, reply, _resp("done"))
    assert result.reason == "answered"
    sent = provider.call.call_args_list[-1].kwargs["messages"]
    (thinking,) = [
        b for m in sent if m["role"] == "assistant" for b in m["content"] if b["type"] == "thinking"
    ]
    original = {"type": "thinking", "thinking": "a \U0001f600 b", "signature": "sig"}
    assert thinking == original
    # The bytes the transport sends, which the block's signature covers.
    assert json.dumps(thinking).encode() == json.dumps(original).encode()


def test_a_notice_holds_valid_text() -> None:
    """A notice quoting outside text with a lone surrogate failed the snapshot write."""
    notice = loop_conversation.Notice("steer \udcff", "operator", ("steer \udcff",))
    assert (notice.text, notice.operator_words) == ("steer \ufffd", ("steer \ufffd",))


def test_a_steer_lands_with_valid_text(tmp_path: pathlib.Path) -> None:
    """A web or ACP steer with a lone surrogate was refused: the answer file write raised."""
    plain, queued = tmp_path / "plain", tmp_path / "queued"
    for session in (plain, queued):
        session.mkdir()
    assert ipc_steer.submit_steer(plain, "steer \ud800 now")
    assert ipc_steer.take_steer_answer(plain) == "steer \ufffd now"
    assert ipc_steer.submit_steer(queued, "steer \ud800 now", message_id="m1")
    assert [entry.text for entry in ipc_steer.queued_steers(queued)] == ["steer \ufffd now"]


def test_a_launch_record_and_its_words_agree(tmp_path: pathlib.Path) -> None:
    """An ACP prompt with a lone surrogate failed the launch record's write, so no run started."""
    message = operator_input.OperatorInput(parts=("do \ud800 it",), message_id="m1")
    assert message.text == "do \ufffd it"
    ipc_steer.write_launch_input(tmp_path, message)
    assert ipc_steer.take_launch_input(tmp_path, "do \ufffd it") == message


def test_directives_hold_valid_text(tmp_path: pathlib.Path) -> None:
    """A goal or a compact focus with a lone surrogate failed its write."""
    ipc_requests.queue_request(tmp_path, "standing", "goal \ud800")
    assert [r.text for r in ipc_requests.drain_requests(tmp_path)] == ["goal \ufffd"]
    (tmp_path / "manifest.json").write_text("{}")
    assert ipc.request_compact(tmp_path, "focus \ud800")
    assert ipc.read_compact_request(tmp_path) == "focus \ufffd"


def test_an_answer_holds_valid_text(tmp_path: pathlib.Path) -> None:
    """A question's answer stored its lone surrogate as an escape, and the run read it back."""
    assert ipc_questions.write_question_answers(tmp_path, "q1", ["yes \ud800"])
    assert ipc_questions.peek_question_answers(tmp_path, "q1") == ("yes \ufffd",)


def test_a_draft_holds_valid_text(tmp_path: pathlib.Path) -> None:
    """A draft stored its lone surrogate as an escape, and `agent6 answer` crashed printing it."""
    ipc_questions.write_question_draft(tmp_path, "q1", ["half \ud800 way"])
    assert ipc_questions.read_question_draft(tmp_path, "q1", 1) == ("half \ufffd way",)


def test_a_run_task_enters_the_session_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    """A task argv byte not in UTF-8 crashed `agent6 run` at the manifest write."""
    seen: list[tuple[str, str]] = []

    def check_run(_cfg: object, task: str, **kwargs: Any) -> None:
        seen.append((task, kwargs["operator_task"]))
        raise preflight.SessionRefusedError(2)

    monkeypatch.setattr(run_preflight, "check_run", check_run)
    task = os.fsdecode(b"do \xff it")
    assert (
        app_run.run_task(config_model.Config(), task, frontend=mock.MagicMock(), started_at=0) == 2
    )
    assert seen == [("do \ufffd it", "do \ufffd it")]


def test_a_resume_steer_enters_the_session_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `--steer` argv byte not in UTF-8 crashed `agent6 resume` at the manifest write."""
    seen: list[str] = []

    def find_resume(_repo: object, _session_id: str, *, steer: str, **_kw: Any) -> None:
        seen.append(steer)
        raise preflight.SessionRefusedError(2)

    monkeypatch.setattr(resume_record, "find_resume", find_resume)
    steer = os.fsdecode(b"go \xff on")
    code = app_resume.resume_task(
        (), "s1", frontend=mock.MagicMock(), force=False, started_at=0, steer=steer
    )
    assert code == 2
    assert seen == ["go \ufffd on"]


def test_a_spawned_child_gets_valid_words(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task or resume steer with a lone surrogate failed the child's spawn: argv had no bytes."""
    argvs: list[list[str]] = []

    def locate(argv: list[str], _cwd: pathlib.Path, **_kw: Any) -> tuple[None, str]:
        argvs.append(argv)
        return None, "stubbed"

    def confirm(argv: list[str], _cwd: pathlib.Path, **_kw: Any) -> str:
        argvs.append(argv)
        return ""

    monkeypatch.setattr(spawn, "spawn_and_locate", locate)
    monkeypatch.setattr(spawn, "spawn_and_confirm", confirm)
    spawn.spawn_new_work(tmp_path, "ask", "hi \ud800 there")
    run = sessions_layout.bucket_dir(paths.state_dir(tmp_path), "runs") / "run-1"
    run.mkdir(parents=True)
    assert spawn.spawn_detached_resume(tmp_path, "run-1", steer="go \ud800 on") == ""
    assert [argv[-1] for argv in argvs] == ["hi \ufffd there", "--steer=go \ufffd on"]
    for argv in argvs:
        os.fsencode(argv[-1])
