# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Text that enters a run or a session is valid Unicode where it enters.

A split surrogate pair joins into its character; a lone surrogate reads U+FFFD.
"""

from __future__ import annotations

import itertools
import json
import pathlib
import subprocess
from typing import Any
from unittest import mock

from agent6.config import model as config_model
from agent6.harness import loop, loop_conversation, operator_bridge, provider_call, run_chain
from agent6.harness.compaction import window as compaction_window
from agent6.providers import openai, provider_types
from agent6.tools import dispatch, results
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
        chain=run_chain.RunChain(repo, ref=None, fallback_parent=None, per_turn=False),
        config=cfg,
        provider=provider,
        dispatcher=dispatch.ToolDispatcher(
            root=repo, config=cfg, isolation="none", mode="ask", session_dir=session
        ),
        logger=lambda _m: None,
        resume_state_path=session / "loop_state.json",
        bridge=operator_bridge.OperatorBridge(),
        call=provider_call.CallSettings(retry_count=0, retry_delay_s=0.0),
        mode="ask",
        max_turns=5,
        compaction=compaction_window.CompactionSettings(),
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


def test_a_notice_holds_valid_text() -> None:
    """A notice quoting outside text with a lone surrogate failed the snapshot write."""
    notice = loop_conversation.Notice("steer \udcff", "operator", ("steer \udcff",))
    assert (notice.text, notice.operator_words) == ("steer \ufffd", ("steer \ufffd",))
