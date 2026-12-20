# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A command's refused connections reach its `tool.result` and every surface that folds it."""

from __future__ import annotations

from typing import Any

from agent6.sessions import journal_tools
from agent6.tools import result_format, results
from agent6.ui.acp import updates
from agent6.ui.web import model as web_model
from agent6.viewmodel import events as viewmodel_events
from agent6.viewmodel import log_line, transcript, transcript_style

_ALLOWED = (
    "refused files.pythonhosted.org:443: not in sandbox.hosts; allowed now for this session,"
    " run the command again."
)
_DENIED = "refused evil.test:443: the operator denied this host for the session."


def _result(network: tuple[str, ...]) -> dict[str, Any]:
    exec_result = results.ExecResult(
        returncode=1,
        stdout="",
        stderr="ERROR: Could not find a version that satisfies the requirement six",
        duration_s=0.4,
        exec_failed=False,
        network=network,
    )
    event = journal_tools.ToolResult(
        name="run_command",
        ok=True,
        summary=exec_result.summary(),
        call_id=1,
        **result_format.tool_result_fields("run_command", exec_result),
    )
    # As a journal row: JSON-shaped, the way the file and the live listeners carry it.
    return {"type": "tool.result", **event.model_dump(mode="json", exclude_none=True)}


def _journal(network: tuple[str, ...]) -> list[dict[str, Any]]:
    return [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {
            "type": "tool.call",
            "name": "run_command",
            "call_id": 1,
            "args_preview": {"argv": ["pip", "download", "six"]},
        },
        _result(network),
    ]


def _text(lines: list[transcript_style.Line]) -> list[str]:
    return ["".join(text for text, _style in line) for line in lines]


def test_the_event_carries_the_lines_and_omits_none() -> None:
    assert _result((_ALLOWED, _DENIED))["network"] == [_ALLOWED, _DENIED]
    assert "network" not in _result(())
    parsed = viewmodel_events.parse_event(_result((_DENIED,)))
    assert isinstance(parsed, journal_tools.ToolResult) and parsed.network == (_DENIED,)


def test_the_transcript_shows_the_lines_under_the_command() -> None:
    (item,) = [
        i for i in transcript.fold_transcript(_journal((_ALLOWED, _DENIED))) if i.kind == "tool"
    ]
    assert item.network == (_ALLOWED, _DENIED)
    collapsed = _text(transcript_style.item_lines(item, detail="collapsed"))
    expanded = _text(transcript_style.item_lines(item, detail="expanded"))
    assert collapsed[2:4] == expanded[2:4] == [f"    {_ALLOWED}", f"    {_DENIED}"]
    long = "refused cdn.test:443: the TLS name '" + "a" * 120 + "' is not cdn.test."
    (clipped,) = [i for i in transcript.fold_transcript(_journal((long,))) if i.kind == "tool"]
    assert _text(transcript_style.item_lines(clipped, detail="collapsed"))[2] == (
        f"    {long[:119]}…"
    )
    (bare,) = [i for i in transcript.fold_transcript(_journal(())) if i.kind == "tool"]
    assert len(transcript_style.item_lines(bare, detail="expanded")) == len(expanded) - 2


def test_the_log_line_and_the_web_and_acp_show_the_lines() -> None:
    row = log_line.format_log_line(_result((_DENIED,)))
    assert f"run_command ok=True exit=1 in 0.4s | {_DENIED} | ERROR:" in row
    (entry,) = [
        e for e in web_model.conversation_items(_journal((_DENIED,))) if e["kind"] == "tool"
    ]
    assert f"    {_DENIED}" in _text(entry["lines"])
    (item,) = [i for i in transcript.fold_transcript(_journal((_DENIED,))) if i.kind == "tool"]
    text, _changes = updates._tool_content(item)
    assert _DENIED in text.splitlines()
