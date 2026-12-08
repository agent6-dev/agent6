# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""How an MCP server's tool names reach the model, and how a tool that cannot is reported."""

from __future__ import annotations

import json
import pathlib
import sys
import textwrap
from typing import Any

from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sessions import event_log
from agent6.tools import mcp_client
from agent6.viewmodel import log_line, transcript_text


def _server_script(tools: list[Any]) -> str:
    """Return a stdio server listing `tools` whose every call answers with the name it got."""
    return textwrap.dedent(
        f"""
        import json, sys
        TOOLS = json.loads({json.dumps(tools)!r})
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg or "method" not in msg:
                continue
            if msg["method"] == "initialize":
                result = {{"protocolVersion": "2025-11-25", "capabilities": {{"tools": {{}}}}}}
            elif msg["method"] == "tools/list":
                result = {{"tools": TOOLS}}
            else:
                text = msg["params"]["name"]
                result = {{"content": [{{"type": "text", "text": text}}]}}
            print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "result": result}}), flush=True)
        """
    )


def _tool(name: Any) -> dict[str, Any]:
    return {"name": name, "inputSchema": {"type": "object"}}


def _start(tools: list[Any], logs: list[str] | None = None) -> mcp_client.MCPManager:
    spec = mcp_client.MCPServerSpec(
        name="s",
        command=(sys.executable, "-c", _server_script(tools)),
        startup_timeout_s=10.0,
        call_timeout_s=10.0,
    )
    mgr = mcp_client.MCPManager.start([spec], logger=None if logs is None else logs.append)
    assert mgr.failures == ()
    return mgr


def test_a_dotted_tool_reaches_the_model_with_underscores_and_is_called_by_its_own_name() -> None:
    """A dot, which MCP allows since 2025-11-25 and no provider does, reaches the model as `_`.

    The tool was dropped without a word; the call must still carry the server's own name.
    """
    mgr = _start([_tool("admin.tools.list"), _tool("plain")])
    try:
        assert [(d.tool_name, d.qualified_name) for d in mgr.descriptors()] == [
            ("admin.tools.list", "mcp__s__admin_tools_list"),
            ("plain", "mcp__s__plain"),
        ]
        called = mgr.call("mcp__s__admin_tools_list", {})
        assert called["content"][0]["text"] == "admin.tools.list"
        assert mgr.skipped() == {}
    finally:
        mgr.close()


def test_every_tool_that_is_not_offered_is_named_with_its_reason() -> None:
    """Each tool that cannot reach the model is recorded and logged with the reason.

    Invalid, duplicate and over-long names were dropped silently, so the operator saw fewer tools
    than the server listed and no reason why.
    """
    logs: list[str] = []
    mgr = _start(
        [
            _tool("a_b"),
            _tool("a.b"),
            _tool("has a space"),
            _tool("a_b"),
            _tool("x" * 60),
            {"inputSchema": {}},
        ],
        logs,
    )
    try:
        assert [d.tool_name for d in mgr.descriptors()] == ["a_b"]
        skipped = {(s.tool_name, s.reason) for s in mgr.skipped()["s"]}
    finally:
        mgr.close()
    assert skipped == {
        ("a.b", "tool 'a_b' already reaches the model as mcp__s__a_b"),
        ("has a space", "its name has a character outside A-Z, a-z, 0-9, '_', '-' and '.'"),
        ("a_b", "the server lists this name twice"),
        ("x" * 60, "its model name would be 68 characters, over the cross-provider limit of 64"),
        ("", "it has no name"),
    }
    assert logs[0].startswith("[mcp] started 's' (1 tool")
    assert (
        "[mcp] tool 'a.b' of MCP server 's' is not offered to the model:"
        " tool 'a_b' already reaches the model as mcp__s__a_b"
    ) in logs
    assert len(logs) == 6


def _journal_of_a_run_start(tmp_path: pathlib.Path, tools: list[Any]) -> list[dict[str, Any]]:
    """Start the run's MCP manager on a server listing `tools`; return the events it journals."""
    script = tmp_path / "server.py"
    script.write_text(_server_script(tools), encoding="utf-8")
    cfg = config_model.Config.model_validate(
        {
            "mcp": {
                "enabled": True,
                "servers": {
                    "s": {"command": [sys.executable, str(script)], "sandbox": {"unconfined": True}}
                },
            }
        }
    )
    logs = tmp_path / "logs.jsonl"
    mgr = session_setup.start_mcp_manager_if_enabled(
        cfg, tmp_path, "none", events=event_log.EventSink(logs)
    )
    assert mgr is not None
    mgr.close()
    return [json.loads(line) for line in logs.read_text(encoding="utf-8").splitlines()]


def test_a_tool_that_is_not_offered_reaches_the_journal(tmp_path: pathlib.Path) -> None:
    """The run journals the tools it does not offer, as it does a server that did not start.

    stderr is a log pane nobody watches under an editor; the journal is what every surface folds.
    """
    written = _journal_of_a_run_start(tmp_path, [_tool("ok"), _tool("bad name")])
    (event,) = [e for e in written if e["type"] == "mcp.tools_skipped"]
    assert (event["server"], event["count"]) == ("s", 1)
    assert [t["tool"] for t in event["tools"]] == ["bad name"]
    assert "outside A-Z" in event["tools"][0]["reason"]


def test_a_server_with_many_unusable_tools_names_twenty_and_counts_the_rest(
    tmp_path: pathlib.Path,
) -> None:
    """Twenty skipped tools of a server are named and the rest counted, in the log and the journal.

    Every skipped tool was one stderr line and one journal event, so a server listing thousands of
    unusable names flooded both.
    """
    bad = [_tool(f"bad {i}") for i in range(25)]
    logs: list[str] = []
    _start(bad, logs).close()
    assert len(logs) == 1 + 20 + 1
    assert logs[20] == "[mcp] tool 'bad 19' of MCP server 's' is not offered to the model: " + (
        "its name has a character outside A-Z, a-z, 0-9, '_', '-' and '.'"
    )
    assert logs[21] == "[mcp] and 5 more tools of MCP server 's' are not offered to the model"
    written = _journal_of_a_run_start(tmp_path, bad)
    (event,) = [e for e in written if e["type"] == "mcp.tools_skipped"]
    assert event["count"] == 25
    assert [t["tool"] for t in event["tools"]] == [f"bad {i}" for i in range(20)]
    body = transcript_text.MARKER_BODIES["mcp.tools_skipped"](event).splitlines()
    assert len(body) == 21
    assert body[-1] == "and 5 more tools of MCP server 's' are not offered to the model"


def test_the_journal_line_names_the_tool_without_letting_it_repaint_the_terminal() -> None:
    """The log pane and the transcript word the event; the server's text arrives escaped."""
    event = {
        "type": "mcp.tools_skipped",
        "server": "s",
        "count": 1,
        "tools": [{"tool": "a\x1b[2Jb", "reason": "why"}],
    }
    body = r"tool 'a\x1b[2Jb' of MCP server 's' is not offered to the model: why"
    assert transcript_text.MARKER_BODIES["mcp.tools_skipped"](event) == body
    assert r"s: 1 not offered: 'a\x1b[2Jb'" in log_line.format_log_line(event)
