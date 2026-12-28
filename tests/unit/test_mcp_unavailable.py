# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A server that never started says so where the operator is looking.

`[mcp] failed to start 'x'` on stderr is visible from a terminal and nowhere
else: under `agent6 acp` it lands in the editor's log pane, not the
conversation. The journal is what every surface folds, so the failure goes
there.
"""

from __future__ import annotations

import contextlib
import json
import pathlib

import pytest

from agent6 import kinds
from agent6.app.session import mcp_roster
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sessions import event_log
from agent6.viewmodel import transcript
from tests import mcp_peer


def _cfg(command: list[str]) -> config_model.Config:
    return config_model.Config.model_validate(
        {"mcp": {"enabled": True, "servers": {"notes": {"command": command}}}}
    )


def test_a_server_that_cannot_spawn_is_recorded_not_just_logged(tmp_path: pathlib.Path) -> None:
    """A server that cannot spawn is recorded, not just logged.

    The manager knows which servers are missing; a logger that may go nowhere is not a record.
    """
    mgr = session_setup.start_mcp_manager_if_enabled(
        _cfg(["/nonexistent/mcp-server"]), tmp_path, "none"
    )
    assert mgr is not None
    try:
        assert [f.name for f in mgr.failures] == ["notes"]
        assert mgr.failures[0].error
    finally:
        mgr.close()


def test_the_failure_reaches_the_journal(tmp_path: pathlib.Path) -> None:
    logs = tmp_path / "logs.jsonl"
    events = event_log.EventSink(logs)
    mgr = session_setup.start_mcp_manager_if_enabled(
        _cfg(["/nonexistent/mcp-server"]), tmp_path, "none", events=events
    )
    assert mgr is not None
    mgr.close()

    written = [json.loads(line) for line in logs.read_text(encoding="utf-8").splitlines()]
    unavailable = [e for e in written if e["type"] == "mcp.server_unavailable"]
    assert len(unavailable) == 1
    assert unavailable[0]["server"] == "notes"
    assert unavailable[0]["error"]


def test_a_missing_tool_refuses_only_its_server(tmp_path: pathlib.Path) -> None:
    """A qualified name selects no alias, and the editor keeps the full listing."""
    logs = tmp_path / "logs.jsonl"
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        assert peer.spec.http is not None
        url = peer.spec.http.url
        servers: dict[str, dict[str, str | list[str]]] = {
            "notes": {"url": url, "tools": ["add_numbers", "mcp__notes__add_numbers"]},
            "empty": {"url": url, "tools": []},
        }
        cfg = config_model.Config.model_validate(
            {"mcp": {"enabled": True, "servers": servers, "acp_http_servers": True}}
        )
        editor = kinds.AcpMcpServer(name="editor", transport="http", url=url)
        manager = session_setup.start_mcp_manager_if_enabled(
            cfg, tmp_path, "none", editor_servers=(editor,), events=event_log.EventSink(logs)
        )
        assert manager is not None
        with contextlib.closing(manager):
            assert [d.qualified_name for d in manager.descriptors()] == ["mcp__editor__add_numbers"]
            result = manager.call("mcp__editor__add_numbers", {"a": 1, "b": 2})
            assert result["content"][0]["text"] == "3"
    (event,) = [json.loads(line) for line in logs.read_text().splitlines()]
    assert (event["type"], event["server"], event["error"]) == (
        "mcp.server_unavailable",
        "notes",
        "server 'notes' did not advertise every tool in mcp.servers.notes.tools;"
        " missing: 'mcp__notes__add_numbers'",
    )


def test_skips_reach_the_conversation_even_when_no_server_can_start(tmp_path: pathlib.Path) -> None:
    """A rejected name cannot go in the journal, but its position identifies the missing tools."""
    from tests.acp import v1

    cfg = config_model.Config.model_validate(
        {
            "mcp": {
                "enabled": True,
                "acp_stdio_servers": True,
                "servers": {"notes": {"command": ["disabled"], "enabled": False}},
            }
        }
    )
    servers = (
        kinds.AcpMcpServer(name="../private", transport="stdio", command="/private"),
        mcp_roster.Skipped("stdio", "mcp.enabled was false at session setup"),
        kinds.AcpMcpServer(name="notes", transport="stdio", command="/private"),
        kinds.AcpMcpServer(name="web", transport="http", url="https://private.invalid"),
    )
    logs = tmp_path / "logs.jsonl"
    mgr = session_setup.start_mcp_manager_if_enabled(
        cfg, tmp_path, "none", editor_servers=servers, events=event_log.EventSink(logs)
    )
    assert mgr is None
    text = logs.read_text(encoding="utf-8")
    assert "private" not in text
    events = [json.loads(line) for line in text.splitlines()]
    assert [(e["type"], e["server"]) for e in events] == [
        ("mcp.server_unavailable", f"mcpServers[{i}]") for i in range(4)
    ]
    fold = transcript.TranscriptFold()
    for event, reason in zip(
        events,
        (
            "invalid MCP server name",
            "mcp.enabled was false at session setup",
            "config reserves the name 'notes'",
            "mcp.acp_http_servers is false",
        ),
        strict=True,
    ):
        (item,) = fold.feed(event)
        assert item.kind == "marker"
        assert item.body == f"Editor MCP server {event['server']}: {reason}; its tools are missing"
        (update,) = v1.updates_for(item, acp_session_id="s")
        assert item.body in update["params"]["update"]["content"]["text"]


def test_a_server_that_starts_emits_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the failure is news.

    A per-server "started" event would be noise in every conversation.
    """
    from agent6.tools import mcp_client

    def _ok(_self: object) -> None:
        return None

    monkeypatch.setattr(mcp_client._MCPServer, "start", _ok)
    logs = tmp_path / "logs.jsonl"
    mgr = session_setup.start_mcp_manager_if_enabled(
        _cfg(["true"]), tmp_path, "none", events=event_log.EventSink(logs)
    )
    assert mgr is not None
    mgr.close()
    assert not logs.exists() or "mcp.server_unavailable" not in logs.read_text(encoding="utf-8")


def test_the_conversation_shows_it_on_every_surface() -> None:
    """The conversation shows an unavailable server on every surface.

    A marker in the shared transcript fold, so the CLI, TUI, web and ACP all render it without each
    learning the event.
    """
    fold = transcript.TranscriptFold()
    items = list(
        fold.feed(
            {
                "type": "mcp.server_unavailable",
                "server": "notes",
                "error": "could not spawn MCP server 'notes': No such file",
            }
        )
    )
    assert [i.kind for i in items] == ["marker"]
    assert "notes" in items[0].body
    assert "No such file" in items[0].body
    assert "tools are missing" in items[0].body
    # The error already names the server; the marker must not say it twice.
    assert items[0].body.count("notes") == 1


def test_the_editor_is_told_too() -> None:
    """The whole reason it is an event.

    ACP projects the same fold, so the editor gets it in the conversation instead of a log pane it
    may not show.
    """
    from tests.acp import v1

    event = {
        "type": "mcp.server_unavailable",
        "server": "notes",
        "error": "could not spawn MCP server 'notes': boom",
    }
    updates = [
        u
        for item in transcript.TranscriptFold().feed(event)
        for u in v1.updates_for(item, acp_session_id="s")
    ]
    assert updates, "the editor was told nothing"
    text = updates[0]["params"]["update"]["content"]["text"]
    assert "notes" in text and "tools are missing" in text


def test_check_names_the_spawn_error_not_a_symptom(capsys: pytest.CaptureFixture[str]) -> None:
    """`agent6 check` names the spawn error, not a symptom.

    "started but exposed no tools" for a server that never started is a symptom and a false claim.
    """
    from agent6.ui.cli import check_cmds

    _doctor_check_mcp = check_cmds._doctor_check_mcp

    checks = _doctor_check_mcp(_cfg(["/nonexistent/mcp-server"]))
    assert [c.status for c in checks] == ["FAIL"]
    assert "No such file" in checks[0].detail
    assert "exposed no" not in checks[0].detail
