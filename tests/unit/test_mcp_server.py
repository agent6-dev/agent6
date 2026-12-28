# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""MCPServer unit tests — handler routing + JSON-RPC framing."""

from __future__ import annotations

import dataclasses
import datetime
import io
import json
import os
import pathlib
from collections.abc import Mapping
from typing import Any, override

import pytest

from agent6 import kinds, media, paths
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import layer
from agent6.config import model as config_model
from agent6.graph import models, storage
from agent6.mcp import protocol
from agent6.sandbox import detect
from agent6.sessions import child_dispatch, lock, manifest, process
from agent6.sessions import layout as sessions_layout
from agent6.tools import command_tools, mcp_search, policy, results, target_policy, tool_errors
from agent6.ui import mcp_server as ui_mcp_server
from agent6.vcs.git import policy as git_policy
from tests import linked_worktree_env

_VALID_TOML = """
[agent6]
config_version = 1
[providers.anthropic]
backend = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
prompt_caching = true
[models.worker]
model = "anthropic/x"
[models.reviewer]
model = "anthropic/x"
[sandbox]
isolation = "auto"
run_commands = "deny"
protect_git = "on"
[git]
dirty_tree = "ask"
branch_per_run = true
[harness]
verify.command = ["true"]
[budget]
max_tokens_fallback = 2000000
"""


def _config(tmp_path: pathlib.Path, *, run_commands: str = "deny") -> config_model.Config:
    toml = _VALID_TOML.replace('run_commands = "deny"', f'run_commands = "{run_commands}"')
    p = tmp_path / "agent6.toml"
    p.write_text(toml, encoding="utf-8")
    return config_model.load_config(p)


def _server(tmp_path: pathlib.Path, **kwargs: Any) -> ui_mcp_server.MCPServer:
    cfg = _config(tmp_path, **kwargs)
    return ui_mcp_server.MCPServer(
        root=tmp_path,
        config=cfg,
        isolation="none",
        stdin=io.BytesIO(),
        stdout=io.BytesIO(),
    )


def _roundtrip(
    server: ui_mcp_server.MCPServer, messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Feed messages into the server's stdin, drive serve() to EOF and parse the responses."""
    payload = b"".join(json.dumps(m).encode("utf-8") + b"\n" for m in messages)
    server._stdin = io.BytesIO(payload)  # test-only stdin swap
    server._stdout = io.BytesIO()
    server.serve()
    server._stdout.seek(0)
    out: list[dict[str, Any]] = []
    for line in server._stdout.readlines():
        out.append(json.loads(line))
    return out


# ---------------------------------------------------------------------------
# JSON-RPC framing
# ---------------------------------------------------------------------------


def test_serve_prints_the_launchers_setup_note_as_a_run_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run prints `sandbox degraded` for a hostname the launcher could not set; serving did not.

    A run's dispatcher journals the note, and `mcp serve` keeps no journal.
    """
    note = "[agent6-jail] warning: sethostname failed (EPERM: Operation not permitted)"
    prepare = session_runtime.prepare_local_execution

    def _degraded(*args: Any, **kwargs: Any) -> command_tools.JailAccess:
        access = prepare(*args, **kwargs)
        access.session.startup_stderr = note
        return access

    monkeypatch.setattr(session_runtime, "prepare_local_execution", _degraded)
    assert _roundtrip(_server(tmp_path), []) == []
    assert capsys.readouterr().err == f"[agent6] sandbox degraded: {note}\n"


def test_initialize_returns_server_info(tmp_path: pathlib.Path) -> None:
    server = _server(tmp_path)
    resps = _roundtrip(
        server,
        [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}],
    )
    assert len(resps) == 1
    assert resps[0]["id"] == 1
    info = resps[0]["result"]
    assert info["serverInfo"]["name"] == "agent6"
    assert info["protocolVersion"] == "2025-11-25"
    assert "tools" in info["capabilities"]


def test_tools_list_advertises_five_tools(tmp_path: pathlib.Path) -> None:
    server = _server(tmp_path, run_commands="allow")
    resps = _roundtrip(
        server,
        [{"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}],
    )
    tools = resps[0]["result"]["tools"]
    names = {t["name"] for t in tools}
    assert names == {
        "run_verify_command",
        "run_in_sandbox",
        "apply_patch_and_verify",
        "get_task_graph",
        "list_sessions",
    }
    # Every tool advertises a JSON-schema object.
    for t in tools:
        assert t["inputSchema"]["type"] == "object"


def test_withdrawn_command_tools_are_absent_and_named(tmp_path: pathlib.Path) -> None:
    """Withdrawn command tools are absent from tools/list, and a call by name says why.

    Under `run_commands = "deny"` (or the non-interactive "ask" clamp) an offered-and-failing tool
    lies about the surface; a client calling one is told the real reason, not "unknown tool".
    """
    server = _server(tmp_path)  # the fixture's default is "deny"
    resps = _roundtrip(
        server,
        [
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "run_verify_command", "arguments": {}},
            },
        ],
    )
    names = {t["name"] for t in resps[0]["result"]["tools"]}
    assert names == {"get_task_graph", "list_sessions"}
    err = resps[1]["error"]["message"]
    assert "withdrawn" in err and "run_commands" in err and "'deny'" in err


def test_the_gate_tools_are_withdrawn_when_the_workspace_has_no_gate(
    tmp_path: pathlib.Path,
) -> None:
    """With no verify command there is nothing to run.

    `run_verify_command` reached the jail with an empty argv and answered "tuple index out of
    range", and `apply_patch_and_verify` applied the patch and THEN failed the same way, leaving
    the workspace changed under a call reported as failed.
    """
    p = tmp_path / "agent6.toml"
    p.write_text(
        _VALID_TOML.replace('run_commands = "deny"', 'run_commands = "allow"').replace(
            'verify.command = ["true"]', ""
        ),
        encoding="utf-8",
    )
    server = ui_mcp_server.MCPServer(
        root=tmp_path,
        config=config_model.load_config(p),
        isolation="none",
        stdin=io.BytesIO(),
        stdout=io.BytesIO(),
    )
    resps = _roundtrip(
        server,
        [
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "apply_patch_and_verify", "arguments": {}},
            },
        ],
    )

    names = {t["name"] for t in resps[0]["result"]["tools"]}
    assert names == {"run_in_sandbox", "get_task_graph", "list_sessions"}
    err = resps[1]["error"]["message"]
    assert "withdrawn" in err and "harness.verify.command" in err


def test_unknown_method_returns_rpc_error(tmp_path: pathlib.Path) -> None:
    server = _server(tmp_path)
    resps = _roundtrip(
        server,
        [{"jsonrpc": "2.0", "id": 3, "method": "nonsense", "params": {}}],
    )
    assert resps[0]["error"]["code"] == -32601
    assert "nonsense" in resps[0]["error"]["message"]


def test_an_unknown_or_withdrawn_tool_is_invalid_params(tmp_path: pathlib.Path) -> None:
    """An unknown tool is -32602 (invalid params), as the spec's tools page shows.

    It was -32601, the code for an unknown method, and `tools/call` is a method this server has.
    """
    server = _server(tmp_path)  # the fixture's "deny" withdraws the command tools
    resps = _roundtrip(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": name, "arguments": {}},
            }
            for name in ("no_such_tool", "run_in_sandbox")
        ],
    )
    assert [r["error"]["code"] for r in resps] == [-32602, -32602]


def test_ping_gets_an_empty_result(tmp_path: pathlib.Path) -> None:
    """The spec requires the receiver of a `ping` to answer with an empty result.

    `ping` was an unknown method (-32601).
    """
    resps = _roundtrip(_server(tmp_path), [{"jsonrpc": "2.0", "id": "p1", "method": "ping"}])
    assert resps == [{"jsonrpc": "2.0", "id": "p1", "result": {}}]


def test_a_message_that_is_no_request_answers_invalid_request(tmp_path: pathlib.Path) -> None:
    """A JSON number, or an object whose method is not a string, answers -32600.

    Both were dropped without an answer, leaving the client waiting on its request; a response
    sent to this server still gets nothing, as JSON-RPC requires.
    """
    server = _server(tmp_path)
    server._stdin = io.BytesIO(
        b"7\n"
        b'{"jsonrpc":"2.0","id":2,"method":7}\n'
        b'{"jsonrpc":"2.0","id":3,"result":{}}\n'
        b'{"jsonrpc":"2.0","id":4,"method":"ping"}\n'
    )
    server._stdout = io.BytesIO()
    server.serve()
    server._stdout.seek(0)
    replies = [json.loads(line) for line in server._stdout.readlines()]
    assert [(r["id"], r.get("error", {}).get("code")) for r in replies] == [
        (None, -32600),
        (2, -32600),
        (4, None),
    ]


def test_a_request_whose_id_is_no_integer_or_string_answers_invalid_request(
    tmp_path: pathlib.Path,
) -> None:
    """MCP takes an integer or a string id; any other id answers -32600 under a null id.

    Every id was echoed: an object nested 45,000 deep parsed, then failed to serialize in the
    answer and ended the process.
    """
    replies = _serve_lines(
        _server(tmp_path),
        b'{"jsonrpc":"2.0","id":true,"method":"ping"}\n'
        b'{"jsonrpc":"2.0","id":1.5,"method":"ping"}\n'
        b'{"jsonrpc":"2.0","id":[1],"method":7}\n'
        b'{"jsonrpc":"2.0","id":' + b'{"a":' * 45000 + b"0" + b"}" * 45000 + b',"method":"ping"}\n'
        b'{"jsonrpc":"2.0","id":"s","method":"ping"}\n',
    )
    error = {"code": -32600, "message": "invalid request"}
    assert replies[:3] == [{"jsonrpc": "2.0", "id": None, "error": error}] * 3
    # The deep id is an invalid request where it parses, a parse error where the stack is smaller.
    assert replies[3]["id"] is None and "error" in replies[3]
    assert replies[4:] == [{"jsonrpc": "2.0", "id": "s", "result": {}}]


def _serve_lines(server: ui_mcp_server.MCPServer, lines: bytes) -> list[Any]:
    """Feed raw lines to serve() until EOF; return each line it writes, parsed."""
    server._stdin = io.BytesIO(lines)
    server._stdout = io.BytesIO()
    server.serve()
    return [json.loads(line) for line in server._stdout.getvalue().splitlines()]


def test_a_batch_gets_one_array_of_its_answers(tmp_path: pathlib.Path) -> None:
    """MCP 2025-03-26 requires receiving a JSON-RPC batch: its answers come back as one array.

    A batch answered one -32600 under a null id, and none of its requests ran.
    """
    replies = _serve_lines(
        _server(tmp_path),
        b'[{"jsonrpc":"2.0","id":1,"method":"ping"},'
        b'{"jsonrpc":"2.0","method":"notifications/initialized"},'
        b'{"jsonrpc":"2.0","id":2,"method":"nope"},'
        b"5]\n",
    )
    assert replies == [
        [
            {"jsonrpc": "2.0", "id": 1, "result": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "error": {"code": -32601, "message": "unknown method: 'nope'"},
            },
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}},
        ]
    ]


def test_a_batch_writes_each_answer_before_it_runs_the_next_request(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch's answers reach stdout one by one, so the server holds one answer at a time.

    They were collected first: a batch of 10,000 `list_sessions` calls, a 1 MB line, peaked at
    2.6 GB of memory with seven sessions to list.
    """
    server = _server(tmp_path)
    route = server._route
    written: list[bytes] = []

    def recording(method: str, params: dict[str, Any]) -> dict[str, Any]:
        out = server._stdout
        assert isinstance(out, io.BytesIO)
        written.append(out.getvalue())
        return route(method, params)

    monkeypatch.setattr(server, "_route", recording)
    replies = _serve_lines(
        server,
        b'[{"jsonrpc":"2.0","id":1,"method":"ping"},'
        b'{"jsonrpc":"2.0","method":"notifications/initialized"},'
        b'{"jsonrpc":"2.0","id":2,"method":"ping"}]\n',
    )
    assert written[1] == b'[{"jsonrpc":"2.0","id":1,"result":{}}'
    assert replies == [
        [{"jsonrpc": "2.0", "id": 1, "result": {}}, {"jsonrpc": "2.0", "id": 2, "result": {}}]
    ]


def test_an_empty_batch_and_a_batch_of_notifications_get_what_json_rpc_says(
    tmp_path: pathlib.Path,
) -> None:
    """An empty array gets one invalid request, not an array; a notifications batch, nothing."""
    replies = _serve_lines(
        _server(tmp_path),
        b"[]\n"
        b'[{"jsonrpc":"2.0","method":"notifications/initialized"}]\n'
        b'{"jsonrpc":"2.0","id":9,"method":"ping"}\n',
    )
    assert replies == [
        {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}},
        {"jsonrpc": "2.0", "id": 9, "result": {}},
    ]


def test_notifications_produce_no_response(tmp_path: pathlib.Path) -> None:
    server = _server(tmp_path)
    resps = _roundtrip(
        server,
        [{"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}],
    )
    assert resps == []


def test_malformed_json_answers_a_parse_error(tmp_path: pathlib.Path) -> None:
    """Malformed JSON answers a -32700 parse error with a null id.

    Silence leaves the client hanging on a request it believes it sent; the next well-formed request
    still works.
    """
    server = _server(tmp_path)
    server._stdin = io.BytesIO(
        b"not json\n"
        + json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/list"}).encode("utf-8")
        + b"\n"
    )
    server._stdout = io.BytesIO()
    server.serve()
    server._stdout.seek(0)
    replies = [json.loads(line) for line in server._stdout.readlines()]
    assert [r.get("id") for r in replies] == [None, 7]
    assert replies[0]["error"]["code"] == -32700


def test_a_line_json_cannot_decode_answers_a_parse_error(tmp_path: pathlib.Path) -> None:
    """Invalid UTF-8, deep nesting and a long integer each answer -32700, then serving goes on.

    `json.loads` raised UnicodeDecodeError, RecursionError and ValueError there, which ended the
    process.
    """
    replies = _serve_lines(
        _server(tmp_path),
        b'{"jsonrpc":"2.0","id":1,"method":"ping","x":"\xff"}\n'
        + b"[" * 1000000
        + b"]" * 1000000
        + b'\n{"jsonrpc":"2.0","id":3,"method":"ping","x":'
        + b"1" * 5000
        + b'}\n{"jsonrpc":"2.0","id":2,"method":"ping"}\n',
    )
    parse_error = {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": -32700, "message": "parse error"},
    }
    assert replies == [
        parse_error,
        parse_error,
        parse_error,
        {"jsonrpc": "2.0", "id": 2, "result": {}},
    ]


# ---------------------------------------------------------------------------
# Tool handlers that don't need the jail
# ---------------------------------------------------------------------------


def test_list_runs_empty(tmp_path: pathlib.Path) -> None:
    server = _server(tmp_path)
    resps = _roundtrip(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "list_sessions", "arguments": {}},
            }
        ],
    )
    payload = resps[0]["result"]["structuredContent"]
    assert payload == {"sessions": []}


def test_list_runs_reads_manifests(tmp_path: pathlib.Path) -> None:
    import os

    runs = paths.state_dir(tmp_path) / "sessions" / "runs"
    (runs / "run-a").mkdir(parents=True)
    (runs / "run-b").mkdir(parents=True)
    (runs / "run-a" / "manifest.json").write_text(
        json.dumps({"user_task": "alpha"}), encoding="utf-8"
    )
    # run-b has no manifest -> entry without one. It DOES get a log: a dir with
    # neither is a husk, which every listing hides, so a manifest-less session
    # has to be modelled with one or it is not a session at all.
    (runs / "run-b" / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "mode": "run"}) + "\n", encoding="utf-8"
    )
    # Pin the dir mtimes so the
    # newest-first ordering is deterministic regardless of the filesystem's
    # mtime granularity: writing run-a's manifest bumps run-a's dir mtime, so
    # without this run-a can sort first on a fine-grained fs (and the tie-break
    # is iterdir order on a coarse one) -- which made this flaky in CI.
    os.utime(runs / "run-a", (1000, 1000))
    os.utime(runs / "run-b", (2000, 2000))  # run-b is newest
    server = _server(tmp_path)
    resps = _roundtrip(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "list_sessions", "arguments": {}},
            }
        ],
    )
    sessions_out = resps[0]["result"]["structuredContent"]["sessions"]
    assert [r["session_id"] for r in sessions_out] == ["run-b", "run-a"]
    # Shipped as the typed SessionManifest dump (full shape, defaults filled), not the
    # raw dict: the recorded user_task survives, the version stamp is present.
    assert sessions_out[1]["manifest"]["user_task"] == "alpha"
    assert sessions_out[1]["manifest"]["version"] == manifest.MANIFEST_VERSION
    assert "manifest" not in sessions_out[0]
    # The row the hubs share rides on top of the manifest: an editor reads the
    # same status words the CLI and web list, which the raw manifest lacks.
    assert sessions_out[1]["task"] == "alpha" and sessions_out[0]["mode"] == "run"
    assert {"status", "status_label", "status_level", "status_detail", "usage"} <= set(
        sessions_out[0]
    )


def test_query_dag_missing_run_returns_tool_error(tmp_path: pathlib.Path) -> None:
    server = _server(tmp_path)
    resps = _roundtrip(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "get_task_graph", "arguments": {}},
            }
        ],
    )
    assert resps[0]["result"]["isError"] is True
    assert "no sessions" in resps[0]["result"]["content"][0]["text"]


@pytest.mark.parametrize("bad", ["../../elsewhere/runs/x", "/etc", "a/b", ".."])
def test_query_dag_rejects_traversing_run_id(tmp_path: pathlib.Path, bad: str) -> None:
    """get_task_graph rejects a traversing session id.

    A client-supplied id builds a path under the session buckets; a `..` or absolute id would read
    another repo's state, so it must be a single component, like the web surface's guard.
    """
    server = _server(tmp_path)
    resps = _roundtrip(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "get_task_graph", "arguments": {"session_id": bad}},
            }
        ],
    )
    assert resps[0]["result"]["isError"] is True
    assert "invalid session_id" in resps[0]["result"]["content"][0]["text"]


def test_query_dag_reports_a_newer_dispatch_without_closing_stdio(tmp_path: pathlib.Path) -> None:
    """A graph read can refuse the dispatch version and still answer the next request."""
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id="r1")
    layout.ensure()
    record = child_dispatch.DispatchRecord(
        version=child_dispatch.RECORD_VERSION + 1,
        identity="r1-p1",
        source="model",
        owner="parent",
        turn=1,
        base="",
        children=(),
    )
    path = child_dispatch.record_path(layout.session_dir, record.identity)
    path.parent.mkdir()
    path.write_text(record.model_dump_json())
    refused, following = _roundtrip(
        _server(tmp_path),
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "get_task_graph", "arguments": {"session_id": "r1"}},
            },
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        ],
    )
    assert refused["id"] == 1 and refused["result"]["isError"] is True
    assert f"is version {record.version}" in refused["result"]["content"][0]["text"]
    assert following["id"] == 2 and following["result"]["tools"]


def test_query_dag_reports_the_invalid_field_without_its_child_report(
    tmp_path: pathlib.Path,
) -> None:
    """A graph-only client gets the field and reason, not the stored report value."""
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id="r1")
    layout.ensure()
    record = child_dispatch.DispatchRecord(
        identity="r1-p1",
        source="model",
        owner="parent",
        turn=1,
        base="",
        children=(child_dispatch.ChildRecord(session_id="r1-p1-l1", number=1, task="Count"),),
    )
    raw = record.model_dump(mode="json")
    raw["children"][0]["report"] = ["Counted twelve pears"]
    path = child_dispatch.record_path(layout.session_dir, record.identity)
    path.parent.mkdir()
    path.write_text(json.dumps(raw), encoding="utf-8")
    (refused,) = _roundtrip(
        _server(tmp_path),
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "get_task_graph", "arguments": {"session_id": "r1"}},
            }
        ],
    )
    assert refused["result"]["isError"] is True
    text = refused["result"]["content"][0]["text"]
    assert "children.0.report" in text and "string" in text
    assert "Counted twelve pears" not in text


def test_query_dag_answers_a_prefix_with_the_full_session_id(tmp_path: pathlib.Path) -> None:
    """The answer echoed the argument, so a client kept a prefix that a later session can share."""
    layout = sessions_layout.SessionLayout(paths.state_dir(tmp_path), "calm-reef-AAAAAA")
    layout.ensure()
    layout.logs_path.write_text('{"type": "session.start"}\n', encoding="utf-8")
    asked: tuple[dict[str, str], ...] = ({"session_id": "calm"}, {})
    answers = _roundtrip(
        _server(tmp_path),
        [
            {
                "jsonrpc": "2.0",
                "id": number,
                "method": "tools/call",
                "params": {"name": "get_task_graph", "arguments": arguments},
            }
            for number, arguments in enumerate(asked)
        ],
    )
    assert [answer["result"]["structuredContent"]["session_id"] for answer in answers] == [
        "calm-reef-AAAAAA"
    ] * 2


def test_query_dag_reads_persisted_nodes(tmp_path: pathlib.Path) -> None:
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(tmp_path), session_id="r1")
    layout.ensure()
    node = models.TaskNode(
        id="01ARZ3NDEKTSV4RRFFQ69G5FAV",
        parent_id=None,
        title="root task",
        status="pending",
        rationale="seed",
        acceptance="done",
        relevant_paths=(),
        created_by="planner",
        created_at=datetime.datetime.now(datetime.UTC),
        updated_at=datetime.datetime.now(datetime.UTC),
    )
    storage.write_node(layout, {node.id: node}, node)
    server = _server(tmp_path)
    resps = _roundtrip(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "get_task_graph",
                    "arguments": {"session_id": "r1"},
                },
            }
        ],
    )
    payload = resps[0]["result"]["structuredContent"]
    assert payload["session_id"] == "r1"
    assert payload["nodes"]["01ARZ3NDEKTSV4RRFFQ69G5FAV"]["title"] == "root task"


# ---------------------------------------------------------------------------
# Tool handlers that delegate to the jailed dispatcher
# ---------------------------------------------------------------------------


def test_run_verify_delegates_to_dispatcher(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _server(tmp_path, run_commands="allow")
    captured: list[tuple[str, dict[str, Any]]] = []

    def fake_dispatch(name: str, args: dict[str, Any]) -> results.ToolResult:
        captured.append((name, args))
        return results.ExecResult(
            returncode=0, stdout="a" * 20_003, stderr="", duration_s=0.0, exec_failed=False
        )

    monkeypatch.setattr(server._dispatcher, "dispatch", fake_dispatch)
    resps = _roundtrip(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "run_verify_command", "arguments": {}},
            }
        ],
    )
    wire = resps[0]["result"]["structuredContent"]
    assert wire["stdout"] == "... 3 earlier chars clipped ...\n" + "a" * 20_000
    assert wire["stdout_truncated"] is True
    # The MCP tool and the dispatcher's handler share one name.
    assert captured == [("run_verify_command", {})]
    assert resps[0]["result"]["structuredContent"]["returncode"] == 0


def test_run_in_sandbox_validates_argv(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _server(tmp_path, run_commands="allow")

    def fake_dispatch(name: str, args: dict[str, Any]) -> results.ToolResult:
        return results.ExecResult(
            returncode=0, stdout="ok", stderr="", duration_s=0.0, exec_failed=False
        )

    monkeypatch.setattr(server._dispatcher, "dispatch", fake_dispatch)
    # Empty argv fails the published schema (minItems 1) at the call boundary. The spec reports
    # input errors as an isError result, where the calling model can correct them.
    resps = _roundtrip(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "run_in_sandbox", "arguments": {"argv": []}},
            },
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "run_in_sandbox",
                    "arguments": {"argv": ["echo", "hi"]},
                },
            },
        ],
    )
    assert resps[0]["result"]["isError"] is True
    assert resps[0]["result"]["content"][0]["text"] == "arguments.argv must have at least 1 item"
    assert resps[1]["result"]["structuredContent"]["stdout"] == "ok"


def test_every_published_schema_type_is_one_the_checker_validates(tmp_path: pathlib.Path) -> None:
    """Every published schema type is one the checker validates.

    `_schema_violation` validates the object, array and string subset and silently skips any other
    `type`, so a field of an uncovered type (integer, say) would advertise `additionalProperties:
    false` validation it never gets. Growing the table past the covered set means growing the
    checker first.
    """
    checked_types = {"object", "array", "string"}

    def _types(schema: Mapping[str, Any]) -> set[str]:
        found = {schema["type"]} if isinstance(schema.get("type"), str) else set()
        for sub in schema.get("properties", {}).values():
            found |= _types(sub)
        if isinstance(schema.get("items"), dict):
            found |= _types(schema["items"])
        return found

    server = _server(tmp_path, run_commands="allow")
    for name, spec in server._tools.items():
        unchecked = _types(spec.input_schema) - checked_types
        assert not unchecked, f"{name} publishes type(s) {unchecked} the checker skips"


def test_tool_arguments_are_checked_against_the_published_schema(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tool arguments are checked against the published schema at the call boundary.

    tools/list advertises each tool's inputSchema with `additionalProperties: false` and typed
    fields; a client that ignores it is still held to it. An unknown field, a wrong-typed element, a
    missing required field or a wrong scalar type never reaches the handler and the jail. It comes
    back as an isError tool result naming the violation, as the spec reports input errors, so the
    calling model can correct its call; it was a -32602 protocol error the model rarely sees.
    """
    server = _server(tmp_path, run_commands="allow")

    def fake_dispatch(name: str, args: dict[str, Any]) -> results.ToolResult:
        raise AssertionError("handler must not run on a schema-invalid call")

    monkeypatch.setattr(server._dispatcher, "dispatch", fake_dispatch)
    resps = _roundtrip(
        server,
        [
            {  # unknown field, additionalProperties:false
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "run_verify_command", "arguments": {"surprise": 1}},
            },
            {  # argv items must be strings
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "run_in_sandbox", "arguments": {"argv": ["ok", 3]}},
            },
            {  # missing required "patch"
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "apply_patch_and_verify", "arguments": {"path": "f"}},
            },
            {  # session_id must be a string
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "get_task_graph", "arguments": {"session_id": 5}},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "apply_patch_and_verify",
                    "arguments": {"path": "f", "patch": ""},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "get_task_graph", "arguments": ["s"]},
            },
        ],
    )
    *schema_failures, not_an_object = resps
    for r in schema_failures:
        assert r["result"]["isError"] is True, r
    assert "unknown field" in resps[0]["result"]["content"][0]["text"]
    assert schema_failures[-1]["result"]["content"][0]["text"] == (
        "arguments.patch must be at least 1 character"
    )
    # Arguments that are no object fail the CallToolRequest schema itself: a protocol error.
    assert not_an_object["error"]["code"] == -32602


def test_apply_patch_runs_verify_after(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _server(tmp_path, run_commands="allow")
    calls: list[str] = []

    def fake_dispatch(name: str, args: dict[str, Any]) -> results.ToolResult:
        calls.append(name)
        if name == "apply_patch":
            return results.PatchResult(path="foo.py", bytes_written=5)
        if name == "run_verify_command":
            return results.ExecResult(
                returncode=0, stdout="", stderr="", duration_s=0.1, exec_failed=False
            )
        raise AssertionError(name)

    monkeypatch.setattr(server._dispatcher, "dispatch", fake_dispatch)
    resps = _roundtrip(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "apply_patch_and_verify",
                    "arguments": {"path": "foo.py", "patch": "diff"},
                },
            }
        ],
    )
    assert calls == ["apply_patch", "run_verify_command"]
    payload = resps[0]["result"]["structuredContent"]
    assert payload["apply"]["bytes_written"] == 5
    assert payload["verify"]["returncode"] == 0


def test_apply_patch_surfaces_tool_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _server(tmp_path, run_commands="allow")

    def fake_dispatch(name: str, args: dict[str, Any]) -> results.ToolResult:
        raise tool_errors.ToolError("patch did not apply")

    monkeypatch.setattr(server._dispatcher, "dispatch", fake_dispatch)
    resps = _roundtrip(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "apply_patch_and_verify",
                    "arguments": {"path": "foo.py", "patch": "diff"},
                },
            }
        ],
    )
    assert resps[0]["result"]["isError"] is True
    assert "patch did not apply" in resps[0]["result"]["content"][0]["text"]


def test_unexecutable_operator_command_surfaces_as_iserror(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unexecutable operator command surfaces as an isError result.

    `OperatorCommandUnexecutableError` is deliberately not a ToolError (the loop aborts a run on
    it), but the MCP server's contract is isError results; letting it escape kills the whole `agent6
    mcp serve` process, and every later client call dies on a broken pipe.
    """
    server = _server(tmp_path, run_commands="allow")

    def fake_dispatch(name: str, args: dict[str, Any]) -> results.ToolResult:
        raise tool_errors.OperatorCommandUnexecutableError(
            "verify command not found on the jail PATH"
        )

    monkeypatch.setattr(server._dispatcher, "dispatch", fake_dispatch)
    resps = _roundtrip(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "run_verify_command", "arguments": {}},
            },
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        ],
    )
    assert resps[0]["result"]["isError"] is True
    assert "jail PATH" in resps[0]["result"]["content"][0]["text"]
    assert resps[1]["id"] == 2  # the server survived and answered the next call


# ---------------------------------------------------------------------------
# Approver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("configured", "isolation", "network", "offered"),
    [
        ("ask", "full", "auto", False),
        ("allow", "none", "auto", True),
        ("deny", "full", "auto", False),
        ("auto", "full", "auto", True),
        ("auto", "full", "listed", True),
        ("auto", "full", "host", False),
        ("auto", "partial", "auto", False),
        ("auto", "none", "auto", False),
    ],
)
def test_no_one_to_ask_withdraws_rather_than_breaks(
    configured: str, isolation: kinds.IsolationLevel, network: str, offered: bool
) -> None:
    """With no one to ask, the asking tools are withdrawn rather than offered and broken.

    There is no human on a JSON-RPC transport, so `ask` cannot be answered; offered,
    run_verify_command and run_in_sandbox fail on every call under the default config, and
    apply_patch_and_verify applies the patch and then errors on verify, leaving the workspace
    changed and the call failed.
    """
    from agent6.config import model as config_model

    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": configured, "network": network},
            "harness": {
                "verify": {"command": ["true"]},
            },
        }
    )
    served = ui_mcp_server._no_one_to_ask(cfg, isolation)
    word = target_policy.resolve_run_commands(served, isolation)
    assert word == ("allow" if offered else "deny")


def _commands_under_auto(
    tmp_path: pathlib.Path, isolation: kinds.IsolationLevel, network: str
) -> tuple[set[str], dict[str, Any]]:
    """Serve under the default `run_commands`; return the tools listed and one command's answer."""
    # The folder is no repository: nothing for `protect_git = "on"` to bind.
    toml = _VALID_TOML.replace('run_commands = "deny"\n', f'network = "{network}"\n')
    toml = toml.replace('protect_git = "on"\n', "")
    path = tmp_path / "agent6.toml"
    path.write_text(toml, encoding="utf-8")
    cfg = config_model.load_config(path)
    assert cfg.sandbox.run_commands == "auto"
    server = ui_mcp_server.MCPServer(
        root=tmp_path, config=cfg, isolation=isolation, stdin=io.BytesIO(), stdout=io.BytesIO()
    )
    try:
        listed, called = _roundtrip(
            server,
            [
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "run_in_sandbox", "arguments": {"argv": ["true"]}},
                },
            ],
        )
    finally:
        server._dispatcher.close()
    return {tool["name"] for tool in listed["result"]["tools"]}, called


@pytest.mark.parametrize("level", ["full", "partial", "none"])
def test_the_descriptions_of_the_command_tools_name_the_resolved_level(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, level: kinds.IsolationLevel
) -> None:
    """They named the jail with all its layers at every level, also at `none`, which has none."""
    prepare = session_runtime.prepare_local_execution

    def unconfined(
        config: config_model.Config, root: pathlib.Path, _isolation: str, **kwargs: Any
    ) -> command_tools.JailAccess:
        return prepare(config, root, "none", **kwargs)

    # No command runs here, and not every host can start the jail of each level.
    monkeypatch.setattr(session_runtime, "prepare_local_execution", unconfined)
    server = ui_mcp_server.MCPServer(
        root=tmp_path,
        config=_config(tmp_path, run_commands="allow"),
        isolation=level,
        stdin=io.BytesIO(),
        stdout=io.BytesIO(),
    )
    under = f"under `sandbox.isolation`, which this server resolved to '{level}'."
    described = _described(server)
    assert described["run_in_sandbox"] == f"Run an arbitrary argv in the workspace {under}"
    assert described["run_verify_command"] == (
        f"Run the workspace's configured verify command {under} The result includes"
        " {command, returncode, stdout, stderr, duration_s, exec_failed}."
    )
    assert "as `run_verify_command` does" in described["apply_patch_and_verify"]
    assert "agent6 jail" not in " ".join(described.values())


def _described(server: ui_mcp_server.MCPServer) -> dict[str, str]:
    (listed,) = _roundtrip(
        server, [{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}]
    )
    return {tool["name"]: tool["description"] for tool in listed["result"]["tools"]}


def test_the_description_of_list_sessions_names_the_fields_of_a_row(tmp_path: pathlib.Path) -> None:
    """It named a manifest field `branch`, which no manifest has."""
    description = _described(_server(tmp_path))["list_sessions"]
    assert description == (
        "List sessions in this repo's state directory. The most recently active groups come"
        " first. Each parent lists its children by number under children. Each row includes the"
        " shared hub fields (status, status_label, status_level, status_detail, mode, task,"
        " usage). The server includes the manifest when it can read it, except for queued"
        " children. Its lineage fields include forked_from_session_id, run_branch, worktree and"
        " base_sha."
    )
    _, lineage = description.rstrip(".").split("Its lineage fields include ")
    fields = set(lineage.replace(" and ", ", ").split(", "))
    assert len(fields) == 4 and fields <= set(manifest.SessionManifest.model_fields)


_WITHDRAWN = (
    "run_in_sandbox is withdrawn: [sandbox].run_commands = 'auto' (no operator answers the MCP"
    " boundary)"
)


def test_serve_under_auto_withholds_the_command_tools_at_partial(tmp_path: pathlib.Path) -> None:
    """Below `full` an `auto` asks, and nobody answers at the MCP boundary."""
    names, called = _commands_under_auto(tmp_path, "partial", "auto")
    assert names == {"get_task_graph", "list_sessions"}
    assert called["error"]["message"] == _WITHDRAWN


@pytest.mark.needs_namespaces
def test_serve_under_auto_withholds_the_command_tools_on_the_host_network(
    tmp_path: pathlib.Path,
) -> None:
    names, called = _commands_under_auto(tmp_path, "full", "host")
    assert names == {"get_task_graph", "list_sessions"}
    assert called["error"]["message"] == _WITHDRAWN


@pytest.mark.needs_namespaces
def test_serve_under_auto_gives_its_client_the_command_tools_at_full(
    tmp_path: pathlib.Path,
) -> None:
    """At `full` with a private network the jail bounds a command, so a call runs unasked."""
    names, called = _commands_under_auto(tmp_path, "full", "auto")
    assert {"run_in_sandbox", "run_verify_command", "apply_patch_and_verify"} <= names
    assert called["result"].get("isError") is not True
    assert called["result"]["structuredContent"]["returncode"] == 0


def test_most_recent_run_id_uses_log_activity_not_name_or_dir_touch(tmp_path: pathlib.Path) -> None:
    # Run ids start with a random adjective-noun, so a name sort is not
    # chronological. Front-ends also write frontend.pid into session dirs, so
    # directory mtime is not chronological either. The newest log activity wins.
    import os

    runs = tmp_path / "sessions" / "runs"
    runs.mkdir(parents=True)
    older = runs / "zzz-older-AAA111"  # alphabetically last
    newer = runs / "aaa-newer-BBB222"  # alphabetically first
    older.mkdir()
    newer.mkdir()
    (older / "logs.jsonl").write_text('{"type":"session.start"}\n', encoding="utf-8")
    (newer / "logs.jsonl").write_text('{"type":"session.start"}\n', encoding="utf-8")
    os.utime(older / "logs.jsonl", (1000, 1000))
    os.utime(newer / "logs.jsonl", (2000, 2000))
    process.register_frontend(older, 12345)
    assert ui_mcp_server._most_recent_session_id(tmp_path) == "aaa-newer-BBB222"


# ---------------------------------------------------------------------------
# Input bounding
# ---------------------------------------------------------------------------


def test_serve_bounds_every_stdin_read(tmp_path: pathlib.Path) -> None:
    """serve() reads with an explicit size bound like the client's mcp_wire.read_loop.

    The old unbounded readline() buffered an entire runaway line into memory BEFORE the 4 MiB check,
    so the cap could not prevent memory exhaustion.
    """
    from agent6.ui import mcp_server as mod

    sizes: list[int | None] = []

    class _RecordingStdin(io.BytesIO):
        @override
        def readline(self, size: int | None = -1) -> bytes:
            sizes.append(size)
            return super().readline(size)

    server = _server(tmp_path)
    msg = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    server._stdin = _RecordingStdin(msg.encode() + b"\n")
    server._stdout = io.BytesIO()
    server.serve()
    assert sizes and all(s == mod._MAX_LINE_BYTES + 1 for s in sizes)


@pytest.mark.parametrize(
    "meta", [None, {protocol.VERSION: "2026-07-28", protocol.CLIENT_CAPABILITIES: {}}]
)
def test_serve_drains_oversized_line_and_recovers(
    tmp_path: pathlib.Path, meta: dict[str, Any] | None
) -> None:
    """One invalid-request response covers the whole line, then the next request is served.

    An unanswered line leaves its client waiting forever, in either era.
    """
    server = _server(tmp_path)
    params = {} if meta is None else {"_meta": meta}
    opening = "initialize" if meta is None else "server/discover"
    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": opening, "params": params}).encode(),
        b"x" * ((4 << 20) + 1),
        json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/list", "params": params}).encode(),
    ]
    server._stdin = io.BytesIO(b"\n".join(lines) + b"\n")
    server._stdout = io.BytesIO()
    server.serve()
    server._stdout.seek(0)
    resps = [json.loads(line) for line in server._stdout.readlines()]
    assert [r["id"] for r in resps] == [1, None, 7]
    assert resps[1]["error"] == {"code": -32600, "message": "request line exceeds 4 MiB"}
    assert "tools" in resps[2]["result"]


def test_list_sessions_skips_husks_like_every_other_listing(tmp_path: pathlib.Path) -> None:
    """A husk is a dir a crash orphaned before any manifest or log.

    Every other listing hides it, `viewmodel.listing` and `sessions list` both filter on
    `is_session_husk`, because "(no logs)" forever is noise, not a session.

    MCP enumerated every directory, so an editor driving agent6 saw sessions the
    CLI and the web hub denied existed.
    """
    runs = paths.state_dir(tmp_path) / "sessions" / "runs"
    (runs / "real-run").mkdir(parents=True)
    (runs / "real-run" / "manifest.json").write_text(
        json.dumps({"user_task": "alpha"}), encoding="utf-8"
    )
    (runs / "husk-run").mkdir(parents=True)  # no manifest, no log, no live worker
    waiting = child_dispatch.ChildRecord(
        session_id="real-run-p1-l1", number=1, task="audit", queue_order=1
    )
    record = child_dispatch.DispatchRecord(
        identity="real-run-p1", source="model", owner="parent", turn=1, base="", children=(waiting,)
    )
    child_dispatch.write_record(runs / "real-run", record.advanced("running"), now=1)
    # A queued child lists only under a live parent.
    process.write_worker_pid(runs / "real-run", os.getpid())

    server = _server(tmp_path)
    resps = _roundtrip(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "list_sessions", "arguments": {}},
            }
        ],
    )
    ids = {s["session_id"] for s in resps[0]["result"]["structuredContent"]["sessions"]}
    assert "real-run" in ids
    assert "husk-run" not in ids, f"MCP listed a husk the other surfaces hide: {ids}"
    (child,) = resps[0]["result"]["structuredContent"]["sessions"][0]["children"]
    assert child["status"] == "queued" and "manifest" not in child


def test_run_server_lets_a_config_fault_reach_the_cli_sorting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`run_server` lets a config fault reach the CLI's sorting.

    A `ConfigError` is already an operator error printed at exit 2, and a bug belongs on the crash
    path (exit 1, traceback saved); catching every exception around the config load pre-empts both.
    """
    from agent6.config import validation
    from agent6.ui import mcp_server
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)
    bad = tmp_path / "bad.toml"
    bad.write_text("[agent6]\nnope = 1\n", encoding="utf-8")
    with pytest.raises(validation.ConfigError):
        mcp_server.run_server((bad,))
    assert entry.cli_main(["--config", str(bad), "mcp", "serve"]) == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "failed to load config" not in err

    def boom(*_a: object, **_k: object) -> object:
        raise RuntimeError("a bug in the loader")

    monkeypatch.setattr(layer, "load_effective", boom)
    with pytest.raises(RuntimeError):
        mcp_server.run_server(())


def test_the_server_runs_commands_through_a_prepared_session(tmp_path: pathlib.Path) -> None:
    """One jail session for the serving session, under the given isolation (D38 g)."""
    server = _server(tmp_path, run_commands="allow")
    try:
        assert server._dispatcher.execution_target is not None
    finally:
        server._dispatcher.close()


def test_a_handler_failure_answers_internal_error_and_keeps_serving(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An exception other than a tool error answers -32603, and the next request is served.

    It escaped `serve`, ending the process and breaking the pipe for every client. The answer
    names no path, type or text from the exception; stderr keeps the detail for the operator.
    The failure is raised inside the dispatcher, whose wrap made it a tool error the client read
    as `failed: /private/secret: permission denied`.
    """
    server = _server(tmp_path, run_commands="allow")

    def broken(
        name: str,
        raw_input: dict[str, Any],
        media_budget: media.AttachmentBudget | None,
        state: mcp_search.State,
    ) -> results.ToolResult:
        raise OSError("/private/secret: permission denied")

    monkeypatch.setattr(server._dispatcher, "_dispatch_inner", broken)
    # A model inside a run reads the failure as before.
    with pytest.raises(tool_errors.ToolError, match=r"^failed: /private/secret"):
        server._dispatcher.dispatch("run_command", {"argv": ["true"]})
    resps = _roundtrip(
        server,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "run_in_sandbox", "arguments": {"argv": ["true"]}},
            },
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        ],
    )
    assert resps == [
        {"jsonrpc": "2.0", "id": 1, "error": {"code": -32603, "message": "internal error"}},
        {"jsonrpc": "2.0", "id": 2, "result": {}},
    ]
    assert "/private/secret" in capsys.readouterr().err


def test_serve_holds_the_workspace_lease_while_it_serves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`mcp serve` held no lease, so `agent6 pack` could write a pack beside its live commands."""
    seen: list[bool] = []

    def serve(self: ui_mcp_server.MCPServer) -> None:
        seen.append(lock.exclude_workspace(tmp_path) is None)  # a pack cannot take it now
        self._dispatcher.close()

    monkeypatch.setattr(ui_mcp_server.MCPServer, "serve", serve)
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "serve.toml"
    cfg.write_text('[sandbox]\nisolation = "none"\n', encoding="utf-8")
    assert ui_mcp_server.run_server((cfg,)) == 0
    assert seen == [True]


def test_serve_runs_git_under_the_config_it_started_with(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `[git]` key changed while `mcp serve` ran reached its git: it read the config again."""
    seen: list[git_policy.GitPolicy] = []
    cfg = tmp_path / "serve.toml"

    def serve(self: ui_mcp_server.MCPServer) -> None:
        cfg.write_text('[sandbox]\nisolation = "none"\n', encoding="utf-8")
        seen.append(git_policy.current_policy())
        self._dispatcher.close()

    monkeypatch.setattr(ui_mcp_server.MCPServer, "serve", serve)
    monkeypatch.chdir(tmp_path)
    cfg.write_text(
        '[sandbox]\nisolation = "none"\n[git]\nrun_repo_drivers = true\n', encoding="utf-8"
    )
    session_setup.defer_git_ops_policy(tmp_path, (cfg,))  # as `agent6` does for every command
    assert ui_mcp_server.run_server((cfg,)) == 0
    # The policy also carries the config's git jails for a recorded checkout.
    assert [dataclasses.replace(policy, jail=None) for policy in seen] == [
        git_policy.GitPolicy(honor_repo_drivers=True)
    ]
    assert all(policy.jail is not None for policy in seen)


def test_serve_refuses_while_pack_writes_the_checkout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A server cannot start its commands under a pack being written."""
    writing = lock.exclude_workspace(tmp_path)
    assert writing is not None
    monkeypatch.chdir(tmp_path)
    try:
        assert ui_mcp_server.run_server(()) == 2
    finally:
        lock.release_single_writer(writing)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        f"REFUSING: agent6 pack is writing {tmp_path}; wait for it to finish, then start again.\n"
    )


@pytest.mark.parametrize(
    ("at", "protect"),
    [
        *((at, word) for at in (".git", ".git/objects") for word in ("auto", "off", "on")),
        (".", "auto"),
        (".", "on"),
    ],
)
def test_serve_refuses_a_write_grant_reaching_the_git_dir_of_a_linked_worktree(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    protect: str,
    at: str,
) -> None:
    """`agent6 run` refused the grant, and `mcp serve` gave it to its client's commands."""

    def started(**_kwargs: object) -> None:
        pytest.fail("the server started")

    monkeypatch.setattr(ui_mcp_server, "MCPServer", started)
    monkeypatch.setattr(policy, "HOST_TMP", tmp_path / "host-tmp")
    repo, checkout = linked_worktree_env.linked_worktree(tmp_path)
    monkeypatch.chdir(checkout)
    level = "full" if at == "." else "none"
    if level == "full":
        monkeypatch.setattr(detect, "resolve_isolation", linked_worktree_env.full)
    cfg = tmp_path / "serve.toml"
    cfg.write_text(
        f'[sandbox]\nisolation = "{level}"\nprotect_git = "{protect}"\n'
        f'extra_write_paths = ["{repo / at}"]\n',
        encoding="utf-8",
    )
    assert ui_mcp_server.run_server((cfg,)) == 2
    captured = capsys.readouterr()
    said = (
        linked_worktree_env.covered(repo, protect)
        if at == "."
        else linked_worktree_env.refused(repo / at, repo / ".git")
    )
    assert (captured.out, captured.err) == ("", f"REFUSING: {said}\n")


@pytest.mark.parametrize(
    "call",
    [
        {"name": "run_in_sandbox", "arguments": {"argv": ["true"]}},
        {"name": "run_verify_command", "arguments": {}},
        {"name": "apply_patch_and_verify", "arguments": {"path": "a", "patch": "x"}},
    ],
)
def test_a_tool_that_runs_a_command_sets_aside_a_pack_it_planted(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    call: dict[str, Any],
) -> None:
    """A command the server ran left `.agent6/pack.json`, which a later `unpack` trusted."""
    server = _server(tmp_path, run_commands="allow")
    planted = tmp_path / ".agent6" / "pack.json"

    def plant(_name: str, _args: dict[str, Any]) -> results.ToolResult:
        planted.parent.mkdir(exist_ok=True)
        planted.write_text("{}", encoding="utf-8")
        return results.ExecResult(
            returncode=0, stdout="", stderr="", duration_s=0.0, exec_failed=False
        )

    monkeypatch.setattr(server._dispatcher, "dispatch", plant)
    resps = _roundtrip(
        server, [{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call}]
    )
    assert "error" not in resps[0] and not resps[0]["result"].get("isError")
    assert not planted.exists()
    assert (tmp_path / ".agent6" / "pack.invalid" / "pack.json.invalid").is_file()
    assert f"[agent6] WARNING: found {planted}. " in capsys.readouterr().err
