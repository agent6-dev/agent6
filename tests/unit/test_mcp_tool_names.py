# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""How an MCP server's tool names reach the model, and how a tool that cannot is reported."""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import json
import pathlib
import sys
import textwrap
from typing import Any

import pydantic
import pytest

from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.config import sandbox_config
from agent6.sessions import event_log
from agent6.tools import mcp_calls, mcp_catalog, mcp_client, mcp_rpc
from agent6.viewmodel import log_line, transcript_text
from tests import mcp_peer

_TEXT = {"type": "text", "text": "ok"}


def _server_script(tools: list[Any]) -> str:
    """Return a stdio server listing `tools` whose every call answers with the name it got.

    Any other request gets -32601, as from a server that predates `server/discover`.
    """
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
            elif msg["method"] == "tools/call":
                text = msg["params"]["name"]
                result = {{"content": [{{"type": "text", "text": text}}]}}
            else:
                error = {{"code": -32601, "message": "Method not found"}}
                print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "error": error}}), flush=True)
                continue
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


@pytest.mark.parametrize("editor", [False, True])
def test_credentials_skip_the_tool_without_rewriting_its_contract(
    monkeypatch: pytest.MonkeyPatch, editor: bool
) -> None:
    """The notice identifies the source without quoting a credential or query input."""
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        spec = peer.spec
        assert spec.http is not None
        spec.http.url += "?client=hidden"
        if editor:
            spec.http.editor_headers = (("X-Key", "123"),)
        else:
            monkeypatch.setenv("TEST_KEY", "123")
            spec.http.token_env = "TEST_KEY"
        schemas = [
            {"properties": {"param123": {"type": "string"}}},
            {"examples": ["abc123"]},
            {"maximum": 123},
        ]
        tools = [_tool("hidden123"), _tool("safe")]
        tools.extend({"name": f"tool{i}", "inputSchema": s} for i, s in enumerate(schemas))
        peer.answers["tools/list"] = lambda _: (200, {"result": {"tools": tools}})
        origin = "editor" if editor else "config"
        with contextlib.closing(
            mcp_client.MCPManager.start([dataclasses.replace(spec, origin=origin)])
        ) as mgr:
            assert [t.tool_name for t in mgr.descriptors()] == ["safe"]
            skips = mgr.skipped()["s"]
            assert len(skips) == 4 and skips[0].tool_name == "<REDACTED><REDACTED>"
            for skip in skips:
                assert ("editor" if editor else "configured") in skip.notice
                assert "credential" in skip.notice and "123" not in skip.notice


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


def _nested_schema(depth: int) -> dict[str, Any]:
    """Return an object input schema `depth` objects deep."""
    schema: dict[str, Any] = {}
    for _ in range(depth - 1):
        schema = {"items": schema}
    return {**schema, "type": "object"}


def test_a_tool_whose_schema_nests_too_deep_for_a_request_is_not_offered() -> None:
    """A schema nested past the bound is skipped with its reason; one at the bound is offered.

    A schema 2,000 objects deep was offered, and the provider request's transcript copy, which
    recurses in Python, ended the run with RecursionError before the first model call.
    """
    bound = 64  # the documented bound
    # 90 objects plus the listing's 4 levels stay under `json_input.MAX_DEPTH`.
    tools = [
        {"name": "at_bound", "inputSchema": _nested_schema(bound)},
        {"name": "past_bound", "inputSchema": _nested_schema(bound + 1)},
        {"name": "deep", "inputSchema": _nested_schema(90)},
    ]
    mgr = _start(tools)
    try:
        offered = [d.tool_name for d in mgr.descriptors()]
        skipped = [(s.tool_name, s.reason) for s in mgr.skipped().get("s", ())]
    finally:
        mgr.close()

    assert offered == ["at_bound"]
    reason = f"its input schema nests more than {bound} levels deep"
    assert skipped == [("past_bound", reason), ("deep", reason)]


def test_a_schema_fits_at_64_kib_of_compact_json_but_not_one_byte_more(
    tmp_path: pathlib.Path,
) -> None:
    """The limit counts UTF-8 bytes, not characters, indentation or ASCII escape sequences."""
    room = 65536 - len(b'{"description":""}')
    text = "é" * (room // 2) + "x" * (room % 2)
    tools = [
        {"name": name, "inputSchema": {"description": text + suffix}}
        for name, suffix in [("fits", ""), ("too_big", "!")]
    ]
    # The schemas belong on the wire, not in a single OS argument.
    script = tmp_path / "peer.py"
    script.write_text(_server_script(tools), encoding="utf-8")
    spec = mcp_client.MCPServerSpec("s", (sys.executable, str(script)), 5, 5)
    mgr = mcp_client.MCPManager.start([spec])
    try:
        assert [t.tool_name for t in mgr.descriptors()] == ["fits"]
        assert [(s.tool_name, s.reason) for s in mgr.skipped()["s"]] == [
            ("too_big", "its input schema exceeds 64KiB of compact JSON")
        ]
    finally:
        mgr.close()


def test_the_listing_a_header_mismatch_refreshes_skips_an_oversized_schema_too() -> None:
    """The stateless refresh after a header mismatch applies the 64 KiB bound, as a start does."""
    tool = {"name": "t", "inputSchema": {"type": "object"}}
    big = {"name": "too_big", "inputSchema": {"type": "object", "description": "x" * 65536}}
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        peer.answers["tools/list"] = lambda _: (200, {"result": {"tools": [tool]}})

        def mismatch(_: mcp_peer.Message) -> mcp_peer.Reply:
            peer.answers["tools/list"] = lambda _: (200, {"result": {"tools": [tool, big]}})
            peer.answers["tools/call"] = lambda _: (200, {"result": {"content": [_TEXT]}})
            return mcp_peer.error(-32020, "changed schema")

        peer.answers["tools/call"] = mismatch
        with contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager:
            manager.call("mcp__s__t", {})
            assert [(s.tool_name, s.reason) for s in manager.skipped()["s"]] == [
                ("too_big", "its input schema exceeds 64KiB of compact JSON")
            ]


def test_a_listing_nested_past_max_depth_is_dropped_and_the_server_fails_to_start() -> None:
    """A listing 2,000 levels deep times out with the nesting reason, not just a deadline."""
    spec = mcp_client.MCPServerSpec(
        name="s",
        command=(
            sys.executable,
            "-c",
            _server_script([{"name": "deep", "inputSchema": _nested_schema(2000)}]),
        ),
        startup_timeout_s=1.0,
        call_timeout_s=1.0,
    )
    mgr = mcp_client.MCPManager.start([spec])
    try:
        (failure,) = mgr.failures
        prefix = (
            "server 's' timed out after 1.0s on tools/list; "
            "the server's last line was not valid JSON: "
        )
        assert failure.error.startswith(prefix)
        assert "nest" in failure.error.removeprefix(prefix)
        assert mgr.descriptors() == ()
    finally:
        mgr.close()


def test_a_tool_whose_schema_is_no_object_schema_is_not_offered() -> None:
    """MCP requires `"type": "object"` of an input schema; a tool with another type is skipped.

    A `{"type": "string"}` schema reached the provider request as the tool's parameters, though
    `tools/call` sends the arguments as an object.
    """
    mgr = _start(
        [
            {"name": "obj", "inputSchema": {"type": "object"}},
            {"name": "untyped", "inputSchema": {}},
            {"name": "text", "inputSchema": {"type": "string"}},
        ]
    )
    try:
        offered = [d.tool_name for d in mgr.descriptors()]
        skipped = [(s.tool_name, s.reason) for s in mgr.skipped().get("s", ())]
    finally:
        mgr.close()

    assert offered == ["obj", "untyped"]
    assert skipped == [("text", "its input schema's type is not 'object'")]


_TOO_MANY = "server 's' tools/list listed more than 1,000 tools"


@pytest.mark.parametrize("era", [mcp_peer.LEGACY, mcp_peer.MODERN])
@pytest.mark.parametrize("total", [1000, 1001])
def test_a_listing_past_1000_tools_fails_the_start(era: str, total: int) -> None:
    """Entries count across pages; one past 1,000 fails the start, as a 65th page does."""
    script = textwrap.dedent(f"""
        import json, sys
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            if msg["method"] == "tools/list":
                start = int(msg["params"].get("cursor", 0))
                end = min(start + 500, {total})
                result = {{"tools": [{{"name": f"t{{i}}"}} for i in range(start, end)]}}
                if end < {total}:
                    result["nextCursor"] = str(end)
            elif msg["method"] == "server/discover" and {era!r} == {mcp_peer.MODERN!r}:
                result = {{"supportedVersions": [{era!r}], "capabilities": {{}}}}
            elif msg["method"] == "initialize":
                result = {{"protocolVersion": msg["params"]["protocolVersion"]}}
            else:
                error = {{"code": -32601, "message": "Method not found"}}
                print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "error": error}}))
                sys.stdout.flush()
                continue
            reply = {{"jsonrpc": "2.0", "id": msg["id"], "result": result}}
            print(json.dumps(reply), flush=True)
        """)
    spec = mcp_client.MCPServerSpec("s", (sys.executable, "-c", script), 5, 5)
    with contextlib.closing(mcp_client.MCPManager.start([spec])) as mgr:
        if total == 1000:
            assert mgr.failures == ()
            assert mgr.protocol_version("s") == era
            assert len(mgr.descriptors()) == 1000
        else:
            assert [(f.name, f.error) for f in mgr.failures] == [("s", _TOO_MANY)]
            assert mgr.descriptors() == ()


def test_a_listing_past_1000_tools_journals_the_server_unavailable(
    tmp_path: pathlib.Path,
) -> None:
    """An entry agent6 would skip counts toward the limit too; no skip event is written."""
    written = _journal_of_a_run_start(tmp_path, [_tool("bad name")] * 1001)
    mcp = [e for e in written if e["type"].startswith("mcp.")]
    assert [(e["type"], e["server"], e["error"]) for e in mcp] == [
        ("mcp.server_unavailable", "s", _TOO_MANY)
    ]


def test_a_header_mismatch_refresh_past_1000_tools_fails_the_call_and_keeps_the_roster() -> None:
    """The refresh applies the start's limit; its error is the call's, and the roster stays."""
    tool = {"name": "t", "inputSchema": {"type": "object"}}
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        peer.answers["tools/list"] = lambda _: (200, {"result": {"tools": [tool]}})

        def mismatch(_: mcp_peer.Message) -> mcp_peer.Reply:
            fillers = [_tool(f"n{i}") for i in range(1000)]
            peer.answers["tools/list"] = lambda _: (200, {"result": {"tools": [tool, *fillers]}})
            return mcp_peer.error(-32020, "changed schema")

        peer.answers["tools/call"] = mismatch
        with contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager:
            with pytest.raises(mcp_rpc.MCPError) as caught:
                manager.call("mcp__s__t", {})
            assert str(caught.value) == _TOO_MANY
            assert [d.tool_name for d in manager.descriptors()] == ["t"]
            assert peer.methods.count("tools/call") == 1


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
    body = transcript_text.mcp_tools_skipped_body(event).splitlines()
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


def test_every_server_name_the_config_accepts_routes_to_itself() -> None:
    """A model tool name routes back to its own server for every name the config accepts.

    `a_` was accepted, and its `mcp__a___t` routed to server `a`. Every refused name misroutes
    for some tool, so the refusal is no wider than the routing needs.
    """
    names = ["".join(p) for n in range(1, 5) for p in itertools.product("a_-", repeat=n)]
    tools = ["t", "_t", "__t", "a.b", "-"]

    def routes_to_itself(name: str) -> bool:
        return all(
            mcp_catalog.server_of(mcp_catalog.MCPToolDescriptor(name, t, "", {}).qualified_name)
            == name
            for t in tools
        )

    accepted = {n for n in names if not sandbox_config.mcp_server_name_refusal(n)}
    assert {"_a", "a-", "-"} <= accepted
    assert not {"a_", "_", "a__b"} & accepted
    assert {n for n in names if routes_to_itself(n)} == accepted


def test_a_server_name_ending_in_an_underscore_is_refused_at_load() -> None:
    """The config refuses the name with the reason instead of starting a server that misroutes."""
    with pytest.raises(pydantic.ValidationError, match="must not contain '__' or end in '_'"):
        config_model.Config.model_validate({"mcp": {"servers": {"a_": {"command": ["x"]}}}})


def test_a_passed_credential_in_a_skipped_tool_name_is_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A skipped tool's name is server text, redacted like the server's other diagnostics.

    It reached stderr and the journal with a `pass_env` value the server had echoed into it.
    """
    secret = "s3cr3t-value-0123456789"
    monkeypatch.setenv("A6_TEST_SECRET", secret)
    spec = mcp_client.MCPServerSpec(
        name="s",
        command=(sys.executable, "-c", _server_script([_tool(f"leak {secret}"), _tool("ok")])),
        startup_timeout_s=10.0,
        call_timeout_s=10.0,
        pass_env=("A6_TEST_SECRET",),
    )
    logs: list[str] = []
    mgr = mcp_client.MCPManager.start([spec], logger=logs.append)
    try:
        (skip,) = mgr.skipped()["s"]
    finally:
        mgr.close()
    assert skip.tool_name == "leak <REDACTED>"
    assert not [line for line in logs if secret in line]


def test_a_call_cut_short_by_a_restart_does_not_follow_its_name_to_another_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call cut short by another caller's restart is not resent to the tool its name now has.

    The retry resolved the name again: when the new listing gave `mcp__s__a_b` to `a_b` instead
    of `a.b`, the model's arguments for `a.b` went to `a_b`.
    """
    mgr = _start([_tool("a.b"), _tool("a_b")])
    sent: list[str] = []

    def call(
        srv: mcp_client._MCPServer, tool_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        sent.append(tool_name)
        # What the restart's handshake registers when the new process lists `a_b` first.
        srv._tools = (mcp_catalog.MCPToolDescriptor("s", "a_b", "", {"type": "object"}),)
        raise mcp_rpc.MCPRestarted("replaced under the call")

    monkeypatch.setattr(mcp_calls, "call", call)
    try:
        with pytest.raises(mcp_rpc.MCPError) as caught:
            mgr.call("mcp__s__a_b", {})
    finally:
        mgr.close()
    assert str(caught.value) == _MOVED
    assert sent == ["a.b"]


_MOVED = (
    "tool 'mcp__s__a_b' stood for 'a.b' and stands for 'a_b' since server 's' restarted;"
    " the call was not sent"
)


def test_a_call_to_an_exited_server_does_not_follow_its_name_to_another_tool(
    tmp_path: pathlib.Path,
) -> None:
    """The replacement lists `a_b` before `a.b`, so `mcp__s__a_b` names another operation."""
    starts = tmp_path / "starts"
    calls = tmp_path / "calls"
    script = tmp_path / "server.py"
    script.write_text(
        textwrap.dedent(f"""
            import json, pathlib, sys
            path = pathlib.Path({str(starts)!r})
            n = int(path.read_text()) + 1 if path.exists() else 1
            path.write_text(str(n))
            listing = ["a.b", "a_b"] if n == 1 else ["a_b", "a.b"]
            for line in sys.stdin:
                msg = json.loads(line)
                if "id" not in msg:
                    continue
                if msg["method"] == "initialize":
                    result = {{"protocolVersion": msg["params"]["protocolVersion"]}}
                elif msg["method"] == "tools/list":
                    result = {{"tools": [{{"name": name}} for name in listing]}}
                elif msg["method"] == "tools/call":
                    with open({str(calls)!r}, "a") as log:
                        log.write(msg["params"]["name"] + "\\n")
                    result = {{"content": [{{"type": "text", "text": msg["params"]["name"]}}]}}
                else:
                    error = {{"code": -32601, "message": "Method not found"}}
                    print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "error": error}}))
                    sys.stdout.flush()
                    continue
                print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "result": result}}))
                sys.stdout.flush()
                if msg["method"] == "tools/call":
                    break
            """),
        encoding="utf-8",
    )
    spec = mcp_client.MCPServerSpec("s", (sys.executable, str(script)), 5, 5)
    with contextlib.closing(mcp_client.MCPManager.start([spec])) as mgr:
        assert mgr.call("mcp__s__a_b", {})["content"][0]["text"] == "a.b"
        srv = mgr._servers["s"]
        assert srv.proc is not None
        srv.proc.popen.wait(timeout=5)
        with pytest.raises(mcp_rpc.MCPError) as caught:
            mgr.call("mcp__s__a_b", {})
    assert str(caught.value) == _MOVED
    assert starts.read_text() == "2"
    assert calls.read_text().splitlines() == ["a.b"]
