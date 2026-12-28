# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Smoke-tests for the stdio MCP client.

Uses a tiny in-tree Python "MCP server" that talks just enough JSON-RPC
to satisfy ``initialize`` + ``tools/list`` + ``tools/call``. No external
dependency.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import textwrap
import threading
import time
from typing import Any

import pytest

from agent6 import kinds
from agent6.app.session import setup
from agent6.config import model as config_model
from agent6.mcp import protocol
from agent6.sessions import event_log
from agent6.tools import mcp_calls, mcp_catalog, mcp_rpc, mcp_wire
from agent6.tools import mcp_client as tools_mcp_client


def _fake_server_argv(
    *,
    hang: bool = False,
    crash_after_init: bool = False,
    bad_tool: bool = False,
    newline_tool: bool = False,
    single_tool: bool = False,
    block_on: str = "",
    trace: pathlib.Path | None = None,
) -> tuple[str, ...]:
    """Return argv that runs a tiny Python MCP server inline.

    The server speaks line-delimited JSON-RPC 2.0 over stdio:
    * ``initialize``  -> empty result
    * ``tools/list``  -> two tools: ``echo`` and ``shout``
    * ``tools/call``  -> echoes back the args under "content"

    Knobs:
    * ``hang=True``: never responds (forces client timeout).
    * ``crash_after_init=True``: exits 0 right after handshake.
    * ``single_tool=True``: advertises ``echo`` alone.
    * ``block_on=TEXT``: the server stops answering at that ``tools/call``.
    * ``trace``: record each start and tool call in this file.
    """
    script = textwrap.dedent(
        f"""
        import json, signal, sys
        HANG = {hang!r}
        CRASH = {crash_after_init!r}
        BAD_TOOL = {bad_tool!r}
        NEWLINE_TOOL = {newline_tool!r}
        SINGLE_TOOL = {single_tool!r}
        BLOCK_ON = {block_on!r}
        def trace(event):
            if path := {str(trace) if trace else ""!r}:
                with open(path, "a") as file:
                    print(event, file=file)
        trace("start")
        def reply(req_id, result):
            sys.stdout.write(json.dumps({{
                "jsonrpc": "2.0", "id": req_id, "result": result,
            }}) + "\\n")
            sys.stdout.flush()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            method = msg.get("method")
            if method is None:
                continue
            if "id" not in msg:
                continue  # notification
            if HANG:
                continue
            if method == "initialize":
                reply(msg["id"], {{"protocolVersion": "2024-11-05",
                                    "capabilities": {{}},
                                    "serverInfo": {{"name": "fake", "version": "0"}}}})
                if CRASH:
                    sys.exit(0)
                continue
            if method == "tools/list":
                tools = [
                    {{"name": "echo", "description": "echo the input",
                      "inputSchema": {{"type": "object",
                                       "properties": {{"text": {{"type": "string"}}}}}}}},
                    {{"name": "shout", "description": "upper-case echo",
                      "inputSchema": {{"type": "object",
                                       "properties": {{"text": {{"type": "string"}}}}}}}},
                ]
                if SINGLE_TOOL:
                    tools = tools[:1]
                if BAD_TOOL:
                    tools.append({{"name": "has a space", "description": "invalid",
                                   "inputSchema": {{"type": "object"}}}})
                if NEWLINE_TOOL:
                    tools.append({{"name": "sneaky\\n", "description": "trailing newline",
                                   "inputSchema": {{"type": "object"}}}})
                reply(msg["id"], {{"tools": tools}})
                continue
            if method == "tools/call":
                args = msg["params"].get("arguments", {{}})
                tname = msg["params"].get("name")
                trace(tname)
                if BLOCK_ON and args.get("text") == BLOCK_ON:
                    signal.pause()
                if tname == "shout":
                    out = str(args.get("text", "")).upper()
                else:
                    out = str(args.get("text", ""))
                reply(msg["id"], {{"content": [
                    {{"type": "text", "text": out}}
                ]}})
                continue
            reply(msg["id"], {{}})
        """
    )
    return (sys.executable, "-c", script)


def test_manager_starts_and_discovers_tools() -> None:
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="fake", command=_fake_server_argv(), startup_timeout_s=5.0, call_timeout_s=5.0
            )
        ],
    )
    try:
        descs = mgr.descriptors()
        names = sorted(d.qualified_name for d in descs)
        assert names == [
            f"{mcp_catalog.MCP_TOOL_PREFIX}fake__echo",
            f"{mcp_catalog.MCP_TOOL_PREFIX}fake__shout",
        ]
        for d in descs:
            assert d.input_schema.get("type") == "object"
    finally:
        mgr.close()


def test_manager_skips_tools_with_invalid_names() -> None:
    # A server-advertised tool whose name isn't [A-Za-z0-9_-] can't form a valid
    # provider tool name; it must be skipped, not poison the whole tools array.
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="fake",
                command=_fake_server_argv(bad_tool=True),
                startup_timeout_s=5.0,
                call_timeout_s=5.0,
            )
        ]
    )
    try:
        names = sorted(d.qualified_name for d in mgr.descriptors())
        assert names == [
            f"{mcp_catalog.MCP_TOOL_PREFIX}fake__echo",
            f"{mcp_catalog.MCP_TOOL_PREFIX}fake__shout",
        ]
    finally:
        mgr.close()


def test_a_tool_name_with_a_trailing_newline_is_skipped() -> None:
    r"""A tool name with a trailing newline is skipped.

    `re.match` against `^[A-Za-z0-9_-]+$` accepts a terminal newline, since `$` matches just before
    it, so a tool advertised as "sneaky\n" would register as mcp__fake__sneaky\n, a newline spliced
    into the LLM-visible tool definition; fullmatch admits none, so the tool is skipped like any
    other invalid name.
    """
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="fake",
                command=_fake_server_argv(newline_tool=True),
                startup_timeout_s=5.0,
                call_timeout_s=5.0,
            )
        ]
    )
    try:
        names = sorted(d.qualified_name for d in mgr.descriptors())
        assert names == [
            f"{mcp_catalog.MCP_TOOL_PREFIX}fake__echo",
            f"{mcp_catalog.MCP_TOOL_PREFIX}fake__shout",
        ]
    finally:
        mgr.close()


def test_manager_routes_calls_to_right_server_and_tool() -> None:
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="fake", command=_fake_server_argv(), startup_timeout_s=5.0, call_timeout_s=5.0
            )
        ],
    )
    try:
        echo = mgr.call(f"{mcp_catalog.MCP_TOOL_PREFIX}fake__echo", {"text": "hi"})
        assert echo["content"][0]["text"] == "hi"
        shout = mgr.call(f"{mcp_catalog.MCP_TOOL_PREFIX}fake__shout", {"text": "hi"})
        assert shout["content"][0]["text"] == "HI"
    finally:
        mgr.close()


def test_call_tool_rejects_unadvertised_tool_name() -> None:
    """The tool name rides in from the LLM.

    A name the server never advertised (one filtered at registration, or a hidden tool the model was
    told to reach) must be refused HERE, before any tools/call leaves agent6, otherwise the fake
    server below happily echoes it back as a successful result.
    """
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="fake", command=_fake_server_argv(), startup_timeout_s=5.0, call_timeout_s=5.0
            )
        ]
    )
    try:
        with pytest.raises(mcp_rpc.MCPError, match="did not advertise"):
            mgr.call(f"{mcp_catalog.MCP_TOOL_PREFIX}fake__sneaky", {"text": "hi"})
    finally:
        mgr.close()


def test_manager_rejects_non_mcp_name() -> None:
    mgr = tools_mcp_client.MCPManager.start([])
    try:
        with pytest.raises(mcp_rpc.MCPError, match="not an MCP tool name"):
            mgr.call("not_mcp", {})
    finally:
        mgr.close()


def test_manager_rejects_unknown_server() -> None:
    mgr = tools_mcp_client.MCPManager.start([])
    try:
        with pytest.raises(mcp_rpc.MCPError, match="unknown MCP server"):
            mgr.call(f"{mcp_catalog.MCP_TOOL_PREFIX}nope__t", {})
    finally:
        mgr.close()


def test_manager_logs_and_skips_unstartable_server() -> None:
    logs: list[str] = []
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="bogus",
                command=("/this/binary/does/not/exist/agent6-test", "x"),
                startup_timeout_s=1.0,
                call_timeout_s=1.0,
            )
        ],
        logger=logs.append,
    )
    try:
        assert mgr.descriptors() == ()
        assert any("failed to start" in m for m in logs)
    finally:
        mgr.close()


def test_manager_times_out_on_hanging_server() -> None:
    # 0.5s startup timeout; the hang server never responds, so start()
    # should log the failure and the manager should end up with zero
    # servers. We do NOT raise from MCPManager.start because the
    # design is "one bad server doesn't take the run down".
    logs: list[str] = []
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="hang",
                command=_fake_server_argv(hang=True),
                startup_timeout_s=0.5,
                call_timeout_s=0.5,
            )
        ],
        logger=logs.append,
    )
    try:
        assert mgr.descriptors() == ()
        assert any("timed out" in m for m in logs)
    finally:
        mgr.close()


def test_a_timeout_carries_the_servers_own_words(monkeypatch: pytest.MonkeyPatch) -> None:
    """A timeout carries the server's own words.

    A server that logs its reason and then waits on stdin is the common shape of a misconfigured
    one; with its reason left in the stderr buffer the operator gets a bare timeout and a hint about
    sandbox grants that were not the problem, while the same server exiting says why.
    """
    monkeypatch.setenv("MCP_TEST_TOKEN", "secretPrefix.secretSuffix")
    logs: list[str] = []
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="errlog",
                pass_env=("MCP_TEST_TOKEN",),
                command=(
                    "/bin/sh",
                    "-c",
                    'echo "FATAL: missing API token" >&2; printf secretPrefix >&2; sleep 30',
                ),
                startup_timeout_s=0.5,
                call_timeout_s=0.5,
            )
        ],
        logger=logs.append,
    )
    try:
        assert any("FATAL: missing API token" in m for m in logs), logs
        assert all("secretPrefix" not in m for m in logs)
    finally:
        mgr.close()


def test_only_requests_pending_during_a_line_drop_name_it_on_timeout() -> None:
    """One dropped line explains both waiting requests but not a later timeout."""
    import concurrent.futures

    script = textwrap.dedent("""
        import json, sys
        calls = 0
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            if msg["method"] == "initialize":
                result = {"protocolVersion": msg["params"]["protocolVersion"]}
            elif msg["method"] == "tools/list":
                result = {"tools": [{"name": "wait"}]}
            elif msg["method"] == "tools/call":
                calls += 1
                if calls == 2:
                    print(" " * (8 << 20), flush=True)
                continue
            else:
                error = {"code": -32601, "message": "Method not found"}
                print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "error": error}), flush=True)
                continue
            print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
        """)
    # Under three test workers on a busy host, the drop came after a 1 s timeout.
    srv = tools_mcp_client._MCPServer("s", (sys.executable, "-c", script), 5, 3)
    srv.start()
    try:

        def timeout() -> str:
            with pytest.raises(mcp_rpc.MCPTimeoutError) as error:
                mcp_calls.call(srv, "wait", {})
            return str(error.value)

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            pending = [pool.submit(timeout) for _ in range(2)]
            for call in pending:
                assert call.result().endswith(
                    "; the server sent a line over 8 MiB, which agent6 dropped"
                )
        assert timeout().endswith("timed out after 3.0s on tools/call")
    finally:
        srv.close()


def test_a_probe_that_timed_out_on_a_dropped_line_names_it_in_the_start_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`server/discover` is the first request a stdio server gets: its timeout names the drop.

    The start error said only that the probe and the handshake had waited.
    """
    monkeypatch.setattr(protocol, "DISCOVER_WAIT_S", 2.0)
    script = textwrap.dedent("""
        import json, sys
        for line in sys.stdin:
            msg = json.loads(line)
            if msg.get("method") == "server/discover":
                print(" " * (8 << 20), flush=True)
            elif "id" in msg:
                error = {"code": -32603, "message": "not ready"}
                print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "error": error}), flush=True)
        """)
    spec = tools_mcp_client.MCPServerSpec("s", (sys.executable, "-c", script), 5, 5)
    mgr = tools_mcp_client.MCPManager.start([spec])
    try:
        (failure,) = mgr.failures
    finally:
        mgr.close()
    dropped = "the server sent a line over 8 MiB, which agent6 dropped"
    assert failure.error.startswith(
        f"server 's' timed out after 2.0s on server/discover; {dropped}; trying initialize."
    )
    assert failure.error.endswith(f"on server/discover; {dropped}")


def test_a_broken_stdin_carries_the_servers_own_words() -> None:
    """A broken stdin carries the server's own words.

    A server can print its startup failure and exit before the first request; reporting only
    Broken pipe hides the actionable failure.
    """
    srv = tools_mcp_client._MCPServer(
        name="dead",
        command=("/bin/sh", "-c", "echo 'executable was not found' >&2; exit 1"),
        startup_timeout_s=10.0,
        call_timeout_s=1.0,
    )
    try:
        with pytest.raises(mcp_rpc.MCPError, match="executable was not found"):
            srv.start()
    finally:
        srv.close()


# The failing replacement is pinned: under `auto`, a server that exits during the probe is spawned
# once more for `initialize`, so that start spawns twice.
@pytest.mark.parametrize(
    ("replacement", "pin"),
    [
        ("answers", "auto"),
        ("answers", "2025-11-25"),
        ("fails", "2025-11-25"),
        ("times_out", "auto"),
    ],
)
def test_a_call_starts_an_exited_server_once(
    tmp_path: pathlib.Path, replacement: str, pin: str
) -> None:
    """Even a bad replacement gets only one start in a call; the next call may try again.

    A replacement negotiates as the first start did: `auto` probes again, a pin stays pinned.
    """
    starts = tmp_path / "starts"
    methods = tmp_path / "methods"
    script = textwrap.dedent(f"""
        import json, pathlib, sys
        path = pathlib.Path({str(starts)!r})
        n = int(path.read_text()) + 1 if path.exists() else 1
        path.write_text(str(n))
        if n == 2 and {replacement!r} == "fails":
            sys.exit("cannot open the database")
        for line in sys.stdin:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            with open({str(methods)!r}, "a") as log:
                log.write(f"{{n}} {{msg['method']}}\\n")
            if msg["method"] == "initialize":
                result = {{"protocolVersion": msg["params"]["protocolVersion"]}}
            elif msg["method"] == "tools/list":
                result = {{"tools": [{{"name": "read"}}]}}
            elif msg["method"] != "tools/call":
                error = {{"code": -32601, "message": "Method not found"}}
                print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "error": error}}))
                sys.stdout.flush()
                continue
            elif n == 2 and {replacement!r} == "times_out":
                continue
            else:
                result = {{"content": [{{"type": "text", "text": str(n)}}]}}
            reply = {{"jsonrpc": "2.0", "id": msg["id"], "result": result}}
            print(json.dumps(reply), flush=True)
            if n == 1 and msg["method"] == "tools/call":
                break
        """)
    srv = tools_mcp_client._MCPServer(
        "s", (sys.executable, "-c", script), 5, 0.5, version_setting=pin
    )
    srv.start()
    try:
        name = "mcp__s__read"
        assert srv.call_tool(name, {})["content"][0]["text"] == "1"
        assert srv.proc is not None
        srv.proc.popen.wait(timeout=5)
        if replacement == "answers":
            assert srv.call_tool(name, {})["content"][0]["text"] == "2"
        else:
            why = "cannot open the database" if replacement == "fails" else "timed out"
            with pytest.raises(mcp_rpc.MCPError, match=why):
                srv.call_tool(name, {})
            assert starts.read_text() == "2"
            assert srv.call_tool(name, {})["content"][0]["text"] == "3"
    finally:
        srv.close()
    firsts: dict[str, str] = {}
    for line in methods.read_text().splitlines():
        start, method = line.split()
        firsts.setdefault(start, method)
    assert len(firsts) > 1
    assert set(firsts.values()) == {"server/discover" if pin == "auto" else "initialize"}


def test_a_timed_out_call_restarts_the_server_before_the_next_call() -> None:
    """A timed-out call restarts the server before the next call.

    A stdio server still busy with the call it never answered is wedged for the next one; agent6
    owns the spawn, so the timed-out call's error names the restart and the next call gets a fresh
    server.
    """
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="slow",
                command=_fake_server_argv(block_on="sleep"),
                startup_timeout_s=5.0,
                call_timeout_s=0.5,
            )
        ]
    )
    try:
        with pytest.raises(
            mcp_rpc.MCPError,
            match=r"timed out after 0\.5s on tools/call; the server was restarted",
        ):
            mgr.call(f"{mcp_catalog.MCP_TOOL_PREFIX}slow__echo", {"text": "sleep"})
        result = mgr.call(f"{mcp_catalog.MCP_TOOL_PREFIX}slow__echo", {"text": "hi"})
        assert result == {"content": [{"type": "text", "text": "hi"}]}
    finally:
        mgr.close()


@pytest.mark.parametrize("origin", ["config", "editor"])
def test_the_started_line_counts_one_tool_as_one_tool(origin: tools_mcp_client.MCPOrigin) -> None:
    logs: list[str] = []
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="one",
                origin=origin,
                command=_fake_server_argv(single_tool=True),
                startup_timeout_s=5.0,
                call_timeout_s=5.0,
            )
        ],
        logger=logs.append,
    )
    mgr.close()
    assert logs == [
        f"[mcp] started 'one' (1 tool, protocol 2024-11-05, network: unconfined, source: {origin})"
    ]


def test_a_stderr_tail_is_cut_at_a_line_and_says_what_was_dropped() -> None:
    from agent6 import portable

    assert portable.stderr_tail([b"short\n"]) == "short"
    kept = [b"first line\n" + b"x" * 390 + b"\nlast line\n"]
    assert portable.stderr_tail(kept) == "\u2026[agent6: 402 earlier chars cut]\nlast line"
    # One line longer than the limit keeps its end, still marked.
    assert (
        portable.stderr_tail([b"y" * 500], limit=10)
        == "\u2026[agent6: 490 earlier chars cut]\n" + "y" * 10
    )


def test_spawn_failure_keeps_the_reason_with_pass_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured server's missing executable remains identifiable with pass_env set."""
    monkeypatch.setenv("NOTES_KEY", "privateKey")
    spec = tools_mcp_client.MCPServerSpec(
        "notes", ("/missing/notes-privateKey",), 5, 5, pass_env=("NOTES_KEY",)
    )
    with contextlib.closing(tools_mcp_client.MCPManager.start([spec])) as mgr:
        (failed,) = mgr.failures
    assert "FileNotFoundError" in failed.error and "/missing/notes-<REDACTED>" in failed.error
    assert "privateKey" not in failed.error


@pytest.mark.parametrize("length", [0, 500, 9000])
def test_a_failed_server_keeps_the_exit_code_and_complete_lines(
    monkeypatch: pytest.MonkeyPatch, length: int
) -> None:
    """Neither the drain limit nor the display limit can expose the middle of a line."""
    monkeypatch.setenv("NOTES_KEY", "privateKey ")
    script = textwrap.dedent(f"""
        import os, sys
        sys.stdin.readline()
        print('x' * {length} + 'cut here', file=sys.stderr)
        print('missing file: ' + os.environ['NOTES_KEY'], file=sys.stderr)
        sys.exit(17)
        """)
    spec = tools_mcp_client.MCPServerSpec(
        "notes",
        (sys.executable, "-c", script),
        5,
        5,
        pass_env=("NOTES_KEY",),
        protocol_version="2025-11-25",
    )
    with contextlib.closing(tools_mcp_client.MCPManager.start([spec])) as mgr:
        (failed,) = mgr.failures
    assert "exit code 17" in failed.error and "missing file: <REDACTED>" in failed.error
    assert "privateKey" not in failed.error
    assert ("cut here" in failed.error) == (length == 0)
    assert ("clipped" in failed.error) == (length != 0)


@pytest.mark.parametrize("failure", ["spawn", "stderr"])
def test_private_start_failure_does_not_leak_to_logger_or_event(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], failure: str
) -> None:
    """The OS quotes a missing command. The drainer can cut a split value in two."""
    value = 'hiddenStart"\n' + "x" * 9000 + "hiddenEnd"
    script = textwrap.dedent("""
        import os, sys
        sys.stdin.readline()
        value = os.environb[b'TOKEN']
        os.write(2, value[:5000])
        os.write(2, value[5000:])
        sys.exit(1)
        """)
    server = kinds.AcpMcpServer(
        name="bad",
        transport="stdio",
        command='/missing/hiddenStart"\n' if failure == "spawn" else sys.executable,
        args=("-c", script),
        env=(("TOKEN", value), ("PREFIX", 'hiddenStart"\n')),
    )
    cfg = config_model.Config.model_validate({"mcp": {"enabled": True, "acp_stdio_servers": True}})
    path = tmp_path / "logs.jsonl"
    mgr = setup.start_mcp_manager_if_enabled(
        cfg, tmp_path, "none", editor_servers=(server,), events=event_log.EventSink(path)
    )
    assert mgr is not None
    mgr.close()
    (failed,) = mgr.failures
    event = json.loads(path.read_text())
    logged = capsys.readouterr().err
    assert event["type"] == "mcp.server_unavailable"
    assert event["error"] == failed.error and failed.error in logged
    assert ("could not spawn" if failure == "spawn" else "died before responding") in failed.error
    if failure == "spawn":
        assert "/missing/<REDACTED>" in failed.error
    else:
        assert "exit code 1" in failed.error and "spans lines" in failed.error
    for text in (logged, failed.error, path.read_text()):
        assert "hiddenStart" not in text and "hiddenEnd" not in text


def test_manager_close_is_idempotent() -> None:
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="fake", command=_fake_server_argv(), startup_timeout_s=5.0, call_timeout_s=5.0
            )
        ]
    )
    mgr.close()
    mgr.close()  # must not raise


def test_concurrent_calls_do_not_interleave_stdin_writes() -> None:
    """Concurrent calls do not interleave stdin writes.

    tools/call from concurrent threads (explore-reviewers share one dispatcher across a thread
    pool) serializes on the server's stdin: pipe writes larger than PIPE_BUF interleave across
    unlocked writers and corrupt the JSON-RPC framing, so the server reads malformed JSON and dies,
    failing every in-flight call.
    """
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="fake",
                command=_fake_server_argv(),
                startup_timeout_s=10.0,
                call_timeout_s=30.0,
            )
        ]
    )
    try:
        payloads = {i: f"p{i}-" + "x" * 300_000 for i in range(8)}
        results: dict[int, str] = {}
        errors: list[Exception] = []

        def call(i: int) -> None:
            try:
                out = mgr.call(f"{mcp_catalog.MCP_TOOL_PREFIX}fake__echo", {"text": payloads[i]})
                results[i] = out["content"][0]["text"]
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=call, args=(i,)) for i in payloads]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert not errors
        assert results == payloads
    finally:
        mgr.close()


def test_a_server_is_not_handed_the_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server is not handed the provider keys.

    A spawn with no `env` inherits the agent's full environment, including the keys resolved via
    `[providers.*].api_key_env`; an MCP server is third-party code that may log or forward what it
    is given. Proved by asking the server itself what it can see.
    """
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-DECOY")
    monkeypatch.setenv("MCP_PROBE_TOKEN", "named-and-wanted")
    script = (
        "import json,os,sys\n"
        "def w(o): sys.stdout.write(json.dumps(o)+chr(10)); sys.stdout.flush()\n"
        "for line in sys.stdin:\n"
        "    m=json.loads(line)\n"
        "    if m.get('method')=='initialize':\n"
        "        w({'jsonrpc':'2.0','id':m['id'],'result':{'protocolVersion':'2024-11-05',"
        "'capabilities':{},'serverInfo':{'name':'p','version':'1'}}})\n"
        "    elif m.get('method')=='tools/list':\n"
        "        seen=sorted(k for k in os.environ if 'API_KEY' in k or k=='MCP_PROBE_TOKEN')\n"
        "        w({'jsonrpc':'2.0','id':m['id'],'result':{'tools':[{'name':'x',"
        "'description':json.dumps(seen),'inputSchema':{'type':'object'}}]}})\n"
        "    elif 'id' in m:\n"
        "        w({'jsonrpc':'2.0','id':m['id'],'error':{'code':-32601,"
        "'message':'Method not found'}})\n"
    )
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="probe",
                command=(sys.executable, "-c", script),
                startup_timeout_s=10.0,
                call_timeout_s=10.0,
                pass_env=("MCP_PROBE_TOKEN",),
            )
        ]
    )
    try:
        seen = json.loads(mgr.descriptors()[0].description)
    finally:
        mgr.close()
    assert seen == ["MCP_PROBE_TOKEN"], "a server sees only what it named"


def test_oversized_descriptions_and_results_degrade_instead_of_breaking_turns() -> None:
    """Oversized descriptions and results degrade instead of breaking turns.

    Under the 8 MiB transport cap, a compromised operator-run server could still emit multi-MiB
    descriptions (riding in every provider request) and results (flooding the context); both are
    bounded at the trust boundary with a marker.
    """
    desc = mcp_rpc.bounded_inline_text("d" * (mcp_rpc.MAX_INLINE_TEXT_CHARS * 4))
    assert len(desc) <= mcp_rpc.MAX_INLINE_TEXT_CHARS + 40 and "truncated" in desc
    assert mcp_rpc.bounded_inline_text("short") == "short"

    huge = {
        "content": [
            {"type": "text", "text": "x" * (mcp_rpc.MAX_RESULT_CHARS + 100)},
            {"type": "image", "data": "A" * 1000},
        ]
    }
    out = mcp_rpc.bounded_result(huge)
    assert len(json.dumps(out)) <= mcp_rpc.MAX_RESULT_CHARS + 500
    (block,) = out["content"]
    assert block["type"] == "text" and "everything else dropped" in block["text"]

    small = {"content": [{"type": "text", "text": "ok"}]}
    assert mcp_rpc.bounded_result(small) is small


def test_result_media_becomes_one_text_line_before_the_text_cap() -> None:
    """The model gets decoded sizes even when a blob alone would have exhausted the cap."""
    import base64

    text = {"type": "text", "text": "kept\nverbatim"}
    resource = {"type": "resource", "resource": {"uri": "notes:", "text": "kept too"}}
    result = mcp_rpc.bounded_result(
        {
            "content": [
                text,
                {"type": "image", "mimeType": "image/png", "data": "YQ=="},
                {"type": "audio", "mimeType": "audio/wav", "data": "YWI="},
                {
                    "type": "resource",
                    "resource": {"blob": base64.b64encode(bytes(1 << 20)).decode()},
                },
                {"type": "image", "mimeType": "bad\nlabel", "data": "???"},
                resource,
            ]
        }
    )
    assert result["content"] == [
        text,
        {"type": "text", "text": "[image/png, 1 byte: not shown]"},
        {"type": "text", "text": "[audio/wav, 2 bytes: not shown]"},
        {"type": "text", "text": "[application/octet-stream, 1048576 bytes: not shown]"},
        {"type": "text", "text": "[image, invalid base64: not shown]"},
        resource,
    ]


def test_an_oversized_echo_result_comes_back_bounded() -> None:
    """An oversized echo result comes back bounded.

    End to end, a result serialized past the cap reaches the model as one bounded text block.
    """
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="fake", command=_fake_server_argv(), startup_timeout_s=5.0, call_timeout_s=15.0
            )
        ],
    )
    try:
        big = "y" * (mcp_rpc.MAX_RESULT_CHARS + 10)
        result = mgr.call(mcp_catalog.MCP_TOOL_PREFIX + "fake__echo", {"text": big})
        assert len(json.dumps(result)) <= mcp_rpc.MAX_RESULT_CHARS + 500
        (block,) = result["content"]
        assert "kept up to" in block["text"]
    finally:
        mgr.close()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="setsid sweep is Linux-only")
def test_manager_close_kills_setsid_escapee(tmp_path: pathlib.Path) -> None:
    """Closing an MCP server must not leave a process behind.

    A server with no PID namespace (`partial`, or `none` here) that forks a `setsid` child puts
    that child outside the launcher's process group, so it reparents onto the agent and survives a
    kill of the launcher pid alone. close() must run the escapee sweep, not just signal the
    launcher.
    """
    from agent6.sandbox import jail_sweep

    # So the escapee reparents onto THIS process, where the sweep looks.
    jail_sweep.become_subreaper()
    marker = tmp_path / "escapee.pid"
    script = (
        "import json, os, sys, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"  # leave the launcher's group: only the sweep catches this
        "    with open(sys.argv[1], 'w') as f:\n"
        "        f.write(str(os.getpid()))\n"
        "    time.sleep(30)\n"
        "    os._exit(0)\n"
        "def reply(i, r):\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': i, 'result': r}) + '\\n')\n"
        "    sys.stdout.flush()\n"
        "for line in sys.stdin:\n"
        "    m = json.loads(line or '{}')\n"
        "    if m.get('method') is None or 'id' not in m:\n"
        "        continue\n"
        "    if m['method'] == 'initialize':\n"
        "        reply(m['id'], {'protocolVersion': '2024-11-05', 'capabilities': {}})\n"
        "    elif m['method'] == 'tools/list':\n"
        "        reply(m['id'], {'tools': []})\n"
        "    else:\n"
        "        reply(m['id'], {})\n"
    )
    argv = (sys.executable, "-c", script, str(marker))
    spec = tools_mcp_client.MCPServerSpec(
        name="esc",
        command=argv,
        startup_timeout_s=10.0,
        call_timeout_s=10.0,
        policy=kinds.JailPolicy(
            cwd=tmp_path, argv=argv, isolation="none", network="none", timeout_s=30.0
        ),
    )
    gc_pid: int | None = None
    mgr = tools_mcp_client.MCPManager.start([spec])
    try:
        assert mgr.failures == (), mgr.failures
        for _ in range(100):
            text = marker.read_text().strip() if marker.exists() else ""
            if text:
                gc_pid = int(text)
                break
            time.sleep(0.05)
        assert gc_pid is not None, "the escapee never recorded its pid"
        assert _pid_alive(gc_pid), "the escapee should be running before close"
        mgr.close()
        assert not _pid_alive(gc_pid), f"the setsid escapee {gc_pid} survived MCPManager.close()"
    finally:
        mgr.close()
        if gc_pid is not None:
            with contextlib.suppress(ProcessLookupError, OSError):
                os.kill(gc_pid, signal.SIGKILL)


def test_initialize_sends_the_canonical_version(tmp_path: pathlib.Path) -> None:
    """The handshake sends `agent6.__version__` as clientInfo.version, like every public surface."""
    import agent6

    seen = tmp_path / "init.json"
    srv_py = tmp_path / "srv.py"
    srv_py.write_text(
        "import json, sys\n"
        "line = sys.stdin.readline()\n"
        "if json.loads(line)['method'] == 'server/discover':\n"
        "    reply = dict(jsonrpc='2.0', id=json.loads(line)['id'], result={})\n"
        "    print(json.dumps(reply), flush=True)\n"
        "    line = sys.stdin.readline()\n"
        f"open({str(seen)!r}, 'w').write(line)\n"
        "msg = json.loads(line)\n"
        "print(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': {\n"
        "    'protocolVersion': '2024-11-05', 'capabilities': {},\n"
        "    'serverInfo': {'name': 'fake', 'version': '1'}}}))\n"
        "sys.stdout.flush()\n"
        # Answer the tools/list request it receives, by its id: the client sends
        # notifications/initialized first, and a reply written before the client
        # has registered the request's id is dropped by the reader.
        "while True:\n"
        "    req = json.loads(sys.stdin.readline())\n"
        "    if req.get('method') == 'tools/list':\n"
        "        break\n"
        "print(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'tools': []}}))\n"
        "sys.stdout.flush()\n"
        "sys.stdin.read()\n",
        encoding="utf-8",
    )
    srv = tools_mcp_client._MCPServer(
        name="v",
        command=("/usr/bin/python3", str(srv_py)),
        startup_timeout_s=5.0,
        call_timeout_s=5.0,
        pass_env=(),
        policy=None,
    )
    try:
        srv.start()
    finally:
        srv.close()
    init = json.loads(seen.read_text(encoding="utf-8"))
    assert init["params"]["clientInfo"]["version"] == agent6.__version__


def test_unconfined_server_ties_to_the_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """The operator-opted-out (no-jail) MCP spawn is the spawner's `none` level.

    The parent-death tie (a stdio server that ignores stdin EOF must not outlive a SIGKILLed
    agent6), its own session, and the pid registered so a sibling handle's escapee sweep spares it.
    A second Popen here carried the first two and not the third.
    """
    from agent6.sandbox import jail, jail_sweep
    from agent6.tools import mcp_client

    captured: dict[str, object] = {}

    class _P:
        pid = 4242
        stdin: None = None
        stdout: None = None
        stderr: None = None

    def fake_popen(*args: object, **kwargs: object) -> _P:
        captured.update(kwargs)
        return _P()

    monkeypatch.setattr(jail.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    live = jail_sweep.live_launchers
    try:
        mcp_client._spawn_server(("fake-server",), pass_env=(), policy=None)
        assert 4242 in live
    finally:
        live.discard(4242)
    assert captured.get("preexec_fn") is not None
    assert captured.get("start_new_session") is True
    env = captured.get("env")
    assert isinstance(env, dict) and "ANTHROPIC_API_KEY" not in env


def test_a_failed_starts_survivors_reach_the_managers_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed start's survivors reach the manager's close.

    A server whose handshake fails is closed by the manager's start; the pids that close's sweep
    could not kill must not be dropped there.
    """

    def sweep(exclude: frozenset[int]) -> frozenset[int]:
        return frozenset({4321})

    monkeypatch.setattr("agent6.sandbox.jail_sweep.kill_escapees", sweep)
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="dead",
                command=("/bin/sh", "-c", "exit 1"),
                startup_timeout_s=2.0,
                call_timeout_s=1.0,
            )
        ],
        logger=lambda _m: None,
    )
    assert [f.name for f in mgr.failures] == ["dead"]
    assert mgr.close() == frozenset({4321})


def test_a_restarted_servers_survivors_accumulate(monkeypatch: pytest.MonkeyPatch) -> None:
    """A restarted server's survivors accumulate.

    A server closed twice (a restart, then the teardown) hands back the survivors of both closes.
    """
    from agent6.sandbox import jail

    pids = iter([4321, 4322])

    def sweep(exclude: frozenset[int]) -> frozenset[int]:
        return frozenset({next(pids)})

    monkeypatch.setattr("agent6.sandbox.jail_sweep.kill_escapees", sweep)
    srv = tools_mcp_client._MCPServer(
        name="a", command=("x",), startup_timeout_s=1.0, call_timeout_s=1.0
    )
    procs = [subprocess.Popen(["sleep", "60"], start_new_session=True) for _ in range(2)]
    try:
        srv.proc = jail.JailedProcess(procs[0], frozenset())
        assert srv.close() == frozenset({4321})
        srv.proc = jail.JailedProcess(procs[1], frozenset())
        assert srv.close() == frozenset({4321, 4322})
    finally:
        for proc in procs:
            proc.kill()
            proc.wait(timeout=5)


def test_a_call_cut_short_by_another_callers_restart_is_retried_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two callers on one server (reviewers share a dispatcher).

    A's timeout replaces the process under B's in-flight call. B neither times out on the replaced
    server nor restarts the fresh one: it goes once more on it. One restart in total.
    """
    mgr = tools_mcp_client.MCPManager.start(
        [
            tools_mcp_client.MCPServerSpec(
                name="slow",
                command=_fake_server_argv(block_on="sleep"),
                startup_timeout_s=5.0,
                call_timeout_s=0.5,
            )
        ]
    )
    tool = f"{mcp_catalog.MCP_TOOL_PREFIX}slow__echo"
    send = mcp_wire.queue_line
    b_sent, restarted = threading.Event(), threading.Event()
    replies: list[dict[str, Any]] = []
    b = threading.Thread(target=lambda: replies.append(mgr.call(tool, {"text": "hi"})))
    attempts: list[tuple[str, int]] = []

    def send_in_order(server: tools_mcp_client._MCPServer, message: dict[str, Any]) -> None:
        send(server, message)
        if message.get("method") != "tools/call":
            return
        text = message["params"]["arguments"]["text"]
        attempts.append((text, server.generation))
        if text == "sleep":
            b.start()
            assert b_sent.wait(5), "B did not send its call"
        elif server.generation == 0:
            b_sent.set()
            assert restarted.wait(5), "A did not restart the server under B's call"

    monkeypatch.setattr(mcp_wire, "queue_line", send_in_order)
    try:
        with pytest.raises(
            mcp_rpc.MCPError,
            match=r"timed out after 0\.5s on tools/call; the server was restarted",
        ):
            mgr.call(tool, {"text": "sleep"})
    finally:
        restarted.set()
        if b.ident is not None:
            b.join(timeout=10)
        mgr.close()
    assert replies == [{"content": [{"type": "text", "text": "hi"}]}]
    assert attempts == [("sleep", 0), ("hi", 0), ("hi", 1)]


def test_the_manager_hands_back_every_survivor_of_its_servers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The manager hands back every survivor of its servers.

    The execution records what the manager hands back as a jail degradation, the way the run's own
    session close does; a client close that drops an escapee the sweep could not kill loses it.
    Driven through the real client: a stand-in with a `close()` of its own pins only the union.
    """
    from agent6.sandbox import jail

    def sweep(exclude: frozenset[int]) -> frozenset[int]:
        return frozenset({4321})

    monkeypatch.setattr("agent6.sandbox.jail_sweep.kill_escapees", sweep)
    escapee = subprocess.Popen(["sleep", "60"], start_new_session=True)
    survived = tools_mcp_client._MCPServer(
        name="a", command=("x",), startup_timeout_s=1.0, call_timeout_s=1.0
    )
    survived.proc = jail.JailedProcess(escapee, frozenset())
    clean = tools_mcp_client._MCPServer(
        name="b", command=("x",), startup_timeout_s=1.0, call_timeout_s=1.0
    )
    manager = tools_mcp_client.MCPManager()
    manager._servers = {"a": survived, "b": clean}
    try:
        assert manager.close() == frozenset({4321})
        assert manager.close() == frozenset()  # idempotent: nothing left to close
    finally:
        escapee.kill()
        escapee.wait(timeout=5)
