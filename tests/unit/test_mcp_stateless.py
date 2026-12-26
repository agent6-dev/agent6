"""The MCP client selects an era from the server's first answer."""

from __future__ import annotations

import contextlib
import sys
import time

import pytest

from agent6 import __version__
from agent6.mcp import protocol
from agent6.tools import mcp_client, mcp_rpc
from tests import mcp_peer

_M = mcp_peer.MODERN
_L = mcp_peer.LEGACY
_P = mcp_peer.PREFIX


@pytest.mark.parametrize("versions", [(_M,), (_M, _L), (_L,)])
def test_tool_call_in_the_newest_shared_era(versions: tuple[str, ...]) -> None:
    """tool-add-numbers; mcp-client-initialization; sep-2575-http-version-header-matches-meta.

    sep-2575-client-populates-meta, sep-2575-client-sends-client-info and
    sep-2575-http-client-sends-version-header apply to every stateless request.
    """
    logs: list[str] = []
    with (
        mcp_peer.endpoint(*versions) as peer,
        contextlib.closing(mcp_client.MCPManager.start([peer.spec], logger=logs.append)) as manager,
    ):
        assert not manager.failures
        result = manager.call("mcp__s__add_numbers", {"a": 2, "b": 3})
        assert result["content"][0]["text"] == "5"
        assert f"protocol {versions[0]}" in logs[-1]
        assert peer.methods == [
            "server/discover",
            *([] if _M in versions else ["initialize", "notifications/initialized"]),
            "tools/list",
            "tools/call",
        ]
        for msg, headers in peer.seen:
            if _M in versions or msg["method"] == "server/discover":
                assert msg["params"]["_meta"] == {
                    _P + "protocolVersion": _M,
                    _P + "clientCapabilities": {},
                    _P + "clientInfo": {"name": "agent6", "version": __version__},
                }
                assert headers["mcp-protocol-version"] == _M
                assert "mcp-session-id" not in headers
            elif msg["method"] == "initialize":
                assert msg["params"]["protocolVersion"] == _L
                assert "mcp-protocol-version" not in headers
                assert "mcp-session-id" not in headers


@pytest.mark.parametrize("method", ["server/discover", "tools/list", "tools/call"])
@pytest.mark.parametrize("status", [200, 400])
def test_version_rejection_retries_once_at_a_listed_version(method: str, status: int) -> None:
    """sep-2575-client-retry-supported-version: retry even if the listed revision was sent."""
    with mcp_peer.endpoint(_M) as peer:
        # The query overlaps the code key and a credential overlaps the revision.
        assert peer.spec.http is not None
        peer.spec.http.url += "?lang=de"
        peer.spec.http.editor_headers = (("X-Key", "07"),)

        def reject_once(request: mcp_peer.Message) -> mcp_peer.Reply:
            del peer.answers[method]
            return status, mcp_peer.error(-32022, "unsupported", supported=[_M])[1]

        peer.answers[method] = reject_once
        with contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager:
            assert not manager.failures
            manager.call("mcp__s__add_numbers", {"a": 2, "b": 4})
        assert peer.methods.count(method) == 2
        assert "initialize" not in peer.methods


@pytest.mark.parametrize(
    "reply",
    [
        (403, b"old endpoint"),
        mcp_peer.error(-32602, "bad params"),
        (200, {"result": {"supportedVersions": [_L], "capabilities": {}}}),
        mcp_peer.error(-32022, "old only", supported=[_L]),
    ],
)
def test_handshake_fallback_is_not_keyed_to_one_code(reply: mcp_peer.Reply) -> None:
    """mcp-client-initialization: the fallback covers errors and explicit legacy lists."""
    with mcp_peer.endpoint(_L) as peer:
        peer.answers["server/discover"] = lambda _: reply
        with contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager:
            assert not manager.failures
        assert peer.methods == [
            "server/discover",
            "initialize",
            "notifications/initialized",
            "tools/list",
        ]


@pytest.mark.parametrize(
    "reply",
    [
        (200, {"result": {"supportedVersions": ["future"], "capabilities": {}}}),
        mcp_peer.error(-32022, "unsupported", supported=["future"]),
    ],
)
def test_disjoint_versions_do_not_fall_back(reply: mcp_peer.Reply) -> None:
    """sep-2575-client-retry-supported-version: there is nothing to retry on a disjoint list."""
    with mcp_peer.endpoint(_L) as peer:
        peer.answers["server/discover"] = lambda _: reply
        with contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager:
            (failure,) = manager.failures
            assert "future" in failure.error and _M in failure.error
        assert peer.methods == ["server/discover"]


def test_the_handshake_can_identify_a_stateless_server() -> None:
    """sep-2575-client-retry-supported-version: initialize can supply the corrective list."""
    with mcp_peer.endpoint(_M) as peer:

        def reject(_: mcp_peer.Message) -> mcp_peer.Reply:
            del peer.answers["server/discover"]
            return 400, b"not initialized"

        peer.answers["server/discover"] = reject
        with contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager:
            assert not manager.failures
        assert peer.methods == ["server/discover", "initialize", "server/discover", "tools/list"]


def test_both_start_refusals_reach_the_operator() -> None:
    """mcp-client-initialization: do not lose the first reason when the handshake fails."""
    with mcp_peer.endpoint(_L) as peer:
        peer.answers["server/discover"] = lambda _: mcp_peer.error(-32601, "probe refused")
        peer.answers["initialize"] = lambda _: mcp_peer.error(-32602, "init refused")
        with contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager:
            (failure,) = manager.failures
            assert "probe refused" in failure.error and "init refused" in failure.error


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (
            mcp_peer.error(-32021, "capability missing", requiredCapabilities=["elicitation"]),
            "elicitation",
        ),
        ((200, {"result": {"resultType": "future"}}), "future"),
    ],
)
def test_stateless_call_errors_name_what_is_unsupported(reply: mcp_peer.Reply, reason: str) -> None:
    """tool-add-numbers: a result with an unknown discriminator is not a tool result."""
    with mcp_peer.endpoint(_M, _L) as peer:
        peer.answers["tools/call"] = lambda _: reply
        with (
            contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager,
            pytest.raises(mcp_rpc.MCPError, match=reason),
        ):
            manager.call("mcp__s__add_numbers", {})


@pytest.mark.parametrize("action", ["continue", "sys.exit(0)"])
def test_stdio_silence_or_exit_falls_back(action: str) -> None:
    """mcp-client-initialization: a legacy server may ignore the probe or exit."""
    script = f"""import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if msg['method'] == 'server/discover': {action}
    if 'id' not in msg: continue
    result = {{'protocolVersion': '{_L}'}} if msg['method'] == 'initialize' else {{'tools': []}}
    print(json.dumps({{'jsonrpc':'2.0','id':msg['id'],'result':result}}), flush=True)
"""
    logs: list[str] = []
    with contextlib.closing(
        mcp_client.MCPManager.start(
            [mcp_client.MCPServerSpec("s", (sys.executable, "-c", script), 1, 2)],
            logger=logs.append,
        )
    ) as manager:
        assert not manager.failures
        assert _L in logs[-1]
        if action == "continue":
            assert any(
                "server/discover" in line and "mcp.servers.s.protocol_version" in line
                for line in logs
            )


def _stdio_peer(*, discover: str, initialize: str, delay_s: float = 0) -> mcp_client.MCPServerSpec:
    """Return a stdio server that reads nothing for `delay_s`, then answers as told.

    Args:
        discover: "silent", or the revisions its discovery result lists, comma-separated.
        initialize: "error" for -32601, else the revision its handshake answers.
        delay_s: How long it waits before it reads its first request.
    """
    script = f"""import json, sys, time
time.sleep({delay_s})
for line in sys.stdin:
    msg = json.loads(line)
    if 'id' not in msg:
        continue
    if msg['method'] == 'server/discover':
        if {discover!r} == 'silent':
            continue
        versions = {discover!r}.split(',')
        answer = {{'result': {{'supportedVersions': versions, 'capabilities': {{}}}}}}
    elif msg['method'] == 'initialize':
        answer = (
            {{'error': {{'code': -32601, 'message': 'Method not found'}}}}
            if {initialize!r} == 'error'
            else {{'result': {{'protocolVersion': {initialize!r}}}}}
        )
    else:
        answer = {{'result': {{'tools': []}}}}
    print(json.dumps({{'jsonrpc': '2.0', 'id': msg['id'], **answer}}), flush=True)
"""
    return mcp_client.MCPServerSpec("s", (sys.executable, "-c", script), 60, 5)


def test_a_silent_server_gets_initialize_after_the_discovery_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 60 s start budget, as `mcp add` sets, still sends `initialize` at the discovery cap.

    The probe waited the whole start budget, so `mcp add` waited 60 s on an older server.
    """
    monkeypatch.setattr(protocol, "DISCOVER_WAIT_S", 0.3)
    began = time.monotonic()
    with contextlib.closing(
        mcp_client.MCPManager.start([_stdio_peer(discover="silent", initialize=_L)])
    ) as manager:
        took = time.monotonic() - began
        assert not manager.failures
        assert manager.protocol_version("s") == _L
        notice = manager.probe_notice("s")
    assert took < 30
    assert "timed out after 0.3s on server/discover" in notice
    assert "mcp.servers.s.protocol_version" in notice


@pytest.mark.parametrize(
    ("discover", "initialize", "era"), [(_M, "error", _M), (f"{_M},{_L}", _L, _L)]
)
def test_a_server_slower_than_the_discovery_cap_starts(
    monkeypatch: pytest.MonkeyPatch, discover: str, initialize: str, era: str
) -> None:
    """A server that reads its first request after the cap starts in an era it speaks.

    Behind the timed-out probe, `initialize` reaches a 2026-07-28-only server, which may refuse it
    with any code: `server/discover` goes out once more.
    """
    monkeypatch.setattr(protocol, "DISCOVER_WAIT_S", 0.3)
    spec = _stdio_peer(discover=discover, initialize=initialize, delay_s=1.5)
    with contextlib.closing(mcp_client.MCPManager.start([spec])) as manager:
        assert not manager.failures
        assert manager.protocol_version("s") == era


def test_a_refused_handshake_after_a_silent_probe_names_both_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The start error keeps the first probe's wait, the refusal and the second probe's wait."""
    monkeypatch.setattr(protocol, "DISCOVER_WAIT_S", 0.3)
    spec = _stdio_peer(discover="silent", initialize="error")
    with contextlib.closing(mcp_client.MCPManager.start([spec])) as manager:
        (failure,) = manager.failures
    assert failure.error.startswith("server 's' timed out after 0.3s on server/discover")
    assert (
        "initialize failed: server 's' initialize returned error: Method not found" in failure.error
    )
    assert failure.error.endswith(
        "; server/discover failed: server 's' timed out after 0.3s on server/discover"
    )
