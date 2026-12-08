"""Stateless requests and responses on the stdio wire of `mcp serve`."""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from agent6 import __version__
from agent6.mcp import protocol
from tests.unit import test_mcp_server as stdio

_VERSION = "io.modelcontextprotocol/protocolVersion"
_CAPS = "io.modelcontextprotocol/clientCapabilities"
_META: dict[str, Any] = {_VERSION: "2026-07-28", _CAPS: {}}
_SERVER = {"io.modelcontextprotocol/serverInfo": {"name": "agent6", "version": __version__}}


def _request(req_id: str, method: str, **params: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}


def test_discovery_and_list_describe_the_same_tools(tmp_path: pathlib.Path) -> None:
    """sep-2575-server-implements-discover; sep-2575-discover-capabilities-match-handlers.

    sep-2575-request-meta-client-info-optional; sep-2575-server-identifies-in-result-meta.
    sep-2575-server-declares-prompts-in-discover: a tools-only server has no prompts/list.
    """
    discover, listed, prompts = stdio._roundtrip(
        stdio._server(tmp_path),
        [_request(m, m, _meta=_META) for m in ("server/discover", "tools/list", "prompts/list")],
    )
    assert discover["result"]["supportedVersions"] == list(protocol.PROTOCOL_VERSIONS)
    assert discover["result"]["capabilities"] == {"tools": {}}
    assert {t["name"] for t in listed["result"]["tools"]} == {"get_task_graph", "list_sessions"}
    for result in (discover["result"], listed["result"]):
        assert result["resultType"] == "complete"
        assert result["_meta"] == _SERVER and "serverInfo" not in result
        assert result["ttlMs"] == 0 and result["cacheScope"] == "private"
    assert prompts["error"]["code"] == -32601


def test_call_needs_no_discovery_and_cannot_use_withdrawn_tools(tmp_path: pathlib.Path) -> None:
    """sep-2575-discover-capabilities-match-handlers: inline calls use the same tool policy."""
    called, withdrawn = stdio._roundtrip(
        stdio._server(tmp_path),
        [
            _request(n, "tools/call", _meta=_META, name=n)
            for n in ("list_sessions", "run_in_sandbox")
        ],
    )
    assert called["result"]["structuredContent"] == {"sessions": []}
    assert called["result"]["resultType"] == "complete" and called["result"]["_meta"] == _SERVER
    assert withdrawn["error"]["code"] == -32602 and "withdrawn" in withdrawn["error"]["message"]


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"_meta": {_CAPS: {}}},
        {"_meta": {_VERSION: "2026-07-28"}},
        {"_meta": {_VERSION: 7, _CAPS: {}}},
        {"_meta": {_VERSION: "2026-07-28", _CAPS: []}},
    ],
)
def test_reject_malformed_discovery(params: dict[str, Any], tmp_path: pathlib.Path) -> None:
    """sep-2575-request-meta-invalid-missing-meta: discovery always needs metadata.

    sep-2575-request-meta-invalid-missing-protocol-version and
    sep-2575-request-meta-invalid-missing-client-capabilities check the required fields.
    """
    (answer,) = stdio._roundtrip(
        stdio._server(tmp_path), [_request("bad", "server/discover", **params)]
    )
    assert answer["id"] == "bad" and answer["error"]["code"] == -32602


def test_each_request_supplies_its_own_metadata(tmp_path: pathlib.Path) -> None:
    """sep-2575-request-meta-invalid-missing-meta: a call cannot inherit earlier metadata."""
    _, bare, valid = stdio._roundtrip(
        stdio._server(tmp_path),
        [
            _request("open", "tools/list", _meta=_META),
            _request("bare", "tools/call", name="list_sessions"),
            _request("valid", "tools/call", name="list_sessions", _meta=_META),
        ],
    )
    assert bare["id"] == "bare" and bare["error"]["code"] == -32602
    assert valid["result"]["resultType"] == "complete"


def test_unknown_revision_supplies_both_eras_for_a_retry(tmp_path: pathlib.Path) -> None:
    """sep-2575-server-unsupported-version-error: a client may share only a handshake revision."""
    rejected, handshake, ping = stdio._roundtrip(
        stdio._server(tmp_path),
        [
            _request("future", "tools/list", _meta={**_META, _VERSION: "2099-01-01"}),
            _request("old", "initialize", protocolVersion="2025-06-18"),
            _request("legacy", "ping", _meta={"progressToken": 1}),
        ],
    )
    assert rejected["id"] == "future" and rejected["error"]["code"] == -32022
    assert rejected["error"]["data"] == {
        "requested": "2099-01-01",
        "supported": list(protocol.PROTOCOL_VERSIONS),
    }
    assert handshake["result"]["protocolVersion"] == "2025-06-18" and ping["result"] == {}


def test_handshake_methods_do_not_exist_on_modern_requests(tmp_path: pathlib.Path) -> None:
    """sep-2575-http-server-method-not-found-404-initialize: no handshake with modern metadata.

    sep-2575-http-server-method-not-found-404-ping and
    sep-2575-http-server-method-not-found-404-logging-setlevel: stdio carries the RPC error only.
    """
    methods = ["initialize", "ping", "logging/setLevel"]
    answers = stdio._roundtrip(
        stdio._server(tmp_path), [_request(m, m, _meta=_META) for m in methods]
    )
    assert [(a["id"], a["error"]["code"]) for a in answers] == [(m, -32601) for m in methods]
