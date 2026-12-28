"""Stateless HTTP mirrors specific body fields, never arbitrary header lines."""

from __future__ import annotations

import base64
import contextlib
import pathlib
from typing import Any

import pytest

from agent6 import kinds, paths
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.mcp import headers as mcp_headers
from agent6.tools import mcp_client, mcp_rpc
from tests import mcp_peer


def _tool(name: str, **props: Any) -> mcp_peer.Message:
    return {"name": name, "inputSchema": {"type": "object", "properties": props}}


def _mark(kind: str, name: str) -> mcp_peer.Message:
    return {"type": kind, "x-mcp-header": name}


def _offer(peer: mcp_peer.Peer, *tools: mcp_peer.Message) -> None:
    peer.answers["tools/list"] = lambda _: (200, {"result": {"tools": tools}})
    peer.answers["tools/call"] = lambda _: (
        200,
        {"result": {"content": [{"type": "text", "text": "ok"}]}},
    )


@pytest.mark.parametrize("revision", [mcp_peer.LEGACY, mcp_peer.MODERN])
def test_every_post_including_retries_gets_only_that_servers_headers(
    tmp_path: pathlib.Path, revision: str
) -> None:
    path = paths.secrets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[mcp.servers.s.headers]\nX-Key = "private-key"\n"X.Scope" = "${LITERAL}"\n')
    path.chmod(0o600)
    with mcp_peer.endpoint(revision) as peer, mcp_peer.endpoint(revision) as other:
        assert peer.spec.http and other.spec.http
        servers = {"s": {"url": peer.spec.http.url}, "other": {"url": other.spec.http.url}}
        cfg = config_model.Config.model_validate({"mcp": {"enabled": True, "servers": servers}})

        def page(msg: mcp_peer.Message) -> mcp_peer.Reply:
            if not msg["params"].get("cursor"):
                return 200, {"result": {"tools": [], "nextCursor": "next"}}
            return 200, {"result": {"tools": [_tool("lookup")]}}

        def call(msg: mcp_peer.Message) -> mcp_peer.Reply:
            if revision == mcp_peer.MODERN:
                if peer.methods.count("tools/call") == 1:
                    return mcp_peer.error(-32020, "changed schema")
                if "requestState" not in msg["params"]:
                    return 200, {"result": {"resultType": "input_required", "requestState": "next"}}
            return 200, {"result": {"text": "private-key"}}

        for server in (peer, other):
            server.answers.update({"tools/list": page, "tools/call": call})
        manager = session_setup.start_mcp_manager_if_enabled(cfg, tmp_path, "none")
        assert manager is not None
        with contextlib.closing(manager):
            assert not manager.failures
            result = manager.call("mcp__s__lookup", {})
            assert manager.call("mcp__other__lookup", {}) == {"text": "private-key"}
            assert "private-key" not in repr(manager.server_spec("s"))
        pages = ["tools/list", "tools/list", "tools/call"]
        assert peer.methods == [
            "server/discover",
            *(
                [*pages, *pages, "tools/call"]
                if revision == mcp_peer.MODERN
                else ["initialize", "notifications/initialized", *pages]
            ),
        ]
        for _, fields in peer.seen:
            assert fields["x-key"] == "private-key" and fields["x.scope"] == "${LITERAL}"
        assert other.methods[-1] == "tools/call"
        assert all("x-key" not in h and "x.scope" not in h for _, h in other.seen)
        assert result == {"text": "<REDACTED>"}


@pytest.mark.parametrize("revision", [mcp_peer.LEGACY, mcp_peer.MODERN])
def test_editor_headers_never_fill_or_override_transport_fields(
    tmp_path: pathlib.Path, revision: str
) -> None:
    """Header ownership is independent of casing, protocol and the fields on this POST."""
    reserved = (
        "Accept",
        "Accept-Encoding",
        "Connection",
        "Content-Encoding",
        "Content-Length",
        "Content-Type",
        "Expect",
        "Host",
        "Keep-Alive",
        "Last-Event-ID",
        "Mcp-Method",
        "Mcp-Name",
        "Mcp-Param-Absent",
        "Mcp-Param-Route",
        "Mcp-Protocol-Version",
        "Mcp-Session-Id",
        "Origin",
        "Proxy-Authenticate",
        "Proxy-Authorization",
        "Proxy-Connection",
        "TE",
        "Trailer",
        "Transfer-Encoding",
        "Upgrade",
        "User-Agent",
    )
    headers = tuple((name.swapcase(), "spoof") for name in reserved)
    with mcp_peer.endpoint(revision) as peer:
        _offer(peer, _tool("lookup", key=_mark("string", "Route")))
        assert peer.spec.http
        server = kinds.AcpMcpServer(
            name="s",
            transport="http",
            url=peer.spec.http.url,
            headers=(*headers, ("aUtHoRiZaTiOn", "Bearer private-value"), ("X-Empty", "")),
        )
        cfg = config_model.Config.model_validate(
            {"mcp": {"enabled": True, "acp_http_servers": True}}
        )
        manager = session_setup.start_mcp_manager_if_enabled(
            cfg, tmp_path, "none", editor_servers=(server,)
        )
        assert manager is not None
        with contextlib.closing(manager):
            manager.call("mcp__s__lookup", {"key": "wire"})
        assert peer.methods[0] == "server/discover" and peer.methods[-1] == "tools/call"
        for message, fields in peer.seen:
            assert "spoof" not in str(fields)
            assert fields["authorization"] == "Bearer private-value" and fields["x-empty"] == ""
            assert fields["host"] == peer.spec.http.url.split("/")[2]
            assert fields["accept"] == "application/json, text/event-stream"
            assert fields["accept-encoding"] == "identity"
            assert fields["content-type"] == "application/json"
            if message["method"] in ("server/discover", "initialize"):
                assert "mcp-session-id" not in fields
            if message["method"] == "initialize":
                assert "mcp-protocol-version" not in fields
        call = peer.seen[-1][1]
        assert call["mcp-protocol-version"] == revision
        if revision == mcp_peer.MODERN:
            assert "mcp-session-id" not in call
            assert call["mcp-method"] == "tools/call" and call["mcp-name"] == "lookup"
            assert call["mcp-param-route"] == "wire" and "mcp-param-absent" not in call
        else:
            assert call["mcp-session-id"] == "unsolicited"
            assert not {"mcp-method", "mcp-name", "mcp-param-route"}.intersection(call)


def test_custom_headers_mirror_the_marked_paths_only() -> None:
    """Only the named paths in the body reach headers.

    sep-2243-client-includes-standard-headers, sep-2243-client-supports-custom-headers,
    sep-2243-client-mirrors-designated-params, sep-2243-client-encode-values,
    sep-2243-client-base64-unsafe and sep-2243-client-omit-null.
    """
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        strings = [
            "plain",
            "",
            "us west1",
            " padded",
            "padded ",
            "世界",
            "a\r\nb",
            "a\tb",
            "=?base64?literal?=",
            "\x7f",
        ]
        props = {f"key{i}": _mark("string", f"K{i}") for i in range(len(strings))}
        _offer(
            peer,
            _tool(
                "route.to",
                outer={"type": "object", "properties": props},
                n=_mark("integer", "N"),
                flag=_mark("boolean", "Method"),
                nil=_mark("string", "Nil"),
                absent=_mark("string", "Absent"),
            ),
        )
        args = {
            "outer": {f"key{i}": s for i, s in enumerate(strings)},
            "flag": False,
            "n": -7,
            "nil": None,
            "unmarked": "no header",
        }
        with contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager:
            manager.call("mcp__s__route_to", args)
        for msg, headers in peer.seen:
            assert headers["mcp-method"] == msg["method"]
            if msg["method"] != "tools/call":
                assert "mcp-name" not in headers
        msg, headers = peer.seen[-1]
        assert headers["mcp-name"] == "route.to" and msg["params"]["arguments"] == args
        assert {k: v for k, v in headers.items() if k.startswith("mcp-param-")} == {
            **{
                f"mcp-param-k{i}": s
                if i < 3
                else "=?base64?" + base64.b64encode(s.encode()).decode() + "?="
                for i, s in enumerate(strings)
            },
            "mcp-param-method": "false",
            "mcp-param-n": "-7",
        }


def test_redaction_cannot_redirect_a_request_header_to_another_argument() -> None:
    """Offer a tool only if its public schema and wire schema mirror the same arguments."""
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        _offer(
            peer,
            _tool("unsafe", privateKey=_mark("string", "Route")),
            _tool("desc", route={**_mark("string", "Route"), "description": "privateKey"}),
            _tool("safe", route=_mark("string", "Route")),
        )
        spec = peer.spec
        assert spec.http is not None
        spec.http.editor_headers = (("X-Key", "privateKey"),)
        with contextlib.closing(mcp_client.MCPManager.start([spec])) as manager:
            assert [d.tool_name for d in manager.descriptors()] == ["safe"]
            skipped = manager.skipped()["s"]
            assert [s.tool_name for s in skipped] == ["unsafe", "desc"]
            assert all("input schema" in s.reason and "privateKey" not in s.reason for s in skipped)
            manager.call("mcp__s__safe", {"route": "privateKey"})
        assert peer.seen[-1][1]["mcp-param-route"] == "privateKey"


def test_a_non_text_property_breaks_the_header_path() -> None:
    """A mark below a non-text key cannot name a path in the JSON arguments."""
    nested = {"properties": {"x": _mark("string", "X")}}
    with pytest.raises(mcp_headers.HeaderError, match="chain of properties"):
        mcp_headers.parameters({"properties": {1: nested}})


def test_invalid_marks_skip_the_tool_not_the_server() -> None:
    """All invalid marks get a visible skip reason.

    sep-2243-client-reject-invalid-tool; sep-2243-x-mcp-header-not-empty,
    sep-2243-x-mcp-header-charset, sep-2243-x-mcp-header-unique and
    sep-2243-x-mcp-header-primitive-only. A mark behind items or oneOf is unreachable too.
    """
    invalid = [
        _tool("empty", x=_mark("string", "")),
        *[_tool(t, x=_mark(t, "X")) for t in ("object", "array", "null", "number")],
        *[_tool("dup" + k, x=_mark("string", "X"), y=_mark("boolean", k)) for k in ("X", "x")],
        *[
            _tool(n, x=_mark("integer", v))
            for n, v in [
                ("space", "my value"),
                ("colon", "bad:name"),
                ("unicode", "値"),
                ("control", "a\nb"),
            ]
        ],
        _tool("items", x={"type": "array", "items": _mark("string", "X")}),
        _tool("oneOf", x={"oneOf": [_mark("string", "A")]}),
    ]
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        _offer(peer, *invalid, _tool("valid_tool", x=_mark("string", "Legal_Tchar!#$%&'*+-.^`|~")))
        logs: list[str] = []
        with contextlib.closing(
            mcp_client.MCPManager.start([peer.spec], logger=logs.append)
        ) as manager:
            assert [d.tool_name for d in manager.descriptors()] == ["valid_tool"]
            assert [s.tool_name for s in manager.skipped()["s"]] == [t["name"] for t in invalid]
            assert all("x-mcp-header" in line for line in logs[1:])
            manager.call("mcp__s__valid_tool", {"x": "yes"})


@pytest.mark.parametrize("bad", [2**53, -(2**53), 1.5, True, ["1"]])
def test_only_safe_integers_reach_a_marked_integer_header(bad: object) -> None:
    """sep-2243-client-encode-values: invalid integer values fail before the POST."""
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        _offer(peer, _tool("t", n=_mark("integer", "N")))
        with (
            contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager,
            pytest.raises(mcp_rpc.MCPError, match="integer"),
        ):
            manager.call("mcp__s__t", {"n": bad})
        assert "tools/call" not in peer.methods


def test_a_mismatch_relists_then_retries_the_original_tool_once() -> None:
    """sep-2243-client-mirrors-designated-params: a refreshed schema supplies the retry's mark."""
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        _offer(peer, _tool("t", x=_mark("string", "Old")))

        def reject(_: mcp_peer.Message) -> mcp_peer.Reply:
            _offer(peer, _tool("t", x=_mark("string", "New")))
            peer.answers["tools/call"] = lambda _: mcp_peer.error(-32020, "still mismatched")
            return mcp_peer.error(-32020, "changed schema")

        peer.answers["tools/call"] = reject
        with (
            contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager,
            pytest.raises(mcp_rpc.MCPError, match="still mismatched"),
        ):
            manager.call("mcp__s__t", {"x": "original"})
        assert peer.methods == [
            "server/discover",
            "tools/list",
            "tools/call",
            "tools/list",
            "tools/call",
        ]
        assert peer.seen[2][1]["mcp-param-old"] == peer.seen[4][1]["mcp-param-new"] == "original"
        assert "mcp-param-old" not in peer.seen[4][1]
