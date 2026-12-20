# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The ACP transport and handshake, driven the way an editor drives it."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest

from agent6.ui.acp import rpc
from agent6.ui.acp import server as acp_server
from tests.acp import schema_check


def _exchange(*messages: object, raw: bytes = b"") -> list[dict[str, Any]]:
    """Feed messages in, return whatever came back out."""
    payload = raw or b"".join(json.dumps(m).encode() + b"\n" for m in messages)
    out = io.BytesIO()
    acp_server.ACPServer(stdin=io.BytesIO(payload), stdout=out).serve()
    return [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]


def _init(**client_caps: Any) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": 1, "clientCapabilities": client_caps},
    }


def test_the_handshake_answers_with_what_agent6_can_do() -> None:
    (reply,) = _exchange(_init())
    assert reply["id"] == 1
    result = reply["result"]
    assert result["protocolVersion"] == 1
    assert result["agentInfo"]["name"] == "agent6"


def test_session_load_is_advertised() -> None:
    """An editor can request history when it reopens a recorded conversation."""
    (reply,) = _exchange(_init())
    assert reply["result"]["agentCapabilities"]["loadSession"] is True


@pytest.mark.parametrize(
    "opt_in", [{"auth": {"terminal": True}}, {"_meta": {"terminal-auth": True}}]
)
def test_v1_offers_connect_only_for_terminal_auth(opt_in: dict[str, Any]) -> None:
    """Running commands in a terminal does not opt an editor into terminal sign-in."""
    bare, offered, withdrawn = _exchange(
        _init(),
        _init(**opt_in),
        _init(terminal=True, auth={"terminal": 1}, _meta={"terminal-auth": False}),
    )
    assert bare["result"]["authMethods"] == withdrawn["result"]["authMethods"] == []
    result = offered["result"]
    assert not schema_check.errors("InitializeResponse", result)
    (method,) = result["authMethods"]
    assert method["type"] == "terminal" and method["name"]
    assert method["id"] == "connect" and "methodId" not in method
    assert method["args"] == ["connect"]


def test_the_clients_capabilities_become_the_frontend_seam() -> None:
    """ACP's handshake is a capability exchange, so FrontendCapabilities maps onto it."""
    bare = acp_server.capabilities_from({})
    assert bare.can_ask is True, "every ACP client must answer session/request_permission"


def test_an_unknown_method_is_an_error_not_a_crash() -> None:
    (reply,) = _exchange({"jsonrpc": "2.0", "id": 7, "method": "session/unknown", "params": {}})
    assert reply["error"]["code"] == rpc.METHOD_NOT_FOUND
    assert "session/unknown" in reply["error"]["message"]


def test_a_notification_is_acted_on_and_not_answered() -> None:
    """JSON-RPC: no id means no reply.

    Answering one desynchronises a client that is not waiting for anything.
    """
    assert _exchange({"jsonrpc": "2.0", "method": "initialize", "params": {}}) == []


def test_a_request_with_no_method_is_refused_by_id() -> None:
    (reply,) = _exchange({"jsonrpc": "2.0", "id": 3})
    assert reply["error"]["code"] == rpc.INVALID_REQUEST


def test_garbage_gets_a_parse_error_without_killing_the_connection() -> None:
    """A parse error gets a null-id reply and the next valid request still works."""
    replies = _exchange(raw=b"not json\n" + json.dumps(_init()).encode() + b"\n")
    assert replies[0]["id"] is None
    assert replies[0]["error"]["code"] == rpc.PARSE_ERROR
    assert "invalid JSON" in replies[0]["error"]["message"]
    assert replies[1]["id"] == 1


@pytest.mark.parametrize(
    ("line", "why"),
    [
        (b"1" * 5000, "invalid JSON: an integer has 5000 digits; the limit is 4300"),
        (
            b"[" * 100_000 + b"]" * 100_000,
            "invalid JSON: the value is nested 100000 levels deep; the limit is 100",
        ),
        (b'{"a": "\xff"}', "invalid JSON: Invalid UTF-8: line 1 column 8 (char 7)"),
    ],
    ids=["5000-digits", "deep", "not-utf8"],
)
def test_a_line_python_cannot_parse_gets_a_parse_error(line: bytes, why: str) -> None:
    """The server exited without a reply: only syntax errors were caught."""
    replies = _exchange(raw=line + b"\n" + json.dumps(_init()).encode() + b"\n")
    assert replies[0]["id"] is None
    assert replies[0]["error"] == {"code": rpc.PARSE_ERROR, "message": why}
    assert replies[1]["id"] == 1


def test_a_wrong_jsonrpc_version_names_the_invalid_envelope() -> None:
    (reply,) = _exchange({**_init(), "jsonrpc": "1.0"})
    assert reply["error"]["code"] == rpc.INVALID_REQUEST
    assert "jsonrpc" in reply["error"]["message"] and "2.0" in reply["error"]["message"]


def test_non_object_params_name_the_supported_method_they_malformed() -> None:
    (reply,) = _exchange({"jsonrpc": "2.0", "id": 8, "method": "initialize", "params": []})
    assert reply["error"]["code"] == rpc.INVALID_PARAMS
    assert "initialize" in reply["error"]["message"] and "object" in reply["error"]["message"]


def test_initialize_requires_a_numeric_protocol_version() -> None:
    params: dict[str, Any]
    for params in (
        {},
        {"protocolVersion": "one"},
        {"protocolVersion": True},
        {"protocolVersion": -1},
        {"protocolVersion": 65_536},
    ):
        (reply,) = _exchange({"jsonrpc": "2.0", "id": 9, "method": "initialize", "params": params})
        assert reply["error"]["code"] == rpc.INVALID_PARAMS
        assert "protocolVersion" in reply["error"]["message"]


def test_an_invalid_request_id_is_refused_with_a_null_protocol_id() -> None:
    bad_id: Any
    for bad_id in ([], True, 1.5):
        (reply,) = _exchange({**_init(), "id": bad_id})
        assert reply["id"] is None
        assert reply["error"]["code"] == rpc.INVALID_REQUEST
        assert "id" in reply["error"]["message"]


def test_a_non_object_message_is_an_invalid_request() -> None:
    (reply,) = _exchange(["initialize"])
    assert reply["id"] is None
    assert reply["error"]["code"] == rpc.INVALID_REQUEST
    assert "object" in reply["error"]["message"]


def test_an_oversized_line_is_refused_not_buffered() -> None:
    """An oversized line is refused before it is buffered, with no id, and the next request works.

    An unbounded readline buffers the whole line before any size check.
    """
    huge = b'{"jsonrpc":"2.0","id":9,"method":"initialize","params":{"x":"'
    huge += b"A" * (acp_server.MAX_LINE_BYTES + 64) + b'"}}\n'
    replies = _exchange(raw=huge + json.dumps(_init()).encode() + b"\n")
    assert [r["id"] for r in replies] == [None, 1]
    assert replies[0]["error"]["code"] == rpc.INVALID_REQUEST
    assert str(acp_server.MAX_LINE_BYTES) in replies[0]["error"]["message"]


def test_text_that_cannot_encode_does_not_desynchronise_the_stream() -> None:
    """A lone surrogate in model text is written, not raised mid-write into a half line."""
    out = io.BytesIO()
    server = acp_server.ACPServer(stdin=io.BytesIO(b""), stdout=out)
    server.notify_raw({"jsonrpc": "2.0", "method": "x", "params": {"t": "ok \ud83d tail"}})
    line = out.getvalue()
    assert line.endswith(b"\n")
    assert json.loads(line)["params"]["t"].startswith("ok ")


def test_a_clients_answer_is_delivered_before_its_envelope_is_judged() -> None:
    """A malformed answer to a minted id is refused under a null id.

    Refused by the envelope check before the reply path saw it, the worker waited out the
    permission timeout and denied, and the error frame named the id agent6 had minted.
    """
    import threading

    answer = {"id": "agent6-1", "result": {"outcome": {"outcome": "selected", "optionId": "0"}}}
    malformed = {"jsonrpc": "2.0", "id": "agent6-2"}
    payload = (json.dumps(answer) + "\n" + json.dumps(malformed) + "\n").encode()
    out = io.BytesIO()
    server = acp_server.ACPServer(stdin=io.BytesIO(payload), stdout=out)
    got: list[dict[str, Any]] = []

    def ask() -> None:
        got.append(server.request("session/request_permission", {}, timeout_s=5.0))

    asker = threading.Thread(target=ask, daemon=True)
    asker.start()
    while "agent6-1" not in server._pending:
        pass
    server.serve()
    asker.join(timeout=5.0)
    assert got == [answer["result"]]
    frames = [json.loads(line) for line in out.getvalue().decode().splitlines() if line]
    errors = [f for f in frames if "error" in f]
    assert [f["id"] for f in errors] == [None]
    assert "no method" in errors[0]["error"]["message"]
