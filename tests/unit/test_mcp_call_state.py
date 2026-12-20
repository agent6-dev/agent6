"""A stateless continuation belongs to one call; agent6 supplies no client input."""

from __future__ import annotations

import concurrent.futures
import contextlib
import sys
import threading

import pytest

from agent6 import json_shape
from agent6.tools import mcp_client, mcp_handshake, mcp_rpc
from tests import mcp_peer


def test_retry_echoes_only_this_calls_state_under_a_new_id() -> None:
    """An opaque state is local even when another call starts before the retry.

    sep-2322-client-request-state-echoed, sep-2322-client-jsonrpc-id-different,
    sep-2322-client-parallel-isolation and sep-2322-default-result-type-complete.
    """
    both = threading.Barrier(2, timeout=5)
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:

        def answer(msg: mcp_peer.Message) -> mcp_peer.Reply:
            params = msg["params"]
            # Empty and non-canonical strings must both survive an exact echo.
            state = "" if params["arguments"]["a"] else '{"x":  "\\u0062"}\n'
            if "requestState" not in params:
                both.wait()
                return 200, {"result": {"resultType": "input_required", "requestState": state}}
            return 200, {"result": {"content": [{"type": "text", "text": params["requestState"]}]}}

        peer.answers["tools/call"] = answer
        with (
            contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager,
            concurrent.futures.ThreadPoolExecutor(2) as pool,
        ):
            calls = [pool.submit(manager.call, "mcp__s__add_numbers", {"a": n}) for n in (0, 1)]
            assert [c.result()["content"][0]["text"] for c in calls] == ['{"x":  "\\u0062"}\n', ""]
        requests = [m for m, _ in peer.seen if m["method"] == "tools/call"]
        assert len(requests) == len({m["id"] for m in requests}) == 4
        assert all("inputResponses" not in m["params"] for m in requests)


@pytest.mark.parametrize(
    ("fields", "reason", "attempts"),
    [
        ({"requestState": "again"}, "4 retries", 5),
        (
            {"inputRequests": {"ask": {"method": "elicitation/create"}}, "requestState": "state"},
            "asked for input agent6 does not provide \\(elicitation\\)",
            1,
        ),
        ({}, "requestState", 1),
        ({"requestState": 3}, "requestState", 1),
    ],
)
def test_continuations_stop_without_making_up_input(
    fields: mcp_peer.Message, reason: str, attempts: int
) -> None:
    """sep-2322-client-no-state-omitted: a client with no capabilities cannot supply input."""
    with mcp_peer.endpoint(mcp_peer.MODERN) as peer:
        peer.answers["tools/call"] = lambda _: (
            200,
            {"result": {"resultType": "input_required", **fields}},
        )
        with (
            contextlib.closing(mcp_client.MCPManager.start([peer.spec])) as manager,
            pytest.raises(mcp_rpc.MCPError, match=reason),
        ):
            manager.call("mcp__s__add_numbers", {})
        assert peer.methods.count("tools/call") == attempts


def test_a_timed_out_stdio_request_cancels_its_own_id() -> None:
    """Cancellation (stdio): the cancelled request id reaches the wire, not a later call's id."""
    script = """import json, sys
held = cancelled = None
for line in sys.stdin:
    m = json.loads(line)
    if m['method'] == 'tools/call':
        held = m['id']
        continue
    if m['method'] == 'notifications/cancelled':
        cancelled = m
        continue
    result = {'tools': []} if m['method']=='tools/list' else {'held': held, 'cancelled': cancelled}
    print(json.dumps({'jsonrpc': '2.0', 'id': m['id'], 'result': result}), flush=True)
"""
    spec = mcp_client.MCPServerSpec(
        "s", (sys.executable, "-c", script), 3, 3, protocol_version=mcp_peer.MODERN
    )
    with contextlib.closing(mcp_client.MCPManager.start([spec])) as manager:
        server = manager._servers["s"]
        with pytest.raises(mcp_rpc.MCPTimeoutError):
            mcp_handshake.request(server, "tools/call", {"name": "slow"}, timeout_s=0.03)
        seen = mcp_handshake.request(server, "barrier", {}, timeout_s=3)
        assert json_shape.is_object(seen)
        cancelled = seen["cancelled"]
        assert json_shape.is_object(cancelled) and "id" not in cancelled
        params = cancelled["params"]
        assert json_shape.is_object(params) and params["requestId"] == seen["held"]
