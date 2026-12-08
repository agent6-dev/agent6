# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The one capped streaming read every HTTP body goes through."""

from __future__ import annotations

import time
from collections.abc import Iterator

import pytest

from agent6.tools import http_body


class _Response:
    def __init__(self, chunks: list[bytes], *, encoding: str = "", slow: float = 0.0) -> None:
        self._chunks = chunks
        self._slow = slow
        self.headers = {"content-encoding": encoding} if encoding else {}

    def iter_raw(self) -> Iterator[bytes]:
        for chunk in self._chunks:
            time.sleep(self._slow)
            yield chunk


def test_the_read_refuses_compression_a_cap_and_a_dribble() -> None:
    """One body reader with a total deadline serves every caller; three refusals, each named.

    A server dribbling a byte at a time cannot hold `skills install` open.
    """
    later = time.monotonic() + 5
    assert (
        http_body.read_capped(_Response([b"ab", b"c"]), cap=3, deadline=later, timeout_s=5)
        == b"abc"
    )
    with pytest.raises(http_body.BodyRefusedError, match="content-encoding 'gzip'"):
        http_body.read_capped(
            _Response([b"x"], encoding="gzip"), cap=3, deadline=later, timeout_s=5
        )
    with pytest.raises(http_body.BodyRefusedError, match="larger than 3 bytes"):
        http_body.read_capped(_Response([b"ab", b"cd"]), cap=3, deadline=later, timeout_s=5)
    with pytest.raises(http_body.BodyRefusedError, match=r"still arriving after 0\.01s"):
        soon = time.monotonic() + 0.01
        http_body.read_capped(
            _Response([b"a", b"b"], slow=0.02), cap=9, deadline=soon, timeout_s=0.01
        )


def test_a_body_in_tiny_chunks_costs_about_its_own_size() -> None:
    """Reading a capped body holds about the body, however finely the server splits it.

    Joining the chunks at the end kept every chunk object alive first: a 1 MiB body sent two
    bytes at a time peaked near twenty times the cap.
    """
    import tracemalloc

    cap = 1 << 20

    class _Fragmented:
        headers: dict[str, str] = {}  # noqa: RUF012  # read-only in the reader

        def iter_raw(self) -> Iterator[bytes]:
            for _ in range(cap // 2):
                yield bytes(2)  # a new object each time; one-byte values are shared singletons

    tracemalloc.start()
    try:
        body = http_body.read_capped(
            _Fragmented(), cap=cap, deadline=time.monotonic() + 600, timeout_s=600
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(body) == cap
    assert peak < 4 * cap, f"peak {peak} bytes for a {cap}-byte body"


def test_an_sse_event_in_tiny_chunks_costs_about_its_own_size() -> None:
    """The MCP stream parser holds about the event, however finely the server splits it.

    A list of pieces per line and per event kept every chunk object alive until the event ended.
    """
    import tracemalloc

    from agent6.tools import mcp_http

    size = 1 << 20

    def fragmented() -> Iterator[bytes]:
        yield b"data: "
        for _ in range(size // 2):
            yield bytes(2)
        yield b"\n\n"

    tracemalloc.start()
    try:
        (event,) = list(mcp_http._sse_data(fragmented()))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(event) == size
    assert peak < 4 * size, f"peak {peak} bytes for a {size}-byte event"
