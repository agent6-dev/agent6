# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""One capped read of a streamed HTTP body.

The fetch tool, the MCP HTTP transport and the skill installer read through it. The cap counts
what arrives, so compression is refused (a decoded stream expands past the cap before any
check) and the body is read chunk by chunk against the cap and a total deadline (httpx's
timeout is per read; a server dribbling a byte at a time never trips it).
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator, Mapping
from typing import Protocol


class _Response(Protocol):
    @property
    def headers(self) -> Mapping[str, str]: ...

    def iter_raw(self) -> Iterable[bytes]: ...


class BodyRefusedError(Exception):
    """The body was not read to the end; the message names why."""


def iter_capped(
    response: _Response, *, cap: int, deadline: float, timeout_s: float
) -> Iterator[bytes]:
    """Yield the raw body of a streamed response as it arrives, against a size cap and a deadline.

    Args:
        response: The streamed response.
        cap: The most bytes accepted, counted across every chunk.
        deadline: The `time.monotonic` instant after which the read is refused.
        timeout_s: The seconds between the request and the deadline, named in the refusal.

    Yields:
        Each chunk, before the next one is read.

    Raises:
        BodyRefusedError: The body is compressed, passes the cap, or is still arriving at the
            deadline.
    """
    encoding = response.headers.get("content-encoding", "")
    if encoding.lower() not in ("", "identity"):
        raise BodyRefusedError(f"refusing content-encoding {encoding!r}: only identity is read")
    total = 0
    for chunk in response.iter_raw():
        total += len(chunk)
        if total > cap:
            raise BodyRefusedError(f"response is larger than {cap} bytes")
        if time.monotonic() > deadline:
            raise BodyRefusedError(f"response was still arriving after {timeout_s:g}s")
        yield chunk


def read_capped(response: _Response, *, cap: int, deadline: float, timeout_s: float) -> bytes:
    """Read the raw body of a streamed response against a size cap and a deadline.

    Args:
        response: The streamed response.
        cap: The largest body accepted, in bytes.
        deadline: The `time.monotonic` instant after which the read is refused.
        timeout_s: The seconds between the request and the deadline, named in the refusal.

    Returns:
        The body.

    Raises:
        BodyRefusedError: The body is compressed, passes the cap, or is still arriving at the
            deadline.
    """
    return gather(iter_capped(response, cap=cap, deadline=deadline, timeout_s=timeout_s))


def gather(chunks: Iterable[bytes]) -> bytes:
    """Return the chunks as one body, built in one buffer as they arrive.

    `b"".join` keeps every chunk object alive until the end: a 1 MiB body sent two bytes at a
    time peaked at 66 MB that way.

    Args:
        chunks: The body's chunks, in order.

    Returns:
        The body.
    """
    body = bytearray()
    for chunk in chunks:
        body += chunk
    return bytes(body)
