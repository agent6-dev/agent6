# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The public-address rule: a host the model chose reaches the public internet only."""

from __future__ import annotations

import socket

import pytest

from agent6 import net_safety


def _answers(*addresses: str) -> net_safety.Resolver:
    """Return a resolver that answers every lookup with these addresses."""

    def _resolve(_host: str, _port: int) -> list[str]:
        return list(addresses)

    return _resolve


def test_every_public_answer_comes_back_in_order() -> None:
    resolve = _answers("93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946")
    assert net_safety.resolve_public("example.com", 443, resolve) == (
        "93.184.216.34",
        "2606:2800:220:1:248:1893:25c8:1946",
    )


@pytest.mark.parametrize("private", ["127.0.0.1", "169.254.169.254", "10.0.0.1", "::1", "fd00::1"])
def test_one_private_answer_among_public_ones_refuses_the_host(private: str) -> None:
    """A client may dial any answer, so one private answer refuses the host."""
    with pytest.raises(net_safety.AddressRefusedError, match="not a public address"):
        net_safety.resolve_public("example.com", 443, _answers("93.184.216.34", private))


def test_no_answer_and_a_failed_lookup_are_refusals() -> None:
    with pytest.raises(net_safety.AddressRefusedError, match="resolves to nothing"):
        net_safety.resolve_public("example.com", 443, _answers())

    def _fails(_host: str, _port: int) -> list[str]:
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    with pytest.raises(net_safety.AddressRefusedError, match="does not resolve"):
        net_safety.resolve_public("nowhere.invalid", 443, _fails)


def test_the_default_resolver_asks_the_system_for_tcp(monkeypatch: pytest.MonkeyPatch) -> None:
    """`lookup` reads `socket.getaddrinfo` when called, so a test patches it in one place."""
    asked: list[tuple[object, ...]] = []

    def _getaddrinfo(
        host: str, port: int, **kwargs: object
    ) -> list[tuple[int, int, int, str, tuple[str, int]]]:
        asked.append((host, port, kwargs))
        return [(0, 0, 0, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", _getaddrinfo)
    assert net_safety.resolve_public("example.com", 443) == ("93.184.216.34",)
    assert asked == [("example.com", 443, {"proto": socket.IPPROTO_TCP})]
