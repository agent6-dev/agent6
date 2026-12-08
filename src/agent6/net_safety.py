# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The public-address rule for a connection the model can steer.

A name the model chose resolves to public addresses only, which keeps the connection away from
the cloud metadata endpoint (169.254.169.254), a loopback admin port and the operator's LAN.
The caller dials one of the checked addresses by number, so no second lookup can move it.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable

Resolver = Callable[[str, int], list[str]]


class AddressRefusedError(Exception):
    """The host does not resolve, or an address is not public."""


def is_public(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return whether the address is on the public internet.

    Args:
        address: One address.

    Returns:
        True when the address is global.
    """
    return address.is_global


def lookup(host: str, port: int) -> list[str]:
    """Return the addresses the system resolver gives for a TCP connection to the host.

    Args:
        host: The name or literal address.
        port: The port to connect to.

    Returns:
        The addresses as text, in the resolver's order.
    """
    infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    return [str(info[4][0]) for info in infos]


def resolve_public(host: str, port: int, resolve: Resolver = lookup) -> tuple[str, ...]:
    """Resolve the host and return its addresses, refusing it unless every one is public.

    One private answer among public ones refuses the host: a client may dial any of them.

    Args:
        host: The name or literal address.
        port: The port to connect to.
        resolve: The resolver.

    Returns:
        The addresses as text, in the resolver's order.

    Raises:
        AddressRefusedError: The host does not resolve, resolves to nothing, or resolves to an
            address that is not public.
    """
    try:
        answers = resolve(host, port)
    except OSError as exc:
        raise AddressRefusedError(f"{host} does not resolve: {exc}") from exc
    addresses: list[str] = []
    for answer in answers:
        address = ipaddress.ip_address(answer)
        if not is_public(address):
            raise AddressRefusedError(
                f"{host} resolves to {address}, which is not a public address"
            )
        addresses.append(str(address))
    if not addresses:
        raise AddressRefusedError(f"{host} resolves to nothing")
    return tuple(addresses)
