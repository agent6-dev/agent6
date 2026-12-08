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

# Prefixes `ipaddress` calls global whatever IPv4 address their last 32 bits carry:
# IPv4-compatible (RFC 4291) and the NAT64 well-known prefix (RFC 6052).
_IPV4_IN_LAST_32_BITS = (ipaddress.IPv6Network("::/96"), ipaddress.IPv6Network("64:ff9b::/96"))


class AddressRefusedError(Exception):
    """The host does not resolve, or an address is not public."""


def carried_ipv4(address: ipaddress.IPv6Address) -> tuple[ipaddress.IPv4Address, ...]:
    """Return the IPv4 addresses an IPv6 address carries, which a translator or tunnel reaches.

    IPv4-mapped, 6to4 and Teredo come from `ipaddress`; IPv4-compatible and NAT64 by prefix.
    The NAT64 local-use prefix `64:ff9b:1::/48` places its IPv4 address by a length each
    network chooses, and `ipaddress` calls the whole prefix not global.

    Args:
        address: One IPv6 address.

    Returns:
        The IPv4 addresses, none for an address of no such form.
    """
    if address.ipv4_mapped is not None:
        return (address.ipv4_mapped,)
    if address.sixtofour is not None:
        return (address.sixtofour,)
    if address.teredo is not None:
        return address.teredo
    if any(address in prefix for prefix in _IPV4_IN_LAST_32_BITS):
        return (ipaddress.IPv4Address(int(address) & 0xFFFF_FFFF),)
    return ()


def is_public(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return whether the address, and every IPv4 address it carries, is on the public internet.

    `is_global` holds for `64:ff9b::a9fe:a9fe`, which a NAT64 translator delivers to
    169.254.169.254.

    Args:
        address: One address.

    Returns:
        True when the address and every IPv4 address it carries are global.
    """
    if isinstance(address, ipaddress.IPv4Address):
        return address.is_global
    return address.is_global and all(ipv4.is_global for ipv4 in carried_ipv4(address))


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
