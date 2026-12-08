# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Which hosts and addresses agent6 may reach for a connection the model can steer.

The operator's host list says which hosts a tool reaches without asking. Its entries are hosts,
never URL prefixes: a prefix invites `evil.com/docs.python.org`.

A name the model chose resolves to public addresses only, which keeps the connection away from
the cloud metadata endpoint (169.254.169.254), a loopback admin port and the operator's LAN.
The caller dials one of the checked addresses by number, so no second lookup can move it.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable

# An empty list means no host, so opting out is written down and shows in `config show`.
ANY_HOST = "*"
# A DNS label (RFC 1123): ASCII letters, digits and inner hyphens, 63 characters at most.
_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
_MAX_NAME = 253

Resolver = Callable[[str, int], list[str]]

# Prefixes `ipaddress` calls global whatever IPv4 address their last 32 bits carry:
# IPv4-compatible (RFC 4291) and the NAT64 well-known prefix (RFC 6052).
_IPV4_IN_LAST_32_BITS = (ipaddress.IPv6Network("::/96"), ipaddress.IPv6Network("64:ff9b::/96"))


class AddressRefusedError(Exception):
    """The host does not resolve, or an address is not public."""


class LookupFailedError(AddressRefusedError):
    """The host does not resolve to any address."""


def is_entry(entry: str) -> bool:
    """Return whether the text is a host-list entry: `ANY_HOST`, a host name, or a dot and one.

    An international name is written in its `xn--` form.

    Args:
        entry: The text.

    Returns:
        True when it is one of the three.
    """
    return entry == ANY_HOST or is_name(entry.removeprefix("."))


def is_name(text: str) -> bool:
    """Return whether the text is a host name: DNS labels joined by dots, one trailing dot allowed.

    Args:
        text: The text.

    Returns:
        True for a name of 253 characters at most, without its trailing dot.
    """
    name = text.removesuffix(".")
    return len(name) <= _MAX_NAME and all(_LABEL.fullmatch(label) for label in name.split("."))


def ascii_host(name: str) -> str | None:
    """Return the host name in the ASCII form the HTTP client sends, IDNA for an international one.

    Args:
        name: The host name.

    Returns:
        The ASCII form, lowercased; None when the name has none.
    """
    # Only a refused config entry reaches this, so no start loads the HTTP client for it.
    import httpx2  # noqa: PLC0415

    try:
        return httpx2.URL(scheme="https", host=name).raw_host.decode("ascii")
    except httpx2.InvalidURL:
        return None


def is_listed(host: str, entries: tuple[str, ...]) -> bool:
    """Return whether an entry of the host list matches the host.

    An entry is a host, `ANY_HOST`, or a leading dot for a domain and its subdomains, so
    `.readthedocs.io` covers `readthedocs.io` and the project pages without
    `notreadthedocs.io`. Case and a trailing dot are ignored on both sides.

    Args:
        host: The host in the ASCII form the request sends.
        entries: The host list.

    Returns:
        True when an entry matches.
    """
    if ANY_HOST in entries:
        return True
    host = host.lower().rstrip(".")
    for entry in entries:
        pattern = entry.lower().rstrip(".")
        if pattern.startswith("."):
            if host == pattern[1:] or host.endswith(pattern):
                return True
        elif host == pattern:
            return True
    return False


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
        LookupFailedError: The host does not resolve, or resolves to nothing.
        AddressRefusedError: The host resolves to an address that is not public.
    """
    try:
        answers = resolve(host, port)
    except (OSError, UnicodeError) as exc:
        # `getaddrinfo` raises UnicodeError for a label it cannot encode, such as one past 63.
        raise LookupFailedError(f"{host} does not resolve: {exc}") from exc
    addresses: list[str] = []
    for answer in answers:
        address = ipaddress.ip_address(answer)
        if not is_public(address):
            raise AddressRefusedError(
                f"{host} resolves to {address}, which is not a public address"
            )
        addresses.append(str(address))
    if not addresses:
        raise LookupFailedError(f"{host} resolves to nothing")
    return tuple(addresses)
