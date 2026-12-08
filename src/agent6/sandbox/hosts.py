# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The operator's host list: which hosts a host-reaching tool may reach without asking.

Entries are hosts, never URL prefixes: a prefix invites `evil.com/docs.python.org`.
"""

from __future__ import annotations

import re

# An empty list means no host, so opting out is written down and shows in `config show`.
ANY_HOST = "*"
# A DNS label (RFC 1123): ASCII letters, digits and inner hyphens, 63 characters at most.
_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
_MAX_NAME = 253


def is_entry(entry: str) -> bool:
    """Return whether the text is a host-list entry: `ANY_HOST`, a host name, or a dot and one.

    A host name is DNS labels joined by dots, one trailing dot allowed, 253 characters at most.
    An international name is written in its `xn--` form.

    Args:
        entry: The text.

    Returns:
        True when it is one of the three.
    """
    if entry == ANY_HOST:
        return True
    name = entry.removeprefix(".").removesuffix(".")
    return len(name) <= _MAX_NAME and all(_LABEL.fullmatch(label) for label in name.split("."))


def is_listed(host: str, entries: tuple[str, ...]) -> bool:
    """Return whether an entry of the host list matches the host.

    An entry is a host, `ANY_HOST`, or a leading dot for a domain and its subdomains, so
    `.readthedocs.io` covers `readthedocs.io` and the project pages without
    `notreadthedocs.io`. Case and a trailing dot are ignored on both sides.

    Args:
        host: The parsed host.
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
