# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The operator's host list: which hosts a host-reaching tool may reach without asking.

Entries are hosts, never URL prefixes: a prefix invites `evil.com/docs.python.org`.
"""

from __future__ import annotations

# An empty list means no host, so opting out is written down and shows in `config show`.
ANY_HOST = "*"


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
