# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The host list's match: hosts, never URL prefixes."""

from __future__ import annotations

import pytest

from agent6.sandbox import hosts


@pytest.mark.parametrize(
    ("host", "entries", "expected"),
    [
        ("docs.python.org", ("docs.python.org",), True),
        ("DOCS.python.ORG", ("docs.python.org",), True),  # case-folded
        ("docs.python.org.", ("docs.python.org",), True),  # a trailing dot is the same host
        ("evil.com", ("docs.python.org",), False),
        ("x.readthedocs.io", (".readthedocs.io",), True),  # a leading dot allows subdomains
        ("readthedocs.io", (".readthedocs.io",), True),
        ("notreadthedocs.io", (".readthedocs.io",), False),  # ...and only subdomains
        ("anything.example", ("*",), True),
        ("anything.example", (), False),  # empty means NONE, never everything
    ],
)
def test_the_host_list_matches_hosts_not_prefixes(
    host: str, entries: tuple[str, ...], expected: bool
) -> None:
    """A URL-prefix match would let `evil.com/docs.python.org` through."""
    assert hosts.is_listed(host, entries) is expected
