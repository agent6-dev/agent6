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


@pytest.mark.parametrize(
    "entry",
    [
        "*",
        "pypi.org",
        "PyPI.org",  # case is ignored by the match
        "pypi.org.",  # the fully qualified form
        ".readthedocs.io",
        "xn--bcher-kva.de",
        "localhost",
        "a-b.example",
        "a" * 63 + ".example",
    ],
)
def test_an_entry_is_a_host_name(entry: str) -> None:
    assert hosts.is_entry(entry)


@pytest.mark.parametrize(
    "entry",
    [
        "https://pypi.org",  # a URL matches no host
        "pypi.org:443",  # nor does a port
        "pypi.org/simple",
        "*.example.com",  # the domain form is ".example.com"
        "",
        ".",
        "..example.com",
        "pypi.org..",
        "a..b",
        "-a.example",
        "a-.example",
        "a_b.example",
        "bücher.de",  # its `xn--` form is the entry
        " pypi.org",
        "2606:4700::1111",
        "a" * 64 + ".example",
        ("a" * 63 + ".") * 4,  # 255 characters
    ],
)
def test_text_that_is_not_a_host_is_not_an_entry(entry: str) -> None:
    assert not hosts.is_entry(entry)
