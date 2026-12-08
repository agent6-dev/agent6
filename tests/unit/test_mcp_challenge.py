# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tests for reading an MCP server's Bearer challenge."""

from __future__ import annotations

import pytest

from agent6.mcp import challenge as challenge_header


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (
            'Bearer resource_metadata="https://m.example/.well-known/x", scope="a b"',
            ("https://m.example/.well-known/x", "a b", ""),
        ),
        (
            'Basic realm="r", Bearer error="insufficient_scope", scope="a"',
            ("", "a", "insufficient_scope"),
        ),
        ('Bearer realm="r", Basic scope="not-mine"', ("", "", "")),
        ('bearer SCOPE="a \\"b\\""', ("", 'a "b"', "")),
        ("Bearer scope=read", ("", "read", "")),
        ('Basic realm="r"', ("", "", "")),
    ],
)
def test_the_challenge_reads_only_the_bearer_parameters(
    header: str, expected: tuple[str, str, str]
) -> None:
    """Parameter names and the scheme are case-blind; another scheme's parameters are not read."""
    challenge = challenge_header.parse_challenge(header)
    assert (challenge.resource_metadata, challenge.scope, challenge.error) == expected
