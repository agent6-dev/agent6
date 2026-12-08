# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The files that read JSON agent6 did not write parse it through `json_input`.

`json.loads` and httpx's `.json()` let deep nesting escape as `RecursionError`, which a
handler naming `ValueError` misses; `json_input.loads` raises it as a `json.JSONDecodeError`,
so the site's invalid-JSON path holds.
"""

from __future__ import annotations

import ast
import pathlib
import re

import agent6

_SRC = pathlib.Path(agent6.__file__).resolve().parent
_PATTERN = re.compile(r"json\.loads\(|json\.load\(|JSONDecoder\(|\.json\(\)")

# Provider replies and listings, MCP and ACP peers, a collector's reply, a web client's
# request body, and the model's own text.
_OUTSIDE = (
    "harness/compaction/window.py",
    "mcp",
    "models",
    "providers",
    "tools",
    "ui/acp",
    "ui/cli/connect_status.py",
    "ui/mcp_server.py",
    "ui/telemetry",
    "ui/web/server.py",
    "viewmodel/transcript_render.py",
)

# Files whose plain reads are not converted yet; the scan skips them.
_SKIPPED = (
    "providers/oauth_chatgpt.py",
    "providers/oauth_exchange.py",
    "providers/oauth_mcp.py",
    "providers/oauth_protocol.py",
    "tools/mcp_client.py",
    "tools/mcp_http.py",
    "ui/mcp_server.py",
)

# Sites that read only what agent6 itself wrote, by file and function.
ALLOWED = {
    ("models/listing_store.py", "read"): "the listing cache agent6 wrote",
    ("providers/provider_types.py", "TranscriptAttempt.write"): "its own dump, a line up",
    ("tools/sessions.py", "_journal"): "a journal agent6 wrote",
    ("ui/acp/prompt.py", "_row_names"): "a journal row agent6 wrote",
    ("viewmodel/transcript_render.py", "load_transcripts"): "a transcript file agent6 wrote",
}


def _functions(tree: ast.Module) -> list[tuple[int, int, str]]:
    """Return each function's first and last line and its dotted name inside the module."""
    spans: list[tuple[int, int, str]] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                name = f"{prefix}{child.name}"
                if not isinstance(child, ast.ClassDef):
                    spans.append((child.lineno, child.end_lineno or child.lineno, name))
                visit(child, f"{name}.")

    visit(tree, "")
    return spans


def _sites() -> set[tuple[str, str]]:
    """Return each (file, innermost function) whose source spells a plain JSON read."""
    files = {
        path
        for entry in _OUTSIDE
        for path in ([_SRC / entry] if entry.endswith(".py") else (_SRC / entry).rglob("*.py"))
    }
    sites: set[tuple[str, str]] = set()
    for path in sorted(files):
        name = path.relative_to(_SRC).as_posix()
        if name in _SKIPPED:
            continue
        text = path.read_text(encoding="utf-8")
        spans = _functions(ast.parse(text))
        for match in _PATTERN.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            inside = [span for span in spans if span[0] <= line <= span[1]]
            sites.add((name, max(inside)[2] if inside else "<module>"))
    return sites


def test_outside_json_is_read_through_json_input() -> None:
    """A provider body, a transcript's arguments and a check-off block escaped as RecursionError."""
    sites = _sites()
    unexpected = sites - ALLOWED.keys()
    stale = ALLOWED.keys() - sites
    assert not unexpected, f"read outside JSON through json_input: {sorted(unexpected)}"
    assert not stale, f"allow-list entries with no match left (prune them): {sorted(stale)}"
