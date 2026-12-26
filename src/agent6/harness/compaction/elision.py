# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Render compaction markers and distilled gists."""

from __future__ import annotations

import dataclasses
import json
import shlex
from collections.abc import Callable, Mapping, Sequence
from typing import Final

from agent6 import json_shape

# Every placeholder variant shares the prefix: idempotency checks and tests key on it.
ELISION_PREFIX = "<elided by context compaction"


ELISION_PLACEHOLDER = (
    f"{ELISION_PREFIX}: this tool_result was replaced with a short marker "
    "to limit cumulative input.>"
)


# Distinguishable from the bare marker, so continued pressure can demote a gist to it.
ELISION_GIST_PREFIX = ELISION_PREFIX + " (distilled)"


# Placeholders stay in context, so the identity hint stays short.
ELISION_HINT_MAX_CHARS = 120


# The argument that identifies a call, tried in order; keyed on arguments, not tool
# names, so a tool added later is never anonymous in a compacted transcript.
IDENTIFYING_KEYS: Final = ("path", "argv", "symbol", "name", "id", "url", "query")


# For these tools, `start_line` and `limit` select lines of text, or entries of a folder.
LINE_RANGE_TOOLS: Final = ("agent6_docs", "read_file")


def call_label(tool_name: str, tool_input: object) -> str:
    """Return a short identity for a tool call, such as "read_file src/foo.py".

    The placeholder hint and the `compact.*` event payloads share it, so
    every surface can say what left the model's context.

    Args:
        tool_name: The tool's name.
        tool_input: The model's input to the tool.

    Returns:
        The name plus the identifying argument, clipped.
    """
    if not tool_name or not json_shape.is_object(tool_input):
        return tool_name
    hint = ""
    for key in IDENTIFYING_KEYS:
        value = tool_input.get(key)
        if not value:  # absent, or present-but-empty: no identity to show
            continue
        hint = shlex.join(str(a) for a in value) if json_shape.is_sequence(value) else str(value)
        break
    if tool_name in LINE_RANGE_TOOLS:
        page = ", ".join(
            f"{key}={json.dumps(tool_input[key])}"
            for key in ("start_line", "limit")
            if key in tool_input
        )
        if page:
            hint += f" ({page})"
    if len(hint) > ELISION_HINT_MAX_CHARS:
        hint = hint[:ELISION_HINT_MAX_CHARS] + "..."
    return f"{tool_name} {hint}".rstrip()


def elision_placeholder(tool_name: str, tool_input: object) -> str:
    """Return the tier-1 placeholder naming the elided call.

    The model can re-issue or skip the call without scanning up for the paired
    tool_use block.

    Args:
        tool_name: The tool's name; "" for an orphan result.
        tool_input: The model's input to the tool.

    Returns:
        The placeholder, the generic marker for an unknown tool.
    """
    if not tool_name or not json_shape.is_object(tool_input):
        return ELISION_PLACEHOLDER
    described = call_label(tool_name, tool_input)
    range_fact = (
        " For text, start_line and limit select lines." if tool_name in LINE_RANGE_TOOLS else ""
    )
    return (
        f"{ELISION_PREFIX}: the result of {described} was replaced with a short marker "
        f"to limit cumulative input.{range_fact}>"
    )


# Measured (bench/longhorizon FINDINGS #1): under a small window, bare elision of
# reference docs halves a retention task's score (0.921 -> 0.425), so a large read
# decays content -> gist -> bare marker. The caps bound the distiller call per drop
# event; a hot file (protect_paths) is never gisted, since a stale gist misleads.
GIST_MIN_SOURCE_CHARS = 2_000  # below this the content is nearly gist-sized


GIST_MAX_CHARS = 400  # per gist, clipped


GIST_FILE_SLICE_CHARS = 8_000  # per-file head sent to the distiller


GIST_INPUT_CAP_CHARS = 24_000  # total distiller input per drop event


GIST_MAX_FILES_PER_CALL = 12


@dataclasses.dataclass(frozen=True, slots=True)
class GistRequest:
    """One file whose about-to-be-elided read_file content is to be distilled.

    Attributes:
        path: The file's path as the call named it.
        content: The head of the file text sent to the distiller.
    """

    path: str
    content: str


# The impure seam, called once per drop event; a path it misses gets the bare marker.
Gister = Callable[[tuple[GistRequest, ...]], Mapping[str, str]]


def elision_gist_placeholder(described: str, gist: str) -> str:
    """Return the tier-1 placeholder that keeps a distilled gist of the elided read.

    The gist and bare markers carry the same `call_label`, so the conversation
    differ reads a demotion as one, not as a fresh elision.

    Args:
        described: The call's `call_label`.
        gist: The distilled gist.

    Returns:
        The placeholder.
    """
    return (
        f"{ELISION_GIST_PREFIX}: the result of {described} was replaced "
        f"by this distilled gist.\ngist: {gist}>"
    )


def read_file_text_from_result(raw: str) -> str:
    """Return the file text inside a serialized read_file tool_result.

    The distiller sees file text, not JSON escapes, nor an AGENTS.md appended after the JSON.

    Args:
        raw: The serialized result.

    Returns:
        The `content` field, the truncation envelope's `head`, "" for an error
        result or a folder's listing, else the raw payload.
    """
    try:
        data, _ = json.JSONDecoder().raw_decode(raw)
    except (ValueError, TypeError):
        return raw
    if json_shape.is_object(data):
        content = data.get("content")
        if isinstance(content, str):
            return content
        head = data.get("head")
        if data.get("_tool_result_truncated") and isinstance(head, str):
            return "" if head.startswith('{"entries": ') else head
        if "error" in data or "entries" in data:
            return ""
    return raw


def parse_gist_lines(text: str, paths: Sequence[str]) -> dict[str, str]:
    """Return path to gist from the distiller's one-line-per-file reply.

    List markers and backticks around the path are tolerated.

    Args:
        text: The distiller's reply.
        paths: The paths asked for; any other is ignored.

    Returns:
        The gists for the paths the reply names.
    """
    wanted = set(paths)
    out: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip().lstrip("-* ").strip()
        head, sep, rest = stripped.partition(":")
        if not sep:
            continue
        head = head.strip().strip("`")
        rest = rest.strip()
        if head in wanted and rest:
            out[head] = rest
    return out
