# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Render a folded `TranscriptItem` as styled lines for the CLI stream and the TUI view.

Each line is a list of `(text, style)` spans, the style a semantic name each
front-end maps to its own output, so the two skins cannot drift. Relative indent
is in the line text; each front-end adds its own left margin.
"""

from __future__ import annotations

from typing import Literal

from agent6.viewmodel import transcript, transcript_items
from agent6.viewmodel.session import status as session_status

StyleName = Literal[
    "thinking",
    "think-marker",
    "text",
    "call",
    "verify",
    "verify-ok",
    "verify-fail",
    "arg",
    "ok",
    "fail",
    "detail",
    "tail",
    "more",
    "commit",
    "marker",
    "finding-id",
    "done-ok",
    "done-fail",
    "done-neutral",
    "body",
    "done-detail",
    "operator",
    "task",
]
Span = tuple[str, StyleName]
Line = list[Span]

# hidden omits thinking and tool items; collapsed clips them; expanded shows them in full.
DetailLevel = Literal["hidden", "collapsed", "expanded"]

DETAIL_CLIP = 120
# The lines a collapsed call keeps of a file or of a command's output, beside the mark of a cut.
TAIL_LINES = 3


def _clip(text: str) -> str:
    """Return the text cut to `DETAIL_CLIP` characters, an ellipsis marking the cut."""
    return text if len(text) <= DETAIL_CLIP else text[: DETAIL_CLIP - 1] + "…"


def _collapsed_tail(item: transcript_items.TranscriptItem) -> list[str]:
    """Return the tail lines a collapsed call keeps.

    Args:
        item: The tool item.

    Returns:
        The first lines of a file, then its line count or, where the preview has none, `…`; the
        last lines of a command's output, where the outcome is. An edit's hunk and a question's
        answers are short already.
    """
    lines = [line for line in item.tail.split("\n") if line.strip()]
    if len(lines) > TAIL_LINES + 1:
        if item.name == "read_file":
            return [*lines[:TAIL_LINES], lines[-1] if lines[-1].startswith("…(") else "…"]
        if item.name in ("run_command", "run_metric_command"):
            return ["…", *lines[-TAIL_LINES:]]
    return lines


def _tool_lines(item: transcript_items.TranscriptItem, *, expanded: bool) -> list[Line]:
    """Render a tool call: the head, then the result under it.

    The result glyph carries the pass or fail colour; the detail is its own neutral
    span.

    Args:
        item: The tool item.
        expanded: Show the whole detail and tail, and the arguments unless the head shows all.

    Returns:
        The lines; an in-flight call is marked running.
    """
    head_style: StyleName = "verify" if item.name == "run_verify_command" else "call"
    head: Line = [(f"{transcript.CALL} {item.name}", head_style)]
    if item.arg:
        head.append((f"  {item.arg}", "arg"))
    lines: list[Line] = [head]
    if expanded and item.args_detail:
        first, *rest = item.args_detail.split("\n")
        if rest:
            lines.append([("  arguments:", "arg")])
            lines.extend([(f"    {ln}", "arg")] for ln in (first, *rest))
        else:
            lines.append([(f"  arguments: {first}", "arg")])
    if item.ok is None:
        head.append((f"  · {item.detail or 'running'}", "more"))
        return lines
    glyph: StyleName = "ok" if item.ok else "fail"
    detail_lines = item.detail.split("\n")
    long = len(detail_lines) > 1 or len(detail_lines[0]) > DETAIL_CLIP
    if expanded and long:
        lines.append([(f"  {transcript.RESULT} ", glyph), (detail_lines[0], "detail")])
        lines.extend([(f"      {ln}", "detail")] for ln in detail_lines[1:])
    else:
        result: Line = [(f"  {transcript.RESULT} ", glyph), (_clip(detail_lines[0]), "detail")]
        extra = len(detail_lines) - 1
        if extra:
            result.append((f"  (+{extra} more line{'' if extra == 1 else 's'})", "more"))
        lines.append(result)
    lines.extend([(f"    {line if expanded else _clip(line)}", "detail")] for line in item.network)
    if item.tail:
        tail = item.tail.split("\n") if expanded else map(_clip, _collapsed_tail(item))
        lines.extend([(f"    {line}", "tail")] for line in tail)
    return lines


def _thinking_lines(item: transcript_items.TranscriptItem, *, expanded: bool) -> list[Line]:
    """Render a reasoning block.

    Args:
        item: The thinking item.
        expanded: One line per body line, the contract every consumer's line
            arithmetic relies on; collapsed gives the first non-empty line and a count.

    Returns:
        The lines.
    """
    if expanded:
        body_lines = item.body.split("\n")
        out: list[Line] = [[(f"{transcript.THINK} ", "think-marker"), (body_lines[0], "thinking")]]
        out.extend([(f"  {ln}", "thinking")] for ln in body_lines[1:])
        return out
    n = item.body.count("\n") + 1
    first = next((ln.strip() for ln in item.body.split("\n") if ln.strip()), "")
    if len(first) > DETAIL_CLIP:
        first = first[: DETAIL_CLIP - 1] + "…"
    line: Line = [(f"{transcript.THINK} ", "think-marker"), (first, "thinking")]
    if n > 1:
        line.append((f"  (+{n - 1} more line{'' if n == 2 else 's'})", "more"))
    return [line]


def _marker_lines(item: transcript_items.TranscriptItem) -> list[Line]:
    """Return framed marker lines with only the recorded ID ranges marked."""
    spans = iter(item.finding_spans)
    span = next(spans, None)
    lines: list[Line] = []
    offset = 0
    for text in item.body.split("\n"):
        line: Line = []
        prefix, suffix = ("   ", "") if lines else ("── ", " ──")
        end = offset + len(text)
        while span and span[0] < end:
            start, stop = span
            line.append((prefix + item.body[offset:start], "marker"))
            line.append((item.body[start:stop], "finding-id"))
            prefix = ""
            offset = stop
            span = next(spans, None)
        line.append((prefix + item.body[offset:end] + suffix, "marker"))
        lines.append(line)
        offset = end + 1
    return lines


def item_lines(item: transcript_items.TranscriptItem, *, detail: DetailLevel) -> list[Line]:
    """Render one folded conversation item as styled lines.

    Args:
        item: The item.
        detail: The detail level the TUI cycles.

    Returns:
        The lines; none for a thinking or tool item at the hidden level.
    """
    if detail == "hidden" and item.kind in ("thinking", "tool"):
        return []
    lines: list[Line] = []
    if item.kind == "thinking":
        lines.extend(_thinking_lines(item, expanded=detail == "expanded"))
    elif item.kind == "text":
        lines.extend([(ln, "text")] for ln in item.body.split("\n"))
    elif item.kind == "tool":
        lines.extend(_tool_lines(item, expanded=detail == "expanded"))
    elif item.kind == "task":
        body = (
            item.body
            if detail == "expanded"
            else session_status.task_snippet(item.body, max_chars=200)
        )
        body_lines = body.split("\n")
        lines.append([(f"{transcript.DONE} {body_lines[0]}", "task")])
        lines.extend([(f"  {ln}", "task")] for ln in body_lines[1:])
    elif item.kind == "operator":
        body_lines = (
            item.body
            if detail == "expanded"
            else session_status.task_snippet(item.body, max_chars=200)
        ).split("\n")
        lines.append([(f"{transcript.OPERATOR} ", "operator"), (body_lines[0], "operator")])
        lines.extend([(f"  {ln}", "operator")] for ln in body_lines[1:])
    elif item.kind == "commit":
        lines.append([(f"{transcript.COMMIT} commit  {item.detail}", "commit")])
    elif item.kind == "verify":
        # Plain "verify" until the verification ends.
        outcome: StyleName = (
            "verify-ok" if item.ok else "verify-fail" if item.ok is False else "verify"
        )
        lines.append([(item.body, outcome)])
        if detail == "expanded" and item.tail:
            lines.extend([(f"  {line}", "tail")] for line in item.tail.split("\n"))
    elif item.kind == "marker":
        lines.extend(_marker_lines(item))
    elif item.kind == "done":
        # Neutral for an end no gate judged: a gateless finish, a stop, an undo.
        badge: Line = [
            (
                f"{transcript.DONE} {item.name}",
                "done-ok" if item.ok else "done-fail" if item.ok is False else "done-neutral",
            )
        ]
        body_lines = item.body.split("\n") if item.body and not item.said else []
        if body_lines:
            first = body_lines[0]
            repeats = item.arg == "provider_error" and first.startswith("provider error ")
            rest = first.removeprefix("provider error") if repeats else f"  {first}"
            badge.append((rest, "body"))
        lines.append([])
        lines.append(badge)
        lines.extend([(f"  {ln}", "body")] for ln in body_lines[1:])
        lines.append([(item.detail, "done-detail")])
    return lines
