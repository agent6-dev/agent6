# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Render a run's events as the one-line rows the log views paint."""

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping
from typing import Any

from agent6 import budget_usage, evidence, grammar, json_shape, terminal
from agent6.sessions import journal_tools
from agent6.viewmodel import events, format, review, transcript_text


def _edit_kind(edit: dict[str, object]) -> str:
    """Return the kind an `apply_edit` pair resolves to, as the tool resolves it."""
    kind = str(edit.get("kind") or "")
    if kind:
        return kind
    return "replace" if edit.get("old_string") else "create"


def _render_arg_value(key: str, value: object) -> str:
    """Render one arg value for a reader.

    Args:
        key: The arg's name.
        value: The arg's raw value.

    Returns:
        An argv as a shell line, questions as the first one's text, edits as their
        kinds, a string as is, anything else as its repr.
    """
    if key in format.PATH_KEYS and isinstance(value, str):
        return format.tool_path(value)
    if key == "argv" and json_shape.is_array(value) and value:
        return shlex.join(str(a) for a in value)
    if key == "questions" and json_shape.is_array(value) and value:
        first = value[0]
        q = first.get("question", "") if json_shape.is_object(first) else str(first)
        return str(q) + (f" (+{len(value) - 1})" if len(value) > 1 else "")
    if key == "edits" and json_shape.is_array(value) and value:
        return ", ".join(_edit_kind(e) if json_shape.is_object(e) else str(e) for e in value)
    return value if isinstance(value, str) else repr(value)


# `result_format.truncate_args` ends a string it cut with `… (N chars)`, a list with `… (N items)`.
_CLIP_MARK = re.compile(r"… \(\d+ (?:chars|items)\)\Z")


def _clipped(value: object) -> bool:
    """Return whether the journal holds an argument value cut."""
    if isinstance(value, str):
        return bool(_CLIP_MARK.search(value))
    if json_shape.is_array(value):
        return any(_clipped(v) for v in value)
    return False


def whole_path(args: Mapping[str, object]) -> str:
    """Return a tool call's `path` or `file` argument as the model sent it.

    Args:
        args: The journaled argument preview.

    Returns:
        The path, or "" when the call has none or the journal holds it cut (past 200 characters).
    """
    for key in format.PATH_KEYS:
        value = args.get(key)
        if isinstance(value, str) and value:
            return "" if _clipped(value) else value
    return ""


def whole_command_line(args: Mapping[str, object]) -> str:
    """Return a `run_command` call's argv as one shell line, as the model sent it.

    Args:
        args: The journaled argument preview.

    Returns:
        The line, or "" when the call has no argv or the journal holds it cut (an argument past
        200 characters, or past 10 arguments).
    """
    argv = args.get("argv")
    if not json_shape.is_array(argv) or not argv or _clipped(argv):
        return ""
    return shlex.join(str(a) for a in argv)


def _as_list(value: object) -> list[object]:
    """Return an untrusted event field as a list, empty for any other type."""
    return value if json_shape.is_array(value) else []


def render_args(args: Mapping[str, object], *, max_value: int = 80) -> str:
    """Render an args dict as `k=v, ...` on one line.

    Args:
        args: The tool call's args.
        max_value: The characters each value keeps.

    Returns:
        The pairs joined by ", ".
    """
    pairs: list[str] = []
    for k, v in args.items():
        s = _render_arg_value(k, v)
        if len(s) > max_value:
            s = s[:max_value] + "…"
        pairs.append(f"{k}={s}")
    return ", ".join(pairs)


def _holds_newline(value: object) -> bool:
    """Return whether a string with a newline sits anywhere in the value."""
    if isinstance(value, str):
        return "\n" in value
    if json_shape.is_object(value):
        return any(_holds_newline(v) for v in value.values())
    if json_shape.is_array(value):
        return any(_holds_newline(v) for v in value)
    return False


def _indent(lines: list[str]) -> list[str]:
    """Return the lines indented by two spaces, a blank line left blank."""
    return [f"  {ln}" if ln else "" for ln in lines]


def _block(value: object) -> list[str]:
    """Return a value holding a multi-line string as YAML-like lines.

    Args:
        value: A string, a mapping or a list holding a multi-line string.

    Returns:
        A string's own lines, a mapping's `k: v` lines or a list's `- v` lines; a value
        holding a multi-line string sits indented under its key, any other one is its repr.
    """
    if isinstance(value, str):
        return value.removesuffix("\n").split("\n")
    lines: list[str] = []
    if json_shape.is_object(value):
        for k, v in value.items():
            if _holds_newline(v):
                lines.extend([f"{k}:", *_indent(_block(v))])
            else:
                lines.append(f"{k}: {v!r}")
        return lines
    for v in _as_list(value):
        first, *rest = _block(v) if _holds_newline(v) else [repr(v)]
        lines.extend([f"- {first}", *_indent(rest)])
    return lines


def render_args_detail(args: Mapping[str, object]) -> str:
    """Render the recorded argument preview for a detail view.

    Args:
        args: The tool call's args.

    Returns:
        The one-line values as `k=v, ...`, then each value holding a multi-line string as
        `k:` with its lines indented under it.
    """
    inline = ", ".join(
        f"{k}={v if isinstance(v, str) else repr(v)}"
        for k, v in args.items()
        if not _holds_newline(v)
    )
    blocks = [
        ln for k, v in args.items() if _holds_newline(v) for ln in (f"{k}:", *_indent(_block(v)))
    ]
    return "\n".join([inline, *blocks] if inline else blocks)


def _cut(text: str, limit: int) -> str:
    """Return the text cut to `limit` characters, an ellipsis marking the cut."""
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


_HUNK = re.compile(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")


def _changed_lines(patch: str) -> int:
    """Return how many lines a unified diff adds and removes, counted inside its hunks."""
    changed = old = new = 0
    for line in patch.split("\n"):
        if old <= 0 and new <= 0:
            if match := _HUNK.match(line):
                old, new = (int(count or 1) for count in match.groups())
        elif (mark := line[:1]) != "\\":  # git's `\ No newline at end of file` is no line
            changed += mark in ("+", "-")
            old -= mark != "+"
            new -= mark != "-"
    return changed


def diff_summary(event: dict[str, Any]) -> str:
    """Return a commit's recorded failure or its changed lines, for the log and transcript.

    Args:
        event: The `diff.updated` row.

    Returns:
        The failure, or the lines added and removed; "" for a patch the journal holds cut,
        without git's counts.
    """
    if error := event.get("error"):
        return terminal.scrub_terminal_controls(str(error))
    added, deleted = event.get("additions"), event.get("deletions")
    if isinstance(added, int) and isinstance(deleted, int):
        return grammar.plural(added + deleted, "line")
    patch = str(event.get("patch", ""))
    # An older row does not say whether its patch was cut; one at the cap can be.
    if event.get("truncated", len(patch) == journal_tools.DiffUpdated.MAX_CHARS):
        return ""
    return grammar.plural(_changed_lines(patch), "line")


def format_log_line(event: dict[str, Any]) -> str:  # noqa: C901, PLR0912, PLR0915  # one branch per event type
    """Render one event as a log row: timestamp, type, then the salient field.

    The row embeds model-authored text, so it is scrubbed of terminal controls and
    kept to one line.

    Args:
        event: The raw event dict.

    Returns:
        The row.
    """
    ts = str(event.get("ts", ""))
    etype = str(event.get("type", "?"))
    salient = ""
    match etype:
        case "review.start":
            salient = review.rules_notice(event) or ""
        case "graph.update":
            nodes = event.get("nodes", {})
            salient = f"{len(nodes)} tasks" if json_shape.is_object(nodes) else ""
        case "diff.updated":
            salient = diff_summary(event)
        case "task.queued" | "task.retired" | "standing.set":
            salient = str(event.get("title", ""))
        case "directive.refused":
            named = " ".join(filter(None, (str(event.get("kind", "")), str(event.get("text", "")))))
            salient = f"{named}: {event.get('error', '')}"
        case "checkpoint.committed":
            salient = f"{str(event.get('sha', ''))[:12]} {event.get('subject', '')}".strip()
        case "tool.call":
            salient = f"{event.get('name', '')}({render_args(events.call_args(event))})"
            if event.get("name") == "ask_user":
                salient = terminal.escape_unprintable(salient)
        case "tool.result":
            summ = events.readable_summary(event.get("summary", ""))
            salient = f"{event.get('name', '')} ok={event.get('ok')} {summ}"
            if network := events.network_lines(event):
                salient = f"{salient.rstrip()} | {_cut(' '.join(network), 300)}"
            # A hint of the latest stderr (else stdout), so an outcome reads without the transcript.
            tail = str(event.get("stderr_tail") or event.get("stdout_tail") or "")
            snippet = _cut(" ".join(tail.split()), 100)
            if snippet:
                salient = f"{salient.rstrip()} | {snippet}"
        case "model.call":
            salient = f"{event.get('actor', '')}/{event.get('model', '')}"
        case "model.result":
            actor = event.get("actor", "")
            if event.get("error"):
                salient = f"{actor} error: {_cut(str(event.get('error')), 160)}"
            else:
                tin = event.get("input_tokens")
                tout = event.get("output_tokens")
                salient = f"{actor} in={tin} out={tout}"
        case "provider.retry":
            attempt, error = transcript_text.failed_attempt(event)
            salient = f"{attempt}: {_cut(error, 160)}{transcript_text.next_attempt(event)}"
        case "pin.added":
            salient = f"pinned ({event.get('chars')} chars): {_cut(str(event.get('text', '')), 80)}"
        case "pin.restored":
            pins = [str(p) for p in _as_list(event.get("pins"))]
            salient = (
                f"{len(pins)} pinned: " + " | ".join(_cut(p, 80) for p in pins)
                if pins
                else "no pinned instructions"
            )
        case "compact.cleared":
            salient = transcript_text.compact_cleared_body(event)
        case "compact.cold_start":
            salient = str(event.get("message", ""))
        case "driver.set":
            salient = transcript_text.driver_set_body(event)
        case "git.errors":
            salient = transcript_text.git_errors_body(event)
        case "compact.too_long":
            salient = transcript_text.compact_too_long_body(event)
        case "compact.dropped":
            calls = _as_list(event.get("calls"))
            named = ", ".join(str(c) for c in calls)
            salient = f"elided {event.get('count')} old tool results"
            if named:
                salient += f": {_cut(named, 160)}"
        case "compact.deduped":
            calls = _as_list(event.get("calls"))
            named = ", ".join(str(c) for c in calls)
            salient = f"deduplicated {event.get('count')} identical tool results"
            if named:
                salient += f": {_cut(named, 160)}"
        case "compact.thinking_dropped":
            salient = (
                f"dropped thinking from {event.get('messages')} old messages"
                f" ({event.get('chars')} chars)"
            )
        case "compact.gist.done":
            parts = []
            if event.get("gisted"):
                paths = ", ".join(str(p) for p in _as_list(event.get("paths")))
                parts.append(f"{event.get('gisted')} distilled ({_cut(paths, 120)})")
            if event.get("demoted"):
                dem = ", ".join(str(p) for p in _as_list(event.get("demoted_paths")))
                parts.append(f"{event.get('demoted')} demoted ({_cut(dem, 120)})")
            salient = "; ".join(parts)
        case "compact.summarize.done":
            salient = f"restarted on a {event.get('summary_chars')}-char progress summary"
        case "compact.summarize.failed" | "compact.gist.failed":
            salient = _cut(str(event.get("error", "")), 160)
        case "compact.requested":
            focus = str(event.get("focus", ""))
            salient = f"focus: {_cut(focus, 120)}" if focus else "no focus"
        case "compact.restored":
            salient = terminal.escape_unprintable(
                f"Tool results shortened: {event.get('elided')}; "
                f"summaries kept: {event.get('gists')}"
            )
        case "compact.refused":
            salient = _cut(str(event.get("reason", "")), 160)
        case "jail.degraded":
            salient = _cut(" ".join(str(event.get("detail", "")).split()), 160)
        case "mcp.server_unavailable":
            salient = f"{event.get('server')} unavailable: {_cut(str(event.get('error', '')), 120)}"
        case "mcp.tools_skipped":
            named = [t for t in event.get("tools") or () if json_shape.is_object(t)]
            tools = ", ".join(repr(str(t.get("tool", ""))) for t in named)
            salient = _cut(f"{event.get('server')}: {event.get('count')} not offered: {tools}", 160)
        case "nudge.went_quiet":
            salient = transcript_text.asked_again_body(event)
        case "model.web_search":
            salient = transcript_text.web_search_body(event)
        case "skills.warning" | "pack.quarantined":
            salient = _cut(str(event.get("warning", "")), 160)
        case "operator.presence":
            salient = str(event.get("presence", ""))
        case "session.resume":
            salient = f"turn={event.get('turn')} messages={event.get('messages')}"
        case "budget.update":
            usd = event.get("usd_total")
            usd_s = (
                budget_usage.format_usd(usd, partial=bool(event.get("usd_partial")))
                if isinstance(usd, (int, float))
                else f"${usd}"
            )
            salient = f"in={event.get('input_total')} out={event.get('output_total')} {usd_s}"
        case "session.start":
            salient = _cut(str(event.get("user_task", "")), 80)
        case "verify.end":
            dur = event.get("duration_s")
            dur_s = f"{dur:.1f}s" if isinstance(dur, (int, float)) else f"{dur}s"
            label = evidence.result_label(
                event.get("exit_code"), evidence.outcome(event), joiner="="
            )
            salient = f"{label} dur={dur_s}"
            if reason := event.get("reason"):
                salient += f": {reason}"
        case "approval.prompt":
            salient = _cut(str(event.get("prompt", "")), 80)
        case "approval.answer":
            salient = f"id={event.get('id')} approved={event.get('approved')}"
        case "question.prompt":
            qs = _as_list(event.get("questions"))
            first = str(qs[0].get("question", "")) if qs and json_shape.is_object(qs[0]) else ""
            salient = (f"[{len(qs)}] " if len(qs) > 1 else "") + _cut(
                terminal.escape_unprintable(first), 80
            )
        case "question.answer":
            ans = _as_list(event.get("answers"))
            salient = f"id={event.get('id')} answers={len(ans)}"
        case "session.stop":
            salient = f"{event.get('reason', '')} verification={event.get('verification')}"
        case _:
            salient = ""
    line = f"{ts[11:23] if len(ts) > 23 else ts}  {etype:<18}"
    # The scrubber keeps newlines for transcripts; a provider error's SSE dump would paint rows.
    if not salient:
        return line
    scrubbed = terminal.scrub_terminal_controls(f"{line} {salient}")
    return " ".join(scrubbed.split("\n"))
