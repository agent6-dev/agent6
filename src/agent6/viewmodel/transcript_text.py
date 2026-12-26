# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Render transcript tool previews, salient arguments and marker text."""

from __future__ import annotations

import difflib
import math
import re
import shlex
from collections.abc import Callable, Sequence
from typing import Any

from agent6 import budget_usage, child_records, evidence, grammar, json_shape, kinds, terminal
from agent6.viewmodel import events as viewmodel_events
from agent6.viewmodel import format, review

PRIMARY_ARGS = ("path", "file", "pattern", "query", "command", "cmd", "url", "title", "summary")

# `provider.retry` starts its error with how long the failed attempt took.
_ATTEMPT_TOOK = re.compile(r"after \d+ s(?=: )")


def verify_body(command: str, detail: str = "") -> str:
    """Return a verification marker naming what it waits on or its result."""
    return f"verify: {detail or f'running `{command}`'}"


def verify_result(event: dict[str, Any]) -> str:
    """Return the verification result's badge, reason and duration."""
    label = evidence.result_label(
        event.get("exit_code"), evidence.outcome(event), str(event.get("reason") or "")
    )
    badge = "✓ pass" if event.get("exit_code") == 0 else f"✗ {label}"
    duration = float(event.get("duration_s", 0) or 0)
    return terminal.scrub_terminal_controls(f"{badge} · {duration:.1f}s")


def clip(text: str, n: int = 60) -> str:
    """Return the text as one line of at most `n` characters, an ellipsis marking a cut."""
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "…"


def call_preview(name: str, args: object) -> str:
    """Return a bounded preview of an `apply_edit` call's first hunk, "" for other tools.

    Args:
        name: The tool's name.
        args: The raw args.

    Returns:
        The changed lines of the first edit, clipped, with counts of what was left out.
    """
    if name != "apply_edit" or not json_shape.is_object(args):
        return ""
    edits = args.get("edits")
    if not json_shape.is_array(edits) or not edits:
        return ""
    first = edits[0]
    if not json_shape.is_object(first):
        return ""
    old = str(first.get("old_string", ""))
    new = str(first.get("new_string", ""))
    # The changed lines only: an anchor line the edit re-emits unchanged is not news.
    changed = [
        ln
        for ln in difflib.ndiff(old.splitlines(), new.splitlines())
        if ln[:1] in "+-" and ln[2:].strip()
    ]
    lines = [clip(ln, 120) for ln in changed[:4]]
    if len(changed) > 4:
        lines.append(f"…(+{len(changed) - 4} more changed lines)")
    more = len(edits) - 1
    if more > 0:
        lines.append(f"…(+{more} more edit{'' if more == 1 else 's'})")
    return "\n".join(lines)


def salient_arg(args: object, *, limit: int | None = 60) -> str:
    """Return the one argument worth showing beside a tool name.

    Args:
        args: The raw args; a non-dict is tolerated.
        limit: The length of the one line it is clipped to; None leaves it uncut.

    Returns:
        An argv as a shell line, a question's text, the first primary arg found, else
        the first pair; "" when there are no args.
    """
    if not json_shape.is_object(args) or not args:
        return ""

    def cut(text: str) -> str:
        return text if limit is None else clip(text, limit)

    argv = args.get("argv")
    if json_shape.is_array(argv) and argv:
        return cut(shlex.join(str(a) for a in argv))
    questions = args.get("questions")
    if json_shape.is_array(questions) and questions:
        first = questions[0]
        q = first.get("question", "") if json_shape.is_object(first) else str(first)
        more = f" (+{len(questions) - 1})" if len(questions) > 1 else ""
        return cut(str(q)) + more
    for key in PRIMARY_ARGS:
        value = args.get(key)
        if isinstance(value, (str, int)):
            text = format.tool_path(str(value)) if key in format.PATH_KEYS else str(value)
            return cut(text)
    key, value = next(iter(args.items()))
    return cut(f"{key}={value}")


def head_shows_every_arg(args: object) -> bool:
    """Return whether a tool's head, its `salient_arg`, shows every argument whole.

    Args:
        args: The raw args; a non-dict is tolerated.

    Returns:
        True for no args, or for one plain value or argv the head leaves uncut; a list or a
        mapping, such as questions with their options, never reads whole on one line.
    """
    if not json_shape.is_object(args) or not args:
        return True
    (key, value), *more = args.items()
    if more or (key != "argv" and isinstance(value, (dict, list))):
        return False
    return salient_arg(args) == salient_arg(args, limit=None)


def parallel_group_label(event: dict[str, Any]) -> str:
    """Return the group's label: `group <name>`, or "parallel" for an unnamed one."""
    group = str(event.get("group", "")).strip()
    return f"group {group}" if group else "parallel"


def parallel_dispatched_body(event: dict[str, Any]) -> str:
    """Word a dispatched group: how many children for how many tasks, and which.

    Args:
        event: The `parallel.dispatched` event.

    Returns:
        The head line, then one bullet per task; an event carrying no child count
        names the tasks alone.
    """
    tasks_raw = event.get("tasks")
    tasks = [str(t).strip() for t in tasks_raw] if json_shape.is_array(tasks_raw) else []
    n = len(tasks)
    if event.get("source") == "panel":
        head = f"dispatched {n} reviewer{'' if n == 1 else 's'} ({parallel_group_label(event)})"
        return "\n".join([head, *(f"• {clip(t, 80)}" for t in tasks if t)])
    count = event.get("child_count")
    if isinstance(count, int) and not isinstance(count, bool):
        what = format.child_count(count) + (f" for {n} tasks" if n > 1 else "")
    else:
        what = f"{n} parallel task{'' if n == 1 else 's'}"
    head = (
        f"dispatched {what} ({parallel_group_label(event)});"
        " children run detached, listed under this session"
    )
    return "\n".join([head, *(f"• {clip(t, 80)}" for t in tasks if t)])


def parallel_compared_body(event: dict[str, Any]) -> str:
    """Word a group's ranking: best first, each with its gate verdict and cost.

    Args:
        event: The `parallel.compared` event.

    Returns:
        The head line naming who ranked, one line per candidate, then the judge's rationale.
    """
    raw = event.get("ranking")
    rows = [r for r in raw if json_shape.is_object(r)] if json_shape.is_array(raw) else []
    by = str(event.get("ranked_by", "")).strip() or "?"
    count = grammar.plural(len(rows), "candidate")
    head = f"compared {parallel_group_label(event)}: {count}, ranked by {by}"
    lines = [head]
    for rank, r in enumerate(rows, start=1):
        cost = r.get("cost_usd")
        cost_s = budget_usage.format_usd(float(cost)) if isinstance(cost, (int, float)) else "?"
        # The listings' cell, when the event carries it (plan points, or both).
        cell = r.get("cost")
        if isinstance(cell, str) and cell:
            cost_s = cell
        lines.append(f"{rank}. {r.get('session_id', '?')}  {r.get('verify', '?')}  {cost_s}")
    if rationale := str(event.get("rationale", "")).strip():
        lines.append(f"judge: {rationale}")
    return "\n".join(lines)


def parallel_returned_body(event: dict[str, Any]) -> str:
    """Describe a completed dispatch without implying that anything merged.

    Args:
        event: The `parallel.returned` event.

    Returns:
        The head line, then one line per child.
    """
    children_raw = event.get("children")
    children = (
        [ln for ln in children_raw if json_shape.is_object(ln)]
        if json_shape.is_array(children_raw)
        else []
    )
    panel = event.get("source") == "panel"
    head = (
        f"reviewers returned ({parallel_group_label(event)}): {len(children)}"
        if panel
        else f"{parallel_group_label(event)} complete: {format.child_count(len(children))}"
    )
    return "\n".join([head, *(_returned_child(ln, panel=panel) for ln in children)])


def _returned_child(row: dict[str, object], *, panel: bool) -> str:
    """Return one child of a `parallel.returned` event: how it ended, then its merge."""
    raw_end, raw_merge = row.get("end"), row.get("merge")
    end: dict[str, object] = raw_end if json_shape.is_object(raw_end) else {}
    merge: dict[str, object] = raw_merge if json_shape.is_object(raw_merge) else {}
    end_status, merge_status = str(end.get("status") or ""), str(merge.get("status") or "")
    if panel and end_status in ("finished", "stopped"):
        word = "returned"  # a reviewer has no work to merge; its verdict follows in the panel
    elif merge_status == "merged":
        word = "merged into parent chain"
    elif end_status in ("stopped", "failed", "never_started"):
        word = end_status.replace("_", " ")
    else:
        word = merge_status.replace("_", " ")
    parts = [word, str(row.get("session_id", "?"))]
    if ref := str(end.get("ref") or "").strip():
        parts.append(ref)
        if isinstance(count := end.get("commits"), int):
            parts.append(f"{count} {'commit' if count == 1 else 'commits'}")
    parts.append(str(merge.get("sha") or "").strip()[:12])
    stop = str(end.get("stopped_by") or "")
    parts.append(child_records.STOP_WORDS.get(stop, stop) if stop else "")
    clone = str(end.get("kept_clone") or "")
    if end_status == "stopped" and merge_status in ("", "no_changes", "retained"):
        parts.append(child_records.stopped_work("retained" if ref else "", clone))
        clone = ""
    conflicts = merge.get("conflicts")
    if merge_status == "conflict" and json_shape.is_array(conflicts) and conflicts:
        parts.append(f"merge conflict in {', '.join(str(c) for c in conflicts)}")
    error = str(end.get("error") or "")
    if end_status == "failed":
        error = child_records.failure_label(error)
    # A failed import's error names no path: the line says where the clone is.
    unmerged = str(merge.get("error") or "").strip()
    parts.extend((error.strip(), unmerged and child_records.error_with_clone(unmerged, clone)))
    return "  ".join(part for part in parts if part)


def child_activity_body(event: dict[str, Any]) -> str:
    """Return what happened to a child; a stop's cause stands in for the bare verb."""
    child, detail = event.get("child", "?"), str(event.get("detail") or "")
    activity = str(event.get("activity", "?"))
    if activity == "failed" and detail.endswith(")"):
        head, _, error = detail.partition(" (")
        if head == "no result" or head in (
            f"{stop}: no result" for stop in child_records.STOP_WORDS.values()
        ):
            detail = f"{head} ({child_records.failure_label(error[:-1])})"
    if activity == "stopped" and detail in child_records.STOP_WORDS.values():
        return f"child {child} {detail}"
    return f"child {child} {activity.replace('_', ' ')}" + (f": {detail}" if detail else "")


def child_merge_body(event: dict[str, Any]) -> str:
    """Return the result of a requested child merge."""
    child = event.get("child", "?")
    status = str(event.get("status", ""))
    if status == "merged":
        return f"child {child} merged into parent chain at {str(event.get('sha', ''))[:12]}"
    if status not in ("conflict", "failed", "no_changes"):
        return f"child {child}: unsupported merge outcome {status!r}"
    conflicts = event.get("conflicts")
    named = json_shape.is_array(conflicts) and conflicts
    why = (
        str(event.get("error") or "")
        or (f"merge conflict in {', '.join(str(c) for c in conflicts)}" if named else "")
        or status.replace("_", " ")
    )
    return f"child {child} not merged ({event.get('ref', '?')}): {why}"


def parallel_failed_body(event: dict[str, Any]) -> str | None:
    """Word a dispatch failure.

    Args:
        event: The `parallel.failed` event.

    Returns:
        The dispatch error when the event carries one; None for a failure after the children
        ran, whose return event or end summary already showed each child's status.
    """
    error = str(event.get("error", "")).strip()
    return f"{parallel_group_label(event)} dispatch failed: {error}" if error else None


def mcp_unavailable_body(event: dict[str, Any]) -> str:
    """Word an MCP server that did not start: the error and the tools it costs.

    Args:
        event: The `mcp.server_unavailable` event.

    Returns:
        The error, which names the server, and the consequence.
    """
    error = str(event.get("error", "")).strip()
    if not error:
        server = str(event.get("server", "")).strip() or "(unnamed)"
        return f"MCP server {server!r} is unavailable; its tools are missing"
    return f"{error}; its tools are missing"


def mcp_tools_skipped_body(event: dict[str, Any]) -> str:
    """Word the tools of one MCP server that are not offered to the model.

    Args:
        event: The `mcp.tools_skipped` event.

    Returns:
        A line per named tool with why, then one counting the tools the event does not name.
    """
    server = str(event.get("server", ""))
    tools = [t for t in event.get("tools") or () if json_shape.is_object(t)]
    lines = [
        f"tool {str(t.get('tool', ''))!r} of MCP server {server!r} is not offered to the model:"
        f" {str(t.get('reason', '')).strip()}"
        for t in tools
    ]
    count = event.get("count")
    if isinstance(count, int) and count > len(tools):
        lines.append(
            f"and {count - len(tools)} more tools of MCP server {server!r}"
            " are not offered to the model"
        )
    return "\n".join(lines)


def web_search_body(event: dict[str, Any]) -> str:
    """Word a hosted web search: its query, an outcome other than completed, then its URLs.

    Args:
        event: The `model.web_search` event.

    Returns:
        One line; the query and URLs are provider text, scrubbed of terminal controls.
    """
    query = " ".join(str(event.get("query", "")).split())
    status = str(event.get("status") or "")
    raw = event.get("urls")
    urls = [str(url) for url in raw] if json_shape.is_array(raw) else []
    head = (f"Search: {query}" if query else "Search") + (
        f" ({status})" if status not in ("", "completed") else ""
    )
    line = " · ".join(part for part in (head, " ".join(urls)) if part)
    return " ".join(terminal.scrub_terminal_controls(line).split())


def failed_attempt(event: dict[str, Any]) -> tuple[str, str]:
    """Split a `provider.retry` event into the attempt that failed and its error.

    Args:
        event: The `provider.retry` event.

    Returns:
        `attempt 5 failed after 3 s`, without the seconds where the event records none, and the
        error on one line.
    """
    attempt = f"attempt {event.get('attempt', '?')} failed"
    error = " ".join(terminal.scrub_terminal_controls(str(event.get("error", ""))).split())
    if took := _ATTEMPT_TOOK.match(error):
        return f"{attempt} {took[0]}", error[took.end() + 2 :]
    return attempt, error


def next_attempt(event: dict[str, Any]) -> str:
    """Return the end of a `provider.retry` line: `; next attempt in 3 s`, "" without a wait."""
    delay = viewmodel_events.retry_delay(event)
    return f"; next attempt in {math.ceil(delay)} s" if delay else ""


def provider_retry_body(event: dict[str, Any], *, repeats: bool = False) -> str:
    """Word a provider error the run retries.

    Args:
        event: The `provider.retry` event.
        repeats: An earlier line names the same error, so this one does not.

    Returns:
        One line with the attempt that failed, how long it took, its error and the wait for the
        next attempt.
    """
    attempt, error = failed_attempt(event)
    line = f"{attempt}: same error" if repeats else f"provider error, retrying ({attempt}): {error}"
    return line + next_attempt(event)


def compact_requested_body(event: dict[str, Any]) -> str:
    """Return the line for a compaction request, with its focus."""
    focus = str(event.get("focus", "")).strip()
    return f"compaction requested: {focus}" if focus else "compaction requested"


def task_queued_body(event: dict[str, Any]) -> str:
    """Return the line for a queued task; it reaches the model when the frontier gets there."""
    return f"task queued: {str(event.get('title', '')).strip()}".rstrip(": ")


def task_retired_body(event: dict[str, Any]) -> str:
    """Return the line for a retired task."""
    return f"task retired: {str(event.get('title', '')).strip()}".rstrip(": ")


def standing_set_body(event: dict[str, Any]) -> str:
    """Return the line for the standing goal the operator set."""
    return f"standing goal: {str(event.get('title', '')).strip()}".rstrip(": ")


def compact_cleared_body(event: dict[str, Any]) -> str:
    """Return the message counts for a restart without a summary."""
    dropped = viewmodel_events.as_int(event.get("dropped_messages"))
    kept = viewmodel_events.as_int(event.get("kept_messages"))
    return grammar.clear_line(
        dropped,
        reason=str(event.get("reason", "")),
        kept=[grammar.plural(kept, "message")] if kept else [],
    )


def compact_too_long_body(event: dict[str, Any]) -> str:
    """Return the line for a length refusal before or after compaction."""
    if event.get("compacted") is True:
        return "Request still too long after compaction."
    return "Request too long. Compacting once."


def compact_done_body(event: dict[str, Any]) -> str:
    """Return the line for a tier-2 compaction: the summary's size and the messages kept."""
    chars = viewmodel_events.as_int(event.get("summary_chars"))
    kept = viewmodel_events.as_int(event.get("kept_messages"))
    return f"context compacted: {chars:,}-char summary, {kept} recent messages kept verbatim"


def directive_refused_body(event: dict[str, Any]) -> str:
    """Return the line for a directive the loop refused, which takes the composer's word back."""
    kind, text = str(event.get("kind", "")), str(event.get("text", "")).strip()
    error = str(event.get("error", "")).strip()
    named = f" ({text[:60]})" if text else ""
    return f"{kind} request refused{named}: {error}"


def compact_failed_body(event: dict[str, Any]) -> str:
    """Return the line for a failed compaction, with its error."""
    error = str(event.get("error", "")).strip()
    return f"compaction failed: {error}" if error else "compaction failed"


def compact_refused_body(event: dict[str, Any]) -> str:
    """Return the line for a refused compaction, with its reason."""
    reason = str(event.get("reason", "")).strip()
    return f"compaction refused: {reason}" if reason else "compaction refused"


def jail_degraded_body(event: dict[str, Any]) -> str:
    """Return the line for a degraded sandbox, with its reason."""
    detail = " ".join(str(event.get("detail", "")).split())
    return f"sandbox degraded: {detail}" if detail else "sandbox degraded"


def agents_md_loaded_body(event: dict[str, Any]) -> str:
    """Return the line for an AGENTS.md a path tool's touch gave the run.

    Args:
        event: The `agents_md.loaded` event.

    Returns:
        The file loaded; for one that did not fit, that the model got its path and size only.
    """
    path = terminal.printable_name(str(event.get("path", "")))
    if event.get("whole", True):
        return f"loading {path}"
    size = int(event.get("size_bytes", 0) or 0)
    return (
        f"WARNING: {path} ({size:,} bytes) did not fit in the tool result;"
        " the model got its path and size, not its text"
    )


def _metric_refusal(event: dict[str, Any]) -> str:
    """Return the budget share that sent an early finish of a metric run back."""
    left = event.get("budget_remaining")
    share = f"{left:.0%}" if isinstance(left, float) else "part"
    return f"{share} of the metric run's budget is left"


# Why a declared end went back to the model, by the row that records it.
_END_REFUSALS: dict[str, Callable[[dict[str, Any]], str]] = {
    "finish.refused.children": lambda e: (
        "pending children: " + ", ".join(str(s) for s in (e.get("children") or ()))
    ),
    "finish.refused.contract": lambda e: (
        "the result does not fit its schema: " + "; ".join(str(p) for p in e.get("problems") or ())
    ),
    "finish.refused.metric": _metric_refusal,
    "finish.refused.review": lambda _e: "the review panel rejected it",
    "finish.refused.tasks": lambda _e: "tasks are open",
    "finish.refused.verify": lambda _e: "the gate did not certify the tree",
    "standing.resumed": lambda _e: "the standing goal goes on",
}


def end_refusal(event: dict[str, Any]) -> str:
    """Return why a row sent a declared end back to the model, "" for any other row."""
    why = _END_REFUSALS.get(str(event.get("type", "")))
    return f"refused: {terminal.scrub_terminal_controls(why(event))}" if why else ""


def refused_end_body(event: dict[str, Any]) -> str:
    """Return the line for a refused end that no finish call declared."""
    end = event.get("trigger") or event.get("ending") or "finish_session"
    return f"{end} {end_refusal(event)}"


def _argv(value: object) -> str:
    """Return a recorded command as a shell would take it; "" for none."""
    return shlex.join(str(word) for word in value) if json_shape.is_array(value) else ""


def verify_inferred_body(event: dict[str, Any]) -> str | None:
    """Return the line of a gate adopted or dropped during a session.

    Args:
        event: A `verify.inferred` event.

    Returns:
        The line; None for the gate of a start, which the settings line shows.
    """
    if event.get("adopted_at") is None:
        return None
    if command := _argv(event.get("command")):
        return f"verify gate adopted from {event.get('source', '')}: {command}"
    dropped = _argv(event.get("dropped"))
    # A row of an older journal holds neither the argv nor the reason.
    named = f" ({event.get('why', '')}): {dropped}" if dropped else ""
    return f"WARNING: verify gate dropped{named}"


def verify_scoped_body(event: dict[str, Any]) -> str:
    """Return the line of a gate that overran and now runs the tests nearest the change."""
    paths = event.get("paths")
    count = len(paths) if json_shape.is_array(paths) else 0
    return f"WARNING: verify gate overran; it now runs {grammar.plural(count, 'test file')}"


def verify_swapped_body(event: dict[str, Any]) -> str:
    """Return the line of a gate that a resume changed, added or removed."""
    was, now = _argv(event.get("was")) or "none", _argv(event.get("now")) or "none"
    return f"verify gate changed on resume: was {was}, now {now}"


def git_errors_words(command: str, found: Sequence[object]) -> str:
    """Return what a git command that exited 0 with errors did, for a warning of any surface."""
    return f"{command} succeeded with errors: {'; '.join(str(line) for line in found)}"


def git_errors_body(event: dict[str, Any]) -> str:
    """Return the warning of a `git.errors` row."""
    found = event.get("errors")
    lines = found if json_shape.is_array(found) else []
    return f"WARNING: {git_errors_words(str(event.get('command', '')), lines)}"


def driver_set_body(event: dict[str, Any]) -> str:
    """Return the line of a change of the session's driver: the driver now, and the one before.

    Args:
        event: A `driver.set` event.

    Returns:
        `now PROVIDER/MODEL (ROLE), effort LEVEL (was PROVIDER/MODEL, effort LEVEL)`; a role
        stands unless it is the own role of the row's mode, and an effort that is not sent reads
        `auto`.
    """
    # A row of an older journal has no mode, and a newer agent6 can write one this one lacks.
    kind = kinds.SESSION_KINDS.get(str(event.get("mode", "")))
    own = kind.role if kind is not None else ""

    def words(driver: dict[str, Any]) -> str:
        role = str(driver.get("role", ""))
        named = format.format_driver(
            f"{driver.get('provider', '')}/{driver.get('model', '')}", "" if role == own else role
        )
        return f"{named}, effort {driver.get('effort') or 'auto'}"

    was = event.get("was")
    return f"now {words(event)} (was {words(was if isinstance(was, dict) else {})})"


def asked_again_body(event: dict[str, Any]) -> str:
    """Return the line for a reply with no complete tool call that the model was asked again after.

    Args:
        event: The `nudge.went_quiet` event; an older row does not say what cut the reply off.

    Returns:
        How the reply ended and what it left out, the count of the streak's notices, and the key
        that sets the output cap where the cap ended the reply.
    """
    again = f"asked again ({event.get('nudges_used', '?')} of {event.get('nudges_max', '?')})"
    if not (cut := event.get("cut")):
        return f"the model's reply was empty; {again}"
    tokens = int(event.get("output_tokens", 0) or 0)
    lacks = "no text and no tool call" if event.get("starved") else "no complete tool call"
    line = (
        f"the model's reply {kinds.REPLY_CUT_WORDS[cut]} after {tokens:,} output tokens,"
        f" with {lacks}; {again}"
    )
    return f"{line}. {setting} sets the cap." if (setting := event.get("setting")) else line


# Events that render as a marker between turns; a builder returning None renders nothing.
MARKER_BODIES: dict[str, Callable[[dict[str, Any]], str | None]] = {
    "agents_md.loaded": agents_md_loaded_body,
    "skills.warning": lambda event: f"skills: WARNING: {event.get('warning', '')}",
    "review.start": review.rules_notice,
    "mcp.server_unavailable": mcp_unavailable_body,
    "mcp.tools_skipped": mcp_tools_skipped_body,
    "model.web_search": web_search_body,
    "nudge.went_quiet": asked_again_body,
    "jail.degraded": jail_degraded_body,
    "pack.quarantined": lambda event: f"WARNING: {event.get('warning', '')}",
    "steer.parent": lambda e: f"parent: {e.get('text', '')}",
    "finish.refused.children": refused_end_body,
    "finish.refused.contract": refused_end_body,
    "finish.refused.metric": refused_end_body,
    "finish.refused.review": refused_end_body,
    "finish.refused.tasks": refused_end_body,
    "finish.refused.verify": refused_end_body,
    "parallel.child_activity": child_activity_body,
    "parallel.child_merged": child_merge_body,
    "parallel.child_continued": lambda e: (
        f"child {e.get('child', '?')} continued ({e.get('sequence', '?')})"
    ),
    "parallel.dispatched": parallel_dispatched_body,
    "parallel.returned": parallel_returned_body,
    "parallel.failed": parallel_failed_body,
    "parallel.compared": parallel_compared_body,
    "task.queued": task_queued_body,
    "task.retired": task_retired_body,
    "standing.set": standing_set_body,
    "directive.refused": directive_refused_body,
    "compact.requested": compact_requested_body,
    "compact.cleared": compact_cleared_body,
    "compact.cold_start": lambda e: str(e.get("message", "")),
    "driver.set": driver_set_body,
    "git.errors": git_errors_body,
    "verify.inferred": verify_inferred_body,
    "verify.scoped": verify_scoped_body,
    "verify.swapped": verify_swapped_body,
    "compact.summarize.done": compact_done_body,
    "compact.summarize.failed": compact_failed_body,
    "compact.too_long": compact_too_long_body,
    "compact.refused": compact_refused_body,
}
