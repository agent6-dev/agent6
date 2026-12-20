# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Post-dispatch helpers: the jail env, metric parsing, argument previews and result shaping."""

from __future__ import annotations

import math
import os
import pathlib
import re
from typing import Any

from agent6 import json_shape, kinds, terminal
from agent6.sandbox import capture
from agent6.sessions import objects
from agent6.tools import results, schema

PASSTHROUGH_ENV_KEYS = ("LANG", "LC_ALL", "TERM", "CI")


def passthrough_env() -> dict[str, str]:
    """Return the environment variables a jailed command inherits from the agent."""
    return {k: os.environ[k] for k in PASSTHROUGH_ENV_KEYS if k in os.environ}


_NUMBER = re.compile(
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|(?<!\w)[+-]?(?:nan|inf(?:inity)?)(?!\w))",
    re.IGNORECASE,
)


_CAPTURE_INCOMPLETE = re.compile(
    r"^\[agent6-jail] output capture (?:ended early|failed):", re.MULTILINE
)


def metric_match(text: str, pattern: str | None) -> re.Match[str] | None:
    """Return the score capture, or the last number when the operator gave no pattern."""
    if pattern is not None:
        try:
            return re.search(pattern, text)
        except re.error:
            return None
    text = terminal.scrub_terminal_escapes(text).removesuffix("\n[agent6-jail] timeout")
    # Only output after the last unknown bytes can establish a last printed number.
    start = 0
    for gap in capture.GAP.finditer(text):
        start = gap.end()
    last = None
    for match in _NUMBER.finditer(text, start):
        last = match
    if start and last and text[start : last.start()] in ("", "e", "E"):
        return None  # the retained tail may start inside a number or its exponent
    return last


def parse_metric_score(stdout: str, stderr: str, *, pattern: str | None) -> float | None:
    """Apply the metric regex to the combined output and read its first capture group.

    The harness and the tool handler score the same command output through this one parser.

    Args:
        stdout: The command's stdout.
        stderr: The command's stderr.
        pattern: The regex whose first group is the score, or None for the last number.

    Returns:
        The score, or None when the regex does not compile, does not match, or captures a
        non-number; the caller treats that as no score this turn.
    """
    if pattern is None and _CAPTURE_INCOMPLETE.match(stderr.rstrip().rpartition("\n")[2]):
        return None
    m = metric_match(f"{stdout}\n{stderr}", pattern)
    if m is None:
        return None
    try:
        value = float(m.group(1))
        return value if math.isfinite(value) else None
    except (ValueError, IndexError, TypeError):
        # TypeError: a capture group that did not take part in the match yields None.
        return None


def truncate_args(raw: dict[str, Any], *, max_value_chars: int = 200) -> dict[str, Any]:
    """Return an argument preview for telemetry, clipped at every depth.

    Strings longer than `max_value_chars` and lists longer than 10 items are clipped (an
    apply_edit's `edits` is a short list of dicts whose strings hold whole files).

    Args:
        raw: The tool call's arguments.
        max_value_chars: The longest string kept whole.

    Returns:
        The clipped arguments.
    """
    return {k: _clip_value(v, max_value_chars) for k, v in raw.items()}


def _clip_value(v: object, max_value_chars: int) -> object:
    if isinstance(v, str):
        return v if len(v) <= max_value_chars else v[:max_value_chars] + f"… ({len(v)} chars)"
    if json_shape.is_object(v):
        return truncate_args(v, max_value_chars=max_value_chars)
    if isinstance(v, dict):  # Calls made in Python can nest dicts with non-string keys.
        entries: dict[object, object] = v
        return {k: _clip_value(x, max_value_chars) for k, x in entries.items()}
    if json_shape.is_sequence(v):
        items = [_clip_value(x, max_value_chars) for x in v[:10]]
        return [*items, f"… ({len(v)} items)"] if len(v) > 10 else items
    return v


# Tools whose tool.result event carries a capped output tail, so logs.jsonl shows the output.
_EXEC_OUTPUT_TOOLS = frozenset({schema.RunCommandInput.TOOL_NAME, schema.RunMetricInput.TOOL_NAME})
_TOOL_OUTPUT_TAIL = 2000  # chars, matching verify.end's stdout_tail/stderr_tail

_READ_HEAD_LINES = 6
_READ_HEAD_CHARS = 300


def tool_result_fields(
    name: str, result: results.ToolResult, objects_dir: pathlib.Path | None = None
) -> dict[str, Any]:
    """Return what a tool's result adds to its tool.result event, else {}.

    The written paths let a resume tell the run's own untracked files from the operator's.

    Args:
        name: The tool's name.
        result: The tool's result.
        objects_dir: The session's object directory, where an edit's texts are published;
            None journals no file change.

    Returns:
        A command's outcome, read_file's head preview and line count, or the paths an edit or
        patch wrote with each file's change.
    """
    if isinstance(result, results.EditResult):
        return {"paths": [result.path], **_changes(result.changes, objects_dir)}
    if isinstance(result, results.PatchResult):
        written = [p for p, _ in result.files] or [result.path]
        return {
            "paths": [p for p in written if p not in result.deleted],
            **_changes(result.changes, objects_dir),
        }
    if isinstance(result, results.ExecResult | results.MetricResult):
        return command_outcome(name, result)
    if result.attachment is not None:
        return {"attachment": result.attachment.metadata(), "head_tail": result.summary()}
    if isinstance(result, results.ReadFileResult):
        head = "\n".join(result.content.splitlines()[:_READ_HEAD_LINES])
        return {
            "head_tail": head[:_READ_HEAD_CHARS],
            "lines_total": result.lines_total,
        }
    return {}


def _changes(
    changes: tuple[results.FileChange, ...], objects_dir: pathlib.Path | None
) -> dict[str, Any]:
    """Return the event's `changes`, each side published as a session object, else {}."""
    if objects_dir is None or not changes:
        return {}

    def ref(text: str | None) -> dict[str, str] | None:
        return None if text is None else objects.put(text, objects_dir)

    return {
        "changes": [
            {"path": change.path, "before": ref(change.before), "after": ref(change.after)}
            for change in changes
        ]
    }


def command_outcome(name: str, result: results.ExecResult | results.MetricResult) -> dict[str, Any]:
    """Return a command's outcome as the tool.result event carries it.

    Args:
        name: The tool's name.
        result: The command's result.

    Returns:
        The exit code, duration, deadline and start failure; the background handle, the
        operator's stop and the refused connections when set; for run_command and
        run_metric_command both output tails, each marked when it is a cut.
    """
    fields: dict[str, Any] = {
        "exit_code": result.returncode,
        "duration_s": result.duration_s,
        "timed_out": result.timed_out,
        "exec_failed": result.exec_failed,
    }
    if isinstance(result, results.ExecResult):
        if result.background_id:
            fields["background_id"] = result.background_id
        if result.stopped_by_operator:
            fields["stopped_by_operator"] = True
    if result.network:
        fields["network"] = list(result.network)
    if name in _EXEC_OUTPUT_TOOLS:
        fields.update(
            stdout_tail=result.stdout[-_TOOL_OUTPUT_TAIL:],
            stderr_tail=result.stderr[-_TOOL_OUTPUT_TAIL:],
            stdout_truncated=tail_truncated(result.stdout, result.stdout_truncated),
            stderr_truncated=tail_truncated(result.stderr, result.stderr_truncated),
        )
    return fields


def tail_truncated(text: str, capture_truncated: bool | None) -> bool | None:
    """Return whether a journaled tail is a cut; None when the capture's end is unknown."""
    return True if len(text) > _TOOL_OUTPUT_TAIL else capture_truncated


def clip_tail(text: str, limit: int = 20_000) -> str:
    """Return the last `limit` chars after scrubbing escapes, naming what was dropped."""
    text = terminal.scrub_terminal_escapes(text)
    if len(text) <= limit:
        return text
    return f"... {len(text) - limit} earlier chars clipped ...\n" + text[-limit:]


def exec_result(res: kinds.CommandResult, *, timeout_s: float = 0.0) -> results.ExecResult:
    """Return the model's view of a finished command: the tails of both streams."""
    incomplete = "[agent6-jail] output capture ended early:" in res.stderr

    def truncated(text: str) -> bool | None:
        if (
            len(terminal.scrub_terminal_escapes(text)) > 20_000
            or capture.GAP.search(text) is not None
        ):
            return True
        return None if incomplete else False

    return results.ExecResult(
        returncode=res.returncode,
        stdout=clip_tail(res.stdout),
        stderr=clip_tail(res.stderr),
        stdout_truncated=truncated(res.stdout),
        stderr_truncated=truncated(res.stderr),
        duration_s=res.duration_s,
        exec_failed=res.exec_failed,
        timeout_s=timeout_s,
        timed_out=res.timed_out,
    )
