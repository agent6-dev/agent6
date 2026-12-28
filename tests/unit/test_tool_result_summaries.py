# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""PINNED operator-facing surface: every ToolResult.summary() string.

The `tool.result` event's `summary` is the one-line log/TUI/web line the
operator reads for every dispatched tool. The 8b reshape rewrote it from the
old 12-branch key-sniffer (`summarize_result`, base tree) into per-type
``summary()`` methods on inspection-only equivalence; this file makes each
string a tested contract, so future drift is a deliberate edit here.

Expected strings are derived from the base-tree sniffer branch each wire shape
used to hit, with ONE deliberate change the reshape report itemized: an MCP
``RawResult`` whose opaque payload happens to carry sniffer-matching keys now
summarizes as the generic "ok" (the sniffer used to guess from the keys).

The completeness test walks the concrete subclasses in agent6.tools.results so
a NEW result type cannot ship without pinning its summary here.
"""

from __future__ import annotations

from typing import Any

import pytest

from agent6 import kinds
from agent6.tools import background
from agent6.tools import results as results_mod

_HIT: dict[str, Any] = {"path": "a.py", "line": 1, "text": "x"}
_TASK: dict[str, Any] = {"id": "01A", "title": "t", "status": "pending"}
_LONG_TITLE = "audit the provider transport layer for retry storms and dedupe them all"


def _brief(finding_id: str, status: str) -> results_mod.FindingBrief:
    return results_mod.FindingBrief(
        id=finding_id,
        status=status,
        severity="block",
        location="a.py:1",
        title="t",
        detail="",
    )


# (case id, result, exact expected summary). One row per concrete type, plus a
# second row wherever summary() has a conditional branch (truncated suffix,
# blank-answer counting, title clipping).
CASES: list[tuple[str, results_mod.ToolResult, str]] = [
    # content access
    ("docs_index", results_mod.DocsIndexResult(available=("architecture", "security")), "ok"),
    (
        "docs_content",
        results_mod.DocsContentResult(
            name="security", content="b\n", start_line=2, lines_returned=1, lines_total=3
        ),
        "1 of 3 lines",
    ),
    ("read_file", results_mod.ReadFileResult(content="hi", size=2, lines_total=1), "2 bytes"),
    (
        "read_file_media",
        results_mod.ReadMediaResult(
            media=kinds.MediaAttachment(b"\x89PNG\r\n\x1a\n" + b"\0" * 100, "image/png", "shot.png")
        ),
        "image: shot.png, 1 KiB",
    ),
    (
        "read_file_slice",
        results_mod.ReadFileResult(
            content="b\n", size=2, lines_total=3, start_line=2, lines_returned=1
        ),
        "2 bytes",
    ),
    (
        "read_file_folder",
        results_mod.ListingResult(entries=("a.txt", "b/"), lines_total=2),
        "2 entries",
    ),
    (
        "read_file_folder_range",
        results_mod.ListingResult(
            entries=("b/",), lines_total=1000, start_line=2, hidden=1, truncated=True
        ),
        "1 entries, 1 hidden (truncated)",
    ),
    # filesystem writes
    (
        "apply_edit",
        results_mod.EditResult(applied=("create",), path="new.txt"),
        "create applied",
    ),
    (
        "apply_edit_indent",
        results_mod.EditResult(applied=("replace~indent",), path="src/m.py", diff_omitted=True),
        "replace~indent applied (diff omitted for size)",
    ),
    (
        "apply_edit_multi",
        results_mod.EditResult(applied=("replace", "replace~indent"), path="src/m.py"),
        "2 edits: replace, replace~indent",
    ),
    (
        "apply_edit_repeated",
        results_mod.EditResult(
            applied=("replace", "replace~indent", "replace"), path="src/m.py", diff_omitted=True
        ),
        "3 edits: replace, replace~indent, replace (diff omitted for size)",
    ),
    (
        "apply_patch",
        results_mod.PatchResult(path="f.py", bytes_written=5),
        "patched path=f.py bytes=5",
    ),
    (
        "apply_patch_delete",
        results_mod.PatchResult(path="f.py", bytes_written=0, deleted=("f.py",)),
        "deleted path=f.py",
    ),
    (
        "apply_patch_multi_mixed",
        results_mod.PatchResult(
            path="a.py", bytes_written=2, files=(("a.py", 2),), deleted=("old.py",)
        ),
        "patched 1 files, deleted 1 bytes=2",
    ),
    (
        "preview",
        results_mod.PreviewResult(
            path="f.py",
            diff="-x\n+y\n",
            hunks=1,
            bytes_before=2,
            bytes_after=2,
            truncated=False,
            would_apply=("replace",),
        ),
        "ok",
    ),
    # the web
    (
        "fetch",
        results_mod.FetchResult(
            url="https://x/y", status=200, content_type="text/plain", body="hello"
        ),
        "200 · 5 bytes",
    ),
    # other sessions
    (
        "sessions_roster",
        results_mod.SessionsResult(
            sessions=("[a-b-AAAAAA] ask · 2026-07-31T01:00: q",), session_count=1
        ),
        "1 session",
    ),
    (
        "sessions_read",
        results_mod.SessionEntriesResult(conversation="#1 12:31 operator: hi"),
        "1 session",
    ),
    # background commands
    (
        "background_read",
        results_mod.BackgroundReadResult(
            background.ShellView("bg1", "false", "exited", 1, "", 0.5, False), ""
        ),
        "[bg1] exited (exit 1): false",
    ),
    (
        "background_one",
        results_mod.BackgroundRosterResult(shells=("[bg1] running: sleep 300",)),
        "[bg1] running: sleep 300",
    ),
    (
        "background_many",
        results_mod.BackgroundRosterResult(
            shells=("[bg1] running: a", "[bg2] exited (exit 1): b"), output="x"
        ),
        "2 background",
    ),
    (
        "background_children",
        results_mod.BackgroundRosterResult(shells=(), children=("[run-p1-l1] running: write a",)),
        "[run-p1-l1] running: write a",
    ),
    (
        "parallel_started",
        results_mod.StartedResult(("run-p1-l1", "run-p1-l2"), "m"),
        "dispatched 2",
    ),
    ("parallel_refused", results_mod.StartedResult((), "[parallel] no"), "nothing started"),
    (
        "child_steered",
        results_mod.SteeredResult("run-p1-l1", "steer queued for another turn, if any."),
        "steer queued for another turn, if any.",
    ),
    (
        "child_answered",
        results_mod.ChildAnswerResult("run-p1-l1", "question-3", answered=True),
        "child run-p1-l1 question-3: answered",
    ),
    (
        "child_answered_elsewhere",
        results_mod.ChildAnswerResult("run-p1-l1", "question-3", answered=False),
        "child run-p1-l1 question-3: already answered from another surface",
    ),
    (
        "ask_answered_by_parent",
        results_mod.AnswersResult("question-3", ("pg", ""), answered_by="parent"),
        "1/2 answered by parent",
    ),
    # execution
    (
        "exec",
        results_mod.ExecResult(
            returncode=1, stdout="", stderr="boom", duration_s=0.5, exec_failed=False
        ),
        "exit=1 in 0.5s",
    ),
    (
        "exec_duration_fmt",
        results_mod.ExecResult(
            returncode=0, stdout="", stderr="", duration_s=12.34, exec_failed=False
        ),
        "exit=0 in 12.3s",
    ),
    (
        "exec_timed_out",
        results_mod.ExecResult(
            returncode=124,
            timed_out=True,
            stdout="",
            stderr="",
            duration_s=240.1,
            exec_failed=False,
            timeout_s=240,
        ),
        "exit=124 (timed out at 240s) in 240.1s",
    ),
    (
        "exec_stopped_by_operator",
        results_mod.ExecResult(
            returncode=-15,
            stdout="starting\n",
            stderr="",
            duration_s=8.0,
            exec_failed=False,
            stopped_by_operator=True,
        ),
        "operator's stop ended the command before it finished (8.0s)",
    ),
    (
        "metric",
        results_mod.MetricResult(
            returncode=0,
            stdout="CYCLES: 42",
            stderr="",
            duration_s=0.5,
            exec_failed=False,
            score=42.0,
        ),
        "exit=0 in 0.5s",
    ),
    (
        "metric_timed_out",
        results_mod.MetricResult(
            returncode=124,
            timed_out=True,
            stdout="",
            stderr="",
            duration_s=240.1,
            exec_failed=False,
            score=None,
            timeout_s=240,
        ),
        "exit=124 (timed out at 240s) in 240.1s",
    ),
    # run control
    ("finish_session", results_mod.FinishSessionResult(summary_text="done", result=None), "ok"),
    ("finish_planning", results_mod.FinishPlanningResult(summary_text="s", plan_bytes=7), "ok"),
    (
        "ask_user",
        results_mod.AnswersResult(id="question-1", answers=("yes", "", " ", "no")),
        "2/4 answered",
    ),
    (
        "ask_user_queued",
        results_mod.AnswersResult(id="question-2", status="pending", answers=None),
        "queued",  # the journal keeps the line, so it stays true once an answer lands
    ),
    (
        "ask_user_unanswered",
        results_mod.AnswersResult(id="question-3", status="unanswered", answers=("",)),
        "unanswered",
    ),
    ("findings_none", results_mod.FindingsResult(findings=()), "0 open"),
    (
        "findings_mixed",
        results_mod.FindingsResult(findings=(_brief("f1", "resolved"), _brief("f2", "open"))),
        "1 open, 1 resolved",
    ),
    # DAG
    (
        "add_task",
        results_mod.AddTaskResult(id="01A", parent_id=None, title="t", status="pending"),
        "pending: t",
    ),
    (
        "add_task_title_clipped",
        results_mod.AddTaskResult(id="01A", parent_id=None, title=_LONG_TITLE, status="pending"),
        f"pending: {_LONG_TITLE[:59]}…",
    ),
    ("update_task", results_mod.UpdateTaskResult(id="01A", status="done", title="t"), "done: t"),
    (
        "update_task_title_clipped",
        results_mod.UpdateTaskResult(id="01A", status="done", title=_LONG_TITLE),
        f"done: {_LONG_TITLE[:59]}…",
    ),
    ("list_tasks", results_mod.ListTasksResult(tasks=(_TASK, _TASK), count=2), "2 tasks"),
    # operator knowledge
    (
        "use_skill",
        results_mod.SkillResult(skill="deploy", file="SKILL.md", content="12345"),
        "skill deploy/SKILL.md (5 chars)",
    ),
    ("mcp_search_none", results_mod.MCPSearchResult((), more=False), "0 definitions loaded"),
    (
        "mcp_search_one",
        results_mod.MCPSearchResult(("mcp__docs__lookup",), more=False),
        "1 definition loaded",
    ),
    (
        "mcp_search_more",
        results_mod.MCPSearchResult(tuple(f"mcp__docs__{i}" for i in range(5)), more=True),
        "5 definitions loaded, more match",
    ),
    # MCP passthrough: DELIBERATE change from the base-tree sniffer, which would
    # have guessed "0 matches" from this payload's keys; the opaque server dict
    # now summarizes as the generic "ok" (reshape report, security-adjacent §).
    ("mcp_raw", results_mod.RawResult({"hits": [], "truncated": False}), "ok"),
]


@pytest.mark.parametrize(
    ("result", "expected"), [(r, e) for _, r, e in CASES], ids=[i for i, _, _ in CASES]
)
def test_summary_string_is_pinned(result: results_mod.ToolResult, expected: str) -> None:
    assert result.summary() == expected


def test_base_summary_fallback_is_ok() -> None:
    """A result type without its own summary() reports "ok", not the tool name doubled."""

    class _Minimal(results_mod.ToolResult):
        def to_wire(self) -> dict[str, Any]:
            return {}

    assert _Minimal().summary() == "ok"


def test_every_concrete_result_type_is_pinned() -> None:
    """A new ToolResult subclass cannot ship without pinning its summary here.

    Compares by class NAME over the module's own namespace (not
    ``__subclasses__``, which under the test import layout lists each class
    twice with distinct identities).
    """
    concrete = {
        name
        for name, obj in vars(results_mod).items()
        if isinstance(obj, type)
        and issubclass(obj, results_mod.ToolResult)
        and obj is not results_mod.ToolResult
    }
    covered = {type(r).__name__ for _, r, _ in CASES}
    assert concrete == covered
