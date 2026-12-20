# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Hold the harness's mid-run notices: when the loop speaks and what it says.

Each nudge is a threshold and a directive, injected as a user-role harness message. The loop
detects and injects; this module holds the tuning values and the words.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Sequence

from agent6 import budget, grammar
from agent6.prompts import notices

# No-progress guard (run mode): consecutive verify failures sharing one normalized signature.
# A green verify or a different failure resets the streak (evidence: bench/coreagent/FINDINGS.md).
NO_PROGRESS_NUDGE_AFTER = 4
NO_PROGRESS_ESCALATE_AFTER = 7
# Both nudges delivered and unheeded: the run stops.
NO_PROGRESS_STOP_AFTER = 10

# Tool-error guard (run mode): consecutive tool calls raising the same error, digits stripped.
# Any successful call, or a different error, resets it.
TOOL_ERROR_NUDGE_AFTER = 3
TOOL_ERROR_ESCALATE_AFTER = 5
TOOL_ERROR_STOP_AFTER = 8

TOOL_ERROR_NUDGE = notices.render(
    notices.Topic.TOOL,
    "The last three tool calls failed with the same error; the run ends at the eighth in a row.",
)
TOOL_ERROR_ESCALATION = notices.render(
    notices.Topic.TOOL,
    "Five consecutive tool calls failed with the same error signature;"
    " the run ends after eight consecutive failures with that signature.",
)

# A streak of ToolDeniedError refusals: the call was refused, not malformed.
TOOL_DENIED_NUDGE = notices.render(
    notices.Topic.TOOL,
    "Refused by policy, not a failure: the same call gets"
    " the same refusal, and the refusal names what applies. Tools that need no"
    " approval, and finish_session, are available.",
)


# The repeat notice: the same (tool, args) call this many times in a row.
LOOP_GUARD_NOTICE_AFTER = 3


def loop_guard_words(tool: str, streak: int, threshold: int) -> str:
    """Return the notice after a streak of identical calls of one tool."""
    limit = f"; the run ends at {threshold}" if threshold > 0 else ""
    return notices.render(
        notices.Topic.LOOP,
        f"You have called `{tool}` with"
        f" identical arguments {streak} times in a row{limit}."
        " Re-issuing the same call will not move the run forward. Change"
        " your approach: try different arguments, a different"
        " tool, commit to an edit, or call `finish_session` if"
        " you have already done what the task requires.",
    )


def plan_finish_words(turns: int, remaining: float | None) -> str:
    """Return the plan pass's finish notice: the turns completed, and the budget left once spent."""
    words = "finish_planning has not been called"
    if turns:
        words += f" after {grammar.plural(turns, 'turn')}"
    # A full reading is an unspent budget or a tracker with no cap: neither is a fact to report.
    if remaining is not None and remaining < 1:
        words += (
            f", with {remaining:.0%} of the budget left; the loop halts when a cap is crossed, and"
        )
    else:
        words += ";"
    return notices.render(
        notices.Topic.FINISH, words + " the plan exists only once finish_planning writes it."
    )


def unreachable_tool_notice(binary: str) -> str:
    """Return the notice for two sandbox exec failures."""
    return notices.render(
        notices.Topic.TOOL,
        f"`{binary}` is an executable file on this machine, and the sandbox has failed"
        " to execute it twice in a row.",
    )


# The empty turn (no text, no tool_use); a starved reasoner gets its own nudge below.
WENT_QUIET_NUDGE = notices.render(
    notices.Topic.TURN,
    "Your previous turn was empty (no text, no tool call); this"
    " message is the harness's. A tool call continues the run; finish_session"
    " ends it.",
)


def reasoning_starved_nudge(output_tokens: int) -> str:
    """Return the nudge after a turn that spent its whole output cap on reasoning."""
    return notices.render(
        notices.Topic.TURN,
        f"Your previous turn spent its whole output budget ({output_tokens}"
        " tokens) on reasoning, with no visible content and no tool call; this"
        " message is the harness's. A tool call continues the run; finish_session"
        " ends it.",
    )


# A verify that failed at once with one of these ran no tests: the runner itself is absent.
_VERIFY_DEAD_SIGNATURES = (
    "no module named pytest",
    "no module named _pytest",
    "no module named nose",
    "command not found",
    "no such file or directory",
    "can't open file",
    "is not recognized as an internal or external command",
    "importerror while loading conftest",
)


def unrunnable_signature(argv: tuple[str, ...], rc: int | None, stdout: str, stderr: str) -> str:
    """Return why an adopted gate cannot run here, or "" for an ordinary red.

    Exit 127 (no such executable), or "No module named <mod>" naming the module the adopted
    `-m <mod>` runs. A failing suite exits 1 or 2 with test output and matches neither.

    Args:
        argv: The gate's argv.
        rc: Its exit code, or None.
        stdout: Its stdout.
        stderr: Its stderr.

    Returns:
        The reason, or "".
    """
    if rc == 127:
        return "exit 127, the command is not found"
    if "-m" in argv:
        mod = argv[argv.index("-m") + 1] if argv.index("-m") + 1 < len(argv) else ""
        blob = f"{stdout}\n{stderr}".lower()
        if mod and f"no module named {mod.lower()}" in blob:
            return f"no module named {mod}"
    return ""


VERIFY_UNADOPTED_NOTICE = (
    "The adopted verify command `{cmd}` cannot run here ({why});"
    " the run is gateless again: run_verify_command is not available and"
    " the harness commits each editing step."
)

BASELINE_RED_NOTICE = notices.render(
    notices.Topic.VERIFY,
    "That verify ran on an unmodified tree: the gate was already failing before your changes.",
)

VERIFY_BROKEN_NUDGE = notices.render(
    notices.Topic.VERIFY,
    "Verify exited at once without running tests:"
    " the runner is missing or misconfigured, not a test failure. The"
    " project's own test command (setup.cfg, tox.ini, pyproject, bin/test)"
    " runs via run_command.",
)


def verify_did_not_run(stdout_tail: str, stderr_tail: str, duration_s: float) -> bool:
    """Return whether a failed verify ran no tests because the runner is absent.

    Requires a fast exit, so a real suite that import-errors deep in a long run is not flagged.

    Args:
        stdout_tail: The verify's last stdout bytes.
        stderr_tail: The verify's last stderr bytes.
        duration_s: How long the verify ran.

    Returns:
        Whether the failure carries a dead-runner signature within three seconds.
    """
    if duration_s > 3.0:
        return False
    # A traceback quotes the module it names; `python -m` does not.
    blob = f"{stdout_tail}\n{stderr_tail}".lower().replace("named '", "named ")
    return any(sig in blob for sig in _VERIFY_DEAD_SIGNATURES)


def tool_error_signature(name: str, error_text: str) -> str:
    """Return a tool error's signature with digits masked, so varied numbers still match."""
    return f"{name}:{re.sub(r'[0-9]+', '#', error_text)[:200]}"


NO_PROGRESS_NUDGE = notices.render(
    notices.Topic.VERIFY,
    "Verify has failed four times with the same error;"
    " the edits so far have not changed the outcome.",
)

NO_PROGRESS_ESCALATION = notices.render(
    notices.Topic.VERIFY,
    "The identical failure persists; the run ends at"
    " the tenth. Earlier file content is readable (`git show HEAD:<path>`)"
    " and restorable with apply_edit.",
)

_SIG_NOISE = re.compile(r"line \d+|0x[0-9a-fA-F]+|\d+\.\d+s\b|:\d+:|/tmp/\S+|\bin \d+(\.\d+)?s\b")


def verify_failure_signature(stdout_tail: str, stderr_tail: str) -> str:
    """Return a verify failure's hash, insensitive to cosmetic drift."""
    tail = f"{stdout_tail}\n{stderr_tail}".strip()[-800:]
    digest = hashlib.md5(
        _SIG_NOISE.sub("#", tail).encode("utf-8", "replace"), usedforsecurity=False
    )
    return digest.hexdigest()


# Plan-mode wrap-up: nudge below this budget fraction, or after this many turns without a plan.
PLAN_BUDGET_NUDGE_BELOW = 0.35
PLAN_NUDGE_AFTER_TURNS = 12

# Task finish gate: a finish with open subtasks is re-prompted with the open list, this many times.
# Only subtasks gate; the always-pending root would deadlock.
TASK_FINISH_PATIENCE = 3

# The settled nudge (run mode): idle turns after a green verify or an editing step.
VERIFY_SETTLED_NUDGE_AFTER = 3
VERIFY_SETTLED_NUDGE = notices.render(
    notices.Topic.SETTLED, "The last three turns changed nothing; finish_session ends the run."
)


# The stagnation clock starts after the start gate, whose verdict does not count here.
STAGNATION_NUDGE = (
    "Since this execution's first turn began, the edit tools have made no"
    " workspace change and no verify has passed or failed (timer: {minutes} min, rounded down,"
    " minimum 1 min)."
)

# The gateless variant names no verify step: there is no gate to run.
STAGNATION_NUDGE_GATELESS = (
    "Since this execution's first turn began, the edit tools have made no"
    " workspace change (timer: {minutes} min, rounded down, minimum 1 min)."
)

# The budget line: what the execution has used of each cap, read before each worker call.


@dataclasses.dataclass(frozen=True, slots=True)
class ContextMeter:
    """A whole prompt against the model's window, both in tokens."""

    tokens: int
    window: int
    estimated: bool


def budget_line(
    snap: budget.BudgetSnapshot | None,
    *,
    turn: int,
    max_turns: int,
    context: ContextMeter | None = None,
) -> str:
    """Return the budget line: each capped meter as used/cap, or "" when nothing is capped.

    A cap of 0 refuses its ledger's first call, so that ledger holds no reading to state.

    Args:
        snap: The tracker's counters; None for an execution with no tracker.
        turn: The turn about to call, counted from the execution's first.
        max_turns: The execution's turn cap; -1 for none.
        context: The prompt size and window when both are known.

    Returns:
        The line; dollars and fallback tokens include the running children's, as the caps count.
    """
    meters: list[str] = []
    if snap is not None:
        if snap.max_plan_points > 0:
            meters.append(f"plan moved={snap.plan_observed_points:g}/{snap.max_plan_points:g}pt")
        if snap.max_usd > 0:
            used = budget.format_usd(
                snap.usd_total + snap.usd_running_children, partial=snap.usd_partial
            )
            meters.append(f"metered={used}/{budget.format_usd(snap.max_usd)}")
        if snap.max_tokens_fallback > 0:
            used_tokens = snap.unmetered_tokens + snap.tokens_running_children
            meters.append(f"fallback tokens={used_tokens}/{snap.max_tokens_fallback}")
    if max_turns >= 0:
        meters.append(f"turn={turn}/{max_turns}")
    if not meters:
        return ""
    if context is not None:
        about = "about " if context.estimated else ""
        meters.append(
            f"context tokens={about}{context.tokens}/{context.window}"
            f" ({context.tokens / context.window:.0%})"
        )
    return notices.render(notices.Topic.BUDGET, "this execution: " + "; ".join(meters))


# plan.md on disk is the plan; the planner's conversation only holds a copy.
# The loop re-reads the file each turn and prepends this header when it differs from the last shown.
PLAN_ON_DISK_HEADER = notices.render(
    notices.Topic.PLAN,
    "plan.md on disk now reads as follows; it supersedes every"
    " earlier version in this conversation (operator edits: answers under"
    " `**A:**`, new constraints, deletions). The plan_markdown passed to"
    " finish_planning overwrites the file.",
)

# Silent finish before any work (run mode): an early prose turn on an untouched tree is a stall.
# A later prose finish stays honored as the implicit-finish path.
SILENT_NO_WORK_PATIENCE = 2
SILENT_NO_WORK_NUDGE = notices.render(
    notices.Topic.TURN,
    "The last turn had no tool call. In the first three turns of a run"
    " with no workspace change by the edit tools and no verify pass on a changed tree,"
    " such a turn is returned, twice at most; the tools do the work, and finish_session"
    " ends the run (its summary carries a blocker).",
)


QUESTION_NUDGE = notices.render(
    notices.Topic.TURN, "Another question in prose can end the run without an answer."
)


# A line that asks: its last '?' is followed only by decoration and at most one short parenthesis.
_ASKS = re.compile(r"\?[\s)\"'`*_\]]*(?:\([^()]{0,24}\))?[\s)\"'`*_\]]*$")
# An option line under a question ("1. yes", "- keep", "a) first"); options after the ask keep it.
_OPTION_LINE = re.compile(r"^(?:[-*]|\d{1,2}[.)]|[a-z][.)])\s")


def _asks(line: str) -> bool:
    """Return whether the line ends in a question."""
    return _ASKS.search(line) is not None


def ending_question(text: str) -> str:
    """Return the question at the end of the model's prose, or "".

    Option lines may follow the question; the asking line is returned rather than the final
    option, so a later steer is recorded against the right ruling.

    Args:
        text: The model's prose.

    Returns:
        The asking line, or "".
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    if _asks(lines[-1]):
        return lines[-1]
    for back in range(2, min(6, len(lines) + 1)):
        if _asks(lines[-back]) and all(_OPTION_LINE.match(after) for after in lines[-back + 1 :]):
            return lines[-back]
    return ""


def ends_with_question(text: str) -> bool:
    """Return whether the model's prose ends with a question and optional choices."""
    return bool(ending_question(text))


def standing_fruitless_nudge(reason: str, task_id: str, title: str, streak: int) -> str:
    """Return the re-entry notice for a round that landed nothing."""
    return notices.render(
        notices.Topic.STANDING,
        f"The run would have ended here ({reason}), and nothing has"
        f" landed since the last re-entry (fruitless round {streak}). The"
        f" standing task ({task_id}: {title}) continues: dig deeper or try a"
        " different approach -- a different angle, tool, or part of the repo;"
        " do not repeat the previous round. The run ends on its budget or an"
        " operator stop.",
    )


def standing_resume_nudge(reason: str, task_id: str, title: str) -> str:
    """Return the notice that re-enters the standing goal in place of a soft end."""
    return notices.render(
        notices.Topic.STANDING,
        f"The run would have ended here ({reason}), but the standing"
        f" task ({task_id}: {title}) continues. Re-enter it now: pick the next"
        " piece of that goal, insert any new work you discover with add_task"
        " (ordinary tasks always run first), and write decisions down rather"
        " than asking questions. The run ends on its budget or an operator"
        " stop.",
    )


def is_test_path(path: str) -> bool:
    """Return whether the path names a test file by the common Python conventions.

    Args:
        path: The path, repo-relative.

    Returns:
        True for a `test_*.py` or `*_test.py` basename, or any `tests` or `test` directory
        segment.
    """
    parts = path.replace("\\", "/").split("/")
    name = parts[-1]
    return (
        (name.startswith("test_") and name.endswith(".py"))
        or name.endswith("_test.py")
        or any(p in ("tests", "test") for p in parts[:-1])
    )


# Paths the test-only flip notice lists before counting the rest.
TEST_ONLY_LIST_CAP = 12


def test_only_green_notice(paths: Sequence[str]) -> str:
    """Return the notice for a red-to-green flip whose changed files are all tests.

    The flip alone renders as an ordinary success, so the notice names the files.

    Args:
        paths: The files changed between the two verifies.

    Returns:
        The notice, listing at most `TEST_ONLY_LIST_CAP` paths.
    """
    shown = sorted(paths)[:TEST_ONLY_LIST_CAP]
    more = len(paths) - len(shown)
    listed = ", ".join(shown) + (f" (+{more} more)" if more else "")
    return notices.render(
        notices.Topic.VERIFY,
        "The gate was red at the last verify and green at this one;"
        f" every file changed in between is a test file: {listed}.",
    )
