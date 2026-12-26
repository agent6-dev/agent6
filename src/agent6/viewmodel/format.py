# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Word and mark run state the same way on the CLI, the TUI and the web.

The web client reads the rendered fields the view models carry (a task's glyph, a
transition's line, a cost cell) rather than keeping its own maps. `SPINNER_FRAMES` is
the one constant it copies, since it animates locally between polls; `tests/web`
pins the copy.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import shlex
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

from agent6 import budget_usage, json_shape, paths, terminal
from agent6.sessions import manifest

# Text characters, not graphics, so every terminal font renders them.
TASK_STATUS_GLYPH = {
    "passed": "✓",
    "failed": "✗",
    "in_progress": "▸",
    "pending": "·",
    "skipped": "–",  # noqa: RUF001
    "obsolete": "×",  # noqa: RUF001
}


PATH_KEYS = ("path", "file")


def string_tuple(items: Sequence[object]) -> tuple[str, ...]:
    """Return the strings in order, or nothing if even one item is not a string."""
    result: list[str] = []
    for item in items:
        if not isinstance(item, str):
            return ()
        result.append(item)
    return tuple(result)


def tool_path(value: str) -> str:
    """Label repo memory paths without exposing their state-directory prefix.

    Args:
        value: A tool's path argument.

    Returns:
        A repo memory label and relative path, or the original argument elsewhere.
    """
    path = pathlib.PurePath(value)
    try:
        relative = path.relative_to(paths.state_base())
    except ValueError:
        return value
    parts = relative.parts
    if len(parts) < 3 or parts[1] != "memory" or ".." in parts:
        return value
    return "/".join(("repo memory", *parts[2:]))


def setup_output(event: Mapping[str, object]) -> str:
    """Return a setup event's command, exit code and retained output for every surface."""
    raw = event.get("command")
    argv = [str(a) for a in raw] if json_shape.is_array(raw) else []
    how = "could not start" if event.get("exec_failed") else f"exit {event.get('exit_code', '?')}"
    lines = [
        line
        for key in ("stdout_tail", "stderr_tail")
        for line in str(event.get(key) or "").rstrip().splitlines()
    ]
    return terminal.scrub_terminal_controls(
        "\n".join(
            [f"setup command: {shlex.join(argv)} ({how})", *(f"    {line}" for line in lines[-20:])]
        )
    )


def format_driver(model: str, role: str) -> str:
    """Return a session's model with the role it runs as in parentheses, unless `role` is ""."""
    return f"{model} ({role})" if role else model


def format_model_route(driver: manifest.ModelBrief | None) -> str:
    """Return a manifest driver as provider/model, or its model alone, or ""."""
    if driver is None or not driver.model:
        return ""
    return f"{driver.provider}/{driver.model}" if driver.provider else driver.model


def format_model_effort(driver: manifest.ModelBrief | None) -> str:
    """Return the recorded effort and its source, or nothing for older manifests."""
    if driver is None or not driver.effort_source:
        return ""
    if driver.effort is not None:
        return f"{driver.effort} from {driver.effort_source}"
    if driver.effort_source == "provider default":
        return driver.effort_source
    return f"from {driver.effort_source}"


SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def clip_cell(text: str, width: int) -> str:
    """Return the text as one line of at most `width` characters, an ellipsis marking a cut."""
    line = " ".join(text.split())
    return line if len(line) <= width else line[: max(1, width - 1)] + "\u2026"


def dead_run_note(word: str, detail: StatusReason) -> tuple[str, str]:
    """Word a run with no live worker for every surface.

    Args:
        word: The run's status word.
        detail: The status detail beside it.

    Returns:
        The state the run is in and the one action left (the TUI's composer line);
        `("", "")` for anything live or that ended normally.
    """
    if word == "parked":
        why = f" ({detail})" if detail else ""
        return f"parked at submission{why}", "type the go-ahead below (Enter resumes)"
    if word == "created":
        return "the session has not started", "type a follow-up below (Enter resumes)"
    if word == "dead":
        return (
            "worker exited without finishing (crashed or killed)",
            "type a follow-up below (Enter resumes)",
        )
    if word == "unreadable":
        # A corrupt manifest cannot be resumed, so there is no composer action.
        detail_s = f" ({detail})" if detail else ""
        return f"session state is unreadable{detail_s}", ""
    return "", ""


def spinner_frame(tick: int) -> str:
    """Return the braille spinner frame for a tick."""
    return SPINNER_FRAMES[tick % len(SPINNER_FRAMES)]


def retry_countdown(retry_at: float | None, *, now: float) -> str:
    """Return what a working line reads while a retry waits for its next attempt.

    Args:
        retry_at: When the next attempt starts, as epoch seconds; None when no retry waits.
        now: The reader's clock.

    Returns:
        `retrying in 28s`, rounded up; "" when no retry waits and from `retry_at` on.
    """
    if retry_at is None or now >= retry_at:
        return ""
    return f"retrying in {math.ceil(retry_at - now)}s"


def short_task_id(task_id: str) -> str:
    """Return a task id as an operator reads and types it.

    Args:
        task_id: The graph's id for the task.

    Returns:
        The run's own count with the padding zeros dropped, or the last six characters
        of an opaque id carried in from before.
    """
    return task_id.lstrip("0") or "0" if task_id.isdigit() else task_id[-6:]


def format_when(epoch: float, *, short: bool = False) -> str:
    """Return a listing's `when` cell in local time.

    Args:
        epoch: The time as epoch seconds.
        short: Keep only the time for today and only the date for another day of this
            year, for a narrow terminal.

    Returns:
        `MM-DD HH:MM`, or the short form; `YYYY-MM-DD` in both forms for another year.
    """
    now, then = time.localtime(), time.localtime(epoch)
    if then.tm_year != now.tm_year:
        return time.strftime("%Y-%m-%d", then)
    if not short:
        return time.strftime("%m-%d %H:%M", then)
    return time.strftime("%H:%M" if then.tm_yday == now.tm_yday else "%m-%d", then)


def format_age(seconds: float, *, minute_unit: Literal["min", "m"] = "min") -> str:
    """Return a floored age: `<1min`, `12min`, `3h`, `2d`. Model text uses `m`."""
    s = max(0.0, seconds)
    if s < 60:
        return f"<1{minute_unit}"
    if s < 3600:
        return f"{int(s // 60)}{minute_unit}"
    if s < 172800:
        return f"{int(s // 3600)}h"
    return f"{int(s // 86400)}d"


def machine_state_mark(*, is_current: bool, is_visited: bool) -> str:
    """Return the mark before a machine state: current, visited or none."""
    return "▸" if is_current else ("·" if is_visited else " ")


def format_transition(seq: int, state: str, label: str, goto: str, detail: str = "") -> str:
    """Return a machine transition as every surface prints it.

    Args:
        seq: The transition's sequence number.
        state: The state left.
        label: The transition's label.
        goto: The state entered.
        detail: The failure evidence, appended when there is any.

    Returns:
        `[seq] state --label--> goto`, then ` -- detail` when given.
    """
    line = f"[{seq}] {state} --{label}--> {goto}"
    return f"{line} -- {detail}" if detail else line


def format_usage_cell(
    usd: float, *, partial: bool = False, plan_points: float | None = None
) -> str:
    """Return a listing's cost cell.

    Args:
        usd: The dollar figure.
        partial: The figure is a lower bound.
        plan_points: The plan movement observed on a subscription-metered execution, in points.

    Returns:
        The dollars through `format_usd`, `$0` for a run that spent nothing; with the points
        given, `Npt`, then ` + ` and the dollars when any were spent or are unknown.
    """
    dollars = budget_usage.format_usd(usd, partial=partial)
    if plan_points is None:
        return dollars
    points = f"{plan_points:g}pt"
    return f"{points} + {dollars}" if usd > 0 or partial else points


def attention_line(event: Mapping[str, object]) -> str | None:
    """Return what a prompt row asks the operator, or None for a row that is not a prompt.

    Args:
        event: A journal row.

    Returns:
        An approval's first line, or a question's first text (`queued question: ...` when the
        run does not wait), cut at 200 characters; None for every other row.
    """
    kind = event.get("type")
    if kind == "approval.prompt":
        head = str(event.get("prompt", "")).strip().splitlines()
        text = head[0] if head else "approval"
    elif kind == "question.prompt":
        questions = event.get("questions")
        first = questions[0] if json_shape.is_array(questions) and questions else None
        text = str(first.get("question", "")) if json_shape.is_object(first) else ""
        text = text.strip().splitlines()[0] if text.strip() else "question"
        if event.get("wait") is False:
            text = f"queued question: {text}"
    else:
        return None
    return text if len(text) <= 200 else text[:199] + "…"


def duration_words(seconds: float) -> str:
    """Return a duration in its largest two units.

    Args:
        seconds: The duration; under a minute reads as such.

    Returns:
        `3d 2h`, `2h 10min`, `4min` or `under a minute`, minutes rounded up.
    """
    if seconds < 60:
        return "under a minute"
    hours, minutes = divmod(math.ceil(seconds / 60), 60)
    days, hours = divmod(hours, 24)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes}min"
    return f"{minutes}min"


def plan_readout(
    used_percent: float, resets_at: float, *, now: float, observed_at: float = 0.0
) -> str:
    """Return a subscription account's reading as every surface words it.

    Args:
        used_percent: The binding window's used percent.
        resets_at: When that window resets, as epoch seconds; 0 when unknown.
        now: The clock the two relative times read against.
        observed_at: When the reading was taken, as epoch seconds; 0 leaves it unsaid.

    Returns:
        `73%`, then `resets in 2h 10min` (`window reset since` once the reset passed) when
        the reset is known, then `read 4min ago` (`read just now`) when the time is known,
        joined by ` · `.
    """
    parts = [f"{used_percent:g}%"]
    if resets_at > 0:
        parts.append(
            f"resets in {duration_words(resets_at - now)}"
            if resets_at > now
            else "window reset since"
        )
    if observed_at > 0:
        age = now - observed_at
        parts.append("read just now" if age < 60 else f"read {duration_words(age)} ago")
    return " · ".join(parts)


def budget_usd_text(
    session_usd: float,
    *,
    tracker_usd: float,
    tracker_partial: bool,
    usd_cap: float | None,
    cell: str,
) -> str:
    """Return the run view's usage line.

    Args:
        session_usd: The spend across every execution.
        tracker_usd: The budget tracker's spend, since the session began or was last resumed.
        tracker_partial: The tracker's spend is a lower bound.
        usd_cap: This execution's cap; -1 for unlimited, 0 for refused, None for unknown.
        cell: The listings' usage cell (plan points, dollars or both), the session figure.

    Returns:
        The session figure, then this execution's spend against its cap when earlier
        executions spent; `(unlimited)` for a cap of -1.
    """
    text = cell
    if usd_cap is not None and usd_cap > 0:
        cap = budget_usage.format_usd(usd_cap)
        if tracker_usd < session_usd:
            execution = budget_usage.format_usd(max(0.0, tracker_usd), partial=tracker_partial)
            return f"{text} · execution {execution} / {cap}"
        return f"{text} / {cap}"
    return f"{text} (unlimited)" if usd_cap == -1 else text


# The mark on the child a group's compare ranked first.
WINNER_GLYPH = "★"
# The mark on a run that works in its own git worktree, not in the checkout.
WORKTREE_MARK = "(worktree)"
# The mark in its place, in a column, once that worktree is not there.
WORKTREE_GONE_MARK = "(worktree not found)"

# What a terminal table leaves its task column.
TASK_COLS = 24


def fit_columns(
    widths: Mapping[str, int], steps: Iterable[tuple[str, int]], room: int
) -> dict[str, int]:
    """Narrow a table's columns, one step after another, until they fit.

    Args:
        widths: Each column's width by its heading.
        steps: A column and the width the step may narrow it to; a table without it skips the step.
        room: The width the columns share, without their padding.

    Returns:
        The widths, over the room only when every step was not enough.
    """
    fitted = dict(widths)
    for name, least in steps:
        over = sum(fitted.values()) - room
        if over > 0 and fitted.get(name, 0) > least:
            fitted[name] = max(least, fitted[name] - over)
    return fitted


def fit_session_columns(widths: Mapping[str, int], id_cols: int, room: int) -> dict[str, int]:
    """Narrow the columns of a session table so that its task keeps `TASK_COLS`.

    A long status gives way first, down to `finished · unmerged`; then the marks after the id,
    down to ` …`; then the branch; then the status again, down to `plan · running`.

    Args:
        widths: The width of each column before the task, by its heading.
        id_cols: The longest id's width, its nesting included; an id is never cut.
        room: The width the columns and the task share, without their padding.

    Returns:
        The widths.
    """
    steps = (("status", 20), ("id", id_cols + 2), ("branch", 14), ("status", 14))
    return fit_columns(widths, steps, room - TASK_COLS)


def format_branch(run_branch: str, base_branch: str, merged_into: str) -> str:
    """Word where a run's work lives, for every header.

    Args:
        run_branch: The run's branch, "" for a session without one.
        base_branch: The target branch.
        merged_into: The branch the run was merged into, "" while unmerged.

    Returns:
        The run branch merged into its base, or the run branch and the base a merge
        merges into; "" for a session with no run branch.
    """
    if not run_branch:
        return ""
    if merged_into:
        return f"{run_branch} (merged into {merged_into})"
    return f"{run_branch} → merges into {base_branch}" if base_branch else run_branch


def format_lineage(parent: str | None, turn: int | None, sha: str | None) -> str:
    """Word where a forked run came from, for every header.

    Args:
        parent: The parent session's id, None for a run that is not a fork.
        turn: The turn the fork left from.
        sha: The commit the fork left from.

    Returns:
        `<parent>@turn <n> (<sha12>)`, or "" for a run that is not a fork.
    """
    if not parent:
        return ""
    sha_note = f" ({sha[:12]})" if sha else ""
    return f"{parent}@turn {turn}{sha_note}"


def format_compare(
    placement: manifest.PlacementStamp | None, comparison: manifest.ComparisonStamp | None = None
) -> tuple[str, str] | None:
    """Word a child's compare outcome.

    Args:
        placement: The child's placement stamp, None for a run outside a compared group.
        comparison: The group record from its parent, None when unavailable.

    Returns:
        The headline (`rank 1/2 · winner · judge ($0.0102)`, the figure being the judge
        call's cost for the whole group) and the judge's rationale (empty for a
        mechanical ranking), or None without a stamp.
    """
    if placement is None:
        return None
    parts = [f"rank {placement.rank}/{placement.of}"]
    if placement.winner:
        parts.append("winner")
    if comparison is not None:
        by = comparison.ranked_by
        if comparison.judge_cost_usd > 0 or comparison.judge_cost_partial:
            cost = budget_usage.format_usd(
                comparison.judge_cost_usd, partial=comparison.judge_cost_partial
            )
            by += f" ({cost})"
        parts.append(by)
    return " · ".join(parts), comparison.rationale if comparison is not None else ""


@dataclasses.dataclass(frozen=True, slots=True)
class StopCode:
    """A journaled stop code, separate from any text displayed beside it."""

    code: str
    detail: str = ""

    def __str__(self) -> str:
        """Return the raw status detail, including the code as recorded."""
        return f"{self.code} · {self.detail}" if self.detail else self.code


type StatusReason = str | StopCode


def status_label(status: str, reason: StatusReason = "") -> str:
    """Return the status with its stop code as words and free-form detail verbatim."""
    if isinstance(reason, StopCode):
        status += " · " + reason.code.replace("_", " ")
        reason = reason.detail
    return f"{status} · {reason}" if reason else status


# Status words that already name the session's mode.
_MODE_IMPLIED: dict[str, str] = {"planned": "plan", "answered": "ask"}

# An unmerged mark means something only once the run is over.
ENDED_WORDS = frozenset({"passed", "failed", "finished", "stopped", "undone"})


def numbered_answers(answers: Sequence[str]) -> list[str]:
    """Return each answer, in question order, on its own numbered line.

    Joined on one line, an answer holding a comma would read as two.

    Args:
        answers: One answer per question, in order.

    Returns:
        The lines, numbered from 1.
    """
    return [f"{n}. {answer}" for n, answer in enumerate(answers, start=1)]


def answered_lines(head: str, answers: Sequence[str]) -> str:
    """Return the head line, then the numbered answers indented under it."""
    return "\n".join([head, *(f"  {line}" for line in numbered_answers(answers))])


def child_count(n: int) -> str:
    """Return the child count as every listing words it: "3 children", "1 child"."""
    return f"{n} {'child' if n == 1 else 'children'}"


def child_id_cell(id_cell: str, depth: int = 1) -> str:
    """Return a child's id cell nested under its group's row, stepped in once per depth."""
    return f"{'  ' * depth}└ {id_cell}"


def parent_merge_label(parent: str, sha: str | None = None) -> str:
    """Name the destination of a child's parent-chain merge.

    Args:
        parent: The parent session id.
        sha: The merge commit, when known.

    Returns:
        The destination, with the short commit id when supplied.
    """
    return f"merged into {parent}'s chain" + (f" at {sha[:12]}" if sha else "")


def checkout_merge_label(branch: str) -> str:
    """Return the words for a child whose work this branch holds."""
    return f"merged into {branch}"


def listing_status_label(
    mode: str,
    status: str,
    reason: StatusReason = "",
    *,
    unmerged: bool = False,
    merged_into_parent: str | None = None,
    merged_into_checkout: str | None = None,
) -> str:
    """Return the listing status cell every hub shows.

    Args:
        mode: The session's mode.
        status: The status word.
        reason: The status detail.
        unmerged: The run holds work outside its recorded merges.
        merged_into_parent: The parent whose chain received this child.
        merged_into_checkout: The destination of a direct merge covering the current tip.

    Returns:
        The mode folded in when the word does not imply it ("plan · running", a bare
        "planned"), the reason, and the unmerged mark on an ended run.
    """
    label = status_label(status, reason)
    if mode not in ("run", "?", "") and _MODE_IMPLIED.get(status) != mode:
        label = f"{mode} · {label}"
    if status in ENDED_WORDS:
        if unmerged:
            return f"{label} · unmerged"
        if merged_into_parent:
            if merged_into_checkout:
                return f"{label} · {checkout_merge_label(merged_into_checkout)}"
            return f"{label} · {parent_merge_label(merged_into_parent)}"
    return label


StatusLevel = Literal["ok", "info", "active", "warn", "error", "neutral"]

# Each surface maps a level to its own palette; an unlisted word is neutral and renders plain.
STATUS_LEVEL: dict[str, StatusLevel] = {
    "starting": "active",
    "running": "active",
    "waiting": "warn",
    "parked": "warn",
    "created": "warn",
    "stopped": "warn",
    "dead": "error",
    "failed": "error",
    "never started": "error",
    "unreadable": "error",
    "passed": "ok",
    "answered": "ok",
    "ok": "ok",
    "planned": "info",
}


def status_level(status: str) -> StatusLevel:
    """Return the level a status word renders at, neutral for an unlisted word."""
    return STATUS_LEVEL.get(status, "neutral")
