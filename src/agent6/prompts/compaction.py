# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The context summarizer, per-file gist distiller and post-compaction restart notice."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from agent6.prompts import notices

TRUNCATED = notices.render(
    notices.Topic.RESTART, "The earlier history was left out without a summary."
)

CONTEXT_SUMMARY_SYSTEM_PROMPT = (
    "You are compacting a long autonomous-coding-agent transcript so the agent"
    " can keep working with a smaller context window. Produce a dense, factual"
    " progress summary that lets the agent resume WITHOUT re-reading the"
    " elided history. Cover, in order:\n"
    "1. The goal, in one line.\n"
    "2. What has been tried and the outcome of each attempt: which edits were"
    " kept, which were reverted, and which directions turned out to be dead"
    " ends.\n"
    "3. The current state: files changed so far, the best result/score"
    " achieved, and the latest verified commit sha.\n"
    "4. The concrete next steps the agent intended to take.\n"
    "Name file paths, function names, numbers, and commit shas exactly."
    " Output only the summary."
)

GIST_DISTILL_SYSTEM_PROMPT = (
    "You are compacting an autonomous coding agent's context. Each file below"
    " is about to be dropped from that context. For EACH file output exactly"
    " one line:\n"
    "the file's path, a colon, then the facts the agent needs to keep working"
    " correctly without re-reading the file: exact requirements, constraints,"
    " thresholds, edge cases, interfaces, and numbers, in the file's own"
    " terms.\n"
    "One line per file, every file, in the order given, at most 350 characters"
    " per line. No commentary, no markdown, no blank lines."
)


# Heads the restart message, so the worker continues from the summary instead of starting over.
_CONTEXT_RESTART_HEAD = notices.render(
    notices.Topic.RESTART,
    "The earlier conversation was compacted to free"
    " context; the progress summary below records what was done up to this"
    " point, and the task continues from it.",
)
_CONTEXT_RESTART_DAG = (
    "The task DAG was not compacted: `list_tasks` returns every task and its"
    " status, the record of what is done and what is pending; the summary"
    " below is prose."
)


def pinned_block(pins: Sequence[str]) -> str:
    """Render the operator's `/pin` instructions as a numbered verbatim block.

    Every restart carries the block, so pins never pass through the summarizer.

    Args:
        pins: The pinned instructions in order.

    Returns:
        The block, or "" when there are no pins.
    """
    if not pins:
        return ""
    lines = "\n".join(f"{i}. {pin}" for i, pin in enumerate(pins, start=1))
    return f"PINNED operator instructions (verbatim):\n{lines}"


# Appended to the summarizer's request when pins exist; a restated pin would double-spend chars.
PINS_NO_RESTATE_CLAUSE = (
    "\n\n"
    + notices.render(
        notices.Topic.PIN,
        "The operator pinned these instructions; they are re-shown verbatim"
        " after the restart, so the summary does not restate them:",
    )
    + "\n"
)


def progress_summary_from_notice(text: str) -> str:
    """Return the progress summary a restart notice carries.

    The caller feeds the prior summary into the next summarizer request out of band: the
    summarizer's transcript is tail-clipped, so a summary read from the history alone would
    begin at the first restart while claiming to cover everything.

    Args:
        text: A message that may be a restart notice.

    Returns:
        The summary, or "" when the text is not a restart notice.
    """
    if not text.startswith(_CONTEXT_RESTART_HEAD) or not text.endswith(notices.CLOSER):
        return ""
    _, sep, tail = text.rpartition("\n\n" + notices.Topic.SUMMARY.opener + "PROGRESS SUMMARY:\n")
    return tail.removesuffix(notices.CLOSER) if sep else ""


def _summary_notice(summary: str) -> str:
    return notices.render(notices.Topic.SUMMARY, "PROGRESS SUMMARY:\n" + summary)


def unsigned_summary_notice(summary: str) -> str:
    """Build the notice that carries an endpoint's summary to a route that cannot replay it.

    Args:
        summary: The summary text from the endpoint's block.

    Returns:
        A restart notice `progress_summary_from_notice` reads back.
    """
    return f"{_CONTEXT_RESTART_HEAD}\n\n{_summary_notice(summary)}"


def context_restart_notice(
    mode: Literal["run", "plan", "ask", "read_only", "reviewer"],
    pins: Sequence[str] = (),
    decisions: str = "",
    *,
    summary: str = "",
    task: str = "",
    operator_messages: Sequence[str] = (),
    dag_available: bool = True,
    verification: str = "",
    metric: str = "",
    endpoint_task: str | None = None,
    truncated: bool = False,
    session_id: str = "",
) -> str:
    """Build the post-compaction restart preamble.

    Args:
        summary: The prose of a local restart.
        mode: The session's mode; the DAG paragraph appears only for run and plan.
        pins: The operator's pinned instructions, rendered as standing orders.
        decisions: The recorded operator rulings, or "".
        task: The run's task when a local restart keeps no turn that states it.
        operator_messages: Retained operator words older than the kept turns.
        dag_available: The run has a curator, so `list_tasks` exists.
        endpoint_task: The task to repeat after a signed summary instead of adding prose.
        truncated: State that earlier history was left out without a summary.
        verification: The verify fact (`VerifyVerdict.fact`), or "" for a run without a gate.
        metric: The applied metric notice, including retirement, or "" if never set.
        session_id: The id of the journal this turn can read, or "".

    Returns:
        The restart notice with a label only when a prose summary follows.
    """
    if truncated:
        parts = [TRUNCATED]
    elif endpoint_task is not None:
        parts = [
            notices.render(notices.Topic.RESTART, "Continue from the endpoint summary above."),
            f"TASK (the goal, verbatim):\n{endpoint_task}",
        ]
    else:
        parts = [_CONTEXT_RESTART_HEAD]
    if session_id:
        parts.append(
            notices.render(
                notices.Topic.RESTART,
                f'Earlier entries are available from read_session with id "{session_id}".'
                " Tool results in read_session are summaries, not full command output.",
            )
        )
    if dag_available and mode in ("run", "plan"):
        parts.append(
            notices.render(
                notices.Topic.RESTART,
                _CONTEXT_RESTART_DAG
                if endpoint_task is None and not truncated
                else (
                    "The task graph survives compaction. "
                    "list_tasks returns the current task statuses."
                ),
            )
        )
    if task:
        parts.append(f"TASK (the goal, verbatim):\n{task}")
    parts.extend(f"Operator message:\n{text}" for text in operator_messages)
    if block := pinned_block(pins):
        parts.append(block)
    if decisions.strip():
        parts.append(f"OPERATOR RULINGS (recorded, still binding):\n{decisions.strip()}\n")
    if verification:
        source = "the harness's record" if truncated else "the harness's record, not the summary's"
        parts.append(
            notices.render(notices.Topic.VERIFY, f"VERIFICATION ({source}):\n{verification}\n")
        )
    if metric:
        parts.append(metric)
    if endpoint_task is None and not truncated:
        parts.append(_summary_notice(summary))
    return "\n\n".join(parts)
