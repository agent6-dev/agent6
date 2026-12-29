# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Share session labels and status decisions across journal readers and listings."""

from __future__ import annotations

import dataclasses
import pathlib
import time

from agent6 import kinds, task_text, terminal
from agent6.sessions import ipc, ipc_questions, ipc_steer, process
from agent6.sessions import manifest as sessions_manifest
from agent6.viewmodel import format


@dataclasses.dataclass(frozen=True, slots=True)
class TaskLabel:
    """The original task and the latest continuation, before display clipping.

    Attributes:
        task: The original task label.
        continued_task: The latest resume steer, empty without a continuation.
    """

    task: str = ""
    continued_task: str = ""

    def start(self, task: str) -> TaskLabel:
        """Return the first non-empty task; a second start does not rename the session.

        Args:
            task: The task an execution starts with.

        Returns:
            This label when it holds a task, else a label holding `task`.
        """
        return self if self.task else TaskLabel(task)

    def resume(self, task: str, steer: str) -> TaskLabel:
        """Return the original task and latest steer; an unsteered resume clears the prior steer.

        Args:
            task: The original task the resume carries.
            steer: The resume's steer, "" for an unsteered resume.

        Returns:
            This label with `steer` as its continuation when it holds a task, else a label
            holding `steer`, or `task` when `steer` is empty.
        """
        if not self.task:
            return self.start(steer or task)
        return TaskLabel(self.task, steer)

    def fallback(self, task: str, continued: str = "") -> TaskLabel:
        """Return manifest text only when the journal holds no task.

        Args:
            task: The manifest's task text.
            continued: The manifest's latest continuation.

        Returns:
            This label when it holds a task, else a label holding the manifest's texts.
        """
        if self.task:
            return self
        return TaskLabel(
            task_text.operator_task_text(task), task_text.operator_task_text(continued)
        )

    def line(self, max_chars: int | None = 200) -> str:
        """Return each task clipped once at the caller's width.

        Args:
            max_chars: The caller's width; None leaves each line whole.

        Returns:
            The original task's one-line summary, then a `continued: ...` line for the
            latest continuation when there is one.
        """
        line = task_snippet(self.task, max_chars=max_chars)
        if self.continued_task:
            line += "\n" + task_snippet(f"continued: {self.continued_task}", max_chars=max_chars)
        return line


def task_snippet(text: str, max_chars: int | None = 200) -> str:
    """Return a task's one-line summary for a listing.

    Args:
        text: The task text or ask transcript.
        max_chars: The width to clip to, with an ellipsis; None leaves it whole.

    Returns:
        The task's headline, else its first non-blank line.
    """
    snip = task_text.task_headline(text) or next(
        (ln.strip() for ln in text.splitlines() if ln.strip()), ""
    )
    if max_chars is not None and len(snip) > max_chars:
        snip = snip[: max_chars - 1] + "…"
    return snip


def usage_cell(
    cost_usd: float, *, partial: bool, plan_observed_points: float, plan_used_percent: float
) -> str:
    """Return a session's cost, the one spelling the listings, show and the reports print.

    Args:
        cost_usd: The dollars spent across executions.
        partial: The dollar figure is a lower bound.
        plan_observed_points: The plan movement observed across executions, in points.
        plan_used_percent: The account's last plan reading.

    Returns:
        The points once a subscription plan answered a call, the dollars when any were
        spent, both for a run that spent both; `$0` for a run that spent nothing.
    """
    metered = plan_used_percent > 0 or plan_observed_points > 0
    return format.format_usage_cell(
        cost_usd, partial=partial, plan_points=plan_observed_points if metered else None
    )


# The operator's own stops: each reads "stopped" and exits 130. A detach records an end only when
# its background resume was refused.
OPERATOR_STOPS = frozenset(
    {"detached", "interactive_stop", "interrupted", "steer_abort", "steer_exit"}
)

# A session's own ceilings, its spend and its turns: each reads "stopped" with its reason.
CEILING_STOPS = frozenset({"budget_exhausted", "max_turns"})

# Ends whose sentence is the model's own finish summary; every other end's sentence is agent6's.
MODEL_ENDS = frozenset({"", "finish_session", "finish_planning"})


def end_text(reason: str, summary: str = "", finish_summary: str = "") -> str:
    """Return the sentence a session's end carries, "" when it carries none.

    Args:
        reason: The session.stop reason token.
        summary: The journaled end sentence.
        finish_summary: The finish tool's summary; only a clean end may use it.

    Returns:
        The journaled sentence, else a clean end's finish summary or a stop's reason.
    """
    if summary.strip():
        return summary.strip()
    if reason in OPERATOR_STOPS:
        return reason.replace("_", " ")
    if reason in MODEL_ENDS:
        return finish_summary.strip()
    return ""


def provider_error_detail(summary: str, error: str) -> str:
    """Return the provider's error on one clean line unless the end already states it."""
    clean = " ".join(terminal.scrub_terminal_controls(error).split())
    # A long error's row ends in `…`; the end states that error whole.
    return "" if clean.removesuffix("…") in " ".join(summary.split()) else clean


def display_end(reason: str, summary: str, error: str) -> str:
    """Return the end sentence with the driving provider's reason when its call failed."""
    detail = provider_error_detail(summary, error) if reason == "provider_error" else ""
    if detail.startswith("HTTP "):
        # Put the reply beside its status, before any hint. A 429 can end the run as a 402.
        status, _, reply = detail.partition(": ")
        opening, marker, hint = summary.partition(f"({status})")
        if marker:
            if reply.endswith((".", "!", "?")):
                hint = hint.removeprefix(".")
            return f"{opening}{marker}: {reply}{hint}"
    separator = " " if summary.endswith(".") else ": "
    return separator.join(filter(None, (summary, detail)))


def gate_word(verification: kinds.Verification | None, *, timed_out: bool) -> str:
    """Return the gate's word for display.

    A timeout leaves the tree unverified. Older journals can pair it with `failed`.

    Args:
        verification: The recorded verdict, if any.
        timed_out: Whether the gate hit its time limit.

    Returns:
        `timed_out` for a timeout recorded as `unverified` or `failed`, otherwise
        the verdict or an empty string.
    """
    if timed_out and verification in ("unverified", "failed"):
        return "timed_out"
    return verification or ""


def status_word(
    *,
    finished: bool,
    verification: kinds.Verification | None,
    stop_reason: str,
    scoped: bool = False,
    gate_red: bool = False,
    gate_timed_out: bool = False,
    stranded: bool = False,
) -> tuple[str, format.StatusReason]:
    """Map an end state to the status word and its detail.

    The one place that decides how a run's outcome reads; headers and listings share
    it. A bare "stopped" and "undone" are the operator's own acts, "stopped" with its reason
    a session at its own ceiling, "planned" and "answered" the clean exits that verified
    nothing, "passed" a finish_session over a green gate, "finished" a deliberate finish
    without a pass or an end the harness declared, and anything else "failed" with the reason.

    Args:
        finished: A session.stop was seen.
        verification: The final verification word, or None when unknown.
        stop_reason: The session.stop reason word.
        scoped: The certifying gate ran scoped to the tests nearest the run's diff,
            so a pass reads "passed · scoped gate".
        gate_red: This execution's last verify ran and failed; False also covers a
            stale green and a gate nothing ran.
        gate_timed_out: That verify ended on its timeout, so it gave no verdict.
        stranded: The run finished with uncommitted edits and no commit.

    Returns:
        The `(word, detail)` pair.
    """
    if not finished:
        return "running", ""
    gate = gate_word(verification, timed_out=gate_timed_out)
    not_green = {"timed_out": "gate timed out", "failed": "gate red"}.get(gate, "unverified")
    if stop_reason in OPERATOR_STOPS:
        return "stopped", ""
    # An end with its own word, never "passed" and never "failed", whatever the gate said.
    own_word: dict[str, tuple[str, format.StatusReason]] = {
        **{ceiling: ("stopped", format.StopCode(ceiling)) for ceiling in CEILING_STOPS},
        "finish_planning": ("planned", ""),
        "answered": ("answered", ""),
        "machine_created": ("passed", ""),
        "undone": ("undone", ""),
        "silent_finish": (
            "finished",
            "no finish call" if verification in ("passed", "not_applicable", None) else not_green,
        ),
        "metric_plateau": (
            "finished",
            "metric plateau" if verification in ("passed", "not_applicable", None) else not_green,
        ),
        # Ends only an earlier release's settled stop wrote; a saved session still reads them.
        "verify_settled": ("finished", "settled"),
        "settled": ("finished", not_green),
        "gate_red_at_base": ("finished", not_green if gate == "timed_out" else "gate red at base"),
        # A run that opened with a ranked dispatch: no model finished it, and the gate judged
        # the tree the best-ranked child left.
        "children_ranked": (
            "finished",
            "children ranked" if verification in ("passed", "not_applicable", None) else not_green,
        ),
    }
    if stop_reason in own_word:
        word, detail = own_word[stop_reason]
        # A harness end over edits no commit holds exits 5; the label says so too.
        if stranded and stop_reason in (
            "silent_finish",
            "metric_plateau",
            "verify_settled",
            "settled",
        ):
            detail = f"{detail} · not committed"
        return word, detail
    # A clean finish whose work no commit holds says so before anything else.
    uncommitted = "not committed" if stranded else ""
    if verification == "passed" and stop_reason in ("", "finish_session", "gate_stale"):
        return "passed", uncommitted or ("scoped gate" if scoped else "")
    if stop_reason == "finish_session":
        detail = not_green if verification in ("failed", "unverified") else ""
        return "finished", uncommitted or detail
    return (
        ("finished" if stop_reason == "gate_stale" else "failed", format.StopCode(stop_reason))
        if stop_reason
        else ("finished", uncommitted)
    )


# The run finished over a red gate, or unverified under a harness gate, or no ranked child passed.
EXIT_VERIFY_FAILED = 4
# The run finished with edits in the working tree but made no commit.
EXIT_NO_COMMIT = 5
# The operator stopped the run: Ctrl-C, `agent6 stop`, the pause menu, the commit hook.
EXIT_OPERATOR_STOP = 130
# A failed end or a ceiling exits 1, but for these. A run that spent its budget resumes from its
# snapshot with a full ceiling again.
_UNFINISHED_EXITS = {"budget_exhausted": 3, "no_child_passed": EXIT_VERIFY_FAILED}


def exit_code(
    *,
    verification: kinds.Verification,
    stop_reason: str,
    harness_gate: bool,
    stranded: bool = False,
) -> int:
    """Map an end state to the process exit code.

    A non-zero exit says something went wrong. A red gate is wrong; an unverified finish is
    wrong only under a harness gate, where the harness promised a verdict it could not give;
    with the harness gate off, the model's own verification is its business and an unverified
    finish exits 0, even after a timeout. A red gate outranks stranded edits. An operator stop
    exits 130 whatever the gate said, so a script tells it from a crash.

    Args:
        verification: The final verification word.
        stop_reason: The session.stop reason word.
        harness_gate: Whether the harness runs the gate (the role's `verify` is not `never`).
        stranded: Whether the run left edits in the working tree without making a commit.

    Returns:
        0 for a green, gateless or unjudged finish and for an undo, 130 an operator stop,
        3 budget, 4 red or unverified under a harness gate and a `run --parallel` run whose
        children's gates crowned none, 5 stranded, 1 else.
    """
    if stop_reason in OPERATOR_STOPS:
        return EXIT_OPERATOR_STOP
    word, _detail = status_word(finished=True, verification=verification, stop_reason=stop_reason)
    if word in ("stopped", "failed"):
        return _UNFINISHED_EXITS.get(stop_reason, 1)
    if word == "undone":
        return 0
    if verification == "failed" or (verification == "unverified" and harness_gate):
        return EXIT_VERIFY_FAILED
    return EXIT_NO_COMMIT if stranded else 0


# The prompt events that mean "alive but blocked on the operator".
OPERATOR_PROMPT_EVENTS = frozenset({"approval.prompt", "question.prompt"})
OPERATOR_ANSWER_EVENTS = frozenset({"approval.answer", "question.answer"})


# A parked submission's word; the detail beside it is the manifest's short cause.
PARKED_WORD = "parked"


@dataclasses.dataclass(frozen=True, slots=True)
class StatusFacts:
    """The event-derived inputs to `status_for_session_dir`.

    Both event readers produce them, the tolerant scanner behind listings and the
    typed fold behind the live views, so every surface feeds the one status decision
    the same answers for the same log.

    Attributes:
        execution_id: The journal's last execution; "" when it names none.
        started: A session.start was seen; a parked or created run has none.
        finished: A session.stop was seen and no later execution began.
        verification: The final verification word, or None when unknown.
        verify_scoped: The judging gate ran scoped, which qualifies a pass.
        gate_red: This execution's last verify ran and failed.
        gate_timed_out: That verify ended on its timeout.
        stop_reason: The session.stop reason word.
        operator_blocked: An approval or question is still unanswered.
        blocked_kind: The oldest unanswered prompt's kind, "approval" or "question".
        blocked_since_ep: That prompt's asked-at epoch.
        unattended_questions: This execution's questions that nobody answered.
        pending_questions: Questions nobody has answered, across every execution.
        stranded: This execution finished with uncommitted edits and no commit.
        in_review: This execution's latest review panel is running.
    """

    execution_id: str = ""
    started: bool = False
    finished: bool = False
    verification: kinds.Verification | None = None
    verify_scoped: bool = False
    gate_red: bool = False
    gate_timed_out: bool = False
    stop_reason: str = ""
    operator_blocked: bool = False
    blocked_kind: str = ""
    blocked_since_ep: float | None = None
    unattended_questions: int = 0
    pending_questions: int = 0
    stranded: bool = False
    in_review: bool = False


def _waiting_reason(facts: StatusFacts) -> str:
    """Return what a waiting run waits on and for how long."""
    if facts.blocked_kind and facts.blocked_since_ep is not None:
        age = format.format_age(time.time() - facts.blocked_since_ep, minute_unit="m")
        return f"{facts.blocked_kind} {age}"
    return "needs answer"


def status_for_session_dir(
    session_dir: pathlib.Path, facts: StatusFacts, *, whole_reason: bool = False
) -> tuple[str, format.StatusReason]:
    """Decide the status word and detail for a session that has a dir on disk.

    The dir supplies what events cannot: a parked submission (the manifest), a pending
    stop (the marker) and worker liveness (the pid file). A started session is live iff
    its worker is. The pid is written before session.start, so no pid file means the
    worker cleared it on the way out. Log silence cannot stand in for this: a `kill -9`
    leaves the pid file while an abnormal exit through the finally clears it.

    Args:
        session_dir: The session's state dir.
        facts: The event-derived facts from either reader.
        whole_reason: Keep the whole reason of a manifest that cannot be read, which a status
            cell cuts to 60 characters.

    Returns:
        The `(word, detail)` pair; a session whose manifest cannot be read is "unreadable"
        with the reason, whatever the journal says, and one with a live worker keeps its word
        and detail with the reason after them.
    """
    live = process.worker_is_alive(session_dir)
    manifest: sessions_manifest.SessionManifest | None = None
    unreadable = ""
    try:
        manifest = sessions_manifest.read_manifest(session_dir)
    except sessions_manifest.ManifestError as exc:
        # A manifest that is not written yet is no unreadable one.
        if (session_dir / sessions_manifest.MANIFEST_NAME).exists():
            unreadable = str(exc) if whole_reason else format.clip_cell(str(exc), 60)
    if unreadable and not live:
        return "unreadable", unreadable
    word, reason = _recorded_status(session_dir, facts, manifest, live=live)
    if unreadable:
        reason = _with_note(reason, f"unreadable manifest: {unreadable}")
    return word, reason


def _with_note(reason: format.StatusReason, note: str) -> format.StatusReason:
    """Return a status detail with a note after it, its stop code still apart."""
    if isinstance(reason, format.StopCode):
        return dataclasses.replace(reason, detail=" · ".join(filter(None, (reason.detail, note))))
    return " · ".join(filter(None, (reason, note)))


def _starts_next(session_dir: pathlib.Path, facts: StatusFacts) -> bool:
    """Return whether a worker holds the session for an execution that has not started yet.

    A resume registers its worker before it asks about a changed tree, and can end there.

    Args:
        session_dir: The session's state dir.
        facts: The facts of its journal, which ends in the stop of the execution before.

    Returns:
        True from the worker's registration to the start of its execution.
    """
    if not facts.finished or not facts.execution_id:
        return False
    worker = process.read_live_worker_identity(session_dir)
    # A record of an older agent6 names no execution.
    return worker is not None and worker.execution not in (None, facts.execution_id)


def _recorded_status(
    session_dir: pathlib.Path,
    facts: StatusFacts,
    manifest: sessions_manifest.SessionManifest | None,
    *,
    live: bool,
) -> tuple[str, format.StatusReason]:
    """Decide the word and detail from the journal's facts, the session's files and its worker.

    Args:
        session_dir: The session's state dir.
        facts: The event-derived facts from either reader.
        manifest: The session's manifest, None when it is missing or cannot be read.
        live: Whether the session's worker is alive.

    Returns:
        The `(word, detail)` pair.
    """
    if facts.operator_blocked and live:
        # Before session.start too: a run asks about uncommitted changes before it starts, and a
        # resume asks before its own execution begins, while the journal still ends in a stop.
        word, reason = "waiting", _waiting_reason(facts)
    elif _starts_next(session_dir, facts):
        word, reason = "starting", ""
    elif facts.finished:
        word, reason = status_word(
            finished=True,
            verification=facts.verification,
            stop_reason=facts.stop_reason,
            scoped=facts.verify_scoped,
            gate_red=facts.gate_red,
            gate_timed_out=facts.gate_timed_out,
            stranded=facts.stranded,
        )
        notes: list[str] = []
        if n := facts.unattended_questions:
            notes.append(f"{n} question{'s' if n != 1 else ''} unanswered")
        notes.extend(_pending_notes(facts.pending_questions, session_dir, " for the resume"))
        return word, (
            format.StopCode(reason.code, " · ".join(notes))
            if isinstance(reason, format.StopCode)
            else " · ".join(filter(None, (reason, *notes)))
        )
    elif not facts.started:
        word, reason = _unstarted_status(session_dir, manifest, live=live)
    elif not live:
        return "dead", " · ".join(
            _pending_notes(facts.pending_questions, session_dir, " for the resume")
        )
    else:
        word = "in review" if facts.in_review else "running"
        reason = " · ".join(_pending_notes(facts.pending_questions, session_dir, ""))
    if word in LIVE_STATUS_WORDS and (note := _stop_note(session_dir)):
        reason = _with_note(reason, note)
    if (steer := queued_steer(session_dir)) is not None:
        reason = _with_note(reason, queued_steer_note(*steer))
    return word, reason


def queued_steer(session_dir: pathlib.Path) -> tuple[str, int] | None:
    """Return the instruction a session has not taken yet, and how many wait behind it.

    Args:
        session_dir: The session's dir.

    Returns:
        The pending steer's text, stripped, and the count queued behind it; None when no
        steer is pending, or the one in the slot is blank or a steer verb.
    """
    if not (steer := ipc_steer.slot_instruction(session_dir)):
        return None
    return steer, len(ipc_steer.queued_steers(session_dir))


def queued_steer_note(text: str, behind: int) -> str:
    """Return the words every surface shows for a steer its session has not taken yet."""
    note = f"steer queued, not yet delivered: {text}"
    return f"{note} (+{behind} more queued)" if behind else note


def _stop_note(session_dir: pathlib.Path) -> str:
    """Return a live session's pending after-turn stop, or why its stop record cannot be read."""
    try:
        stop = ipc.worker_stop(session_dir)()
    except ipc.StopError as exc:
        # A raise here would take down every listing and stream that folds this session.
        why = str(exc).removeprefix(f"{session_dir / ipc.STOP_REQUEST_FILE}: ")
        return f"stop.request unreadable: {format.clip_cell(why, 60)}"
    return "stopping after this turn" if stop is not None and not stop.now else ""


def _pending_notes(pending: int, session_dir: pathlib.Path, saved_suffix: str) -> list[str]:
    """Count the questions nobody answered and the answers saved on disk.

    Args:
        pending: The questions the journal holds unanswered.
        session_dir: The session directory, whose answer files count as saved.
        saved_suffix: What follows "saved": where the run reads them.

    Returns:
        The "N questions pending" and "N answers saved…" notes when applicable.
    """
    saved = min(len(ipc_questions.saved_question_answers(session_dir)), pending)
    notes: list[str] = []
    if pending - saved:
        notes.append(f"{pending - saved} question{'s' if pending - saved != 1 else ''} pending")
    if saved:
        notes.append(f"{saved} answer{'s' if saved != 1 else ''} saved{saved_suffix}")
    return notes


def _unstarted_status(
    session_dir: pathlib.Path, manifest: sessions_manifest.SessionManifest | None, *, live: bool
) -> tuple[str, str]:
    """Decide the status of a session before any session.start.

    A live worker is still in preflight ("starting"). Without one, the dir is a parked
    submission, a worker that died launching (its pid file survives the kill: "dead", since a
    killed preflight spent real dollars) or a never-started dir ("created").

    Args:
        session_dir: The session's state dir.
        manifest: The session's manifest, None when it is missing or cannot be read.
        live: Whether the session's worker is alive.

    Returns:
        The `(word, detail)` pair.
    """
    if live:
        return "starting", ""
    if manifest is not None and manifest.parked is not None:
        return PARKED_WORD, manifest.parked.reason
    if process.read_worker_pid(session_dir) is not None:
        return "dead", "died launching"
    return "created", ""


# Terminal without a session.stop: the group's await accepts them so it cannot hang.
DIED_WITHOUT_END = frozenset({"dead", "created", "parked", "unreadable", "?"})


def died_without_end(status: str) -> bool:
    """Return whether the status word means the session never reached its own end."""
    return status in DIED_WITHOUT_END


# A positive set: a new status word is not a result a group may rank until it is listed.
RESULT_WORDS = frozenset({"passed", "finished", "stopped", "planned", "answered"})


def produced_result(status: str, stop_reason: str) -> bool:
    """Return whether a session's end is a deliberate one that left mergeable work.

    Only such a child is a compare candidate or merges into a parent's chain. A child at its
    own ceiling is not one, though it reads "stopped".

    Args:
        status: The session's status word.
        stop_reason: The session.stop reason word.

    Returns:
        True for a word in `RESULT_WORDS`, except at a ceiling.
    """
    return status in RESULT_WORDS and stop_reason not in CEILING_STOPS


# A run in any other state reads no steer or answer marker: a surface offers resume instead.
LIVE_STATUS_WORDS = frozenset({"in review", "running", "starting", "waiting"})
