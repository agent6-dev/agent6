# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The child records every group shares: what a child runs, what it returned, how it merged.

`run --parallel`, the `/parallel` steer and the import plumbing read and write these.
`harness.parallel.repo` clones, `app.parallel.child_runtime` spawns and `harness.parallel.dispatch`
drives the merge.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import pathlib
import re
from collections.abc import Callable, Sequence
from typing import Literal, Protocol, runtime_checkable

from agent6 import budget_usage, grammar, kinds, terminal

# Who asked for a dispatch: the operator's steer, the model's tool call, or a review panel.
DispatchSource = Literal["operator", "model", "panel"]
# How a dispatch merges its children: each merged in order, none (a panel's records), or the
# best-ranked one alone.
MergePolicy = Literal["merge", "record_only", "rank"]
# How one execution of a child ended.
EndStatus = Literal["never_started", "finished", "stopped", "failed"]
# What on the parent's side stopped a child; "" when nothing there did.
StoppedBy = Literal["", "parent", "deadline", "budget", "parent_exit"]
# What the parent did with one child's work.
MergeStatus = Literal["merged", "no_changes", "conflict", "failed", "retained"]
INTERRUPTED_LAUNCH = "parent execution interrupted before the child reported its start"
# The words every surface uses for what stopped a child.
STOP_WORDS: dict[str, str] = {
    "": "stopped",
    # The parent also relays an operator's stop when a queued child starts.
    "parent": "stopped on request",
    "deadline": "ended at its deadline",
    "budget": "stopped at the run's budget",
    "parent_exit": "stopped by the end of the execution that started it",
}


def kept_clone_words(kept_clone: str) -> str:
    """Return what names a child's kept clone after its work, or "" when none was kept."""
    return (
        f"; clone kept at child exit: {terminal.printable_name(kept_clone)}" if kept_clone else ""
    )


def error_with_clone(error: str, kept_clone: str) -> str:
    """Return a failed import's error followed by the clone recorded at child exit.

    Args:
        error: The error, which names no path of the clone.
        kept_clone: The clone to name; "" for a reader that cannot read it, or when none was
            kept.

    Returns:
        The error, then the clone in place of the error's final period.
    """
    return f"{error.removesuffix('.')}{kept_clone_words(kept_clone)}" if kept_clone else error


def uncommitted_words(count: int) -> str:
    """Return what keeps the files of a child that no commit holds, or "" when there are none."""
    return f"{grammar.plural(count, 'file')} uncommitted, kept in its end tree" if count else ""


def stopped_work(held: str, kept_clone: str) -> str:
    """Return what holds a stopped child's work.

    Args:
        held: What the imported ref holds, empty without a ref.
        kept_clone: The clone at the stop, empty when unknown.

    Returns:
        The import and the clone that holds any uncommitted edits.
    """
    return f"not merged; {held or 'no commit imported'}{kept_clone_words(kept_clone)}"


# A failed child's error can be a generated worker label or arbitrary prose.
_OLD_WORKER_LABEL = re.compile(
    r"stale(?: · died launching|"
    r"(?: · (?:1 question|(?:[2-9]|[1-9][0-9]+) questions) pending)?"
    r"(?: · (?:1 answer|(?:[2-9]|[1-9][0-9]+) answers) saved for the resume)?)"
)


def failure_label(error: str) -> str:
    """Read a failed child's saved worker label.

    Args:
        error: The child end's error, without a surrounding notice.

    Returns:
        The current label for a generated status, or the original free-form error.
    """
    return error.replace("stale", "dead", 1) if _OLD_WORKER_LABEL.fullmatch(error) else error


def number_label(number: int, *, reviewer: bool) -> str:
    """Return the child's place within its task or panel, when recorded."""
    label = "reviewer" if reviewer else "attempt"
    return f"{label} {number}" if number > 0 else label


@dataclasses.dataclass(frozen=True, slots=True)
class ChildLimits:
    """The ceiling a child runs under.

    Attributes:
        max_turns: The turn cap the child's `harness.max_turns` is clamped to; None keeps the
            config's value.
        deadline_at: The wall-clock second (epoch) the child must have ended by; None for none.
            Wall-clock, since it crosses the process boundary into the child.
    """

    max_turns: int | None = None
    deadline_at: float | None = None

    def clamp_turns(self, configured: int) -> int:
        """Return the child's turn cap: the smaller of the configured value and the cap.

        Args:
            configured: `harness.max_turns`, -1 for unlimited.

        Returns:
            The configured value under the cap; a configured -1 cannot lift the cap.
        """
        if self.max_turns is None:
            return configured
        if configured < 0:
            return self.max_turns
        return min(configured, self.max_turns)


@dataclasses.dataclass(frozen=True, slots=True)
class DispatchAuthority:
    """Separate work dispatch from configured harness panels and bound descendants.

    Attributes:
        work: The model and steer may dispatch work.
        panels: The harness may dispatch a panel's reviewers.
        deadline_at: The owning child's deadline, inherited by every descendant.
    """

    work: bool = True
    panels: bool = False
    deadline_at: float | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ChildContinuation:
    """A parent's instruction for another execution of an existing child.

    Attributes:
        number: The child's original number in its group.
        instruction: Its next instruction.
        fresh: Restore a new clone rather than reuse the stopped child's clone.
        commits: Commits beyond the base on the retained ref.
    """

    number: int
    instruction: str
    fresh: bool = False
    commits: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class ChildTask:
    """Name one child to dispatch, as the parent expands a `/parallel` segment.

    Attributes:
        task: The child's task text.
        model: The child's selector (a role name or `provider/model`), None for the
            worker's own settings.
        pins: The operator's pins, passed beside the task so the child's manifest task stays clean.
        allowance: The child's share of the parent's allowance; None for the config's caps.
        limits: The child's turn cap and deadline; None for the config's own.
        contract: A harness-owned bounded conversation; None for work.
        settings: Resolved settings for this launch.
        role: The role that names a reviewer's or a judge's settings; "" for the one that the
            selector of work reads.
        number: The reserved attempt number, or zero for position in a standalone batch.
        continuation: The existing child and its next instruction; None starts a new child.
        task_source: Who supplied the task.
        parent_answers: Whether the parent's model answers the child's `ask_user` questions.
        parent_task_id: The task this child holds in the parent's graph, if any.
    """

    task: str
    model: str | None
    pins: tuple[str, ...] = ()
    allowance: budget_usage.BudgetAllowance | None = None
    limits: ChildLimits | None = None
    contract: kinds.ConversationContract | None = None
    settings: kinds.ModelSettings | None = None
    role: str = ""
    continuation: ChildContinuation | None = None
    task_source: DispatchSource = "operator"
    number: int = 0
    parent_answers: bool = False
    parent_task_id: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ChildSpec:
    """Name one child to run.

    Attributes:
        number: The child's index in its group.
        session_id: The child's session id.
        worktree: The child's workspace clone.
        settings: What the child's role runs with, resolved from its selector; None for the
            worker's own, which the child's config carries unchanged.
        driver_role: The role that names those settings; "" for the one of its mode.
        mode: The child's session mode, which names its bucket under the origin's state.
        task_source: Who supplied the task.
        sibling_notice: The parent's snapshot of the other children, empty for a sole child.
        parent_task_id: The task this child holds in the parent's graph, if any.
    """

    number: int
    session_id: str
    worktree: pathlib.Path
    settings: kinds.ModelSettings | None
    driver_role: str = ""
    mode: kinds.LoopMode = "run"
    task_source: DispatchSource = "operator"
    sibling_notice: str = ""
    parent_task_id: str | None = None

    @property
    def number_label(self) -> str:
        """Return the attempt or reviewer number for this launch."""
        return number_label(self.number, reviewer=self.mode == "reviewer")


@dataclasses.dataclass(frozen=True, slots=True)
class Imported:
    """What a child's import retained in the origin.

    Attributes:
        session_dir: The child's session dir under the origin's state.
        ref: The ref the import fetched the child's work into; "" when only the record came.
        tip: That ref's commit; "" with no ref.
    """

    session_dir: pathlib.Path
    ref: str = ""
    tip: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class ChildContext:
    """The last measured conversation size and activity of a child.

    Attributes:
        tokens: Full provider input at its last measured call; None when unknown.
        last_run_at: Epoch of its last journal activity when it ended; None when unknown.
    """

    tokens: int | None = None
    last_run_at: float | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ChildEnd:
    """How one execution of a child ended, and what it left.

    Attributes:
        status: `never_started` (its worker never reported a start; it used nothing),
            `finished` (it ended by itself and left a result), `stopped` (it was stopped and
            left a result up to the stop; agent6 never merges it by itself) or `failed` (it
            ended and the parent holds no result).
        stopped_by: What stopped the child: its parent, its deadline, the run's budget or the
            end of the execution that started it. Empty for a direct stop or no stop.
        error: Why it never started or left no result; "" otherwise.
        ref: The ref in the parent's repository that holds its commits; "" when the import
            brought none.
        commits: The commits on `ref` beyond the child's base; 0 when it brought none; None
            when `ref` holds a tip whose count is unknown.
        context: Its last measured conversation size and activity.
        kept_clone: The clone kept at the stop or after a failed import, empty when none was
            recorded.
        uncommitted_files: The files of its end tree that no commit on ref holds; 0 when none.
    """

    status: EndStatus
    stopped_by: StoppedBy = ""
    error: str = ""
    ref: str = ""
    commits: int | None = 0
    context: ChildContext = ChildContext()
    kept_clone: str = ""
    uncommitted_files: int = 0

    @property
    def has_result(self) -> bool:
        """Whether it left a result: it finished, or it was stopped after one."""
        return self.status in ("finished", "stopped")

    @property
    def words(self) -> str:
        """Return how it ended, as every surface says it."""
        stop = STOP_WORDS[self.stopped_by] if self.stopped_by else ""
        if self.status == "finished":
            return "finished"
        if self.status == "stopped":
            return stop or STOP_WORDS[""]
        if self.status == "never_started":
            # A launch's error already says what stopped it.
            why = self.error or stop
            return f"never started: {why}" if why else "never started"
        head = f"{stop}: no result" if stop else "no result"
        return f"{head} ({self.error})" if self.error else head


@dataclasses.dataclass(frozen=True, slots=True)
class ChildMerge:
    """What the parent did with a child's work.

    Attributes:
        status: `merged` (the work is in the parent's chain), `no_changes` (the parent holds
            nothing to merge), `conflict` (the merge stopped on conflicts; the end's ref keeps
            the work), `failed` (the merge could not run or was refused) or `retained`
            (agent6 merged nothing, by rule; the end's ref holds the work).
        sha: The merge commit; "" unless merged.
        conflicts: The files in conflict; empty unless the git could name them.
        error: Why the merge failed or was refused; "" otherwise.
    """

    status: MergeStatus
    sha: str = ""
    conflicts: tuple[str, ...] = ()
    error: str = ""

    @property
    def conflict_words(self) -> str:
        """Return a conflict's words, naming its files when git named them."""
        files = ", ".join(self.conflicts)
        return f"merge conflict in {files}" if files else "merge conflict"


@dataclasses.dataclass(frozen=True, slots=True)
class ReturnedChild:
    """One child of a completed dispatch: how it ended and what its parent did with its work.

    Attributes:
        session_id: The child's session id.
        end: How its execution ended; None when the parent holds no end.
        merge: What the parent did with its work; None before the merge step handled it.
    """

    session_id: str
    end: ChildEnd | None
    merge: ChildMerge | None


@dataclasses.dataclass(frozen=True, slots=True)
class ChildResult:
    """Record the outcome of one child.

    Attributes:
        spec: The child run.
        session_dir: Where its run state lives.
        branch: The branch the child was given; a name, not proof that work was imported.
        end: How it ended, and the ref and commits its import brought.
        imported_tip: The commit the import fetched its work at; "" when none.
        verification: Its own gate's word at its end; None when it never said.
        usage: What the child used, read from its imported record; None when it is unknown.
        report: What the child said at its end, its finish summary; "" when it ended another
            way.
        pid: The child process when the parent ended it without an import, or the spawn
            started one that never reported; 0 otherwise.
        import_error: Why the parent did not import the child's work.
    """

    spec: ChildSpec
    session_dir: pathlib.Path
    branch: str
    end: ChildEnd
    imported_tip: str = ""
    verification: kinds.Verification | None = None
    usage: budget_usage.UsageSettlement | None = None
    report: str = ""
    pid: int = 0
    import_error: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class Launched:
    """A child its spawner started, before it has ended.

    Attributes:
        spec: The child run.
        session_dir: Where its run state lives.
        branch: The branch the child was given.
        pid: The child process; 0 when the spawner started none of its own.
    """

    spec: ChildSpec
    session_dir: pathlib.Path
    branch: str
    pid: int = 0


class ChildSpawner(Protocol):
    """Start one child."""

    def __call__(self, spec: ChildSpec, task: str) -> Launched | ChildResult:
        """Start the child on the task: launched, or the result of one that never started."""
        ...


def _no_stop() -> None:
    """Stop nothing: the hook of a child that has already ended."""


@dataclasses.dataclass(frozen=True, slots=True)
class StartedChild:
    """One child started in the background, watched until it has ended and been imported.

    Attributes:
        session_id: The child's session id.
        result: Resolves once: with the child's result after its import, or with why it
            never ran.
        stop: Asks the child to stop now; its result still resolves, with its work imported
            and never merged.
        workspace: Where a continued child resumed, empty on first launch.
        question_asked: Journals, once, that the child's model asked the question with this
            id; None for a child whose parent's model does not answer its questions.
    """

    session_id: str
    result: concurrent.futures.Future[ChildResult]
    stop: Callable[[], None] = _no_stop
    workspace: str = ""
    question_asked: Callable[[str], None] | None = None


class SelectionError(Exception):
    """A roster cannot be resolved before launch."""


class WorkImportError(SelectionError):
    """The run cannot import work, regardless of the child selector."""


@runtime_checkable
class ResolvingSpawner(Protocol):
    """An application spawner can check a whole request before starting any part."""

    resolve: Callable[[list[ChildTask]], list[ChildTask]]
    start: GroupChildSpawner


class GroupChildSpawner(Protocol):
    """Start a group of sibling children, each imported into the parent's repo at its end.

    The parent supplies the tasks and the group id (`p<seq>`). The call returns at once.
    `app.parallel.children` starts a watch thread per child. On that thread,
    `app.parallel.child_runtime` clones, spawns, awaits and imports the child. A child that
    failed to start, outlived the teardown or was refused at import leaves the parent's repo
    untouched, and its end says so.
    """

    def __call__(
        self, children: list[ChildTask], group: str, *, at: str | None = None
    ) -> list[StartedChild]:
        """Start the children as one group, from the commit `at` when given, in dispatch order."""
        ...


@dataclasses.dataclass(frozen=True, slots=True)
class Cost:
    """What a candidate spent, as far as its usage record shows.

    Attributes:
        usd: The dollars its priced calls cost.
        lower_bound: Some of its calls had no price, so it spent at least `usd`.
    """

    usd: float
    lower_bound: bool = False

    @classmethod
    def of(cls, usage: budget_usage.UsageSettlement | None) -> Cost | None:
        """Return a child's cost from its settled usage; None when no usage record came back."""
        return None if usage is None else cls(usage.usd, lower_bound=usage.usd_partial)


@dataclasses.dataclass(frozen=True, slots=True)
class CandidateBrief:
    """One attempt at a task, as its judges and the mechanical order read it.

    Attributes:
        session_id: The attempt's session id.
        task: The task it was given.
        diff: Its change from the commit it started at; "" when there is none or git could
            not read it.
        verification: Its own gate's word; None when it never said.
        gated: Whether its own role had the harness run the gate, so `unverified` is a verdict
            the harness owed; False where nothing crowns a winner.
        cost: What it spent; None when no usage record came back, so the cost is unknown.
        ref: The branch or ref that holds its work; "" when none does.
        tip: That ref's commit; "" when none.
        summary: What it said at its end; "" when it gave none.
        diff_error: Why git could not read its diff, safe for a model to read; "" when it did.
    """

    session_id: str
    task: str
    diff: str
    verification: kinds.Verification | None
    cost: Cost | None
    ref: str = ""
    tip: str = ""
    summary: str = ""
    diff_error: str = ""
    gated: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class Ranking:
    """The ranked candidates in merge order.

    Attributes:
        order: The ranked children's session ids, best first.
        ranked_by: `judge` when a judge's order ranked them, else `mechanical`.
        rationale: The judges' words; "" for the mechanical order.
        winner: The child selected to merge, or "" when the order crowns none: every gate ran
            red, or a child that did not verify was ranked over one that did.
        fallback: Why the mechanical order ranked; "" when judges did.
        judge_cost_usd: What the judges spent; 0.0 when none ran.
        judge_cost_partial: Whether that spend is a lower bound.
    """

    order: tuple[str, ...]
    ranked_by: Literal["judge", "mechanical"] = "mechanical"
    rationale: str = ""
    winner: str = ""
    fallback: str = ""
    judge_cost_usd: float = 0.0
    judge_cost_partial: bool = False


class RankRecorder(Protocol):
    """Record the order a dispatch's attempts were ranked in, outside the dispatch record."""

    def __call__(
        self,
        candidates: Sequence[CandidateBrief],
        results: Sequence[ChildResult],
        ranking: Ranking,
        *,
        group: str,
    ) -> None:
        """Stamp the ranking on the manifests, journal it and print the ranked table."""
        ...


class ChildRecoverer(Protocol):
    """Find an interrupted group's children, stop what still runs and import what finished."""

    def __call__(self, group: str, children: Sequence[str]) -> list[ChildResult]:
        """Return a result per child found, including interrupted launches with files left."""
        ...


@dataclasses.dataclass(frozen=True, slots=True)
class Started:
    """What a work dispatch started in the background, or why it started nothing.

    Attributes:
        children: The accepted ids, including children waiting for a place.
        messages: One report per accepted task or refusal.
        groups: The group id of each dispatch record written.
    """

    children: tuple[str, ...]
    messages: tuple[str, ...]
    groups: tuple[str, ...] = ()

    @property
    def message(self) -> str:
        """Return the plain tool reply."""
        return "\n".join(self.messages)


@dataclasses.dataclass(frozen=True, slots=True)
class DispatchResult:
    """What a completed dispatch did, for the caller to deliver as it sees fit.

    Attributes:
        group: The group id the children were stamped with; "" when nothing was dispatched.
        dispatched: Whether children ran; False for a refusal before any clone.
        children: Each child's end and merge in roster order, or None for a reviewer without
            a result.
        message: The one notice summarizing the outcome, or the refusal.
        base: The commit the children were cut from; "" when none ran.
    """

    group: str
    dispatched: bool
    children: tuple[ReturnedChild | None, ...]
    message: str
    base: str = ""
