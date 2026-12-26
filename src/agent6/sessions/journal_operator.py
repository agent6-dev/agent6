"""Record operator presence, approvals, questions, steers, tasks and parallel children."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import pydantic

from agent6 import kinds, operator_input
from agent6.graph import models
from agent6.sessions import journal


class ApprovalAnswer(journal.Event):
    """The operator answered an approval request."""

    TYPE: ClassVar[str] = "approval.answer"
    id: str = pydantic.Field(description="Approval prompt identifier.")
    approved: bool = pydantic.Field(description="Whether the request was approved.")
    standing: bool = pydantic.Field(
        default=False,
        description=(
            'Whether the answer covers the scope\'s later calls ("allow all", "deny all"),'
            ' or every unlisted host\'s ("deny unlisted").'
        ),
    )
    source: str = pydantic.Field(description="Where the request or result came from.")
    call_id: int | None = pydantic.Field(
        default=None,
        description="The tool call the answer gates; null for a verify the harness runs.",
    )


class ApprovalPrompt(journal.Event):
    """A command is waiting for the operator's approval."""

    TYPE: ClassVar[str] = "approval.prompt"
    id: str = pydantic.Field(description="Approval prompt identifier.")
    prompt: str = pydantic.Field(description="The words presented to the operator.")
    answers: tuple[str, ...] = pydantic.Field(
        description=(
            "The answers offered, in order: yes, session, no, session-deny or, on a host's"
            " ask, deny-unlisted; any other answer denies."
        ),
    )
    scope: str | None = pydantic.Field(
        default=None,
        description=(
            "What a standing answer covers: command, mcp.<server>, host.<name>, or host for a"
            " literal address, which only deny-unlisted covers; null for none."
        ),
    )
    call_id: int | None = pydantic.Field(
        default=None,
        description="The tool call correlated with this event.",
    )
    sandbox: kinds.ApprovalSandbox | None = pydantic.Field(
        default=None,
        description=(
            "The sandbox of the child whose approval this relays; null for the session's own"
            " approval, whose execution target states it."
        ),
    )


class BtwAnswered(journal.Event):
    """A side question received an answer."""

    TYPE: ClassVar[str] = "btw.answered"
    btw_id: str = pydantic.Field(description="Side-question identifier.")
    block: str = pydantic.Field(description="The rendered question and answer block.")


class BtwOpened(journal.Event):
    """The operator opened a side question."""

    TYPE: ClassVar[str] = "btw.opened"
    btw_id: str = pydantic.Field(description="Side-question identifier.")
    question: str = pydantic.Field(description="The question presented to the operator.")


class GraphNode(pydantic.BaseModel, frozen=True, extra="forbid"):
    """One task node, projected to the fields the live viewers render."""

    title: str = pydantic.Field(description="The task, one line.")
    rationale: str = pydantic.Field(default="", description="Why the task exists.")
    status: models.NodeStatus = pydantic.Field(description="The node's status.")
    parent_id: str | None = pydantic.Field(description="The parent's id; null for the root.")
    children: tuple[str, ...] = pydantic.Field(description="The child ids, in execution order.")
    created_by: str = pydantic.Field(default="", description="The actor that added it.")
    standing: bool = pydantic.Field(
        default=False, description="Whether it is the never-passing fallback node."
    )
    held_by: tuple[str, ...] = pydantic.Field(
        default=(), description="The ids of the children holding the task."
    )
    queued: tuple[str, ...] = pydantic.Field(
        default=(), description="The holders waiting for a place."
    )
    notes: str = pydantic.Field(default="", description="Appended prose.")
    awaiting_mark: bool = pydantic.Field(
        default=False, description="Whether a child returned and the task waits for its parent."
    )


class GraphUpdate(journal.Event):
    """The task graph and its current focus."""

    TYPE: ClassVar[str] = "graph.update"
    nodes: dict[str, GraphNode] = pydantic.Field(description="Task nodes keyed by identifier.")
    cursor: str | None = pydantic.Field(
        default=None,
        description="Current task identifier; null when none is selected.",
    )


class OperatorPresence(journal.Event):
    """The operator's observed attachment state changed."""

    TYPE: ClassVar[str] = "operator.presence"
    presence: str = pydantic.Field(description="The observed operator attachment and away state.")


class RankedCandidate(pydantic.BaseModel, frozen=True, extra="forbid"):
    """One candidate of a ranked parallel group."""

    session_id: str = pydantic.Field(description="The candidate's session id.")
    verify: str = pydantic.Field(description="The candidate's verification result, or `unknown`.")
    cost_usd: float = pydantic.Field(description="The candidate's spend in USD.")
    cost: str = pydantic.Field(
        default="", description="The listings' cost cell: dollars, plan points or both."
    )


class ParallelCompared(journal.Event):
    """Parallel candidates were ranked."""

    TYPE: ClassVar[str] = "parallel.compared"
    group: str = pydantic.Field(description="Parallel dispatch group identifier.")
    ranked_by: str = pydantic.Field(description="The method used to rank the candidates.")
    rationale: str = pydantic.Field(description="The ranking explanation.")
    ranking: tuple[RankedCandidate, ...] = pydantic.Field(
        description="Candidates in ranked order with their verify and cost readings.",
    )
    judge_cost_usd: float = pydantic.Field(description="Ranking judge spend in USD.")
    judge_cost_partial: bool = pydantic.Field(
        description="Whether the judge spend is a lower bound.",
    )


class ParallelDispatched(journal.Event):
    """Parallel children were dispatched."""

    TYPE: ClassVar[str] = "parallel.dispatched"
    group: str = pydantic.Field(description="Parallel dispatch group identifier.")
    child_count: int = pydantic.Field(description="Number of children in the group.")
    tasks: tuple[str, ...] = pydantic.Field(
        description=(
            "Task previews (up to 200 characters each, `…` marking a cut): one per work group or"
            " reviewer."
        ),
    )
    source: str = pydantic.Field(
        default="operator",
        description="Who dispatched: operator (a steer), model (the tool) or panel.",
    )


class ParallelFailed(journal.Event):
    """Parallel child dispatch or execution failed."""

    TYPE: ClassVar[str] = "parallel.failed"
    group: str = pydantic.Field(description="Parallel dispatch group identifier.")
    children: Sequence[Any] | None = pydantic.Field(
        default=None,
        description=(
            "The `parallel.returned` rows of the children that never started or left no"
            " result, or whose merge conflicted or failed; absent when the dispatch itself"
            " failed."
        ),
    )
    error: str | None = pydantic.Field(default=None, description="The failure diagnostic.")


class ParallelChildActivity(journal.Event):
    """A child queued, started, ended, received a steer, asked a question or was answered."""

    TYPE: ClassVar[str] = "parallel.child_activity"
    child: str = pydantic.Field(description="The child's session id.")
    activity: Literal[
        "queued",
        "started",
        "finished",
        "failed",
        "stopped",
        "never_started",
        "steered",
        "asked",
        "answered",
    ] = pydantic.Field(description="What happened to the child.")
    detail: str = pydantic.Field(
        default="",
        description=(
            "The steer, summary or failure reason; for `asked` and `answered`, the id of the"
            " question (`question-3`)."
        ),
    )


class ParallelChildContinued(journal.Event):
    """A parent started another execution of its child."""

    TYPE: ClassVar[str] = "parallel.child_continued"
    group: str = pydantic.Field(description="The child's dispatch group.")
    child: str = pydantic.Field(description="The continued child's session id.")
    sequence: int = pydantic.Field(description="The child's continuation number, starting at 1.")


class ParallelChildMerged(journal.Event):
    """An explicit request to merge a child completed."""

    TYPE: ClassVar[str] = "parallel.child_merged"
    group: str = pydantic.Field(description="The child's dispatch group.")
    child: str = pydantic.Field(description="The requested child's session id.")
    status: str = pydantic.Field(
        description="The requested merge's outcome: `merged`, `conflict` or `failed`."
    )
    ref: str = pydantic.Field(description="The ref that holds the child's work.")
    sha: str = pydantic.Field(description="The merge commit, or empty when nothing merged.")
    conflicts: tuple[str, ...] = pydantic.Field(
        default=(), description="The files in conflict; empty unless it conflicted."
    )
    error: str = pydantic.Field(
        default="", description="Why the merge failed or was refused; empty otherwise."
    )


class ParallelReturned(journal.Event):
    """A dispatch ended, whether or not any child work merged."""

    TYPE: ClassVar[str] = "parallel.returned"
    group: str = pydantic.Field(description="Parallel dispatch group identifier.")
    children: Sequence[Any] = pydantic.Field(
        description=(
            "Each child in dispatch order: its `session_id`, its `end` (`status`, `stopped_by`,"
            " `error`, `ref`, `commits`, `context`, `kept_clone`, `uncommitted_files`) and its"
            " `merge` (`status`, `sha`, `conflicts`, `error`), each null when not recorded. Empty"
            " when the launch yielded no results."
        ),
    )
    source: str = pydantic.Field(
        default="operator",
        description="Who dispatched: operator (a steer), model (the tool) or panel.",
    )


class QuestionAnswer(journal.Event):
    """The operator or the session's parent answered questions, or nobody could answer."""

    TYPE: ClassVar[str] = "question.answer"
    id: str = pydantic.Field(description="Question prompt identifier.")
    answers: tuple[str, ...] = pydantic.Field(
        description="Answers aligned with the requested questions.",
    )
    source: str = pydantic.Field(description="Where the request or result came from.")
    unseen: bool = pydantic.Field(
        description="Whether nobody could answer and no question remains queued.",
    )
    answered_by: str | None = pydantic.Field(
        default=None,
        description=(
            "`parent` when the model of the session that dispatched this one gave the answers;"
            " absent for the operator's."
        ),
    )


class QuestionDelivered(journal.Event):
    """Queued answers were delivered to the model."""

    TYPE: ClassVar[str] = "question.delivered"
    ids: tuple[str, ...] = pydantic.Field(description="Identifiers of the delivered questions.")


class QuestionPrompt(journal.Event):
    """Questions were presented to the operator."""

    TYPE: ClassVar[str] = "question.prompt"
    id: str = pydantic.Field(description="Question prompt identifier.")
    questions: Sequence[Any] = pydantic.Field(description="The questions presented.")
    call_id: int | None = pydantic.Field(
        default=None,
        description="The tool call correlated with this event.",
    )
    wait: bool = pydantic.Field(description="Whether the call waits for answers.")


class StandingResumed(journal.Event):
    """A standing goal resumed after absorbing a soft stop."""

    TYPE: ClassVar[str] = "standing.resumed"
    reason: str = pydantic.Field(description="The reason for the outcome.")
    task_id: str = pydantic.Field(description="Task identifier.")
    turn: int = pydantic.Field(description="The session's turn number.")


class StandingSet(journal.Event):
    """The operator set a standing goal."""

    TYPE: ClassVar[str] = "standing.set"
    task_id: str = pydantic.Field(description="Task identifier.")
    title: str = pydantic.Field(description="Task or standing-goal text.")


class SteerDetached(journal.Event):
    """The operator's steer stopped the run for background resume."""

    TYPE: ClassVar[str] = "steer.detached"


class SteerExited(journal.Event):
    """The operator's steer ended the run and left the terminal."""

    TYPE: ClassVar[str] = "steer.exited"


class SteerFeedback(journal.Event):
    """A slash command in a steer returned feedback without invoking the model."""

    TYPE: ClassVar[str] = "steer.feedback"
    text: str = pydantic.Field(description="The feedback for the operator.")


class SteerInjected(journal.Event):
    """An operator instruction was injected into context."""

    TYPE: ClassVar[str] = "steer.injected"
    chars: int = pydantic.Field(description="Text length in characters.")
    text: str = pydantic.Field(description="The event's text.")
    images: tuple[operator_input.ImageRef, ...] = pydantic.Field(
        default=(), description="The images the operator sent with the instruction."
    )
    message_id: str | None = pydantic.Field(
        default=None, description="The id the front-end that took the instruction gave it, if any."
    )


class SteerFromParent(journal.Event):
    """An instruction the session's parent sent with `steer_child` was injected into context."""

    TYPE: ClassVar[str] = "steer.parent"
    chars: int = pydantic.Field(description="Text length in characters.")
    text: str = pydantic.Field(description="The parent's instruction.")


class SteerRequested(journal.Event):
    """The loop reached an operator steer request."""

    TYPE: ClassVar[str] = "steer.requested"
    turn: int = pydantic.Field(description="The session's turn number.")


class SteerSignalled(journal.Event):
    """Ctrl-C requested an operator steer during the run."""

    TYPE: ClassVar[str] = "steer.signalled"
    source: str = pydantic.Field(description="Where the request or result came from.")


class SteerSkill(journal.Event):
    """An operator steer invoked a skill."""

    TYPE: ClassVar[str] = "steer.skill"
    name: str = pydantic.Field(description="Tool or skill name.")
    args: str = pydantic.Field(
        description="Tool argument preview, or the skill invocation's argument text.",
    )


class SteerUndo(journal.Event):
    """The operator's steer requested an undo fork."""

    TYPE: ClassVar[str] = "steer.undo"


class TaskQueued(journal.Event):
    """The operator queued a task."""

    TYPE: ClassVar[str] = "task.queued"
    task_id: str = pydantic.Field(description="Task identifier.")
    title: str = pydantic.Field(description="Task or standing-goal text.")


class DriverBrief(pydantic.BaseModel, frozen=True, extra="forbid"):
    """The role, the model and the effort that run a session."""

    role: str = pydantic.Field(description="The role the session runs as.")
    provider: str = pydantic.Field(description="The provider entry's name.")
    model: str = pydantic.Field(description="The model id.")
    effort: str | None = pydantic.Field(
        description="The reasoning effort; null where agent6 sends none."
    )


class DriverSet(journal.Event):
    """A pick changed the role, the model or the effort that runs the session."""

    TYPE: ClassVar[str] = "driver.set"
    mode: str = pydantic.Field(description="The session mode.")
    role: str = pydantic.Field(description="The role the session runs as.")
    provider: str = pydantic.Field(description="The provider entry's name.")
    model: str = pydantic.Field(description="The model id.")
    effort: str | None = pydantic.Field(
        description="The reasoning effort; null where agent6 sends none."
    )
    was: DriverBrief = pydantic.Field(description="The driver before the change.")


class DirectiveRefused(journal.Event):
    """The loop refused an operator's slash command."""

    TYPE: ClassVar[str] = "directive.refused"
    kind: str = pydantic.Field(description="The slash command's name.")
    text: str = pydantic.Field(description="The event's text.")
    error: str = pydantic.Field(description="The failure diagnostic.")


class TaskRetired(journal.Event):
    """The operator retired a task."""

    TYPE: ClassVar[str] = "task.retired"
    task_id: str = pydantic.Field(description="Task identifier.")
    title: str = pydantic.Field(description="Task or standing-goal text.")


class TaskSurfaced(journal.Event):
    """A task became the current focus."""

    TYPE: ClassVar[str] = "task.surfaced"
    task_id: str = pydantic.Field(description="Task identifier.")
