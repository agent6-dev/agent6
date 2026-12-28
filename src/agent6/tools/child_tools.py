# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A run's children as the tools reach them: read one, wait for one, steer one, stop one.

A child is background work of its parent, named by its session id beside a command's
`bg<N>`. The loop owns the children and hands the tools this view of them.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

from agent6.sessions import layout as sessions_layout
from agent6.tools import results, schema, sessions, tool_errors, waits

if TYPE_CHECKING:
    from agent6.tools import dispatch

# The characters of a child's transcript a read renders before it keeps the last lines.
_TRANSCRIPT_CHARS = 20_000
# The ended children a read without an id lists: the ones that ended last.
_ENDED_LISTED = 10


@dataclasses.dataclass(frozen=True, slots=True)
class ChildLine:
    """One child of the run, as the background roster shows it.

    Attributes:
        id: The child's session id, the handle `parallel` returned.
        attempt: Its number within this task.
        state: Where the child stands, including its review, ranking or recorded result.
        task: Its first nonblank task line, cut at a word to 80 characters.
        running: Whether this child has started and is still running or being ranked.
        mergeable: Whether the child stopped or its continued work awaits an explicit merge.
        commits: Its measured commits beyond start, None when unknown.
        holds_task: The id of the listed task the child holds, or None.
        ended_at: Epoch of its last activity once it has ended, 0 when no time was recorded;
            None while it has not ended. Off the wire.
    """

    id: str
    attempt: int
    state: str
    task: str
    running: bool
    mergeable: bool = False
    commits: int | None = None
    holds_task: str | None = None
    ended_at: float | None = None

    def to_wire(self) -> dict[str, object]:
        """Return the fields beside the child's transcript tail."""
        fields = dataclasses.asdict(self)
        del fields["ended_at"]
        if not self.holds_task:
            del fields["holds_task"]
        return fields

    def line(self) -> str:
        """Return the roster line."""
        count = (
            ""
            if self.commits is None
            else (f" · {self.commits} commit{'' if self.commits == 1 else 's'} beyond start")
        )
        holding = f" · holds task {self.holds_task}" if self.holds_task else ""
        return f"[{self.id}] attempt {self.attempt} · {self.state}{holding}{count}: {self.task}"


class Children(Protocol):
    """The children of one run, as its loop hands them to the tools."""

    def start(self, task: str, spec: str, *, task_id: str = "") -> results.StartedResult:
        """Start one task's children and return their ids at once."""
        ...

    def roster(self) -> tuple[ChildLine, ...]:
        """Return every child the run's tasks started, in the order started."""
        ...

    def wait(self, child: str, wait_s: float, interrupted: Callable[[], bool]) -> bool:
        """Return whether the child ended within `wait_s`; with "", whether the next one did."""
        ...

    def asked(self) -> bool:
        """Return whether a child asked a question no notice has told this run's model of."""
        ...

    def stop(self, child: str) -> None:
        """Ask a running child to stop now; an ended one is left as it is."""
        ...

    def steer(self, child: str, text: str) -> str:
        """Steer a running child or continue an unmerged child; a refusal raises."""
        ...

    def merge(self, child: str) -> str:
        """Request a child's merge at the next boundary; a refusal raises."""
        ...

    def answer(self, child: str, question_id: str, answers: tuple[str, ...]) -> bool:
        """Answer a child's pending question; False when another answer stands; a refusal raises."""
        ...


def listed(roster: tuple[ChildLine, ...]) -> tuple[tuple[str, ...], int]:
    """Return the lines of a read without an id, and how many ended children they leave out.

    Args:
        roster: The run's children, in dispatch order.

    Returns:
        A line per child that has not ended and per child of the `_ENDED_LISTED` that ended
        last, in the roster's order; then the count of the others.
    """
    ended = [(c.ended_at, place) for place, c in enumerate(roster) if c.ended_at is not None]
    earlier = {place for _, place in sorted(ended)[:-_ENDED_LISTED]}
    lines = tuple(child.line() for place, child in enumerate(roster) if place not in earlier)
    return lines, len(earlier)


def addressed(args: schema.ReadBackgroundInput, roster: tuple[ChildLine, ...]) -> bool:
    """Return whether a read is of the children: a child's id, or a wait for the next to end.

    Args:
        args: The read's arguments.
        roster: The run's children.

    Returns:
        True for a child's id, and for no id with a wait while a child runs or waits.
    """
    if args.id:
        return any(child.id == args.id for child in roster)
    return bool(args.wait_s) and any(child.running or child.state == "queued" for child in roster)


def read(
    args: schema.ReadBackgroundInput,
    children: Children,
    *,
    shells: tuple[str, ...],
    wait_s: float,
    interrupted: Callable[[], bool],
    state_dir: pathlib.Path | None,
) -> results.BackgroundResult:
    """Read one child after waiting for it, or wait for the next child to end.

    Args:
        args: The read's arguments, which `addressed` took for the children's.
        children: The run's children.
        shells: The command roster for a read without an id.
        wait_s: The resolved maximum seconds to wait for the child to end.
        interrupted: Cuts the wait short.
        state_dir: The project's state dir, where a child's journal is; None renders none.

    Returns:
        Both rosters without an id. With an id, that child's fields and transcript tail.
    """
    with waits.during(wait_s):
        ended = children.wait(args.id, wait_s, interrupted)
    roster = children.roster()
    if not args.id:
        running = not ended and any(child.running for child in roster)
        lines, earlier = listed(roster)
        return results.BackgroundRosterResult(
            shells=shells, children=lines, earlier=earlier, running=running
        )
    child = next(child for child in roster if child.id == args.id)
    # A queued continuation has the same id as the execution that ended.
    text = (
        "(no transcript yet)"
        if child.state == "queued"
        else _transcript(state_dir, child.id, args.tail_lines)
    )
    return results.BackgroundReadResult(child, text)


def _transcript(state_dir: pathlib.Path | None, child: str, tail_lines: int) -> str:
    """Return the last lines of a child's conversation, as `read_session` renders one.

    Args:
        state_dir: The project's state dir.
        child: The child's session id.
        tail_lines: The most lines returned.

    Returns:
        The tail, or a note when the child has no journal yet.
    """
    found = sessions_layout.session_layout(state_dir, child) if state_dir is not None else None
    if found is None:
        return "(no transcript yet)"
    lines = sessions.conversation(found, max_chars=_TRANSCRIPT_CHARS).splitlines()
    if len(lines) > tail_lines:
        lines = [f"... {len(lines) - tail_lines} earlier lines ...", *lines[-tail_lines:]]
    return "\n".join(lines)


def parallel(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.StartedResult:
    """Start one task's children through the loop.

    Args:
        ctx: The run's children.
        raw: The model's arguments.

    Returns:
        The children started, or the refusal.

    Raises:
        ToolError: The loop holds no children; the gates refused earlier otherwise.
    """
    request = schema.ParallelInput.model_validate(raw)
    if ctx.children is None:
        raise tool_errors.ToolError("not available (no child dispatcher in this front-end)")
    return ctx.children.start(request.task, request.spec, task_id=request.task_id)


def steer_child(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.SteeredResult:
    """Send a running child an instruction through the loop.

    Args:
        ctx: The run's children.
        raw: The model's arguments.

    Returns:
        The child steered and when it reads the instruction.

    Raises:
        ToolError: The loop holds no children, or the id names no running child of the run.
    """
    request = schema.SteerChildInput.model_validate(raw)
    if ctx.children is None:
        raise tool_errors.ToolError("not available (no child dispatcher in this front-end)")
    return results.SteeredResult(request.id, ctx.children.steer(request.id, request.text))


def answer_child(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.ChildAnswerResult:
    """Answer a question a child of the run asked with `ask_user`, through the loop.

    The arguments name the child, the question id and the answers: the harness marks the answer
    as the parent's, and nothing here can mark it as the operator's.

    Args:
        ctx: The run's children.
        raw: The model's arguments.

    Returns:
        The child, the question id, and whether this answer or another surface's stands.

    Raises:
        ToolError: The loop holds no children, or the child has no such pending question.
    """
    request = schema.AnswerChildInput.model_validate(raw)
    if ctx.children is None:
        raise tool_errors.ToolError("not available (no child dispatcher in this front-end)")
    written = ctx.children.answer(request.id, request.question_id, request.answers)
    return results.ChildAnswerResult(request.id, request.question_id, answered=written)


def merge_child(ctx: dispatch.ToolContext, raw: dict[str, Any]) -> results.RawResult:
    """Request a child's merge through the loop.

    Args:
        ctx: The run's children.
        raw: The model's arguments.

    Returns:
        The child id and when the merge runs.
    """
    request = schema.MergeChildInput.model_validate(raw)
    assert ctx.children is not None
    message = ctx.children.merge(request.id)
    return results.RawResult({"merge_requested": request.id, "message": message})
