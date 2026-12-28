# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Hold a session's end and the snapshot a resume re-enters.

`SessionResult` is what the harness returns and `SessionSnapshot` the provider-agnostic state
written before each provider call; the loop saves it and `load_session_snapshot` loads it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import pathlib
from collections.abc import Mapping
from typing import Any, Literal

import pydantic

from agent6 import errors, json_shape, kinds, media, portable
from agent6.harness import loop_conversation
from agent6.sessions import journal, objects
from agent6.sessions import outputs as session_outputs
from agent6.tools import mcp_search

# Every way a session can end; `SessionResult` says what each means.
SessionEndReason = Literal[
    "finish_session",
    "finish_planning",
    "answered",
    "silent_finish",
    "went_quiet",
    "reply_cut",
    "budget_exhausted",
    "provider_error",
    "metric_plateau",
    "no_progress",
    "tool_error_stuck",
    "verify_command_unexecutable",
    "setup_command_failed",
    "sandbox_unavailable",
    "loop_guard_killed",
    "interactive_stop",
    "interrupted",
    "crashed",
    "steer_abort",
    "steer_exit",
    "undone",
    "detached",
    "plan_unreadable",
    "max_turns",
    "gate_stale",
    "gate_red_at_base",
    "children_ranked",
    "no_child_result",
    "no_child_passed",
]


@dataclasses.dataclass(frozen=True, slots=True)
class SessionResult:
    """Hold the final state of a session.

    The end reasons, constructed by the loop unless a layer is named:
        finish_session: the model called finish_session.
        finish_planning: the model called finish_planning in plan mode.
        answered: the final prose of an ask session is the answer.
        interrupted: a KeyboardInterrupt (the app layer).
        crashed: the loop escaped with a fault (the app layer).
        steer_exit: /exit at the pause menu.
        silent_finish: the model sent a complete reply with text and no tool call.
        went_quiet: the model sent neither text nor a tool call.
        reply_cut: the model's reply was cut off with no complete tool call.
        budget_exhausted: the budget tracker raised; partial progress is kept.
        provider_error: a provider error survived the retry.
        metric_plateau: a metric run tied its prior best after enough samples.
        no_progress: the same verify failure outlived the no-progress ladder (resumable).
        tool_error_stuck: the same tool error outlived the tool-error ladder (resumable).
        verify_command_unexecutable: the operator's verify or metric command cannot run in the jail.
        setup_command_failed: a worktree's setup command failed before the first
            turn (the app layer).
        sandbox_unavailable: the host refused the jail, the container or the isolation level
            the run's commands need (the app layer).
        loop_guard_killed: an identical tool call repeated past the kill threshold.
        interactive_stop: the operator chose stop at the after-commit hook.
        steer_abort: the operator stopped the run, mid-call, at a turn boundary or while parked.
        undone: the operator sent /undo; a child was forked at the state before their message.
        detached: the operator chose detach; the CLI respawns a detached resume, and records this
            end only when that resume is refused.
        plan_unreadable: plan mode could not re-read plan.md (resumable).
        max_turns: the turn cap was hit without a finish.
        gate_stale: the worker finished over a red gate it declares stale, with a replacement
            proposed; the gate is unchanged and the run does not pass.
        gate_red_at_base: the gate was red before the run touched anything.
        children_ranked: a group's children ran and were ranked; no model finished it (the app
            layer).
        no_child_result: no child of a group produced a rankable result (the app layer).
        no_child_passed: no child of a group went green (the app layer).

    Attributes:
        completed: Whether the model stopped deliberately; never whether the work verified.
        reason: The end reason.
        summary: The end's summary text.
        turns: The turns run.
        tool_calls: The tool calls made.
        list_open_tasks: Include every open subtask in the receipt, not just those awaiting a mark.
        finish_payload: The finish tool's payload, when any.
        stale_gate: The replacement gate the worker last proposed in any finish_session call
            of the execution; recorded, never acted on.
        verification: The gate's word for the final tree, also carried by `session.stop`.
        child_verification: The child attempt behind a pass the parent did not run.
        unrecorded: The end a detach leaves out of the journal; None for an end it holds.
    """

    completed: bool
    reason: SessionEndReason
    summary: str
    turns: int
    tool_calls: int
    finish_payload: dict[str, Any] | None = None
    stale_gate: str = ""
    verification: kinds.Verification = "not_applicable"
    final_verify_id: str | None = None
    child_verification: journal.ChildVerification | None = None
    unrecorded: journal.SessionStop | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class End:
    """Record a decision to end the run, as `loop_finish.finish` applies it.

    The finish checkpoints a dirty worktree first, writes the `session.stop` event, then returns
    the result.

    Attributes:
        reason: The end reason.
        summary: The end's summary text.
        completed: Whether the model stopped deliberately.
        verdict: How completion affects pending tasks: `failed`, `grounded` on the final tree's
            verify state, or `passed`.
        checkpoint: Whether to checkpoint a dirty worktree; an operator's stop keeps the choice.
        event: Whether to write the event; a detach hands it to the caller, which respawns the run.
        roots: Whether to pass the pending root tasks; None passes them on a clean verdict only.
        scoped: Whether a scoped gate certified the tree, for a `passed` verdict.
        list_open_tasks: Include every open subtask in the receipt, not just those awaiting a mark.
        finish_payload: The finish tool's payload, when any.
        plan_markdown: The plan to publish if the finish is accepted.
        fields: Extra fields on the event.
    """

    reason: SessionEndReason
    summary: str
    completed: bool = False
    verdict: Literal["failed", "grounded", "passed"] = "failed"
    checkpoint: bool = True
    event: bool = True
    roots: bool | None = None
    list_open_tasks: bool = False
    scoped: bool = False
    finish_payload: dict[str, Any] | None = None
    plan_markdown: str = ""
    fields: Mapping[str, Any] = dataclasses.field(default_factory=dict)


class ResumeError(Exception):
    """A resume cannot proceed from the recorded session state."""


class StartObservations(pydantic.BaseModel):
    """Hold what a session's first start saw, for the system prompt of each of its executions.

    Attributes:
        branch: The checked-out branch; "" on a detached HEAD or outside git.
        head_sha: HEAD's sha; "" before the first commit or outside git.
        file_count: How many tracked files, without the hidden ones.
        is_git: The workspace is in a git repository.
        top_level: The top-level entries shown in the prompt.
        top_level_omitted: Visible entries left out to fit the listing.
        recent_log: The recent one-line log; "" outside git.
        memory_index: The rendered memory index, "" for an empty memory; None until an execution
            that has a memory draws it.
    """

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    branch: str
    head_sha: str
    file_count: int
    is_git: bool
    top_level: tuple[str, ...]
    top_level_omitted: int
    recent_log: str
    memory_index: str | None


# 0 while the project is alpha: the persisted shape changes without a bump.
SNAPSHOT_VERSION = 0
_MESSAGES = pydantic.TypeAdapter(list[dict[str, object]])


class SessionSnapshot(pydantic.BaseModel):
    """Hold the persisted state of an in-flight session, what a resume re-enters and a fork clones.

    The loop advances `loop_state.json` at every safe boundary (before each provider call and
    after each turn's tools land) and writes `checkpoints/<NNNN>.json` once per turn before the
    call, so `fork --at-turn` has one meaning. `loop_state.json` and `turn_in_flight.json` stay
    full, with no reference into `objects/`: they are recovery state. The messages are
    anthropic-shaped, so an OpenAI transcript cannot seed a resume. Every field added since
    version 1 except `observed` has an additive default that reads as "nothing observed".

    Attributes:
        version: The snapshot format, refused when it is not `SNAPSHOT_VERSION`.
        observed: What the first start saw, for the system prompt that a resume renders; None for
            a contract conversation, whose prompt states none of it.
        messages: The conversation, including the origin of operator notices.
        tool_calls: The tool calls made so far.
        next_turn: The turn the snapshot's provider call runs.
        root_task_id: The task graph's root, when the run has one.
        original_task: The composed task.
        task_source: Who supplied the opening task, even after a summary replaces it.
        last_steer: The delivery number and text used to locate an undo checkpoint.
        operator_task: The words before composition; absent in old snapshots.
        base_sha: The base the run's work starts from, which `baseline_ok` describes; a resume
            whose work merged moves it.
        verify_command: The gate the execution ran, () when gateless; a resume tells the model
            of another one.
        review_rejections_total: The ends the before-finish panel rejected in the run; at
            `max_rejections` it advises.
        verify_ever_passed: Whether any verify passed.
        verify_ever_failed: Whether any verify failed.
        gateless_ever_edited: Whether a gateless run edited the tree.
        metric_revision: The metric.set revision these scores describe, or zero without one.
        metric_best_score: The best metric score, when a metric is configured.
        metric_at_ceiling: Ignored on input and omitted on write.
        last_verify_ok: The last verify's result, carried only onto a clean tree at `head_sha`.
        edited_since_verify: Whether the tree changed after the last verify.
        baseline_ok: Whether the gate passed on the base commit `base_sha`.
        verify_withheld: Whether approval withheld the gate in the saved execution.
        verify_scoped: Whether the full gate overran its timeout; a fact about the suite, so it
            carries unconditionally.
        ok_tool_calls: The executed dispatches, for the standing spin guard.
        mcp_loaded_tools: Server tool identities in first-load order, including before a clear.
        standing_tools_mark: The dispatch count at the last standing re-entry, -1 before any.
        standing_fruitless: The fruitless standing re-entries in a row.
        parallel_groups_dispatched: The /parallel groups dispatched, run-lifetime because child
            ids embed the group number.
        pins: The operator's /pin texts, re-injected after every context restart.
        agents_md: Each AGENTS.md the run was given, relative to the git root, and the id of
            the tool result that carries its text; "" for a start-chain file or an omission notice.
        delivered_questions: The queued questions whose answers the model has read.
        head_sha: The chain tip at this turn, "" when git was unreadable; a fork cuts here and a
            resume checks it for divergence.
        graph_version: The task graph version a fork rebuilds by replay, 0 when unreadable.
        journal_size: The bytes of the session's journal when this state was saved; None when
            unknown.
    """

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.field_serializer("messages")
    def persisted_messages(self, value: list[dict[str, object]]) -> list[dict[str, object]]:
        """Omit pixels from snapshots and checkpoints without reopening source paths.

        Args:
            value: The live conversation wire.

        Returns:
            Messages with image omission placeholders.
        """
        return _MESSAGES.validate_python(media.omit_payloads(value), strict=True)

    version: int = SNAPSHOT_VERSION
    observed: StartObservations | None
    messages: list[dict[str, Any]]
    tool_calls: int
    next_turn: int
    root_task_id: str | None
    original_task: str
    task_source: loop_conversation.TaskSource = "harness"
    verify_command: tuple[str, ...]
    review_rejections_total: int = 0
    verify_ever_passed: bool = False
    verify_ever_failed: bool = False
    gateless_ever_edited: bool = False
    metric_revision: int = pydantic.Field(default=0, ge=0)
    metric_best_score: float | None = None
    metric_at_ceiling: bool = pydantic.Field(default=False, exclude=True)
    final_verify_id: str | None = None
    verify_tree: str | None = None
    last_verify_ok: bool | None = None
    edited_since_verify: bool = False
    baseline_ok: bool | None = None
    verify_scoped: bool = False
    verify_withheld: bool = False
    ok_tool_calls: int = 0
    mcp_loaded_tools: tuple[mcp_search.Identity, ...] = ()
    standing_tools_mark: int = -1
    standing_fruitless: int = 0
    parallel_groups_dispatched: int = 0
    pins: tuple[str, ...] = ()
    agents_md: dict[str, str] = pydantic.Field(default_factory=dict)
    delivered_questions: tuple[str, ...] = ()
    head_sha: str = ""
    graph_version: int = 0
    journal_size: int | None = None
    operator_task: str = ""
    last_steer: tuple[int, str] = (0, "")
    base_sha: str = ""


def _load_state_object(path: pathlib.Path, what: str) -> dict[str, object]:
    """Read a state JSON file whose top level must be an object.

    Args:
        path: The file.
        what: The file's name in errors.

    Returns:
        The parsed object.

    Raises:
        ValueError: When the file is not valid JSON or its top level is not an object.
    """
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"unreadable {what} at {path}: {exc}") from exc
    if not json_shape.is_object(raw):
        raise ValueError(
            f"malformed {what} at {path}: expected a JSON object, got {type(raw).__name__}"
        )
    return raw


def write_checkpoint(path: pathlib.Path, snapshot: SessionSnapshot) -> None:
    """Write a numbered checkpoint after publishing its message objects.

    Args:
        path: The numbered file in the session's checkpoints directory.
        snapshot: The provider-neutral state, with media omitted by its serializer.
    """
    record = objects.reference_fields(
        snapshot.model_dump(mode="json"), path.parent.parent / "objects"
    )
    portable.atomic_write(path, json.dumps(record, separators=(",", ":")))


class SnapshotShapeError(ValueError):
    """A snapshot of this version whose fields `SessionSnapshot` refuses.

    Attributes:
        fields: The top-level fields that failed, sorted.
    """

    def __init__(self, message: str, fields: tuple[str, ...]) -> None:
        super().__init__(message)
        self.fields = fields


def load_session_snapshot(path: pathlib.Path) -> SessionSnapshot:
    """Load a snapshot, `loop_state.json` or a checkpoint.

    Args:
        path: The snapshot file.

    Returns:
        The snapshot.

    Raises:
        ValueError: When the snapshot predates `SNAPSHOT_VERSION`; resume and fork turn it into
            a refusal.
        SnapshotShapeError: When it has a bad shape; a `ValueError` that names the fields.
    """
    raw = _load_state_object(path, "run-state snapshot")
    session_dir = path.parent.parent if path.parent.name == "checkpoints" else path.parent
    raw = objects.materialize(raw, session_dir / "objects", record_path=path)
    version = raw.get("version")
    if version != SNAPSHOT_VERSION:
        raise ValueError(
            f"run-state snapshot at {path} is version {version!r}, not {SNAPSHOT_VERSION}: this "
            "run predates a state-format change and cannot be resumed or forked. Start a new run."
        )
    try:
        return SessionSnapshot.model_validate(raw)
    except pydantic.ValidationError as exc:
        words = errors.validation_words(exc)
        failed = {str(error["loc"][0]) for error in exc.errors() if error["loc"]}
        raise SnapshotShapeError(
            f"malformed run-state snapshot at {path}: {words}", tuple(sorted(failed))
        ) from exc


# Written before a turn's tools dispatch, rewritten as each call returns, and deleted once the
# snapshot advances past the turn or the execution ends itself.
TURN_IN_FLIGHT_NAME = "turn_in_flight.json"


class InFlightResult(pydantic.BaseModel):
    """Keep a tool result with its saved outputs and any omitted operator answer."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    content: str
    mcp_loaded_tools: tuple[mcp_search.Identity, ...] = ()
    unshown_answer: str | None = None
    outputs: tuple[session_outputs.OutputRef, ...] = ()


class TurnInFlight(pydantic.BaseModel):
    """Hold the turn whose tools are dispatching, for a resume after the execution dies in it.

    Attributes:
        turn: The turn.
        assistant: The assistant message's content blocks, verbatim.
        results: The results that returned, in call order.
    """

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    turn: int
    assistant: tuple[Any, ...]
    results: tuple[InFlightResult, ...] = ()


def write_turn_marker(path: pathlib.Path, flight: TurnInFlight) -> None:
    """Write the marker; a failed write never fails the turn.

    Args:
        path: The marker file.
        flight: The turn and the results that returned so far.
    """
    with contextlib.suppress(OSError):
        portable.atomic_write(path, flight.model_dump_json(exclude_none=True))


def read_turn_marker(path: pathlib.Path) -> TurnInFlight | None:
    """Return the marker, or None when it is absent or unreadable.

    Args:
        path: The marker file.

    Returns:
        The turn whose tools may have run, or None.

    Raises:
        ValueError: The file holds no marker (another agent6 version wrote it, or it is damaged).
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        return TurnInFlight.model_validate_json(text)
    except pydantic.ValidationError as exc:
        raise ValueError(errors.validation_words(exc)) from exc


def clear_turn_marker(path: pathlib.Path) -> None:
    """Delete the marker when present."""
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def complete_interrupted_turn(
    conversation: loop_conversation.Conversation,
    calls: tuple[loop_conversation.ToolUse, ...],
    items: list[loop_conversation.ToolResultItem | loop_conversation.Notice],
) -> tuple[str, ...]:
    """Pair each call with its result or an interruption before saving the turn.

    Args:
        conversation: The conversation ending in the assistant's reply.
        calls: The reply's calls in dispatch order.
        items: The results and notices so far.

    Returns:
        The names of the calls that never returned.
    """
    returned = sum(isinstance(item, loop_conversation.ToolResultItem) for item in items)
    for call in calls[returned:]:
        error = f"{call.name} was interrupted before it returned and was not re-run"
        items.append(
            loop_conversation.ToolResultItem(
                tool_use_id=call.id, content=json.dumps({"error": error}), for_call=call
            )
        )
    conversation.results(items)
    return tuple(call.name for call in calls[returned:])


def fold_interrupted_turn(
    snapshot: SessionSnapshot,
    flight: TurnInFlight,
    *,
    load_image: loop_conversation.ImageLoader | None = None,
) -> tuple[SessionSnapshot, tuple[str, ...]]:
    """Return the snapshot advanced past the turn its execution died in.

    Args:
        snapshot: The snapshot written before the turn's model call.
        flight: The turn's marker.
        load_image: Reloads an operator's image the snapshot names.

    Returns:
        The snapshot whose next model call follows the turn, and the names of the calls that
        never returned.

    Raises:
        ValueError: The marker's blocks do not continue the snapshot's conversation.
    """
    conversation = loop_conversation.Conversation.from_wire(
        snapshot.messages, load_image=load_image
    )
    calls = conversation.assistant(flight.assistant).tool_uses
    if not calls:
        raise ValueError("the in-flight turn holds no tool call")
    items: list[loop_conversation.ToolResultItem | loop_conversation.Notice] = []
    loaded = dict.fromkeys(snapshot.mcp_loaded_tools)
    for call, result in zip(calls, flight.results, strict=False):
        items.append(
            loop_conversation.ToolResultItem(
                tool_use_id=call.id,
                content=result.content,
                for_call=call,
                unshown_answer=result.unshown_answer,
                outputs=result.outputs,
            )
        )
        loaded.update(dict.fromkeys(result.mcp_loaded_tools))
    interrupted = complete_interrupted_turn(conversation, calls, items)
    folded = snapshot.model_copy(
        update={
            "messages": conversation.to_wire(snapshot=True),
            "next_turn": flight.turn + 1,
            "tool_calls": snapshot.tool_calls + len(flight.results),
            "mcp_loaded_tools": tuple(loaded),
        }
    )
    return folded, interrupted
