# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Define `Event`, the base of every journal record, and the session and execution records.

The sink stamps the envelope (`ts`, `type`, `event_id`) and omits unset fields.
A sequence field serializes as a JSON list. The formats page lists every record in `journal_types`.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pydantic

from agent6 import child_records, kinds, operator_input


class Event(pydantic.BaseModel):
    """One journal event; `TYPE` is the row's `type`."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")
    TYPE: ClassVar[str] = ""


class EnvironmentAcquired(Event):
    """The run holds its container: as the owner whose start made it appear, or as a borrower."""

    TYPE: ClassVar[str] = "environment.acquired"
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    lifecycle_ref: str = pydantic.Field(
        description="The lease key, the one the target's lifecycle_ref names."
    )
    role: str = pydantic.Field(description="owner or borrower.")
    reason: str = pydantic.Field(
        description="Why the run holds that role, in the operator's words."
    )
    started: bool = pydantic.Field(
        description="Whether this run's start command made the container appear."
    )
    start_s: float | None = pydantic.Field(
        default=None,
        description="How long the start command took in seconds; null when none ran.",
    )


class EnvironmentStarting(Event):
    """The run's `[container].start` command is running; a container follows, or the run refuses."""

    TYPE: ClassVar[str] = "environment.starting"
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    command: tuple[str, ...] = pydantic.Field(description="The start command's argv.")


class ExecutionEnvironment(Event):
    """An environment lifecycle observation, independent of job settlement."""

    TYPE: ClassVar[str] = "execution.environment"
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    target_id: str | None = pydantic.Field(default=None, description="Recorded target reference.")
    outcome: str = pydantic.Field(description="left_running, stopped, unknown or not_applicable.")
    reason: str = pydantic.Field(description="The observation's reason, not stop authority.")


class ExecutionJobs(Event):
    """The command owner observed job settlement or could not confirm it."""

    TYPE: ClassVar[str] = "execution.jobs"
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    target_id: str | None = pydantic.Field(default=None, description="Recorded target reference.")
    outcome: str = pydantic.Field(description="settled or unknown.")
    reason: str = pydantic.Field(description="Why settlement is unknown, empty when confirmed.")


class ExecutionTarget(Event):
    """Immutable target facts recorded before workspace commands."""

    TYPE: ClassVar[str] = "execution.target"
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    target_id: str = pydantic.Field(
        description="Host-issued evidence reference, not launcher identity.",
    )
    target: kinds.ExecutionTargetStamp = pydantic.Field(
        description="ExecutionTargetStamp facts; null fields stay unobserved.",
    )


class JailDegraded(Event):
    """The sandbox started weaker than requested or left surviving processes."""

    TYPE: ClassVar[str] = "jail.degraded"
    detail: str = pydantic.Field(
        description="The sandbox degradation or surviving-process diagnostic.",
    )


class JailToolUnreachable(Event):
    """An executable found on the host failed to start twice in a row through `run_command`."""

    TYPE: ClassVar[str] = "jail.tool_unreachable"
    binary: str = pydantic.Field(description="The executable, as the commands named it.")


class LoopNote(Event):
    """A progress note in the session log."""

    TYPE: ClassVar[str] = "loop.note"
    text: str = pydantic.Field(description="The event's text.")


class LoopParked(Event):
    """A standing run parked at a turn boundary."""

    TYPE: ClassVar[str] = "loop.parked"
    turn: int = pydantic.Field(description="The execution's turn number.")
    reason: str = pydantic.Field(description="The reason for the outcome.")


class LoopParkedResumed(Event):
    """A parked run received work or an operator request."""

    TYPE: ClassVar[str] = "loop.parked.resumed"
    turn: int = pydantic.Field(description="The execution's turn number.")


class PackQuarantined(Event):
    """An ending operation left a `.agent6/pack.json` that `agent6 pack` did not write."""

    TYPE: ClassVar[str] = "pack.quarantined"
    path: str = pydantic.Field(description="The `pack.json` found.")
    renamed: str | None = pydantic.Field(
        default=None,
        description="Its new path; null when it was left where it is.",
    )
    warning: str = pydantic.Field(description="The warning the operator was given.")


class ExecutionRef(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Name one execution of one session."""

    session_id: str = pydantic.Field(min_length=1, description="Session identifier.")
    execution_id: str = pydantic.Field(min_length=1, description="Execution identifier.")


class SessionReplaced(Event):
    """This session left no resume point, so the editor's next prompt started another."""

    TYPE: ClassVar[str] = "session.replaced"
    new_session_id: str = pydantic.Field(
        description="Identifier of the session that replaced this one."
    )


class SessionResume(Event):
    """Emitted at the start of every resumed execution."""

    TYPE: ClassVar[str] = "session.resume"
    worker_pid: int | None = pydantic.Field(
        default=None, description="Pid that reported the resume."
    )
    session_id: str = pydantic.Field(description="Session identifier.")
    user_task: str = pydantic.Field(description="The displayed task text.")
    steer: str = pydantic.Field(description="The instruction supplied when resuming.")
    mode: str = pydantic.Field(description="The execution mode.")
    turn: int = pydantic.Field(description="The execution's turn number.")
    messages: int = pydantic.Field(description="Number of conversation messages.")
    execution_id: str = pydantic.Field(description="Execution identifier.")
    ancestors: tuple[ExecutionRef, ...] = pydantic.Field(
        default=(),
        description="The executions above this one, the top one first and the one that launched it"
        " last; absent when the operator started or resumed it.",
    )


class SessionResumeInterrupted(Event):
    """Resume found tool calls that never returned and will not be rerun."""

    TYPE: ClassVar[str] = "session.resume.interrupted"
    turn: int = pydantic.Field(description="The execution's turn number.")
    tools: tuple[str, ...] = pydantic.Field(
        description="Interrupted tool calls that will not be rerun.",
    )


class SessionStart(Event):
    """Emitted when the session is created."""

    TYPE: ClassVar[str] = "session.start"
    worker_pid: int | None = pydantic.Field(
        default=None, description="Pid that reported the start."
    )
    task_source: str = pydantic.Field(default="", description="Who supplied the task, when known.")
    session_id: str | None = pydantic.Field(default=None, description="Session identifier.")
    user_task: str = pydantic.Field(description="The displayed task text.")
    mode: str = pydantic.Field(description="The execution mode.")
    execution_id: str = pydantic.Field(description="Execution identifier.")
    images: tuple[operator_input.ImageRef, ...] = pydantic.Field(
        default=(), description="The images the operator sent with the task."
    )
    message_id: str | None = pydantic.Field(
        default=None, description="The id the front-end that took the task gave it, if any."
    )
    ancestors: tuple[ExecutionRef, ...] = pydantic.Field(
        default=(),
        description="The executions above this one, the top one first and the one that launched it"
        " last; absent when the operator started or resumed it.",
    )


class SettingObservation(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Keep one non-default setting as evidence, never as config."""

    key: str = pydantic.Field(description="The dotted config key.")
    value: str | float | int | bool | None = pydantic.Field(
        description="The value as `agent6 config show` prints it; *** where that masks it."
    )
    source: str = pydantic.Field(description="The winning layer, preset, flag or runtime policy.")
    file: str | None = pydantic.Field(default=None, description="The defining config file, if any.")


class ExecutionSettings(Event):
    """Record the non-default settings of one execution."""

    TYPE: ClassVar[str] = "execution.settings"
    execution_id: str = pydantic.Field(description="The execution whose settings were observed.")
    settings: tuple[SettingObservation, ...] = pydantic.Field(description="The observed settings.")


class ChildVerification(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Identify the child's full gate pass covering the parent's final tree."""

    session_id: str = pydantic.Field(min_length=1, description="The child that ran the gate.")
    verify_id: str = pydantic.Field(
        min_length=1, description="The attempt id in the child's journal."
    )
    tree: str = pydantic.Field(min_length=1, description="The git tree the child verified.")
    command: tuple[str, ...] = pydantic.Field(
        min_length=1, description="The full verify command that passed."
    )

    @property
    def label(self) -> str:
        """Name the session that ran the gate."""
        return f"verified by child {self.session_id}"

    @classmethod
    def from_stop(cls, event: dict[str, Any]) -> ChildVerification | None:
        """Read a child proof only for the passed tree it names.

        Args:
            event: A session.stop row.

        Returns:
            Its proof, or None when absent or damaged.
        """
        if event.get("verification") != "passed" or not event.get("child_verification"):
            return None
        try:
            proof = cls.model_validate(event["child_verification"])
        except pydantic.ValidationError:
            return None
        return proof if proof.tree == event.get("tree") else None


class SessionStop(Event):
    """The execution stopped, with its reason; the session stays resumable."""

    TYPE: ClassVar[str] = "session.stop"
    execution_id: str = pydantic.Field(description="Execution identifier; empty when unknown.")
    reason: str = pydantic.Field(description="The reason for the outcome.")
    stopped_by: child_records.StoppedBy = pydantic.Field(
        default="",
        description="What stopped a child: its parent, its deadline, the run's budget or the"
        " end of the execution that started it.",
    )
    last_turn: int = pydantic.Field(
        description="The number of the turn the execution ended on, 0 when it reached none.",
    )
    summary: str | None = pydantic.Field(
        default=None,
        description="The result or outcome in words.",
    )
    verification: str | None = pydantic.Field(
        default=None,
        description="Final verification state: passed, failed, unverified or not_applicable.",
    )
    scoped: bool | None = pydantic.Field(
        default=None,
        description="Whether verification ran only the selected nearby tests.",
    )
    final_verify_id: str | None = pydantic.Field(
        default=None,
        description="The session's final verification attempt identifier.",
    )
    child_verification: ChildVerification | None = pydantic.Field(
        default=None,
        description="The child's full gate pass covering this tree, when used instead.",
    )
    index_tree: str | None = pydantic.Field(
        default=None, description="The staged tree at a model-controlled stop, when available."
    )
    tree: str | None = pydantic.Field(
        default=None,
        description="The final working-tree content identifier.",
    )
    tool: str | None = pydantic.Field(default=None, description="The repeated tool's name.")
    streak: int | None = pydantic.Field(
        default=None,
        description="Number of consecutive matching turns or calls.",
    )


class SessionStranded(Event):
    """A finished run left edits uncommitted and made no commit."""

    TYPE: ClassVar[str] = "session.stranded"


class SessionUndone(Event):
    """Undo forked the run before its last operator message."""

    TYPE: ClassVar[str] = "session.undone"
    new_session_id: str = pydantic.Field(description="Identifier of the undo fork.")
    undone_text: str = pydantic.Field(description="The operator message taken back.")


class WorktreeSetup(Event):
    """The worktree's setup command finished."""

    TYPE: ClassVar[str] = "worktree.setup"
    execution_id: str | None = pydantic.Field(default=None, description="Execution identifier.")
    target_id: str | None = pydantic.Field(
        default=None,
        description="Recorded execution-target reference.",
    )
    command: tuple[str, ...] = pydantic.Field(description="Command argv.")
    exit_code: int | None = pydantic.Field(
        default=None,
        description="Command exit code; null if no exit was observed.",
    )
    duration_s: float = pydantic.Field(description="Command duration in seconds.")
    exec_failed: bool = pydantic.Field(
        description="Whether the setup command could not be executed.",
    )
    stdout_tail: str = pydantic.Field(description="Capped standard-output tail.")
    stderr_tail: str = pydantic.Field(description="Capped standard-error tail.")
