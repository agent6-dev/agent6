"""Record tool calls and results, attachments, checkpoints and MCP servers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import pydantic

from agent6.sessions import journal


class GitErrors(journal.Event):
    """A git command of agent6 exited 0 and printed errors."""

    TYPE: ClassVar[str] = "git.errors"
    command: str = pydantic.Field(description='The git command, such as "git add".')
    errors: tuple[str, ...] = pydantic.Field(
        description='Git\'s distinct error lines, without "error: ".'
    )


class CheckpointCommitted(journal.Event):
    """The turn produced a checkpoint commit."""

    TYPE: ClassVar[str] = "checkpoint.committed"
    turn: int = pydantic.Field(description="The session's turn number.")
    sha: str = pydantic.Field(description="The commit identifier, possibly abbreviated.")
    subject: str = pydantic.Field(description="The checkpoint commit's subject.")
    task_id: str | None = pydantic.Field(default=None, description="Task identifier.")


class CheckpointFailed(journal.Event):
    """The checkpoint commit, or a worktree read, failed."""

    TYPE: ClassVar[str] = "checkpoint.failed"
    turn: int = pydantic.Field(description="The session's turn number.")
    error: str = pydantic.Field(description="The failure diagnostic.")
    worktree_status: str = pydantic.Field(description="Git status when the commit failed.")
    commit_subject: str = pydantic.Field(
        description="The attempted commit subject; empty when the worktree read failed."
    )


class CheckpointLeftOut(journal.Event):
    """A checkpoint left ignored or untracked edits outside its commit."""

    TYPE: ClassVar[str] = "checkpoint.left_out"
    turn: int = pydantic.Field(description="The session's turn number.")
    ignored: tuple[str, ...] = pydantic.Field(
        description="Ignored edits left outside the checkpoint.",
    )
    untracked: tuple[str, ...] = pydantic.Field(
        description="Untracked edits left outside the checkpoint.",
    )


class CommandBackgrounded(journal.Event):
    """A command was handed back as a background job."""

    TYPE: ClassVar[str] = "command.backgrounded"
    background_id: str = pydantic.Field(description="Background job identifier.")
    handle: str = pydantic.Field(description="Launcher-instance-scoped job handle.")
    elapsed_s: float = pydantic.Field(description="Elapsed command time in seconds at handback.")


# How a background command ended; `died` is an end without an exit code.
CommandEndState = Literal["exited", "stopped", "died"]


class CommandEnded(journal.Event):
    """agent6 first saw that a background job had ended."""

    TYPE: ClassVar[str] = "command.ended"
    background_id: str = pydantic.Field(description="Background job identifier.")
    state: CommandEndState = pydantic.Field(
        description="How it ended: `stopped` by the model, the operator or the session's end;"
        " `died` when no exit code was seen."
    )
    exit_code: int | None = pydantic.Field(description="Its exit code; null when none was seen.")
    duration_s: float | None = pydantic.Field(
        description="Seconds from its start to its end; null when agent6 saw the end late."
    )
    detail: str = pydantic.Field(
        description="Why its cleanup failed or its output is incomplete, else empty."
    )


class DiffUpdated(journal.Event):
    """The chain gained a commit. Its patch is empty if git could not read it."""

    TYPE: ClassVar[str] = "diff.updated"
    MAX_CHARS: ClassVar[int] = 8000
    sha: str = pydantic.Field(description="The commit identifier, possibly abbreviated.")
    patch: str = pydantic.Field(description="The commit's patch, capped at 8000 characters.")
    truncated: bool | None = pydantic.Field(
        default=None, description="Whether the patch was cut. Older records omit this field."
    )
    error: str = pydantic.Field(
        default="",
        description="Why git could not read the patch, empty on success or in older records.",
    )
    additions: int | None = pydantic.Field(
        default=None,
        description=(
            "Lines the commit adds, as git counts them; null when git could not count them. "
            "Older records omit this field."
        ),
    )
    deletions: int | None = pydantic.Field(
        default=None,
        description=(
            "Lines the commit deletes, as git counts them; null when git could not count them. "
            "Older records omit this field."
        ),
    )


class McpServerUnavailable(journal.Event):
    """An MCP server was rejected or failed to start."""

    TYPE: ClassVar[str] = "mcp.server_unavailable"
    server: str = pydantic.Field(
        description="MCP server name or, for a rejected editor entry, its position in `mcpServers`."
    )
    error: str = pydantic.Field(description="The failure diagnostic.")


class McpSkippedTool(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Name one listed MCP tool that is not offered to the model."""

    tool: str = pydantic.Field(description="The tool name the server listed; empty when none.")
    reason: str = pydantic.Field(description="Why the tool is not offered.")


class McpToolsSkipped(journal.Event):
    """A started MCP server listed tools that are not offered to the model."""

    TYPE: ClassVar[str] = "mcp.tools_skipped"
    server: str = pydantic.Field(
        description="MCP server name or, for a rejected editor entry, its position in `mcpServers`."
    )
    count: int = pydantic.Field(description="How many listed tools are not offered.")
    tools: tuple[McpSkippedTool, ...] = pydantic.Field(
        description="The first 20 of them, in listing order."
    )


class AttachmentMetadata(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Identify an attachment without its binary content."""

    source_label: str = pydantic.Field(
        description=(
            "The file path or tool name that identifies the attachment's source;"
            " empty for an image the operator sent."
        )
    )
    media_type: str = pydantic.Field(description="The attachment's media type.")
    byte_size: int = pydantic.Field(description="The size of the original bytes.")
    sha256: str = pydantic.Field(description="The SHA-256 digest of the original bytes.")
    payload_omitted: Literal[True] = pydantic.Field(
        description="Marks that the journal holds no payload."
    )


class MediaRefused(journal.Event):
    """An attachment was refused by its tool or model route."""

    TYPE: ClassVar[str] = "media.refused"
    provider_tool_call_id: str = pydantic.Field(
        description="The provider's tool-use identifier; empty for an image the operator sent."
    )
    reason: str = pydantic.Field(description="The reason for the outcome.")
    route: str | None = pydantic.Field(
        default=None,
        description="The model route that refused the attachment.",
    )
    text: str | None = pydantic.Field(default=None, description="The event's text.")
    attachment: AttachmentMetadata | None = pydantic.Field(
        default=None,
        description="Attachment metadata without its binary content.",
    )


class OutputWriteFailed(journal.Event):
    """A tool result or verify notice could not save its output or its copy for commands."""

    TYPE: ClassVar[str] = "output.write_failed"
    provider_tool_call_id: str = pydantic.Field(
        description="The provider's tool-use identifier; empty for a harness verify notice."
    )
    path: str = pydantic.Field(
        description=(
            "The file agent6 tried to write: the saved output or its copy for commands;"
            " empty without a session folder."
        )
    )
    error: str = pydantic.Field(description="The failure diagnostic.")


class ToolCall(journal.Event):
    """A tool was dispatched, including calls that a guard rejects."""

    TYPE: ClassVar[str] = "tool.call"
    name: str = pydantic.Field(description="Tool or skill name.")
    args_preview: dict[str, Any] = pydantic.Field(
        description="The arguments with long values clipped, or a skill's argument text.",
    )
    call_id: int | None = pydantic.Field(
        default=None,
        description=(
            "The tool call correlated with this event; null in a journal written before ids."
        ),
    )
    execution_id: str | None = pydantic.Field(
        default=None,
        description="The dispatching execution; null in a journal written before ids.",
    )
    model_call_id: str | None = pydantic.Field(
        default=None,
        description="The model call whose response made the call; null for a harness-run tool.",
    )
    panel_id: str | None = pydantic.Field(default=None, description="Review panel identifier.")
    reviewer_index: int | None = pydantic.Field(
        default=None,
        description="The reviewer's roster position; null outside a reviewer.",
    )
    provider_tool_call_id: str | None = pydantic.Field(
        default=None,
        description="The provider's tool-use id for the block; null for a harness-run tool.",
    )
    turn: int | None = pydantic.Field(
        default=None,
        description="The session's turn number; null for a harness-run tool.",
    )


class ToolResult(journal.Event):
    """A dispatched tool returned its result or refusal."""

    TYPE: ClassVar[str] = "tool.result"
    HEAD_MAX_CHARS: ClassVar[int] = 300
    name: str = pydantic.Field(description="Tool or skill name.")
    ok: bool = pydantic.Field(
        description="Whether the handler returned a result; a command's failure is its exit_code.",
    )
    summary: str = pydantic.Field(description="The result or outcome in words.")
    call_id: int | None = pydantic.Field(
        default=None,
        description=(
            "The tool call correlated with this event; null in a journal written before ids."
        ),
    )
    execution_id: str | None = pydantic.Field(
        default=None,
        description="The dispatching execution; null in a journal written before ids.",
    )
    model_call_id: str | None = pydantic.Field(
        default=None,
        description="The model call whose response made the call; null for a harness-run tool.",
    )
    panel_id: str | None = pydantic.Field(default=None, description="Review panel identifier.")
    reviewer_index: int | None = pydantic.Field(
        default=None,
        description="The reviewer's roster position; null outside a reviewer.",
    )
    provider_tool_call_id: str | None = pydantic.Field(
        default=None,
        description="The provider's tool-use id for the block; null for a harness-run tool.",
    )
    turn: int | None = pydantic.Field(
        default=None,
        description="The session's turn number; null for a harness-run tool.",
    )
    exit_code: int | None = pydantic.Field(
        default=None,
        description="A command's exit code; null while it runs in the background or when unknown.",
    )
    duration_s: float | None = pydantic.Field(
        default=None,
        description="A command's wall-clock seconds until the result.",
    )
    timed_out: bool | None = pydantic.Field(
        default=None,
        description="Whether the runner ended the command at its deadline.",
    )
    exec_failed: bool | None = pydantic.Field(
        default=None,
        description="Whether the command could not be started.",
    )
    background_id: str | None = pydantic.Field(
        default=None,
        description="The background job the command continues as, when handed back.",
    )
    paths: tuple[str, ...] | None = pydantic.Field(
        default=None,
        description="Affected repository-relative paths.",
    )
    changes: Sequence[Any] | None = pydantic.Field(
        default=None,
        description=(
            "Each file an edit or patch wrote: its `path` (workspace-relative, or absolute "
            "outside the workspace), and `before` and `after` as references to the `objects/` "
            "values holding its text. `before` is null for a created file and `after` for a "
            "deleted one. Absent when the texts exceed 64 KiB together, and in a journal "
            "written before the field."
        ),
    )
    stdout_tail: str | None = pydantic.Field(
        default=None,
        description="Capped standard-output tail.",
    )
    stderr_tail: str | None = pydantic.Field(
        default=None,
        description="Capped standard-error tail.",
    )
    stdout_truncated: bool | None = pydantic.Field(
        default=None,
        description="Whether stdout_tail is a cut of the output; null when its end is unknown.",
    )
    stderr_truncated: bool | None = pydantic.Field(
        default=None,
        description="Whether stderr_tail is a cut of the output; null when its end is unknown.",
    )
    stopped_by_operator: bool | None = pydantic.Field(
        default=None,
        description=(
            "Whether an immediate operator stop ended the command, or a stop ended the call's"
            " wait for approval."
        ),
    )
    network: tuple[str, ...] | None = pydantic.Field(
        default=None,
        description=(
            "The connections the run's proxy refused since the previous command result, one "
            "line each as the model reads it; absent when none."
        ),
    )
    attachment: AttachmentMetadata | None = pydantic.Field(
        default=None,
        description="Attachment metadata without its binary content.",
    )
    head_tail: str | None = pydantic.Field(
        default=None,
        description="A read preview or attachment summary.",
    )
    lines_total: int | None = pydantic.Field(
        default=None,
        description="Total lines in the file read.",
    )
