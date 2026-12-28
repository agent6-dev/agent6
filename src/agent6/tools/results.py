# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Typed tool-handler results.

Every handler returns one of these frozen values. `to_wire()` is the dict the loop JSON-dumps
into the model's tool result: keys, key order and value formats are the model-facing contract,
pinned by `tests/unit/test_tool_result_wire.py`. `summary()` is the one-line human string for
the log tail and the TUI. Frozen dataclasses, not pydantic: the wire dict is produced at the
boundary, never validated back in.
"""

from __future__ import annotations

import abc
import dataclasses
import shlex
from typing import TYPE_CHECKING, Any, override

from agent6 import evidence, grammar, kinds, terminal
from agent6.sessions import ipc
from agent6.tools import operator_prompts

if TYPE_CHECKING:
    from agent6.tools import background, child_tools


class ToolResult(abc.ABC):
    """One tool handler's typed result."""

    __slots__ = ()

    @property
    def attachments(self) -> tuple[kinds.MediaAttachment, ...]:
        """The attachments in delivery order, empty for text results."""
        return ()

    @abc.abstractmethod
    def to_wire(self) -> dict[str, Any]:
        """Return the model-facing dict, JSON-serialized verbatim by the loop."""

    def summary(self) -> str:
        """Return the one-line log and TUI summary, "ok" unless the result says more."""
        return "ok"


@dataclasses.dataclass(frozen=True, slots=True)
class MCPSearchResult(ToolResult):
    """The names loaded for the next request and whether unloaded matches remain."""

    loaded: tuple[str, ...]
    more: bool

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        return {"loaded": list(self.loaded), "more": self.more}

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        count = grammar.plural(len(self.loaded), "definition")
        return f"{count} loaded" + (", more match" if self.more else "")


# The most UTF-8 a call's recorded diff holds: both sides of all its files together.
DIFF_BUDGET_BYTES = 64 * 1024


@dataclasses.dataclass(frozen=True, slots=True)
class FileChange:
    """One file's text before and after a write.

    Attributes:
        path: The workspace-relative path; absolute for a file outside the workspace.
        before: The text before the write; None for a file the write created.
        after: The text after the write; None for a file the write deleted.
    """

    path: str
    before: str | None
    after: str | None


def within_diff_budget(changes: tuple[FileChange, ...]) -> bool:
    """Return whether both sides of every file fit `DIFF_BUDGET_BYTES` together."""
    size = 0
    for change in changes:
        for text in (change.before, change.after):
            # A character is at least one byte, so an oversized text is never encoded.
            if text and len(text) > DIFF_BUDGET_BYTES:
                return False
            size += len(text.encode("utf-8")) if text else 0
    return size <= DIFF_BUDGET_BYTES


def _diff_note(omitted: bool) -> str:
    return " (diff omitted for size)" if omitted else ""


@dataclasses.dataclass(frozen=True, slots=True)
class DocsIndexResult(ToolResult):
    """agent6_docs with no name: the list of available docs."""

    available: tuple[str, ...]

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        return {"available": list(self.available)}


@dataclasses.dataclass(frozen=True, slots=True)
class DocsContentResult(ToolResult):
    """One page of a named doc, counted in lines as read_file counts them.

    Attributes:
        name: The doc's name as asked.
        content: The page's text.
        start_line: The page's first line, 1-based.
        lines_returned: The number of lines on the page.
        lines_total: The doc's line count.
    """

    name: str
    content: str
    start_line: int
    lines_returned: int
    lines_total: int

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict, content last so a cut payload keeps the counts and `read_on`."""
        wire: dict[str, Any] = {
            "name": self.name,
            "start_line": self.start_line,
            "lines_returned": self.lines_returned,
            "lines_total": self.lines_total,
        }
        next_line = self.start_line + self.lines_returned
        if next_line <= self.lines_total:
            wire["read_on"] = {"name": self.name, "start_line": next_line}
        wire["content"] = self.content
        return wire

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        return f"{self.lines_returned} of {self.lines_total} lines"


@dataclasses.dataclass(frozen=True, slots=True)
class ReadFileResult(ToolResult):
    """read_file's content and line counts.

    Attributes:
        content: The text returned.
        size: Its size in bytes.
        lines_total: The line count of the file, or of the capped prefix when truncated.
        start_line: The first line returned; None for a full read, with `lines_returned`.
        lines_returned: The number of lines returned; None for a full read.
        truncated: The file was larger than the read cap, so the content and the line counts
            are of the capped prefix only.
    """

    content: str
    size: int
    lines_total: int
    start_line: int | None = None
    lines_returned: int | None = None
    truncated: bool = False

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        out: dict[str, Any] = {
            "content": self.content,
            "size": self.size,
            "lines_total": self.lines_total,
        }
        if self.start_line is not None:
            out["start_line"] = self.start_line
            out["lines_returned"] = self.lines_returned
        if self.truncated:
            out["truncated"] = True
        return out

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        return f"{self.size} bytes{' (truncated)' if self.truncated else ''}"


@dataclasses.dataclass(frozen=True, slots=True)
class ReadMediaResult(ToolResult):
    """A media result whose JSON is one sentence; the bytes ride beside it as the attachment."""

    media: kinds.MediaAttachment

    @property
    @override
    def attachments(self) -> tuple[kinds.MediaAttachment, ...]:
        """The file delivered separately from the text result."""
        return (self.media,)

    def to_wire(self) -> dict[str, Any]:
        """Return the one sentence the model reads; the journal keeps the metadata."""
        # A size, hash or omission marker here makes a model answer from the text, not the image.
        return {"content": f"{self.summary()}; the {self.media.modality} is attached below"}

    @override
    def summary(self) -> str:
        """Return the shared media label."""
        return self.media.summary()


@dataclasses.dataclass(frozen=True, slots=True)
class ListingResult(ToolResult):
    """read_file's entries of a folder, each counted as one line.

    Attributes:
        entries: The names returned, folders with a trailing slash.
        lines_total: The count of the folder's visible names, or the cap when truncated.
        start_line: The first entry returned; None for a whole listing, which carries no counts.
        hidden: How many entries the workspace boundary hides, counted rather than named.
        truncated: Whether the folder has more visible names than the cap.
    """

    entries: tuple[str, ...]
    lines_total: int
    start_line: int | None = None
    hidden: int = 0
    truncated: bool = False

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        out: dict[str, Any] = {"entries": list(self.entries)}
        if self.start_line is not None:
            out["lines_total"] = self.lines_total
            out["start_line"] = self.start_line
            out["lines_returned"] = len(self.entries)
        if self.hidden:
            out["hidden"] = self.hidden
        if self.truncated:
            out["truncated"] = True
        return out

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        extra = f", {self.hidden} hidden" if self.hidden else ""
        cut = " (truncated)" if self.truncated else ""
        return f"{len(self.entries)} entries{extra}{cut}"


@dataclasses.dataclass(frozen=True, slots=True)
class EditResult(ToolResult):
    """apply_edit that wrote.

    Attributes:
        applied: The kind of each edit applied, in order.
        path: The workspace-relative path, or the absolute path of a file outside the workspace.
        created: The write made the file; off the wire, read by the memory use record.
        changes: The file's text before and after; off the wire, journaled as the call's diff.
        diff_omitted: The text was over `DIFF_BUDGET_BYTES`, so `changes` holds none.
    """

    applied: tuple[str, ...]
    path: str
    created: bool = False
    changes: tuple[FileChange, ...] = ()
    diff_omitted: bool = False

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        return {"applied": list(self.applied), "path": self.path}

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        count = len(self.applied)
        outcome = (
            f"{self.applied[0]} applied"
            if count == 1
            else f"{count} edits: {', '.join(self.applied)}"
        )
        return outcome + _diff_note(self.diff_omitted)


@dataclasses.dataclass(frozen=True, slots=True)
class PatchResult(ToolResult):
    """apply_patch that wrote.

    Attributes:
        path: The first file's path: workspace-relative, or absolute outside the workspace.
        bytes_written: The bytes written in all.
        files: One (path, bytes_written) row per file for a multi-file patch; empty for one file.
        deleted: The paths the patch deleted, disjoint from `files`.
        healed: The hunks the matcher healed rather than matched exactly (`~rstrip`, `~indent`,
            `~moved`), so the model knows its context was off.
        changes: Each file's text before and after; off the wire, journaled as the call's diff.
        diff_omitted: The texts were over `DIFF_BUDGET_BYTES`, so `changes` holds none.
    """

    path: str
    bytes_written: int
    files: tuple[tuple[str, int], ...] = ()
    deleted: tuple[str, ...] = ()
    healed: tuple[str, ...] = ()
    changes: tuple[FileChange, ...] = ()
    diff_omitted: bool = False

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        wire: dict[str, Any] = {"path": self.path, "bytes_written": self.bytes_written}
        if self.files:
            wire["files"] = [{"path": p, "bytes_written": b} for p, b in self.files]
        if self.deleted:
            wire["deleted"] = list(self.deleted)
        if self.healed:
            wire["healed"] = list(self.healed)
        return wire

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        return self._outcome() + _diff_note(self.diff_omitted)

    def _outcome(self) -> str:
        if not self.deleted:
            if self.files:
                return f"patched {len(self.files)} files bytes={self.bytes_written}"
            return f"patched path={self.path} bytes={self.bytes_written}"
        if not self.files:
            if len(self.deleted) == 1:
                return f"deleted path={self.deleted[0]}"
            return f"deleted {len(self.deleted)} files"
        return (
            f"patched {len(self.files)} files, deleted {len(self.deleted)}"
            f" bytes={self.bytes_written}"
        )


@dataclasses.dataclass(frozen=True, slots=True)
class PreviewResult(ToolResult):
    """An edit tool's dry run.

    Attributes:
        path: The first file's path.
        diff: The unified diff, capped.
        hunks: The hunk count.
        bytes_before: The size on disk before.
        bytes_after: The size on disk after.
        truncated: Whether the diff was cut.
        would_apply: The kind of each edit, for apply_edit; None for apply_patch.
        files: Every previewed path in patch order for a multi-file patch; empty for one file.
        healed: The hunks the matcher would heal rather than match exactly.
    """

    path: str
    diff: str
    hunks: int
    bytes_before: int
    bytes_after: int
    truncated: bool
    would_apply: tuple[str, ...] | None = None
    files: tuple[str, ...] = ()
    healed: tuple[str, ...] = ()

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        out: dict[str, Any] = {
            "preview": True,
            "path": self.path,
            "diff": self.diff,
            "hunks": self.hunks,
            "bytes_before": self.bytes_before,
            "bytes_after": self.bytes_after,
            "truncated": self.truncated,
        }
        if self.would_apply is not None:
            out["would_apply"] = list(self.would_apply)
        if self.files:
            out["files"] = list(self.files)
        if self.healed:
            out["healed"] = list(self.healed)
        return out


@dataclasses.dataclass(frozen=True, slots=True)
class FetchResult(ToolResult):
    """fetch's response: one URL's text, with a 30x's Location since redirects are not followed."""

    url: str
    status: int
    content_type: str
    body: str
    location: str = ""

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        wire: dict[str, Any] = {
            "url": self.url,
            "status": self.status,
            "content_type": self.content_type,
            "body": self.body,
        }
        if self.location and 300 <= self.status < 400:
            wire["location"] = self.location
            wire["note"] = "redirects are not followed; fetch this URL if you still want it"
        return wire

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        return f"{self.status} · {len(self.body)} bytes"


@dataclasses.dataclass(frozen=True, slots=True)
class ExecResult(ToolResult):
    """The jailed command's outcome, for run_command and run_verify_command.

    A `background_id` means the command was handed back and still runs.
    `stopped_by_operator` means an immediate stop ended it before it finished, with no live handle.

    Attributes:
        returncode: The exit code, or None while running or when the code is unknown.
        stdout: The output so far.
        stderr: The errors so far.
        duration_s: The wall-clock time until the result.
        exec_failed: The command could not be started.
        command: What ran, for a command the model did not choose (a verify gate).
        background_id: The background job the command continues as, when handed back.
        timeout_s: The wall-clock cap the runner enforced, 0 when none.
        timed_out: The runner ended the command at its deadline.
        stopped_by_operator: The operator's immediate stop ended the command before it finished.
        moved_by_operator: The operator's `/background` or urgent instruction handed the command
            back; False for a hand-back at the check-in.
        network: The connections the run's proxy refused since the previous result that took
            them, an unlisted host's with the outcome of its ask.
    """

    returncode: int | None
    stdout: str
    stderr: str
    duration_s: float
    exec_failed: bool
    command: tuple[str, ...] = ()
    background_id: str = ""
    timeout_s: float = 0.0
    timed_out: bool = False
    stopped_by_operator: bool = False
    moved_by_operator: bool = False
    stdout_truncated: bool | None = None
    stderr_truncated: bool | None = None
    verification: evidence.VerificationEvidence | None = None
    network: tuple[str, ...] = ()

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        wire: dict[str, Any] = {
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_s": self.duration_s,
            "exec_failed": self.exec_failed,
        }
        if self.network:
            wire["network"] = list(self.network)
        if self.stdout_truncated is not None:
            wire["stdout_truncated"] = self.stdout_truncated
        if self.stderr_truncated is not None:
            wire["stderr_truncated"] = self.stderr_truncated
        if self.verification is not None:
            wire["verification"] = dataclasses.asdict(self.verification)
        if self.command:
            wire["command"] = shlex.join(self.command)
        if self.timed_out:
            wire["timed_out"] = True
            wire["timeout_s"] = self.timeout_s
        if self.stopped_by_operator:
            wire["stopped_by_operator"] = True
        elif self.background_id:
            wire["still_running"] = True
            wire["background_id"] = self.background_id
            if self.moved_by_operator:
                wire["moved_by_operator"] = True
        return wire

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        if self.stopped_by_operator:
            return f"operator's stop ended the command before it finished ({self.duration_s:.1f}s)"
        if self.background_id:
            return f"still running as {self.background_id} after {self.duration_s:.1f}s"
        if self.timed_out:
            return f"exit=124 (timed out at {self.timeout_s:.0f}s) in {self.duration_s:.1f}s"
        return f"exit={self.returncode} in {self.duration_s:.1f}s"


@dataclasses.dataclass(frozen=True, slots=True)
class MetricResult(ToolResult):
    """run_metric_command's outcome: the exec fields plus the parsed score."""

    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    exec_failed: bool
    score: float | None
    timeout_s: float = 0.0
    timed_out: bool = False
    stdout_truncated: bool | None = None
    stderr_truncated: bool | None = None
    network: tuple[str, ...] = ()

    @classmethod
    def from_exec(cls, res: ExecResult, score: float | None) -> MetricResult:
        """Pair an exec result with its parsed score.

        Args:
            res: The metric command's exec result.
            score: The parsed score, or None when the metric pattern found none.

        Returns:
            The metric result.

        Raises:
            ValueError: The command was handed back; a score needs a verdict.
        """
        if res.returncode is None:  # pragma: no cover - the gate sets no check-in
            raise ValueError("a metric command cannot be handed back: a score needs a verdict")
        return cls(
            returncode=res.returncode,
            stdout=res.stdout,
            stderr=res.stderr,
            duration_s=res.duration_s,
            exec_failed=res.exec_failed,
            score=score,
            timeout_s=res.timeout_s,
            timed_out=res.timed_out,
            stdout_truncated=res.stdout_truncated,
            stderr_truncated=res.stderr_truncated,
            network=res.network,
        )

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        wire: dict[str, Any] = {
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_s": self.duration_s,
            "exec_failed": self.exec_failed,
            "score": self.score,
        }
        if self.network:
            wire["network"] = list(self.network)
        if self.stdout_truncated is not None:
            wire["stdout_truncated"] = self.stdout_truncated
        if self.stderr_truncated is not None:
            wire["stderr_truncated"] = self.stderr_truncated
        if self.timed_out:
            wire["timed_out"] = True
            wire["timeout_s"] = self.timeout_s
        return wire

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        if self.timed_out:
            return f"exit=124 (timed out at {self.timeout_s:.0f}s) in {self.duration_s:.1f}s"
        return f"exit={self.returncode} in {self.duration_s:.1f}s"


@dataclasses.dataclass(frozen=True, slots=True)
class FinishSessionResult(ToolResult):
    """finish_session's acknowledgement.

    Attributes:
        summary_text: The model's summary for the operator.
        result: The structured payload, when the task named a result schema.
        stale_gate: The model's proposed verify command, recorded for the operator only.
    """

    summary_text: str
    result: dict[str, Any] | None
    stale_gate: str = ""

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        wire: dict[str, Any] = {
            "acknowledged": True,
            "summary": self.summary_text,
            "result": self.result,
        }
        if self.stale_gate:
            # Said plainly, so the model does not finish believing it swapped the gate.
            wire["stale_gate"] = (
                f"recorded for the operator: {self.stale_gate}."
                " This run's gate is unchanged and this run does not pass."
            )
        return wire


@dataclasses.dataclass(frozen=True, slots=True)
class FinishPlanningResult(ToolResult):
    """finish_planning's acknowledgement."""

    summary_text: str
    plan_bytes: int

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        return {"acknowledged": True, "summary": self.summary_text, "plan_bytes": self.plan_bytes}


@dataclasses.dataclass(frozen=True, slots=True)
class AnswersResult(ToolResult):
    """ask_user's outcome.

    Attributes:
        id: The prompt's id, the key a late answer arrives under.
        answers: Aligned to the questions by index; None while pending.
        status: `answered`, `pending` (queued, the answers arrive later) or `unanswered`.
        note: The state the call met, when it was not answered.
        answered_by: `parent` when the parent's model answered; "", and off the wire, for the
            operator's answers.
    """

    id: str
    answers: tuple[str, ...] | None
    status: operator_prompts.QuestionStatus = "answered"
    note: str = ""
    answered_by: str = ""

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        wire: dict[str, Any] = {
            "id": self.id,
            "status": self.status,
            "answers": None if self.answers is None else list(self.answers),
        }
        if self.note:
            wire["note"] = self.note
        if self.answered_by:
            wire["answered_by"] = self.answered_by
        return wire

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        if self.answers is None:
            return "queued"
        if self.status == "unanswered":
            return "unanswered"
        answered = sum(1 for a in self.answers if a.strip())
        by = f" by {self.answered_by}" if self.answered_by else ""
        return f"{answered}/{len(self.answers)} answered{by}"


@dataclasses.dataclass(frozen=True, slots=True)
class AddTaskResult(ToolResult):
    """add_task's new node."""

    id: str
    parent_id: str | None
    title: str
    status: str

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        return {
            "id": self.id,
            "parent_id": self.parent_id,
            "title": self.title,
            "status": self.status,
        }

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        return f"{self.status}: {terminal.line_preview(self.title, limit=60)}"


@dataclasses.dataclass(frozen=True, slots=True)
class UpdateTaskResult(ToolResult):
    """update_task's node after the change.

    Attributes:
        id: The task id.
        status: The status after the change.
        title: The task's title.
        depends_on: The dependencies after the change.
        note: What the graph did beyond the status: marking a task in_progress claims the focus.
    """

    id: str
    status: str
    title: str
    depends_on: tuple[str, ...] = ()
    note: str = ""

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        wire: dict[str, Any] = {
            "id": self.id,
            "status": self.status,
            "title": self.title,
            "depends_on": list(self.depends_on),
        }
        if self.note:
            wire["note"] = self.note
        return wire

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        return f"{self.status}: {terminal.line_preview(self.title, limit=60)}"


@dataclasses.dataclass(frozen=True, slots=True)
class ListTasksResult(ToolResult):
    """list_tasks's rows, each {id, parent_id, title, rationale, status, acceptance, ...}."""

    tasks: tuple[dict[str, Any], ...]
    count: int

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        return {"tasks": list(self.tasks), "count": self.count}

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        return f"{self.count} tasks"


@dataclasses.dataclass(frozen=True, slots=True)
class SkillResult(ToolResult):
    """use_skill's content: one file of one skill.

    Attributes:
        skill: The skill's name.
        file: The file's path inside the skill's folder.
        content: The file's text.
        dir: The skill's folder as the session's commands see it; empty when they cannot reach it.
        note: Why commands cannot reach the folder; empty when they can.
    """

    skill: str
    file: str
    content: str
    dir: str = ""
    note: str = ""

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        wire = {"skill": self.skill, "file": self.file}
        if self.dir:
            wire["dir"] = self.dir
        if self.note:
            wire["note"] = self.note
        return {**wire, "content": self.content}

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        return f"skill {self.skill}/{self.file} ({len(self.content)} chars)"


@dataclasses.dataclass(frozen=True, slots=True)
class RawResult(ToolResult):
    """An opaque dict and any images delivered beside it."""

    payload: dict[str, Any]
    images: tuple[kinds.MediaAttachment, ...] = ()
    image_summary: str = ""

    @property
    @override
    def attachments(self) -> tuple[kinds.MediaAttachment, ...]:
        """The accepted images in reply order."""
        return self.images

    @override
    def summary(self) -> str:
        """Return the bounded image labels, never the server's text."""
        return self.image_summary or "ok"

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        return self.payload


@dataclasses.dataclass(frozen=True, slots=True)
class StartedResult(ToolResult):
    """The `parallel` tool's result: the dispatch or its refusal.

    Attributes:
        children: The dispatched children's session ids, the handles the background tools take.
        message: What was dispatched and how to follow it, or the refusal.
    """

    children: tuple[str, ...]
    message: str

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        return {
            "dispatched": bool(self.children),
            "children": list(self.children),
            "message": self.message,
        }

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        return f"dispatched {len(self.children)}" if self.children else "nothing started"


@dataclasses.dataclass(frozen=True, slots=True)
class SteeredResult(ToolResult):
    """The `steer_child` tool's result: the child an instruction was sent to.

    Attributes:
        child: The child's session id.
        message: What the call queued or continued.
    """

    child: str
    message: str

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        return {"steered": self.child, "message": self.message}

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        return self.message


@dataclasses.dataclass(frozen=True, slots=True)
class ChildAnswerResult(ToolResult):
    """The `answer_child` tool's result: whose answer to a child's question stands.

    Attributes:
        child: The child's session id.
        question_id: The id of the pending set of questions.
        answered: Whether this call's answer was written; False when another surface's
            answer was there first.
    """

    child: str
    question_id: str
    answered: bool

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        status = "answered" if self.answered else "answered_elsewhere"
        return {"child": self.child, "question_id": self.question_id, "status": status}

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        how = "answered" if self.answered else ipc.ANSWERED_ELSEWHERE
        return f"child {self.child} {self.question_id}: {how}"


@dataclasses.dataclass(frozen=True, slots=True)
class BackgroundRosterResult(ToolResult):
    """The roster for a read without an id, or the selected row for a stop.

    Attributes:
        shells: The formatted command roster.
        output: The check-in note when a wait for the next child reaches its bound.
        running: That wait saw no child end, and one still runs.
        children: The formatted roster of the run's children; off the wire when it has none.
        earlier: The children that ended before the ones `children` lists; its last line on the
            wire counts them.
    """

    shells: tuple[str, ...]
    output: str | None = None
    running: bool = False
    children: tuple[str, ...] = ()
    earlier: int = 0

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        wire: dict[str, Any] = {"shells": list(self.shells)}
        if self.children:
            counted = [f"{self.earlier} ended earlier"] if self.earlier else []
            wire["children"] = [*self.children, *counted]
        if self.output is not None:
            wire["output"] = self.output
        return wire

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        lines = (*self.shells, *self.children)
        return lines[0] if len(lines) == 1 else f"{len(lines) + self.earlier} background"


@dataclasses.dataclass(frozen=True, slots=True)
class BackgroundReadResult(ToolResult):
    """The selected job's facts and its output or transcript tail."""

    job: background.ShellView | child_tools.ChildLine
    output: str

    @property
    def running(self) -> bool:
        """Return whether there is still work to wait for."""
        return self.job.running is True

    def to_wire(self) -> dict[str, Any]:
        """Return the job's fields beside its text."""
        return {**self.job.to_wire(), "output": self.output}

    @override
    def summary(self) -> str:
        """Return the job's roster line."""
        return self.job.line()


BackgroundResult = BackgroundRosterResult | BackgroundReadResult


@dataclasses.dataclass(frozen=True, slots=True)
class SessionsResult(ToolResult):
    """The project's session roster."""

    sessions: tuple[str, ...]
    session_count: int
    memory: tuple[str, ...] = ()
    memory_count: int = 0

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        wire = {"sessions": list(self.sessions)}
        if self.memory:
            wire["memory"] = list(self.memory)
        return wire

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        summary = grammar.plural(self.session_count, "session")
        if self.memory:
            summary += ", " + grammar.plural(self.memory_count, "memory fact")
        return summary


@dataclasses.dataclass(frozen=True, slots=True)
class SessionEntriesResult(ToolResult):
    """One page of numbered journal entries and the next matching entry, if any."""

    conversation: str
    next_start: int | None = None

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        wire: dict[str, Any] = {"conversation": self.conversation}
        if self.next_start is not None:
            wire["next_start"] = self.next_start
        return wire

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        return "1 session"


@dataclasses.dataclass(frozen=True, slots=True)
class FindingBrief:
    """One finding as `list_findings` reports it.

    Attributes:
        id: The id the operator's commands take.
        status: open or resolved.
        severity: block, warn or nit.
        location: The cited path and lines, with the side when it is the base.
        title: The finding's title.
        detail: The finding's detail.
        suggestion: The reviewer's proposed fix, when supplied.
        pre_existing: The base location and reason when the cited line bytes predate the run.
        resolution: A resolved finding's disposition and reason.
        fix_state: A requested fix's delivery state; "" when none was requested.
    """

    id: str
    status: str
    severity: str
    location: str
    title: str
    detail: str
    suggestion: str = ""
    pre_existing: str = ""
    resolution: str = ""
    fix_state: str = ""

    def to_wire(self) -> dict[str, str]:
        """Return the wire dict, the empty fields left out."""
        return {key: value for key, value in dataclasses.asdict(self).items() if value}


@dataclasses.dataclass(frozen=True, slots=True)
class FindingsResult(ToolResult):
    """list_findings: the session's findings.

    Attributes:
        findings: The findings listed, in journal order.
        note: The journal's legacy notice, when its review counts predate structured findings.
        session_id: The session the findings belong to, the id `agent6 steer` takes; "" when
            the dispatcher has no session dir.
    """

    findings: tuple[FindingBrief, ...]
    note: str = ""
    session_id: str = ""

    def to_wire(self) -> dict[str, Any]:
        """Return the wire dict."""
        wire: dict[str, Any] = {"findings": [f.to_wire() for f in self.findings]}
        if self.note:
            wire["note"] = self.note
        if self.session_id:
            wire["session_id"] = self.session_id
        return wire

    @override
    def summary(self) -> str:
        """Return the one-line summary."""
        open_count = sum(1 for f in self.findings if f.status == "open")
        resolved = len(self.findings) - open_count
        return f"{open_count} open" + (f", {resolved} resolved" if resolved else "")
