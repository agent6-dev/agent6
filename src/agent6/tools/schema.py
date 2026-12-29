# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Tool input schemas, pydantic models converted to JSON Schema for Anthropic."""

from __future__ import annotations

import dataclasses
import functools
from typing import Annotated, Any, ClassVar, Literal, TypeIs, get_args

import pydantic

from agent6 import kinds, media
from agent6.graph import models

# Caps the tool descriptions quote, so the model and the handler read one number.
IMAGE_MAX_SIDE = 8_000
_COUNTS = ("zero", "one", "two", "three", "four", "five")
LISTING_CAP = 1_000
MCP_SEARCH_MAX = 5
REGEX_QUERY_MAX = 1_000
ROSTER_MAX = 40
# In bytes of the JSON-escaped text; a test pins a full page under the smallest tool-result cap.
DOCS_PAGE_BYTES = 32_000

# Derived from the NodeStatus Literal, in its order, so the vocabulary has one owner.
_STATUS_PATTERN = f"^({'|'.join(get_args(models.NodeStatus))})$"

# A task id as the graph assigns it, bounded, not fixed-width: the count outgrows the padding.
TaskId = Annotated[str, pydantic.StringConstraints(min_length=1, max_length=26)]


def _is_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


class _ToolInput(pydantic.BaseModel):
    """The base of every tool's arguments: no unknown fields, frozen, named for the tool list."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    TOOL_NAME: ClassVar[str] = ""
    TOOL_DESCRIPTION: ClassVar[str] = ""


class ReadFileInput(_ToolInput):
    """The `read_file` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "read_file"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Read UTF-8 text, a static PNG/JPEG/GIF/WebP image"  # noqa: S608  # prose, not a query
        " or a PDF attachment, or list a folder's entries, one level deep."
        " Use a workspace-relative path or an absolute path inside the workspace or a granted"
        " directory."
        " For text, `start_line` is 1-based and `limit` caps the number of lines returned."
        " For workspace and granted text files, `read_file` selects lines from the first"
        " {file_chars:,} characters. `truncated: true` marks a longer file or folder."
        f" For a folder, `start_line` and `limit` select entries from the first {LISTING_CAP:,},"
        " and `hidden` counts the entries the workspace boundary withholds."
        " For saved output, use the absolute path from a cut result or compaction marker."
        " The path ends in `{folder}/<64 lowercase hex digits>.txt`. You can page through all saved"
        " text, up to {page_bytes:,} bytes of JSON-escaped text per call. `read_file` splits each"
        " saved output line every {line_chars:,} characters, counting the line ending."
        " Each piece counts as one line."
        " Media ignores `limit` and refuses a `start_line` other than 1."
        f" Each image is limited to {media.IMAGE_MAX_BYTES >> 20} MiB"
        f" and {IMAGE_MAX_SIDE:,} pixels per side."
        f" Each turn and each request can hold up to {_COUNTS[media.IMAGE_MAX_COUNT]} images"
        f" ({media.IMAGE_TOTAL_BYTES >> 20} MiB total) and {_COUNTS[media.DOCUMENT_MAX_COUNT]} PDF"
        f" ({media.DOCUMENT_MAX_BYTES >> 20} MiB)."
    )

    path: str = pydantic.Field(min_length=1)
    start_line: int = pydantic.Field(default=1, ge=1)
    limit: int | None = pydantic.Field(default=None, gt=0)


class Agent6DocsInput(_ToolInput):
    """The `agent6_docs` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "agent6_docs"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "agent6's own documentation (README, USAGE, CONFIG, SECURITY,"
        " STATE-MACHINES, ARCHITECTURE and the rest): an empty `name` lists the"
        " docs; a name reads that one's markdown, whole lines up to"
        f" {DOCS_PAGE_BYTES:,} bytes per call. `start_line` is 1-based and `limit`"
        " caps the lines, as in read_file. The result gives `start_line`,"
        " `lines_returned` and `lines_total`; while lines remain, `read_on` holds the"
        " arguments of the call that reads on."
    )

    name: str = pydantic.Field(default="")
    start_line: int = pydantic.Field(default=1, ge=1)
    limit: int | None = pydantic.Field(default=None, gt=0)


class ApplyEditInput(_ToolInput):
    """The `apply_edit` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "apply_edit"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Edit one file. One edit: old_string and new_string (kind optional) at the"
        " top level. Several: `edits`, an array of {old_string, new_string, kind?},"
        " applied in order, all or none. Each old_string occurs exactly once in the"
        ' file, byte for byte. kind="create" makes a new file and kind="overwrite"'
        " writes the whole file, existing or not: for both, empty old_string, the"
        " full content in new_string, the only edit. An omitted kind follows the"
        ' pair: an empty old_string means "create", any other means "replace".'
        " A miss that matches exactly one region up to a uniform indent shift"
        " is healed and reported as `replace~indent`. A file whose lines end"
        " in CRLF is written back with CRLF, whatever the edit's content carries."
        " preview=true returns the would-be diff without touching disk."
    )

    path: str = pydantic.Field(min_length=1)
    # One edit at the top level (the Claude Code Edit shape); several ride `edits`.
    old_string: str = ""
    new_string: str = ""
    kind: str = pydantic.Field(default="", pattern="^(|replace|create|overwrite)$")
    edits: tuple[EditPair, ...] = ()
    preview: bool = False

    @pydantic.model_validator(mode="before")
    @classmethod
    def _one_edit_at_the_top(cls, data: object) -> object:
        """Fold a flat pair into `edits` as its one edit.

        Args:
            data: The tool call's arguments, before validation.

        Returns:
            The data with the pair folded, or as given.

        Raises:
            ValueError: Both forms were given at once; one would silently win.
        """
        if not _is_dict(data):
            return data
        flat = {k: data[k] for k in ("old_string", "new_string", "kind") if k in data}
        if not flat:
            return data
        if data.get("edits"):
            raise ValueError(
                "give old_string and new_string for one edit, or `edits` for several, not both"
            )
        return {**{k: v for k, v in data.items() if k not in flat}, "edits": [flat]}

    @pydantic.model_validator(mode="after")
    def _check_whole_file_edit_is_sole(self) -> ApplyEditInput:
        """Require at least one edit, and a whole-file edit to be the only one.

        Returns:
            The input unchanged.

        Raises:
            ValueError: No edits, or a `create` or `overwrite` beside other edits, which the
                handler's exists guard covers for the first edit only.
        """
        if not self.edits:
            raise ValueError(
                "give old_string and new_string for one edit, or `edits`, an array of"
                " {old_string, new_string, kind?}, for several"
            )
        whole = [e.kind for e in self.edits if e.kind in WHOLE_FILE_KINDS]
        if len(self.edits) > 1 and whole:
            raise ValueError(
                f"kind={whole[0]!r} must be the only edit (it writes the entire file);"
                " do not combine it with other edits. An edit with an empty old_string"
                " resolves to 'create'; to add at the end of a file instead, use its"
                " last line as old_string"
            )
        return self


class ApplyPatchInput(_ToolInput):
    """The `apply_patch` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "apply_patch"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Patch files. Accepts a standard unified diff (`--- a/PATH`,"
        " `+++ b/PATH`, @@ hunks; `--- /dev/null` creates; `+++ /dev/null`"
        " deletes, the hunks must remove the whole file) or OpenAI's"
        " *** Begin/Add/Update/Delete File/End Patch format. Multi-file"
        " patches are staged all-or-nothing (unified needs `diff --git`"
        " separators between files); a write that fails part way names the"
        " files already changed. Context lines match exactly or heal through a strict"
        " ladder (trailing whitespace, uniform indent, moved block, each unique in"
        " the file; the result names each heal). A file whose lines end in CRLF is written"
        " back with CRLF. `path` optional (taken from headers; single-file only)."
        " preview=true echoes the diffs without writing."
    )

    path: str = ""
    patch: str = pydantic.Field(min_length=1)
    preview: bool = False


# The kinds that write the whole file from `new_string`: `create` refuses an existing file.
WHOLE_FILE_KINDS = frozenset({"create", "overwrite"})


class EditPair(pydantic.BaseModel):
    """One edit of an apply_edit call.

    Attributes:
        kind: "replace", "create" or "overwrite"; an omitted kind resolves from the pair itself,
            to `create` (never `overwrite`) for an empty old_string, so a model that thinks a
            file is new still cannot clobber one that exists.
        old_string: The text to replace, exactly once in the file; empty for a whole-file kind.
        new_string: The replacement, or the whole file.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    kind: str = pydantic.Field(default="", pattern="^(|replace|create|overwrite)$")
    old_string: str = ""
    new_string: str

    @pydantic.model_validator(mode="before")
    @classmethod
    def _resolve_kind(cls, data: object) -> object:
        """Fill an omitted `kind` from the pair's shape.

        Args:
            data: One edit as the call gave it.

        Returns:
            The data with `kind` set.
        """
        if _is_dict(data) and not data.get("kind"):
            data = {**data, "kind": "replace" if data.get("old_string") else "create"}
        return data

    @pydantic.model_validator(mode="after")
    def _check_shape(self) -> EditPair:
        """Refuse a replace with an empty old_string, or a whole-file kind with one.

        Returns:
            The pair unchanged.

        Raises:
            ValueError: The pair's fields disagree with its kind.
        """
        # An empty old_string would match anywhere.
        if self.kind == "replace" and self.old_string == "":
            raise ValueError(
                "old_string must be non-empty for kind='replace'. For a file that does not"
                " exist yet use kind='create'; to rewrite one whole, kind='overwrite'; to"
                " add at the end of one, use its last line as old_string"
            )
        # A whole-file kind ignores old_string; a non-empty one is context in the wrong field.
        if self.kind in WHOLE_FILE_KINDS and self.old_string != "":
            raise ValueError(
                f"old_string must be empty for kind={self.kind!r}, which writes the whole"
                " file from new_string (kind='create' for a new file, 'overwrite' for an"
                " existing one)"
            )
        return self


class RunVerifyInput(_ToolInput):
    """The `run_verify_command` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "run_verify_command"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Run this run's verify command in the sandbox: the operator's, or one"
        " inferred from the repo. No arguments; the result names the argv that ran."
    )


class RunCommandInput(_ToolInput):
    """The `run_command` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "run_command"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Run a command in the sandbox. argv is an array of strings, no shell."
        " Requires the run_commands capability; 'ask' prompts the operator."
        " A command still running at the"
        " check-in is handed back with returncode null, still_running true,"
        " and a background_id,"
        " and keeps running: poll with read_background, stop with"
        " stop_background, or continue working; output printed so far comes"
        " with the hand-back. background=true returns the handle at once."
        " Commands in one run share a network, so a server started here answers"
        " later commands. All background commands die when the run ends."
    )

    argv: tuple[str, ...] = pydantic.Field(min_length=1)
    background: bool = False


class FetchInput(_ToolInput):
    """The `fetch` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "fetch"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Fetch an https URL (GET; other schemes are refused). Returns status,"
        " content type, and body text; a response over 1 MiB is refused,"
        " and a redirect is returned, not followed."
    )

    url: str = pydantic.Field(min_length=1)


class ReadSessionInput(_ToolInput):
    """The `read_session` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "read_session"
    ENTRIES_DESCRIPTION: ClassVar[str] = (
        "Read numbered journal entries by session id, oldest first. `start` is the first"
        " eligible entry number; `limit` caps matches. `kinds` selects speakers or tools;"
        " `query` matches an entry that holds every one of its words, in any order, ignoring case."
        " With `regex`, `query` is one ripgrep regular expression, matched case-sensitively"
        " within a line."
        " Tool entries show recorded"
        " arguments and result summaries, up to 200 characters per value. `max_chars` bounds"
        " the page; `next_start` names the next match."
    )
    TOOL_DESCRIPTION: ClassVar[str] = ENTRIES_DESCRIPTION + (
        f" Without an id, list the {ROSTER_MAX} newest sessions. With `query` the list holds the"
        " sessions that match, each with its first three matching entries by number, then the"
        " memory facts that match, each with the session that wrote it last."
    )
    FAMILY_DESCRIPTION: ClassVar[str] = ENTRIES_DESCRIPTION + (
        " Without an id, list this session and its children. Other sessions and memory"
        ' facts are not readable in this run (`harness.memory = "off"`).'
    )

    id: str = ""
    query: str = ""
    regex: bool = False
    kinds: tuple[Literal["operator", "model", "tool"], ...] = ()
    start: int = pydantic.Field(default=1, ge=1)
    limit: int = pydantic.Field(default=100, ge=1, le=1000)
    max_chars: int = pydantic.Field(default=20_000, ge=500, le=200_000)

    @pydantic.model_validator(mode="after")
    def _check_regex_query(self) -> ReadSessionInput:
        """Refuse a `regex` query that ripgrep cannot read as one pattern.

        Returns:
            The input unchanged.

        Raises:
            ValueError: The query is empty, longer than `REGEX_QUERY_MAX`, holds a line break,
                or does not encode as UTF-8.
        """
        if self.regex:
            try:
                self.query.encode()
                one_line = not {"\n", "\r"} & set(self.query)
            except UnicodeEncodeError:  # a lone surrogate
                one_line = False
            if not (one_line and 1 <= len(self.query) <= REGEX_QUERY_MAX):
                raise ValueError(
                    f"with regex, query is one line of 1 to {REGEX_QUERY_MAX} characters"
                )
        return self


class ParallelInput(_ToolInput):
    """The `parallel` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "parallel"
    # The toolset adds the run's resolved roles, providers and limits.
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Start one task in a child session (a subagent) on a fresh clone of the committed"
        " tree. Return each accepted id and state at once. Call once per task. `spec` is"
        " empty for one child; a count above one, or a comma-separated list of selectors,"
        " requests that many attempts, ranked after all end. Limit: 1024 children per call."
        " A `queued` child waits for a place. `stop_background` cancels that start."
        ' With `git.control = "agent6"` the first merges onto this run at a turn boundary;'
        ' with `git.control = "model"` the result names the ref that holds each child\'s commits.'
        " `[EFFORT:]SELECTOR`: a role supplies its model, effort, temperature and settings;"
        " `provider/model` uses the worker's. The prefix replaces only"
        " that attempt's effort: auto (backend choice), off, low, medium, high, xhigh, max."
        " A notice arrives when a child ends,"
        " with its summary, and when its dispatch completes. `read_background` reads a child"
        " or waits for the next to end; `steer_child` sends an instruction to a running"
        " child or continues an unmerged child; `stop_background` stops one. `finish_session`"
        " is refused while a child is queued, runs or awaits a dispatch result."
        " Give `task` text or a ready `task_id` from `list_tasks`, not both."
    )

    task: str = pydantic.Field(default="", max_length=20_000)
    task_id: str = pydantic.Field(default="", max_length=26)
    spec: str = pydantic.Field(default="", max_length=200)

    @pydantic.model_validator(mode="after")
    def _one_task(self) -> ParallelInput:
        if bool(self.task) == bool(self.task_id) or not (self.task or self.task_id).strip():
            raise ValueError("give task text or task_id, not both")
        return self


class MergeChildInput(_ToolInput):
    """The `merge_child` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "merge_child"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Merge a stopped child's commits or a continued child's retained commits into this run"
        " at the next turn boundary. The id is the child's session id. A conflict merges nothing"
        " and names the files and the ref holding the work. Available only when agent6 manages git."
    )

    id: str = pydantic.Field(min_length=1)


class SteerChildInput(_ToolInput):
    """The `steer_child` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "steer_child"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Send an instruction to a running child or continue an unmerged child by id. A stopped"
        " child uses its kept clone. A failed or finished child uses a fresh clone restored"
        " from its saved work. The same conversation continues under this run's budget and"
        " approvals. With model-owned git the parent decides whether the work was merged."
    )

    id: str = pydantic.Field(min_length=1)
    text: str = pydantic.Field(min_length=1, max_length=20_000)

    @pydantic.field_validator("text")
    @classmethod
    def _nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text is blank")
        return value


class AnswerChildInput(_ToolInput):
    """The `answer_child` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "answer_child"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Answer a question a child asked with `ask_user`: one answer per question, in order."
        " The child reads the answer as its parent's. The operator can answer too; the first"
        " answer stands. A `read_background` wait also ends when a child asks a question."
        " Returns {child, question_id, status: answered | answered_elsewhere}."
    )

    id: str = pydantic.Field(min_length=1)
    question_id: str = pydantic.Field(min_length=1)
    answers: tuple[
        Annotated[str, pydantic.StringConstraints(min_length=1, max_length=20_000)], ...
    ] = pydantic.Field(min_length=1, max_length=8)

    @pydantic.field_validator("answers")
    @classmethod
    def _nonblank(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not answer.strip() for answer in value):
            raise ValueError("answer is blank")
        return value


class ListFindingsInput(_ToolInput):
    """The `list_findings` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "list_findings"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "List this session's review findings: id, status, severity,"
        " location, title, detail, optional suggestion, and a pre-existing tag when the cited lines"
        " exist at the reviewed base; `all` adds resolved findings with their"
        " disposition, and `session_id` names this session. Read-only: the operator"
        " resolves or reopens a finding with `agent6 sessions resolve` or"
        " `agent6 sessions reopen`, and asks for a fix with `agent6 steer"
        " ID --finding FINDING_ID`."
    )

    all: bool = False


class ReadBackgroundInput(_ToolInput):
    """The `read_background` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "read_background"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "A command `id` returns `background_id`, `command` (preview), `state`, `returncode`,"
        " `duration_s`, `still_running` and the `output` tail. Unknown exit code, duration or"
        " liveness is null. `detail` explains errors. No `id`: one line per command in `shells`."
        " `tail_lines` bounds the"
        " tail. With an `id`, `wait_s` waits for exit"
        " (0 = look now; omitted = the run's configured check-in interval)."
        " Waits are bounded by that interval when it is above 0."
    )

    CHILDREN_NOTE: ClassVar[str] = (
        " A child id returns `id`, `attempt`, `state`, `task` (preview), `running`, `mergeable`,"
        " `commits` (null if unknown) and the transcript tail in `output`. With no `id`,"
        " `children` lists one line per child that has not ended and per child of the ten that"
        " ended last, then `N ended earlier` when more ended. A positive `wait_s` waits for the"
        " next child to end."
    )

    id: str = ""
    tail_lines: int = pydantic.Field(default=200, ge=1, le=2000)
    # None: the configured check-in ([harness].command_checkin_s), resolved by the dispatcher.
    wait_s: float | None = pydantic.Field(default=None, ge=0.0)


class StopBackgroundInput(_ToolInput):
    """The `stop_background` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "stop_background"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Stop one command by `background_id`. Returns its status line in `shells`,"
        " with the exit code if known."
    )
    CHILDREN_NOTE: ClassVar[str] = (
        " A child id requests an immediate stop and returns its status line in `children`"
        " with `shells` empty. Its commits stay on its branch."
    )

    id: str


class RunMetricInput(_ToolInput):
    """The `run_metric_command` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "run_metric_command"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Run the configured metric command. The result includes `score`: the parsed number or null."
    )


class FinishSessionInput(_ToolInput):
    """The `finish_session` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "finish_session"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Request the end of the run. summary tells the operator what was done and what remains."
        " Later tool calls in the same response are not executed."
    )

    summary: str = pydantic.Field(min_length=1)
    result: dict[str, Any] | None = pydantic.Field(
        default=None,
        description=(
            "Optional JSON object. When the task names a result schema,"
            " return the matching object here; validated at the trust"
            " boundary."
        ),
    )
    stale_gate: str = pydantic.Field(
        default="",
        description=(
            "A proposed replacement for a verify command that no longer matches the task because"
            " it cannot run or tests behaviour this run deliberately changed. The proposal neither"
            " changes the gate nor passes the run."
        ),
    )


class FinishPlanningInput(_ToolInput):
    """The `finish_planning` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "finish_planning"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "End the planning pass. `plan_markdown` is the plan document, in the"
        " skeleton the system prompt gives, written to the session directory as"
        " plan.md for `agent6 run --from ID`; `summary` is a paragraph"
        " for the operator. Tool calls after it are not executed."
    )

    # Per-field descriptions: models put the whole plan into `summary` and leave plan.md a stub.
    summary: str = pydantic.Field(
        min_length=1,
        description=(
            "A one-paragraph description of the plan, surfaced to the operator at "
            "exit. This is NOT the plan itself -- the full plan goes in plan_markdown."
        ),
    )
    plan_markdown: str = pydantic.Field(
        min_length=1,
        description=(
            "The FULL plan document in markdown, written to plan.md, where agent6 fills "
            "`## Original task` with the operator's words, and given to `agent6 run --from` "
            "as its task. This is the deliverable: put the entire "
            "plan here (title, task, context, ordered task list with acceptance "
            "criteria, open questions, verification) -- not a short blurb, and not "
            "in summary."
        ),
    )


class DagAddTaskInput(_ToolInput):
    """The `add_task` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "add_task"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Add a subtask to the persistent task graph."
        " parent_id attaches under an existing task (default the root). title"
        " names the task; acceptance states when it is done. after"
        " inserts directly after that sibling. relevant_paths is an array of the"
        " repo paths the task touches; depends_on an array of task ids"
        " that must be settled first (passed, skipped or obsolete). Returns the new task's id."
    )

    title: str = pydantic.Field(min_length=1)
    # None means under the run root; the length bound rejects "".
    parent_id: str | None = pydantic.Field(default=None, min_length=1, max_length=26)
    # A sibling under the same parent; the task lands right after it.
    after: str | None = pydantic.Field(default=None, min_length=1, max_length=26)
    rationale: str = ""
    acceptance: str = ""
    relevant_paths: tuple[str, ...] = ()
    depends_on: tuple[TaskId, ...] = ()


class DagUpdateTaskInput(_ToolInput):
    """The `update_task` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "update_task"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Update a task's status or dependencies. The harness sets in_progress"
        " on the focus task. passed records completion. depends_on lists task"
        " ids that must be settled first. A note accompanies a status change."
        " Omitted fields stay unchanged. A passed task takes only obsolete."
        " A skipped or obsolete task stays retired. A returned child's task"
        " can await the parent's mark."
    )

    id: str = pydantic.Field(min_length=1, max_length=26)
    status: str | None = pydantic.Field(default=None, pattern=_STATUS_PATTERN)
    note: str = ""
    depends_on: tuple[TaskId, ...] = ()


class DagListTasksInput(_ToolInput):
    """The `list_tasks` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "list_tasks"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "List the task graph: ids, titles, statuses, parents, acceptance and"
        " dependencies. `status` keeps only the tasks in that status."
    )

    # The same status enum update_task uses, so a typo is a schema rejection, not an empty result.
    status: str | None = pydantic.Field(default=None, pattern=_STATUS_PATTERN)


class UseSkillInput(_ToolInput):
    """The `use_skill` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "use_skill"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Load an installed skill's full instructions by name (from the <skills>"
        " index). `file` reads one of that skill's own supplementary files"
        " instead, by its path inside the skill's directory; a name that starts"
        " with a dot is not served. `dir` in the result is that directory as"
        " commands see it: a relative path in the skill starts there. Without"
        " `dir`, `note` says why commands cannot reach it."
    )

    name: str = pydantic.Field(min_length=1, max_length=100)
    file: str | None = pydantic.Field(default=None, min_length=1, max_length=300)


QUESTION_MAX_CHARS = 2_000


class UserQuestion(pydantic.BaseModel):
    """One question of an ask_user call.

    Attributes:
        question: A sentence, capped: it reaches the journal, an ACP permission title, the TUI
            and the web composer verbatim.
        options: Up to ten labels for a choice.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    question: str = pydantic.Field(min_length=1, max_length=QUESTION_MAX_CHARS)
    options: tuple[Annotated[str, pydantic.StringConstraints(max_length=200)], ...] = (
        pydantic.Field(default=(), max_length=10)
    )


class AskUserInput(_ToolInput):
    """The `ask_user` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "ask_user"
    TOOL_DESCRIPTION: ClassVar[str] = (
        "Ask the operator."
        " `questions` is an array of {question, options?}; options are the"
        " labels of a choice (the CLI, TUI and web also take typed text; an"
        " editor over ACP answers only with an option). `wait` true: the call"
        " returns when the operator answers; with no front-end or terminal"
        " attached the run waits for a front-end, or returns unanswered at once"
        " under away mode deny."
        " `wait` false: the questions are queued and the call returns at once;"
        " the answers arrive as a message at a later turn, or on resume."
        " Returns {id, status: answered | pending | unanswered, answers, note?},"
        " answers aligned to the questions."
    )
    # Added for a child whose launch file says its parent's model holds `answer_child`.
    PARENT_NOTE: ClassVar[str] = (
        " The run that started this session may answer; the result then holds"
        ' `answered_by: "parent"`.'
    )

    questions: tuple[UserQuestion, ...] = pydantic.Field(min_length=1, max_length=8)
    wait: bool = pydantic.Field(
        default=True,
        description="True: the call waits for the answers. False: the questions are queued.",
    )

    @pydantic.model_validator(mode="before")
    @classmethod
    def _accept_flat_single_question(cls, data: object) -> object:
        """Fold a lone question sent flat (question=..., options=...) into `questions`.

        Args:
            data: The tool call's arguments, before validation.

        Returns:
            The data with the question folded, or as given.
        """
        if _is_dict(data) and "questions" not in data and "question" in data:
            q: dict[str, object] = {"question": data.get("question")}
            if "options" in data:
                q["options"] = data.get("options")
            rest = {k: v for k, v in data.items() if k not in ("question", "options")}
            rest["questions"] = [q]
            return rest
        return data


class MCPSearchInput(_ToolInput):
    """The `mcp_tool_search` tool's arguments."""

    TOOL_NAME: ClassVar[str] = "mcp_tool_search"
    TOOL_DESCRIPTION: ClassVar[str] = (
        f"Load up to {_COUNTS[MCP_SEARCH_MAX]} MCP tool definitions; "
        "each is offered from the next request on. "
        "A query that is one tool's exact name loads that tool first. "
        "A tool matches when its name and description together hold every query word, "
        "in any order, ignoring case. "
        "Other tools already loaded are skipped, so the same query loads the next matches. "
        "Returns {loaded, more}: the names loaded and whether more match. "
        "Tools by server:"
    )

    query: str


ApplyEditInput.model_rebuild()

ALL_TOOLS: tuple[type[_ToolInput], ...] = (
    ReadFileInput,
    ApplyEditInput,
    ApplyPatchInput,
    RunVerifyInput,
    RunCommandInput,
    ReadSessionInput,
    FetchInput,
    ReadBackgroundInput,
    StopBackgroundInput,
)

# The run loop's control tools, out of ALL_TOOLS so the bare dispatcher does not advertise them.
LOOP_EXTRA_TOOLS: tuple[type[_ToolInput], ...] = (
    RunMetricInput,
    FinishSessionInput,
    AskUserInput,
    ListFindingsInput,
    # Offered only under `[harness.parallel].tool` in a run whose loop holds children.
    ParallelInput,
    SteerChildInput,
    MergeChildInput,
    # Offered with them, only under `[harness.parallel].parent_answers`.
    AnswerChildInput,
    DagAddTaskInput,
    DagUpdateTaskInput,
    DagListTasksInput,
    # Hidden by the dispatcher when no skill is installed or [skills].enabled is off.
    UseSkillInput,
    # Offered only while more than `mcp.tool_search_threshold` MCP tools are admitted.
    MCPSearchInput,
)

# Plan mode: `finish_planning` in place of `finish_session`, and no metric tool.
PLAN_EXTRA_TOOLS: tuple[type[_ToolInput], ...] = (
    DagAddTaskInput,
    DagUpdateTaskInput,
    DagListTasksInput,
    FinishPlanningInput,
    MCPSearchInput,
)

# Ask mode: no control tools (the answer is the final message), plus agent6's own docs.
ASK_EXTRA_TOOLS: tuple[type[_ToolInput], ...] = (Agent6DocsInput, MCPSearchInput)

# A machine `agent` state: file reads plus `finish_session`, whose `result` carries the output.
MACHINE_EXTRA_TOOLS: tuple[type[_ToolInput], ...] = (FinishSessionInput,)

# A reviewer answers with its verdict: no control tool, and a skill it may read.
REVIEWER_EXTRA_TOOLS: tuple[type[_ToolInput], ...] = (UseSkillInput,)


@dataclasses.dataclass(frozen=True, slots=True)
class ModeTools:
    """One mode's LLM tool surface.

    The dispatcher exposes exactly `base + extras` and refuses names outside `permitted` as its
    backstop, so exposure and enforcement cannot drift apart.

    Attributes:
        base: ALL_TOOLS minus the mode's blocked tools.
        extras: The mode's control tools.
        names: The names of `base` and `extras`.
        permitted: `names` plus agent6_docs, exposed only in ask but safe to execute anywhere.
    """

    base: tuple[type[_ToolInput], ...]
    extras: tuple[type[_ToolInput], ...]
    names: frozenset[str]
    permitted: frozenset[str]


# The one thing a `SessionKind` cannot carry: tool classes this module defines.
_EXTRA_TOOLS: dict[str, tuple[type[_ToolInput], ...]] = {
    "plan": PLAN_EXTRA_TOOLS,
    "ask": ASK_EXTRA_TOOLS,
    "machine": MACHINE_EXTRA_TOOLS,
    "read_only": MACHINE_EXTRA_TOOLS,
    "reviewer": REVIEWER_EXTRA_TOOLS,
}


@functools.cache
def mode_tools(mode: str) -> ModeTools:
    """Return the tool surface of a mode, derived from its `SessionKind`."""
    kind = kinds.session_kind(mode)
    extras = _EXTRA_TOOLS.get(mode, LOOP_EXTRA_TOOLS)
    blocked: set[str] = set()
    if not kind.edits:
        blocked = {ApplyEditInput.TOOL_NAME, ApplyPatchInput.TOOL_NAME}
    if not kind.runs_commands:
        # A machine state answers about its input: neither this project's history nor the network.
        blocked |= {
            RunVerifyInput.TOOL_NAME,
            RunCommandInput.TOOL_NAME,
            ReadSessionInput.TOOL_NAME,
            FetchInput.TOOL_NAME,
            ReadBackgroundInput.TOOL_NAME,
            StopBackgroundInput.TOOL_NAME,
        }
    base = tuple(cls for cls in ALL_TOOLS if cls.TOOL_NAME not in blocked)
    names = frozenset(cls.TOOL_NAME for cls in (*base, *extras))
    return ModeTools(
        base=base,
        extras=extras,
        names=names,
        permitted=names | {Agent6DocsInput.TOOL_NAME},
    )


def _strip_titles(node: object, *, keys_are_names: bool = False) -> None:
    """Drop pydantic's auto "title" keys, about 1.6k characters across the surface.

    Only schema-level titles go: inside a `properties` or `$defs` map the keys are field names,
    so add_task's `title` field stays.

    Args:
        node: The schema node to edit in place.
        keys_are_names: Whether the node's keys are field names rather than schema keys.
    """
    if _is_dict(node):
        if not keys_are_names and isinstance(node.get("title"), str):
            del node["title"]
        for k, v in node.items():
            _strip_titles(v, keys_are_names=k in ("properties", "$defs"))
    elif isinstance(node, list):
        items: list[object] = node
        for item in items:
            _strip_titles(item)


def wire_schema(cls: type[_ToolInput]) -> dict[str, Any]:
    """Return the JSON schema of a tool as the model receives it.

    The one builder behind the loop's tool list and the descriptor dump, so what tests pin is
    what the model gets.

    Args:
        cls: The tool's input model.

    Returns:
        Pydantic's schema without its titles or class docstrings, with "type" present.
    """
    schema = cls.model_json_schema()
    _strip_titles(schema)
    schema.pop("description", None)
    for model in schema.get("$defs", {}).values():
        model.pop("description", None)
    schema.setdefault("type", "object")
    return schema
