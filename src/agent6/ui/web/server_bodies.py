# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Validate web POST bodies and set the byte limit for each route."""

from __future__ import annotations

from typing import Annotated, Any, Literal

import pydantic

from agent6 import kinds
from agent6.config import validation, write_entries
from agent6.ui import operator_images
from agent6.ui.web import files_edit

# The typed bodies are a few strings; an uncapped Content-Length would buffer arbitrary bytes.
MAX_BODY_BYTES = 1 << 20
# A message's images: 4 MiB of them as base64, beside the megabyte of text.
MAX_IMAGE_BODY_BYTES = MAX_BODY_BYTES + operator_images.ENCODED_TOTAL_MAX
# The verbs under `/api/session/<id>/` whose body may carry images.
IMAGE_VERBS = ("resume", "steer")


def config_invalid(action: str, exc: validation.ConfigError) -> str:
    """Return the config page's refusal for a config that does not load, in the TUI's words."""
    return (
        f"Config is invalid, so it can't be {action}. Run `agent6 config fix` in a terminal"
        f" to drop invalid entries, then try again.\n{exc}"
    )


def body_limit(path: str) -> int:
    """Return the most bytes a POST to the path may carry."""
    if path == "/api/files/text":
        return files_edit.MAX_BODY_BYTES
    parts = path.strip("/").split("/")
    session_verb = parts[3] if parts[:2] == ["api", "session"] and len(parts) == 4 else ""
    carries_images = path == "/api/session/new" or session_verb in IMAGE_VERBS
    return MAX_IMAGE_BODY_BYTES if carries_images else MAX_BODY_BYTES


class Body(pydantic.BaseModel):
    """A typed POST body; an extra key is refused so a misspelled field fails loudly."""

    model_config = pydantic.ConfigDict(extra="forbid")


class ImageBody(Body):
    """One image sent with a message, inline.

    Attributes:
        media_type: The image's type as the browser read it.
        data: The image's bytes in base64.
    """

    media_type: str
    data: str


def encoded(images: list[ImageBody]) -> list[operator_images.EncodedImage]:
    """Return a body's images as the intake takes them."""
    return [(image.media_type, image.data) for image in images]


class NewWorkBody(Body):
    """The `/api/session/new` body: a session of `mode` on `task`, under a preset and a model.

    Attributes:
        mode: The session mode to start.
        task: The operator's task text; empty only with `seed_from` or `images`.
        preset: The preset override, empty for configured selection.
        model: The role or provider/model override, empty for configured selection.
        effort: The reasoning effort override, empty for the one of the picked or configured model.
        worktree: Work in a new git worktree (`run --worktree`); run mode only.
        seed_from: The session whose context seeds the run (`run --from`); a plan becomes
            the task when `task` is empty.
        max_usd: The metered spend ceiling (`--max-usd`), or null for the config's.
        images: The images sent with the task; a run's or a plan's task carries them.
    """

    mode: str
    task: str
    preset: str = ""
    model: str = ""
    effort: kinds.EffortSetting | Literal[""] = ""
    worktree: bool = False
    seed_from: str = ""
    max_usd: float | None = None
    images: list[ImageBody] = []


class ParallelPreviewBody(Body):
    """A composer draft to parse without dispatching its tasks.

    Attributes:
        text: The unsent text.
        preset: The selected preset override.
        session_id: The run to steer or resume. An empty id starts new work.
    """

    text: str
    preset: str = ""
    session_id: str = ""


class PickBody(Body):
    """A `/model`, `/effort` or `/preset` line, typed where a message starts an execution.

    Attributes:
        text: The line.
        mode: The mode of new work; a resume keeps the recorded one.
        preset: The value of the preset picker beside the composer.
        model: The value of the model picker.
        effort: The value of the effort picker.
        session_id: The run to resume. An empty id starts new work.
    """

    text: str
    mode: kinds.ResumableMode = "run"
    preset: str = ""
    model: str = ""
    effort: kinds.EffortSetting | Literal[""] = ""
    session_id: str = ""


class SteerBody(Body):
    """A steer body.

    Attributes:
        text: The instruction.
        state: For a machine, the state dir the prompt was rendered from; "" is the newest.
        images: The images sent with the instruction; a session's ordinary steer carries them.
    """

    text: str = ""
    state: str = ""
    images: list[ImageBody] = []


class ApproveBody(Body):
    """An approval answer.

    Attributes:
        id: The prompt's id.
        answer: The operator's literal choice.
            The asking side decides what a session answer grants.
        state: For a machine, the state dir the prompt was rendered from; "" is the newest.
    """

    id: str
    answer: Literal["yes", "no", "session", "session-deny", "deny-unlisted"]
    state: str = ""


class AnswerBody(Body):
    """An `ask_user` answer: one entry per question, by index.

    Attributes:
        id: The question prompt identifier.
        answers: One answer per question in prompt order.
        state: The machine execution directory, empty to select the newest.
        images: Refused when present: an answer is text.
    """

    id: str
    answers: list[str]
    state: str = ""
    images: list[ImageBody] = []


class DraftBody(Body):
    """An `ask_user` draft: the operator's unsent answers, one entry per question, by index.

    Attributes:
        id: The question prompt identifier.
        draft: One entry per question in prompt order, "" for one not drafted.
        state: The machine execution directory, empty to select the newest.
    """

    id: str
    draft: list[str]
    state: str = ""


class MergeBody(Body):
    """A merge body; an empty method takes the config's.

    Attributes:
        method: The merge method override, empty to use config.
        titles: The title of each commit the merge writes, in the preview's order; "" keeps a
            commit's own title, and an empty list keeps them all.
    """

    method: str = ""
    titles: list[Annotated[str, pydantic.StringConstraints(pattern=r"^[^\r\n]*$")]] = []


class PruneBody(Body):
    """A prune body; `delete_squashed` is the CLI's own opt-in flag.

    Attributes:
        delete_squashed: Whether to delete branches confirmed squash-merged by their manifests.
    """

    delete_squashed: bool = False


class StopBody(Body):
    """A stop body; `after_turn` lets the current turn's results and auto-commit land.

    Attributes:
        after_turn: Whether to let the current turn finish before stopping.
    """

    after_turn: pydantic.StrictBool = False


class StopChildBody(Body):
    """A stop of one child, posted to the session that dispatched it.

    Attributes:
        child: The child's session id.
    """

    child: str


class ResumeBody(Body):
    """A resume body; each empty field means as the run recorded.

    Attributes:
        text: The continuation instruction, empty to continue without new work.
        preset: The preset override, empty to use the recorded selection.
        model: The role or provider/model override, empty to use the recorded selection.
        effort: The reasoning effort override, empty for the recorded or the picked model's one.
        merge: The branch to merge into the run's work before its first turn, empty for none.
        images: The images sent with the instruction.
    """

    text: str = ""
    preset: str = ""
    model: str = ""
    effort: kinds.EffortSetting | Literal[""] = ""
    merge: str = ""
    images: list[ImageBody] = []


class MachineCreateBody(Body):
    """A `machine create` body.

    Attributes:
        task: The machine-authoring task.
    """

    task: str


class MachineRunBody(Body):
    """A `machine run` body naming a listed machine file.

    Attributes:
        file: The path of a listed machine definition.
        restart: Archive the stopped instance before the run.
    """

    file: str
    restart: pydantic.StrictBool = False


class MachinePokeBody(Body):
    """A poke body; a JSON `data` payload wins over a `message` string.

    Attributes:
        message: The text message, used when data is null.
        data: The JSON message payload, or null to use message.
    """

    message: str = ""
    data: Any = None


class EntryBody(Body):
    """The add-entry form's table, name and string fields.

    Attributes:
        table: The named config table's dotted path.
        name: The entry name.
        fields: Entry field values as strings.
        repo: Whether to write repo config rather than global config.
    """

    table: str
    name: str
    fields: dict[str, str]
    repo: bool = False


class EntryRemoveBody(Body):
    """The entry, preset and layer named in the removal confirmation.

    Attributes:
        table: The named config table's dotted path.
        name: The entry to remove.
        preset: The confirmed preset name, or an empty string for no preset.
        repo: Whether to remove from repo config rather than global config.
    """

    table: str
    name: str
    preset: str
    repo: bool


class ReviewerBody(Body):
    """The add-reviewer form's fields and save target.

    Attributes:
        focus: The reviewer's required focus text.
        model: A role's name or a provider/model route, empty to inherit the reviewer role.
        effort: The reasoning effort override, empty for the default.
        repo: Whether to write repo config rather than global config.
    """

    focus: str
    model: str = ""
    effort: str = ""
    repo: bool = False


class RemoveReviewerBody(Body):
    """Remove a reviewer only from the roster and destination the operator confirmed.

    Attributes:
        index: The zero-based reviewer position to remove.
        repo: Whether to write repo config rather than global config.
        preset: The selected preset, or an empty string for no preset.
        expected: The ordered reviewers and the source shown when confirming.
    """

    index: int = pydantic.Field(strict=True, ge=0)
    repo: bool
    preset: str
    expected: write_entries.ReviewerSnapshot


class LoginBody(Body):
    """A sign-in body: the secret as typed, normalized before it is compared.

    Attributes:
        secret: The server secret as typed, normalized before comparison.
    """

    secret: str


class PresetBody(Body):
    """A preset table to create or remove.

    Attributes:
        name: The preset name.
        repo: Whether to create it in the repo config rather than the global one.
    """

    name: str
    repo: bool = False


class FixManyBody(Body):
    """A Fix of several findings, or of every open one without a queued Fix.

    Attributes:
        finding_ids: The findings to fix, in order; empty with `all_open`.
        all_open: Fix every open finding without a queued Fix.
        request_id: The caller's retry identity.
        resume: Whether the operator confirmed resuming an idle session to fix.
    """

    finding_ids: tuple[str, ...] = ()
    all_open: bool = False
    request_id: str
    resume: bool = False


class GitPathsBody(Body):
    """Files for a Git page stage or unstage.

    Attributes:
        paths: The repo-relative paths, at least one.
    """

    paths: tuple[str, ...] = pydantic.Field(min_length=1)


class GitPathBody(Body):
    """One tracked file for a Git page discard.

    Attributes:
        path: The repo-relative path.
    """

    path: str


class GitCommitBody(Body):
    """A Git page commit of the index.

    Attributes:
        message: The commit message.
    """

    message: str


class GitBranchBody(Body):
    """A Git page branch to create or switch to.

    Attributes:
        name: The branch name.
        start_point: For a new branch, the revision to cut from; "" is HEAD.
    """

    name: str
    start_point: str = ""


class GitFetchBody(Body):
    """A Git page fetch from one remote.

    Attributes:
        remote: The remote's name.
        pull: A pull request's number: its `refs/pull/<n>/head` lands at `<remote>/pr/<n>`.
            None fetches the remote's branches.
    """

    remote: str
    pull: int | None = pydantic.Field(default=None, ge=1)


class ConfigSetBody(Body):
    """A config write; `unset` removes the key from the target layer instead.

    Attributes:
        key: The dotted config key.
        value: The string value parsed by the config writer.
        repo: Whether to write repo config rather than global config.
        unset: Whether to remove the setting instead of assigning value.
    """

    key: str
    value: str = ""
    repo: bool = False
    unset: bool = False


def validation_message(exc: pydantic.ValidationError) -> str:
    """Return the failed fields as one line (`task: field required`)."""
    clauses: list[str] = []
    for err in exc.errors():
        field = ".".join(str(part) for part in err["loc"]) or "body"
        msg = err["msg"]
        clauses.append(f"{field}: {msg[:1].lower()}{msg[1:]}")
    return "; ".join(clauses)
