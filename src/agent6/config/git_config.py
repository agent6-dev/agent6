# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `[git]` model.

Worktree policy, the run's detached chain, merge and message styles, and the worktrees
agent6 makes.
"""

from __future__ import annotations

import re
import string
from typing import Literal

import pydantic

from agent6.config import validation


class GitCommitConfig(pydantic.BaseModel):
    """The commit identity, the provenance trailer and the two message styles.

    `name` and `email` unset read `GIT_COMMITTER_NAME` and `GIT_COMMITTER_EMAIL`, then
    the project's own `git config` identity; a run with
    neither an override nor a resolvable identity refuses at startup.
    """

    model_config = validation.MODEL_CONFIG

    name: str | None = pydantic.Field(
        default=None,
        description=(
            "Author and committer name for agent6's commits, also given to jailed commands as "
            "`GIT_AUTHOR_NAME` and `GIT_COMMITTER_NAME`; unset: `GIT_COMMITTER_NAME`, then the "
            "repository's `user.name`"
        ),
    )
    email: str | None = pydantic.Field(
        default=None,
        description=(
            "Author and committer email for agent6's commits, also given to jailed commands as "
            "`GIT_AUTHOR_EMAIL` and `GIT_COMMITTER_EMAIL`; unset: `GIT_COMMITTER_EMAIL`, then the "
            "repository's `user.email`"
        ),
    )
    trailer: str = pydantic.Field(
        default="",
        description=(
            'A trailer line (`Key: value`) on every agent6 commit, such as `"Assisted-by: '
            'agent6:{model}"`; `{model}` is the model that wrote the code, several joined with `, '
            "`; empty: no trailer"
        ),
    )
    checkpoint_message: Literal["agent6", "conventional", "model"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "agent6": "Generate turn number and summary message",
                "conventional": "Derive conventional subject from diff without model",
                "model": "Ask model to write commit message",
            }
        },
        default="agent6",
        description=(
            "Per-turn commit message style: `agent6 turn N: <summary>`, `type(scope): subject`, or "
            "one the model writes from git facts, falling back to `agent6` with a warning"
        ),
    )
    squash_message: Literal["agent6", "conventional", "combine", "model"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "agent6": "Generate message from task and run summary",
                "conventional": "Derive conventional subject from diff without model",
                "combine": "Concatenate the git commit log",
                "model": "Ask model to write commit message",
            }
        },
        default="agent6",
        description=(
            "Squash commit message style; `model` writes from the run's diff, task and closing "
            "statements, and falls back to `agent6` with a warning"
        ),
    )

    @pydantic.field_validator("trailer")
    @classmethod
    def _trailer_is_a_trailer_line(cls, v: str) -> str:
        """Refuse a trailer that is not a `Key: value` line with only `{model}` as a placeholder.

        Args:
            v: The trailer template.

        Returns:
            The template unchanged.

        Raises:
            ValueError: An unknown placeholder, or the rendered line is not a trailer.
        """
        if not v:
            return v
        fields = {f for _, f, _, _ in string.Formatter().parse(v) if f is not None}
        unknown = fields - {"model"}
        if unknown:
            raise ValueError(
                f"unknown placeholder {sorted(unknown)} in git.commit.trailer (known: {{model}})"
            )
        rendered = v.format(model="m")
        if not re.fullmatch(r"[A-Za-z][A-Za-z-]*: .+", rendered, re.DOTALL):
            raise ValueError(
                'git.commit.trailer must be a git trailer line, "Key: value"'
                ' (e.g. "Assisted-by: agent6:{model}")'
            )
        return v


class GitWorktreeConfig(pydantic.BaseModel):
    """The `[git.worktree]` table: where agent6 puts the worktrees it makes, and their setup."""

    model_config = validation.MODEL_CONFIG

    # A child: `<base_dir>/<repo-id>/<group-id>/child-<i>`; a fork or a `run --worktree` run:
    # `<base_dir>/<repo-id>/<session-id>`.
    base_dir: str = pydantic.Field(
        default="auto",
        description=(
            "Directory for worktrees and clones, grouped by repository; `auto`: "
            "`<cache_dir>/worktrees`; container runs use `container.worktree_base_dir` instead"
        ),
    )
    # Measured on a 1,546-file repository: a clone takes 0.6 to 0.8 s, a linked worktree 0.3 to
    # 0.7 s; mirroring one commit into the repository takes 20 ms.
    kind: Literal["clone", "linked"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "clone": "Clone of the repository with its own git data",
                "linked": "Linked git worktree sharing the repository's git data",
            }
        },
        default="clone",
        description=(
            "The worktree a fork or a `run --worktree` run works in (children and machine states "
            "use clones); `linked` saves space for a large repository when "
            '`git.worktree.base_dir` is on another filesystem; under `git.control = "model"`, '
            "agent6 refuses `linked` for a fork of a run, and for a `run --worktree` run whose "
            "`sandbox.isolation` resolves to `full` or `partial`"
        ),
    )
    setup_command: validation.Argv | Literal["auto"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {"auto": "Nearest AGENTS.md setup block, else nothing run"}
        },
        default="auto",
        description=(
            "Command (argv, no shell) run once in each new worktree before the first turn, in "
            "the run's sandbox; `auto`: the AGENTS.md `## Setup command` block; `[]`: skip; a "
            "nonzero exit or a 600 s timeout ends the session"
        ),
    )

    @pydantic.field_validator("base_dir")
    @classmethod
    def _base_dir_is_named(cls, v: str) -> str:
        """Refuse an empty `base_dir`; `auto` names the cache directory's.

        Args:
            v: The base directory.

        Returns:
            The value unchanged.

        Raises:
            ValueError: The value is empty.
        """
        if not v:
            raise ValueError(
                'write git.worktree.base_dir = "auto" for <cache_dir>/worktrees; "" names none'
            )
        return v

    @property
    def setup_argv(self) -> tuple[str, ...]:
        """The command a new worktree runs; empty for `[]` and for an unread `auto`."""
        return () if self.setup_command == "auto" else self.setup_command


class GitConfig(pydantic.BaseModel):
    """The `[git]` table."""

    model_config = validation.MODEL_CONFIG

    # agent6 writes no `.gitignore`, and git has no setting that skips binaries.
    auto_init: bool = pydantic.Field(
        default=False,
        description=(
            "In a directory outside every git repository, start a run or a plan by running `git "
            "init` and committing every file there except `.agent6/`, the `sandbox.hide_paths` "
            "entries and what an ignore rule excludes, as `initial commit`; `false`: refuse that "
            "start; `--git-init` sets `true` for one start"
        ),
    )
    # A run records the untracked files present at its start and never commits them.
    dirty_tree: Literal["ask", "stash", "include"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "ask": "Ask whether to stash, include or cancel",
                "stash": "Stash tracked changes for the run",
                "include": "Include tracked changes in first commit",
            }
        },
        default="ask",
        description=(
            "What a run does with uncommitted changes to tracked files at its start, and a resume "
            "with the changes made since its last execution; `ask` needs someone to answer"
        ),
    )
    auto_stash_pop: bool = pydantic.Field(
        default=False,
        description=(
            "At run or resume end, apply the pre-run stash back over the working tree, even over "
            'the run\'s uncommitted work; requires `git.dirty_tree = "stash"`'
        ),
    )
    # The chain is refs/agent6/<session>/head, parented on HEAD at run start.
    control: Literal["agent6", "model"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "agent6": "Harness owns per-turn commits and run branch",
                "model": "Model owns commits and branches",
            }
        },
        default="agent6",
        description=(
            "Who owns git during a run; under `model`, agent6 keeps no per-turn chain or run "
            "branch, and refuses `sessions diff`, `sessions merge`, `/undo`, `fork` and "
            '`sandbox.protect_git = "on"`'
        ),
    )
    branch_per_run: bool = pydantic.Field(
        default=True,
        description=(
            "Keep a visible `agent6/<run-id>` branch at the run's chain tip; `false`: only the "
            "hidden `refs/agent6/<run-id>/head` ref; `--parallel` children always get one, since "
            "their work is imported by branch"
        ),
    )
    # Off, resume still works from snapshots; the step-history surfaces degrade.
    commit_per_turn: bool = pydantic.Field(
        default=True,
        description=(
            "Commit each editing turn to the run's own chain without moving HEAD; `false`: no "
            "agent6 commits, so resume from git, `sessions diff` and `sessions merge` degrade"
        ),
    )
    merge_method: Literal["tasks", "squash", "merge", "ff_only"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "tasks": "Squash consecutive checkpoints by task",
                "squash": "Merge as one commit",
                "merge": "Merge while preserving per-turn history",
                "ff_only": "Require a fast-forward merge",
            }
        },
        default="tasks",
        description=(
            "How `agent6 sessions merge` merges a run into its base; the run's per-turn commits "
            "stay on its chain either way; `sessions merge -m` makes one commit with that message, "
            "and refuses with `ff_only`"
        ),
    )
    # With auto_stash_pop the merge happens first, then the stash goes back on top.
    auto_merge: bool = pydantic.Field(
        default=False,
        description=(
            "Merge the run into its base branch when it ends by `finish_session`, or by "
            "`children_ranked` after merging its first-ranked child, with its gate passed or absent"
        ),
    )
    # The hidden chain ref stays as the run's record until `sessions remove`.
    auto_delete_branch: bool = pydantic.Field(
        default=False,
        description=(
            "After an auto-merge, delete the run's branch where `git branch -d` allows it (`merge` "
            "and `ff_only`); after a squash, print the `-D` command instead; requires "
            "`git.auto_merge`"
        ),
    )
    # A hook runs on the host outside the jail: host RCE for an adversarial repo.
    # `core.fsmonitor` and `diff.external` fire on status/diff and have no legitimate use here.
    run_repo_hooks: bool = pydantic.Field(
        default=False,
        description=(
            "Run the repository's `.git/hooks/*` during agent6's own git operations; `false` skips "
            "them, so repository code does not run on the host"
        ),
    )
    # A driver in a poisoned `.git/config` runs on the host at every stage or merge.
    run_repo_drivers: bool = pydantic.Field(
        default=False,
        description=(
            "Run the repository's filter and merge drivers during agent6's own git operations; "
            "`false` switches each off by name, so repository code does not run on the host; "
            "repo-local Git LFS needs `true`"
        ),
    )
    # gitoxide is an experimental second backend; git stays the default.
    backend: Literal["git", "gitoxide"] = pydantic.Field(
        json_schema_extra={
            "choice_meanings": {
                "git": "Run the installed git program",
                "gitoxide": "Run the agent6-gitoxide helper (experimental)",
            }
        },
        default="git",
        description=(
            "The program agent6 uses for its own git operations; `gitoxide` requires the "
            "`agent6-gitoxide` helper and never falls back to git; the model's `git` in "
            "the jail is unchanged"
        ),
    )
    commit: GitCommitConfig = pydantic.Field(default_factory=GitCommitConfig)
    worktree: GitWorktreeConfig = pydantic.Field(default_factory=GitWorktreeConfig)

    @pydantic.model_validator(mode="after")
    def _check_auto_merge(self) -> GitConfig:
        """Refuse the stash and branch settings without the setting each depends on.

        Returns:
            The model unchanged.

        Raises:
            pydantic.ValidationError: `auto_stash_pop` without `dirty_tree = "stash"`, or
                `auto_delete_branch` without `auto_merge`, refused at the key that requires the
                other.
        """
        if self.auto_stash_pop and self.dirty_tree != "stash":
            validation.refuse_at(
                self,
                'git.auto_stash_pop requires git.dirty_tree = "stash": with nothing stashed '
                "pre-run there is nothing to restore at run end.",
                "auto_stash_pop",
            )
        if self.auto_delete_branch and not self.auto_merge:
            validation.refuse_at(
                self,
                "git.auto_delete_branch requires git.auto_merge: deleting a run branch only makes "
                "sense once it has been merged.",
                "auto_delete_branch",
            )
        return self
