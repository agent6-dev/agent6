# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The commits a merge writes: where it starts from, which ones, and each one's message.

A front-end shows the titles before the merge, and the merge writes the messages from the same code.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable, Mapping

from agent6 import budget as agent6_budget
from agent6.app import merge_message
from agent6.config import model as config_model
from agent6.graph import models as graph_models
from agent6.sessions import event_log
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs.git import commit_data, merge_ops, ref_read, tree_read
from agent6.viewmodel.session import log as session_log


def merged_base(
    cwd: pathlib.Path,
    layout: sessions_layout.SessionLayout,
    manifest: sessions_manifest.SessionManifest,
    target: str,
    tip: str,
) -> str | None:
    """Return the base to merge a run from where git's own does not serve, else None.

    Git cannot relate a squash to the chain it came from, so its own base reads every earlier
    commit as new work. The base is the merged tip when the chain continues past it, else the
    point a fork left its ancestor's chain. A run that started with no commit records no base:
    it takes the one git finds, or the empty tree where the two share no commit.

    Args:
        cwd: The repository.
        layout: The run's directory layout.
        manifest: The run's manifest; its stamp, or an ancestor's, names the merged tip.
        target: The target branch.
        tip: The run's chain tip.

    Returns:
        The base, or None where git's own serves.
    """
    node, fork_point = manifest, ""
    for _ in range(64):  # a lineage deeper than this is not a fork chain
        stamp = node.merged
        if stamp is not None and stamp.into == target and stamp.tip:
            if ref_read.is_ancestor(cwd, stamp.tip, target):
                break  # a real merge: git relates the two histories itself
            if ref_read.is_ancestor(cwd, stamp.tip, tip):
                return stamp.tip
            if fork_point and ref_read.is_ancestor(cwd, fork_point, stamp.tip):
                return fork_point
            break
        fork_point = node.forked_from_sha
        if not node.parent_session_id:
            break
        try:
            node = sessions_manifest.read_manifest(
                layout.session_dir.parent / node.parent_session_id
            )
        except (sessions_manifest.ManifestError, OSError):
            break
    if manifest.base_sha:
        return None
    shared = ref_read.merge_base(cwd, target, tip) if ref_read.branch_exists(cwd, target) else None
    return shared or tree_read.empty_tree(cwd)


@dataclasses.dataclass(frozen=True, slots=True)
class MergeStart:
    """Where a merge that nothing refuses starts from.

    Attributes:
        tip: The run's tip.
        before: The target's tip; "" when it has no commit.
        merge_base: The base to merge from, when git's own does not serve.
        base: Where the work starts that the merge takes in.
        open_blocks: The run's open block findings, which `review.block_on = "none"` permits.
    """

    tip: str
    before: str
    merge_base: str | None
    base: str
    open_blocks: int


def _method_refusal(cwd: pathlib.Path, method: str, target: str, before: str, tip: str) -> str:
    """Return why the method cannot merge the run into the target, or "".

    Args:
        cwd: The repository.
        method: ff_only, merge, squash or tasks.
        target: The target branch.
        before: The target's tip; "" when it has no commit.
        tip: The run's tip.

    Returns:
        The refusal, naming the methods that serve.
    """
    if method == "merge" and not before:
        return (
            f"{target!r} has no commit, so a merge commit is impossible; merge with"
            " --method tasks, squash or ff_only instead"
        )
    if (
        method == "ff_only"
        and before
        and not ref_read.is_ancestor(cwd, before, tip)
        and not ref_read.is_ancestor(cwd, tip, before)
    ):
        return (
            f"{target!r} has moved since the run started, so a"
            " fast-forward is impossible; merge with --method merge or"
            " squash instead"
        )
    return ""


def merge_start(
    cwd: pathlib.Path,
    *,
    layout: sessions_layout.SessionLayout,
    manifest: sessions_manifest.SessionManifest,
    run_branch: str,
    target: str,
    method: str,
    cfg: config_model.Config,
) -> MergeStart | str:
    """Return where the merge starts from, or why it is refused.

    Args:
        cwd: The repository.
        layout: The run's directory layout.
        manifest: The run's manifest.
        run_branch: The run's branch or chain ref.
        target: The target branch.
        method: ff_only, merge, squash or tasks.
        cfg: The resolved config.

    Returns:
        The start, or the refusal.
    """
    # A mutable ref must never reach the message builder, merge plumbing or stamp.
    tip = ref_read.chain_tip(cwd, run_branch)
    before = ref_read.target_tip(cwd, target)
    guard = session_log.scan_session_log(layout.logs_path).review.merge_guard
    if guard.read_failure:
        return f"cannot read review evidence: {guard.read_failure}"
    if guard.open_block_ids and cfg.review.block_on != "none":
        blocks = ", ".join(guard.open_block_ids)
        return f"open block findings: {blocks}; resolve each with a reason before merging"
    if before is None:
        return f"target branch {target!r} does not exist"
    if tip is None:
        return f"source ref {run_branch!r} does not exist"
    if refusal := _method_refusal(cwd, method, target, before, tip):
        return refusal
    merge_base = merged_base(cwd, layout, manifest, target, tip)
    return MergeStart(
        tip=tip,
        before=before,
        merge_base=merge_base,
        base=merge_base or manifest.base_sha,
        open_blocks=len(guard.open_block_ids),
    )


@dataclasses.dataclass(frozen=True, slots=True)
class PlannedCommit:
    """One commit that a merge writes.

    Attributes:
        base: Where the work it takes in starts: the previous range's tip, or the merge's base.
        tip: The last commit of that work.
        task: The subtask the work was done for; None for work outside any subtask.
    """

    base: str
    tip: str
    task: graph_models.TaskNode | None = None


def plan_commits(
    cwd: pathlib.Path,
    method: str,
    start: MergeStart,
    tasks: Mapping[str, graph_models.TaskNode],
) -> tuple[PlannedCommit, ...] | commit_data.MergedTree:
    """Return the commits a merge writes, in order, moving nothing.

    Args:
        cwd: The repository.
        method: ff_only, merge, squash or tasks.
        start: Where the merge starts from.
        tasks: The task graph's nodes by id, which name the `tasks` method's ranges.

    Returns:
        The commits, or the conflict that stops the merge. Work whose content the target
        already holds gives no commit, and neither does a fast-forward.
    """
    if method == "ff_only":
        return ()
    base, merge_base, ranges = start.base, start.merge_base, [("", start.tip)]
    if method == "tasks":
        merge_base, ranges = base, ref_read.chain_task_ranges(cwd, base, start.tip) or ranges
    elif start.before and ref_read.is_ancestor(cwd, start.tip, start.before):
        return ()
    commits: list[PlannedCommit] = []
    held = start.before  # the target's tip, then the tree each range leaves it with
    held_tree = tree_read.tree_sha(cwd, held) if held else tree_read.empty_tree(cwd)
    for task_id, range_tip in ranges:
        merged = merge_ops.merged_tree(cwd, held, range_tip, merge_base=merge_base)
        if merged.conflicted:
            return merged
        if merged.tree != held_tree:
            commits.append(PlannedCommit(base, range_tip, tasks.get(task_id)))
        held = held_tree = merged.tree
        base = merge_base = range_tip
    return tuple(commits)


def task_commit_message(node: graph_models.TaskNode) -> str:
    """Return a task range's commit message: the subtask's title, then its acceptance."""
    subject = node.title.strip().splitlines()[0] if node.title.strip() else "task"
    body = node.acceptance.strip()
    return f"{subject}\n\n{body}" if body else subject


@dataclasses.dataclass(frozen=True, slots=True)
class Messages:
    """What a merge's commit messages are written from.

    Attributes:
        cwd: The repository.
        cfg: The resolved config; `git.commit.squash_message` is the style.
        manifest: The run's manifest.
        merge_of: The run's branch or chain ref, which names the commit of the method
            `merge`; "" for every other method.
        finish_summaries: The worker's closing statements; the last supplies the body of
            an `agent6` or `conventional` message, the tuple supplies model context.
        transcript_dir: Where a model-written message's call is transcribed.
        budget: The run's tracker, when the merge runs inside one.
        events: The run's event sink, when the merge runs inside one.
        warn: Where a degraded message is reported.
    """

    cwd: pathlib.Path
    cfg: config_model.Config
    manifest: sessions_manifest.SessionManifest
    merge_of: str = ""
    finish_summaries: tuple[str, ...] = ()
    transcript_dir: pathlib.Path | None = None
    budget: agent6_budget.BudgetTracker | None = None
    events: event_log.EventSink | None = None
    warn: Callable[[str], None] = lambda _m: None

    def title(self, commit: PlannedCommit) -> str | None:
        """Return the commit's own title without a model call; None where a model writes it."""
        if not self.merge_of and self.cfg.git.commit.squash_message == "model":
            return None
        return self._own(commit).partition("\n")[0]

    def message(self, commit: PlannedCommit, typed: str = "") -> str:
        """Return the commit's message.

        Args:
            commit: The commit.
            typed: The operator's title, in place of the message's first line; "" keeps it.

        Returns:
            The message, which a model writes under `squash_message = "model"`.
        """
        first, newline, rest = self._own(commit).partition("\n")
        return (typed or first) + newline + rest

    def _own(self, commit: PlannedCommit) -> str:
        """Return the message by the method and the style, with no typed title."""
        if self.merge_of:
            return f"Merge {self.merge_of}"
        if commit.task is None:
            written = merge_message.squash_message(
                self.cwd,
                self.cfg,
                self.manifest,
                base_sha=commit.base,
                run_branch=commit.tip,
                finish_summaries=self.finish_summaries,
                transcript_dir=self.transcript_dir,
                budget=self.budget,
                events=self.events,
                warn=self.warn,
            )
            return written or f"Merge {commit.tip}"
        record = task_commit_message(commit.task)
        # Under `model` the subtask's own message follows the model's, as its record.
        if self.cfg.git.commit.squash_message != "model":
            return record
        written = merge_message.model_squash_message(
            self.cwd,
            self.cfg,
            tree_read.list_run_commits(self.cwd, commit.base, commit.tip),
            base_sha=commit.base,
            run_branch=commit.tip,
            task=record.partition("\n")[0],
            finish_summaries=self.finish_summaries,
            transcript_dir=self.transcript_dir,
            budget=self.budget,
            events=self.events,
            warn=self.warn,
        )
        return f"{written.rstrip()}\n\n{record}" if written else record
