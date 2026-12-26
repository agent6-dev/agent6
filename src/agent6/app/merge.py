# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Merge a run's branch for `sessions merge` and `git.auto_merge`.

The merge uses ref plumbing (`merge_ops.plumb_merge`): no checkout and no clean-tree requirement,
so the worktree carrying the run's own work is never an obstacle. Both callers share the
method dispatch and the manifest record.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import os
import pathlib
import shlex
from collections.abc import Callable, Mapping
from typing import Literal

from agent6 import budget as agent6_budget
from agent6 import errors, pack, paths
from agent6.app import merge_message, stamps
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.graph import models as graph_models
from agent6.graph import storage
from agent6.sessions import event_log, lock, process
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs import commit_message
from agent6.vcs.git import commit_data, merge_ops, ref_read, tree_read
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from agent6.viewmodel import tail, transcript
from agent6.viewmodel.session import log as session_log


@dataclasses.dataclass(frozen=True, slots=True)
class MergeOutcome:
    """Record what `execute_merge` did.

    A noop is a branch whose content the target already holds: the target stays where it was
    and the run is merged all the same. A noop over the tip already recorded leaves the record
    of the merge that did happen alone.

    Attributes:
        status: merged, noop, conflict or error.
        merged_sha: The target's tip after the merge; on a noop, its own tip.
        conflicts: The conflicting paths.
        error: Why the merge did not happen.
        stamp_error: Why the merge could not be recorded; it happened either way.
        recorded: This call stamped a noop as merged, with NO_MERGE_COMMIT for the sha.
        left_behind: Paths the checkout kept its own version of (`left_behind_line`).
        target_before: The target's tip before the merge, the base of those versions; "" when
            it had no commit.
        unrelated: On a conflict, the target and the run share no commit (`by_hand_command`).
    """

    status: Literal["merged", "noop", "conflict", "error"]
    merged_sha: str = ""
    conflicts: tuple[str, ...] = ()
    error: str = ""
    stamp_error: str = ""
    recorded: bool = False
    left_behind: tuple[str, ...] = ()
    target_before: str = ""
    unrelated: bool = False


def commit_identity(
    cfg: config_model.Config, session_dir: pathlib.Path, manifest: sessions_manifest.SessionManifest
) -> git_read.CommitIdentity:
    """Return the identity a session's merge commits carry.

    Args:
        cfg: The config whose `[git.commit]` names the author and the trailer.
        session_dir: The session, whose journal names the worker models.
        manifest: The session's manifest, whose driver stands in when no call was journaled.

    Returns:
        The configured name and email, with the trailer rendered for the session's models.
    """
    return git_read.CommitIdentity(
        name=cfg.git.commit.name,
        email=cfg.git.commit.email,
        trailer=commit_message.render_commit_trailer(
            cfg.git.commit.trailer,
            models=transcript.worker_models(
                tail.tail_events(session_dir / sessions_layout.LOGS_NAME, follow=False)
            )
            or ((manifest.models.driver.model,) if manifest.models.driver else ()),
        ),
    )


def record_merge_in_manifest(
    layout: sessions_layout.SessionLayout,
    *,
    merged_into: str,
    merged_sha: str,
    merged_tip: str = "",
    into_tip: str = "",
    via: str = "",
    method: Literal["ff_only", "merge", "squash", "tasks"] | None = None,
    target_before: str | None = None,
) -> str:
    """Stamp the merge into the run manifest, so `prune` can tell a merged branch.

    A missing or corrupt manifest must not fail a merge that already happened.

    Args:
        layout: The run's directory layout.
        merged_into: The target branch.
        merged_sha: The merge commit, or NO_MERGE_COMMIT.
        merged_tip: The run-branch tip merged; `prune --delete-squashed` deletes only a branch
            still pointing there.
        into_tip: The target's tip a merge that added nothing saw.
        via: The run whose merge included this one, "" for this run's own merge.
        method: The merge method, None when unrecorded.
        target_before: The target tip before the merge, "" when it had no commit, None when
            unrecorded.

    Returns:
        "" on a successful stamp write, otherwise the error.
    """
    try:
        m = sessions_manifest.read_manifest(layout.session_dir)
    except sessions_manifest.ManifestError as exc:
        return str(exc)
    stamped = m.model_copy(
        update={
            "merged": sessions_manifest.MergeStamp(
                into=merged_into,
                sha=merged_sha,
                tip=merged_tip,
                into_tip=into_tip,
                via=via,
                method=method,
                target_before=target_before,
                ts=datetime.datetime.now(tz=datetime.UTC).isoformat(timespec="seconds"),
            )
        }
    )
    # ManifestError: a manifest newer than this binary is left alone rather than downgraded.
    try:
        stamps.write_manifest(layout.manifest_path, stamped)
    except (OSError, sessions_manifest.ManifestError) as exc:
        return str(exc)
    return ""


def dispatch_merge(
    cwd: pathlib.Path,
    method: str,
    target: str,
    run_branch: str,
    base_sha: str,
    manifest: sessions_manifest.SessionManifest,
    message: str | None,
    cfg: config_model.Config,
    identity: git_read.CommitIdentity,
    *,
    transcript_dir: pathlib.Path | None = None,
    budget: agent6_budget.BudgetTracker | None = None,
    events: event_log.EventSink | None = None,
    warn: Callable[[str], None] = lambda _m: None,
    merge_base: str | None = None,
    finish_summaries: tuple[str, ...] = (),
    tasks: Mapping[str, graph_models.TaskNode] | None = None,
) -> commit_data.MergeResult:
    """Run the method on the target through `plumb_merge`.

    A squash builds its message per `[git.commit].squash_message`; an operator message
    overrides any style. `tasks` squashes each consecutive range of checkpoints for one
    subtask. With `model`, the subtask's title and acceptance follow the model's message.
    Other styles use the title as the subject and the acceptance as the body. A range outside
    any subtask takes the squash style's message. An operator message squashes all ranges together.

    Args:
        cwd: The repository.
        method: ff_only, merge, squash or tasks.
        target: The target branch.
        run_branch: The run's branch or chain ref.
        base_sha: The commit the run started from.
        manifest: The run's manifest.
        message: The operator's message, else the style's.
        cfg: The resolved config.
        identity: The committer.
        transcript_dir: Where a model-written message's call is transcribed.
        budget: The run's tracker, when the merge runs inside one.
        events: The run's event sink, when the merge runs inside one.
        warn: Where a degraded message is reported.
        merge_base: The base to merge from, when git's own does not serve.
        finish_summaries: The worker's closing statements; the last supplies the body of
            an `agent6` or `conventional` message, the tuple supplies model context.
        tasks: The run's task graph, which names the `tasks` method's commits.

    Returns:
        The plumbing's result.
    """

    def style_message(range_base: str, range_tip: str) -> str | None:
        # The message describes only the commits after this range's base.
        return merge_message.squash_message(
            cwd,
            cfg,
            manifest,
            base_sha=range_base,
            run_branch=range_tip,
            finish_summaries=finish_summaries,
            transcript_dir=transcript_dir,
            budget=budget,
            events=events,
            warn=warn,
        )

    def range_message(
        range_base: str, range_tip: str, node: graph_models.TaskNode | None
    ) -> str | None:
        if node is None:
            return style_message(range_base, range_tip)
        record = task_commit_message(node)
        if cfg.git.commit.squash_message != "model":
            return record
        # The model names the range's work; the task stays its record, as the body.
        written = merge_message.model_squash_message(
            cwd,
            cfg,
            tree_read.list_run_commits(cwd, range_base, range_tip),
            base_sha=range_base,
            run_branch=range_tip,
            task=record.splitlines()[0],
            finish_summaries=finish_summaries,
            transcript_dir=transcript_dir,
            budget=budget,
            events=events,
            warn=warn,
        )
        return f"{written.rstrip()}\n\n{record}" if written else record

    if method == "tasks" and message is None:
        return merge_tasks(
            cwd,
            target,
            run_branch,
            base_sha=merge_base or base_sha,
            tasks=tasks or {},
            identity=identity,
            range_message=range_message,
        )
    if method in ("squash", "tasks") and message is None:
        message = style_message(merge_base or base_sha, run_branch)
    if method == "tasks":
        method = "squash"
    if message is None and method == "merge":
        message = f"Merge {run_branch}"
    return merge_ops.plumb_merge(
        cwd,
        target,
        run_branch,
        method=method,
        message=message,
        identity=identity,
        merge_base=merge_base,
    )


def merge_tasks(
    cwd: pathlib.Path,
    target: str,
    tip: str,
    *,
    base_sha: str,
    tasks: Mapping[str, graph_models.TaskNode],
    identity: git_read.CommitIdentity,
    range_message: Callable[[str, str, graph_models.TaskNode | None], str | None],
) -> commit_data.MergeResult:
    """Merge the chain as one squash per task range, in chain order.

    Each range's squash is parented on the previous one, with the previous range's tip as
    its merge base, so a target that moved since the run started merges once per range.
    The target moves only after all ranges succeed, so a conflict leaves it unchanged.

    Args:
        cwd: The repository.
        target: The target branch.
        tip: The chain's tip.
        base_sha: The base of the first unmerged range.
        tasks: The task graph's nodes by id, used to build each range's message.
        identity: The committer.
        range_message: Builds a range's message from its base, its tip and the task node it
            worked on (None outside any subtask).

    Returns:
        The merge result, or the first conflict with the target unchanged.

    Raises:
        GitError: The target moved while the squashes were made.
    """
    ranges = ref_read.chain_task_ranges(cwd, base_sha, tip) or [("", tip)]
    squash_tip = ref_read.branch_tip_sha(cwd, target) or ""
    start, previous = squash_tip, base_sha
    for task_id, range_tip in ranges:
        node = tasks.get(task_id) if task_id else None
        message = range_message(previous, range_tip, node)
        made = merge_ops.merge_commit(
            cwd,
            squash_tip,
            range_tip,
            method="squash",
            message=message or f"Merge {range_tip}",
            identity=identity,
            merge_base=previous,
        )
        if made.conflicted:
            return made
        squash_tip, previous = made.merged_sha, range_tip
    if squash_tip == start:
        return commit_data.MergeResult(start, False, ())
    return merge_ops.plumb_merge(cwd, target, squash_tip, method="ff_only", identity=identity)


def task_commit_message(node: graph_models.TaskNode) -> str:
    """Return a task range's commit message: the subtask's title, then its acceptance."""
    subject = node.title.strip().splitlines()[0] if node.title.strip() else "task"
    body = node.acceptance.strip()
    return f"{subject}\n\n{body}" if body else subject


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


def record_if_merged(
    cwd: pathlib.Path, layout: sessions_layout.SessionLayout, tip: str, *, fallback: str
) -> sessions_manifest.MergeStamp | None:
    """Record an unrecorded run as merged when a branch already holds its content.

    Work merged by hand (a squash, a cherry-pick, a rebase, a merge of the ref) leaves no
    record, so every listing reads it unmerged. The record is the one a `sessions merge`
    that adds nothing writes.

    Args:
        cwd: The repository.
        layout: The run's directory layout.
        tip: The run's chain or branch tip.
        fallback: The branch to check when the run's base branch is gone.

    Returns:
        The record written; None when the run holds a record or committed nothing, no
        branch holds the content, a worker holds the session, or the write failed.
    """
    fd = lock.acquire_single_writer(layout.session_dir)
    try:
        if fd is None or process.worker_is_alive(layout.session_dir):
            return None
        manifest = sessions_manifest.read_manifest(layout.session_dir)
        base = manifest.base_branch
        target = base if base and ref_read.branch_exists(cwd, base) else fallback
        target_tip = ref_read.branch_tip_sha(cwd, target) if target else None
        held = (
            manifest.merged is None
            and tip != manifest.base_sha
            and target_tip is not None
            and merge_ops.holds_content(
                cwd, target_tip, tip, merge_base=merged_base(cwd, layout, manifest, target, tip)
            )
        )
        if not held or record_merge_in_manifest(
            layout,
            merged_into=target,
            merged_sha=sessions_manifest.NO_MERGE_COMMIT,
            merged_tip=tip,
            into_tip=target_tip or "",
            target_before=target_tip,
        ):
            return None
        return sessions_manifest.read_manifest(layout.session_dir).merged
    except (errors.GitError, sessions_manifest.ManifestError):
        return None
    finally:
        lock.release_single_writer(fd)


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
        and not ref_read.is_ancestor(cwd, target, tip)
        and not ref_read.is_ancestor(cwd, tip, target)
    ):
        return (
            f"{target!r} has moved since the run started, so a"
            " fast-forward is impossible; merge with --method merge or"
            " squash instead"
        )
    return ""


def execute_merge(
    cwd: pathlib.Path,
    *,
    layout: sessions_layout.SessionLayout,
    manifest: sessions_manifest.SessionManifest,
    run_branch: str,
    target: str,
    method: str,
    message: str | None,
    cfg: config_model.Config,
    identity: git_read.CommitIdentity,
    budget: agent6_budget.BudgetTracker | None = None,
    events: event_log.EventSink | None = None,
    warn: Callable[[str], None] = lambda _m: None,
    worker_lock_fd: int | None = None,
) -> MergeOutcome:
    """Merge the run's branch into the target and record the result.

    Ref plumbing only: the checkout is never switched and the worktree is never required
    clean. The existing writer lock serializes review dispositions and this mutation.
    A pack whose `pack.json` the merge writes into the repository is set aside.

    Args:
        cwd: The repository.
        layout: The run's directory layout.
        manifest: The run's manifest.
        run_branch: The run's branch or chain ref.
        target: The target branch; the merge creates one with no commit that a checkout is on.
        method: ff_only, merge, squash or tasks.
        message: The operator's message, else the style's.
        cfg: The resolved config.
        identity: The committer.
        budget: The run's tracker, when the merge runs inside one.
        events: The run's event sink, when the merge runs inside one.
        warn: Where advisory findings, a degraded squash message and a renamed pack are reported.
        worker_lock_fd: The executing worker's held lock, else this call takes the lock.

    Returns:
        What the merge did.
    """
    try:
        with contextlib.ExitStack() as cleanup:
            # This merge's git runs under its own config, whatever process it is called in.
            cleanup.enter_context(git_policy.use(session_setup.git_ops_policy(cfg)))
            if worker_lock_fd is None:
                fd = lock.acquire_single_writer(layout.session_dir)
                cleanup.callback(lock.release_single_writer, fd)
                if fd is None or process.worker_is_alive(layout.session_dir):
                    return MergeOutcome(
                        "error", error="session writer is busy; wait for it to finish"
                    )
            # A mutable ref must never reach the message builder, merge plumbing or stamp.
            tip = ref_read.chain_tip(cwd, run_branch)
            before = ref_read.target_tip(cwd, target)
            guard = session_log.scan_session_log(layout.logs_path).review.merge_guard
            refusal = (
                f"cannot read review evidence: {guard.read_failure}"
                if guard.read_failure
                else "open block findings: "
                + ", ".join(guard.open_block_ids)
                + "; resolve each with a reason before merging"
                if guard.open_block_ids and cfg.review.block_on != "none"
                else f"target branch {target!r} does not exist"
                if before is None
                else f"source ref {run_branch!r} does not exist"
                if tip is None
                else ""
            )
            if refusal:
                return MergeOutcome("error", error=refusal)
            assert tip is not None and before is not None
            if count := len(guard.open_block_ids):
                noun = "finding" if count == 1 else "findings"
                warn(f'{count} open block {noun}; review.block_on = "none" permits the merge.')
            if refusal := _method_refusal(cwd, method, target, before, tip):
                return MergeOutcome("error", error=refusal)
            merge_base = merged_base(cwd, layout, manifest, target, tip)
            # A merge holds no workspace lease: a pack there before it may be `agent6 pack`'s.
            root = paths.project_root(cwd, allow_pack=True)
            if not os.path.lexists(root / ".agent6" / "pack.json"):
                cleanup.callback(
                    pack.quarantine,
                    root,
                    warn=lambda text: warn(f"WARNING: {text}"),
                    events=events,
                )
            result = dispatch_merge(
                cwd,
                method,
                target,
                tip,
                manifest.base_sha,
                manifest,
                f"Merge {run_branch}" if method == "merge" and message is None else message,
                cfg,
                identity,
                transcript_dir=layout.session_dir / "transcripts",
                budget=budget,
                events=events,
                warn=warn,
                merge_base=merge_base,
                finish_summaries=merge_message.finish_summaries(layout),
                tasks=storage.load_graph(layout) if method == "tasks" else None,
            )
            if result.conflicted:
                return MergeOutcome(
                    "conflict",
                    conflicts=result.conflicts,
                    unrelated=ref_read.merge_base(cwd, target, tip) is None,
                )
            noop = result.merged_sha == before
            already_recorded = noop and manifest.merged is not None and manifest.merged.tip == tip
            stamp_error = ""
            if not already_recorded:
                stamp_error = record_merge_in_manifest(
                    layout,
                    merged_into=target,
                    merged_sha=sessions_manifest.NO_MERGE_COMMIT if noop else result.merged_sha,
                    merged_tip=tip,
                    into_tip=before if noop else "",
                    method=method if method in ("ff_only", "merge", "squash", "tasks") else None,
                    target_before=before,
                )
            if not noop:
                _stamp_included_run(cwd, layout, manifest, target, result.merged_sha)
            return MergeOutcome(
                "noop" if noop else "merged",
                merged_sha=result.merged_sha,
                stamp_error=stamp_error,
                recorded=noop and not already_recorded and not stamp_error,
                left_behind=result.left_behind,
                target_before=before,
            )
    except (errors.GitError, OSError) as exc:
        return MergeOutcome("error", error=f"merge failed: {exc}")


def _stamp_included_run(
    cwd: pathlib.Path,
    layout: sessions_layout.SessionLayout,
    manifest: sessions_manifest.SessionManifest,
    target: str,
    merged_sha: str,
) -> None:
    """Stamp the run this one took in under `dirty_tree = "include"` as merged with it.

    Stamp only a run still at the included tip: the merge did not include its later commits.

    Args:
        cwd: The repository.
        layout: The merged run's directory layout.
        manifest: The merged run's manifest.
        target: The branch it merged into.
        merged_sha: Its merge commit.
    """
    included = manifest.includes
    if included is None:
        return
    theirs = dataclasses.replace(layout, session_id=included.session_id)
    try:
        if sessions_manifest.read_manifest(theirs.session_dir).merged is not None:
            return
    except sessions_manifest.ManifestError:
        return
    if ref_read.chain_tip(cwd, ref_read.chain_ref_for(included.session_id)) != included.tip:
        return
    record_merge_in_manifest(
        theirs,
        merged_into=target,
        merged_sha=merged_sha,
        merged_tip=included.tip,
        via=manifest.session_id,
    )


def merge_command(session_id: str, base_branch: str) -> str:
    """Return the command to merge a run.

    Args:
        session_id: The run to merge.
        base_branch: The run's base branch; "" for a detached HEAD.

    Returns:
        The command; on a detached HEAD it ends in `--into BRANCH` for the operator to fill in.
    """
    into = " --into BRANCH" if not base_branch else ""
    return f"agent6 sessions merge {session_id}{into}"


def by_hand_command(run_branch: str, outcome: MergeOutcome, *, squash: bool = False) -> str:
    """Return the `git merge` that redoes a conflicted merge on the target's checkout.

    Args:
        run_branch: The run's branch or chain ref.
        outcome: The conflict.
        squash: Leave the merged content staged, with no merge commit.

    Returns:
        The command, which tells git to merge two histories that share no commit.
    """
    flags = " --squash" if squash else ""
    if outcome.unrelated:
        flags += " --allow-unrelated-histories"
    return f"git merge{flags} {run_branch}"


def left_behind_line(target: str, outcome: MergeOutcome) -> str:
    """Return the line for merged files the checkout keeps its own version of, or "".

    The plumbing brings the checkout forward only where a file still matches what the branch
    held, so an operator's edit is never overwritten; the tree they then test holds the older
    content. Committed as it is, such a file would undo the merged change, so the line carries
    the two commands that reapply the edit to the merged files.

    Args:
        target: The branch the run merged into.
        outcome: The merge result.

    Returns:
        The line, "" when the checkout kept no file of its own.
    """
    if not outcome.left_behind:
        return ""
    named = ", ".join(outcome.left_behind[:4]) + (", ..." if len(outcome.left_behind) > 4 else "")
    kept = f"your checkout keeps its own {named}; {target} holds what was merged"
    if not outcome.target_before:
        return kept
    paths = " ".join(shlex.quote(p) for p in outcome.left_behind)
    return (
        f"{kept}\n"
        "  to reapply your edits to the merged files (a conflict leaves its markers in the file):\n"
        f"    git diff --binary {outcome.target_before[:12]} -- {paths} > your-edits.patch\n"
        f"    git checkout HEAD -- {paths} && git apply --3way your-edits.patch"
    )


def noop_merge_line(run_branch: str, target: str, outcome: MergeOutcome) -> str:
    """Return the line for a merge that added nothing; a stamp error is the caller's note."""
    if outcome.recorded or outcome.stamp_error:
        recorded = f"; recorded as merged into {target}" if outcome.recorded else ""
        return f"nothing to add from {run_branch}: {target} already has its content{recorded}"
    return f"nothing left to merge from {run_branch} into {target}"
