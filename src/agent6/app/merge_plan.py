# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Plan and run the branch merge shared by every front-end.

The CLI passes its reporter; the TUI and the web call `merge_session_dir` and show what it
returns. Nothing here prints by itself.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
from collections.abc import Sequence

from agent6 import errors, kinds, terminal
from agent6.app import fork_worktrees, merge, resume_record, worktrees
from agent6.app import reporter as app_reporter
from agent6.config import layer, validation
from agent6.config import model as config_model
from agent6.harness.parallel import repo as child_repo
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.sessions import process
from agent6.vcs.git import read as git_read
from agent6.vcs.git import ref_read, status_read, tree_read
from agent6.viewmodel import listing, wire
from agent6.viewmodel.session import log as session_log

# The gate words that mean the gate did not certify the run's final tree.
UNVERIFIED_WARNINGS = {
    "failed": "the verify gate was red on this session's final tree",
    "timed_out": "the verify gate timed out on this session's final tree",
    "unverified": "nothing verified this session's final tree",
}


@dataclasses.dataclass(frozen=True, slots=True)
class MergePlan:
    """A validated, mutation-ready merge: everything `run_merge` needs after every guard passed.

    Attributes:
        layout: The run.
        manifest: Its manifest.
        run_branch: The branch or chain ref holding the work.
        target: The target branch.
        base: Where the run's commits start, as in `CommitsRef`.
        method: The merge method.
        identity: The committer identity.
        cfg: The effective config.
    """

    layout: sessions_layout.SessionLayout
    manifest: sessions_manifest.SessionManifest
    run_branch: str
    target: str
    base: str
    method: str
    identity: git_read.CommitIdentity
    cfg: config_model.Config


@dataclasses.dataclass(frozen=True, slots=True)
class CommitsRef:
    """The range of a session's commits, `base..head_ref`.

    Attributes:
        head_ref: The run branch, the hidden chain ref for a run with branch_per_run off,
            or "" when the session made no commits.
        reason: Why there is no ref; "" exactly when `head_ref` is one, so the branch verbs
            refuse on it while diff reads `head_ref`.
        base: The manifest's `base_sha`, or the empty tree for a session that started with no
            commit; "" without a ref.
    """

    head_ref: str
    reason: str
    base: str = ""


def commits_ref(cwd: pathlib.Path, manifest: sessions_manifest.SessionManifest) -> CommitsRef:
    """Return the range of the run's commits.

    Args:
        cwd: The repo.
        manifest: The run's manifest.

    Returns:
        The run branch while it covers the chain, else the chain ref; else the manifest's
        branch name while no chain exists (the verbs read its absence themselves: pruned,
        never cut, or a child's branch still in its clone); else the reason the run has no
        commits.
    """
    ref = wire.commits_ref(manifest, cwd)
    if (
        not ref
        and manifest.run_branch
        and ref_read.chain_tip(cwd, ref_read.chain_ref_for(manifest.session_id)) is None
    ):
        ref = manifest.run_branch
    if ref:
        return CommitsRef(ref, reason="", base=manifest.base_sha or tree_read.empty_tree(cwd))
    if manifest.parked is not None:
        # A parked run never started, so `base..HEAD` is the run it was parked behind.
        return CommitsRef(
            head_ref="", reason="this session was parked before it started, so it made no commits"
        )
    kind = kinds.SESSION_KINDS.get(manifest.mode)
    if kind is not None and not kind.edits:
        article = "an" if manifest.mode[:1] in "aeiou" else "a"
        return CommitsRef(
            head_ref="",
            reason=f"{article} {manifest.mode} does not write to the repo, so it made no commits",
        )
    return CommitsRef(head_ref="", reason="this session recorded no commits")


def chain_refusal(
    manifest: sessions_manifest.SessionManifest, *, allow_model: bool = False
) -> str | None:
    """Return why a session has no agent6 chain for the branch verbs to read, or None.

    Args:
        manifest: The session's manifest.
        allow_model: Permit a read-only comparison of a model-controlled run.

    Returns:
        The refusal for a group, whose children hold the commits, or for a run whose model
        managed git itself.
    """
    return None if allow_model else sessions_manifest.model_git_refusal(manifest, "sessions")


def not_mergeable_now(layout: sessions_layout.SessionLayout, session_id: str) -> str:
    """Return why the run's work is not for merging: a live worker, or an `/undo` took it back.

    The raw pid, not session_is_live: after session.stop the finalizer may still be at work.

    Args:
        layout: The run.
        session_id: The id the refusal names.

    Returns:
        The refusal, or "" when nothing blocks the merge.
    """
    if process.worker_is_alive(layout.session_dir):
        return (
            f"run {session_id!r} is still live; merging now would include only the"
            " commits so far (its later ones need another merge) and move your"
            " index while the worker still edits. Stop it first:\n"
            f"    agent6 stop {session_id}"
        )
    return listing.undone_refusal(session_id, session_log.scan_session_log(layout.logs_path))


def plan_merge(  # noqa: PLR0911
    cwd: pathlib.Path,
    layout: sessions_layout.SessionLayout,
    manifest: sessions_manifest.SessionManifest,
    into: str | None,
    method: str | None,
    *,
    config_paths: tuple[pathlib.Path, ...],
    reporter: app_reporter.Reporter,
    adopt: bool = True,
) -> MergePlan | int:
    """Validate everything a merge needs, moving nothing.

    Args:
        cwd: The repo.
        layout: The run.
        manifest: Its manifest.
        into: The target branch; None takes the branch the run was cut from.
        method: The merge method; None takes `git.merge_method`.
        config_paths: The `--config` files in command-line order, if any.
        reporter: Receives every refusal and note.
        adopt: Fetch the commits of a child whose parent died before it imported them.

    Returns:
        The plan, or the exit code of a reported refusal or an already-pruned merge.
        Every guard runs before `run_merge` mutates anything.
    """
    if refusal := chain_refusal(manifest) or not_mergeable_now(layout, manifest.session_id):
        reporter.refuse(refusal)
        return 2
    if lost := fork_worktrees.uncopied_commits(cwd, layout.session_dir, manifest):
        reporter.refuse(lost.text)
        return 2
    ref = commits_ref(cwd, manifest)
    if (stamp := resume_record.covering_stamp(cwd, manifest)) is not None and (
        not ref.head_ref or ref_read.chain_tip(cwd, ref.head_ref) is None
    ):
        already = "already " if stamp.commit else ""
        reporter.out(f"[agent6] {already}{stamp.description()} (run refs were pruned).")
        return 0
    if ref.reason:
        reporter.refuse(f"this session has no branch to merge ({ref.reason}).")
        return 2
    run_branch = ref.head_ref
    target = into or manifest.base_branch
    if not target or target == run_branch:
        reporter.refuse(
            "no base branch (the run started on a detached HEAD); pass --into <existing-branch>."
            if not target
            else f"target {target!r} is the run branch itself; pass --into <other-branch>."
        )
        return 2
    try:
        cfg = layer.load_effective(cwd, config_paths).config
    except validation.ConfigError as exc:
        reporter.error(f"{exc}")
        return 2
    # An orphaned child (its parent died before importing it) is adopted: fetched, then merged.
    try:
        adopted = worktrees.adopt_orphan_child(cwd, cfg, layout, manifest) if adopt else None
    except child_repo.ChildRepoError as exc:
        reporter.error(f"{exc}")
        return 2
    if adopted is not None:
        reporter.out(f"[agent6] {adopted}")
    # chain_tip resolves both shapes of head_ref: a branch name and the hidden chain ref.
    if ref_read.chain_tip(cwd, run_branch) is None:
        if ref_read.chain_tip(cwd, ref_read.chain_ref_for(manifest.session_id)) is None:
            # Not a failure: there is no work to merge.
            reporter.out("[agent6] nothing to merge: this session committed nothing.")
            return 0
        reporter.error(
            f"run ref {run_branch!r} no longer exists; its commits survive at"
            f" {ref_read.chain_ref_for(manifest.session_id)}."
        )
        return 2
    if ref_read.target_tip(cwd, target) is None:
        reporter.refuse(f"target branch {target!r} does not exist; pass --into <existing-branch>.")
        return 2
    identity = merge.commit_identity(cfg, layout.session_dir, manifest)
    try:
        git_read.verify_git_identity(cwd, identity)  # refuse cleanly before mutating anything
    except errors.GitError as exc:
        reporter.error(f"{exc}")
        return 2
    return MergePlan(
        layout=layout,
        manifest=manifest,
        run_branch=run_branch,
        target=target,
        base=ref.base,
        method=method or cfg.git.merge_method,
        identity=identity,
        cfg=cfg,
    )


def manual_merge_cmd(cwd: pathlib.Path, plan: MergePlan, outcome: merge.MergeOutcome) -> str:
    """Return the by-hand merge for a plumbing conflict, from the checkout as it is.

    Git refuses to merge over modified tracked files, and a finished run leaves its work in
    the tree until merged, so a dirty tree is stashed first; a checkout on another branch
    moves to the target.

    Args:
        cwd: The repo.
        plan: The merge that conflicted.
        outcome: The conflict.

    Returns:
        The git commands, joined by `&&`.
    """
    steps: list[str] = []
    with contextlib.suppress(errors.GitError):
        st = status_read.status(cwd)
        if st.modified_count:
            steps.append("git stash")
        if st.branch != plan.target:
            steps.append(f"git checkout {plan.target}")
    # A manual `tasks` merge is one squash: the task ranges need the chain.
    squash = plan.method in ("squash", "tasks")
    steps.append(merge.by_hand_command(plan.run_branch, outcome, squash=squash))
    return " && ".join(steps)


@dataclasses.dataclass(frozen=True, slots=True)
class MergeEnd:
    """How a merge ended.

    Attributes:
        code: The exit code: 0 merged or nothing to merge, 1 a conflict or a failed merge,
            2 a refusal.
        resolve_with: The branch `agent6 resume <id> --merge` merges into the run's work after
            a conflict, for a run with a worktree of its own; "" otherwise.
    """

    code: int
    resolve_with: str = ""


def _report_failure(
    cwd: pathlib.Path,
    plan: MergePlan,
    outcome: merge.MergeOutcome,
    reporter: app_reporter.Reporter,
) -> MergeEnd | None:
    """Say why a merge was refused or conflicts, at the merge and in its preview.

    Args:
        cwd: The repo.
        plan: The merge.
        outcome: What it came to.
        reporter: Receives the reason.

    Returns:
        How the merge ended; None for one that went through.
    """
    if outcome.status == "error":
        reporter.error(f"{outcome.error}")
        return MergeEnd(1)
    if outcome.status != "conflict":
        return None
    worktree = plan.manifest.worktree is not None
    advice = (
        "Resolve them in the session's own worktree:\n"
        f"    agent6 resume {plan.layout.session_id} --merge {plan.target}\n"
        "Or by hand:\n"
        if worktree
        else "Resolve them by hand:\n"
    )
    reporter.err(
        f"CONFLICT: merging {plan.run_branch} into {plan.target} hit conflicts in "
        f"{', '.join(outcome.conflicts)}. Your checkout is untouched (no partial merge).\n"
        f"{advice}    {manual_merge_cmd(cwd, plan, outcome)}"
    )
    return MergeEnd(1, resolve_with=plan.target if worktree else "")


def run_merge(
    cwd: pathlib.Path,
    layout: sessions_layout.SessionLayout,
    manifest: sessions_manifest.SessionManifest,
    *,
    method: str | None,
    into: str | None,
    message: str | None,
    config_paths: tuple[pathlib.Path, ...],
    reporter: app_reporter.Reporter,
    titles: Sequence[str] = (),
) -> MergeEnd:
    """Merge a run's work into the target branch with the chosen method.

    Ref plumbing only: the checkout, index and worktree are never the medium, so a worktree
    still carrying the run's work is no obstacle.

    Args:
        cwd: The repo.
        layout: The run.
        manifest: Its manifest.
        method: The merge method; None takes `git.merge_method`.
        into: The target branch; None takes the branch the run was cut from.
        message: The merge commit message; None takes the default.
        config_paths: The `--config` files in command-line order, if any.
        reporter: Receives every line the merge says.
        titles: The operator's title for each commit, in order, "" to keep the commit's own;
            empty for none.

    Returns:
        How the merge ended.
    """
    plan = plan_merge(
        cwd, layout, manifest, into, method, config_paths=config_paths, reporter=reporter
    )
    if not isinstance(plan, int):
        if message is not None and plan.method == "ff_only":
            reporter.refuse(
                "merge method ff_only makes no commit, so -m has nothing to set; drop -m, or pass"
                " --method merge, squash or tasks."
            )
            plan = 2
        elif not tree_read.list_run_commits(cwd, plan.base, plan.run_branch):
            # A success line here would be indistinguishable from a real merge.
            reporter.out(f"[agent6] nothing to merge: run branch {plan.run_branch} has no commits.")
            plan = 0
    if isinstance(plan, int):
        if plan == 0 and (refusal := merge.titles_refusal(titles, 0)):
            reporter.error(refusal)
            return MergeEnd(1)
        return MergeEnd(plan)
    # A red or missing gate warns the operator but does not block the merge.
    if unverified := UNVERIFIED_WARNINGS.get(
        session_log.scan_session_log(plan.layout.logs_path).gate_word()
    ):
        reporter.note(f"warning: {unverified}; merging it.")
    outcome = merge.execute_merge(
        cwd,
        layout=plan.layout,
        manifest=plan.manifest,
        run_branch=plan.run_branch,
        target=plan.target,
        method=plan.method,
        message=message,
        cfg=plan.cfg,
        identity=plan.identity,
        warn=reporter.note,
        titles=titles,
    )
    if (failed := _report_failure(cwd, plan, outcome, reporter)) is not None:
        return failed
    note = (
        f"\n  (merge record could not be written: {outcome.stamp_error};"
        " `sessions prune` will call this branch unmerged)"
        if outcome.stamp_error
        else ""
    )
    if outcome.status == "noop":
        reporter.out(
            f"[agent6] {merge.noop_merge_line(plan.run_branch, plan.target, outcome)}.{note}"
        )
        return MergeEnd(0)
    reporter.out(
        f"[agent6] merged {plan.run_branch} into {plan.target} "
        f"({plan.method}) -> {outcome.merged_sha[:12]}{note}"
    )
    if kept := merge.left_behind_line(plan.target, outcome):
        reporter.out(f"[agent6] {kept}")
    if same := same_paths_note(cwd, plan.layout.session_dir):
        reporter.out(f"[agent6] {same}")
    return MergeEnd(0)


def merge_session_dir(
    cwd: pathlib.Path,
    session_dir: pathlib.Path,
    *,
    method: str | None,
    config_paths: tuple[pathlib.Path, ...],
    titles: Sequence[str] = (),
) -> tuple[MergeEnd, str]:
    """Merge the session in a directory, for a front-end with no terminal of its own.

    Args:
        cwd: The repo.
        session_dir: The session's directory.
        method: The merge method; None takes `git.merge_method`.
        config_paths: The `--config` files in command-line order, if any.
        titles: The operator's title for each commit `merge_preview` listed, "" to keep the
            commit's own; empty for none.

    Returns:
        How the merge ended, and every line it said, in order.
    """
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    manifest = _read_manifest(session_dir, reporter)
    if manifest is None:
        return MergeEnd(2), "\n".join(said)
    end = run_merge(
        cwd,
        sessions_layout.layout_of(session_dir),
        manifest,
        method=method,
        into=None,
        message=None,
        config_paths=config_paths,
        reporter=reporter,
        titles=titles,
    )
    return end, "\n".join(said)


def _read_manifest(
    session_dir: pathlib.Path, reporter: app_reporter.Reporter
) -> sessions_manifest.SessionManifest | None:
    """Return the session's manifest, or None after saying why it cannot be read."""
    try:
        return sessions_manifest.read_manifest(session_dir)
    except sessions_manifest.ManifestError as exc:
        reporter.error(f"could not read manifest: {exc}")
        return None


@dataclasses.dataclass(frozen=True, slots=True)
class MergePreview:
    """What `merge_session_dir` would do, for a dialog to say before the merge.

    Attributes:
        titles: The title of each commit, in order, None where a model writes it at the merge;
            empty for a merge that writes no commit or cannot happen.
        refusal: Why the merge cannot happen, in the merge's words without the mark of a refusal;
            None when it can, and when there is nothing to merge.
        resolve_with: As in `MergeEnd`.
    """

    titles: tuple[str | None, ...] = ()
    refusal: str | None = None
    resolve_with: str = ""


def merge_preview(
    cwd: pathlib.Path, session_dir: pathlib.Path, *, config_paths: tuple[pathlib.Path, ...]
) -> MergePreview:
    """Return what a merge of the session would write, or why it cannot happen.

    It makes the merge's own checks and merges the trees, calls no model and moves nothing.
    What only the merge can meet, such as a writer that takes the session meanwhile, is not in it.

    Args:
        cwd: The repo.
        session_dir: The session's directory.
        config_paths: The `--config` files in command-line order, if any.

    Returns:
        The preview.

    Raises:
        GitError: git could not read the repository.
    """
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    manifest = _read_manifest(session_dir, reporter)
    if manifest is None:
        return MergePreview(refusal="\n".join(said))
    plan = plan_merge(
        cwd,
        sessions_layout.layout_of(session_dir),
        manifest,
        None,
        None,
        config_paths=config_paths,
        reporter=reporter,
        adopt=False,
    )
    if isinstance(plan, int):
        # The dialog's title says already that the merge cannot happen.
        why = "\n".join(line.removeprefix("REFUSING: ") for line in said)
        return MergePreview(refusal=why if plan else None)
    if not tree_read.list_run_commits(cwd, plan.base, plan.run_branch):
        return MergePreview()
    titles = merge.merge_titles(
        cwd,
        layout=plan.layout,
        manifest=plan.manifest,
        run_branch=plan.run_branch,
        target=plan.target,
        method=plan.method,
        cfg=plan.cfg,
    )
    if not isinstance(titles, merge.MergeOutcome):
        return MergePreview(titles)
    end = _report_failure(cwd, plan, titles, reporter)
    return MergePreview(
        refusal="\n".join(said), resolve_with=end.resolve_with if end is not None else ""
    )


def same_paths_note(cwd: pathlib.Path, session_dir: pathlib.Path) -> str:
    """Name the unmerged runs that changed paths this run changed.

    The merge command prints it after merging. Front-ends show it before confirmation.

    Args:
        cwd: The repo.
        session_dir: The run's directory.

    Returns:
        Up to four runs and their first shared paths. A warning names unreadable
        dispatch records. An empty note means there is nothing to report.
    """
    try:
        manifest = sessions_manifest.read_manifest(session_dir)
    except sessions_manifest.ManifestError:
        return ""
    ref = commits_ref(cwd, manifest)
    if not ref.head_ref:
        return ""
    overlap = listing.same_path_runs(cwd, session_dir, ref.base, ref.head_ref)
    runs = overlap.shared
    named = [
        f"{run} ({terminal.printable_name(shared[0])}"
        + (f" and {len(shared) - 1} more)" if len(shared) > 1 else ")")
        for run, shared in list(runs.items())[:4]
    ]
    more = f", and {len(runs) - len(named)} more" if len(runs) > len(named) else ""
    lines: list[str] = []
    if named:
        lines.append(
            f"unmerged sessions that changed some of the same paths: {', '.join(named)}{more}"
        )
    if overlap.unreadable:
        ids = ", ".join(terminal.printable_name(identity) for identity in overlap.unreadable)
        lines.append(f"Rank exclusions may be incomplete. Unreadable dispatch records: {ids}")
    return "\n".join(lines)
