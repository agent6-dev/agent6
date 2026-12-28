# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Find and reopen the session record and check its snapshot against the checkout."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import pathlib
import shutil

from agent6 import __version__, directive, errors, json_shape, kinds, operator_input, task_text
from agent6.app import (
    fork_worktrees,
    preflight,
    resume_chain,
    resume_questions,
)
from agent6.app import reporter as app_reporter
from agent6.app.parallel import launch as child_launch
from agent6.app.parallel import resume as child_resume
from agent6.app.session import prepare as session_prepare
from agent6.config import model as config_model
from agent6.graph import storage
from agent6.harness import loop_conversation, loop_snapshot
from agent6.sessions import child_dispatch, id, ipc, ipc_requests, ipc_steer
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs.git import ref_read, worktree_ops
from agent6.viewmodel import format, listing
from agent6.viewmodel.session import log as session_log


def resumable_bucket_dirs(state_dir: pathlib.Path) -> list[pathlib.Path]:
    """List the bucket dirs holding sessions `agent6 resume` can pick up.

    Args:
        state_dir: The repo's state directory.

    Returns:
        One dir per resumable session kind.
    """
    return [
        sessions_layout.bucket_dir(state_dir, kinds.session_bucket(kind.name))
        for kind in kinds.SESSION_KINDS.values()
        if kind.resumable
    ]


def changed_driver(cfg: config_model.Config, record: sessions_manifest.SessionManifest) -> str:
    """Return the note of a driver whose role or model is not the recorded one, or "".

    Args:
        cfg: The config the next execution runs under.
        record: The manifest of the session it continues, or of a fork's source.

    Returns:
        The driver and the recorded one, each as `MODEL (ROLE)`; the mode's own role is left out.
    """
    own = kinds.session_kind(record.mode).role
    recorded, driver = record.models.driver, cfg.models.resolve(own)
    if recorded is None or driver is None:
        return ""
    role = cfg.models.driver_role(own)
    was = format.format_driver(f"{recorded.provider}/{recorded.model}", record.picked_role)
    now = format.format_driver(f"{driver.provider}/{driver.model}", role if role != own else "")
    return f"resuming with {now}; recorded: {was}" if now != was else ""


def covering_stamp(
    repo: pathlib.Path, manifest: sessions_manifest.SessionManifest
) -> sessions_manifest.MergeStamp | None:
    """Return the merge stamp when it covers every commit the run made.

    A resumed run commits past its stamp, and no merge covers those commits.

    Args:
        repo: The repository.
        manifest: The session's manifest.

    Returns:
        The stamp, or None when it covers less than the chain.
    """
    stamp = manifest.merged
    if stamp is None or not stamp.into:
        return None
    holds = ref_read.merge_stamp_holds(
        repo, manifest.session_id, manifest.run_branch or "", stamp.tip
    )
    return stamp if holds else None


def commits_note(repo: pathlib.Path, manifest: sessions_manifest.SessionManifest) -> str:
    """Say where a session's commits are, for a refusal that points at them.

    Args:
        repo: The repository.
        manifest: The session's manifest.

    Returns:
        The run branch, the merge that included them, the chain ref, or "it recorded
        no commits".
    """
    if manifest.run_branch and ref_read.branch_exists(repo, manifest.run_branch):
        return f"its commits are on {manifest.run_branch}"
    stamp = covering_stamp(repo, manifest)
    if stamp is not None:
        return f"its commits are {stamp.description()}"
    chain = ref_read.chain_ref_for(manifest.session_id)
    if ref_read.chain_tip(repo, chain) is not None:
        return f"its commits are on {chain}"
    return "it recorded no commits"


def snapshot_head_mismatch(
    snapshot_path: pathlib.Path, repo_root: pathlib.Path, *, chain_ref: str
) -> tuple[str, str] | None:
    """Detect a chain tip that diverged from the run's last snapshot.

    Forward movement on the same line is the run's own per-turn commits and
    resumes cleanly; only a tip that is not a descendant of the snapshot head
    counts. Committed history only. A snapshot with no recorded head, a corrupt
    snapshot or an unborn ref is skipped.

    Args:
        snapshot_path: The run's snapshot.
        repo_root: The checkout.
        chain_ref: The chain ref resume commits on top of.

    Returns:
        `(snapshot head, resume-onto head)` on divergence, else None.
    """
    snap_head = ""
    with contextlib.suppress(OSError, ValueError):
        loaded: object = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if json_shape.is_object(loaded):
            # A raw peek that must not raise; the key is `SessionSnapshot.head_sha`.
            snap_head = str(loaded.get("head_sha") or "")
    if not snap_head:
        return None
    try:
        current_head = ref_read.chain_tip(repo_root, chain_ref)
    except errors.GitError:
        return None
    if current_head is None or current_head == snap_head:
        return None
    if ref_read.is_ancestor(repo_root, snap_head, current_head):
        # The tip moved forward on the same line: the run's own commits.
        return None
    return (snap_head, current_head)


@dataclasses.dataclass(frozen=True, slots=True)
class ResumeTarget:
    """The session a resume found, and what its manifest settles before any lock.

    Attributes:
        repo: The repository the resume was started in.
        state: The state directory the execution runs with: the repository's, or the clone's
            of a continued child.
        layout: The session's directory layout.
        manifest: The session's manifest, as read before the resume touched anything.
        mode: The session mode.
        driver: What drives this execution: the `--model` selector, else the recorded driver.
        cwd: The checkout: the session's worktree, else the repository.
    """

    repo: pathlib.Path
    state: pathlib.Path
    layout: sessions_layout.SessionLayout
    manifest: sessions_manifest.SessionManifest
    mode: kinds.ResumableMode
    driver: str | kinds.SessionDriver
    cwd: pathlib.Path

    @property
    def role(self) -> kinds.BuiltinRole:
        """The role that drives the session's mode."""
        return kinds.session_kind(self.mode).role

    @property
    def snapshot_path(self) -> pathlib.Path:
        """Where the loop keeps the session's rolling snapshot."""
        return self.layout.session_dir / "loop_state.json"


def find_resume(
    repo: pathlib.Path,
    session_id: str,
    *,
    allow_task: bool = False,
    steer: str,
    model: str,
    reporter: app_reporter.Reporter,
) -> ResumeTarget:
    """Find the session and refuse one this resume cannot continue, before any lock.

    Args:
        repo: The repository the resume was started in.
        session_id: The session's id or prefix.
        allow_task: Whether this surface accepts `/task` on resume.
        steer: The `--steer` text.
        model: The `--model` value.
        reporter: Receives the refusal.

    Returns:
        The session and what its manifest settles.

    Raises:
        preflight.SessionRefusedError: The steer, the id, the manifest, a damaged stop
            record, the child authority or the worktree refused.
    """
    launch = child_launch.read()
    # A continued child writes to its bound record but executes with its clone's state.
    record, state = session_prepare.record_dirs(
        repo, launch if launch is not None and launch.continuation else None, reporter=reporter
    )
    # One resolver across buckets: a runs/-only fallback would pick a run over an ask.
    try:
        layout = id.resolve_session(record, session_id)
    except id.SessionIdError as exc:
        reporter.error((exc.no_match and id.live_elsewhere(session_id)) or str(exc))
        raise preflight.SessionRefusedError(2) from exc
    # The manifest first: clearing state before it would clobber a session resume refuses.
    try:
        manifest = sessions_manifest.read_manifest(layout.session_dir)
        mode = manifest.session_mode()
    except sessions_manifest.ManifestError as exc:
        reporter.error(f"cannot resume {layout.session_id}: {exc}")
        raise preflight.SessionRefusedError(2) from exc
    if problem := directive.steer_problem(steer, "next" if allow_task else "acp", mode):
        reporter.error(problem)
        raise preflight.SessionRefusedError(2)
    # The execution's first stop check reads the record: a damaged one would end it as a crash.
    try:
        ipc.read_stop_request(layout.session_dir)
    except ipc.DamagedStopError as exc:
        reporter.error(exc.remedy)
        raise preflight.SessionRefusedError(2) from exc
    # A parked run has not started yet. Only a run with an opening job can take a task.
    if (
        allow_task
        and (mode != "run" or manifest.parked is not None)
        and directive.parse_task(steer)
    ):
        reporter.error("/task is a composer command, not an instruction")
        raise preflight.SessionRefusedError(2)
    owned_child = child_resume.authorized(launch, manifest, session_id=layout.session_id, root=repo)
    if launch is not None and launch.continuation and not owned_child:
        reporter.refuse("the private launch does not authorize this child continuation")
        raise preflight.SessionRefusedError(2)
    if manifest.parallel is not None and not owned_child:
        reporter.refuse(listing.manifest_resume_blocker(manifest, layout.session_id))
        raise preflight.SessionRefusedError(2)
    cwd = launch.worktree if owned_child and launch is not None else manifest.worktree or repo
    require_worktree(repo, layout.session_id, manifest, reporter=reporter)
    return ResumeTarget(
        repo=repo,
        state=state,
        layout=layout,
        manifest=manifest,
        mode=mode,
        # A resume keeps the recorded role and model unless it names its own.
        driver=model or manifest.recorded_driver,
        cwd=cwd,
    )


def require_worktree(
    repo: pathlib.Path,
    session_id: str,
    manifest: sessions_manifest.SessionManifest,
    *,
    reporter: app_reporter.Reporter,
) -> None:
    """Refuse a session whose recorded worktree is gone or cannot be jailed.

    Args:
        repo: The repository, where the refusal looks for the session's commits.
        session_id: The session's id.
        manifest: The session's manifest.
        reporter: Receives the refusal.

    Raises:
        preflight.SessionRefusedError: The worktree is missing, or the manifest names no
            repository git dir for a linked one.
    """
    if missing := sessions_manifest.worktree_blocker(manifest.worktree):
        reporter.refuse(
            f"cannot resume {session_id}: {missing}; {commits_note(repo, manifest)};"
            f" `agent6 fork {session_id}` continues it in a new worktree."
        )
        raise preflight.SessionRefusedError(2)
    if (
        manifest.worktree is not None
        and manifest.worktree_git_dir is None
        and not fork_worktrees.is_clone(manifest.worktree)
    ):
        reporter.refuse(
            f"cannot resume {session_id}: its manifest names a worktree but not the repository"
            f" git dir it points into, so its jail cannot grant one; `agent6 fork {session_id}`"
            " continues its commits in a new worktree."
        )
        raise preflight.SessionRefusedError(2)


def _refs_into_clone(target: ResumeTarget) -> str:
    """Bring the session's refs from the repository into its clone.

    They are the record between executions: a fork's seed, a merge. A clone whose chain goes on
    from the repository's holds commits that no copy took, so it keeps its chain, and its branch
    unless the repository's has a commit of the operator's.

    Args:
        target: The session, in a clone.

    Returns:
        Why git refused, "" when it did not.
    """
    clone, manifest = target.cwd, target.manifest
    chain = ref_read.chain_ref_for(target.layout.session_id)
    branch = manifest.run_branch or None
    try:
        copied, tip = ref_read.chain_tip(target.repo, chain), ref_read.chain_tip(clone, chain)
        ahead = (
            manifest.git_control != "model"
            and copied is not None
            and tip not in (None, copied)
            and ref_read.is_ancestor(clone, copied, chain)
        )
        if ahead:
            held = ref_read.branch_tip_sha(target.repo, branch) if branch else None
            if held is None or ref_read.is_ancestor(clone, held, chain):
                return ""
        # The repository is the sender, as it was when the clone was made.
        return worktree_ops.mirror_session(
            clone, target.repo, None if ahead else chain, branch, sender=None
        )
    except errors.GitError as exc:
        return str(exc)


def reopen_record(
    target: ResumeTarget, *, steer: str, merge_from: str, reporter: app_reporter.Reporter
) -> session_log.LogScan:
    """Bring the record up to date under the writer lock, and read how the session ended.

    Args:
        target: The session.
        steer: The `--steer` text.
        merge_from: The `--merge` branch.
        reporter: Receives the refusal.

    Returns:
        The scan of the journal.

    Raises:
        preflight.SessionRefusedError: The clone lacks the run's commits, or the session
            has nothing to resume.
    """
    layout, session_id = target.layout, target.layout.session_id
    if fork_worktrees.mirror_origin(target.repo, target.cwd) is not None and (
        refused := _refs_into_clone(target)
    ):
        reporter.error(
            f"cannot resume {session_id}: its worktree {target.cwd} has no copy of its"
            f" commits and git could not fetch them: {refused}"
        )
        raise preflight.SessionRefusedError(1)
    scan = session_log.scan_session_log(layout.logs_path)
    new_work = listing.needs_new_work(
        finished=scan.finished,
        stop_reason=scan.stop_reason,
        verification=scan.verification,
        session_dir=layout.session_dir,
    )
    if refusal := listing.undone_refusal(session_id, scan):
        # The fork is the continuation; resuming here would redo the taken-back edit.
        reporter.refuse(refusal)
        raise preflight.SessionRefusedError(2)
    if not steer.strip() and not merge_from and new_work:
        reporter.refuse(listing.needs_new_work_refusal(session_id))
        raise preflight.SessionRefusedError(2)
    return scan


def reset_bridge(target: ResumeTarget, *, started_at: float) -> resume_questions.CarriedQuestions:
    """Keep unread instructions and pending questions across executions.

    Args:
        target: The session.
        started_at: The instant this execution began; the stale-state clear keeps bridge
            markers written since.

    Returns:
        The questions the journal carries over.
    """
    layout = target.layout
    carried = resume_questions.carried_questions(layout.logs_path)
    # Approval answers belong to one execution.
    ipc_steer.clear_pending_answers(
        layout.session_dir,
        started_at=started_at,
        keep_questions=[request.id for request in carried.pending],
        keep_steer=True,
    )
    return carried


def queue_resume_steer(
    layout: sessions_layout.SessionLayout,
    steer: str,
    *,
    allow_task: bool,
    reporter: app_reporter.Reporter,
) -> None:
    """Queue the operator's follow-up once the resume passes its preflight.

    Args:
        layout: The session's directory layout.
        steer: The `--steer` text.
        allow_task: Whether this surface accepts `/task` on resume.
        reporter: Receives the refusal.

    Raises:
        preflight.SessionRefusedError: The steer could not be written.
    """
    # The steer as a front-end recorded it before it launched the resume: its images and its id.
    launch = ipc_steer.take_launch_input(layout.session_dir, steer, follow_up=True)
    if allow_task and (task := directive.parse_task(steer)):
        try:
            ipc_requests.queue_request(layout.session_dir, "task", task)
        except OSError as exc:
            reporter.error(f"could not queue the task: {exc}")
            raise preflight.SessionRefusedError(2) from exc
        return
    if steer.strip() and not ipc_steer.submit_steer(
        layout.session_dir, steer, images=launch.images, message_id=launch.message_id
    ):
        reporter.error("could not write the initial steer request")
        raise preflight.SessionRefusedError(2)


def new_opening(
    target: ResumeTarget,
    snapshot: loop_snapshot.SessionSnapshot,
    steer: str,
    *,
    merge_from: str,
) -> str | None:
    """Return the task of a session whose first message `/undo` took back, once a text replaces it.

    What the first start put around its words stays around the new ones: a skill, a seed or a
    file before them, the plan to execute after them.

    Args:
        target: The session.
        snapshot: The run's last snapshot, which holds the message taken back.
        steer: The `--steer` text.
        merge_from: The `--merge` branch.

    Returns:
        The composed task; None for a resume that goes on from the snapshot. That is one without a
        text, with a slash command or `--merge`, of a review, or of more tasks than the first.
    """
    manifest = target.manifest
    if (
        not manifest.opening_undone
        or not steer.strip()
        or steer.lstrip().startswith("/")
        or merge_from
        or manifest.review is not None
        or len(storage.load_graph(target.layout)) > 1
    ):
        return None
    composed = snapshot.original_task
    words = snapshot.operator_task or task_text.operator_task_text(composed)
    if composed.endswith(words):
        return composed.removesuffix(words) + steer
    # `from_plan_task` puts the plan after the words of a run that typed none.
    plan = "\n\n<plan id="
    before, found, rest = composed.partition(words + plan)
    return before + steer + plan + rest if found else steer


def drop_opening(
    target: ResumeTarget, snapshot: loop_snapshot.SessionSnapshot, steer: str
) -> tuple[operator_input.ImageRef, ...]:
    """Hand the new first message to the start, then delete the state that holds the undone one.

    Args:
        target: The session.
        snapshot: The run's last snapshot, which names the images of the message taken back.
        steer: The `--steer` text.

    Returns:
        The images of the message taken back whose labels stand in `steer`, each image once; an
        image that the launch record of the new message names is left out.
    """
    layout = target.layout
    # A front-end recorded the message as a steer; a start takes its images and its id as a task's.
    launch = ipc_steer.take_launch_input(layout.session_dir, steer, follow_up=True)
    if launch.images or launch.message_id:
        ipc_steer.write_launch_input(layout.session_dir, launch)
    recorded = {image.sha256 for image in launch.images}
    # Returned, not recorded: no record's text equals words with a label inside a sentence.
    kept = {
        image.sha256: image
        for image in loop_conversation.referenced_images(snapshot.messages)
        if f"[{image.label()}]" in steer and image.sha256 not in recorded
    }
    with contextlib.suppress(FileNotFoundError):
        shutil.rmtree(layout.graph_dir)
    # The snapshot goes last: without it nothing resumes the session until its new first turn.
    for path in (
        layout.journal_path,
        layout.cursor_path,
        layout.checkpoint_path(0),
        target.snapshot_path,
    ):
        path.unlink(missing_ok=True)
    return tuple(kept.values())


def _older_shape(target: ResumeTarget, what: str, fields: str) -> str:
    """Return the refusal of a saved file that another agent6 version wrote, or "".

    Args:
        target: The session, whose manifest names the agent6 that wrote its files.
        what: What the file is.
        fields: The fields that this agent6 does not read; "" when the file failed otherwise.

    Returns:
        The refusal; "" for a file of this version, which is damaged, and for one whose manifest
        names no version.
    """
    writer = target.manifest.agent6_version
    if not fields or writer in ("", __version__):
        return ""
    return (
        f"{target.layout.session_id} cannot be resumed: its {what} was written by agent6"
        f" {writer} in a shape this agent6 does not read ({fields}). Start a new run."
    )


def read_snapshot(
    target: ResumeTarget, *, reporter: app_reporter.Reporter
) -> loop_snapshot.SessionSnapshot:
    """Read the snapshot the resume continues from, before anything is touched.

    Args:
        target: The session.
        reporter: Receives the refusal.

    Returns:
        The snapshot.

    Raises:
        preflight.SessionRefusedError: The session wrote no snapshot, the checkout is no git
            repository, or the snapshot or a dispatch record is unreadable.
    """
    layout, session_id = target.layout, target.layout.session_id
    if target.manifest.worktree is not None:
        reporter.note(f"working in the worktree {target.cwd}")
    if not target.snapshot_path.is_file():
        reporter.refuse(
            f"{session_id} has no resume snapshot, so there is nothing to resume."
            " Start the task again with a new run."
        )
        raise preflight.SessionRefusedError(2)
    # An ask is read-only and may run outside a git repo, so it skips the git preflight.
    # The no-repo guard runs before any git-touching check.
    if target.mode != "ask" and not preflight.require_git_repo(target.cwd, reporter=reporter):
        raise preflight.SessionRefusedError(2)
    # An unreadable or outdated snapshot refuses here, before anything is touched.
    try:
        snapshot = loop_snapshot.load_session_snapshot(target.snapshot_path)
    except (ValueError, OSError) as exc:
        fields = exc.fields if isinstance(exc, loop_snapshot.SnapshotShapeError) else ()
        said = _older_shape(target, "run-state snapshot", ", ".join(fields))
        reporter.error(said or str(exc))
        raise preflight.SessionRefusedError(1) from exc
    # The loop settles children from these records at every turn boundary.
    try:
        child_dispatch.read_records(layout.session_dir)
    except child_dispatch.DispatchRecordError as exc:
        reporter.error(
            _older_shape(target, "dispatch record", exc.field)
            or f"{session_id} cannot be resumed: a dispatch record is unreadable."
            f" Start a new run.\n{exc}"
        )
        raise preflight.SessionRefusedError(1) from exc
    return snapshot


def check_chain(
    target: ResumeTarget, *, force: bool, reporter: app_reporter.Reporter
) -> resume_chain.MergedStart | None:
    """Refuse a chain that left the snapshot, unless `--force` overrides.

    Args:
        target: The session.
        force: Whether to resume onto a chain that diverged, or past a branch off it.
        reporter: Receives the guard's lines and the refusal.

    Returns:
        Where a merged run continues from; None when its chain continues as it is.

    Raises:
        preflight.SessionRefusedError: The chain diverged from the snapshot, the run branch
            left the chain, or git could not read the checkout.
    """
    cwd, manifest, session_id = target.cwd, target.manifest, target.layout.session_id
    # A rewritten chain ref would leave the model reasoning about a changed record.
    mismatch = (
        snapshot_head_mismatch(
            target.snapshot_path, cwd, chain_ref=ref_read.chain_ref_for(session_id)
        )
        if target.mode != "ask"
        else None
    )
    if mismatch is not None:
        snap_head, onto_head = mismatch
        reporter.err("GUARD: the code this run would resume onto diverged from its last snapshot.")
        reporter.err(f"  snapshot head: {snap_head}")
        reporter.err(f"  resume onto:   {onto_head}")
        if not force:
            reporter.err("REFUSING to resume. Re-run with --force to override.")
            raise preflight.SessionRefusedError(2)
    # A merged run can continue from HEAD. Otherwise, check for commits off the chain.
    if target.mode != "run":
        return None
    try:
        merged = resume_chain.merged_start(cwd, manifest)
        off = None if merged else resume_chain.branch_off_the_chain(cwd, manifest)
    except errors.GitError as exc:
        reporter.error(str(exc))
        raise preflight.SessionRefusedError(2) from exc
    if off is None:
        return merged
    branch, branch_tip, ahead = off
    if not force:
        reporter.refuse(resume_chain.off_chain_refusal(session_id, branch, branch_tip, ahead=ahead))
        raise preflight.SessionRefusedError(2)
    reporter.note(f"continuing on the chain; {branch} stays at {branch_tip[:12]}, off the run")
    return merged
