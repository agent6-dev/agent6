# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Rewind a session for `/undo`: fork it at the checkpoint before its last message.

The fork keeps the undone session's checkout, where every tracked path the session changed
since the checkpoint is put back to its content there. Nothing is lost: the tree as it stands
is committed onto the undone session's ref first, so the later commits stay there. The
operator's edits since the session ended, their untracked-at-start files, HEAD and the index
are left alone.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pathlib

from agent6 import errors, grammar, task_text, terminal
from agent6 import paths as agent6_paths
from agent6.app import fork, fork_worktrees, resume_record
from agent6.app import reporter as app_reporter
from agent6.app.session import setup as session_setup
from agent6.config import layer, validation
from agent6.config import model as config_model
from agent6.graph import storage
from agent6.harness import loop_snapshot
from agent6.sessions import event_log, journal, lock, process
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs.git import index_ops, merge_ops, ref_read, status_read, tree_read
from agent6.vcs.git import ops as git_ops
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from agent6.viewmodel import listing
from agent6.viewmodel.session import log as session_log


@dataclasses.dataclass(frozen=True, slots=True)
class _Checkpoint:
    """Locate a checkpoint.

    Attributes:
        session_id: The session holding it.
        at_turn: The file it sits in, what `fork --at-turn` addresses.
        turn: The turn its conversation stands before, the number every surface prints; a
            fork's seed differs, file 0 holding its source's turn N.
    """

    session_id: str
    at_turn: int
    turn: int


@dataclasses.dataclass(frozen=True, slots=True)
class UndoTarget:
    """Say where `/undo` forks a session.

    Attributes:
        source_session_id: The session holding the checkpoint: itself or a fork ancestor.
        at_turn: The checkpoint file.
        turn: The turn the checkpoint stands before.
        undone_text: The message taken back, refilled into the composer.
        opening: Whether that message is the session's first, with no turn before the checkpoint.
    """

    source_session_id: str
    at_turn: int
    turn: int
    undone_text: str
    opening: bool


def _snapshot_at(
    layout: sessions_layout.SessionLayout, at_turn: int
) -> loop_snapshot.SessionSnapshot | None:
    """Return the checkpoint in the file, or None when it is unreadable."""
    try:
        return loop_snapshot.load_session_snapshot(layout.checkpoint_path(at_turn))
    except (OSError, ValueError):
        return None


def undo_target(  # noqa: PLR0911 - each refusal names its own reason
    src: sessions_layout.SessionLayout,
    *,
    user_task: str | None = None,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> UndoTarget | None:
    """Resolve the checkpoint `/undo` forks a session at.

    The newest checkpoint, in the session or up its fork lineage, whose conversation ends
    before the last operator message. With only the opening task, the earliest checkpoint.

    Args:
        src: The session to undo.
        user_task: The manifest's opening message, clipped, for a checkpoint without the words.
        reporter: Where a refusal is printed.

    Returns:
        The target, or None with the reason printed.
    """
    turns = sorted(storage.list_checkpoint_turns(src))
    if not turns:
        reporter.err(f"nothing to undo: {src.session_id} has no checkpoints.")
        return None
    newest = turns[-1]
    try:
        snap = loop_snapshot.load_session_snapshot(src.checkpoint_path(newest))
    except (OSError, ValueError) as exc:
        reporter.error(f"cannot read checkpoint {newest} of {src.session_id}: {exc}")
        return None
    count, last_text = snap.last_steer
    if not count:
        if len(turns) < 2:
            reporter.err(f"nothing to undo: {src.session_id} is at its opening message.")
            return None
        first = _snapshot_at(src, turns[0])
        if first is None:
            reporter.error(f"cannot read checkpoint {turns[0]} of {src.session_id}.")
            return None
        words = snap.operator_task or user_task or task_text.operator_task_text(snap.original_task)
        return UndoTarget(
            src.session_id, turns[0], first.next_turn, words, opening=first.next_turn == 1
        )
    target = _newest_checkpoint_below(src, count)
    if target is None:
        reporter.err(f"nothing to undo: no state before the last message of {src.session_id}.")
        return None
    return UndoTarget(target.session_id, target.at_turn, target.turn, last_text, opening=False)


def _newest_checkpoint_below(
    layout: sessions_layout.SessionLayout,
    delivery: int,
    *,
    seen: frozenset[str] = frozenset(),
) -> _Checkpoint | None:
    """Return the checkpoint before the last message first appeared, following fork lineage.

    A fork carries one seed checkpoint, so walking past it resolves in the parent.

    Args:
        layout: The session to search.
        delivery: The number of the last steer delivered to the session.
        seen: The sessions already walked; a revisited id (a corrupt lineage) ends the walk.

    Returns:
        The checkpoint, or None when no ancestor holds one.
    """
    for at_turn in sorted(storage.list_checkpoint_turns(layout), reverse=True):
        snap = _snapshot_at(layout, at_turn)
        if snap is not None and snap.last_steer[0] < delivery:
            return _Checkpoint(layout.session_id, at_turn, snap.next_turn)
    try:
        parent = sessions_manifest.read_manifest(layout.session_dir).forked_from_session_id
    except sessions_manifest.ManifestError:
        return None
    if not parent or parent in seen:
        return None
    parent_layout = sessions_layout.SessionLayout(
        state_dir=layout.state_dir, session_id=parent, subdir=layout.subdir
    )
    if not parent_layout.session_dir.is_dir():
        return None
    return _newest_checkpoint_below(parent_layout, delivery, seen=seen | {layout.session_id})


@dataclasses.dataclass(frozen=True, slots=True)
class _Rewound:
    """What the rewind moved and what it left.

    Attributes:
        put_back: The run's paths put back to the checkpoint.
        left: The paths the operator changed since the run ended, untouched.
    """

    put_back: list[str]
    left: list[str]


def _rewind_checkout(
    checkout: pathlib.Path, *, tip: str, sha: str, end_tree: str, exclude: frozenset[str]
) -> _Rewound:
    """Put back to the checkpoint every tracked path the run changed and nobody changed since.

    The run's paths are those that differ between the checkpoint and the tree its last end
    recorded; one that differs from that tree now was changed after the end and stays. A run
    with no recorded end tree (killed, or from before the field) owns every path that differs.
    HEAD and the shared index stay untouched.

    Args:
        checkout: The checkout to rewind.
        tip: The chain commit holding the current content.
        sha: The commit to rewind to.
        end_tree: The tree the run's last end recorded, "" when none.
        exclude: The session's untracked-at-start files and hidden paths, left alone.

    Returns:
        The paths put back and the paths left as the operator's.
    """
    current = git_read.worktree_tree(checkout, tip, exclude)
    differing = tree_read.tree_diff_paths(checkout, sha, current)
    if not end_tree:
        put_back = differing
        left: list[str] = []
    else:
        own = set(tree_read.tree_diff_paths(checkout, sha, end_tree))
        since = set(tree_read.tree_diff_paths(checkout, end_tree, current))
        put_back = [p for p in differing if p in own and p not in since]
        left = [p for p in differing if p not in put_back]
    if put_back:
        target = index_ops.tree_with_paths_from(checkout, current, sha, put_back)
        git_ops.sync_worktree(checkout, current, target)
    return _Rewound(put_back, left)


def _checkout_writer_lock(
    checkout: pathlib.Path, undone: sessions_layout.SessionLayout
) -> tuple[int | None, str]:
    """Take the checkout's writer lock for the commit and the rewind.

    The undone session's own live worker is checked directly: a plan or ask worker takes no
    writer lock.

    Args:
        checkout: The checkout to lock.
        undone: The session being undone.

    Returns:
        The held fd and "", or None and the refusal; None and "" when this process is the
        undone session's worker, whose lock is no obstacle.
    """
    if process.read_worker_pid(undone.session_dir) == os.getpid():
        return None, ""
    if process.worker_is_alive(undone.session_dir):
        return None, (
            f"run {undone.session_id!r} is still live; /undo would put the tree back"
            " under it. Stop it first:\n"
            f"    agent6 stop {undone.session_id}"
        )
    lock_fd, holder = lock.take_checkout_writer(checkout, undone.session_id)
    if lock_fd is None:
        who = f"run {holder!r} is" if holder else "another session is already"
        stop = f"\n    agent6 stop {holder}" if holder else " `agent6 ps` lists the live sessions."
        return None, (
            f"{who} driving this checkout, and /undo would put the tree back"
            f" under it. Stop it first:{stop}"
        )
    return lock_fd, ""


def _manifest_refusal(
    cwd: pathlib.Path,
    checkout: pathlib.Path,
    session_id: str,
    manifest: sessions_manifest.SessionManifest,
) -> str:
    """Return why the folder or the session's record rules out an undo, before any commit.

    An ask needs no repository, and an undo does. A model-controlled run has no chain, and a
    chain ref written for it is one auto_merge would merge. Merged work predates the checkpoint,
    other sessions' work included. A worktree the manifest cannot place, or that is gone, leaves
    nothing to rewind.

    Args:
        cwd: The repository.
        checkout: The session's checkout: its worktree, else the repository.
        session_id: The session being undone.
        manifest: The session's manifest.

    Returns:
        The refusal, "" when the record allows the undo.
    """
    if not git_read.is_git_repo(cwd):
        return f"{cwd} is not a git repository."
    if (refusal := sessions_manifest.model_git_refusal(manifest, "undo")) is not None:
        return refusal
    if (stamp := resume_record.covering_stamp(cwd, manifest)) is not None:
        return (
            f"cannot undo {session_id}: its commits are {stamp.description()}; take them back in"
            f" git, or continue from a turn with `agent6 fork {session_id} --at-turn N`."
        )
    if (
        manifest.worktree is not None
        and manifest.worktree_git_dir is None
        and not fork_worktrees.is_clone(manifest.worktree)
    ):
        return (
            f"cannot undo {session_id}: its manifest names a worktree but not the repository"
            f" git dir it points into; `agent6 fork {session_id}` continues its commits in a"
            " new worktree."
        )
    if manifest.worktree is not None and not (checkout / ".git").exists():
        return (
            f"cannot undo {session_id}: its worktree {checkout} is gone (pruned or removed);"
            f" {resume_record.commits_note(cwd, manifest)}; `agent6 fork {session_id}` continues it"
            " in a new worktree."
        )
    return ""


def _recorded_config(
    config_paths: tuple[pathlib.Path, ...],
    cwd: pathlib.Path,
    session_id: str,
    manifest: sessions_manifest.SessionManifest,
    *,
    reporter: app_reporter.Reporter,
) -> config_model.Config | None:
    """Return the config under the undone session's preset, or None with the reason printed."""
    try:
        preset = manifest.harness.ranked_preset
        return layer.load_effective(cwd, config_paths, preset=preset).config
    except validation.RecordedChoiceError as exc:
        reporter.refuse(f"cannot fork {session_id}: {exc.fork}")
    except validation.ConfigError as exc:
        reporter.error(str(exc))
    return None


def undo_fork(  # noqa: PLR0911 - each refusal names its own reason
    config_paths: tuple[pathlib.Path, ...],
    session_id: str,
    *,
    cwd: pathlib.Path,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> tuple[str, str] | None:
    """Commit the tree as it stands, fork the session at its undo target, and rewind the checkout.

    The fork is unstarted, in the session's own checkout: its worktree when it has one, else
    the repository. The writer lock is held across the commit and the rewind unless this
    process is the session's live worker; any other live run driving the checkout refuses.

    Args:
        config_paths: The `--config` files the effective config is read under.
        session_id: The session to undo.
        cwd: The repository.
        reporter: Where refusals and the notice go.

    Returns:
        The fork's id and the text taken back, or None with the reason printed.
    """
    state = agent6_paths.state_dir(cwd)
    undone = fork.resolve_source(state, session_id, reporter=reporter)
    if undone is None:
        return None
    try:
        manifest = sessions_manifest.read_manifest(undone.session_dir)
    except sessions_manifest.ManifestError as exc:
        reporter.error(f"cannot read the manifest of {undone.session_id}: {exc}")
        return None
    checkout = manifest.worktree or cwd
    if refusal := _manifest_refusal(cwd, checkout, undone.session_id, manifest):
        reporter.refuse(refusal)
        return None
    target = undo_target(undone, user_task=manifest.user_task, reporter=reporter)
    if target is None:
        return None
    cfg = _recorded_config(config_paths, cwd, undone.session_id, manifest, reporter=reporter)
    if cfg is None:
        return None
    with contextlib.ExitStack() as cleanup:
        cleanup.enter_context(git_policy.use(session_setup.git_ops_policy(cfg)))
        lock_fd, refusal = _checkout_writer_lock(checkout, undone)
        cleanup.callback(lock.release_single_writer, lock_fd)
        # Read after the lock: an undo records the undone end before it releases the checkout.
        scan = session_log.scan_session_log(undone.logs_path)
        # The undone refusal goes first: stopping a run that holds the checkout does not lift it.
        if refusal := listing.undone_refusal(undone.session_id, scan) or refusal:
            reporter.refuse(refusal)
            return None
        # A live source's own loop journals its undone end; a finished one gets it here.
        offline = process.read_worker_pid(undone.session_dir) != os.getpid()
        ref = ref_read.chain_ref_for(undone.session_id)
        where = manifest.run_branch or ref
        exclude = sessions_layout.read_untracked_at_start(undone.session_dir)
        left_alone = exclude | status_read.hidden_in_repo(checkout, cfg.sandbox.hide_paths)
        try:
            # Refused here, before the commit below.
            plan = fork.plan_fork(
                config_paths,
                target.source_session_id,
                at_turn=target.at_turn,
                cwd=cwd,
                record=manifest,
                opening_undone=target.opening,
                reporter=reporter,
            )
        except fork.ForkRefusedError:
            return None
        try:
            kept = merge_ops.chain_commit(
                checkout,
                f"agent6 undo: the tree before turn {target.turn} was taken back",
                ref=ref,
                fallback_parent=manifest.base_sha or None,
                identity=git_read.CommitIdentity(
                    name=cfg.git.commit.name, email=cfg.git.commit.email
                ),
                also_branch=manifest.run_branch,
                exclude=left_alone,
            )
        except errors.GitError as exc:
            reporter.error(f"the tree as it stands could not be committed onto {where}: {exc}")
            return None
        child, rc = fork.create_planned(
            plan,
            cwd=cwd,
            worktree=False,
            checkout=(
                fork_worktrees.Checkout(
                    manifest.worktree, manifest.worktree_git_dir, manifest.worktree_set_up
                )
                if manifest.worktree is not None
                else None
            ),
            checkout_untracked=exclude,
            reporter=reporter,
        )
        if rc != 0:
            return None
        child_layout = sessions_layout.SessionLayout(
            state_dir=state, session_id=child, subdir=undone.subdir
        )
        sha = sessions_manifest.read_manifest(child_layout.session_dir).forked_from_sha or ""
        turn = f"turn {target.turn} ({sha[:12]})"
        rewound: _Rewound | None = None
        try:
            rewound = _rewind_checkout(
                checkout,
                tip=ref_read.chain_tip(checkout, ref) or sha,
                sha=sha,
                end_tree=scan.end_tree,
                exclude=left_alone,
            )
        except errors.GitError as exc:
            reporter.error(
                f"the checkout was not put back to {turn}: {exc}."
                f" Fork {child} continues from the tree as it is."
            )
        # The fork exists either way, so the source reads undone even when the rewind failed.
        if offline:
            _journal_undone(undone, scan, child, target.undone_text)
    if rewound is not None:
        _report_rewind(reporter, rewound, turn=turn, kept=kept, where=where)
    return child, target.undone_text


def _journal_undone(
    undone: sessions_layout.SessionLayout,
    scan: session_log.LogScan,
    child: str,
    undone_text: str,
) -> None:
    """Append the undone end to a finished source's journal, so every surface reads it.

    Without it the source would read passed with a merge line, and `sessions merge` would
    merge the taken-back work.

    Args:
        undone: The session being undone.
        scan: The scan of its journal.
        child: The fork's id.
        undone_text: The message taken back.
    """
    events = event_log.EventSink(undone.logs_path)
    with contextlib.suppress(event_log.EventWriteError):
        events.emit(journal.SessionUndone(new_session_id=child, undone_text=undone_text))
        events.emit(
            journal.SessionStop(
                execution_id=scan.execution_id or "",
                reason="undone",
                summary=f"operator undid the last message; forked to {child}",
                last_turn=scan.turn or 0,
                verification=None,
            )
        )


def _report_rewind(
    reporter: app_reporter.Reporter, rewound: _Rewound, *, turn: str, kept: str | None, where: str
) -> None:
    """Print the undo notice: the paths put back, the paths left, and where the commits live.

    Args:
        reporter: Receives the notice.
        rewound: What the rewind put back and left.
        turn: The checkpoint as the notice names it: `turn N (sha)`.
        kept: The commit holding the tree as it stood; None when the tree held nothing new.
        where: The run's branch, else its chain ref.
    """
    paths = rewound.put_back
    if paths:
        reporter.note(
            f"put {grammar.plural(len(paths), 'path')} back to {turn}: {_shown(paths)}"
            " (HEAD and the index are untouched)"
        )
    elif not rewound.left:
        reporter.note(f"the checkout already matches {turn}")
    else:
        reporter.note(f"nothing put back to {turn}")
    if rewound.left:
        reporter.note(f"left as yours: {_shown(rewound.left)} (changed since the run ended)")
    stood = f"the tree as it stood is commit {kept[:12]} on {where}; " if kept else ""
    reporter.note(f"{stood}the later commits stay on {where}")


def _shown(paths: list[str]) -> str:
    names = (terminal.printable_name(p) for p in paths[:10])
    return ", ".join(names) + (f", +{len(paths) - 10} more" if len(paths) > 10 else "")
