# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Manage a session's linked git worktree: a fork's or a `run --worktree` run's.

Adding one, the dirt check before one is removed, the sessions that still own one, and the
sweep `sessions prune` runs over the worktrees of sessions with no work left to merge.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import shutil
from collections.abc import Mapping, Sequence
from typing import Literal

from agent6 import errors, grammar, paths, terminal
from agent6.app.parallel import trees as child_trees
from agent6.sessions import journal_tools, lock, process
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.tools import git_jail
from agent6.vcs.git import history, ref_read, status_read, tree_read, worktree_ops
from agent6.viewmodel import listing
from agent6.viewmodel.session import log as session_log


@dataclasses.dataclass(frozen=True, slots=True)
class Checkout:
    """A session's own worktree, recorded so its jail never reads a linked one's `.git` pointer.

    Attributes:
        worktree: The worktree: a clone of the repository, or a linked worktree of it.
        git_dir: The repository git dir a linked worktree points into; None for a clone, which
            holds its own.
        set_up: Whether the worktree ran its setup command; a new one has not.
    """

    worktree: pathlib.Path
    git_dir: pathlib.Path | None
    set_up: bool = False


def add_session_worktree(
    repo: pathlib.Path,
    path: pathlib.Path,
    sha: str,
    kind: Literal["clone", "linked"],
    *,
    refs: Sequence[tuple[str, str]] = (),
    base: str | None = None,
    copy_objects: bool = True,
) -> Checkout:
    """Make a session's own worktree, detached at the sha.

    A linked worktree of a recorded repository (`paths.recorded_checkout`) takes its git dir
    from the repository's record, else the recorded checkout's `.git`, and gets a record of its
    own holding that dir and the repository's level: git's answer follows a planted `commondir`.

    Args:
        repo: The repository.
        path: Where the worktree goes.
        sha: The commit it starts at.
        kind: `[git.worktree].kind`: a clone of the repository, or a linked worktree of it.
        refs: Refs a clone sets at the repository's objects, so the names the session was
            given resolve there; a linked worktree shares the repository's refs.
        base: The base commit or tree of a `/review` session, fetched into a clone by transfer
            that lacks it, unless the repository has pruned it; None for any other session.
        copy_objects: Whether a clone copies the repository's object files; False shares
            them by hard link (`harness.parallel.repo.copies_objects`).

    Returns:
        The worktree, with the git dir the session's jail grants from when it is linked.

    Raises:
        GitError: Git refused the worktree, or the repository's git jail could not run it.
        OSError: The clone or its origin could not be recorded, or the linked worktree's record
            could not be written; the worktree is removed.
    """
    if kind == "clone":
        worktree_ops.clone_repo(repo, path, holding=sha, copy_objects=copy_objects)
        # Until the origin record is complete, nothing else owns cleanup of this clone.
        with contextlib.ExitStack() as rollback:
            rollback.callback(shutil.rmtree, path)
            rollback.callback(git_jail.close_checkout, path)
            worktree_ops.checkout_detached(path, sha)
            # A clone by transfer lacks a base that only a remote-tracking ref or no ref holds.
            if (
                base
                and not ref_read.object_exists(path, base)
                and ref_read.object_exists(repo, base)
            ):
                worktree_ops.fetch_branch(path, repo, base, sender=None)
            # A clone turns the repository's branches into `origin/<name>`.
            for ref, oid in refs:
                worktree_ops.set_ref(path, ref, oid)
            origin = paths.checkout_root(repo)
            (path / ".git" / paths.SESSION_CLONE_ORIGIN).write_text(f"{origin}\n", encoding="utf-8")
            record = paths.session_clone_record(origin, path)
            paths.mkdir_for_real_user(record.parent)
            with record.open("w", encoding="utf-8") as output:
                rollback.callback(record.unlink, missing_ok=True)
                output.write(f"{path.resolve()}\n")
            rollback.pop_all()
        return Checkout(path, None)
    recorded = paths.recorded_checkout(repo)
    held = None if recorded is None else paths.git_exposure(recorded)
    if recorded is None or held is None:
        checkout = Checkout(path, ref_read.git_common_dir(repo))
        worktree_ops.add_worktree(repo, path, sha)
        return checkout
    git_dir = held.git_dir or recorded / ".git"
    worktree_ops.add_worktree(repo, path, sha)
    try:
        paths.write_git_exposure(path, paths.GitExposure(held.level, git_dir))
    except OSError:
        # No manifest names it yet, and a start there would read the `.git` the jailed git wrote.
        worktree_ops.remove_worktree(repo, path)
        raise
    return Checkout(path, git_dir)


def is_clone(worktree: pathlib.Path) -> bool:
    """Return whether a session's worktree is a clone, which holds its own git data.

    Args:
        worktree: The session's worktree.

    Returns:
        True for a clone; False for a linked worktree, whose `.git` is a file.
    """
    return (worktree / ".git").is_dir()


def mirror_origin(repo: pathlib.Path, worktree: pathlib.Path) -> pathlib.Path | None:
    """Return the repository a session's clone copies its commits into.

    Args:
        repo: The repository the session belongs to.
        worktree: The directory the session works in.

    Returns:
        The repository when the session works in a clone of it; None in the repository itself
        or in a linked worktree, where a commit is the repository's as it is made.
    """
    return repo if worktree.resolve() != repo.resolve() and is_clone(worktree) else None


@dataclasses.dataclass(frozen=True, slots=True)
class UncopiedCommits:
    """The commits of a session that its clone holds and the repository does not.

    Attributes:
        count: How many.
        worktree: The clone.
        reason: Why the last copy failed, on one line; "" when the journal does not say.
        beside: The repository has earlier commits of the session.
    """

    count: int
    worktree: pathlib.Path
    reason: str
    beside: bool

    @property
    def text(self) -> str:
        """The one sentence every reader says it with."""
        commits = f"{grammar.plural(self.count, 'commit')} {'is' if self.count == 1 else 'are'}"
        where = f"{commits} only in the worktree {self.worktree}, not in this repository"
        return f"{where}: {self.reason}" if self.reason else where


def uncopied_commits(
    repo: pathlib.Path, session_dir: pathlib.Path, manifest: sessions_manifest.SessionManifest
) -> UncopiedCommits | None:
    """Return which commits of a session in a clone never reached the repository.

    A child's commits wait in its clone for its parent, so a child has none to name.

    Args:
        repo: The repository the session belongs to.
        session_dir: The session's directory.
        manifest: The session's manifest.

    Returns:
        The commits; None when there are none, when the worktree is no clone or is gone, when git
        cannot read it, and while a live worker's copy may be under way.
    """
    clone = manifest.worktree
    if manifest.parallel is not None or clone is None or mirror_origin(repo, clone) is None:
        return None
    reason = _failed_copy(session_dir / sessions_layout.LOGS_NAME)
    if not reason and process.worker_is_alive(session_dir):
        return None
    chain, stamp = ref_read.chain_ref_for(manifest.session_id), manifest.merged
    try:
        tip = ref_read.chain_tip(clone, "HEAD" if manifest.git_control == "model" else chain)
        copied = ref_read.chain_tip(repo, chain)
        if tip is None or tip in (manifest.base_sha, copied):
            return None
        held = copied if copied and ref_read.object_exists(clone, copied) else ""
        # A merged session's chain is pruned, and its stamp speaks for what it covered.
        if any(
            covered and ref_read.is_ancestor(clone, tip, covered)
            for covered in (held, stamp.tip if stamp else "")
        ):
            return None
        start = held or manifest.base_sha or tree_read.empty_tree(clone)
        count = len(tree_read.list_run_commits(clone, start, tip))
    except (errors.GitError, OSError):
        return None
    beside = copied is not None and copied != manifest.base_sha
    return UncopiedCommits(count, clone, reason, beside) if count else None


def _failed_copy(logs: pathlib.Path) -> str:
    """Return the error of the last failed checkpoint that no later one made good, or ""."""
    for event in session_log.events_backward(logs):
        kind = event.get("type")
        if kind == journal_tools.CheckpointCommitted.TYPE:
            break
        if kind == journal_tools.CheckpointFailed.TYPE:
            return terminal.escape_unprintable(
                "; ".join(str(event.get("error") or "").splitlines())
            )
    return ""


def _commits_preserved(repo: pathlib.Path, worktree: pathlib.Path, tips: tuple[str, ...]) -> bool:
    """Tell whether the repository keeps every commit that goes with a worktree.

    A linked worktree has only its HEAD. A clone has refs of its own, a stash included, beside
    its copies of the repository's: each tag, and each branch as `origin/`, some deleted since.

    Args:
        repo: The repository the worktree belongs to.
        worktree: The worktree.
        tips: The sessions' chain tips and starting commits.

    Returns:
        False when only the worktree holds a commit.

    Raises:
        GitError: Git could not read the worktree's commits.
    """
    if not is_clone(worktree):
        head = status_read.head_commit(worktree)[0]
        return not head or child_trees.commit_preserved(repo, head, tips)
    known = {ref.sha for ref in history.list_refs(repo)}
    known |= {
        ref.sha
        for ref in history.list_refs(worktree)
        if ref.full.startswith("refs/remotes/origin/")
    }
    return child_trees.tips_preserved(repo, worktree, tips, known=known)


def remove_fork_worktree(
    repo: pathlib.Path, worktree: pathlib.Path, tips: tuple[str, ...]
) -> tuple[bool, str]:
    """Delete a fork's worktree and its checkout lock unless removal would lose work.

    The dirt check is git's own rule for `worktree remove`: a merged fork's tree can still
    carry an uncommitted edit or a file never added, which `rmtree` would take with no way back.
    A commit only the worktree holds, on its detached HEAD or a clone's own refs, keeps it too.

    Args:
        repo: The repository the worktree is linked to.
        worktree: The worktree to remove.
        tips: The sessions' chain tips and starting commits to check before removal.

    Returns:
        Whether it was removed, and the reason when not ("" on success).
    """
    try:
        preserved = not worktree.is_dir() or _commits_preserved(repo, worktree, tips)
    except (errors.GitError, OSError) as exc:
        if worktree.is_dir():
            return False, unread_reason(exc)
        preserved = True  # a vanished directory: nothing of its own to keep
    if not preserved:
        return False, "holds a commit no branch or chain has"
    dirt = uncommitted_in_worktree(worktree, tips)
    if dirt:
        return False, dirt
    lock_path = lock.checkout_lock_path(paths.state_dir(worktree), worktree)
    git_jail.close_checkout(worktree)
    if is_clone(worktree):
        record = paths.session_clone_record(paths.checkout_root(repo), worktree)
        try:
            shutil.rmtree(worktree)
        except OSError:
            return False, "could not be removed: a file in it would not delete"
        record.unlink(missing_ok=True)
    elif not worktree_ops.remove_worktree(repo, worktree):
        return False, (
            "could not be removed: not a linked worktree of this repository,"
            " or a file in it would not delete"
        )
    lock_path.unlink(missing_ok=True)
    return True, ""


def uncommitted_in_worktree(worktree: pathlib.Path, tips: tuple[str, ...]) -> str:
    """Return what the worktree holds that neither HEAD nor any tip does, as one phrase.

    A fork's worktree stays detached at its fork point while its run commits to the chain,
    so `git status` there reports the whole run as dirt: the comparison is against the run's
    own tips and HEAD.

    Args:
        worktree: The worktree to inspect.
        tips: The session commits to compare the worktree against.

    Returns:
        The keep-line phrase, or "" when HEAD or a tip covers it or the directory is gone.
        A worktree that could not be read may hold work: its phrase gives the reason.
    """
    if not worktree.is_dir():
        return ""
    tips = (*tips, "HEAD")
    try:
        for tip in tips:
            if not tree_read.chain_dirty(worktree, tip, None):
                return ""
        # Named against the closest commit: against HEAD every file the run changed differs.
        held = min((tree_read.chain_dirty_paths(worktree, tip, None, 5) for tip in tips), key=len)
    except (errors.GitError, OSError) as exc:
        # git runs with cwd=worktree, so a directory that vanished is an OSError: not dirt.
        return unread_reason(exc) if worktree.is_dir() else ""
    if not held:
        return ""
    named = ", ".join(map(terminal.printable_name, held[:4])) + (", ..." if len(held) > 4 else "")
    return f"holds work no commit has: {named}"


def unread_reason(exc: errors.GitError | errors.OperatorError | OSError) -> str:
    """Return the keep-line phrase for a worktree that could not be read, its reason on one line.

    Args:
        exc: What the read of the worktree, or of its children's clones, raised.

    Returns:
        The phrase, naming git when git failed.
    """
    who = "git" if isinstance(exc, errors.GitError) else "agent6"
    reason = terminal.escape_unprintable("; ".join(str(exc).splitlines()))
    return f"may hold work {who} could not read: {reason}"


def worktree_owners(
    state_dir: pathlib.Path,
) -> dict[pathlib.Path, list[tuple[pathlib.Path, sessions_manifest.SessionManifest]]]:
    """Return every worktree a session manifest names, with the sessions naming it.

    The manifests are the only record of which directories are agent6's: a path no manifest
    names is never touched. An `/undo` fork shares its source's worktree.

    Args:
        state_dir: The repo's state directory.

    Returns:
        Each worktree, mapped to the directory and manifest of every session naming it.
    """
    owners: dict[pathlib.Path, list[tuple[pathlib.Path, sessions_manifest.SessionManifest]]] = {}
    for session_dir in listing.session_dirs(state_dir):
        with contextlib.suppress(sessions_manifest.ManifestError):
            manifest = sessions_manifest.read_manifest(session_dir)
            if manifest.worktree is not None:
                owners.setdefault(manifest.worktree, []).append((session_dir, manifest))
    return owners


def sweep_checkout(cwd: pathlib.Path) -> pathlib.Path:
    """Return the checkout `sessions prune` and `sessions remove` run git from.

    Args:
        cwd: The directory the verb runs in.

    Returns:
        The repository's own checkout when `cwd` is inside a session's worktree, else `cwd`.
        Those verbs remove the worktree, and git cannot run in a directory that is gone.
    """
    owned = {worktree.resolve() for worktree in worktree_owners(paths.state_dir(cwd))}
    return paths.project_root(cwd) if paths.checkout_root(cwd) in owned else cwd


def _start_commits(manifest: sessions_manifest.SessionManifest) -> tuple[str, ...]:
    """Return the commits a session started from, its base and its fork point: it made neither."""
    return tuple(sha for sha in (manifest.base_sha, manifest.forked_from_sha) if sha)


def _still_needs_worktree(
    repo: pathlib.Path,
    session_dir: pathlib.Path,
    manifest: sessions_manifest.SessionManifest,
    head: tuple[str, str],
) -> str:
    """Return why the session still needs its worktree, or "".

    HEAD's commits must reach the base branch or be covered by the session's merge stamp.
    A chain also needs a merge stamp that still holds; a fork's chain starts at its fork point.
    A HEAD and a chain still at a start commit hold nothing to merge, once the session has run.

    Args:
        repo: The repository the worktree is linked to.
        session_dir: The session's directory.
        manifest: The session's manifest.
        head: The worktree's HEAD sha and branch, as `status_read.head_commit` returns them.

    Returns:
        "live", HEAD's unmerged commit count, "unmerged" for a chain without a covering
        merge stamp, or "".
    """
    if process.worker_is_alive(session_dir):
        return "live"
    stamp = manifest.merged
    merged = stamp is not None and ref_read.merge_stamp_holds(
        repo, session_dir.name, manifest.run_branch or "", stamp.tip
    )
    head_sha, branch = head
    starts = _start_commits(manifest)
    chain = ref_read.chain_tip(repo, ref_read.chain_ref_for(session_dir.name))
    # A ref still at the start holds no commit of the session. A fork yet to run keeps its worktree.
    if (
        chain in starts
        and session_log.scan_session_log(session_dir / sessions_layout.LOGS_NAME).saw_start
    ):
        chain = None
    if stamp is None and chain is None and head_sha in starts:
        return ""
    base = ref_read.branch_tip_sha(repo, manifest.base_branch) or manifest.base_sha
    if base and head_sha:
        count = len(tree_read.list_run_commits(repo, base, head_sha))
        # Squash and task merges cover the fork point without making it reachable from the base.
        if count and not (
            merged
            and stamp is not None
            and stamp.tip
            and ref_read.is_ancestor(repo, head_sha, stamp.tip)
        ):
            name = terminal.printable_name(branch or "detached HEAD")
            return f"{count} unmerged commit{'s' if count != 1 else ''} on {name}"
    if stamp is None and chain is None:
        return ""
    return "" if merged else "unmerged"


def _worktree_tips(
    repo: pathlib.Path, sessions: Sequence[tuple[pathlib.Path, sessions_manifest.SessionManifest]]
) -> tuple[str, ...]:
    """Return the chain tips and starting commits for sessions sharing a worktree.

    Each chain tip, else its merge stamp's tip (`--delete-squashed` deletes the ref in the same
    sweep, and the commit outlives it), plus each session's base and fork point: a worktree
    left at one of those holds nothing of its own.

    Args:
        repo: The repository.
        sessions: The directory and manifest of each session sharing the worktree.

    Returns:
        The commits, deduplicated, in session order.
    """
    tips: list[str] = []
    for d, m in sessions:
        chain_tip = ref_read.chain_tip(repo, ref_read.chain_ref_for(d.name)) or (
            m.merged.tip if m.merged else ""
        )
        tips += [tip for tip in (chain_tip, *_start_commits(m)) if tip]
    return tuple(dict.fromkeys(tips))


def sweep_fork_worktrees(
    repo: pathlib.Path, state: pathlib.Path, needed: Mapping[pathlib.Path, str]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Remove worktrees with no live session and no work left to merge or commit.

    Args:
        repo: The repository the worktrees are linked to.
        state: The repo's state directory.
        needed: The worktrees that stay though none of their sessions needs them, each with why.

    Returns:
        (removed id, why) per removed session, and (kept id, why) per kept session.
    """
    removed: list[tuple[str, str]] = []
    kept: list[tuple[str, str]] = []
    for worktree, sessions in worktree_owners(state).items():
        if not worktree.exists():
            continue
        try:
            head = status_read.head_commit(worktree)
        except (errors.GitError, OSError) as exc:
            kept.extend((d.name, unread_reason(exc)) for d, _ in sessions)
            continue
        needs = {
            d.name: why for d, m in sessions if (why := _still_needs_worktree(repo, d, m, head))
        }
        if needs:
            first = next(iter(needs))
            kept.extend((d.name, needs.get(d.name, f"shared with {first}")) for d, _ in sessions)
            continue
        if worktree in needed:
            kept.extend((d.name, needed[worktree]) for d, _ in sessions)
            continue
        gone, note = remove_fork_worktree(repo, worktree, _worktree_tips(repo, sessions))
        if gone:
            removed.extend(
                (
                    d.name,
                    "merged"
                    if m.merged or head[0] not in _start_commits(m)
                    else "committed nothing",
                )
                for d, m in sessions
            )
        elif note:
            # Merged, but the tree holds work no commit has or would not delete: keep it, say why.
            kept.extend((d.name, note) for d, _ in sessions)
    return removed, kept
