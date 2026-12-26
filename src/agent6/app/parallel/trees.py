"""Check that the parent retains the commits and recorded trees of a clone."""

from __future__ import annotations

import os
import pathlib
import re
from collections.abc import Collection

from agent6 import errors, paths
from agent6.config import model as config_model
from agent6.harness.parallel import repo as child_repo
from agent6.sandbox import detect, jail_launcher
from agent6.sessions import child_dispatch
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs.git import read as git_read
from agent6.vcs.git import ref_read, status_read, tree_read, worktree_ops
from agent6.viewmodel.session import log as session_log


def pin(session_id: str, tree: str) -> str:
    """Return the session-owned ref for this exact tree, not a moving execution tip.

    Args:
        session_id: The child whose refs hold the tree.
        tree: The recorded tree id.

    Returns:
        The full ref name.

    Raises:
        GitError: The recorded id is not a full Git object id.
    """
    if not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", tree):
        raise errors.GitError(f"invalid recorded tree id: {tree!r}")
    return f"refs/agent6/{session_id}/trees/{tree}"


def verify_pin(repo: pathlib.Path, session_id: str, kind: str, tree: str) -> None:
    """Refuse a recorded tree whose ref is missing or holds different content.

    Args:
        repo: The parent repository.
        session_id: The child's session id.
        kind: The tree named in a refusal.
        tree: The recorded tree id.

    Raises:
        GitError: The parent does not have the recorded tree on its session ref.
    """
    ref = pin(session_id, tree)
    if not ref_read.object_exists(repo, ref) or tree_read.tree_sha(repo, ref) != tree:
        raise errors.GitError(f"the child's recorded {kind} tree is missing from {ref}")


def pin_end(
    origin: pathlib.Path, clone: pathlib.Path, record: pathlib.Path, cfg: config_model.Config
) -> session_log.LogScan:
    """Keep both trees a child's end recorded on the parent's session refs.

    Args:
        origin: The parent's repository.
        clone: The child's checkout, under the name its side of a fetch is jailed by.
        record: Its session directory.
        cfg: The config of the jail the clone's side runs under.

    Returns:
        The child's journal, which names the trees.

    Raises:
        GitError: A tree could not be fetched, or its ref holds another.
    """
    scan = session_log.scan_session_log(record / sessions_layout.LOGS_NAME)
    for kind, tree in (("end", scan.end_tree), ("index", scan.index_tree)):
        if tree:
            ref = pin(record.name, tree)
            if not ref_read.object_exists(origin, ref):
                sender = child_repo.sender_jail(clone, record, cfg)
                worktree_ops.fetch_branch(origin, clone, f"{tree}:{ref}", sender=sender)
            verify_pin(origin, record.name, kind, tree)
    return scan


def uncommitted(origin: pathlib.Path, record: pathlib.Path, tip: str) -> tuple[int, str]:
    """Count the files of a child's end tree that no commit of its work holds.

    Args:
        origin: The parent's repository.
        record: The child's session directory, whose journal names the tree.
        tip: The last commit of its work; "" when it made none, which counts from its base.

    Returns:
        The count, and the ref that keeps the tree; 0 and "" when every file is committed or
        the repository does not hold the tree.
    """
    tree = session_log.scan_session_log(record / sessions_layout.LOGS_NAME).end_tree
    try:
        since = tip or sessions_manifest.read_manifest(record).base_sha
        if not tree or not since:
            return 0, ""
        verify_pin(origin, record.name, "end", tree)
        count = len(tree_read.tree_diff_paths(origin, since, tree))
    except (errors.GitError, sessions_manifest.ManifestError):
        return 0, ""
    return (count, pin(record.name, tree)) if count else (0, "")


def recorded_merged(origin: pathlib.Path, clone: pathlib.Path, tip: str) -> bool:
    """Tell whether a session's manifest records the tip as merged into a live branch.

    A squash-merged child's commits are unreachable by design, so this is the second
    proof that its clone may go.

    Args:
        origin: The repository.
        clone: The child's clone.
        tip: The commit to prove.

    Returns:
        Whether a merge stamp covers it.
    """
    state = paths.state_dir(origin)
    for branch in ref_read.list_run_branches(clone):
        layout = sessions_layout.session_layout(state, branch.removeprefix("agent6/"))
        if layout is None:
            continue
        try:
            merged = sessions_manifest.read_manifest(layout.session_dir).merged
        except sessions_manifest.ManifestError:
            continue
        if merged is not None and merged.tip == tip and ref_read.branch_exists(origin, merged.into):
            return True
    return False


def commit_preserved(origin: pathlib.Path, commit: str, held: Collection[str] = ()) -> bool:
    """Tell whether the origin keeps a commit once the checkout that holds it is gone.

    A loose object in the origin is one `git gc` from gone.

    Args:
        origin: The repository that must retain the work.
        commit: The commit's full id.
        held: Commits the caller answers for, each with its history.

    Returns:
        Whether a ref of the origin or a held commit reaches it.
    """
    return (
        commit in held
        or ref_read.commit_is_reachable(origin, commit)
        or any(ref_read.is_ancestor(origin, commit, tip) for tip in held)
    )


def tips_preserved(
    origin: pathlib.Path,
    clone: pathlib.Path,
    held: Collection[str] = (),
    *,
    known: Collection[str] = (),
) -> bool:
    """Check that the origin reaches each tip or records its squash merge.

    Args:
        origin: The repository that must retain the work.
        clone: The checkout being considered for removal.
        held: Commits the caller answers for, each with its history.
        known: Commits the origin holds or held at its own refs: git is not asked about them.

    Returns:
        Whether the clone holds no unique commits at HEAD or on any ref.

    Raises:
        GitError: Git could not check the commits.
    """
    return all(
        tip in known or commit_preserved(origin, tip, held) or recorded_merged(origin, clone, tip)
        for tip in ref_read.commit_tips(clone)
    )


def awaits_steer(record: pathlib.Path, group: str, *, importing: bool = False) -> bool:
    """Return whether the parent still owns a pending or stopped child in this checkout."""
    parent_id, _, _ = group.rpartition("-p")
    if not parent_id or not sessions_layout.is_safe_session_id(parent_id):
        return False
    path = child_dispatch.record_path(record.with_name(parent_id), group)
    if not path.is_file():
        return False
    dispatch = child_dispatch.read_record(path)
    if importing:
        # The parent records this import's own end and merge only after cleanup returns.
        return any(
            c.session_id == record.name and (c.stopped_unmerged or (c.continuation and c.queued))
            for c in dispatch.children
        )
    return any(
        c.session_id == record.name and (c.merge is None or c.stopped_unmerged)
        for c in dispatch.children
    )


def preserve(
    origin: pathlib.Path,
    clone: pathlib.Path,
    record: pathlib.Path,
    cfg: config_model.Config,
    *,
    sender_root: pathlib.Path | None = None,
) -> str:
    """Pin both end trees and return what still needs the clone, or an empty reason.

    Args:
        origin: The parent's repository.
        clone: The child's checkout, with no live worker.
        record: Its session directory.
        cfg: Supplies the same hidden-path exclusions as the end measurement, and the jail
            the clone's side of each fetch runs under.
        sender_root: The checked checkout name when the host uses an open descriptor.

    Returns:
        Why cleanup cannot proceed. A lost measurement does not prove the clone clean.
    """
    try:
        scan = pin_end(origin, sender_root or clone, record, cfg)
        head = tree_read.tree_sha(clone, "HEAD")
        index = tree_read.index_tree(clone)
        if index != (scan.index_tree or head):
            return "uncommitted staged files outside the recorded index tree"
        seed = (
            scan.index_tree
            or ref_read.chain_tip(clone, ref_read.chain_ref_for(record.name))
            or index
        )
        excluded = (
            sessions_layout.read_untracked_at_start(record)
            | status_read.hidden_in_repo(clone, cfg.sandbox.hide_paths)
            | {".agent6"}
        )
        work = git_read.worktree_tree(clone, seed, excluded)
        if work != (scan.end_tree or tree_read.tree_sha(clone, seed)):
            return "uncommitted files outside the recorded end tree"
        try:
            base = sessions_manifest.read_manifest(record).base_sha
        except sessions_manifest.ManifestError:
            base = ""
        # The origin holds the base's gitlinks. An unrecorded base accounts for none.
        known = tree_read.tree_gitlinks(clone, base) if base else {}
        for tree in {head, index, work}:
            for path, commit in tree_read.tree_gitlinks(clone, tree).items():
                if known.get(path) != commit or os.path.lexists(clone / path / ".git"):
                    return "a gitlink records a nested commit, not the nested checkout's files"
    except (
        errors.GitError,
        OSError,
        detect.IsolationUnavailableError,
        jail_launcher.JailUnavailableError,
    ) as exc:
        return f"could not preserve the child's files: {exc}"
    return ""
