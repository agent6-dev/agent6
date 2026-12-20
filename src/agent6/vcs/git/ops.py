# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Run git for agent6 with hard safety invariants.

No code path here spells a push, a force flag or a history rewrite, so there is
nothing to refuse at runtime (pinned by `test_the_vcs_package_never_spells_a_destructive_verb`);
the one sanctioned exception is `force_delete_squash_merged_branch`. Config can
loosen benign options (auto-stash, branch-per-run) and never these.
"""

from __future__ import annotations

import contextlib
import pathlib
import re
from collections.abc import Collection, Sequence

from agent6 import errors, kinds, terminal
from agent6.vcs import backend
from agent6.vcs.git import command as git_command
from agent6.vcs.git import commit_data
from agent6.vcs.git import fetch as git_fetch
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read

# `git stash drop` prints "Dropped stash@{0} (<sha>)".
_DROPPED_SHA_RE = re.compile(r"^Dropped .*\(([0-9a-f]{7,64})\)", re.MULTILINE)


def _drop_by_sha(path: pathlib.Path, sha: str) -> None:
    """Drop the stash entry with this commit, putting back a bystander taken by mistake.

    `git stash drop` takes a position, and a stash pushed between the lookup and the
    drop shifts every position. git names the commit it dropped: a stranger's is stored
    straight back under its own subject, and agent6's own then stays listed, since a
    second attempt would race the same way.

    Args:
        path: The repository.
        sha: The stash commit; nothing is dropped when no entry has it.

    Raises:
        GitError: The bystander could not be stored back.
    """
    listed = git_command.run(path, "stash", "list", "--format=%gd%x09%H", check=False)
    ref = ""
    for line in listed.stdout.splitlines():
        entry_ref, _, entry_sha = line.partition("\t")
        if entry_sha == sha:
            ref = entry_ref
            break
    if not ref:
        return
    dropped = _DROPPED_SHA_RE.search(
        git_command.run(path, "stash", "drop", ref, check=False).stdout
    )
    if dropped is None:
        return
    taken = dropped.group(1)
    # Prefix either way: an abbreviated oid must not read as a stranger's stash.
    if sha.startswith(taken) or taken.startswith(sha):
        return
    # The stash commit's subject is the reflog's "On <branch>: <message>".
    subject = git_command.run(path, "log", "-1", "--format=%s", taken, check=False).stdout.strip()
    subject = subject or "restored by agent6"
    store = git_command.run(
        path, "stash", "store", "-m", subject, taken, env_extra=git_policy.ref_env(), check=False
    )
    if not store.ok:
        # The commit still exists under `taken`, so the message carries the recovery.
        detail = store.stderr.strip() or store.stdout.strip() or f"exit {store.returncode}"
        raise errors.GitError(
            f"a stash pushed concurrently ({subject!r}) was taken by a raced drop and "
            f"putting it back failed ({detail}); restore it with:\n"
            f"    git stash store -m {subject!r} {taken}"
        )


@backend.routed
def force_delete_squash_merged_branch(path: pathlib.Path, branch: str) -> bool:
    """Force-delete a squash-merged run branch, the one sanctioned force-delete.

    The safe delete refuses a squash-merged branch, since its commits are not reachable
    from the base even though its content is. Only `sessions prune --delete-squashed`
    calls this, for a branch the manifest confirms was squash-merged.

    Args:
        path: The repository.
        branch: The branch.

    Returns:
        True when deleted.
    """
    return git_command.run(path, "branch", "-D", branch, check=False).ok


def _check_required_filters(
    path: pathlib.Path, paths: Sequence[str], *, target: str | None = None
) -> None:
    """Refuse before git removes files it cannot check out.

    Args:
        path: The repository.
        paths: The file to restore, or the paths that differ between two trees.
        target: The incoming tree, whose attributes git can use during checkout.

    Raises:
        GitError: A path carries a required filter agent6 does not run.
    """
    if not paths:
        return
    flags = git_policy.git_hardening_flags(path)
    # A checkout can take attributes from the incoming tree or the worktree.
    sources = ((), (f"--source={target}",)) if target is not None else ((),)
    stdin = "\0".join(paths)
    names = [
        git_command.nul_fields(
            path, "check-attr", *source, "-z", "--stdin", "filter", stdin_text=stdin
        )[2::3]
        for source in sources
    ]
    checked: set[str] = set()
    for rel, *filters in zip(paths, *names, strict=True):
        for name in filters:
            if name in checked:
                continue
            checked.add(name)
            if not (note := git_policy.required_filter_note(flags, name, path)):
                continue
            required = git_command.run(
                path, "config", "--type=bool", "--get", f"filter.{name}.required", check=False
            )
            if required.stdout.strip() == "true":
                reason = (
                    f"checkout refused at {terminal.printable_name(rel)}."
                    if target is not None
                    else f"{rel} was not restored: git would delete it and then fail on its filter."
                )
                raise errors.GitError(f"{reason}\n{note}")


@backend.routed
def chain_commit(
    path: pathlib.Path,
    message: str,
    *,
    ref: str,
    fallback_parent: str | None,
    trailers: dict[str, str] | None = None,
    identity: git_read.CommitIdentity | None = None,
    also_branch: str | None = None,
    exclude: Collection[str] = (),
) -> str | None:
    """Record the worktree's content on the run's commit chain, touching no checkout.

    The tree is staged into a temp index and committed parented on the ref's current
    value: the ref is the chain state, so resume and concurrent runs compose without
    bookkeeping.

    Args:
        path: The repository.
        message: The commit message.
        ref: The chain ref, advanced to the new commit.
        fallback_parent: The parent when the ref does not exist yet, HEAD at run start;
            None makes a root commit in an unborn repo.
        trailers: Trailer lines appended to the message.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref; a checked-out one has its
            index brought forward.
        exclude: Repo-relative paths kept out, each with everything under it: the run's
            `untracked_at_start` and its hidden paths.

    Returns:
        The new sha, or None when the tree equals the parent's.
    """
    parent = git_read.chain_tip(path, ref) or fallback_parent
    tree = git_read.worktree_tree(path, parent, exclude)
    parent_args: list[str] = []
    if parent is not None:
        if git_read.tree_sha(path, parent) == tree:
            return None
        parent_args = ["-p", parent]
    full_message = commit_data.full_message(message, trailers, identity)
    # The message holds model text, so it goes on stdin; `-F` keeps the bytes `-m` would complete.
    if full_message and not full_message.endswith("\n"):
        full_message += "\n"
    sha = git_command.run(
        path,
        "commit-tree",
        tree,
        *parent_args,
        "-F",
        "-",
        env_extra=git_policy.identity_env(identity),
        stdin_text=full_message,
    ).stdout.strip()
    git_command.run(path, "update-ref", ref, sha)
    _advance_run_branch(path, also_branch, sha, expected=parent)
    return sha


def _advance_run_branch(
    path: pathlib.Path, branch: str | None, sha: str, *, expected: str | None
) -> None:
    """Move the run's visible branch to the sha, only from the tip the commit was built on.

    A compare-and-swap: a bare `update-ref` would rewind the operator's own commit on
    the branch. A branch that moved keeps its tip; the chain ref is the record either
    way. A checked-out branch has its index and worktree brought forward.

    Args:
        path: The repository.
        branch: The branch; None does nothing.
        sha: The new tip.
        expected: The tip the branch must still be at; None only creates a missing branch.
    """
    if not branch:
        return
    ref = f"refs/heads/{branch}"
    current = git_read.chain_tip(path, ref)
    if current is None:
        git_command.run(path, "update-ref", ref, sha)  # the run's first commit creates it
        return
    if expected is not None and current == expected:
        git_command.run(path, "update-ref", ref, sha, expected)
        _bring_index_forward(path, branch, expected, sha)


@backend.routed
def chain_merge(
    path: pathlib.Path,
    merge_rev: str,
    message: str,
    *,
    ref: str,
    fallback_parent: str | None = None,
    identity: git_read.CommitIdentity | None = None,
    also_branch: str | None = None,
) -> str | None:
    """Merge a rev into the chain without touching HEAD, and sync the worktree to it.

    A rev descending from the tip fast-forwards instead of stacking an empty merge.

    Args:
        path: The repository.
        merge_rev: The commit to merge in.
        message: The merge commit's message.
        ref: The chain ref, advanced to the result.
        fallback_parent: The base when the ref does not exist yet.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref.

    Returns:
        The new tip, the old one when it already contained the rev, or None on a
        textual conflict, which leaves the chain and worktree untouched.

    Raises:
        GitError: The ref does not exist and no fallback parent was given.
    """
    merged = _chain_merge(
        path,
        merge_rev,
        message,
        ref=ref,
        fallback_parent=fallback_parent,
        identity=identity,
        also_branch=also_branch,
        keep_conflicts=False,
    )
    return None if merged is None else merged.sha


@backend.routed
def merge_conflicts(path: pathlib.Path, ours: str, theirs: str) -> tuple[str, ...]:
    """Return the paths git cannot merge between two commits, moving nothing.

    Args:
        path: The repository.
        ours: The commit merged onto.
        theirs: The commit merged in.

    Returns:
        The conflicted paths; empty when the two merge clean.
    """
    return _merge_tree(path, ours, theirs, merge_base=None).paths


@backend.routed
def chain_merge_with_markers(
    path: pathlib.Path,
    merge_rev: str,
    message: str,
    *,
    ref: str,
    fallback_parent: str | None = None,
    identity: git_read.CommitIdentity | None = None,
    also_branch: str | None = None,
) -> commit_data.ChainMerge:
    """Merge a rev into the chain, committing a conflict's markers for the run to resolve.

    The merge commit's tree is what `git merge` would leave in a worktree: the clean merge
    where it merges, both sides between markers where it does not (one side for a binary or
    a modify/delete, named in the notes). The worktree follows it, so the resumed run's first
    task is the conflicts.

    Args:
        path: The repository.
        merge_rev: The commit to merge in.
        message: The merge commit's message.
        ref: The chain ref, advanced to the result.
        fallback_parent: The base when the ref does not exist yet.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref.

    Returns:
        The tip, whether a merge commit was made and the conflicted paths.

    Raises:
        GitError: The ref does not exist and no fallback parent was given, or the worktree
            holds an edit in a file the merge changes (nothing moves then).
    """
    merged = _chain_merge(
        path,
        merge_rev,
        message,
        ref=ref,
        fallback_parent=fallback_parent,
        identity=identity,
        also_branch=also_branch,
        keep_conflicts=True,
    )
    assert merged is not None  # a kept conflict is a result, never None
    return merged


def _chain_merge(
    path: pathlib.Path,
    merge_rev: str,
    message: str,
    *,
    ref: str,
    fallback_parent: str | None,
    identity: git_read.CommitIdentity | None,
    also_branch: str | None,
    keep_conflicts: bool,
) -> commit_data.ChainMerge | None:
    """Merge a rev into the chain; a conflict is kept as markers or returned as None.

    Args:
        path: The repository.
        merge_rev: The commit to merge in.
        message: The merge commit's message.
        ref: The chain ref, advanced to the result.
        fallback_parent: The base when the ref does not exist yet.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref.
        keep_conflicts: Commit a conflicted tree with its markers instead of returning None.

    Returns:
        The merge, or None for a conflict not kept.

    Raises:
        GitError: The ref does not exist and no fallback parent was given.
    """
    ours = git_read.chain_tip(path, ref) or fallback_parent
    if ours is None:
        raise errors.GitError(f"chain ref {ref} does not exist and no fallback parent was given")
    theirs = git_command.run(
        path, "rev-parse", "--verify", f"{merge_rev}^{{commit}}"
    ).stdout.strip()
    if git_read.is_ancestor(path, theirs, ours):
        return commit_data.ChainMerge(merge_rev, ours, merged=False)
    merged = commit_data.MergedTree("", False)
    if git_read.is_ancestor(path, ours, theirs):
        sha = theirs
    else:
        merged = _merge_tree(path, ours, theirs, merge_base=None)
        if merged.conflicted and not keep_conflicts:
            return None
        sha = git_command.run(
            path,
            "commit-tree",
            merged.tree,
            "-p",
            ours,
            "-p",
            theirs,
            "-m",
            commit_data.full_message(message, None, identity),
            env_extra=git_policy.identity_env(identity),
        ).stdout.strip()
    # The worktree first: a file it cannot move (an edit the run never committed) refuses
    # here and leaves the refs where they were; the new commit dangles until they move.
    sync_worktree(path, ours, sha)
    git_command.run(path, "update-ref", ref, sha)
    _advance_run_branch(path, also_branch, sha, expected=ours)
    return commit_data.ChainMerge(
        merge_rev, sha, merged=True, conflicts=merged.paths, notes=merged.notes
    )


@backend.routed
def chain_continue_from(
    path: pathlib.Path,
    head: str,
    message: str,
    *,
    ref: str,
    tip: str,
    identity: git_read.CommitIdentity | None = None,
    also_branch: str | None = None,
) -> str:
    """Make the chain continue from a commit that already holds its merged work.

    Refs only move forward: a tip the commit descends from fast-forwards to it, and any other
    tip gets a commit with the head's tree and both as parents, so the run's earlier commits
    stay reachable. No checkout and no working tree is touched.

    Args:
        path: The repository.
        head: The commit to continue from.
        message: The two-parent commit's message, if one is needed.
        ref: The chain ref, moved to the result.
        tip: The run's merged tip.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref.

    Returns:
        The commit the chain continues from; the tip itself when it already holds the head.
    """
    if git_read.is_ancestor(path, head, tip):
        sha = tip
    elif git_read.is_ancestor(path, tip, head):
        sha = head
    else:
        sha = git_command.run(
            path,
            "commit-tree",
            f"{head}^{{tree}}",
            "-p",
            tip,
            "-p",
            head,
            "-m",
            commit_data.full_message(message, None, identity),
            env_extra=git_policy.identity_env(identity),
        ).stdout.strip()
    git_command.run(path, "update-ref", ref, sha)
    _advance_run_branch(path, also_branch, sha, expected=tip)
    return sha


@backend.routed
def sync_worktree(path: pathlib.Path, from_rev: str, to_rev: str) -> None:
    """Move the worktree's files from one tree to another through a temp index.

    HEAD and the shared index stay untouched. The worktree must match the first tree,
    the chain invariant after a chain commit. The temp index is refreshed before the
    merge: `read-tree` records no stat data, and the merge touches only entries it can
    prove up to date. The merge applies no sparse-checkout pattern: against a temp index
    that marks no entry skipped, git would delete each file it finds outside the patterns.

    Args:
        path: The repository.
        from_rev: The tree the worktree holds.
        to_rev: The tree to move it to.
    """
    _check_required_filters(path, git_read.tree_diff_paths(path, from_rev, to_rev), target=to_rev)
    with git_command.temp_root(path, prefix="agent6-chain-") as tmp:
        env = {"GIT_INDEX_FILE": str(tmp / "index")}
        git_command.run(path, "read-tree", from_rev, env_extra=env)
        git_command.run(path, "update-index", "--refresh", env_extra=env, check=False)
        merge = ("read-tree", "--no-sparse-checkout", "-m", "-u", from_rev, to_rev)
        git_command.run(path, *merge, env_extra=env)


def _fetch_local(
    path: pathlib.Path,
    source: pathlib.Path,
    refspecs: list[str],
    *,
    sender: kinds.JailPolicy | None,
    update_head_ok: bool = False,
) -> None:
    """Fetch from a repository on this machine, reading no key of the receiving config.

    The transport runs in `git_fetch.scratch_fetch`'s scratch repository, which has neither
    the receiving repository's refs nor its checkouts. So git's two rules are applied here:
    a branch checked out somewhere is left alone, and an update of any ref that no `+`
    forces must fast-forward.

    Args:
        path: The repository fetched into.
        source: The repository fetched from.
        refspecs: What to fetch; a refspec with no destination brings objects alone.
        sender: The source's jail policy, as `fetch_branch` takes it.
        update_head_ok: Move a branch that is checked out.

    Raises:
        GitError: The fetch failed, or a rule refused a ref; no ref moves then.
    """
    # Absolute, and local only: git refuses every other transport a global URL rewrite yields.
    fetched = git_fetch.scratch_fetch(
        path,
        str(source.absolute()),
        refspecs,
        protocols="file",
        source=str(source),
        sender=sender,
    )
    forced = all(spec.startswith("+") for spec in refspecs)
    held = git_fetch.refs(path, *fetched) if fetched else {}
    updates: list[str] = []
    for ref, sha in fetched.items():
        old = held.get(ref, "")
        if old == sha:
            continue
        branch = ref.removeprefix("refs/heads/")
        if branch != ref:
            checkout = None if update_head_ok else git_read.worktree_of_branch(path, branch)
            if checkout is not None:
                raise errors.GitError(
                    f"refusing to fetch into branch {branch!r}, checked out at {checkout}"
                )
        if old and not forced and not git_read.is_ancestor(path, old, sha):
            raise errors.GitError(
                f"{ref} is at {old[:12]}, which {sha[:12]} from {source} does not contain;"
                " refusing to move it"
            )
        # An unforced update names the value it was checked against: a ref that moved
        # meanwhile fails the whole update.
        expected = "" if forced else f" {old or '0' * len(sha)}"
        updates.append(f"update {ref} {sha}{expected}\n")
    if updates:
        git_command.run(
            path,
            "update-ref",
            "-m",
            f"agent6: fetch {source}",
            "--stdin",
            stdin_text="".join(updates),
            env_extra=git_policy.ref_env(),
        )


def _merge_tree(
    path: pathlib.Path, ours: str, theirs: str, merge_base: str | None
) -> commit_data.MergedTree:
    """Merge two commits into a tree without touching the worktree.

    Args:
        path: The repository.
        ours: The first parent.
        theirs: The commit merged in.
        merge_base: The base to use instead of the one git would find.

    Returns:
        The tree, and the conflict's paths and notes when git reported one.

    Raises:
        GitError: The merge failed outright; on an unsupported git, the error says so.
    """
    base = [f"--merge-base={merge_base}"] if merge_base else []
    args = ("merge-tree", "--write-tree", "--name-only", *base, ours, theirs)
    res = git_command.run(path, *args, check=False)
    lines = res.stdout.splitlines()
    if res.returncode == 1 and lines:
        # The tree oid, the conflicted paths, a blank line, then git's messages.
        paths: list[str] = []
        rest = iter(lines[1:])
        for line in rest:
            if not line.strip():
                break
            paths.append(line)
        notes = tuple(line.strip() for line in rest if line.startswith("CONFLICT"))
        return commit_data.MergedTree(lines[0].strip(), True, tuple(paths), notes)
    if res.returncode != 0 or not lines:
        error = git_command.failure(
            args, res.returncode, res.stdout, res.stderr, argv=res.argv, cwd=path
        )
        raise error
    return commit_data.MergedTree(lines[0].strip(), False)


def _merged_tree(
    path: pathlib.Path, ours: str, theirs: str, merge_base: str | None
) -> commit_data.MergedTree:
    """Return the tree for merging theirs into ours; a fast-forward takes their tree."""
    if git_read.is_ancestor(path, ours, theirs):
        return commit_data.MergedTree(git_read.tree_sha(path, theirs), False)
    return _merge_tree(path, ours, theirs, merge_base)


@backend.routed
def holds_content(
    path: pathlib.Path, target: str, rev: str, *, merge_base: str | None = None
) -> bool:
    """Return whether merging a rev into the target would leave its tree unchanged.

    True for a rev the target contains, and for work the target took in by hand (a squash,
    a cherry-pick, a rebase). A later change of the same lines on the target conflicts.

    Args:
        path: The repository.
        target: The commit that may hold the content.
        rev: The commit whose changes are looked for.
        merge_base: The base instead of the one git would find.

    Returns:
        False on a conflict or when the merge would change a file.

    Raises:
        GitError: A commit is missing, or git cannot merge trees.
    """
    merged = _merged_tree(path, target, rev, merge_base)
    return not merged.conflicted and merged.tree == git_read.tree_sha(path, target)


@backend.routed
def plumb_merge(
    path: pathlib.Path,
    target: str,
    merge_rev: str,
    *,
    method: str,
    message: str | None = None,
    identity: git_read.CommitIdentity | None = None,
    merge_base: str | None = None,
) -> commit_data.MergeResult:
    """Merge a rev into a branch with plumbing only: no checkout, no clean-tree requirement.

    The operator's worktree is never the medium, so a worktree carrying the run's own
    work does not block the merge. When the target is checked out, the index entries
    the merge changed and the operator did not are brought forward.

    Args:
        path: The repository.
        target: The target branch.
        merge_rev: The commit to merge.
        method: "merge" (a two-parent commit), "squash" (a single-parent commit) or
            "ff_only" (the ref moves to the rev).
        message: The merge commit's message.
        identity: The author and committer overrides.
        merge_base: The base instead of the one git would find: a run squash-merged
            earlier is content the target holds under a commit unrelated to the chain.

    Returns:
        The result; a rev the target already contains returns the unchanged tip, and a
        conflict moves nothing and lists the paths.

    Raises:
        GitError: The "ff_only" method cannot fast-forward, or the target moved concurrently.
    """
    ref = f"refs/heads/{target}"
    ours = git_command.run(path, "rev-parse", "--verify", f"{ref}^{{commit}}").stdout.strip()
    theirs = git_command.run(
        path, "rev-parse", "--verify", f"{merge_rev}^{{commit}}"
    ).stdout.strip()
    if git_read.is_ancestor(path, theirs, ours):
        return commit_data.MergeResult(ours, False, ())
    if method == "ff_only":
        if not git_read.is_ancestor(path, ours, theirs):
            raise errors.GitError(
                f"{target!r} has moved; a fast-forward to {merge_rev!r} is impossible"
            )
        sha = theirs
    else:
        made = merge_commit(
            path,
            ours,
            theirs,
            method=method,
            message=message or f"Merge {merge_rev}",
            identity=identity,
            merge_base=merge_base,
        )
        if made.conflicted or made.merged_sha == ours:
            return made
        sha = made.merged_sha
    # Compare-and-swap: refuses when the target moved concurrently.
    git_command.run(path, "update-ref", ref, sha, ours)
    return commit_data.MergeResult(sha, False, (), _bring_index_forward(path, target, ours, sha))


@backend.routed
def merge_commit(
    path: pathlib.Path,
    ours: str,
    theirs: str,
    *,
    method: str,
    message: str,
    identity: git_read.CommitIdentity | None = None,
    merge_base: str | None = None,
) -> commit_data.MergeResult:
    """Make a squash or two-parent merge commit without moving any ref.

    `merge_tasks` chains these commits off the target and moves it once at the end, so
    a conflict in a later range leaves the target unchanged.

    Args:
        path: The repository.
        ours: The target commit.
        theirs: The commit to merge into it.
        method: "squash" (one parent) or "merge" (two parents).
        message: The commit message.
        identity: The author and committer overrides.
        merge_base: The base instead of the one git would find.

    Returns:
        The new commit as `merged_sha`; `ours` when theirs adds nothing to it; or the
        conflict, which lists its paths.
    """
    merged = _merged_tree(path, ours, theirs, merge_base)
    if merged.conflicted:
        return commit_data.MergeResult("", True, merged.paths)
    tree = merged.tree
    if tree == git_read.tree_sha(path, ours):
        return commit_data.MergeResult(ours, False, ())  # Same content: no new commit.
    text = message
    trailer = identity.trailer if identity else None
    if trailer and trailer not in text:
        text = f"{text}\n\n{trailer}"
    parent_args = ["-p", ours] if method == "squash" else ["-p", ours, "-p", theirs]
    sha = git_command.run(
        path,
        "commit-tree",
        tree,
        *parent_args,
        "-m",
        text,
        env_extra=git_policy.identity_env(identity),
    ).stdout.strip()
    return commit_data.MergeResult(sha, False, ())


def _bring_index_forward(
    path: pathlib.Path, target: str, old_tip: str, new_tip: str
) -> tuple[str, ...]:
    """Bring a checked-out branch's index and worktree forward after its ref moved.

    Each path the move changed is updated only where it still matches the old tip, so
    the operator's own staged or edited content stays as it is. Without the index half
    `git git_read.status` shows a phantom staged reversal; without the worktree half a merge onto
    a reverted checkout leaves the files behind.

    Args:
        path: The repository.
        target: The branch; the checkout is whichever worktree has it checked out.
        old_tip: The tip before the move.
        new_tip: The tip after it.

    Returns:
        The paths the checkout keeps a third version of, which the move did not reach;
        empty when no live checkout has the branch.
    """
    checkout = git_read.worktree_of_branch(path, target)
    if checkout is None or not checkout.is_dir():
        return ()
    path = checkout
    records = git_command.nul_fields(
        path, "diff-tree", "-r", "--no-renames", "-z", old_tip, new_tip
    )
    staged = {
        entry.split("\t", 1)[1]: entry.split("\t", 1)[0].split()
        for entry in git_command.nul_fields(path, "ls-files", "--stage", "-z")
        if "\t" in entry
    }  # path -> [mode, sha, stage]
    # path -> `<mode> <sha>`; mode 000000 is no entry (a merge-side deletion or addition).
    updates: dict[str, str] = {}
    olds: dict[str, str] = {}
    news: dict[str, str] = {}
    i = 0
    while i + 1 < len(records):
        meta, rel = records[i], records[i + 1]
        i += 2
        if not meta.startswith(":"):
            continue
        old_mode, new_mode, old_sha, new_sha, _status = meta[1:].split(" ")[:5]
        entry = staged.get(rel)
        if (entry is None and old_mode == _NO_ENTRY) or (
            entry is not None and entry[0] == old_mode and entry[1] == old_sha
        ):
            updates[rel] = f"{new_mode} {new_sha}"
        # Symlinks and submodule pointers are left to the operator, never named as left behind.
        if not {old_mode, new_mode} & {"120000", "160000"}:
            olds[rel], news[rel] = f"{old_mode} {old_sha}", f"{new_mode} {new_sha}"
    left = _bring_worktree_forward(path, old_tip, olds, news)
    if updates:
        git_command.run(path, "update-index", "-z", "--index-info", stdin_text=_index_info(updates))
    return left


_NO_ENTRY = "000000"


def _index_info(entries: dict[str, str]) -> str:
    """Return `update-index -z --index-info` input setting each path to its `<mode> <sha>`."""
    return "".join(f"{entry}\t{rel}\0" for rel, entry in entries.items())


def _bring_worktree_forward(
    path: pathlib.Path, old_tip: str, olds: dict[str, str], news: dict[str, str]
) -> tuple[str, ...]:
    """Move the checkout's files that still hold the old tip's content to the new tip's.

    git compares and writes the files in one two-way merge. It follows no link out of the
    checkout, writes no path it would not check out (`..`, `.git`), and where it refuses
    one path it moves none. An added path moves only where nothing exists.

    Args:
        path: The checkout.
        old_tip: The tip before the move.
        olds: Each changed file's `<mode> <sha>` at the old tip.
        news: Each changed file's `<mode> <sha>` at the new tip.

    Returns:
        The paths that do not hold the new tip's content afterwards.
    """
    try:
        behind = _lacking(path, news)
        moving = behind - _lacking(path, {rel: olds[rel] for rel in behind})
        if moving:
            target = _tree_with_entries(path, old_tip, {rel: news[rel] for rel in moving})
            with contextlib.suppress(errors.GitError):
                sync_worktree(path, old_tip, target)
            behind = _lacking(path, news)
    except (errors.GitError, OSError):
        return tuple(news)  # nothing is known to hold the new content
    return tuple(rel for rel in news if rel in behind)


def _lacking(path: pathlib.Path, entries: dict[str, str]) -> set[str]:
    """Return the paths whose file in the checkout is not the given entry, as git compares them.

    A missing file, a file behind a link and a path git refuses to index (`..`, `.git`) all
    lack their blob. Where the entry is none, the path lacks it when anything exists there.

    Args:
        path: The checkout.
        entries: Each path's `<mode> <sha>`.

    Returns:
        The paths.
    """
    blobs = {rel: entry for rel, entry in entries.items() if not entry.startswith(_NO_ENTRY)}
    lacking = {
        rel for rel in entries.keys() - blobs.keys() if (path / rel).exists(follow_symlinks=False)
    }
    if not blobs:
        return lacking
    with git_command.temp_root(path, prefix="agent6-compare-") as tmp:
        env = {"GIT_INDEX_FILE": str(tmp / "index")}
        git_command.run(
            path, "update-index", "-z", "--index-info", env_extra=env, stdin_text=_index_info(blobs)
        )
        git_command.run(path, "update-index", "--refresh", env_extra=env, check=False)
        indexed = set(git_command.nul_fields(path, "ls-files", "-z", env_extra=env))
        changed = set(
            git_command.nul_fields(path, "diff-files", "--name-only", "-z", env_extra=env)
        )
        return lacking | (blobs.keys() - indexed) | (blobs.keys() & changed)


def _tree_with_entries(path: pathlib.Path, tree: str, entries: dict[str, str]) -> str:
    """Return a tree equal to `tree` with each path set to its `<mode> <sha>`.

    Mode 000000 drops the path, and git leaves out a path it would not check out.

    Args:
        path: The repository.
        tree: The tree to start from.
        entries: Each path's `<mode> <sha>`.

    Returns:
        The tree sha.
    """
    with git_command.temp_root(path, prefix="agent6-tree-") as tmp:
        env = {"GIT_INDEX_FILE": str(tmp / "index")}
        git_command.run(path, "read-tree", tree, env_extra=env)
        git_command.run(
            path,
            "update-index",
            "-z",
            "--index-info",
            env_extra=env,
            stdin_text=_index_info(entries),
        )
        return git_command.run(path, "write-tree", env_extra=env).stdout.strip()
