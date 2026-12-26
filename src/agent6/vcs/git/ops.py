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
from collections.abc import Sequence

from agent6 import errors, kinds, terminal
from agent6.vcs import backend
from agent6.vcs.git import command as git_command
from agent6.vcs.git import commit_data, ref_read, tree_read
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


def _advance_run_branch(
    path: pathlib.Path,
    branch: str | None,
    sha: str,
    *,
    expected: str | None,
    env: dict[str, str] | None,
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
        env: The identity the reflog records, as `git_policy.identity_env` gives it; None
            leaves it to git.
    """
    if not branch:
        return
    ref = f"refs/heads/{branch}"
    current = ref_read.chain_tip(path, ref)
    if current is None:
        # The run's first commit creates it.
        git_command.run(path, "update-ref", ref, sha, env_extra=env)
        return
    if expected is not None and current == expected:
        git_command.run(path, "update-ref", ref, sha, expected, env_extra=env)
        _bring_index_forward(path, branch, expected, sha)


def _merge_onto(
    path: pathlib.Path,
    ours: str,
    merge_rev: str,
    message: str,
    *,
    identity: git_read.CommitIdentity | None,
    keep_conflicts: bool,
) -> commit_data.ChainMerge | None:
    """Merge a rev onto a commit; a conflict is kept as markers or returned as None.

    No ref and no file moves: the new commit dangles until the caller moves the chain to it.

    Args:
        path: The repository.
        ours: The commit merged onto.
        merge_rev: The commit to merge in.
        message: The merge commit's message.
        identity: The author and committer overrides.
        keep_conflicts: Commit a conflicted tree with its markers instead of returning None.

    Returns:
        The merge, or None for a conflict not kept.
    """
    theirs = git_command.run(
        path, "rev-parse", "--verify", f"{merge_rev}^{{commit}}"
    ).stdout.strip()
    if ref_read.is_ancestor(path, theirs, ours):
        return commit_data.ChainMerge(merge_rev, ours, merged=False)
    if ref_read.is_ancestor(path, ours, theirs):
        return commit_data.ChainMerge(merge_rev, theirs, merged=True)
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
    return commit_data.ChainMerge(
        merge_rev, sha, merged=True, conflicts=merged.paths, notes=merged.notes
    )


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
    _check_required_filters(path, tree_read.tree_diff_paths(path, from_rev, to_rev), target=to_rev)
    with git_command.temp_root(path, prefix="agent6-chain-") as tmp:
        env = {"GIT_INDEX_FILE": str(tmp / "index")}
        git_command.run(path, "read-tree", from_rev, env_extra=env)
        git_command.run(path, "update-index", "--refresh", env_extra=env, check=False)
        merge = ("read-tree", "--no-sparse-checkout", "-m", "-u", from_rev, to_rev)
        git_command.run(path, *merge, env_extra=env)


def _transfer(
    path: pathlib.Path,
    source: pathlib.Path,
    refspecs: list[str],
    *,
    sender: kinds.JailPolicy | None,
) -> dict[str, str]:
    """Bring commits from a repository on this machine, reading no key of the receiving config.

    The transport runs in `git_fetch.scratch_fetch`'s scratch repository, so no ref of the
    receiving repository moves: `_set_fetched` moves them.

    Args:
        path: The repository fetched into.
        source: The repository fetched from.
        refspecs: What to fetch; a refspec with no destination brings objects alone.
        sender: The source's jail policy, as `fetch_branch` takes it.

    Returns:
        Each ref that a refspec's destination names, and its commit in the source.

    Raises:
        GitError: The fetch failed.
    """
    # Absolute, and local only: git refuses every other transport a global URL rewrite yields.
    return git_fetch.scratch_fetch(
        path,
        str(source.absolute()),
        refspecs,
        protocols="file",
        source=str(source),
        sender=sender,
    )


def _fetch_local(
    path: pathlib.Path,
    source: pathlib.Path,
    refspecs: list[str],
    *,
    sender: kinds.JailPolicy | None,
) -> None:
    """Fetch refs from a repository on this machine, reading no key of the receiving config.

    Args:
        path: The repository fetched into.
        source: The repository fetched from.
        refspecs: What to fetch; a refspec with no destination brings objects alone.
        sender: The source's jail policy, as `fetch_branch` takes it.

    Raises:
        GitError: The fetch failed, or a rule of `_set_fetched` refused a ref; no ref moves
            then.
    """
    fetched = _transfer(path, source, refspecs, sender=sender)
    forced = all(spec.startswith("+") for spec in refspecs)
    _set_fetched(path, source, fetched, forced=forced)


def _set_fetched(
    path: pathlib.Path,
    source: pathlib.Path,
    fetched: dict[str, str],
    *,
    forced: bool,
    update_head_ok: bool = False,
) -> None:
    """Set the refs a transfer brought, all of them or none.

    The scratch repository of the transfer knows neither the receiving repository's refs nor
    its checkouts. So git's two rules are applied here: a branch checked out somewhere is left
    alone, and an update of any ref that no `+` forces must fast-forward.

    Args:
        path: The repository fetched into.
        source: The repository fetched from.
        fetched: Each ref and its commit, as `_transfer` returns them.
        forced: Move a ref whose commit the fetched one does not contain.
        update_head_ok: Move a branch that is checked out.

    Raises:
        GitError: A rule or git refused a ref; no ref moves then.
        RefNotContainedError: The rule was the fast-forward: the fetch brought a commit that
            does not contain the commit its ref is at.
    """
    held = git_fetch.refs(path, *fetched) if fetched else {}
    updates: list[str] = []
    for ref, sha in fetched.items():
        old = held.get(ref, "")
        if old == sha:
            continue
        branch = ref.removeprefix("refs/heads/")
        if branch != ref:
            checkout = None if update_head_ok else ref_read.worktree_of_branch(path, branch)
            if checkout is not None:
                raise errors.GitError(
                    f"refusing to fetch into branch {branch!r}, checked out at {checkout}"
                )
        if old and not forced and not ref_read.is_ancestor(path, old, sha):
            raise errors.RefNotContainedError(
                f"{ref} is at {old[:12]}, which {sha[:12]} from {source} does not contain;"
                " refusing to move it",
                ref=ref,
                held=old,
                fetched=sha,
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
    """Return the tree for merging theirs into ours; a fast-forward takes their tree.

    Args:
        path: The repository.
        ours: The commit merged into; "" for a branch with no commit.
        theirs: The commit merged in.
        merge_base: The base to use instead of the one git would find.

    Returns:
        The tree, and the conflict's paths and notes when git reported one.
    """
    if not ours or ref_read.is_ancestor(path, ours, theirs):
        return commit_data.MergedTree(tree_read.tree_sha(path, theirs), False)
    return _merge_tree(path, ours, theirs, merge_base)


def _bring_index_forward(
    path: pathlib.Path, target: str, old_tip: str, new_tip: str
) -> tuple[str, ...]:
    """Bring a checked-out branch's index and worktree forward after its ref moved.

    Each path the move changed is updated only where it still matches the old tip, so
    the operator's own staged or edited content stays as it is. Without the index half
    `git status` shows a phantom staged reversal; without the worktree half a merge onto
    a reverted checkout leaves the files behind.

    Args:
        path: The repository.
        target: The branch; the checkout is whichever worktree has it checked out.
        old_tip: The tip before the move, or the empty tree for a branch that had no commit.
        new_tip: The tip after it.

    Returns:
        The paths the checkout keeps a third version of, which the move did not reach;
        empty when no live checkout has the branch.
    """
    checkout = ref_read.worktree_of_branch(path, target)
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
