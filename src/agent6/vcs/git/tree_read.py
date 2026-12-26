# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read git trees, commit ranges and diffs and compare the worktree with a chain."""

from __future__ import annotations

import pathlib
from collections.abc import Collection

from agent6.vcs import backend, commit_message
from agent6.vcs.git import command as git_command
from agent6.vcs.git import read as git_read
from agent6.vcs.git import ref_read


@backend.routed
def empty_tree(path: pathlib.Path) -> str:
    """Return the id of the repository's empty tree, the diff base where no commit exists yet.

    git computes it: the id follows the repository's object format, SHA-1 or SHA-256.

    Args:
        path: The repository.

    Returns:
        The id, which git reads as a tree without the object being stored.
    """
    return git_command.run(path, "hash-object", "-t", "tree", "/dev/null").stdout.strip()


@backend.routed
def worktree_matches(path: pathlib.Path, ref: str, paths: Collection[str]) -> bool:
    """Return whether the worktree's content of the paths equals the ref's, ignoring the index.

    Args:
        path: Any directory of the checkout.
        ref: The commit to compare against.
        paths: Repo-relative paths, whichever directory `path` is.

    Returns:
        True when the contents are equal.

    Raises:
        GitError: git could not compare them: a bad ref, or a file it could not read.
    """
    args = ("diff", "--quiet", ref, "--", *(f":(top,literal){p}" for p in sorted(paths)))
    res = git_command.run(path, *args, check=False)
    # `diff --quiet` exits 1 when the contents differ.
    if res.returncode not in (0, 1):
        error = git_command.failure(
            args, res.returncode, res.stdout, res.stderr, argv=res.argv, cwd=path
        )
        raise error
    return res.returncode == 0


@backend.routed
def tree_sha(path: pathlib.Path, rev: str) -> str:
    """Return the tree sha of a commit-ish."""
    return git_command.run(path, "rev-parse", f"{rev}^{{tree}}").stdout.strip()


def chain_dirty(
    path: pathlib.Path, ref: str, fallback_parent: str | None, *, exclude: Collection[str] = ()
) -> bool:
    """Return whether the worktree's content differs from the chain tip's tree.

    Args:
        path: The repository.
        ref: The chain ref.
        fallback_parent: The base when the ref does not exist; None means the empty tree.
        exclude: Repo-relative paths left out of the comparison.

    Returns:
        Whether the trees differ.

    Raises:
        GitError: git could not read the worktree, or the path is not a repository.
    """
    base = ref_read.chain_tip(path, ref) or fallback_parent
    base_tree = tree_sha(path, base) if base else empty_tree(path)
    return base_tree != git_read.worktree_tree(path, base, exclude)


def chain_dirty_paths(
    path: pathlib.Path,
    ref: str,
    fallback_parent: str | None,
    limit: int,
    *,
    exclude: Collection[str] = (),
) -> list[str]:
    """Return the paths whose worktree content differs from the chain tip's tree.

    Args:
        path: The repository.
        ref: The chain ref.
        fallback_parent: The base when the ref does not exist; None means the empty tree.
        limit: The most paths returned.
        exclude: Repo-relative paths left out of the comparison.

    Returns:
        The differing paths, at most the limit.
    """
    base = ref_read.chain_tip(path, ref) or fallback_parent
    base_tree = tree_sha(path, base) if base else empty_tree(path)
    return tree_diff_paths(path, base_tree, git_read.worktree_tree(path, base, exclude))[:limit]


@backend.routed
def tree_gitlinks(path: pathlib.Path, tree: str) -> dict[str, str]:
    """Return the commit the tree names for each nested repository, by its path."""
    entries = git_command.nul_fields(path, "ls-tree", "-r", "-z", "--end-of-options", tree)
    links: dict[str, str] = {}
    for entry in entries:
        meta, _, name = entry.partition("\t")
        if meta.startswith("160000 "):
            links[name] = meta.rpartition(" ")[2]
    return links


@backend.routed
def tree_paths(path: pathlib.Path, ref: str) -> frozenset[str]:
    """Return every path in the ref's tree, spelled as `status -z` spells it.

    Args:
        path: The repository.
        ref: The tree-ish.

    Returns:
        The paths; empty for a ref that does not exist.

    Raises:
        GitError: The ref is not a tree.
    """
    if git_command.run(path, "rev-parse", "--verify", "--quiet", ref, check=False).returncode != 0:
        return frozenset()
    return frozenset(
        filter(
            None,
            git_command.nul_fields(path, "ls-tree", "--full-tree", "-r", "--name-only", "-z", ref),
        )
    )


@backend.routed
def index_tree(path: pathlib.Path) -> str:
    """Return the tree id of the staged content without staging the working copy."""
    return git_command.run(path, "write-tree").stdout.strip()


@backend.routed
def tree_diff_paths(path: pathlib.Path, old_tree: str, new_tree: str) -> list[str]:
    """Return the paths whose content differs between two trees, unquoted.

    Print one through `terminal.printable_name`: a name can hold a newline.

    Args:
        path: The repository.
        old_tree: The tree or commit diffed from.
        new_tree: The tree or commit diffed to.

    Returns:
        The repo-relative paths; empty when the trees match.
    """
    return list(
        filter(
            None,
            git_command.nul_fields(
                path, "diff-tree", "-r", "-z", "--name-only", old_tree, new_tree
            ),
        )
    )


@backend.routed
def commit_count(path: pathlib.Path, base: str, tip: str) -> int | None:
    """Return the number of commits reachable from the tip but not the base.

    Args:
        path: The repository.
        base: The starting commit.
        tip: The tip commit or ref.

    Returns:
        The count, or None for an unreadable range.
    """
    result = git_command.run(
        path, "rev-list", "--count", "--end-of-options", f"{base}..{tip}", "--", check=False
    )
    return int(result.stdout) if result.ok else None


@backend.routed
def list_run_commits(
    path: pathlib.Path, base_sha: str, run_branch: str
) -> tuple[commit_message.CommitRow, ...]:
    """Return the commits on the run branch since the base, oldest first.

    Args:
        path: The repository.
        base_sha: The commit left out with its history, or the empty tree to leave out nothing.
        run_branch: The branch or ref read.

    Returns:
        The commits; empty when git cannot read the range.
    """
    # A body can hold any byte but NUL, so records split on NUL and fields at most twice.
    fmt = "%H%x1f%s%x1f%B"
    res = git_command.run(
        path, "log", "-z", "--reverse", f"--format={fmt}", f"{base_sha}..{run_branch}", check=False
    )
    if not res.ok:
        return ()
    rows: list[commit_message.CommitRow] = []
    for rec in res.stdout.split("\x00"):
        if not rec.strip():
            continue
        fields = rec.split("\x1f", 2)
        if len(fields) >= 3:
            rows.append(
                commit_message.CommitRow(
                    sha=fields[0].strip(), subject=fields[1], message=fields[2]
                )
            )
    return tuple(rows)


@backend.routed
def tree_name_status(
    path: pathlib.Path, old_tree: str, new_tree: str
) -> tuple[tuple[str, str], ...]:
    """Return the status and destination path of each change between two trees.

    Args:
        path: The repository.
        old_tree: The preceding tree.
        new_tree: The tree to commit.

    Returns:
        The pairs in git's order, with rename similarity scores and unquoted paths.
    """
    fields = iter(
        git_command.nul_fields(
            path, "diff-tree", "-r", "--name-status", "-M", "-z", old_tree, new_tree
        )
    )
    pairs: list[tuple[str, str]] = []
    for status in fields:
        if not status:
            continue
        name = next(fields)
        if status.startswith(("R", "C")):
            name = next(fields)
        pairs.append((status, name))
    return tuple(pairs)


@backend.routed
def range_name_status(path: pathlib.Path, base: str, head: str) -> tuple[tuple[str, str], ...]:
    """Return the status letter and path of every change in a range, the deriver's squash input."""
    res = git_command.run(path, "diff", "--name-status", f"{base}..{head}", check=False)
    pairs: list[tuple[str, str]] = []
    for line in res.stdout.splitlines():
        cols = line.split("\t")
        if len(cols) >= 2:
            pairs.append((cols[0][:1], cols[-1]))
    return tuple(pairs)


@backend.routed
def recent_log(path: pathlib.Path, n: int = 20) -> str:
    """Return the last commits as one-line log text; "" when the log cannot be read."""
    res = git_command.run(path, "log", f"-n{n}", "--oneline", check=False)
    return res.stdout if res.ok else ""


@backend.routed
def read_file_at(path: pathlib.Path, ref: str, name: str) -> str:
    """Return a regular file's text at a git ref, or "" when the tree has no such file.

    Args:
        path: The repository.
        ref: The commit or tree to read.
        name: The repository-relative file name.

    Returns:
        The blob's text, with undecodable bytes replaced; symlinks and directories give "".

    Raises:
        GitError: The ref cannot be read or git fails.
    """
    metadata = tree_entry(path, ref, name)
    if metadata.startswith(("100644 blob ", "100755 blob ")):
        return git_command.run(path, "cat-file", "blob", metadata.split()[2]).stdout
    return ""


@backend.routed
def tree_entry(path: pathlib.Path, rev: str, name: str) -> str:
    """Return the `<mode> <type> <sha>` of a tree entry, or "" when the tree has no such entry.

    Args:
        path: The repository.
        rev: The tree or commit.
        name: The entry's path from the repository root, whichever directory `path` is.

    Returns:
        The entry's `<mode> <type> <sha>`, or "".

    Raises:
        GitError: The rev cannot be read or git fails.
    """
    entries = git_command.nul_fields(
        path, "ls-tree", "-z", "--full-tree", rev, "--", name, env_extra=git_read.LITERAL_PATHSPECS
    )
    for entry in entries:
        metadata, _, found = entry.partition("\t")
        if found == name:
            return metadata
    return ""


@backend.routed
def diff_since(path: pathlib.Path, base_sha: str, *, exclude: Collection[str] = ()) -> str:
    """Return the worktree's diff against a base, untracked files included as additions.

    Untracked files are registered with an intent-to-add on a temp copy of the index:
    an intent entry left in the real index turns a later plumbing merge into a staged
    deletion that reads as dirt.

    Args:
        path: The repository.
        base_sha: The diff base.
        exclude: Repo-relative paths left out, each with everything under it: the run's
            `untracked_at_start` and its hidden paths; a review diff showing them as the
            run's additions would have a panel order their removal.

    Returns:
        The diff text.

    Raises:
        GitError: git could not read the base or the worktree.
    """
    specs = [f":(top,exclude,literal){rel}" for rel in sorted(exclude)]
    with git_command.temp_root(path, prefix="agent6-review-diff-") as tmp:
        index_copy = tmp / "index"
        git_command.copy_index(path, index_copy)
        env = {"GIT_INDEX_FILE": str(index_copy)}
        git_read.add_to_index(path, "-N", specs=(".",), exclude=sorted(exclude), env_extra=env)
        return git_command.run(path, "diff", base_sha, "--", ".", *specs, env_extra=env).stdout


@backend.routed
def diff_range(path: pathlib.Path, base_sha: str, ref: str, *, max_bytes: int | None = None) -> str:
    """Return the diff a committed range introduces.

    Args:
        path: The repository.
        base_sha: The range's start.
        ref: Its end.
        max_bytes: Read one byte more than this of a longer diff, which tells that it goes on;
            None reads it all.

    Returns:
        The diff; "" when the range changes nothing.

    Raises:
        GitError: git could not read the range.
    """
    return git_command.run(
        path, "diff", "--end-of-options", f"{base_sha}..{ref}", stdout_limit=max_bytes
    ).stdout


@backend.routed
def revision_diff(path: pathlib.Path, revisions: str) -> str:
    """Return `git diff <revisions>`: a range's changes, or the working tree's against a commit.

    Args:
        path: The repository.
        revisions: A range such as `base..tip`, or one revision.

    Returns:
        The diff, decoded lossily; "" when nothing changed.

    Raises:
        GitError: git could not read the revisions.
    """
    return git_command.run(path, "diff", "--end-of-options", revisions).stdout


@backend.routed
def commit_diff(
    path: pathlib.Path, sha: str, *, max_chars: int = 16384, check: bool = False
) -> str:
    """Return the patch one commit introduced, without its message.

    Args:
        path: The repository.
        sha: The commit.
        max_chars: The maximum number of decoded characters to return.
        check: Raise on a non-zero exit so the checkpoint can record the reason.

    Returns:
        The patch text, or "" on an unchecked non-zero exit.

    Raises:
        GitError: The checked command failed, or git could not run or timed out.
    """
    res = git_command.run(
        path,
        "show",
        "--format=",
        "--no-color",
        "--end-of-options",
        sha,
        "--",
        ".",
        check=check,
        # A character takes at most four bytes, so one cut at the end is past `max_chars`.
        stdout_limit=4 * max_chars,
    )
    if not res.ok:
        return ""
    return res.stdout[:max_chars]
