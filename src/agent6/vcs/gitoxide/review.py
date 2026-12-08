# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.review`: a review's selection and diff through the helper.

A review takes the whole repository: the helper matches no pathspec, so a review limited to
paths refuses.
"""

from __future__ import annotations

import os
import pathlib

import pydantic

from agent6 import errors, path_safety, review_records
from agent6.vcs import review
from agent6.vcs.gitoxide import helper
from agent6.vcs.gitoxide import read as gitoxide_read
from agent6.vcs.gitoxide import review_submodules as gitoxide_review_submodules

_SHA = pydantic.TypeAdapter(helper.Sha)
_SHAS = pydantic.TypeAdapter(list[helper.Sha])
_COMMIT = pydantic.TypeAdapter(helper.Commit)
_TREE_FILES = pydantic.TypeAdapter(list[helper.TreeFile])
_NAME_STATUS = pydantic.TypeAdapter(list[helper.NameStatus])
_BYTES = pydantic.TypeAdapter(helper.Bytes)
_STAT = pydantic.TypeAdapter(str)

# The only pathspec list `comparison` passes for a review of the whole repository.
_WHOLE = (":/",)
_EXCLUDE = ":(top,exclude,icase,literal)"
_PATHS_REFUSED = (
    'under git.backend = "gitoxide" a review takes the whole repository: the agent6-gitoxide'
    ' helper matches no pathspec; set git.backend = "git" to review some paths'
)


def has_parent(root: pathlib.Path, commit: str) -> bool:
    """Return whether a commit records a parent."""
    return bool(helper.run(root, "commit_info", _COMMIT, rev=os.fsencode(commit)).parents)


def merge_base_of(root: pathlib.Path, one: str, two: str) -> str:
    """Return a best common ancestor of two commits, as `git merge-base` prints it.

    Args:
        root: The repository.
        one: A commit.
        two: Another commit.

    Returns:
        The ancestor's sha.

    Raises:
        GitError: The commits share no ancestor.
    """
    bases = helper.run(root, "merge_bases", _SHAS, one=os.fsencode(one), two=os.fsencode(two))
    if not bases:
        raise errors.GitError(f"{one} and {two} share no common ancestor")
    return bases[0]


def _tree_names(repo: pathlib.Path, tree: str) -> set[str]:
    rows = helper.run(repo, "tree_files", _TREE_FILES, rev=os.fsencode(tree))
    return {os.fsdecode(row.path) for row in rows}


def selection(
    root: pathlib.Path,
    repo: pathlib.Path,
    specs: tuple[str, ...],
    *,
    base_commit: str | None,
    base_tree: str,
    head_commit: str | None,
    head_tree: str,
    workspace: path_safety.Workspace,
) -> review.Selection:
    """List a review's paths, and build a working-tree review's head tree without an index.

    Args:
        root: Unused: the whole repository is listed from its root.
        repo: The repository root.
        specs: The pathspecs; anything but the whole repository refuses.
        base_commit: The base commit, or None for none.
        base_tree: The base's tree.
        head_commit: The head commit, or None to review the working tree.
        head_tree: The head commit's tree, or the base's for a working-tree review.
        workspace: The review's hidden-path policy.

    Returns:
        The selection.

    Raises:
        GitError: The review is limited to paths.
    """
    del root  # the whole repository is listed from its root
    if specs != _WHOLE:
        raise errors.GitError(_PATHS_REFUSED)
    if head_commit:
        names = _tree_names(repo, head_tree)
    else:
        names = set(gitoxide_read.tracked_files(repo))
        names |= {n for code, n in gitoxide_read.porcelain_entries(repo) if code == "??"}
    if base_commit:
        names |= _tree_names(repo, base_tree)
    names.discard("")
    hidden = tuple(sorted(name for name in names if workspace.is_denied(repo / name)))
    selected = tuple(sorted(names.difference(hidden)))
    if head_commit or not selected:
        return review.Selection(head_tree, hidden, selected)
    # An untracked repository is listed with its `/` and staged as nothing, as git's index takes it.
    files = [name for name in selected if not name.endswith("/")]
    tree = helper.run(
        repo,
        "tree_with_worktree_paths",
        _SHA,
        tree=os.fsencode(base_tree),
        paths=[os.fsencode(name) for name in files],
    )
    return review.Selection(
        tree,
        hidden,
        selected,
        gitoxide_review_submodules.dirty_paths(repo, selected, workspace),
        tuple(name for name in selected if name.endswith("/")),
    )


def _excluded(name: bytes, exclusions: list[bytes]) -> bool:
    """Return whether an `icase,literal` exclusion names the path or a directory above it."""
    folded = name.lower()
    return any(folded == e or folded.startswith(e + b"/") for e in exclusions)


def comparison_diff(
    root: pathlib.Path,
    repo: pathlib.Path,
    target: review_records.ReviewTarget,
    specs: tuple[str, ...],
    exclusions: list[str],
    workspace: path_safety.Workspace,
) -> tuple[str, str]:
    """Return a review's diff and its stat, the hidden paths left out.

    Args:
        root: Unused: the whole repository is diffed from its root.
        repo: The repository root.
        target: The comparison's trees.
        specs: The pathspecs; anything but the whole repository refuses.
        exclusions: One pathspec per hidden path inside the repository.
        workspace: The review's hidden-path policy.

    Returns:
        The patch and its `diff --stat` text; both empty when the trees match.

    Raises:
        GitError: The review is limited to paths, a rename pairs a hidden path with a shown
            one, or a hidden path escaped the exclusions.
    """
    del root  # the whole repository is diffed from its root
    if specs != _WHOLE or any(not e.startswith(_EXCLUDE) for e in exclusions):
        raise errors.GitError(_PATHS_REFUSED)
    # bytes.lower folds ASCII only, as git's `icase` does.
    excluded = [os.fsencode(e.removeprefix(_EXCLUDE)).lower() for e in exclusions]
    base, head = os.fsencode(target.base_tree), os.fsencode(target.head_tree)
    shown: list[bytes] = []
    for change in helper.run(repo, "name_status", _NAME_STATUS, base=base, head=head):
        sides = [change.path, *([change.old_path] if change.old_path is not None else [])]
        out = [_excluded(side, excluded) for side in sides]
        if all(out):
            continue
        # git filters by pathspec before it pairs renames; the helper pairs them first.
        if any(out):
            raise errors.GitError(
                "Review cannot show a rename between a hidden path and a reviewed one"
            )
        if any(workspace.is_denied(repo / os.fsdecode(side)) for side in sides):
            raise errors.GitError("The review's exclusions cannot enforce its hidden paths")
        shown.append(change.path)
    if not shown:
        return "", ""
    patch = helper.run(repo, "patch", _BYTES, base=base, head=head, paths=shown)
    if not patch:
        return "", ""
    stat = helper.run(repo, "diff_stat", _STAT, base=base, head=head, paths=shown)
    return patch.decode(errors="replace"), stat
