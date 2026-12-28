# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.read` and the shared readers for the gitoxide helper.

Each twin has the name and signature of the git module's routed function and answers as it
does. A name git prints is decoded with surrogateescape, so it goes back to the helper byte for
byte.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Collection, Sequence

import pydantic

from agent6 import errors
from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper

_BYTES = pydantic.TypeAdapter(helper.Bytes)
_BYTES_LIST = pydantic.TypeAdapter(list[helper.Bytes])
_SHA = pydantic.TypeAdapter(helper.Sha)
_SHAS = pydantic.TypeAdapter(list[helper.Sha])
_FLAG = pydantic.TypeAdapter(bool)
_NOTHING = pydantic.TypeAdapter(None)
_HEAD = pydantic.TypeAdapter(helper.Head)
_LOG = pydantic.TypeAdapter(list[helper.Commit])
_STATUS = pydantic.TypeAdapter(list[helper.StatusRow])


def _names(raw: Sequence[bytes]) -> tuple[str, ...]:
    return tuple(os.fsdecode(name) for name in raw)


def _resolves(path: pathlib.Path, spec: str) -> str | None:
    """Return the object a revision names, or None where git's `rev-parse --verify` fails."""
    try:
        return helper.run(path, "resolve", _SHA, spec=os.fsencode(spec))
    except (helper.NoAnswer, helper.NotARepository):
        return None


def _log(
    path: pathlib.Path, tips: Sequence[str], hidden: Sequence[str] = (), *, limit: int | None = None
) -> list[helper.Commit]:
    return helper.run(
        path,
        "log",
        _LOG,
        tips=[os.fsencode(t) for t in tips],
        hidden=[os.fsencode(h) for h in hidden],
        limit=limit,
    )


def _log_since(path: pathlib.Path, base: str | None, tip: str) -> list[helper.Commit]:
    """Return the commits of git's `base..tip`, newest first.

    Args:
        path: The repository.
        base: The commit left out with its history; None or the empty tree leaves out nothing.
        tip: The commit or ref the history is read from.

    Returns:
        The commits.
    """
    # The helper hides the history of a commit only, and refuses a tree.
    hidden = [base] if base and base != helper.run(path, "empty_tree", _SHA) else []
    return _log(path, [tip], hidden)


def subject(message: str) -> str:
    """Return git's `%s` of a commit message: the first paragraph, its lines joined by spaces."""
    return " ".join(message.strip("\n").split("\n\n", 1)[0].split("\n")).strip()


def verify_git_identity(path: pathlib.Path, identity: git_read.CommitIdentity) -> tuple[str, str]:
    """Resolve the author identity future commits use.

    Per field: the `[git.commit]` override, then `GIT_COMMITTER_*`, then the repository's own
    config. The helper reads no global or system git config.

    Args:
        path: The repository.
        identity: The configured overrides.

    Returns:
        The name and email.

    Raises:
        GitError: Either field is empty after every source.
    """
    found: list[str] = []
    for key, override, variable in (
        ("user.name", identity.name, "GIT_COMMITTER_NAME"),
        ("user.email", identity.email, "GIT_COMMITTER_EMAIL"),
    ):
        value = override or os.environ.get(variable, "").strip()
        if not value:
            values = helper.run(path, "config_values", _BYTES_LIST, key=key.encode())
            value = os.fsdecode(values[-1]).strip() if values else ""
        found.append(value)
    name, email = found
    return git_read.checked_identity(name, email, gitoxide=True)


def request_identity(
    path: pathlib.Path, identity: git_read.CommitIdentity | None = None
) -> tuple[bytes, bytes]:
    """Return the identity a request that writes a commit or a reflog carries.

    The helper takes none from a config file, so it is `verify_git_identity`'s, as bytes.

    Args:
        path: The repository.
        identity: The configured overrides; None has none.

    Returns:
        The name and email.
    """
    name, email = verify_git_identity(path, identity or git_read.CommitIdentity())
    return os.fsencode(name), os.fsencode(email)


def is_git_repo(path: pathlib.Path) -> bool:
    """Return whether the path is inside a git work tree that git can read."""
    return toplevel(path) is not None


def tracked_under(path: pathlib.Path, pathspec: str) -> bool:
    """Return whether the index tracks a path under the pathspec."""
    spec = pathspec.rstrip("/")
    return any(f == spec or f.startswith(f"{spec}/") for f in tracked_files(path))


def is_ignored(path: pathlib.Path, name: str) -> bool:
    """Return whether git would ignore an untracked path of the repository."""
    return not unignored(path, (name,))


def toplevel(path: pathlib.Path) -> pathlib.Path | None:
    """Return the enclosing work tree's root; None outside a readable repo or inside `.git`."""
    try:
        root = helper.run(path, "toplevel", _BYTES)
    except (helper.NotARepository, errors.UnreadableRepositoryError):
        return None
    return pathlib.Path(os.fsdecode(root))


def separate_git_dir(checkout: pathlib.Path) -> pathlib.Path | None:
    """Return the git dir that a `.git` file names, or None when it names none."""
    try:
        git_dir = helper.run(checkout, "common_dir", _BYTES)
    except errors.UnreadableRepositoryError:
        return None
    return pathlib.Path(os.fsdecode(git_dir)).resolve()


def porcelain_entries(path: pathlib.Path, *, ignored: bool = False) -> list[tuple[str, str]]:
    """Return the status code and repo-relative path of every changed or untracked file."""
    try:
        rows = helper.run(path, "status", _STATUS, ignored=ignored)
    except helper.NotARepository:
        return []
    return [(row.index + row.worktree, os.fsdecode(row.path)) for row in rows]


def unignored(path: pathlib.Path, candidates: tuple[str, ...]) -> tuple[str, ...]:
    """Return the repo-relative candidates git does not ignore."""
    if not candidates:
        return ()
    kept = helper.run(path, "unignored", _BYTES_LIST, paths=[os.fsencode(c) for c in candidates])
    return _names(kept)


def gitlinks(path: pathlib.Path, specs: Sequence[str] = (":/",)) -> tuple[str, ...]:
    """Return the nested repositories the index records under the pathspecs."""
    found = helper.run(path, "gitlinks", _BYTES_LIST, specs=[os.fsencode(s) for s in specs])
    return tuple(sorted(_names(found)))


def add_to_index(
    path: pathlib.Path,
    *flags: str,
    specs: Sequence[str] = (":/",),
    exclude: Collection[str] = (),
    env_extra: dict[str, str] | None = None,
) -> None:
    """Stage the pathspecs, recording a nested repository as its gitlink.

    Args:
        path: Any directory of the checkout.
        *flags: The flags of `git add`.
        specs: The pathspecs to add; the whole tree by default.
        exclude: Paths from the repository root left as the index has them, each with
            everything under it.
        env_extra: Refused when it names a variable: the helper stages into the shared index
            only.

    Raises:
        GitError: `env_extra` names a variable.
    """
    if env_extra:
        raise errors.GitError(
            "agent6-gitoxide add_to_index stages into the shared index only, not "
            + ", ".join(sorted(env_extra))
        )
    if not specs:
        return
    helper.run(
        path,
        "add_to_index",
        _NOTHING,
        specs=[os.fsencode(s) for s in specs],
        exclude=[os.fsencode(e) for e in sorted(exclude)],
        flags=list(flags),
    )


def worktree_tree(path: pathlib.Path, seed: str | None, exclude: Collection[str]) -> str:
    """Return the tree sha of the worktree's content, built in memory from the seed."""
    return helper.run(
        path,
        "worktree_tree",
        _SHA,
        seed=None if seed is None else os.fsencode(seed),
        exclude=[os.fsencode(e) for e in sorted(exclude)],
    )


def tracked_files(path: pathlib.Path) -> tuple[str, ...]:
    """Return the tracked files in git's own order."""
    try:
        return _names(helper.run(path, "tracked_files", _BYTES_LIST))
    except helper.NotARepository:
        return ()
