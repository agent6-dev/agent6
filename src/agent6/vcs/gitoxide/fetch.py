# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.fetch` the helper offers: remotes, ref names and ref tips.

`scratch_fetch` and `clone_shallow` have no twin: the helper fetches and clones only from a
repository on this machine, and always moves the refs it fetches.
"""

from __future__ import annotations

import os
import pathlib

import pydantic

from agent6 import errors
from agent6.vcs.git import fetch as git_fetch
from agent6.vcs.gitoxide import helper
from agent6.vcs.gitoxide import read as gitoxide_read

_FLAG = pydantic.TypeAdapter(bool)
_NOTHING = pydantic.TypeAdapter(None)
_REFS = pydantic.TypeAdapter(list[helper.Ref])
_REMOTES = pydantic.TypeAdapter(list[helper.Remote])


def list_remotes(path: pathlib.Path) -> tuple[git_fetch.Remote, ...]:
    """Return the repository's remotes, each with the first URL its own config names."""
    return tuple(
        git_fetch.Remote(os.fsdecode(r.name), r.url.decode(errors="replace"))
        for r in helper.run(path, "list_remotes", _REMOTES)
    )


def valid_ref_name(ref: str) -> bool:
    """Return whether git accepts a full ref name; no repository is read."""
    return helper.run(None, "valid_ref_name", _FLAG, name=os.fsencode(ref))


def remote_names(path: pathlib.Path) -> list[str]:
    """Return the names of the repository's remotes that name a URL."""
    return [remote.name for remote in list_remotes(path)]


def move_tracking_refs(
    path: pathlib.Path, name: str, before: dict[str, str], moved: dict[str, str], stale: list[str]
) -> None:
    """Write a fetch's remote-tracking refs in one transaction, each checked against its old tip."""
    edits = [
        {"name": os.fsencode(ref), "new": os.fsencode(sha), "expected": before.get(ref, "")}
        for ref, sha in moved.items()
    ]
    edits += [{"name": os.fsencode(ref), "new": None, "expected": before[ref]} for ref in stale]
    helper.run(
        path,
        "update_refs",
        _NOTHING,
        identity=gitoxide_read.request_identity(path),
        edits=edits,
        message=f"agent6: fetch {name}".encode(),
    )


def _matches(pattern: str, ref: str) -> bool:
    """Return whether `for-each-ref` matches a literal pattern: the name, or a namespace of it."""
    if not ref.startswith(pattern):
        return False
    return pattern.endswith("/") or len(ref) == len(pattern) or ref[len(pattern)] == "/"


def refs(path: pathlib.Path, *patterns: str) -> dict[str, str]:
    """Return each ref with its tip, as `for-each-ref` lists the patterns.

    Args:
        path: The repository.
        *patterns: Ref names or namespaces, as `git for-each-ref` matches them; none lists all.

    Returns:
        The refs' full names and shas.

    Raises:
        GitError: A pattern holds a glob character, which this twin does not match.
    """
    if any(c in p for p in patterns for c in "*?["):
        raise errors.GitError("agent6-gitoxide refs: a glob pattern is not supported")
    tips: dict[str, str] = {}
    for row in sorted(helper.run(path, "refs", _REFS, prefix=None), key=lambda r: r.name):
        ref = os.fsdecode(row.name)
        if row.oid and (not patterns or any(_matches(p, ref) for p in patterns)):
            tips[ref] = row.oid
    return tips
