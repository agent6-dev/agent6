# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Merge results shared by both backends and git's commit message builder."""

from __future__ import annotations

import dataclasses

from agent6.vcs.git import read as git_read


@dataclasses.dataclass(frozen=True, slots=True)
class ChainMerge:
    """What merging a branch into the run's chain left behind.

    Attributes:
        branch: The rev merged in, as the operator named it.
        sha: The chain's tip after the merge: the merge commit, or the unchanged tip when the
            chain already held the rev.
        merged: Whether a merge commit was made.
        conflicts: The paths git could not merge; a text conflict carries both sides between
            markers, a binary or a modify/delete keeps one side.
        notes: Git's `CONFLICT (...)` lines, one per conflict, naming its kind.
    """

    branch: str
    sha: str
    merged: bool
    conflicts: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class MergedTree:
    """What `git merge-tree` wrote for two commits.

    Attributes:
        tree: The merged tree's oid; a conflicted tree holds both sides between markers
            where git could, one side where it could not (a binary, a modify/delete).
        conflicted: Git's own verdict, whatever the path list says.
        paths: The conflicted paths git listed.
        notes: Git's `CONFLICT (...)` lines, one per conflict, naming its kind.
    """

    tree: str
    conflicted: bool
    paths: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class MergeResult:
    """The outcome of merging a run branch into a target.

    Attributes:
        merged_sha: The target's new tip; "" on a conflict, where nothing moved.
        conflicted: Whether the merge conflicted.
        conflicts: The conflicted paths.
        left_behind: Paths the checkout keeps its own version of, so it does not hold
            what was merged.
    """

    merged_sha: str
    conflicted: bool
    conflicts: tuple[str, ...]
    left_behind: tuple[str, ...] = ()


def full_message(
    message: str, trailers: dict[str, str] | None, identity: git_read.CommitIdentity | None
) -> str:
    """Return the message with the identity trailer and any extra trailers appended once."""
    merged = dict(trailers or {})
    if identity is not None and identity.trailer and identity.trailer not in message:
        key, _, value = identity.trailer.partition(": ")
        merged[key] = value
    if not merged:
        return message
    trailer_lines = "\n".join(f"{k}: {v}" for k, v in merged.items())
    return f"{message}\n\n{trailer_lines}"
