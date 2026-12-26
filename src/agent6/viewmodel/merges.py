# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read a run's merge state from its checkout stamp and its parent's dispatch."""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Mapping

from agent6 import errors
from agent6.sessions import child_dispatch, layout, manifest
from agent6.vcs.git import ref_read
from agent6.viewmodel import format


@dataclasses.dataclass(frozen=True, slots=True)
class MergeState:
    """The current unmerged mark and the child's recorded merge into its parent's chain."""

    unmerged: bool = False
    merged_into_parent: str | None = None
    parent_merge_sha: str | None = None
    merged_into_checkout: str | None = None

    def status_label(self, mode: str, status: str, reason: format.StatusReason) -> str:
        """Return the session's status with its merge mark."""
        return format.listing_status_label(
            mode,
            status,
            reason,
            unmerged=self.unmerged,
            merged_into_parent=self.merged_into_parent,
            merged_into_checkout=self.merged_into_checkout,
        )


def read_branch_tips(repo: pathlib.Path) -> dict[str, str] | None:
    """Return the repository's run refs, or None where agent6's git cannot read them."""
    try:
        return ref_read.run_ref_tips(repo)
    except errors.GitError:
        return None


def _session_tips(
    record: manifest.SessionManifest, branch_tips: Mapping[str, str] | None
) -> set[str]:
    """Return the commits at a session's own run refs."""
    refs = branch_tips or {}
    names = (ref_read.chain_ref_for(record.session_id), record.run_branch or "")
    return {refs[ref] for ref in names if refs.get(ref)}


def merged_into_checkout(
    record: manifest.SessionManifest, branch_tips: Mapping[str, str] | None
) -> str | None:
    """Return the branch a session's merge stamp names, unless the session committed past it.

    Args:
        record: The session's manifest.
        branch_tips: The repository's run refs, or None without a snapshot. A stamp keeps its
            claim when no ref of the session is known.

    Returns:
        The branch, or None without a stamp that covers the session's refs.
    """
    stamp = record.merged
    if stamp is None or not ref_read.stamp_covers_tips(
        stamp.tip, _session_tips(record, branch_tips)
    ):
        return None
    return stamp.into


def read_merge_state(
    session_dir: pathlib.Path,
    record: manifest.SessionManifest | None,
    word: str,
    branch_tips: Mapping[str, str] | None,
    repo: pathlib.Path | None,
) -> MergeState:
    """Read the merge facts for a session.

    Args:
        session_dir: The session's directory.
        record: Its manifest, or None when unreadable.
        word: Its status word. An undone run's child holds its work.
        branch_tips: The repository's run refs, or None without a snapshot.
        repo: The repository for ancestry checks, or None without a checkout.

    Returns:
        The parent-chain merge and whether the run still holds unmerged commits.
    """
    if record is None or record.git_control == "model" or word == "undone":
        return MergeState()
    work = _session_tips(record, branch_tips) - {record.base_sha}
    checkout = merged_into_checkout(record, branch_tips)
    unmerged = bool(work) and not checkout
    lineage = record.parallel
    if lineage and all(layout.is_safe_session_id(s) for s in (lineage.parent, lineage.group)):
        parent = session_dir.parent / lineage.parent
        try:
            dispatch = child_dispatch.read_record(child_dispatch.record_path(parent, lineage.group))
            merge = dispatch.child(session_dir.name).merge
        except (KeyError, child_dispatch.DispatchRecordError):
            pass
        else:
            if dispatch.identity == lineage.group and merge and merge.status == "merged":
                # A non-fast-forward merge covers the child's tip as an ancestor.
                outside = (
                    unmerged
                    and repo is not None
                    and bool(merge.sha)
                    and any(
                        tip != merge.sha and not ref_read.is_ancestor(repo, tip, merge.sha)
                        for tip in work
                    )
                )
                return MergeState(
                    unmerged=outside,
                    merged_into_parent=parent.name,
                    parent_merge_sha=merge.sha or None,
                    merged_into_checkout=checkout,
                )
    return MergeState(unmerged=unmerged, merged_into_checkout=checkout)
