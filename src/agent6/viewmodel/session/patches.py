# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A child's commits until its parent has them: the journal's previews and where they are."""

from __future__ import annotations

import dataclasses
import pathlib
import re
from collections.abc import Iterator
from typing import Any

from agent6.sessions import child_dispatch, journal_tools, layout, manifest
from agent6.vcs.git import read as git_read
from agent6.viewmodel import events, tail

_SHA = re.compile(r"[0-9a-f]{7,64}")


@dataclasses.dataclass(frozen=True, slots=True)
class RecordedPatch:
    """The journaled patch and its cut notice, or an empty patch and the reason."""

    patch: str
    note: str = ""
    error: str = ""


def child_commit_note(
    repo: pathlib.Path, session_dir: pathlib.Path, run: manifest.SessionManifest
) -> str:
    """Return the last measurement for a child with no refs in this repository.

    Args:
        repo: The parent's repository.
        session_dir: The session record in the parent's state directory.
        run: The session's manifest.

    Returns:
        The measured count or an explicit unknown, or "" for a non-child or an existing ref.
    """
    if run.parallel is None or not run.parallel.parent:
        return ""
    if run.run_branch and git_read.branch_exists(repo, run.run_branch):
        return ""
    if git_read.chain_tip(repo, git_read.chain_ref_for(run.session_id)) is not None:
        return ""
    count = child_dispatch.read_commit_count(session_dir)
    measure = "commit count unknown"
    if count is not None:
        measure = f"last measured: {count} {'commit' if count == 1 else 'commits'}"
    return f"no child branch or chain in this repository; {measure}"


def _preview(row: dict[str, Any]) -> RecordedPatch:
    event = events.parse_event(row)
    assert isinstance(event, journal_tools.DiffUpdated)
    if event.error:
        return RecordedPatch("", error=event.error)
    note = ""
    if event.truncated:
        note = "Recorded patch truncated"
    elif event.truncated is None and len(event.patch) == journal_tools.DiffUpdated.MAX_CHARS:
        note = "Recorded patch possibly truncated"
    return RecordedPatch(event.patch, note)


def recorded_patches(session_dir: pathlib.Path) -> Iterator[tuple[str, RecordedPatch]]:
    """Read the available per-commit previews in journal order.

    Args:
        session_dir: The child's session record.

    Yields:
        The commit id and its patch, with a cut notice or a failure reason.
    """
    for row in tail.tail_events(session_dir / layout.LOGS_NAME, follow=False):
        sha = row.get("sha")
        if (
            row.get("type") == journal_tools.DiffUpdated.TYPE
            and isinstance(sha, str)
            and _SHA.fullmatch(sha)
        ):
            yield sha, _preview(row)


def recorded_error(session_dir: pathlib.Path, sha: str) -> str:
    """Look up a picked commit's read failure when git has no patch for it.

    Args:
        session_dir: The session record holding the journal.
        sha: The commit id or its prefix.

    Returns:
        The recorded reason, or an empty string if the journal has none.
    """
    for commit, preview in recorded_patches(session_dir):
        if commit.startswith(sha):
            return preview.error
    return ""


def child_patch(
    repo: pathlib.Path,
    session_dir: pathlib.Path,
    run: manifest.SessionManifest,
    sha: str,
    *,
    cumulative: bool,
) -> RecordedPatch | None:
    """Look up the selected child checkpoint in its journal, including older picks.

    Args:
        repo: The parent's repository.
        session_dir: The session record in the parent's state directory.
        run: The session's manifest.
        sha: The selected commit id.
        cumulative: Whether the selection asks for a range from the base.

    Returns:
        The preview or a diagnostic. None means to read the patch from the repository.
    """
    if run.parallel is None or not run.parallel.parent:
        return None
    if not _SHA.fullmatch(sha):
        return RecordedPatch("", error=f"not a commit sha: {sha!r}")
    selected = ""
    for row in tail.tail_events(session_dir / layout.LOGS_NAME, follow=False):
        match row:
            case {"type": "checkpoint.committed", "sha": str(commit)} if commit.startswith(sha):
                tip = git_read.chain_tip(repo, sha)
                if tip is not None and tip.startswith(commit):
                    return None
                if cumulative:
                    return RecordedPatch(
                        "",
                        error="Cumulative diff available after the parent imports"
                        " this child's commits",
                    )
                selected = commit
            case {"type": "diff.updated", "sha": str(commit)} if selected and commit == selected:
                return _preview(row)
            case _:
                continue
    return RecordedPatch("", error=f"No patch recorded for {sha}")
