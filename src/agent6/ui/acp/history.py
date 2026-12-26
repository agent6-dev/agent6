# SPDX-License-Identifier: Apache-2.0
"""Say what a reopened session's journal does not: its editor title, and where its work is."""

from __future__ import annotations

import datetime
import pathlib

from agent6 import errors, portable
from agent6.app import fork_worktrees, merge
from agent6.sessions import layout, manifest
from agent6.ui.acp import model, updates
from agent6.vcs.git import ref_read
from agent6.viewmodel import listing, merges, wire
from agent6.viewmodel.session import log as session_log

_TITLE = "acp-title"


def title(directory: pathlib.Path) -> str:
    """Return the editor's title, empty until the editor names the session."""
    try:
        return (directory / _TITLE).read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def store_title(directory: pathlib.Path, value: str) -> None:
    """Store the display title beside the journal."""
    portable.atomic_write(directory / _TITLE, value, mode=0o600)


def flat(rows: list[listing.ListingRow]) -> list[listing.ListingRow]:
    """Return the rows and their children, each once, in listing order."""
    out: list[listing.ListingRow] = []
    for row in rows:
        out.append(row)
        out.extend(flat(list(row.children)))
    return out


def info(row: listing.ListingRow, directory: pathlib.Path) -> model.SessionInfoUpdate:
    """Return the title the session had live and its group's activity, to list or reopen it."""
    activity = row.group_last_activity
    when = (
        datetime.datetime.fromtimestamp(activity, tz=datetime.UTC).isoformat(timespec="seconds")
        if activity
        else None
    )
    task = row.summary.task_label.task
    return model.SessionInfoUpdate(title(directory) or updates.headline(task), when)


def work(
    summary: listing.SessionSummary, directory: pathlib.Path, repo: pathlib.Path, block_on: str
) -> str:
    """Say where a run's work is now, checked against git.

    Args:
        summary: The run's listing row.
        directory: The run's directory.
        repo: The repository.
        block_on: `review.block_on`, which decides whether open block findings refuse the merge.

    Returns:
        The branch the work merged into, or the ref holding it, with the merge command where
        `sessions merge` takes the run; behind it, or alone, the commits that only its worktree
        has; why git could not tell; "" for a run with no commit of its own or one `/undo` took
        back.
    """
    try:
        record = manifest.read_manifest(directory)
        tips = ref_read.run_ref_tips(repo)
        merged = merges.read_merge_state(directory, record, summary.status, tips, repo)
        ref = wire.commits_ref(record, repo)
    except (errors.GitError, manifest.ManifestError) as exc:
        return f"could not check where the changes are: {exc}"
    undone = summary.status == "undone"
    uncopied = None if undone else fork_worktrees.uncopied_commits(repo, directory, record)
    parts = [uncopied.text] if uncopied else []
    if merged.merged_into_checkout:
        parts.insert(0, f"changes merged into {merged.merged_into_checkout}")
    elif merged.unmerged:
        parts.insert(0, f"changes are on {ref}")
        guard = session_log.scan_session_log(directory / layout.LOGS_NAME).review.merge_guard
        if not uncopied and not merge.review_refusal(guard, block_on):
            command = merge.merge_command(summary.session_id, record.base_branch)
            parts.append(f"merge with: {command}")
    elif record.git_control == "model" and tips.get(ref, record.base_sha) != record.base_sha:
        # `sessions merge` refuses a run whose model controlled git.
        parts.insert(0, f"changes are on {ref}")
    return "; ".join(parts)
