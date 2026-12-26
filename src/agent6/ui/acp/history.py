# SPDX-License-Identifier: Apache-2.0
"""Say what a reopened session's journal does not: its editor title, and where its work is."""

from __future__ import annotations

import datetime
import pathlib

from agent6 import errors, portable
from agent6.app import merge
from agent6.sessions import manifest
from agent6.ui.acp import model, updates
from agent6.vcs.git import ref_read
from agent6.viewmodel import listing, merges, wire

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


def work(summary: listing.SessionSummary, directory: pathlib.Path, repo: pathlib.Path) -> str:
    """Say where a run's work is now, checked against git.

    Args:
        summary: The run's listing row.
        directory: The run's directory.
        repo: The repository.

    Returns:
        The branch the work merged into, or the ref holding it, with the merge command unless the
        model controlled git; why git could not tell; "" for a run with no commit of its own or
        one `/undo` took back.
    """
    try:
        record = manifest.read_manifest(directory)
        tips = ref_read.run_ref_tips(repo)
        merged = merges.read_merge_state(directory, record, summary.status, tips, repo)
        ref = wire.commits_ref(record, repo)
    except (errors.GitError, manifest.ManifestError) as exc:
        return f"could not check where the changes are: {exc}"
    if merged.merged_into_checkout:
        return f"changes merged into {merged.merged_into_checkout}"
    if merged.unmerged:
        command = merge.merge_command(summary.session_id, record.base_branch)
        return f"changes are on {ref}; merge with: {command}"
    # `sessions merge` refuses a run whose model controlled git.
    committed = tips.get(ref, record.base_sha) != record.base_sha
    return f"changes are on {ref}" if committed and record.git_control == "model" else ""
