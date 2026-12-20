# SPDX-License-Identifier: Apache-2.0
"""Keep editor titles separate from recorded tasks."""

from __future__ import annotations

import datetime
import pathlib

from agent6 import portable
from agent6.ui.acp import model
from agent6.viewmodel import listing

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
    """Return the same headline and group activity for listing and reopening."""
    activity = row.group_last_activity
    when = (
        datetime.datetime.fromtimestamp(activity, tz=datetime.UTC).isoformat(timespec="seconds")
        if activity
        else None
    )
    return model.SessionInfoUpdate(title(directory) or row.summary.task_label.line(), when)
