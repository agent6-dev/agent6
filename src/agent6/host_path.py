# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Keep a run's workspace off the PATH agent6 starts its own programs from.

A jailed command writes the workspace, so a program found there could be one the model wrote.
agent6 drops those entries from its own environment: `shutil.which`, a program started by name
and every child process search what is left. A command's own PATH is the one its policy sets.
"""

from __future__ import annotations

import os
import pathlib

from agent6 import paths

# The dropped entries, for each process that inherits this PATH: a run's start names them.
SKIPPED_ENV = "AGENT6_SKIPPED_PATH"


def _visits(entry: pathlib.Path, workspace: pathlib.Path) -> bool:
    """Return whether resolving a PATH entry passes through the workspace.

    A link met there is workspace content, which a command can point anywhere.

    Args:
        entry: The entry as an absolute path, spelled as PATH has it.
        workspace: The checkout's root, resolved.

    Returns:
        True when the entry or one of its parent paths resolves at or under the workspace.
    """
    return any(part.resolve().is_relative_to(workspace) for part in (entry, *entry.parents))


def drop_workspace(directory: pathlib.Path) -> None:
    """Drop from this process's PATH the entries inside the checkout that holds a directory.

    An empty or relative entry counts from the current directory. One that stays becomes an
    absolute path, so a program started in another directory searches the same place.

    Args:
        directory: The directory a command started in, or the one a run works in.
    """
    before = os.environ.get("PATH")
    if before is None:
        return
    root = paths.checkout_root(directory)
    workspace = root if (root / ".git").exists() else None
    here = pathlib.Path.cwd()
    kept: list[str] = []
    skipped = skipped_entries()
    for raw in before.split(os.pathsep):
        entry = here / raw
        if workspace is None or not _visits(entry, workspace):
            kept.append(raw if pathlib.Path(raw).is_absolute() else str(entry))
        elif str(entry) not in skipped:
            skipped.append(str(entry))
    if kept:
        os.environ["PATH"] = os.pathsep.join(kept)
    else:
        del os.environ["PATH"]  # as with PATH unset, a search takes the system's default
    if skipped:
        os.environ[SKIPPED_ENV] = os.pathsep.join(skipped)


def skipped_entries() -> list[str]:
    """Return the PATH entries this process and the ones before it dropped."""
    return [entry for entry in os.environ.get(SKIPPED_ENV, "").split(os.pathsep) if entry]


def skipped_warning() -> str | None:
    """Return the sentence that names the dropped entries, or None when nothing was dropped."""
    skipped = skipped_entries()
    if not skipped:
        return None
    return (
        "agent6 looks for its own programs (git, a container runtime) on PATH without the"
        f" entries inside a run's workspace, where commands can write: {', '.join(skipped)}."
    )
