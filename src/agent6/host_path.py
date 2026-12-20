# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Keep a run's workspace apart from what agent6 itself runs on the host.

A jailed command writes the workspace, so a program found there could be one the model wrote.
agent6 drops those entries from its own PATH before starting programs by name.
A command's own PATH is the one its policy sets.
An agent6 installed there is named here, and a run's startup checks refuse it.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import sys

from agent6 import paths

# The dropped entries, for each process that inherits this PATH: a run's start names them.
SKIPPED_ENV = "AGENT6_SKIPPED_PATH"
# Only an agent6 child needs the unfiltered PATH, for its commands.
OPERATOR_PATH_ENV = "AGENT6_OPERATOR_PATH"
_start: dict[str, str | None] = {}
# `1` lets a run start from an agent6 installed inside its workspace; `--allow-workspace-install`
# sets it, so every session the process starts inherits the opt-in.
ALLOW_INSTALL_ENV = "AGENT6_ALLOW_WORKSPACE_INSTALL"


def _visits(entry: pathlib.Path, workspace: pathlib.Path) -> bool:
    """Return whether resolving a path passes through the workspace.

    A link met there is workspace content, which a command can point anywhere.

    Args:
        entry: The absolute path, spelled as PATH or the interpreter has it.
        workspace: The checkout's root, resolved.

    Returns:
        True when the path or one of its parent paths resolves at or under the workspace.
    """
    return any(part.resolve().is_relative_to(workspace) for part in (entry, *entry.parents))


def install_inside(directory: pathlib.Path) -> pathlib.Path | None:
    """Return the part of this agent6 install inside the checkout that holds a directory.

    The parts are the Python environment agent6 runs in, which holds every package it
    imports, and the agent6 package, which an editable install keeps apart from it.

    Args:
        directory: The directory a run works in.

    Returns:
        The environment when it lies inside, else the package when it does, else None.
    """
    root = paths.checkout_root(directory)
    for part in (pathlib.Path(sys.prefix), pathlib.Path(__file__).parent):
        if _visits(part, root):
            return part
    return None


def _install_allowed() -> bool:
    return os.environ.get(ALLOW_INSTALL_ENV) == "1"


def install_refusal(workspace: pathlib.Path) -> str | None:
    """Return the refusal for a run from an agent6 installed inside its workspace, else None.

    A jailed command writes the workspace at every level, so it could rewrite the code agent6
    runs on the host. `AGENT6_ALLOW_WORKSPACE_INSTALL=1` opts in, for work on agent6 from its
    own checkout.

    Args:
        workspace: The workspace.

    Returns:
        The refusal naming the environment or the package, or None.
    """
    install = install_inside(workspace)
    if install is None or _install_allowed():
        return None
    return (
        f"agent6 runs from {install}, inside this workspace, where a command can rewrite it."
        " Install agent6 outside the project (uv tool install agent6), or run"
        " `agent6 --allow-workspace-install <command>`."
    )


def install_warning(workspace: pathlib.Path) -> str | None:
    """Return the warning for a run the operator allowed from an install inside its workspace.

    Args:
        workspace: The workspace.

    Returns:
        The sentence naming the path and the cost; None without the opt-in, where the run
        refuses (`install_refusal`), and when the install is outside.
    """
    install = install_inside(workspace)
    if install is None or not _install_allowed():
        return None
    return (
        f"agent6 runs from {install}, inside this workspace ({ALLOW_INSTALL_ENV}=1): a command"
        " can rewrite it, and what it writes runs outside the jail when agent6 next starts."
    )


def drop_workspace(directory: pathlib.Path) -> None:
    """Drop from this process's PATH the entries inside the checkout that holds a directory.

    An empty or relative entry counts from the current directory. One that stays becomes an
    absolute path, so a program started in another directory searches the same place.

    Args:
        directory: The directory a command started in, or the one a run works in.
    """
    before = os.environ.get("PATH")
    if not _start:
        _start["PATH"] = os.environ.pop(OPERATOR_PATH_ENV, before)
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


def operator_path() -> str | None:
    """Return the unfiltered start PATH, or the current PATH before the first drop."""
    return _start.get("PATH", os.environ.get("PATH"))


def agent6_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Carry the commands' PATH to another agent6 without restoring it for host lookup.

    Args:
        env: The child's environment, defaulting to this process's.

    Returns:
        A copy for the agent6 child alone.
    """
    child = os.environ.copy() if env is None else env.copy()
    if (path := operator_path()) is not None:
        child[OPERATOR_PATH_ENV] = path
    return child


def skipped_entries() -> list[str]:
    """Return the PATH entries this process and the ones before it dropped."""
    return [entry for entry in os.environ.get(SKIPPED_ENV, "").split(os.pathsep) if entry]


def executable_exists(binary: str) -> bool:
    """Check for an executable on the host, including dropped PATH entries.

    Args:
        binary: The command's argv[0].

    Returns:
        Whether the file exists, never a path to launch.
    """
    if shutil.which(binary) is not None:
        return True
    skipped = skipped_entries()
    return bool(skipped) and shutil.which(binary, path=os.pathsep.join(skipped)) is not None


def skipped_warning() -> str | None:
    """Return the sentence that names the dropped entries, or None when nothing was dropped."""
    skipped = skipped_entries()
    if not skipped:
        return None
    return (
        "agent6 looks for its own programs (git, a container runtime) on PATH without the"
        f" entries inside a run's workspace, where commands can write: {', '.join(skipped)}."
    )
