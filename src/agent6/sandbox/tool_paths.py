# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Resolve operator tools inside the jail.

The PATH a jailed command gets, the tool folders the launcher binds read+exec for it, and
the links in the PATH's folders that lead out of the jail's sight. No link decides a grant.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shutil
from collections.abc import Iterable

from agent6 import host_path, kinds, paths
from agent6.sandbox import ripgrep

# The jail mounts only these system roots; a tool elsewhere needs its folder in
# `sandbox.tool_paths`, or a jailed command dies 127. One owner, so dispatch, machine.engine
# and `machine check` resolve tools identically.
_JAIL_BASE_PATH_DIRS = ("/usr/bin", "/bin")
# The roots a jail at every level runs programs from.
_PROGRAM_ROOTS = (
    pathlib.Path("/usr"),
    pathlib.Path("/bin"),
    pathlib.Path("/sbin"),
    pathlib.Path("/lib"),
    pathlib.Path("/lib64"),
)
# The folders a `full` jail shows whole. tests/security pins them to the launcher's `system_binds`.
SYSTEM_BINDS = (*_PROGRAM_ROOTS, pathlib.Path("/etc/alternatives"), pathlib.Path("/etc/fonts"))
# The folders a `full` jail builds itself: it shows a part of the host's alone.
_BUILT_ROOTS = (pathlib.Path("/etc"), pathlib.Path("/dev"))
# The folders of snap programs: snapd has the second on Fedora and Arch, where /snap is optional.
SNAP_BINS = (pathlib.Path("/snap/bin"), pathlib.Path("/var/lib/snapd/snap/bin"))


def in_system_bind(p: pathlib.Path) -> bool:
    """Return whether the path lies in a folder that a `full` jail shows whole."""
    return any(p.is_relative_to(d) for d in SYSTEM_BINDS)


def _under_system_root(p: pathlib.Path) -> bool:
    """Return whether the path lies under a root the jail already mounts."""
    return in_system_bind(p) or any(p.is_relative_to(r) for r in _BUILT_ROOTS)


def _never_mounted(p: pathlib.Path) -> bool:
    """Return whether a dir is one that no text advises to grant.

    Args:
        p: The dir a grant would name.

    Returns:
        True for $HOME and its ancestors, and for a dir inside or above one of agent6's
        private dirs (`agent6.paths.private_dirs`).
    """
    home = pathlib.Path.home()
    if home.is_relative_to(p) or home.resolve().is_relative_to(p):
        return True
    return any(
        p.is_relative_to(d) or d.is_relative_to(p)
        for private in paths.private_dirs()
        for d in (private, private.resolve())
    )


def bound(folders: Iterable[pathlib.Path]) -> tuple[pathlib.Path, ...]:
    """Return the tool folders the launcher binds: those outside the roots a jail shows anyway.

    Args:
        folders: The `sandbox.tool_paths` folders in use.

    Returns:
        Those folders, then the folder of the wheel's `rg`, each once.
    """
    candidates = dict.fromkeys((*folders, *_ripgrep_dirs()))
    return tuple(d for d in candidates if not _under_system_root(d))


def fixed_path() -> str:
    """Return the PATH agent6 and MCP servers search in a jail: the folders below that exist."""
    dirs = (*(d for d in _tool_bin_dirs() if d.is_dir()), *_ripgrep_dirs())
    return os.pathsep.join((*_JAIL_BASE_PATH_DIRS, *(str(d) for d in dirs)))


def _tool_bin_dirs() -> tuple[pathlib.Path, ...]:
    """Return the bin dirs of operator-installed tools: PATH folders, which grant nothing."""
    home = pathlib.Path.home()
    return (
        pathlib.Path("/usr/local/bin"),
        pathlib.Path("/usr/local/sbin"),
        home / ".local/bin",
        home / ".cargo/bin",
        pathlib.Path("/opt/homebrew/bin"),
        SNAP_BINS[0],
    )


def _ripgrep_dirs() -> tuple[pathlib.Path, ...]:
    """Return the folder of the wheel's `rg`, searched last, or nothing without a bundle."""
    return () if ripgrep.bundled() is None else (ripgrep.DIR,)


@dataclasses.dataclass(frozen=True, slots=True)
class FolderAdvice:
    """How programs that a jail does not show get into it: one of the two, neither for a hidden one.

    Attributes:
        key: The config key that adds their folder.
        reason: Why no key does, or what to do in place of adding it.
    """

    key: str = ""
    reason: str = ""


def folder_advice(folder: pathlib.Path) -> FolderAdvice:
    """Return the narrowest key that adds a folder of programs to the jails.

    Args:
        folder: A folder that a jail does not show. What is granted is not looked at.

    Returns:
        The key, or the reason why none makes the folder's programs start.
    """
    if folder in SNAP_BINS:
        # The launcher sets no_new_privs, which keeps a snap program from the rights it needs.
        return FolderAdvice(reason="snap programs do not start in a jail")
    # The launcher gets no tool folder there: `bound` leaves it out.
    built = any(p.is_relative_to(r) for p in (folder, folder.resolve()) for r in _BUILT_ROOTS)
    return FolderAdvice(key="sandbox.extra_read_paths" if built else "sandbox.tool_paths")


@dataclasses.dataclass(frozen=True, slots=True)
class HiddenTool:
    """A program that commands find and cannot start, because its link leads out of their sight.

    Attributes:
        link: The program as the lookup finds it.
        target: The first path it leads to that commands cannot see.
        masked: `sandbox.hide_paths` or agent6 hides the target, so no key shows it.
    """

    link: pathlib.Path
    target: pathlib.Path
    masked: bool = False

    @property
    def advice(self) -> FolderAdvice:
        """Return the advice for the target's folder: never to grant $HOME or a private dir."""
        if _never_mounted(self.target.parent):
            return FolderAdvice(reason="move the target into its own subdirectory")
        return FolderAdvice() if self.masked else folder_advice(self.target.parent)


def linked_tools() -> tuple[pathlib.Path, ...]:
    """Return each link to a program in the bin dirs of operator tools, sorted."""
    links: list[pathlib.Path] = []
    for d in _tool_bin_dirs():
        try:
            links += [entry for entry in d.iterdir() if entry.is_symlink() and shutil.which(entry)]
        except OSError:
            continue
    return tuple(sorted(links))


def unshown_folders(policy: kinds.JailPolicy, program: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """Return the folders a program runs from that no grant of a jail covers.

    Args:
        policy: The jail's policy.
        program: The program's absolute path.

    Returns:
        The program's folder and its link target's, each only where the jail does not show it.
    """
    shown = (
        *_PROGRAM_ROOTS,
        policy.cwd,
        *policy.extra_ro_paths,
        *policy.extra_rw_paths,
        *(real for _path, real in policy.grant_sources),
        *policy.tool_paths,
    )
    folders = dict.fromkeys((program.parent, program.resolve().parent))
    return tuple(f for f in folders if not any(f.is_relative_to(root) for root in shown))


def jail_search_path() -> str:
    """Return the PATH commands search, including an active virtualenv in the checkout.

    Returns:
        The operator's PATH as spelled, then the fixed folders missing from it.
        An empty or unset PATH gets the fixed folders alone.
    """
    fixed = fixed_path()
    start = host_path.operator_path()
    if not start:
        return fixed
    present = {os.path.normpath(entry) for entry in start.split(os.pathsep)}
    tail = (entry for entry in fixed.split(os.pathsep) if os.path.normpath(entry) not in present)
    return os.pathsep.join((start, *tail))
