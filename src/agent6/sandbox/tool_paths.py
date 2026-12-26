# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Resolve operator tools inside the jail.

The PATH a jailed command gets, the real tool dirs mounted read+exec for it, and
the notes a surface prints about tools it cannot reach or mounts that expose
more than a tool.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shutil

from agent6 import host_path, kinds, paths
from agent6.sandbox import ripgrep

# The jail mounts only these system roots; a tool elsewhere needs a read+exec mount of its
# real dir, or a jailed command dies 127. One owner, so dispatch, machine.engine and
# `machine check` resolve tools identically.
_JAIL_BASE_PATH_DIRS = ("/usr/bin", "/bin")
# The roots a jail at every level runs programs from.
_PROGRAM_ROOTS = (
    pathlib.Path("/usr"),
    pathlib.Path("/bin"),
    pathlib.Path("/sbin"),
    pathlib.Path("/lib"),
    pathlib.Path("/lib64"),
)
_SYSTEM_ROOTS = (*_PROGRAM_ROOTS, pathlib.Path("/etc"), pathlib.Path("/dev"))


def _under_system_root(p: pathlib.Path) -> bool:
    """Return whether the path lies under a root the jail already mounts."""
    return any(p.is_relative_to(r) for r in _SYSTEM_ROOTS)


def _never_mounted(p: pathlib.Path) -> bool:
    """Return whether a dir must never be a jail mount, however a tool symlink resolves.

    Args:
        p: The dir a mount would bind.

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


@dataclasses.dataclass(frozen=True, slots=True)
class ToolLink:
    """A tool shim and the directory link preserved by its grant."""

    source: pathlib.Path
    through: pathlib.Path | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ToolMount:
    """A real dir of operator tools, which the jail mounts read+exec outside the system roots.

    Attributes:
        path: The dir, at its real location.
        on_path: The directory is on the jail's PATH.
        links: Tool shims whose targets pass through this directory.
        root_refusal: Refused widening, with the PATH reason when applicable.
    """

    path: pathlib.Path
    on_path: bool = False
    links: tuple[ToolLink, ...] = ()
    root_refusal: str = ""

    @property
    def bound(self) -> bool:
        """Return whether the launcher binds the dir, which it does outside the system roots."""
        return not _under_system_root(self.path)


def _first_linked_directory(entry: pathlib.Path) -> pathlib.Path | None:
    """Find the first directory link in a shim's unresolved target chain.

    Args:
        entry: The unresolved shim path.

    Returns:
        The directory link, or None when the chain has none.
    """
    # Match the kernel's limit so a changing chain cannot keep discovery running.
    for _ in range(40):
        if not entry.is_symlink():
            break
        entry = entry.parent / entry.readlink()
        for parent in reversed(entry.parents):
            if parent.is_symlink():
                return parent
    return None


def _root_refusal(root: pathlib.Path, path_dirs: tuple[pathlib.Path, ...]) -> str:
    if _never_mounted(root):
        return str(root)
    if any(p.is_relative_to(root) for p in path_dirs):
        return f"{root} holds a PATH directory"
    return ""


def _linked_tool_mount(
    entry: pathlib.Path, path_dirs: tuple[pathlib.Path, ...]
) -> ToolMount | None:
    try:
        real = entry.resolve()
        directory = _first_linked_directory(entry)
    except (OSError, RuntimeError):
        return None
    parent = real.parent
    if not real.is_file() or _never_mounted(parent):
        return None
    refusal = ""
    through = None
    if directory is not None:
        root = directory.parent.resolve()
        refusal = _root_refusal(root, path_dirs)
        if not refusal:
            parent, through = root, directory
    if through is None and parent.name == "bin":
        root = parent.parent
        if root_refusal := _root_refusal(root, path_dirs):
            refusal = "; ".join(dict.fromkeys(r for r in (refusal, root_refusal) if r))
        else:
            parent = root
    if _under_system_root(parent) and not refusal:
        return None
    return ToolMount(parent, links=(ToolLink(entry, through),), root_refusal=refusal)


def operator_tool_mounts() -> tuple[ToolMount, ...]:
    """Return the dirs of operator tools, each with its reason, sorted by path.

    Recomputed per call, so a tool just installed is picked up. A shim through a
    directory link grants that link's parent if safe. Otherwise, a target in
    `<root>/bin` grants the root if safe; other targets grant their directory.

    Returns:
        The mounts, with every discovery source retained for each directory.
    """
    return _tool_mounts({pathlib.Path(p) for p in jail_search_path().split(os.pathsep)})


def _tool_mounts(on_path: set[pathlib.Path]) -> tuple[ToolMount, ...]:
    """Return the fixed folders' mounts. The commands' PATH only labels the result."""
    bin_dirs = tuple(d for d in _tool_bin_dirs() if d.is_dir())
    path_dirs = tuple(pathlib.Path(p) for p in _JAIL_BASE_PATH_DIRS) + bin_dirs
    mounted = {
        d
        for d in (*bin_dirs, *_ripgrep_dirs())
        if not _under_system_root(d) and not _never_mounted(d)
    }
    links: dict[pathlib.Path, list[ToolLink]] = {}
    root_refusals: dict[pathlib.Path, str] = {}
    for d in bin_dirs:
        try:
            entries = list(d.iterdir())
        except OSError:
            continue
        for entry in sorted(entries):
            if not entry.is_symlink():
                continue
            mount = _linked_tool_mount(entry, path_dirs)
            if mount is not None:
                links.setdefault(mount.path, []).extend(mount.links)
                if mount.root_refusal:
                    root_refusals[mount.path] = mount.root_refusal
    return tuple(
        ToolMount(path, path in on_path, tuple(links.get(path, ())), root_refusals.get(path, ""))
        for path in sorted(mounted | links.keys())
    )


def _fixed_path() -> str:
    dirs = (*(d for d in _tool_bin_dirs() if d.is_dir()), *_ripgrep_dirs())
    return os.pathsep.join((*_JAIL_BASE_PATH_DIRS, *(str(d) for d in dirs)))


def operator_tool_paths() -> tuple[str, tuple[pathlib.Path, ...]]:
    """Return the fixed PATH and the real-location dirs to mount read+exec.

    Returns:
        The PATH string and the sorted mount dirs.
    """
    return _fixed_path(), tuple(m.path for m in _tool_mounts(set()) if m.bound)


def _tool_bin_dirs() -> tuple[pathlib.Path, ...]:
    """Return the bin dirs scanned for operator-installed tools."""
    home = pathlib.Path.home()
    return (
        pathlib.Path("/usr/local/bin"),
        pathlib.Path("/usr/local/sbin"),
        home / ".local/bin",
        home / ".cargo/bin",
        pathlib.Path("/opt/homebrew/bin"),
        pathlib.Path("/snap/bin"),
    )


def _ripgrep_dirs() -> tuple[pathlib.Path, ...]:
    """Return the folder of the wheel's `rg`, searched last, or nothing without a bundle."""
    # Not a scanned bin dir: one inside agent6's install root makes `_root_refusal` refuse the root.
    return () if ripgrep.bundled() is None else (ripgrep.DIR,)


@dataclasses.dataclass(frozen=True, slots=True)
class ToolMountNotes:
    """How the operator's bin dirs resolve into the jail, for the once-per-run preflight.

    Both lists hold `"<link> -> <target>"` strings; the notes change no mount decision.

    Attributes:
        unreachable: Symlinks whose target dir is never mounted, so the tool is absent
            in the jail and would die 127 with nothing naming the reason.
        exposes_home_dir: Symlinks resolving out of their bin dir into another dir
            under $HOME, which is therefore mounted read-only into the jail.
    """

    unreachable: tuple[str, ...] = ()
    exposes_home_dir: tuple[str, ...] = ()


def tool_mount_notes() -> ToolMountNotes:
    """Report the tools the jail cannot reach and the home dirs a tool drags into it.

    Returns:
        The notes over the bin dirs the jail puts on PATH.
    """
    home = pathlib.Path.home()
    bin_dirs = _tool_bin_dirs()
    unreachable: list[str] = []
    exposes: list[str] = []
    for d in bin_dirs:
        try:
            entries = list(d.iterdir()) if d.is_dir() else []
        except OSError:
            continue
        for entry in entries:
            if not entry.is_symlink():
                continue
            try:
                real = entry.resolve()
            except OSError:
                continue
            if not real.is_file() or _under_system_root(real):
                continue
            parent = real.parent
            if _never_mounted(parent):
                unreachable.append(f"{entry} -> {real}")
            elif parent.is_relative_to(home) and parent not in bin_dirs:
                exposes.append(f"{entry} -> {real}")
    return ToolMountNotes(tuple(sorted(unreachable)), tuple(sorted(exposes)))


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
    fixed = _fixed_path()
    start = host_path.operator_path()
    if not start:
        return fixed
    present = {os.path.normpath(entry) for entry in start.split(os.pathsep)}
    tail = (entry for entry in fixed.split(os.pathsep) if os.path.normpath(entry) not in present)
    return os.pathsep.join((start, *tail))


def jail_resolves(exe: str, search_path: str) -> bool:
    """Look a command's first word up from the host, with no command run.

    Args:
        exe: The command's first word.
        search_path: The PATH the command gets.

    Returns:
        True when `exe` contains a slash or names an executable on `search_path`.
    """
    return "/" in exe or shutil.which(exe, path=search_path) is not None
