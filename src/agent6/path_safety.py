# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Containment for in-process filesystem access.

Every tool that reads or writes a path outside `agent6.sandbox.jail.run_in_jail` resolves it
here first: an absolute path or a `..` component is refused, and the resolved path must stay
under its base.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import os
import pathlib
import stat
from collections.abc import Iterable

from agent6 import paths


class ContainmentError(Exception):
    """A path refused at the workspace boundary: absolute, `..`, out of the root, or a bad leaf."""


class NotRegularFileError(ContainmentError):
    """The leaf is inside the boundary but is a directory, a FIFO or a device.

    Its own type because callers word it differently from a containment refusal.
    """


class NotDirectoryError(ContainmentError):
    """A directory lookup reached a non-directory entry, not a symlink."""


@dataclasses.dataclass(frozen=True, slots=True)
class SafePath:
    """A path that passed containment.

    Attributes:
        base: The tree it was contained against; every read and write walks from it.
        rel_path: The path relative to the base.
        abs_path: The base joined with the relative path.
    """

    base: pathlib.Path
    rel_path: pathlib.Path
    abs_path: pathlib.Path


@dataclasses.dataclass(frozen=True, slots=True)
class ContainedEntry:
    """One entry of a contained listing.

    Attributes:
        name: The entry's name.
        is_dir: Whether it is a directory, following a symlink like `Path.is_dir`.
        is_symlink: Whether it is a symlink; a caller that recurses checks it, since the walk
            refuses to traverse one.
    """

    name: str
    is_dir: bool
    is_symlink: bool


def fold_name(name: str) -> str:
    """Return a path component as a case-insensitive filesystem would match it.

    macOS and Windows match names case-insensitively, and macOS runs agent6 unsandboxed, so
    these refusals are all that protects `.git` and the hidden trees there: compared exactly,
    `.GIT/config` opens the real `.git/config`. Folded on every platform, one rule; the cost is
    refusing a path to a distinct `.GIT`, which nobody has.

    Args:
        name: One path component.

    Returns:
        The component lowercased.
    """
    return name.lower()


def path_within(target: pathlib.Path, prefix: pathlib.Path) -> bool:
    """Return whether the target is the prefix or lies under it, matched by whole components."""
    folded = [fold_name(p) for p in prefix.parts]
    return [fold_name(p) for p in target.parts][: len(folded)] == folded


@dataclasses.dataclass(frozen=True, slots=True)
class Workspace:
    """The file boundary for everything agent6 does in-process.

    The sandbox confines child processes; this is the same policy at the other place an
    untrusted model reaches files, the tools, which ask nobody's approval. It holds at every
    isolation level, `none` included: the boundary follows the operator's config values, never
    the isolation level, so a degradation never widens what the tools may read. A relative path
    is always the workspace's; an absolute one is allowed only inside a grant. The tools that
    read another tree (a skill, the bundled docs, the run's own state) use `contain` instead.

    Attributes:
        root: The workspace root.
        denied: `[sandbox].hide_paths` plus agent6's private dirs, refused for reads and writes
            alike; a denial beats every grant.
        read_roots: `extra_read_paths` plus `extra_write_paths`, the trees the jail mounts too.
        write_roots: `extra_write_paths`.
        exempt: The per-repo memory carve-out from `denied`; only a write grant on the
            carve-out itself exempts it for writes.
    """

    root: pathlib.Path
    denied: tuple[pathlib.Path, ...] = ()
    read_roots: tuple[pathlib.Path, ...] = ()
    write_roots: tuple[pathlib.Path, ...] = ()
    exempt: tuple[pathlib.Path, ...] = ()

    def __post_init__(self) -> None:
        # The given entries stay as spelled: a caller adds a historical path by name, and a
        # looping entry is refused when read, not here. The implicit private dirs join them,
        # through the non-strict realpath `host_workspace` uses.
        implicit = (pathlib.Path(os.path.realpath(p)) for p in paths.hidden_paths())
        object.__setattr__(self, "denied", tuple(dict.fromkeys((*self.denied, *implicit))))

    def _denying(self, abs_path: pathlib.Path, *, write: bool = False) -> pathlib.Path | None:
        """Return the denied root covering the path, or None; the one owner of the verdict."""
        for tree in self.exempt:
            if path_within(abs_path, tree):
                return tree if write and tree not in self.write_roots else None
        for d in self.denied:
            if path_within(abs_path, d):
                return d
        return None

    def is_denied(self, abs_path: pathlib.Path, *, write: bool = False) -> bool:
        """Return whether the path lies under a denied root and no exemption."""
        return self._denying(abs_path, write=write) is not None

    def resolve_read(self, candidate: str) -> SafePath:
        """Contain a path for reading.

        Args:
            candidate: The path the model gave.

        Returns:
            The contained path.

        Raises:
            ContainmentError: The path escapes the workspace and every read grant, or is denied.
        """
        return self._resolve(candidate, (self.root, *self.read_roots))

    def resolve_write(self, candidate: str) -> SafePath:
        """Contain a path for writing.

        Args:
            candidate: The path the model gave.

        Returns:
            The contained path.

        Raises:
            ContainmentError: The path escapes the workspace and every write grant, or is denied.
        """
        return self._resolve(candidate, (self.root, *self.write_roots), write=True)

    def _resolve(
        self, candidate: str, bases: tuple[pathlib.Path, ...], *, write: bool = False
    ) -> SafePath:
        sp = (
            self._in_grant(candidate, bases)
            if candidate.startswith("/")
            else resolve_in_root(self.root, candidate)
        )
        self._refuse_denied(sp, candidate, write=write)
        return sp

    def _in_grant(self, candidate: str, bases: tuple[pathlib.Path, ...]) -> SafePath:
        """Contain an absolute path against the deepest grant holding it.

        Args:
            candidate: The absolute path the model gave.
            bases: The workspace root and the read or write grants.

        Returns:
            The path contained against that grant.

        Raises:
            ContainmentError: No grant holds the path, or it loops through symlinks.
        """
        target = resolved(candidate)
        for base in sorted(bases, key=lambda b: len(b.parts), reverse=True):
            if path_within(target, base):
                return SafePath(base=base, rel_path=target.relative_to(base), abs_path=target)
        raise ContainmentError(
            f"Absolute paths are only allowed inside a granted path: {candidate!r}"
        )

    def _refuse_denied(self, sp: SafePath, candidate: str, *, write: bool) -> None:
        # Refused, not answered empty: a tool result can carry an error where a jail mask cannot.
        d = self._denying(sp.abs_path, write=write) or self._denying(
            self.root / candidate, write=write
        )
        if d is None:
            return
        if d in self.exempt:
            # A denying carve-out is readable: only its write grant is missing.
            raise ContainmentError(f"Path is read-only in this run: {candidate!r} (under {d})")
        raise ContainmentError(f"Path is absent (hidden from this run): {candidate!r} (under {d})")


def contain(base: pathlib.Path, candidate: str | pathlib.Path) -> SafePath:
    """Contain a path under a base the caller chose, without resolving symlinks.

    For a skill's own directory or the bundled docs; the descriptor walk in `open_contained`
    enforces the containment, refusing every symlink hop.

    Args:
        base: The tree.
        candidate: The path inside it.

    Returns:
        The contained path.

    Raises:
        ContainmentError: The path is absolute or contains `..`.
    """
    rel = pathlib.Path(candidate)
    if rel.is_absolute():
        raise ContainmentError(f"Absolute paths not allowed: {str(candidate)!r}")
    if ".." in rel.parts:
        raise ContainmentError(f"Path contains '..': {str(candidate)!r}")
    return SafePath(base=base, rel_path=rel, abs_path=base / rel)


def resolve_in_root(root: pathlib.Path, candidate: str) -> SafePath:
    """Resolve a path relative to a root and require it to stay inside.

    Args:
        root: The workspace root.
        candidate: The path the model gave.

    Returns:
        The contained path.

    Raises:
        ContainmentError: The path is absolute, contains `..`, loops through symlinks, or
            escapes the root.
    """
    if candidate.startswith("/"):
        raise ContainmentError(f"Absolute paths not allowed: {candidate!r}")
    parts = pathlib.Path(candidate).parts
    if ".." in parts:
        raise ContainmentError(f"Path contains '..': {candidate!r}")
    abs_path = resolved(root / candidate)
    try:
        rel = abs_path.relative_to(root.resolve())
    except ValueError as exc:
        raise ContainmentError(f"Path escapes repo root: {candidate!r}") from exc
    return SafePath(base=root, rel_path=rel, abs_path=abs_path)


def resolved(candidate: str | pathlib.Path) -> pathlib.Path:
    """Return the path resolved, refusing a symlink loop on every Python.

    `Path.resolve()` raised RuntimeError on a loop up to 3.12 and resolves past one since 3.13;
    `os.path.realpath(strict=True)` names a loop as `ELOOP` on both, and an absent path as
    `ENOENT`, which resolves as far as it exists.

    Args:
        candidate: The path, absolute or relative to the working directory.

    Returns:
        The resolved path.

    Raises:
        ContainmentError: The path loops through symlinks.
    """
    try:
        return pathlib.Path(os.path.realpath(candidate, strict=True))
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ContainmentError(f"Path is a symlink loop: {str(candidate)!r}") from exc
        return pathlib.Path(candidate).resolve()


def directory_lookup_flags() -> int:
    """Return directory traversal flags that avoid requiring read permission where possible."""
    return getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY


def _open_dir(dir_fd: int, name: str, *, create: bool) -> int:
    """Return a descriptor on a subdirectory, creating it when missing and asked to.

    Args:
        dir_fd: A descriptor on the parent directory.
        name: The subdirectory's name.
        create: Whether to create it when missing.

    Returns:
        A directory descriptor the caller owns.

    Raises:
        FileNotFoundError: The subdirectory is missing and `create` is off.
    """
    flags = directory_lookup_flags() | os.O_NOFOLLOW
    try:
        return os.open(name, flags, dir_fd=dir_fd)
    except FileNotFoundError:
        if not create:
            raise
    with contextlib.suppress(FileExistsError):
        os.mkdir(name, dir_fd=dir_fd)
    return os.open(name, flags, dir_fd=dir_fd)


def open_contained(sp: SafePath, flags: int, *, create_parents: bool = False) -> int:
    """Open a contained path one component at a time from a descriptor on its base.

    Opening a contained path again by its full name is a second lookup, and a jailed background
    command can swap a component for a symlink out of the workspace in between; for a write the
    host file is truncated before any after-the-fact check. `O_NOFOLLOW` on every hop, the
    parents this creates included, contains the walk by construction. `..` and an absolute path
    are refused here too, so containment holds for a hand-built SafePath. Unless `O_DIRECTORY`
    is asked for, the leaf must be a regular file, checked by `fstat` on the descriptor just
    opened, never by name. `O_NONBLOCK` keeps the open from blocking on a FIFO swapped in for
    the leaf; the flag is cleared before the caller reads or writes.

    Args:
        sp: The contained path.
        flags: The `os.open` flags.
        create_parents: Whether to create missing parent directories along the walk.

    Returns:
        A descriptor the caller owns.

    Raises:
        ContainmentError: The path is not relative, contains `..`, or a component became a symlink.
        NotDirectoryError: A component to open as a directory is not a directory.
        NotRegularFileError: The leaf is not a regular file.
        OSError: The open failed for any other reason.
    """
    rel_path = sp.rel_path
    if rel_path.is_absolute():
        raise ContainmentError(f"Path is not relative to the workspace: {rel_path}")
    if ".." in rel_path.parts:
        raise ContainmentError(f"Path contains '..': {rel_path}")
    dir_fd = os.open(sp.base, directory_lookup_flags())
    at = "."  # the component the walk is on, for the error path below
    try:
        for at in rel_path.parts[:-1]:
            child = _open_dir(dir_fd, at, create=create_parents)
            os.close(dir_fd)
            dir_fd = child
        # The root itself is the one path with no leaf to name.
        at = rel_path.name or "."
        if flags & os.O_DIRECTORY:
            return os.open(at, flags | os.O_NOFOLLOW, 0o644, dir_fd=dir_fd)
        fd = os.open(at, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644, dir_fd=dir_fd)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise NotRegularFileError(f"Not a regular file: {rel_path}")
            os.set_blocking(fd, True)
        except BaseException:
            os.close(fd)
            raise
        return fd
    except NotADirectoryError as exc:
        # O_NOFOLLOW|O_DIRECTORY on a symlink is ENOTDIR on Linux, not ELOOP; one lstat names it.
        with contextlib.suppress(OSError):
            if stat.S_ISLNK(os.lstat(at, dir_fd=dir_fd).st_mode):
                raise ContainmentError(
                    f"Path became a symlink while it was being used: {rel_path}"
                ) from exc
        raise NotDirectoryError(f"Path component is not a directory: {rel_path}") from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ContainmentError(
                f"Path became a symlink while it was being used: {rel_path}"
            ) from exc
        if exc.errno == errno.ENXIO:
            # O_WRONLY|O_NONBLOCK on a reader-less FIFO: the open itself rejects the leaf.
            raise NotRegularFileError(f"Not a regular file: {rel_path}") from exc
        raise
    finally:
        os.close(dir_fd)


def read_contained(sp: SafePath, *, errors: str = "strict", limit_chars: int | None = None) -> str:
    """Read the file's text through a descriptor walked from its base.

    Args:
        sp: The contained path.
        errors: The decode error handler.
        limit_chars: The most characters pulled into memory, so a huge file cannot OOM the
            unsandboxed agent; a caller detects truncation by reading one more. None reads
            the whole file.

    Returns:
        The text.

    Raises:
        UnicodeDecodeError: The file is not valid text under the handler.
    """
    fd = open_contained(sp, os.O_RDONLY)
    with os.fdopen(fd, encoding="utf-8", errors=errors) as handle:
        return handle.read() if limit_chars is None else handle.read(limit_chars)


def host_workspace(root: pathlib.Path, hide: Iterable[str] = ()) -> Workspace:
    """Return the boundary of a host-side read: the root minus `.git` and the hidden set.

    Args:
        root: The workspace root.
        hide: `[sandbox].hide_paths`; agent6's private dirs are hidden without it.

    Returns:
        The workspace, each denied root resolved.
    """
    denied = (root / ".git", *paths.hidden_paths(pathlib.Path(p) for p in hide))
    # realpath, not resolve(): on Python 3.12 resolve() raises RuntimeError on a symlink loop.
    return Workspace(root=root, denied=tuple(pathlib.Path(os.path.realpath(p)) for p in denied))


def read_workspace_text(root: pathlib.Path, name: str, hide: Iterable[str] = ()) -> str:
    """Return a workspace file's text for a host-side read, "" when it is out of bounds.

    The agent reads these unconfined and their text reaches a prompt, so a link committed to
    the repo must not pull in a host file: the real path stays inside the root, outside `.git`
    and outside the hidden set, and the read walks a descriptor from the root.

    Args:
        root: The workspace root.
        name: The file, relative to the root.
        hide: `[sandbox].hide_paths`; agent6's private dirs are hidden without it.

    Returns:
        The text with undecodable bytes replaced; "" when the file is missing, unreadable,
        not a regular file, or resolves out of bounds.
    """
    try:
        return read_contained(host_workspace(root, hide).resolve_read(name), errors="replace")
    except (OSError, ContainmentError):
        return ""


def read_bytes_contained(sp: SafePath, *, limit_bytes: int | None = None) -> bytes:
    """Return the file's bytes, read through a descriptor walked from its base.

    Args:
        sp: The contained path.
        limit_bytes: The maximum bytes to read; None reads to EOF.

    Returns:
        The file, or its bounded prefix.
    """
    fd = open_contained(sp, os.O_RDONLY)
    with os.fdopen(fd, "rb") as handle:
        return handle.read(limit_bytes)


def list_contained(sp: SafePath) -> list[ContainedEntry]:
    """Return the directory's entries, listed through a descriptor walked from its base.

    A listing taken by full path is a second lookup, so it can be a host directory's.

    Args:
        sp: The contained directory.

    Returns:
        The entries, unsorted; a link that cannot be followed is no directory.
    """
    fd = open_contained(sp, os.O_RDONLY | os.O_DIRECTORY)
    listed: list[ContainedEntry] = []
    try:
        with os.scandir(fd) as entries:
            for entry in entries:
                is_dir = False
                # A dangling link answers False here, and one that loops raises.
                with contextlib.suppress(OSError):
                    is_dir = entry.is_dir()
                listed.append(ContainedEntry(entry.name, is_dir, entry.is_symlink()))
    finally:
        os.close(fd)
    return listed


def unlink_contained(sp: SafePath) -> None:
    """Remove the file by name relative to a descriptor walked to its parent.

    Args:
        sp: The contained file.

    Raises:
        ContainmentError: The path names the base itself, or a component is not a directory.
    """
    if not sp.rel_path.name:
        raise ContainmentError(f"Not a file: {sp.rel_path}")
    parent = SafePath(sp.base, sp.rel_path.parent, sp.abs_path.parent)
    fd = open_contained(parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.unlink(sp.rel_path.name, dir_fd=fd)
    finally:
        os.close(fd)


def disk_bytes(content: str, *, like: bytes | None) -> bytes:
    """Encode the content as a write puts it on disk, keeping the file's line ending.

    A text read translates CRLF to LF, so when the file's first line ending is CRLF every line
    ending in the content is written as CRLF (one already there is not doubled).

    Args:
        content: The text to write.
        like: The file's bytes before the write, or None for a new file.

    Returns:
        The bytes to write.
    """
    if like is not None:
        i = like.find(b"\n")
        if i > 0 and like[i - 1 : i] == b"\r":
            content = content.replace("\r\n", "\n").replace("\n", "\r\n")
    return content.encode("utf-8")


def write_contained(sp: SafePath, content: str) -> int:
    """Replace the file's text through a descriptor walked from its base.

    Missing parent directories are created along the same walk.

    Args:
        sp: The contained path.
        content: The new text.

    Returns:
        The number of bytes written.
    """
    like = None
    with contextlib.suppress(OSError, ContainmentError):
        like = read_bytes_contained(sp)
    data = disk_bytes(content, like=like)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = open_contained(sp, flags, create_parents=True)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return len(data)
