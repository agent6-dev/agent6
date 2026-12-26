"""Open child launch directories from the first root a command can write.

A command can rename a group in a shared container, under `partial` where the worktree base lies
under host `/tmp` or a write grant, and at every level where the base lies inside the repository.
So each name is compared with the open object before a Git step or a removal. Two gaps stay:

- `mkdir` returns no descriptor, so a new directory is accepted when it is empty on open, an empty
  replacement included.
- If a writer swaps the last name after the check, `rmdir` can remove an empty replacement,
  `rename` can move a replacement and `unlink` can remove a replacement file in the private group.
  None of these follows a link at that name.

The operator must not expose another writable name for these paths through a mount alias.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import os
import pathlib
import shutil
import stat
import sys
import threading
from collections.abc import Callable
from typing import Literal

from agent6 import paths
from agent6.app.parallel import launch
from agent6.config import model
from agent6.tools import git_jail, policy
from agent6.vcs.git import policy as git_policy

_DIR = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY


class ParentTraversalError(OSError):
    """A parent component would back out of a directory a command can link."""


def location(
    cfg: model.Config, origin: pathlib.Path, base: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """Return the anchor and the base, following only operator links.

    A link outside the checkout can lead back into it, even through another link.
    A session in another checkout's worktrees anchors at that checkout: commands of the
    outer session can link any directory between the two.

    Args:
        cfg: The configuration that sets write grants.
        origin: The session's checkout.
        base: The requested worktree base.

    Returns:
        The first writable root and the base with links above that root resolved.
        Both paths are the resolved base if the walk reaches no writable root.

    Raises:
        ParentTraversalError: The path backs out of a writable directory.
        OSError: A link loops or the session resolves out of its outer checkout.
    """
    root = paths.checkout_root(origin)
    grants = policy.write_grants(cfg, root, policy.resolve_grants(cfg, root))
    anchors = {root, policy.HOST_TMP, *(grant.real for grant in grants)}
    outer = _outer_checkout(origin)
    if outer is not None:
        if not root.is_relative_to(outer):
            raise OSError(f"{origin} lies in the worktrees of {outer} but resolves to {root}")
        anchors.add(outer)
    current = pathlib.Path("/")
    pending = list(reversed(base.absolute().parts[1:]))
    links = 0
    while pending:
        if current in anchors:
            if ".." in pending:
                raise ParentTraversalError(f"cannot use '..' below {current}: {base}")
            return current, current.joinpath(*reversed(pending))
        name = pending.pop()
        if name == "..":
            current = current.parent
            continue
        step = current / name
        if not step.is_symlink():
            current = step
            continue
        links += 1
        if links > 40:
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(base))
        target = step.readlink()
        if target.is_absolute():
            current = pathlib.Path("/")
            target = target.relative_to(target.anchor)
        pending.extend(reversed(target.parts))
    return current, current


def _outer_checkout(origin: pathlib.Path) -> pathlib.Path | None:
    """Return the outermost checkout whose worktrees hold `origin`, resolved, or None."""
    path = origin.absolute()
    for parent in reversed(path.parents):
        # Worktrees sit under a directory named for their repository's id.
        if (parent / ".git").exists() and paths.repo_id(parent) in path.relative_to(parent).parts:
            return parent.resolve()
    return None


@dataclasses.dataclass(frozen=True, slots=True)
class Entry:
    """A name under an open parent and the object we opened there."""

    path: pathlib.Path
    parent: int
    fd: int

    def entries(self, *, directories_only: bool = False) -> list[pathlib.Path]:
        """List names under the open directory, including links so that open reports the refusal.

        Args:
            directories_only: Skip ordinary files when looking for groups.

        Returns:
            Paths for notices and descriptor-relative opens.

        Raises:
            LaunchError: The directory could not be listed.
        """
        try:
            with os.scandir(self.fd) as entries:
                return sorted(
                    self.path / entry.name
                    for entry in entries
                    if not directories_only
                    or entry.is_symlink()
                    or entry.is_dir(follow_symlinks=False)
                )
        except OSError as exc:
            raise launch.LaunchError(f"cannot list {self.path}: {exc}") from exc

    def destination(self) -> pathlib.Path:
        """Return a host path to the held directory on Linux, its name elsewhere."""
        if sys.platform == "linux":
            return pathlib.Path(f"/proc/{os.getpid()}/fd/{self.fd}")
        return self.path

    def checkout(self) -> pathlib.Path:
        """Return the held checkout for host Git or its checked name for jailed Git.

        Returns:
            The path Git can enter.

        Raises:
            LaunchError: The checkout name was replaced.
        """
        if not self.current():
            raise launch.LaunchError(f"reserved checkout was replaced: {self.path}")
        # A jailed git cannot enter the launcher's procfs; the jail bounds where a link leads.
        if git_policy.current_policy().backend == "git" and paths.recorded_checkout(self.path):
            return self.path
        return self.destination()

    def current(self) -> bool:
        """Return whether this name still denotes the held object."""
        current = os.stat(self.path.name, dir_fd=self.parent, follow_symlinks=False)
        return os.path.samestat(current, os.fstat(self.fd))

    def matches(self, identity: tuple[int, int]) -> bool:
        """Return whether the held directory matches its launch receipt."""
        held = os.fstat(self.fd)
        return (held.st_dev, held.st_ino) == identity

    def held(self) -> str:
        """Return where the held directory is now, for a notice."""
        with contextlib.suppress(OSError):
            return f" at {pathlib.Path(f'/proc/self/fd/{self.fd}').readlink()}"
        return ""

    def remove_group(self) -> bool:
        """Remove only the empty group, never a sibling's files.

        Returns:
            False when the group still contains entries.

        Raises:
            LaunchError: The group was replaced.
            OSError: The group moved or could not be removed.
        """
        if not self.current():
            made = "the directory this dispatch made remains"
            raise launch.LaunchError(f"the entry was replaced; {made}{self.held()}")
        try:
            os.rmdir(self.path.name, dir_fd=self.parent)
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise
            return False
        return True

    def remove(self) -> None:
        """Empty only a reserved tree, then remove the original name if it still matches.

        Raises:
            LaunchError: The reservation moved or was replaced.
            OSError: A file or directory could not be removed.
        """
        file = stat.S_ISREG(os.fstat(self.fd).st_mode)
        if not file:
            git_jail.close_checkout(self.path)
            with os.scandir(self.fd) as entries:
                for entry in entries:
                    with contextlib.suppress(FileNotFoundError):
                        if entry.is_dir(follow_symlinks=False):
                            shutil.rmtree(entry.name, dir_fd=self.fd)
                        else:
                            os.unlink(entry.name, dir_fd=self.fd)
        try:
            if not self.current():
                if not file:
                    reason = "replacement left intact, removed the reserved files"
                    raise launch.LaunchError(reason + self.held())
                raise launch.LaunchError("the entry was replaced")
            if file:
                os.unlink(self.path.name, dir_fd=self.parent)
            else:
                os.rmdir(self.path.name, dir_fd=self.parent)
        except FileNotFoundError as exc:
            if not file:
                reason = "directory moved or removed, emptied the reservation"
                raise launch.LaunchError(reason + self.held()) from exc


def directory(
    handles: contextlib.ExitStack,
    parent: int,
    path: pathlib.Path,
    *,
    reserve: Literal["exclusive", "state"] | None = None,
) -> tuple[Entry, bool]:
    """Create or open one plain directory relative to its parent.

    Args:
        handles: The stack that closes the directory descriptor.
        parent: The open parent directory descriptor.
        path: The directory path. Only the last component is opened.
        reserve: Require an empty new directory for `exclusive`, allow existing
            state for `state`, or omit the reservation for shared directories.

    Returns:
        The open entry and whether mkdir succeeded.

    Raises:
        LaunchError: A reservation was taken, linked or populated before open.
    """
    created = True
    try:
        os.mkdir(path.name, 0o700, dir_fd=parent)
    except FileExistsError as exc:
        if reserve == "exclusive":
            raise launch.LaunchError(f"kept {path}: it already existed") from exc
        created = False
    try:
        fd = os.open(path.name, _DIR, dir_fd=parent)
        handles.callback(os.close, fd)
        if created and reserve:
            with os.scandir(fd) as entries:
                if next(entries, None) is not None:
                    raise launch.LaunchError(f"kept {path}: the directory was not empty")
    except OSError as exc:
        reason = "a symlink or not a directory" if isinstance(exc, NotADirectoryError) else str(exc)
        raise launch.LaunchError(f"kept {path}: {reason}") from exc
    return Entry(path, parent, fd), created


@dataclasses.dataclass(frozen=True, slots=True)
class Existing:
    """Hold existing names from the launch anchors through the last cleanup check."""

    handles: contextlib.ExitStack
    cfg: model.Config
    origin: pathlib.Path
    _chain: list[Entry] = dataclasses.field(default_factory=list)

    def for_group(self, handles: contextlib.ExitStack) -> Existing:
        """Return a walk checking the same ancestors but closing this group's files separately."""
        return Existing(handles, self.cfg, self.origin, self._chain.copy())

    def base(self, path: pathlib.Path) -> int:
        """Return the open base without creating it or following links below the anchor."""
        anchor, base = location(self.cfg, self.origin, path)
        parent = os.open(anchor, _DIR)
        self.handles.callback(os.close, parent)
        for name in base.relative_to(anchor).parts:
            anchor /= name
            parent = self.open(parent, anchor).fd
        return parent

    def open(self, parent: int, path: pathlib.Path, *, file: bool = False) -> Entry:
        """Hold one directory or private file under its open parent.

        Args:
            parent: The parent descriptor.
            path: The path for notices. Only its last component is opened.
            file: Require a regular file instead of a directory.

        Returns:
            The open entry.

        Raises:
            LaunchError: The name is unsafe or does not hold the expected kind.
            FileNotFoundError: The entry is absent.
        """
        if path.name in ("", ".."):
            raise launch.LaunchError(f"invalid child path: {path}")
        try:
            flags = os.O_NOFOLLOW | os.O_RDONLY | os.O_NONBLOCK if file else _DIR
            fd = os.open(path.name, flags, dir_fd=parent)
        except FileNotFoundError as exc:
            raise FileNotFoundError(exc.errno, exc.strerror, str(path)) from exc
        except OSError as exc:
            reason = (
                "a symlink or not a directory" if isinstance(exc, NotADirectoryError) else str(exc)
            )
            raise launch.LaunchError(f"cannot open {path}: {reason}") from exc
        self.handles.callback(os.close, fd)
        if file and not stat.S_ISREG(os.fstat(fd).st_mode):
            raise launch.LaunchError(f"not a regular file: {path}")
        entry = Entry(path, parent, fd)
        self._chain.append(entry)
        return entry

    def jail_home(self, repo_id: str) -> Entry | None:
        """Return the held jail home or None when absent, refusing links below the cache."""
        home = paths.jail_cache_home_of(repo_id)
        try:
            cache = self.base(home.parent.parent)
            homes = self.open(cache, home.parent)
            return self.open(homes.fd, home)
        except FileNotFoundError:
            return None

    def checkout(self, path: pathlib.Path, receipt: launch.CloneReceipt) -> tuple[Entry, Entry]:
        """Hold the group and the checkout named by the receipt.

        Args:
            path: The worktree from the launch.
            receipt: The directories the launcher granted.

        Returns:
            The open group and checkout.

        Raises:
            LaunchError: The checkout or its Git directory was replaced.
        """
        group = path.parent
        repo = self.open(self.base(group.parent.parent), group.parent)
        parent = self.open(repo.fd, group)
        clone = self.open(parent.fd, path)
        if not clone.matches(receipt.directory):
            raise launch.LaunchError("checkout does not match the launch receipt")
        try:
            git = self.open(clone.fd, path / ".git")
        except FileNotFoundError:
            # Without .git, Git can walk up to the origin and prove the wrong work safe.
            self.check()
            _restore_git(clone.fd, receipt.git)
            git = self.open(clone.fd, path / ".git")
        if not git.matches(receipt.git):
            raise launch.LaunchError(".git does not match the launch receipt")
        return parent, clone

    def check(self) -> None:
        """Refuse a moved entry before Git uses a name or cleanup starts.

        Raises:
            LaunchError: An entry moved or was replaced.
        """
        for entry in self._chain:
            try:
                if not entry.current():
                    reason = f"{entry.path} was replaced; kept the original{entry.held()}"
                    raise launch.LaunchError(reason)
            except OSError as exc:
                raise launch.LaunchError(f"cannot check {entry.path}: {exc}{entry.held()}") from exc

    def remove(self, entry: Entry) -> None:
        """Remove one checked clone or home and retire its names from subsequent checks.

        Args:
            entry: A held directory with at most its `.git` held below it.

        Raises:
            LaunchError: A name changed or removal failed.
        """
        self.check()
        try:
            entry.remove()
        except (OSError, launch.LaunchError) as exc:
            reason = str(exc) or type(exc).__name__
            raise launch.LaunchError(f"cannot remove {entry.path}: {reason}") from exc
        self._chain[:] = [e for e in self._chain if e != entry and e.parent != entry.fd]


def _restore_git(fd: int, identity: tuple[int, int]) -> None:
    """Restore a Git directory renamed within the checkout, without following links."""
    with os.scandir(fd) as entries:
        for entry in entries:
            if entry.inode() != identity[1] or not entry.is_dir(follow_symlinks=False):
                continue
            info = entry.stat(follow_symlinks=False)
            if (info.st_dev, info.st_ino) == identity:
                # Trailing slashes require directories even if a file wins the last name.
                os.rename(entry.name + "/", ".git/", src_dir_fd=fd, dst_dir_fd=fd)
                return


@dataclasses.dataclass(slots=True)
class Group:
    """Hold the dispatcher's directories until every attempt settles, not until workers exit."""

    remaining: int
    _handles: contextlib.ExitStack = dataclasses.field(default_factory=contextlib.ExitStack)
    _lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    _created: list[Entry] = dataclasses.field(default_factory=list)
    _chain: list[Entry] = dataclasses.field(default_factory=list)
    worktrees: Entry = dataclasses.field(init=False)
    private: Entry = dataclasses.field(init=False)
    state: int = dataclasses.field(init=False)
    error: str = ""

    def open(
        self,
        cfg: model.Config,
        origin: pathlib.Path,
        group: pathlib.Path,
        private: pathlib.Path,
    ) -> None:
        """Prepare both groups before starting any thread, deferring refusals to the launches."""
        try:
            base = self._base(*location(cfg, origin, group.parent.parent))
            repo, _ = directory(self._handles, base, group.parent)
            self._chain.append(repo)
            self.worktrees = self._group(repo.fd, group)
            self.state = self._base(*location(cfg, origin, paths.state_base()))
            parent = self.state
            for path in (private.parents[1], private.parent):
                entry, _ = directory(self._handles, parent, path)
                self._chain.append(entry)
                parent = entry.fd
            self.private = self._group(parent, private)
            launch.private_dir(private, fd=self.private.fd)
        except (OSError, launch.LaunchError) as exc:
            self.error = str(exc)

    def _base(self, anchor: pathlib.Path, base: pathlib.Path) -> int:
        if base == anchor and not anchor.exists():
            anchor.mkdir(parents=True, mode=0o700, exist_ok=True)
        parent = os.open(anchor, _DIR)
        self._handles.callback(os.close, parent)
        for name in base.relative_to(anchor).parts:
            anchor /= name
            entry, _ = directory(self._handles, parent, anchor)
            self._chain.append(entry)
            parent = entry.fd
        return parent

    def _group(self, parent: int, path: pathlib.Path) -> Entry:
        entry, created = directory(self._handles, parent, path)
        self._chain.append(entry)
        if created:
            self._created.append(entry)
        return entry

    def check(self) -> None:
        """Refuse a replaced name before passing a path to Git or the bootstrap.

        Raises:
            LaunchError: A launch directory could not be opened or has moved.
        """
        if self.error:
            raise launch.LaunchError(self.error)
        for entry in self._chain:
            if not entry.current():
                raise launch.LaunchError(f"launch directory replaced: {entry.path}")

    def launching(self) -> bool:
        """Return whether an attempt has yet to settle, so it may still write into the groups."""
        with self._lock:
            return self.remaining > 0

    def settle(self, keep: Callable[[pathlib.Path, str], None]) -> None:
        """Release only empty groups this dispatch made, never shared repo directories."""
        with self._lock:
            self.remaining -= 1
            if self.remaining:
                return
        with self._handles:
            for entry in reversed(self._created):
                try:
                    entry.remove_group()
                except FileNotFoundError:
                    keep(entry.path, f"directory moved or removed{entry.held()}")
                except (OSError, launch.LaunchError) as exc:
                    keep(entry.path, str(exc))
