"""Own one child's files until the worker starts or is reaped."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pathlib
import secrets
import shutil
import sys
import threading
from collections.abc import Generator
from typing import Literal

from agent6 import child_records, journal_tail, paths
from agent6.app.parallel import launch
from agent6.context import memory
from agent6.harness.parallel import repo as child_repo
from agent6.sessions import journal, layout
from agent6.vcs.git import read as git_read

_DIR = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY


@dataclasses.dataclass(frozen=True, slots=True)
class _Entry:
    path: pathlib.Path
    parent: int
    fd: int
    kind: Literal["tree", "parent", "file"]

    def remove(self) -> None:
        # Descend only from the open tree. A sibling can rename the group or the clone.
        if self.kind == "tree":
            with os.scandir(self.fd) as entries:
                for entry in entries:
                    with contextlib.suppress(FileNotFoundError):
                        if entry.is_dir(follow_symlinks=False):
                            shutil.rmtree(entry.name, dir_fd=self.fd)
                        else:
                            os.unlink(entry.name, dir_fd=self.fd)
        current = os.stat(self.path.name, dir_fd=self.parent, follow_symlinks=False)
        if not os.path.samestat(current, os.fstat(self.fd)):
            if self.kind == "tree":
                raise launch.LaunchError("replacement left intact, removed the reserved files")
            raise launch.LaunchError("the entry was replaced")
        if self.kind == "file":
            os.unlink(self.path.name, dir_fd=self.parent)
        else:
            os.rmdir(self.path.name, dir_fd=self.parent)


# Each launching thread holds its own descriptors. Only the last can remove a parent.
_parents: dict[pathlib.Path, set[_Entry]] = {}
_parent_lock = threading.Lock()


@dataclasses.dataclass(slots=True)
class Attempt:
    """Record exclusive creations, including a continuation's restored checkout."""

    spec: child_records.ChildSpec
    session: pathlib.Path
    start_at: int = 0
    _handles: contextlib.ExitStack = dataclasses.field(default_factory=contextlib.ExitStack)
    _dirs: dict[pathlib.Path, int] = dataclasses.field(default_factory=dict)
    _created: list[_Entry] = dataclasses.field(default_factory=list)
    _kept: list[str] = dataclasses.field(default_factory=list)
    _previous: list[tuple[int, pathlib.Path, str]] = dataclasses.field(default_factory=list)

    pid: int = 0
    _finished: bool = False

    @contextlib.contextmanager
    def guard(self) -> Generator[None]:
        """Unwind an exceptional exit before or during launch."""
        try:
            yield
        except BaseException as exc:
            self.abort(exc)
            raise

    def abort(self, exc: BaseException) -> None:
        """Attach retained paths to the exception leaving the launch."""
        if not self._finished:
            self.finish(None, self.pid, str(exc))
            for note in self._kept:
                exc.add_note(note)

    def _hold(self, fd: int) -> int:
        self._handles.callback(os.close, fd)
        return fd

    def _directory(self, path: pathlib.Path, *, tree: bool = False) -> int:
        with _parent_lock:
            return self._open(path, tree=tree)

    def _parent(self, path: pathlib.Path) -> int:
        if path in self._dirs:
            return self._dirs[path]
        if path in _parents:
            return self._open(path)
        try:
            return self._hold(os.open(path, _DIR))
        except FileNotFoundError:
            return self._open(path)

    def _open(self, path: pathlib.Path, *, tree: bool = False) -> int:
        parent = self._parent(path.parent)
        try:
            os.mkdir(path.name, 0o700, dir_fd=parent)
        except FileExistsError as exc:
            if tree:
                self.keep(path, "it already existed")
                raise launch.LaunchError(f"cannot create {path}") from exc
            try:
                fd = self._hold(os.open(path.name, _DIR, dir_fd=parent))
            except NotADirectoryError as bad:
                self.keep(path, "a symlink or not a directory")
                raise launch.LaunchError("cannot open the launch directory") from bad
            if path in _parents:
                held = next(iter(_parents[path]))
                if not os.path.samestat(os.fstat(held.fd), os.fstat(fd)):
                    raise launch.LaunchError(f"launch directory replaced: {path}") from exc
                self._share(path, parent, fd)
        else:
            try:
                fd = self._hold(os.open(path.name, _DIR, dir_fd=parent))
                if tree:
                    with os.scandir(fd) as entries:
                        if next(entries, None) is not None:
                            raise launch.LaunchError("the directory was not empty")
            except (OSError, launch.LaunchError) as exc:
                self.keep(path, str(exc))
                raise launch.LaunchError(f"cannot reserve {path}") from exc
            if tree:
                self._created.append(_Entry(path, parent, fd, "tree"))
            else:
                self._share(path, parent, fd)
        self._dirs[path] = fd
        return fd

    def _share(self, path: pathlib.Path, parent: int, fd: int) -> None:
        entry = _Entry(path, parent, fd, "parent")
        _parents.setdefault(path, set()).add(entry)
        self._created.append(entry)

    def _release(self, *, undo: bool) -> None:
        for entry in reversed(self._created):
            try:
                if entry.kind == "parent":
                    with _parent_lock:
                        users = _parents[entry.path]
                        users.remove(entry)
                        if not users:
                            del _parents[entry.path]
                            if undo:
                                entry.remove()
                elif undo:
                    entry.remove()
            except FileNotFoundError:
                continue
            except (OSError, launch.LaunchError) as exc:
                self.keep(entry.path, str(exc))

    def keep(self, path: pathlib.Path, why: str) -> None:
        """Name a path this attempt does not own in a failure notice."""
        self._kept.append(f"kept {path}: {why}")

    def clone(self, origin: pathlib.Path, *, copy_objects: bool) -> None:
        """Reserve the checkout before either backend can populate or clear it.

        Raises:
            ChildRepoError: The clone failed.
        """
        root = self.spec.worktree
        self._directory(root.parent.parent)
        self._directory(root.parent)
        fd = self._directory(root, tree=True)
        # Both clones run on the host: only its procfs exposes the launcher's descriptor.
        dest = pathlib.Path(f"/proc/{os.getpid()}/fd/{fd}") if sys.platform == "linux" else root
        try:
            child_repo.clone_worktree(origin, dest, copy_objects=copy_objects)
        except child_repo.ChildRepoError as exc:
            raise child_repo.ChildRepoError(str(exc).replace(str(dest), str(root))) from exc

    def checkout(self) -> pathlib.Path:
        """Check the checkout name before passing it to Git.

        Returns:
            The reserved worktree path.

        Raises:
            LaunchError: A sibling replaced the checkout.
        """
        root = self.spec.worktree
        if not os.path.samestat(root.lstat(), os.fstat(self._dirs[root])):
            raise launch.LaunchError(f"reserved checkout was replaced: {root}")
        return root

    def receipt(self) -> launch.CloneReceipt:
        """Bind the worker's receipt to the reservation.

        Returns:
            The receipt for the reserved checkout.

        Raises:
            LaunchError: The receipt describes a different checkout.
        """
        root = self.spec.worktree
        clone = launch.CloneReceipt.capture(root)
        held = os.fstat(self._dirs[root])
        if clone.directory != (held.st_dev, held.st_ino):
            raise launch.LaunchError(f"reserved checkout was replaced: {root}")
        return clone

    def prepare_private(self, directory: pathlib.Path, *, reuse: bool) -> None:
        """Save a validated continuation's old launch pair until the next start."""
        self._directory(directory.parent)
        fd = self._directory(directory)
        launch.private_dir(directory, fd=fd)
        if reuse:
            for suffix in (".json", "-config.toml"):
                path = directory / f"child-{self.spec.number}{suffix}"
                backup = f"{path.name}.{secrets.token_hex(12)}"
                try:
                    os.link(path.name, backup, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                self._previous.append((fd, path, backup))
                os.unlink(path.name, dir_fd=fd)

    def write(self, path: pathlib.Path, text: str) -> None:
        """Record the private file before writing the first byte.

        Raises:
            LaunchError: The name is taken.
        """
        parent = self._dirs[path.parent]
        try:
            fd = self._hold(
                os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
            )
        except FileExistsError as exc:
            self.keep(path, "it already existed")
            raise launch.LaunchError(f"cannot publish {path}") from exc
        self._created.append(_Entry(path, parent, fd, "file"))
        with os.fdopen(fd, "w", encoding="utf-8", closefd=False) as stream:
            stream.write(text)

    def prepare_state(self, origin: pathlib.Path, state: pathlib.Path, *, seed: bool) -> None:
        """Seed only a new store and mark the execution's journal boundary.

        Raises:
            LaunchError: A prior state path is not a plain directory.
        """
        try:
            self._directory(state, tree=True)
        except launch.LaunchError as exc:
            if (
                not isinstance(exc.__cause__, FileExistsError)
                or not state.is_dir()
                or state.is_symlink()
            ):
                raise
        else:
            if seed:
                memory.seed_store(paths.state_dir(origin), state)
        with (
            contextlib.suppress(FileNotFoundError),
            (self.session / layout.LOGS_NAME).open("rb") as log,
        ):
            self.start_at = journal_tail.complete_end(log)

    def _started(self, pid: int) -> bool:
        # A poll may have consumed the report, or a stop may have cut it off.
        called = foreign = False
        with (
            contextlib.suppress(FileNotFoundError),
            (self.session / layout.LOGS_NAME).open("rb") as log,
        ):
            end = journal_tail.complete_end(log)
            log.seek(self.start_at)
            while log.tell() < end:
                row = json.loads(log.readline())
                if not isinstance(row, dict):
                    continue
                if row.get("type") in journal.SESSION_START_EVENTS:
                    if row.get("worker_pid") == pid:
                        return True
                    foreign = True
                if row.get("type") == journal.ModelCall.TYPE:
                    called = True
        if foreign:
            raise launch.LaunchError("another worker reported a start in the child journal")
        return called

    def _unknown_start(self, exc: Exception) -> None:
        self.keep(self.session, f"could not confirm the child start: {exc}")
        for entry in self._created:
            if entry.kind != "parent":
                self.keep(entry.path, "unknown start")
        for _, path, backup in self._previous:
            self.keep(path.with_name(backup), "earlier launch")

    def finish(
        self, directory: pathlib.Path | None, pid: int, error: str
    ) -> child_records.Launched | child_records.ChildResult:
        """Hand a started child to the watch, or undo this attempt after reap or spawn failure.

        Returns:
            The worker to follow or the failure with any paths kept.
        """
        self._finished = True
        with self._handles:
            branch = git_read.run_branch_for(self.spec.session_id)
            try:
                if directory is None and pid and self._started(pid):
                    directory = self.session
            except (OSError, ValueError, launch.LaunchError) as exc:
                self._release(undo=False)
                self._unknown_start(exc)
                return child_records.ChildResult(
                    self.spec,
                    self.session,
                    branch,
                    child_records.ChildEnd("failed", error="; ".join([error, *self._kept])),
                    pid=pid,
                )
            if directory is None and self.session.exists():
                self.keep(self.session, "child session record")
            self._release(undo=directory is None)
            for fd, path, backup in reversed(self._previous):
                try:
                    if directory is None:
                        os.link(
                            backup, path.name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False
                        )
                    os.unlink(backup, dir_fd=fd)
                except OSError as exc:
                    self.keep(path.with_name(backup), str(exc))
            if directory is not None:
                return child_records.Launched(self.spec, directory, branch, pid)
            why = "; ".join([error or "no start report", *self._kept])
            return child_records.ChildResult(
                self.spec,
                self.session,
                branch,
                child_records.ChildEnd("never_started", error=why),
                pid=pid,
            )
