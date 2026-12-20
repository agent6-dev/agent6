"""Own one child's files until the worker starts or is reaped."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pathlib
import secrets
from collections.abc import Generator

from agent6 import child_records, journal_tail, json_shape, paths
from agent6.app.parallel import directories, launch
from agent6.context import memory
from agent6.harness.parallel import repo as child_repo
from agent6.sessions import journal, layout
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read


@dataclasses.dataclass(slots=True)
class Attempt:
    """Record exclusive creations, including a continuation's restored checkout."""

    spec: child_records.ChildSpec
    session: pathlib.Path
    group: directories.Group
    start_at: int = 0
    _handles: contextlib.ExitStack = dataclasses.field(default_factory=contextlib.ExitStack)
    _clone: directories.Entry = dataclasses.field(init=False)
    _created: list[directories.Entry] = dataclasses.field(default_factory=list)
    _kept: list[str] = dataclasses.field(default_factory=list)
    _previous: list[tuple[int, pathlib.Path, str]] = dataclasses.field(default_factory=list)

    pid: int = 0
    _finished: bool = False

    def __post_init__(self) -> None:
        self._handles.callback(self.group.settle, self.keep)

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

    def _remove(self) -> None:
        for entry in reversed(self._created):
            try:
                entry.remove()
            except (OSError, launch.LaunchError) as exc:
                self.keep(entry.path, str(exc))

    def keep(self, path: pathlib.Path, why: str) -> None:
        """Name a path this attempt does not own in a failure notice."""
        self._kept.append(f"kept {path}: {why}")

    def clone(self, origin: pathlib.Path, *, copy_objects: bool) -> None:
        """Reserve the checkout before either backend can populate or clear it.

        Args:
            origin: The parent's repository.
            copy_objects: Whether to copy the repository's object files.

        Raises:
            ChildRepoError: The clone failed.
        """
        root = self.spec.worktree
        self.group.check()
        self._clone, _ = directories.directory(
            self._handles, self.group.worktrees.fd, root, reserve="exclusive"
        )
        self._created.append(self._clone)
        # Both clones run on the host: only its procfs exposes the launcher's descriptor.
        dest = self._clone.destination()
        try:
            child_repo.clone_worktree(origin, dest, copy_objects=copy_objects)
        except child_repo.ChildRepoError as exc:
            raise child_repo.ChildRepoError(str(exc).replace(str(dest), str(root))) from exc

    def checkout(self) -> pathlib.Path:
        """Return the held checkout for the next Git step, once its name still matches.

        Returns:
            The held directory where Git runs on the host; the checked name where git runs in
            the jail of a recorded checkout above it.

        Raises:
            LaunchError: A sibling replaced the checkout.
        """
        root = self.spec.worktree
        self.group.check()
        if not self._clone.current():
            raise launch.LaunchError(f"reserved checkout was replaced: {root}")
        # A jailed git cannot enter the launcher's procfs; the jail bounds where a link leads.
        if git_policy.current_policy().backend == "git" and paths.recorded_checkout(root):
            return root
        return self._clone.destination()

    def receipt(self) -> launch.CloneReceipt:
        """Bind the worker's receipt to the reservation.

        Returns:
            The receipt for the reserved checkout.

        Raises:
            LaunchError: The receipt describes a different checkout.
        """
        root = self.spec.worktree
        self.group.check()
        clone = launch.CloneReceipt.capture(root)
        held = os.fstat(self._clone.fd)
        if clone.directory != (held.st_dev, held.st_ino):
            raise launch.LaunchError(f"reserved checkout was replaced: {root}")
        return clone

    def prepare_private(self, directory: pathlib.Path, *, reuse: bool) -> None:
        """Save a validated continuation's old launch pair until the next start."""
        self.group.check()
        fd = self.group.private.fd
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

        Args:
            path: The file in the group's private launch directory.
            text: The contents to write as UTF-8.

        Raises:
            LaunchError: The name is taken.
        """
        parent = self.group.private.fd
        try:
            fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
            self._handles.callback(os.close, fd)
        except FileExistsError as exc:
            self.keep(path, "it already existed")
            raise launch.LaunchError(f"cannot publish {path}") from exc
        self._created.append(directories.Entry(path, parent, fd))
        with os.fdopen(fd, "w", encoding="utf-8", closefd=False) as stream:
            stream.write(text)

    def prepare_state(self, origin: pathlib.Path, state: pathlib.Path, *, seed: bool) -> None:
        """Seed only a new store and mark the execution's journal boundary.

        Args:
            origin: The repository supplying the parent's memory store.
            state: The child's state directory.
            seed: Whether to copy memory into a new store.

        Raises:
            LaunchError: A prior state path is not a plain directory.
        """
        entry, created = directories.directory(
            self._handles, self.group.state, state, reserve="state"
        )
        if created:
            self._created.append(entry)
            if seed:
                memory.seed_store(paths.state_dir(origin), entry.destination())
        else:
            self.keep(state, "it already existed")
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
                row: object = json.loads(log.readline())
                if not json_shape.is_object(row):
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
            self.keep(entry.path, "unknown start")
        for _, path, backup in self._previous:
            self.keep(path.with_name(backup), "earlier launch")

    def finish(
        self, directory: pathlib.Path | None, pid: int, error: str
    ) -> child_records.Launched | child_records.ChildResult:
        """Hand a started child to the watch, or undo this attempt after reap or spawn failure.

        Args:
            directory: The reported session directory, or None without a start report.
            pid: The worker's process id, or zero if it never spawned.
            error: The launch failure to report if the child did not start.

        Returns:
            The worker to follow or the failure with any paths kept.
        """
        self._finished = True
        status: child_records.EndStatus = "never_started"
        with self._handles:
            branch = git_read.run_branch_for(self.spec.session_id)
            try:
                if directory is None and pid and self._started(pid):
                    directory = self.session
            except (OSError, ValueError, launch.LaunchError) as exc:
                self._unknown_start(exc)
                status = "failed"
            else:
                if directory is None and self.session.exists():
                    self.keep(self.session, "child session record")
                if directory is None:
                    self._remove()
                for fd, path, backup in reversed(self._previous):
                    try:
                        if directory is None:
                            os.link(
                                backup,
                                path.name,
                                src_dir_fd=fd,
                                dst_dir_fd=fd,
                                follow_symlinks=False,
                            )
                        os.unlink(backup, dir_fd=fd)
                    except OSError as exc:
                        self.keep(path.with_name(backup), str(exc))
        # The reason is built here: the group's notes arrive as the last attempt settles it.
        if directory is not None:
            return child_records.Launched(self.spec, directory, branch, pid)
        lead = error if status == "failed" else error or "no start report"
        return child_records.ChildResult(
            self.spec,
            self.session,
            branch,
            child_records.ChildEnd(status, error="; ".join([lead, *self._kept])),
            pid=pid,
        )
