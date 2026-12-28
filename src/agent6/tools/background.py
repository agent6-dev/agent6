# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Detached commands: start one, read what it printed, stop it.

A background command outlives the tool call that started it but never the run:
`stop_all` at dispatcher close takes down whatever is still alive.

The launcher owns capture and completion. The host copies bytes into its own logs
and records observed outcomes for surfaces that replay the session.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pathlib
import shlex
import time
from collections.abc import Callable

from agent6 import kinds, paths, portable, terminal
from agent6.sandbox import jail_jobs, jail_launcher, jail_network, jail_session
from agent6.sessions import event_log, journal, journal_tools, shells

# Host records are not granted to commands. Reads and writes retain the opened descriptor.
_LOG_ROOT = "logs"
_LOG_NAME = "out.log"
# Tail rendering reads at most 1 MiB from the host copy.
_TAIL_BYTES = 1 << 20
# Why the outcome of a command an earlier execution left without a result record is unknown.
_NO_END = "no end recorded before the execution that started it ended"


# (argv, extra read-write paths) -> the sandbox policy; the dispatcher owns policy construction.
PolicyFor = Callable[[tuple[str, ...], tuple[pathlib.Path, ...]], kinds.JailPolicy]
# The network a policy's command joins: the run's for `session`, None for every other mode.
NetFor = Callable[[kinds.JailPolicy], jail_network.SessionNetwork | None]


class BackgroundError(Exception):
    """A background command could not be started, or its id is unknown."""


@dataclasses.dataclass(frozen=True, slots=True)
class ShellView:
    """One background command as a caller sees it.

    Attributes:
        id: The `bg<N>` id.
        command: The command as shell text.
        state: "running", "exited", "stopped", "died", "unknown" or "stop failed".
        returncode: The exit code, when known.
        detail: Why the fate is unknown, cleanup failed or output is incomplete, else "".
        duration_s: Seconds from launch to this observation of a running command, or to an
            end the caller watched; None for an end first seen after the fact.
        running: Whether the command is still running, None when the launcher cannot tell.
    """

    id: str
    command: str
    state: str
    returncode: int | None
    detail: str
    duration_s: float | None
    running: bool | None

    def to_wire(self) -> dict[str, object]:
        """Return the fields beside the command's output tail."""
        wire: dict[str, object] = {
            "background_id": self.id,
            "command": terminal.line_preview(self.command),
            "state": self.state,
            "returncode": self.returncode,
            "duration_s": self.duration_s,
            "still_running": self.running,
        }
        if self.detail:
            wire["detail"] = terminal.line_preview(self.detail)
        return wire

    def line(self) -> str:
        """Return the roster line."""
        code = "" if self.returncode is None else f" (exit {self.returncode})"
        detail = f" -- {terminal.line_preview(self.detail)}" if self.detail else ""
        return f"[{self.id}] {self.state}{code}: {terminal.line_preview(self.command)}{detail}"


@dataclasses.dataclass(slots=True)
class _Shell:
    id: str
    command: str
    dir: pathlib.Path
    job: jail_jobs.SessionJob
    # The host record's descriptor is never selected again by path.
    log_fd: int
    started: float
    ended: bool = False
    final_duration_s: float | None = None
    stopped: bool = False
    # Why a stop could not be confirmed, "" when the command is gone.
    stop_error: str = ""
    output_error: str = ""
    # Whether the journal is owed this command's end: from its hand-back until that is written.
    end_unwritten: bool = False
    moved_by_operator: bool = False


def _highest_shell_seq(root: pathlib.Path) -> int:
    """Return the largest `bg<N>` already recorded under the root, or 0.

    Both `<root>/bg<N>` and `<root>/logs/bg<N>` are scanned: an execution that died between
    creating them leaves only one behind.

    Args:
        root: The shells dir under the session dir.

    Returns:
        The largest N, or 0.
    """
    highest = 0
    for directory in (root, root / _LOG_ROOT):
        with contextlib.suppress(OSError):
            for entry in directory.iterdir():
                highest = max(highest, shells.seq_of(entry.name))
    return highest


class BackgroundShells:
    """The run's background commands. Not thread-safe: one loop drives it.

    Args:
        root: The shells dir under the session dir.
        emit: The run's event sink, for the hand-back and the end of each command.
        execution: The id of the execution that starts the commands, kept in each start record.
    """

    def __init__(
        self,
        root: pathlib.Path,
        emit: Callable[[journal.Event], None] = lambda _event: None,
        *,
        execution: str = "",
    ) -> None:
        self._root = root
        self._emit = emit
        self._execution = execution
        self._shells: dict[str, _Shell] = {}
        self._ends: list[journal_tools.CommandEnded] = []
        # A resumed run reuses the session dir, and two commands never share a log.
        self._seq = _highest_shell_seq(root)
        # The ids an earlier execution issued: its end stopped every one of them.
        self._earlier = self._seq
        # A crash records no end, and a start record without one reads as a running command.
        left = jail_session.BackgroundStatus(running=False, returncode=None, error=_NO_END)
        for shell_id in shells.unfinished_ids(root):
            portable.atomic_write(
                root / shell_id / shells.RESULT_NAME, json.dumps(dataclasses.asdict(left))
            )
        # Copied logs live on the host, outside the command's grants.
        self.log_root = root / _LOG_ROOT
        paths.mkdir_for_real_user(self.log_root)

    def start(
        self,
        argv: tuple[str, ...],
        policy_for: PolicyFor,
        *,
        session: jail_session.JailSession | None = None,
        net_for: NetFor | None = None,
    ) -> ShellView:
        """Start a command detached.

        Args:
            argv: The command.
            policy_for: Builds the sandbox policy for the original argv.
            session: The run's jail session; the command runs inside it, sharing its netns so
                a later command can reach it. None gives it a launcher of its own.
            net_for: The network a launcher of its own joins for the built policy; None joins
                none, which a `session` policy refuses.

        Returns:
            The command as registered.

        Raises:
            BackgroundError: The command could not be started or recorded.
        """
        self._seq += 1
        shell_id = f"bg{self._seq}"
        shell_dir = self._root / shell_id
        paths.mkdir_for_real_user(shell_dir)
        log_fd = self._open_log(shell_id)
        job: jail_jobs.SessionJob
        try:
            policy = policy_for(argv, ())
            started = time.monotonic()
            job = jail_jobs.start_in_jail(
                policy,
                outcome_dir=shell_dir,
                session=session,
                session_net=None if net_for is None else net_for(policy),
            )
        except (jail_launcher.JailUnavailableError, OSError) as exc:
            os.close(log_fd)
            raise BackgroundError(f"could not start a background command: {exc}") from exc
        shell = _Shell(shell_id, shlex.join(argv), shell_dir, job, log_fd, started)
        view = self._register(shell)
        # After the first look: the call's `tool.result` names the job before a row ends it.
        shell.end_unwritten = True
        return view

    def adopt(
        self, handoff: kinds.BackgroundHandoff, *, session: jail_session.JailSession
    ) -> ShellView:
        """Register a running command the launcher handed back, log and all.

        It becomes a background job once `hand_back` journals it.

        Args:
            handoff: The launcher's record of the command.
            session: The run's jail session the command runs in.

        Returns:
            The command as registered.

        Raises:
            BackgroundError: The log could not be opened or the record written; the command is
                stopped first.
        """
        started = time.monotonic() - handoff.duration_s
        self._seq += 1
        shell_id = f"bg{self._seq}"
        shell_dir = self._root / shell_id
        paths.mkdir_for_real_user(shell_dir)
        job = jail_jobs.SessionJob(session, handoff.handle, shell_dir)
        command = shlex.join(handoff.argv)
        # Only the host record is opened; the handle selects the launcher-owned capture.
        try:
            log_fd = self._open_log(shell_id)
        except (OSError, BackgroundError) as exc:
            rollback_error = self._rollback(
                _Shell(
                    id=shell_id,
                    command=command,
                    dir=shell_dir,
                    job=job,
                    log_fd=-1,
                    started=started,
                    stopped=True,
                )
            )
            detail = f"; cleanup failed: {rollback_error}" if rollback_error else ""
            raise BackgroundError(
                f"could not open the handed-back command's log: {exc}{detail}"
            ) from exc
        shell = _Shell(shell_id, command, shell_dir, job, log_fd, started)
        return self._register(shell)

    def hand_back(
        self, shell_id: str, handoff: kinds.BackgroundHandoff, *, requested: bool
    ) -> None:
        """Journal an adopted command as the background job it continues as.

        A command the operator's stop ends at the hand-back never is one, so no row ends it.

        Args:
            shell_id: The command's id.
            handoff: The launcher's record of the command.
            requested: Whether the operator asked to move this command.
        """
        self._emit(
            journal_tools.CommandBackgrounded(
                background_id=shell_id, handle=handoff.handle, elapsed_s=handoff.duration_s
            )
        )
        shell = self._get(shell_id)
        shell.end_unwritten = True
        shell.moved_by_operator = requested

    def take_ends(self) -> tuple[journal_tools.CommandEnded, ...]:
        """Return the unreported ends of commands the operator moved, without probing again."""
        ends = tuple(self._ends)
        self._ends.clear()
        return ends

    def _register(self, shell: _Shell) -> ShellView:
        """Record and expose the shell, or stop it when the record cannot be written.

        Args:
            shell: The command just started or adopted.

        Returns:
            The shell's view.

        Raises:
            BackgroundError: The record could not be written.
        """
        meta = shell.dir / shells.META_NAME
        try:
            meta.write_text(
                json.dumps(
                    {
                        "id": shell.id,
                        "command": shell.command,
                        "execution": self._execution,
                    }
                ),
                encoding="utf-8",
            )
        except OSError as exc:
            rollback_error = self._rollback(shell)
            with contextlib.suppress(OSError):
                meta.unlink()
            detail = f"; cleanup failed: {rollback_error}" if rollback_error else ""
            raise BackgroundError(
                f"could not record background command {shell.id}: {exc}{detail}"
            ) from exc
        self._shells[shell.id] = shell
        return self._view(shell)

    def _rollback(self, shell: _Shell) -> str:
        """Retain ownership until failed registration has stopped, copied and closed.

        Args:
            shell: The command whose registration failed.

        Returns:
            An empty string after cleanup, otherwise the failure kept for teardown to retry.
        """
        self._shells[shell.id] = shell
        try:
            shell.stop_error = shell.job.stop()
            if shell.stop_error:
                return shell.stop_error
            if shell.log_fd >= 0:
                shell.output_error = shell.job.copy_output(shell.log_fd)
            shell.stop_error = shell.job.close()
            if shell.stop_error:
                return shell.stop_error
            log_fd, shell.log_fd = shell.log_fd, -1
            if log_fd >= 0:
                os.close(log_fd)
        except OSError as exc:
            shell.stop_error = f"rollback persistence or closure failed: {exc}"
            return shell.stop_error
        del self._shells[shell.id]
        return ""

    def _open_log(self, shell_id: str) -> int:
        """Create a private host log without following a replaced path.

        Args:
            shell_id: The command's `bg<N>` id.

        Returns:
            The read-write descriptor retained for all copies and tail reads.

        Raises:
            BackgroundError: The log directory already exists.
        """
        root_fd = os.open(
            self.log_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        )
        try:
            try:
                os.mkdir(shell_id, 0o700, dir_fd=root_fd)
            except FileExistsError as exc:
                raise BackgroundError(
                    f"the background log directory for {shell_id} already exists;"
                    " a command may have created it"
                ) from exc
            dir_fd = os.open(
                shell_id,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=root_fd,
            )
            try:
                return os.open(
                    _LOG_NAME,
                    os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o600,
                    dir_fd=dir_fd,
                )
            finally:
                os.close(dir_fd)
        finally:
            os.close(root_fd)

    @property
    def has_commands(self) -> bool:
        """Return whether this execution owns a command without probing its status."""
        return bool(self._shells)

    def roster(self) -> list[ShellView]:
        """Return every background command this run started, live or not."""
        return [self._view(s) for s in self._shells.values()]

    def running(self) -> int:
        """Return how many commands the roster reports as running."""
        return sum(view.running is True for view in self.roster())

    def settle(self) -> None:
        """Observe every command, which is what writes an ending down.

        Only an observed exit reaches disk, so without this a surface in another process shows
        a command that ended in seconds as maybe-running for the rest of the run. Called at the
        turn boundary.
        """
        for shell in self._shells.values():
            self._view(shell)

    def read(
        self,
        shell_id: str,
        *,
        tail_lines: int,
        wait_s: float = 0.0,
        interrupted: Callable[[], bool] = lambda: False,
    ) -> tuple[ShellView, str]:
        """Return the tail of what the command has printed, optionally after waiting for it.

        Args:
            shell_id: The command's id.
            tail_lines: The most lines returned.
            wait_s: How long to wait for the command to end first; it returns as soon as the
                command ends, so one call replaces a dozen polls.
            interrupted: Cuts the wait short; the operator's Stop is polled at a turn boundary,
                which a tool call in flight never reaches.

        Returns:
            The command's view and its output, with a note when the tail cap or the line cap cut it.

        Raises:
            BackgroundError: The id is unknown.
        """
        shell = self._get(shell_id)
        watched = False
        if wait_s > 0:
            deadline = time.monotonic() + wait_s
            # Backs off to 2s: the status probe is a round trip to the launcher.
            pause = 0.1
            while shell.job.status().running and time.monotonic() < deadline:
                watched = True
                if interrupted():
                    break
                time.sleep(min(pause, max(0.0, deadline - time.monotonic())))
                pause = min(pause * 1.5, 2.0)
        view = self._view(shell, watched=watched)
        try:
            size = os.lseek(shell.log_fd, 0, os.SEEK_END)
            start = max(size - _TAIL_BYTES, 0)
            text = os.pread(shell.log_fd, size - start, start).decode(errors="replace")
            text = terminal.scrub_terminal_escapes(text)
            cut_mid_line = start > 0 and os.pread(shell.log_fd, 1, start - 1) != b"\n"
        except OSError as exc:
            return self._view(shell), f"(output unreadable: {exc})"
        lines = text.splitlines()
        if cut_mid_line:
            lines = lines[1:]  # the cap cut a line: its remainder is not a line
        notes: list[str] = [shell.output_error] if shell.output_error else []
        if start > 0:
            notes.append(
                f"earlier output cut at the {_TAIL_BYTES} byte tail cap ({size} bytes total)"
            )
        if len(lines) > tail_lines:
            notes.append(f"{len(lines) - tail_lines} earlier lines")
            lines = lines[-tail_lines:]
        if notes:
            lines = [f"... {'; '.join(notes)} ...", *lines]
        return view, "\n".join(lines)

    def stop(self, shell_id: str) -> ShellView:
        """Kill one command and sweep what it left behind.

        Args:
            shell_id: The command's id.

        Returns:
            The command's view after the stop.

        Raises:
            BackgroundError: The id is unknown.
        """
        shell = self._get(shell_id)
        return self._view(shell, watched=self._stop(shell))

    def stop_all(self) -> list[ShellView]:
        """Kill everything this run started; idempotent and safe at teardown.

        Every shell is stopped, not just the live ones: a command that exited can have left a
        detached child behind.

        Returns:
            The commands that were still running.

        Raises:
            BackgroundError: A host record could not be persisted; teardown can retry it.
        """
        stopped: list[ShellView] = []
        failures: list[str] = []
        for shell in self._shells.values():
            try:
                was_running = self._stop(shell)
                # A dead journal must not skip cleanup; the dispatcher's next record reports it.
                with contextlib.suppress(event_log.EventWriteError):
                    view = self._view(shell, watched=was_running)
                    if was_running:
                        stopped.append(view)
            except OSError as exc:
                failures.append(f"{shell.id}: {exc}")
        if failures:
            raise BackgroundError("could not persist background output: " + "; ".join(failures))
        for shell in self._shells.values():
            error = shell.job.close()
            if error:
                shell.stop_error = error
            log_fd, shell.log_fd = shell.log_fd, -1
            if log_fd >= 0:
                os.close(log_fd)
        return stopped

    def _stop(self, shell: _Shell) -> bool:
        """Kill the shell and sweep what it left behind.

        Args:
            shell: The registered command.

        Returns:
            Whether it was still running; a command that had exited keeps its own ending.
        """
        try:
            was_running = shell.job.status().running
        finally:
            # Host persistence failure must not leave the job's descendants running.
            shell.stop_error = shell.job.stop()
        if shell.log_fd >= 0:
            shell.output_error = shell.job.copy_output(shell.log_fd)
        shell.stopped = shell.stopped or was_running
        return was_running

    def _get(self, shell_id: str) -> _Shell:
        shell = self._shells.get(shell_id)
        if shell is None:
            if 0 < shells.seq_of(shell_id) <= self._earlier:
                raise BackgroundError(
                    f"{shell_id} was started by an earlier execution of this run and ended with it"
                )
            known = ", ".join(self._shells) or "none"
            raise BackgroundError(f"no background command {shell_id!r} (started this run: {known})")
        return shell

    def _view(self, shell: _Shell, *, watched: bool = False) -> ShellView:
        """Return the command's view, recording its end the first time one is seen.

        Args:
            shell: The registered command.
            watched: Whether the caller saw the command running just before this look.

        Returns:
            The view. Only a watched end has a known duration.

        Raises:
            EventWriteError: The end could not be journaled; the next look tries again.
        """
        if shell.log_fd >= 0:
            shell.output_error = shell.job.copy_output(shell.log_fd)
        status = shell.job.status()
        detail = "; ".join(
            dict.fromkeys(filter(None, (shell.stop_error, status.error, status.capture_error)))
        )
        running: bool | None = status.running
        if not running and status.returncode is None and status.error:
            running = None  # Losing the supervisor is not an observed exit.
        end: journal_tools.CommandEndState = "died" if status.returncode is None else "exited"
        if shell.stopped:
            end = "stopped"
        if shell.stop_error:
            state = "stop failed"
        elif running is None:
            state = "unknown"
        else:
            state = "running" if running else end
        if running:
            duration_s: float | None = time.monotonic() - shell.started
        else:
            if running is not None and not shell.ended:
                shell.ended = True
                # An end first seen by a later look says when agent6 looked, not when it ended.
                shell.final_duration_s = time.monotonic() - shell.started if watched else None
            duration_s = shell.final_duration_s
        if running is False and shell.end_unwritten:
            event = journal_tools.CommandEnded(
                background_id=shell.id,
                state=end,
                exit_code=status.returncode,
                duration_s=duration_s,
                detail=detail,
            )
            self._emit(event)
            shell.end_unwritten = False
            if shell.moved_by_operator:
                self._ends.append(event)
        return ShellView(
            shell.id, shell.command, state, status.returncode, detail, duration_s, running
        )
