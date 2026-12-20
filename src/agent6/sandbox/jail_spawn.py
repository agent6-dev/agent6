# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Start commands in a jail on pipes the caller keeps: the launcher's `spawn` request."""

from __future__ import annotations

import contextlib
import dataclasses
import os
import select
import socket
import subprocess
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from typing import IO

import pydantic

from agent6 import kinds
from agent6.sandbox import jail_launcher, jail_network, jail_protocol, jail_session

# An end frame holds an exit code and a list of pids, or an error text.
_END_LIMIT = 1024 * 1024

type _Text = str | bytes | os.PathLike[str]


class _End(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", strict=True)
    returncode: int | None = None
    signal: int | None = None
    timed_out: bool = False
    survivors: list[int] = []
    error: str | None = None


def _byte_string(text: _Text) -> str:
    """Encode a name for the wire, one character per byte.

    Args:
        text: The name; a `str` goes through `os.fsencode`.

    Returns:
        The JSON string the launcher reads back as the same bytes.
    """
    return os.fsencode(text).decode("latin-1")


def _pipe(
    read_end: contextlib.ExitStack[bool | None], write_end: contextlib.ExitStack[bool | None]
) -> tuple[int, int]:
    """Make a pipe whose two ends close with the given stacks.

    Args:
        read_end: The stack that closes the read end.
        write_end: The stack that closes the write end.

    Returns:
        The read end and the write end.
    """
    read, write = os.pipe()
    read_end.callback(os.close, read)
    write_end.callback(os.close, write)
    return read, write


def _release_launcher(launcher: int, on_release: Callable[[], None] | None) -> None:
    try:
        os.close(launcher)
    finally:
        if on_release is not None:
            on_release()


class SpawnedProcess:
    """A command started through a spawn socket, shaped like the standard library's `Popen`.

    One thread drives each process. Its end frame ends a call, not the end of its pipes: a
    process that outlived the launcher's cleanup cannot hang `wait` or `communicate`.

    Attributes:
        args: The command's argv.
        stdin: The command's stdin, to write.
        stdout: The command's stdout, to read.
        stderr: The command's stderr, to read.
        returncode: The exit code once the end frame arrived; minus the signal for a
            command a signal ended, as the standard library's `Popen` reports it.
        timed_out: The policy's deadline killed the command; `returncode` is then -9.
    """

    def __init__(
        self,
        args: tuple[bytes, ...],
        pipes: tuple[IO[bytes], IO[bytes], IO[bytes]],
        channel: socket.socket,
        launcher: int,
        on_release: Callable[[], None] | None = None,
    ) -> None:
        self.args = args
        self.stdin, self.stdout, self.stderr = pipes
        self.returncode: int | None = None
        self.timed_out = False
        self._channel = channel
        self._launcher = launcher
        self._frame = bytearray()
        self._failure = ""
        self._input: memoryview | None = None
        self._communicating = False
        self._output = (bytearray(), bytearray())
        self._release = weakref.finalize(self, _release_launcher, launcher, on_release)

    def __enter__(self) -> SpawnedProcess:
        return self

    def __exit__(self, *_: object) -> None:
        """Close the three pipes, then wait for the end frame, as `Popen` does."""
        self.stdout.close()
        self.stderr.close()
        self._close_stdin()
        self.wait()

    def poll(self) -> int | None:
        """Return the exit code once the end frame arrived, else None, without waiting.

        A failed call reads as None here; the next `wait` or `communicate` raises its reason.

        Returns:
            The exit code, or None.
        """
        if self.returncode is None and not self._failure:
            with contextlib.suppress(subprocess.TimeoutExpired, jail_launcher.JailUnavailableError):
                self._step(time.monotonic(), 0.0, pipes=False)
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        """Wait for the end frame.

        Args:
            timeout: Seconds to wait; None waits for the end.

        Returns:
            The exit code.

        Raises:
            subprocess.TimeoutExpired: The timeout passed first.
            jail_launcher.JailUnavailableError: The launcher could not run the command or clean up
                after it, or ended first.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.returncode is None:
            self._step(deadline, timeout, pipes=False)
        return self.returncode

    def communicate(
        self, input: bytes | None = None, timeout: float | None = None
    ) -> tuple[bytes, bytes]:
        """Write `input`, close stdin, and read stdout and stderr until the end frame.

        A later call after a timeout goes on where the last one stopped.

        Args:
            input: Bytes for stdin, written by the first call only.
            timeout: Seconds to wait; None waits for the end.

        Returns:
            Everything read from stdout and stderr.

        Raises:
            subprocess.TimeoutExpired: The timeout passed first; it carries the output so far.
            jail_launcher.JailUnavailableError: The launcher could not run the command or clean up
                after it, or ended first.
        """
        if not self._communicating:
            self._communicating = True
            if input:
                with contextlib.suppress(BrokenPipeError):
                    self.stdin.flush()
                self._input = memoryview(input)
            else:
                self._close_stdin()
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.returncode is None:
            self._step(deadline, timeout, pipes=True)
        self._close_stdin()
        # Every writer the launcher could end is gone: what remains is already in the pipes.
        for pipe, buffer in zip((self.stdout, self.stderr), self._output, strict=True):
            while not pipe.closed and select.select([pipe], [], [], 0)[0]:
                self._read(pipe, buffer)
            pipe.close()
        return bytes(self._output[0]), bytes(self._output[1])

    def terminate(self) -> None:
        """Send the command SIGTERM; a no-op once it ended."""
        self._control(b"t")

    def kill(self) -> None:
        """Kill the command and what it left; a no-op once it ended."""
        self._control(b"c")

    def _control(self, byte: bytes) -> None:
        if self.returncode is None and not self._failure:
            with contextlib.suppress(OSError):
                self._channel.send(byte)

    def _close_stdin(self) -> None:
        self._input = None
        with contextlib.suppress(OSError):
            self.stdin.close()

    def _read(self, pipe: IO[bytes], buffer: bytearray) -> None:
        chunk = os.read(pipe.fileno(), 65536)
        if chunk:
            buffer.extend(chunk)
        else:
            pipe.close()

    def _step(self, deadline: float | None, timeout: float | None, *, pipes: bool) -> None:
        """Wait once for the end frame, the launcher's end or, with `pipes`, a pipe.

        Args:
            deadline: The `time.monotonic()` value the wait ends at; None waits without one.
            timeout: The caller's timeout, which `subprocess.TimeoutExpired` reports.
            pipes: Read stdout and stderr into the output buffers while waiting.

        Raises:
            jail_launcher.JailUnavailableError: The call failed, now or earlier.
            subprocess.TimeoutExpired: The deadline passed before the end frame.
        """
        self._check()
        readers = {
            pipe.fileno(): (pipe, buffer)
            for pipe, buffer in zip((self.stdout, self.stderr), self._output, strict=True)
            if pipes and not pipe.closed
        }
        poller = select.poll()
        for fd in (self._channel.fileno(), self._launcher, *readers):
            poller.register(fd, select.POLLIN)
        if self._input is not None:
            poller.register(self.stdin, select.POLLOUT)
        left = None if deadline is None else max(0.0, deadline - time.monotonic())
        ready = dict(poller.poll(None if left is None else left * 1000))
        for fd, (pipe, buffer) in readers.items():
            if fd in ready:
                self._read(pipe, buffer)
        if self._input is not None and self.stdin.fileno() in ready:
            self._write_input(self._input)
        if self._channel.fileno() in ready:
            self._read_end()
        elif self._launcher in ready:
            self._fail("the jail supervisor ended before the command's end")
        self._check()
        if self.returncode is None and deadline is not None and time.monotonic() >= deadline:
            out, err = self._output
            raise subprocess.TimeoutExpired(self.args, timeout or 0.0, bytes(out), bytes(err))

    def _check(self) -> None:
        """Raise the call's failure, if it has one.

        Raises:
            jail_launcher.JailUnavailableError: The call failed.
        """
        if self._failure:
            raise jail_launcher.JailUnavailableError(self._failure)

    def _write_input(self, data: memoryview) -> None:
        try:
            written = os.write(self.stdin.fileno(), data[: select.PIPE_BUF])
        except BrokenPipeError:
            written = len(data)
        self._input = data[written:] or None
        if self._input is None:
            self._close_stdin()

    def _read_end(self) -> None:
        try:
            chunk = self._channel.recv(65536)
        except ConnectionResetError:
            chunk = b""
        if not chunk:
            # A dead supervisor can close the channel too: its end is then the reason.
            if select.select([self._launcher], [], [], 0)[0]:
                self._fail("the jail supervisor ended before the command's end")
            else:
                self._fail("the jail closed the command's channel before its end")
            return
        self._frame.extend(chunk)
        if len(self._frame) > _END_LIMIT:
            self._fail(f"the command's end frame exceeds {_END_LIMIT} bytes")
            return
        if not self._frame.endswith(b"\n"):
            return
        try:
            end = _End.model_validate_json(self._frame)
        except pydantic.ValidationError as exc:
            msg = exc.errors(include_input=False, include_url=False)[0]["msg"]
            self._fail(f"the command's end frame is invalid: {msg}")
            return
        left = f"; surviving pids: {end.survivors}" if end.survivors else ""
        if end.error is not None:
            self._fail(f"jail spawn failed: {end.error}{left}")
        elif end.survivors:
            self._fail(f"command cleanup failed; surviving pids: {end.survivors}")
        elif end.returncode is None:
            self._fail("the command's end frame holds no exit code")
        else:
            self.returncode = end.returncode if end.signal is None else -end.signal
            self.timed_out = end.timed_out
            self._finish()

    def _fail(self, reason: str) -> None:
        # Closing the channel kills the command, if its worker still runs.
        self._failure = reason
        self._finish()

    def _finish(self) -> None:
        self._channel.close()
        self._release()


@dataclasses.dataclass(slots=True)
class Spawner:
    """One serving launcher that starts commands on pipes their callers keep.

    Thread-safe: each call has its own pipes and channel, and the calls share only the spawn
    socket, where each message is one datagram.

    Attributes:
        session: The serving launcher's request channel, which `close` closes.
    """

    session: jail_session.JailSession
    _socket: socket.socket
    # Reads as ready once the launcher process ends.
    _launcher: int
    _timeout_s: float
    _memory_limit_mib: int
    _lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    _closed: bool = False
    _close_error: str = ""

    @classmethod
    def open(
        cls,
        policy: kinds.JailPolicy,
        *,
        session_net: jail_network.SessionNetwork | None = None,
        controls: tuple[kinds.EffectiveControl, ...] = (),
    ) -> Spawner:
        """Start a serving launcher with a spawn socket; the policy's argv is ignored.

        Each command gets the policy's deadline and memory cap.

        Args:
            policy: The confinement every command runs under.
            session_net: The run's session network, when one exists.
            controls: The resolved local controls the session's target reports.

        Returns:
            The spawner, ready for its first command.

        Raises:
            jail_launcher.JailUnavailableError: The launcher died during setup or offers no spawn.
            jail_launcher.JailBinaryError: The launcher is missing or cannot be executed.
        """
        ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            session = jail_session.JailSession.open(
                policy, session_net=session_net, controls=controls, spawn_fd=theirs.fileno()
            )
        except BaseException:
            ours.close()
            raise
        finally:
            theirs.close()
        try:
            if not session.spawn:
                raise jail_launcher.JailUnavailableError("the jail launcher offers no spawn socket")
            launcher = session.launcher_pidfd()
        except BaseException:
            ours.close()
            session.close()
            raise
        return cls(
            session=session,
            _socket=ours,
            _launcher=launcher,
            _timeout_s=policy.timeout_s,
            _memory_limit_mib=policy.memory_limit_mib,
        )

    def spawn(
        self,
        argv: Sequence[_Text],
        *,
        env: Sequence[tuple[_Text, _Text]],
        cwd: _Text,
        on_release: Callable[[], None] | None = None,
    ) -> SpawnedProcess:
        """Start one command on three new pipes.

        Every name is sent as its bytes: a `str` goes through `os.fsencode`.

        Args:
            argv: The command.
            env: Its whole environment; the launcher adds `PATH` and `HOME` when absent.
            cwd: Its absolute working directory, entered inside the jail.
            on_release: Called once when the client reads the end frame, detects a failure
                or collects the returned process.

        Returns:
            The running command.

        Raises:
            jail_launcher.JailUnavailableError: The spawner is closed, or the launcher is gone.
        """
        args = tuple(os.fsencode(arg) for arg in argv)
        request = jail_protocol.frame(
            {
                "argv": [_byte_string(arg) for arg in args],
                "env": [[_byte_string(k), _byte_string(v)] for k, v in env],
                "cwd": _byte_string(cwd),
                "timeout_s": self._timeout_s,
                "memory_limit_mib": max(0, self._memory_limit_mib),
            }
        )
        try:
            # `kept` closes this call's ends on a failure; `sent` closes the passed ends always.
            with contextlib.ExitStack() as kept, contextlib.ExitStack() as sent:
                in_r, in_w = _pipe(sent, kept)
                out_r, out_w = _pipe(kept, sent)
                err_r, err_w = _pipe(kept, sent)
                ours, theirs = socket.socketpair()
                kept.callback(ours.close)
                sent.callback(theirs.close)
                # The lock keeps `close` from freeing the socket's number while a send uses it.
                with self._lock:
                    if self._closed:
                        raise jail_launcher.JailUnavailableError("the spawner is closed")
                    socket.send_fds(self._socket, [b"\0"], [in_r, out_w, err_w, theirs.fileno()])
                    launcher = os.dup(self._launcher)
                kept.callback(os.close, launcher)
                sent.close()
                ours.sendall(request)
                kept.pop_all()
        except OSError as exc:
            raise jail_launcher.JailUnavailableError(f"jail spawn failed: {exc}") from exc
        pipes = (os.fdopen(in_w, "wb"), os.fdopen(out_r, "rb"), os.fdopen(err_r, "rb"))
        return SpawnedProcess(args, pipes, ours, launcher, on_release)

    def close(self) -> str:
        """Stop taking commands, then close the launcher; running commands are killed.

        Returns:
            An empty string after a clean launcher exit, otherwise why cleanup is unknown.
        """
        with self._lock:
            if self._closed:
                return self._close_error
            self._closed = True
            self._socket.close()
        self._close_error = self.session.close()
        os.close(self._launcher)
        return self._close_error
