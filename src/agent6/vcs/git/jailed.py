# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Start git in the jail of the recorded checkout it works at or under.

agent6 records a checkout whose commands could write its `.git` (`paths.git_exposure_record`).
Its own git there runs in the jail `GitPolicy.jail` opens for that checkout. Nothing falls
back to the host: a jail that cannot open fails the call with its reason.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pathlib
from collections.abc import Callable, Generator, Sequence
from typing import IO, Protocol

from agent6 import errors, kinds, paths
from agent6.sandbox import detect, jail_launcher, jail_spawn, tool_paths


class Jail(Protocol):
    """The open jail of one recorded checkout."""

    @property
    def policy(self) -> kinds.JailPolicy:
        """The jail's policy, naming no command; the checkout's side of a transfer runs under it."""
        ...

    @property
    def temp(self) -> pathlib.Path:
        """The jail's own temp folder, read-write inside it, where agent6 makes git's."""
        ...

    @property
    def config(self) -> pathlib.Path:
        """The jail's config folder, read-only inside it, where agent6 makes blame's work tree."""
        ...

    def spawn(
        self, argv: Sequence[str], *, env: dict[str, str], cwd: pathlib.Path
    ) -> jail_spawn.SpawnedProcess:
        """Start one command in the jail, its environment the jail's and then `env`."""
        ...


# Holds a recorded checkout's jail, or yields None where the level is `none`.
type Opener = Callable[[pathlib.Path], contextlib.AbstractContextManager[Jail | None]]


@dataclasses.dataclass(frozen=True, slots=True)
class Found:
    """The recorded checkout a git call works at or under, and its open jail.

    Attributes:
        checkout: The checkout, resolved.
        jail: Its jail.
    """

    checkout: pathlib.Path
    jail: Jail


@contextlib.contextmanager
def find(path: pathlib.Path, opener: Opener | None) -> Generator[Found | None]:
    """Hold the jail a git call at a path runs in, or yield None for the host.

    Args:
        path: The directory git runs in, or the repository it works on.
        opener: The process's `GitPolicy.jail`.

    Yields:
        The recorded checkout and its jail; None where no record covers the path, or where
        the jail's level is `none`.

    Raises:
        GitJailMissingError: A record covers the path, and this process gave git no opener.
        GitJailUnavailableError: The jail cannot open; the reason is the jail's.
    """
    checkout = paths.recorded_checkout(path)
    if checkout is None:
        yield None
        return
    if opener is None:
        raise errors.GitJailMissingError(
            f"a model's commands could write the .git of {checkout}, and this agent6 process"
            " set up no jail for its own git there"
        )
    with contextlib.ExitStack() as stack:
        try:
            opened = stack.enter_context(opener(checkout))
        except (jail_launcher.JailUnavailableError, detect.IsolationUnavailableError) as exc:
            raise errors.GitJailUnavailableError(_failure(checkout, exc)) from exc
        yield None if opened is None else Found(checkout, opened)


class Process:
    """A git process in its checkout's jail, shaped like the standard library's `Popen`.

    The spawn client's failures read as git's: a `GitError` naming the checkout.

    Attributes:
        args: The argv.
        stdin: git's stdin, to write.
        stdout: git's stdout, to read.
        stderr: git's stderr, to read.
    """

    def __init__(self, proc: jail_spawn.SpawnedProcess, found: Found) -> None:
        self._proc = proc
        self._found = found
        self.args = proc.args
        self.stdin: IO[bytes] = proc.stdin
        self.stdout: IO[bytes] = proc.stdout
        self.stderr: IO[bytes] = proc.stderr

    @property
    def returncode(self) -> int | None:
        """The exit code once git ended; minus the signal for a git a signal ended."""
        return self._proc.returncode

    def __enter__(self) -> Process:
        return self

    def __exit__(self, *_: object) -> None:
        with self._mapped():
            self._proc.__exit__()

    def poll(self) -> int | None:
        """Return the exit code once git ended, else None, without waiting."""
        return self._proc.poll()

    def wait(self, timeout: float | None = None) -> int:
        """Wait for git's end, as `Popen.wait` does.

        Args:
            timeout: Seconds to wait; None waits for the end.

        Returns:
            The exit code.

        Raises:
            TimeoutExpired: The timeout passed first.
            GitJailUnavailableError: The jail could not run git.
            GitError: The jail's deadline killed git.
        """
        with self._mapped():
            return self._proc.wait(timeout)

    def communicate(
        self, input: bytes | None = None, timeout: float | None = None
    ) -> tuple[bytes, bytes]:
        """Write `input`, then read stdout and stderr until git's end, as `Popen` does.

        Args:
            input: Bytes for stdin.
            timeout: Seconds to wait; None waits for the end.

        Returns:
            Everything read from stdout and stderr.

        Raises:
            TimeoutExpired: The timeout passed first.
            GitJailUnavailableError: The jail could not run git.
            GitError: The jail's deadline killed git.
        """
        with self._mapped():
            return self._proc.communicate(input, timeout)

    def terminate(self) -> None:
        """Send git SIGTERM."""
        self._proc.terminate()

    def kill(self) -> None:
        """Kill git and every process it left."""
        self._proc.kill()

    @contextlib.contextmanager
    def _mapped(self) -> Generator[None]:
        try:
            yield
        except jail_launcher.JailUnavailableError as exc:
            git, found = os.fsdecode(self.args[0]), self._found
            said = refusal(found.checkout, found.jail.policy, git, exc)
            raise errors.GitJailUnavailableError(said) from exc
        if self._proc.timed_out:
            raise errors.GitError(_failure(self._found.checkout, "the jail's deadline killed it"))


def start(
    found: Found, argv: Sequence[str], *, cwd: pathlib.Path, env: dict[str, str], stdin: bool
) -> Process:
    """Start one git process in its checkout's jail.

    Args:
        found: The checkout and its jail.
        argv: The full argv, git's path first.
        cwd: The directory git runs in, entered inside the jail.
        env: git's own variables, set over the jail's environment.
        stdin: Keep git's stdin open to write; otherwise git reads an empty pipe.

    Returns:
        The process.

    Raises:
        GitJailUnavailableError: The jail's launcher is gone.
    """
    try:
        proc = found.jail.spawn(argv, env=env, cwd=cwd)
    except jail_launcher.JailUnavailableError as exc:
        raise errors.GitJailUnavailableError(_failure(found.checkout, exc)) from exc
    if not stdin:
        proc.stdin.close()
    return Process(proc, found)


def refusal(checkout: pathlib.Path, policy: kinds.JailPolicy, git: str, reason: object) -> str:
    """Return the message of a git its checkout's jail could not run, with the remedy it has.

    Args:
        checkout: The checkout.
        policy: The jail's policy.
        git: git's path.
        reason: Why git did not run.

    Returns:
        The reason, and where the jail does not show git, git's path and the folders to grant.
    """
    said = _failure(checkout, reason)
    if not (folders := tool_paths.unshown_folders(policy, pathlib.Path(git))):
        return said
    named = " and ".join(map(str, folders))
    return f"{said}. The jail does not show {git}: add {named} to sandbox.extra_read_paths."


def _failure(checkout: pathlib.Path, reason: object) -> str:
    """Return the message of a git call its checkout's jail could not run."""
    return f"agent6's git cannot run in the jail of {checkout}: {reason}"
