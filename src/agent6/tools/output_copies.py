# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Write copies of saved command output where the run's commands can read them."""

from __future__ import annotations

import dataclasses
import pathlib
import subprocess
import sys

from agent6 import kinds, path_safety, paths
from agent6.sandbox import jail_launcher, jail_spawn

DIR_NAME = "agent6-outputs"
# `$1` is the copy folder and `$2` the file name; the text arrives on stdin.
_WRITER = 'umask 077 && mkdir -p -- "$1" && cat > "$1/$2"'
# A command can plant a FIFO at a copy's path; the writer it blocks is killed after this.
_WRITE_TIMEOUT_S = 30.0


class CopyError(Exception):
    """A copy the writer did not write.

    Attributes:
        path: The copy's path.
        error: The writer's first stderr line, or why it did not run or end.
    """

    def __init__(self, path: str, error: str) -> None:
        super().__init__(f"{path}: {error}")
        self.path = path
        self.error = error


def folder(policy: kinds.JailPolicy, temp: str | None) -> str | None:
    """Return the folder copies go in, or None where no copy is decided.

    Args:
        policy: The run's command policy.
        temp: The run's TMPDIR; None at `full`, whose commands share the jail's private /tmp.

    Returns:
        `<TMPDIR or /tmp>/agent6-outputs`; None off Linux, where the macOS supervisor takes no
        spawn socket, or when that folder resolves inside the workspace or a hidden path.
    """
    if sys.platform != "linux":
        return None
    base = pathlib.Path("/tmp" if temp is None else temp)  # noqa: S108 - the jail's own tmpfs
    # The host cannot resolve the jail's own /tmp.
    real = base if temp is None else base.resolve()
    hidden = (p.resolve() for p in paths.hidden_paths(policy.hide_paths))
    if any(path_safety.path_within(real / DIR_NAME, p) for p in (policy.cwd, *hidden)):
        return None
    return str(base / DIR_NAME)


@dataclasses.dataclass(slots=True)
class OutputCopier:
    """Write each saved command text once into a folder the run's commands share.

    A fixed `/bin/sh` writer starts through the spawn socket of the run's own launcher, so it
    has exactly the access of the run's commands: a link a command plants gains it nothing.
    """

    spawner: jail_spawn.Spawner
    folder: str
    policy: kinds.JailPolicy
    # The names this session wrote: a command's change to a copy stands until the session ends.
    _written: set[str] = dataclasses.field(default_factory=set, init=False)

    def path(self, name: str) -> str:
        """Return the path a command reads a copy at."""
        return f"{self.folder}/{name}"

    def write(self, name: str, data: bytes) -> str:
        """Write one copy, unless this session wrote it already.

        Args:
            name: The file name, `<sha256>.txt`.
            data: The saved text's bytes.

        Returns:
            The copy's path.

        Raises:
            CopyError: The writer did not start, exited non-zero or did not end in time.
        """
        path = self.path(name)
        if name in self._written:
            return path
        argv = ("/bin/sh", "-c", _WRITER, "sh", self.folder, name)
        try:
            # Use the launcher's system PATH, never the checkout's mkdir or cat.
            with self.spawner.spawn(argv, env=(), cwd=self.policy.cwd) as proc:
                try:
                    _, err = proc.communicate(data, timeout=_WRITE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    error = f"the copy writer did not end within {_WRITE_TIMEOUT_S:g} seconds"
                    raise CopyError(path, error) from None
        except jail_launcher.JailUnavailableError as exc:
            raise CopyError(path, str(exc)) from exc
        if proc.returncode:
            first = next(iter(err.decode(errors="replace").splitlines()), "")
            raise CopyError(path, first or f"the copy writer exited with status {proc.returncode}")
        self._written.add(name)
        return path

    def close(self) -> str:
        """Close the spawner and the session it serves.

        Returns:
            An empty string after a clean launcher exit, otherwise why cleanup is unknown.
        """
        return self.spawner.close()
