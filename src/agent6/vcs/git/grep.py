"""Search one revision for fixed text or a pattern, with bounded git output."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re
import selectors
import subprocess
import time

from agent6 import errors
from agent6.vcs import backend
from agent6.vcs.git import command as git_command
from agent6.vcs.git import history as git_history
from agent6.vcs.git import policy as git_policy

MAX_HITS = 100
MAX_BYTES = 256 * 1024
TIMEOUT_S = 3
# With -z, only the end of the matching text uses a newline. Paths can contain one.
_ROW = re.compile(rb"([^\0]+)\0([0-9]+)\0([0-9]+)\0([^\n]*)\n")
# The characters an excerpt keeps before its match: a phone's dialog shows about 40 of a line.
_LEAD = 26


@dataclasses.dataclass(frozen=True, slots=True)
class Hit:
    """One matching source line.

    Attributes:
        path: The path relative to the checkout directory.
        line: The one-based source line number.
        text: The matching line without its line ending; `…` and the line from 26 characters
            before the match, when the match starts further than that into the line.
    """

    path: str
    line: int
    text: str


def excerpt(line: str, start: int) -> str:
    """Return the line, or its part from `_LEAD` characters before a match further into it.

    Args:
        line: The matching line.
        start: How many characters stand before the match.

    Returns:
        The `text` of a `Hit`.
    """
    return line if start <= _LEAD else "…" + line[start - _LEAD :]


def _collect(proc: git_policy.Process, prefix: bytes) -> tuple[list[Hit], bool]:
    """Read both pipes under one deadline.

    Args:
        proc: The running grep process.
        prefix: Git's commit prefix on each path, empty for the working tree.

    Returns:
        Complete matching lines and whether a limit or a git warning cut the search.

    Raises:
        GitError: Git exited with an error or returned an incomplete row.
        TimeoutExpired: The reader reached its deadline.
    """
    assert proc.stdout is not None and proc.stderr is not None
    hits: list[Hit] = []
    out, err = bytearray(), bytearray()
    pos = 0
    deadline = time.monotonic() + TIMEOUT_S
    with selectors.DefaultSelector() as pipes:
        for pipe in (proc.stdout, proc.stderr):
            pipes.register(pipe, selectors.EVENT_READ)
        while pipes.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(proc.args, TIMEOUT_S)
            for key, _ in pipes.select(remaining):
                buf = out if key.fileobj is proc.stdout else err
                chunk = os.read(key.fd, min(65536, MAX_BYTES + 1 - len(buf)))
                if not chunk:
                    pipes.unregister(key.fd)
                    continue
                buf.extend(chunk)
                if buf is err:
                    if len(err) > MAX_BYTES:
                        raise errors.GitError("git grep exceeded its diagnostic byte limit")
                    continue
                while row := _ROW.match(out, pos, MAX_BYTES):
                    if len(hits) == MAX_HITS:
                        return hits, True
                    path = os.fsdecode(row[1].removeprefix(prefix))
                    text = row[4].removesuffix(b"\r").decode(errors="replace")
                    before = row[4][: int(row[3]) - 1].decode(errors="replace")
                    hits.append(Hit(path, int(row[2]), excerpt(text, len(before))))
                    pos = row.end()
                if len(out) > MAX_BYTES:
                    return hits, True
    code = proc.wait(timeout=max(0, deadline - time.monotonic()))
    if code not in (0, 1):
        raise errors.GitError(f"git grep: {err.decode(errors='replace').strip() or f'exit {code}'}")
    if pos != len(out):
        raise errors.GitError("git grep returned an incomplete match")
    # A warning on a good exit names what git could not read: the hits are partial.
    return hits, bool(err)


@backend.routed
def search(
    repo: pathlib.Path, rev: str, pattern: str, *, regex: bool = False
) -> tuple[list[Hit], bool]:
    """Search nonbinary files without running a text converter.

    Args:
        repo: The checkout directory.
        rev: A verified commit SHA or WORKTREE.
        pattern: The operator's single line, matched as literal text unless `regex` is set.
        regex: Match the line as a Perl-compatible pattern.

    Returns:
        Complete hits and whether the row limit, the byte limit or a git warning cut the search.

    Raises:
        GitError: Git failed or the search timed out.
    """
    worktree = rev == git_history.WORKTREE
    args = (
        "grep",
        # Never -E: git reads \d there as the letter d.
        "-P" if regex else "-F",
        "-n",
        "-H",
        "-z",
        "-I",
        "--no-color",
        "--column",
        "--no-full-name",
        "--no-textconv",
        "--threads=1",
        *(("--untracked", "--exclude-standard") if worktree else ()),
        "-e",
        pattern,
        "--end-of-options",
        *(() if worktree else (rev,)),
        "--",
    )
    argv, extra = git_command.invocation(repo, args)
    with git_policy.start(argv, repo, extra=extra) as proc:
        try:
            return _collect(proc, b"" if worktree else f"{rev}:".encode())
        except subprocess.TimeoutExpired as exc:
            raise errors.GitError(f"git grep timed out after {TIMEOUT_S}s") from exc
        finally:
            if proc.poll() is None:
                proc.kill()
