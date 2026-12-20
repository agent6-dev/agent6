# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Run one operation through the agent6-gitoxide helper and check its reply.

Each call starts the helper bundled at `_bin/agent6-gitoxide` with no arguments, an empty
environment and `/` as its working directory, writes one JSON request to its stdin and reads
one JSON reply from its stdout. It runs on the host with agent6's rights, as agent6's git does.
Bytes git stores (paths, ref names, file content) cross as base64 both ways and reach callers
as `bytes`, so a name that is not UTF-8 goes through unchanged.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import pathlib
import signal
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import IO, Annotated, Literal

import pydantic

from agent6 import errors, json_input, terminal
from agent6.vcs import backend
from agent6.vcs.git import command as git_command

HELPER = pathlib.Path(__file__).resolve().parent / "_bin" / "agent6-gitoxide"
PROTOCOL = 1
# The git runner's limits: a request gets as long as a git command, then TERM, then KILL.
TIMEOUT_S = git_command.GIT_TIMEOUT_S
TERM_GRACE_S = git_command.GIT_TERM_GRACE_S
# Past this a reply is refused: four of the helper's largest objects (64 MiB) in base64.
REPLY_LIMIT = 256 << 20
# The start of the helper's stderr a failure quotes; the rest is read and dropped.
STDERR_KEPT = 4096
_CHUNK = 1 << 16

# The commit-graph contents a helper of this process checked against the objects, oldest first;
# past `_GRAPHS_KEPT` the oldest drops, and the next helper that reads it checks it again.
_checked_graphs: dict[str, None] = {}
_GRAPHS_KEPT = 64
_graphs_lock = threading.Lock()


class NoAnswer(errors.GitError):
    """The helper found no answer where git would exit nonzero: an unknown revision."""


class NotARepository(errors.GitError):
    """No checkout holds the directory the request names."""


def _from_base64(value: object) -> bytes:
    if not isinstance(value, str):
        raise ValueError("is not a base64 string")
    try:
        return base64.b64decode(value, validate=True)
    except binascii.Error as exc:
        raise ValueError("is not base64") from exc


Bytes = Annotated[bytes, pydantic.PlainValidator(_from_base64)]
Sha = Annotated[str, pydantic.StringConstraints(pattern=r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")]
Letter = Annotated[str, pydantic.StringConstraints(min_length=1, max_length=1)]


class Record(pydantic.BaseModel):
    """A record of the reply, every field checked by type and no other field allowed."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True, strict=True)


class ReplyError(Record):
    """The failure that ended a request."""

    kind: Literal["bad_request", "not_a_repository", "no_answer", "refused", "failed"]
    message: str
    operation: int | None


class Reply(Record):
    """The one document on the helper's stdout."""

    results: list[pydantic.JsonValue]
    checked_graphs: list[Sha] | None = None
    error: ReplyError | None = None


class Head(Record):
    """HEAD: the ref it names (None when detached) and its commit (None while unborn)."""

    referent: Bytes | None
    sha: Sha | None


class Blob(Record):
    """A blob's size, and its bytes (None when the size passes the request's `max_bytes`)."""

    size: int
    data: Bytes | None


class Ref(Record):
    """One ref: what it resolves to, its symbolic target and an annotated tag's object."""

    name: Bytes
    oid: Sha | None
    symbolic_target: Bytes | None
    peeled: Sha | None


class Person(Record):
    """A commit's author or committer, its time in seconds and its offset in seconds."""

    name: Bytes
    email: Bytes
    time: int
    offset: int

    @property
    def tz(self) -> int:
        """Return the offset as git reads it, a signed `hhmm` number: `-130` is `-01:30`."""
        hours, rest = divmod(abs(self.offset), 3600)
        return (hours * 100 + rest // 60) * (-1 if self.offset < 0 else 1)


class Commit(Record):
    """One commit of a log."""

    sha: Sha
    parents: list[Sha]
    author: Person
    committer: Person
    message: Bytes


class TreeFile(Record):
    """One file of `git ls-tree -r -l`."""

    path: Bytes
    kind: Literal["file", "symlink", "submodule"]
    size: int
    target: Bytes | None


class TreeEntry(Record):
    """One entry of a tree: its mode and object; `path` only where a listing names it."""

    path: Bytes | None = None
    mode: int
    oid: Sha


class IndexEntry(Record):
    """One entry of the index."""

    path: Bytes
    mode: int
    oid: Sha
    stage: int


class BlameLine(Record):
    """One blamed line; `sha` and `author` are None for a line the given contents add."""

    line: int
    sha: Sha | None
    original_line: int
    filename: Bytes
    author: Person | None


class Hit(Record):
    """One matching line of a search."""

    path: Bytes
    line: int
    text: Bytes


class Search(Record):
    """A search's hits, and whether a limit cut them."""

    hits: list[Hit]
    truncated: bool


class StashEntry(Record):
    """One stash entry."""

    ref: str
    sha: Sha
    subject: Bytes


class StatusRow(Record):
    """One row of `git status --porcelain=v1`: X (HEAD to index) and Y (index to tree)."""

    index: Letter
    worktree: Letter
    path: Bytes
    orig_path: Bytes | None


class ChangedFile(Record):
    """One changed file with its line counts (None for a binary file)."""

    path: Bytes
    status: Letter
    old_path: Bytes | None
    additions: int | None
    deletions: int | None


class NameStatus(Record):
    """One change of `git diff --name-status`, with a rename's similarity in percent."""

    status: Letter
    path: Bytes
    old_path: Bytes | None
    similarity: int


class ChainCommit(Record):
    """A commit a chain made, and its tree."""

    sha: Sha
    tree: Sha


class MergedTree(Record):
    """A merged tree, whether a conflict stays, the conflicted paths and git's CONFLICT lines."""

    tree: Sha
    conflicted: bool
    paths: list[Bytes]
    notes: list[Bytes]


class SubmoduleStatus(Record):
    """A submodule's status rows and its own gitlinks."""

    rows: list[StatusRow]
    gitlinks: list[Bytes]


class NamedId(Record):
    """A ref name and its object."""

    name: Bytes
    oid: Sha


class Remote(Record):
    """A remote and its URL."""

    name: Bytes
    url: Bytes


class Worktree(Record):
    """One worktree of `git worktree list`."""

    path: Bytes
    sha: Sha | None
    branch: Bytes | None
    locked: bool


# An argument: `bytes` and paths cross as base64; `str` is text (an object id, a flag).
type Argument = (
    bytes | pathlib.Path | str | int | bool | Sequence[Argument] | Mapping[str, Argument] | None
)
type _Encoded = str | int | bool | list[_Encoded] | dict[str, _Encoded] | None


def _encoded(value: Argument) -> _Encoded:
    """Return an argument as the request carries it."""
    if isinstance(value, pathlib.Path):
        value = os.fsencode(value)
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, Mapping):
        return {key: _encoded(item) for key, item in value.items()}
    return [_encoded(item) for item in value]


def _read(
    pipe: IO[bytes], into: bytearray, keep: int, over: threading.Event, stop: Callable[[], None]
) -> None:
    """Read a pipe to its end, keeping at most `keep` bytes; past that, set `over` and `stop`."""
    while chunk := pipe.read(_CHUNK):
        room = keep - len(into)
        into += chunk[: max(room, 0)]
        if len(chunk) > room and not over.is_set():
            over.set()
            stop()


def _write(pipe: IO[bytes], data: bytes) -> None:
    """Write the request and close the pipe; a helper that stopped reading ends the write."""
    try:
        pipe.write(data)
        pipe.close()
    except (BrokenPipeError, ValueError):
        pass  # the exit status and the reply report the helper's state


def _shown(text: str) -> str:
    """Return the helper's stderr or message bounded, every unprintable character escaped."""
    return terminal.escape_unprintable(text[:STDERR_KEPT].strip())


def helper_path() -> pathlib.Path | None:
    """Return this installation's helper program, or None when it has none."""
    return HELPER if HELPER.is_file() else None


def _start() -> subprocess.Popen[bytes]:
    """Start the helper.

    Returns:
        The process, its three standard streams piped.

    Raises:
        OperatorError: This installation has no helper.
        GitError: The helper would not start.
    """
    program = helper_path()
    if program is None:
        error = backend.lacks_helper("gitoxide")
        raise error
    try:
        return subprocess.Popen(
            [str(program)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={},
            cwd="/",
        )
    except OSError as exc:
        raise errors.GitError(f"agent6-gitoxide could not start: {exc}") from exc


def _stop(proc: subprocess.Popen[bytes]) -> None:
    """TERM the helper, whose handler removes its lock files, then KILL it after the grace."""
    proc.terminate()
    try:
        proc.wait(timeout=TERM_GRACE_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _exchange(request: bytes, op: str) -> tuple[int, bytes, bytes]:
    """Run the helper on one request within the runner's limit.

    Args:
        request: The request document.
        op: The operation, for messages.

    Returns:
        The exit status (negative for a signal), stdout and the kept start of stderr.

    Raises:
        GitTimeoutError: The helper did not answer within `TIMEOUT_S`; it was stopped.
        GitError: The reply passed `REPLY_LIMIT`; the helper was killed.
    """
    proc = _start()
    if proc.stdin is None or proc.stdout is None or proc.stderr is None:
        raise errors.GitError("agent6-gitoxide started without its pipes")
    out, err = bytearray(), bytearray()
    out_over, err_over = threading.Event(), threading.Event()
    threads = [
        threading.Thread(target=_write, args=(proc.stdin, request), daemon=True),
        threading.Thread(
            target=_read, args=(proc.stdout, out, REPLY_LIMIT, out_over, proc.kill), daemon=True
        ),
        threading.Thread(
            target=_read, args=(proc.stderr, err, STDERR_KEPT, err_over, _keep_reading), daemon=True
        ),
    ]
    for thread in threads:
        thread.start()
    try:
        proc.wait(timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        _stop(proc)
        for thread in threads:
            thread.join()
        raise errors.GitTimeoutError(
            f"agent6-gitoxide {op} timed out after {TIMEOUT_S:.0f}s"
            " (a stuck filesystem or a held lock?)"
        ) from exc
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    for thread in threads:
        thread.join()
    if out_over.is_set():
        raise errors.GitError(f"agent6-gitoxide {op}: the reply passed {REPLY_LIMIT} bytes")
    return proc.returncode, bytes(out), bytes(err)


def _keep_reading() -> None:
    """Drop the rest of the helper's stderr: it is read to its end so the helper never blocks."""


def _status(code: int) -> str:
    """Return how the helper ended: the signal's name or the exit status."""
    if code < 0:
        try:
            return f"ended by {signal.Signals(-code).name}"
        except ValueError:
            return f"ended by signal {-code}"
    return f"exited {code}"


def _invalid(op: str, exc: pydantic.ValidationError, where: str) -> errors.GitError:
    """Return the refusal of a reply that fails a check, naming the field."""
    first = exc.errors(include_url=False, include_input=False)[0]
    field = ".".join(str(part) for part in (where, *first["loc"]))
    return errors.GitError(f"agent6-gitoxide {op}: the reply's {field} {first['msg']}")


def _failure(op: str, failed: ReplyError) -> errors.GitError:
    """Return the GitError a reply's failure raises, as git's runner raises it for git."""
    said = _shown(failed.message)
    message = f"agent6-gitoxide {op} failed: {said}"
    withheld = (
        f"agent6-gitoxide {op} failed ({failed.kind}); its diagnostic is withheld because it"
        " may quote hidden file content."
    )
    if failed.kind == "no_answer":
        return NoAnswer(message, safe_message=withheld)
    if failed.kind == "not_a_repository":
        return NotARepository(message, safe_message=withheld)
    if failed.kind == "refused":
        return errors.UnreadableRepositoryError(message, safe_message=withheld)
    return errors.GitError(message, safe_message=withheld)


def run[T](
    repository: pathlib.Path | None,
    op: str,
    result: pydantic.TypeAdapter[T],
    /,
    *,
    identity: tuple[bytes | None, bytes | None] = (None, None),
    **arguments: Argument,
) -> T:
    """Run one operation of the helper and return its checked result.

    Args:
        repository: A directory of the checkout the operation reads; None for one that
            reads none (`init_repo`, `clone_repo`, the name checks).
        op: The operation's name, as the helper's protocol spells it.
        result: The shape the result must have.
        identity: The `user.name` and `user.email` its commits fall back to.
        **arguments: The operation's arguments: `bytes` and paths cross as base64.

    Returns:
        The result, checked against `result`.

    Raises:
        OperatorError: This installation has no helper.
        GitTimeoutError: The helper did not answer within `TIMEOUT_S`.
        NoAnswer: No answer where git would exit nonzero.
        NotARepository: No checkout holds `repository`.
        UnreadableRepositoryError: The helper refused the repository's content.
        GitError: The helper failed, ended without a reply, or its reply fails a check.
    """
    with _graphs_lock:
        known = sorted(_checked_graphs)
    request = {
        "protocol": PROTOCOL,
        "repository": None if repository is None else _encoded(repository.absolute()),
        "identity": {"name": _encoded(identity[0]), "email": _encoded(identity[1])},
        "excludes": None,
        "checked_graphs": known,
        "operations": [{**{key: _encoded(value) for key, value in arguments.items()}, "op": op}],
    }
    code, out, err = _exchange(json.dumps(request).encode("ascii"), op)
    if code != 0:
        said = f": {_shown(err.decode(errors='replace'))}" if err.strip() else ""
        raise errors.GitError(
            f"agent6-gitoxide {op} {_status(code)}{said}",
            safe_message=f"agent6-gitoxide {op} {_status(code)}; its diagnostic is withheld"
            " because it may quote hidden file content.",
        )
    try:
        reply = Reply.model_validate(json_input.loads(out))
    except json.JSONDecodeError as exc:
        raise errors.GitError(f"agent6-gitoxide {op}: the reply is not JSON ({exc.msg})") from exc
    except pydantic.ValidationError as exc:
        error = _invalid(op, exc, "reply")
        raise error from exc
    if reply.error is not None:
        if reply.results or reply.error.operation not in (None, 0):
            raise errors.GitError(
                f"agent6-gitoxide {op}: the reply's error names another operation"
            )
        error = _failure(op, reply.error)
        raise error
    if reply.checked_graphs is None or len(reply.results) != 1:
        raise errors.GitError(f"agent6-gitoxide {op}: the reply holds no result and no error")
    with _graphs_lock:
        for graph in reply.checked_graphs:
            _checked_graphs.pop(graph, None)
            _checked_graphs[graph] = None
        for graph in list(_checked_graphs)[:-_GRAPHS_KEPT]:
            del _checked_graphs[graph]
    try:
        return result.validate_python(reply.results[0], strict=True)
    except pydantic.ValidationError as exc:
        error = _invalid(op, exc, "result")
        raise error from exc
