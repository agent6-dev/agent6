# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Run hardened git commands with shared policy, timeouts and output decoding."""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pathlib
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Generator, Sequence

from agent6 import errors, kinds, paths
from agent6.vcs.git import jailed
from agent6.vcs.git import policy as git_policy

# Local ops finish in well under a second; this fires only on a stuck filesystem or a held lock.
GIT_TIMEOUT_S = 120.0
# A clone by transfer, or a fetch that names its sender's policy: a large repository takes longer.
GIT_TRANSFER_TIMEOUT_S = 1800.0
# How long a timed-out git gets to unlink its lockfiles on SIGTERM before SIGKILL.
GIT_TERM_GRACE_S = 5.0
# The most one read takes from a pipe.
_CHUNK = 65536


def invocation(
    cwd: pathlib.Path,
    args: tuple[str, ...],
    env_extra: dict[str, str] | None = None,
    repo: pathlib.Path | None = None,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Build the argv and the environment entries of one git call.

    Args:
        cwd: The directory git runs in: the repository, unless `repo` names it.
        args: The git subcommand and its arguments.
        env_extra: Environment entries added for this call.
        repo: The repository to harden when git runs elsewhere.

    Returns:
        The hardened argv, and the entries `git_policy.start` adds to git's environment.

    Raises:
        GitError: The repository could not be hardened.
    """
    extra = dict(env_extra or {})
    listed = git_policy.hardening(repo or cwd)
    # `init` and `clone` make a repository: they have no checkout to name, and `init` refuses one.
    names_own = {"GIT_DIR", "GIT_WORK_TREE"} & extra.keys() or args[:1] in (("init",), ("clone",))
    # Only `core.worktree` moves git off its checkout; a `repo` named apart was listed in its place.
    if not names_own and (listed.sets_work_tree or repo is not None):
        checkout = git_policy.work_tree(cwd)
        if checkout is not None:
            extra["GIT_WORK_TREE"] = checkout
    hardening = listed.flags
    # Split temporary indexes otherwise write sharedindex files into the real git directory.
    if env_extra and "GIT_INDEX_FILE" in env_extra:
        hardening += ("-c", "core.splitIndex=false")
    # Each verb carries its own flags: git 2.53 dies rc=128 on the empty `diff.external`
    # override, so a verb that renders a diff forces the builtin renderer by flag.
    argv = list(args)
    if argv:
        argv[1:1] = git_policy.VERB_FLAGS.get(argv[0], ())
    # Drivers are blanked on every op: a list of driver-running verbs would enumerate badness.
    return (git_policy.git(), *hardening, *argv), extra


def spawn(
    cwd: pathlib.Path,
    args: tuple[str, ...],
    env_extra: dict[str, str] | None,
    stdin_text: str | None,
    repo: pathlib.Path | None = None,
    *,
    own_group: bool = False,
    timeout: float | None = None,
    stdout_limit: int | None = None,
) -> tuple[tuple[str, ...], int, bytes, bytes]:
    """Run one hardened git command.

    Args:
        cwd: The directory git runs in.
        args: The git subcommand and its arguments.
        env_extra: Environment entries added for this call.
        stdin_text: Text fed to git's stdin.
        repo: The repository to harden when git runs elsewhere.
        own_group: Signal git and its helpers together on timeout.
        timeout: Seconds before git is stopped; None means `GIT_TIMEOUT_S`.
        stdout_limit: End git once its stdout passes this many bytes, and keep the last `_CHUNK`
            bytes of its stderr; None reads both to their end. A call with a limit takes no
            `stdin_text`.

    Returns:
        The full argv, exit code, stdout and stderr. A stdout past the limit has one byte more
        than it, and the exit code is then 0: agent6 ended git.

    Raises:
        GitTimeoutError: The command got no answer within its timeout.
        GitError: The repository could not be hardened.
    """
    limit = GIT_TIMEOUT_S if timeout is None else timeout
    full_argv, extra = invocation(cwd, args, env_extra, repo)
    index_lock = (repo or cwd) / ".git" / "index.lock"
    lock_preexisted = index_lock.exists()
    proc = git_policy.start(full_argv, cwd, extra=extra, stdin=stdin_text is not None, repo=repo)

    def end() -> None:
        if stdout_limit is not None:
            # What git writes from here on meets a closed pipe: the wait for its end reads nothing.
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    pipe.close()
        # git's TERM handler unlinks its own lockfiles, so a lock left afterwards is another git's.
        killed = _end(proc, own_group=own_group)
        # SIGKILL skips git's cleanup: clear the lock only when it appeared under this child.
        if killed and "GIT_INDEX_FILE" not in extra and not lock_preexisted:
            with contextlib.suppress(OSError, errors.GitError):
                file_command(
                    repo or cwd, 'rm -f -- "$1"', str(index_lock), timeout=GIT_TERM_GRACE_S
                )

    try:
        if stdout_limit is not None:
            out, err = _read_to(proc, stdout_limit, timeout=limit)
            if len(out) > stdout_limit:
                end()
                return full_argv, 0, out, err
        else:
            # fsencode: a name decoded with surrogateescape goes back to git byte for byte.
            stdin_bytes = os.fsencode(stdin_text) if stdin_text is not None else None
            out, err = proc.communicate(input=stdin_bytes, timeout=limit)
    except errors.GitError:
        raise  # the jail failed or its deadline fired: no git of this call runs
    except BaseException as exc:
        # git's session is its own, so Ctrl-C reaches agent6 alone: every way out ends git.
        end()
        if isinstance(exc, subprocess.TimeoutExpired):
            reason = f"timed out after {limit:.0f}s (a stuck filesystem or a held .git/index.lock?)"
            raise errors.GitTimeoutError(f"git {' '.join(args)} {reason}", reason=reason) from exc
        raise
    returncode = proc.wait()
    if returncode == 0:
        # git exits 0 when an optional filter fails: its errors are all that says so.
        git_policy.note_errors(args, err)
    return full_argv, returncode, out, err


def _read_to(proc: git_policy.Process, limit: int, *, timeout: float) -> tuple[bytes, bytes]:
    """Read git's output to its end, or until stdout passes a limit, under one deadline.

    Args:
        proc: The git process, which takes no input.
        limit: The bytes of stdout to read; one more tells that there are more.
        timeout: Seconds before the read is given up.

    Returns:
        Stdout, and the last `_CHUNK` bytes of stderr, whose end holds git's reason. git still
        runs when stdout is longer than the limit.

    Raises:
        subprocess.TimeoutExpired: The timeout passed first.
        GitError: The jail could not run git, or its deadline killed it.
    """
    assert proc.stdout is not None and proc.stderr is not None
    out, err = bytearray(), bytearray()
    deadline = time.monotonic() + timeout
    with selectors.DefaultSelector() as pipes:
        for pipe in (proc.stdout, proc.stderr):
            pipes.register(pipe, selectors.EVENT_READ)
        while pipes.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(proc.args, timeout)
            for key, _ in pipes.select(remaining):
                stdout = key.fileobj is proc.stdout
                room = limit + 1 - len(out) if stdout else _CHUNK
                chunk = os.read(key.fd, min(_CHUNK, room))
                if not chunk:
                    pipes.unregister(key.fileobj)
                (out if stdout else err).extend(chunk)
                del err[:-_CHUNK]
                if len(out) > limit:
                    return bytes(out), bytes(err)
    # Both pipes are at their end: this closes them and waits for git's.
    proc.communicate(timeout=max(0.0, deadline - time.monotonic()))
    return bytes(out), bytes(err)


def _end(proc: git_policy.Process, *, own_group: bool) -> bool:
    """Send git SIGTERM, then SIGKILL once `GIT_TERM_GRACE_S` passes, and wait for its end.

    Args:
        proc: The git process.
        own_group: Signal the process group a host git leads.

    Returns:
        Whether SIGKILL was sent.
    """
    _stop(proc, kill=False, own_group=own_group)
    try:
        proc.communicate(timeout=GIT_TERM_GRACE_S)
    except subprocess.TimeoutExpired:
        _stop(proc, kill=True, own_group=own_group)
        proc.communicate()
        return True
    return False


def _stop(proc: git_policy.Process, *, kill: bool, own_group: bool) -> None:
    """Send git SIGTERM, or SIGKILL; with `own_group`, to the process group a host git leads."""
    # A jailed git has no group here: the launcher ends what it left when it ends.
    if own_group and not isinstance(proc, jailed.Process):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL if kill else signal.SIGTERM)
    elif kill:
        proc.kill()
    else:
        proc.terminate()


def temp_root(
    repo: pathlib.Path, *, prefix: str
) -> contextlib.AbstractContextManager[pathlib.Path]:
    """Make a temporary folder git can write and hold its jail until cleanup.

    agent6's Python opens no file there by name.

    Args:
        repo: The repository.
        prefix: The start of the folder's name.

    Returns:
        A block that yields a folder under the jail's temp folder or agent6's private
        temp folder on the host.

    Raises:
        GitJailMissingError: A record covers the repository, and this process set up no jail.
        GitError: The jail cannot open.
        OSError: The folder cannot be made.
    """
    return _folder(repo, prefix, read_only=False)


def read_only_root(
    repo: pathlib.Path, *, prefix: str
) -> contextlib.AbstractContextManager[pathlib.Path]:
    """Make a temporary folder git only reads and hold its jail until cleanup.

    agent6's Python writes files there by name: no jail can write the folder.

    Args:
        repo: The repository.
        prefix: The start of the folder's name.

    Returns:
        A block that yields a folder under the jail's read-only config folder or agent6's
        private temp folder on the host.

    Raises:
        GitJailMissingError: A record covers the repository, and this process set up no jail.
        GitError: The jail cannot open.
        OSError: The folder cannot be made.
    """
    return _folder(repo, prefix, read_only=True)


@contextlib.contextmanager
def _folder(repo: pathlib.Path, prefix: str, *, read_only: bool) -> Generator[pathlib.Path]:
    with git_policy.jail_at(repo) as found:
        if found is None:
            root = paths.private_temp()
        else:
            root = found.jail.config if read_only else found.jail.temp
        folder = pathlib.Path(tempfile.mkdtemp(prefix=prefix, dir=root))
        try:
            yield folder
        finally:
            # `rmtree` follows no link a jailed command left; `TemporaryDirectory` before 3.15 does.
            shutil.rmtree(folder, ignore_errors=True)


def file_command(
    repo: pathlib.Path, script: str, *args: str, timeout: float = GIT_TIMEOUT_S
) -> str:
    """Run one fixed `sh` script on a repository's own files, where its git runs.

    Under a record, a jailed command can turn any name in the checkout, its `.git` or the
    jail's temp folder into a link: the script follows it inside the jail, never on the host.

    Args:
        repo: The repository.
        script: The script, which reads its operands as `$1`, `$2` and so on.
        *args: The operands.
        timeout: Seconds to wait for the script.

    Returns:
        The script's stdout.

    Raises:
        OSError: The script failed; its stderr is the reason.
        GitTimeoutError: The script exceeded its timeout.
        GitError: The jail cannot open or run it.
    """
    try:
        done = git_policy.fixed_query(
            ["/bin/sh", "-c", script, "sh", *args], repo=repo, timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        raise errors.GitTimeoutError(
            f"a file command on {repo} got no answer within {timeout:.0f}s"
        ) from exc
    if done.returncode != 0:
        raise OSError(done.stderr.strip() or f"sh exited {done.returncode}")
    return done.stdout


def copy_index(repo: pathlib.Path, copy: pathlib.Path) -> None:
    """Copy the repository's index with its times, where its git runs; with no index, nothing.

    The copy keeps the index's mtime: git re-hashes an entry recorded in the index file's own
    second, and a copy with a fresh mtime would trust it unchecked.

    Args:
        repo: The repository.
        copy: The copy's path in the folder `temp_root` made.

    Raises:
        GitError: git could not name the index, or the copy failed.
    """
    listed = run(repo, "rev-parse", "--path-format=absolute", "--git-path", "index").stdout
    index = listed.rstrip("\n")
    try:
        file_command(repo, '[ ! -f "$1" ] || exec cp -p -- "$1" "$2"', index, str(copy))
    except OSError as exc:
        raise errors.GitError(f"cannot copy the index of {repo}: {exc}") from exc


# Appends `$2` as a line of `$1` and prints `added`, unless a line of `$1` trimmed equals it.
_ADD_LINE = (
    'if [ -e "$1" ]; then'
    ' sed -e "s/^[[:space:]]*//" -e "s/[[:space:]]*$//" -- "$1" | grep -qxF -e "$2" && exit;'
    ' [ ! -s "$1" ] || [ -z "$(tail -c 1 -- "$1")" ] || printf "\\n" >> "$1" || exit;'
    ' else mkdir -p -- "${1%/*}" || exit; fi;'
    ' printf "%s\\n" "$2" >> "$1" && echo added'
)


def add_line(repo: pathlib.Path, file: pathlib.Path, line: str) -> bool:
    """Append a line to one of a repository's own files where its git runs, unless it holds it.

    A line of the file equal to it once trimmed counts as held.

    Args:
        repo: The repository.
        file: The file, absolute; a missing folder is made.
        line: The line, without its newline.

    Returns:
        Whether the line was added.

    Raises:
        OSError: The file cannot be read or written.
        GitTimeoutError: The script got no answer within `GIT_TIMEOUT_S`.
        GitError: The jail cannot open or run it.
    """
    return file_command(repo, _ADD_LINE, str(file), line).strip() == "added"


@dataclasses.dataclass(frozen=True, slots=True)
class CopiedObjects:
    """What `copy_shared_objects` copied.

    Attributes:
        files: The number of object files copied.
        size: Their total size in bytes.
    """

    files: int
    size: int


# Runs the script `$3` over each symbolic link at or under `$1`, and the script `$2` with `$1`,
# then each regular file under `$1` that has another hard link.
_FIND_SHARED = (
    'exec find "$1" -type l -exec /bin/sh -c "$3" sh {} +'
    ' -o -type f -links +1 -exec /bin/sh -c "$2" sh "$1" {} +'
)
# Fails naming each link: the copy follows none, so the files behind one go unchecked.
_NAME_LINKS = 'printf "%s is a symbolic link, which the copy does not follow\\n" "$@" >&2; exit 1'
# Copies each file into a folder `mktemp` makes in `$1`, so it removes no file it did not make,
# renames the copy over the file, and prints how many files and bytes it copied. A failed step
# removes the copy and the folder and ends the script. `git prune` removes a stale `tmp_*`
# folder there. A `mktemp` and a `wc` per file made it 3.2 times slower.
_COPY_OVER = (
    'tmp=$(mktemp -d -- "$1/tmp_agent6_XXXXXX") || exit; shift;'
    " for file do"
    ' if ! { cp -p -- "$file" "$tmp/copy" && mv -f -- "$tmp/copy" "$file"; };'
    ' then rm -f -- "$tmp/copy"; rmdir -- "$tmp"; exit 1; fi;'
    ' done; rmdir -- "$tmp" && echo "$# $(cat -- "$@" | wc -c)"'
)


def copy_shared_objects(repo: pathlib.Path, objects: pathlib.Path) -> CopiedObjects:
    """Replace each object file that has another hard link with a copy, where the repo's git runs.

    A file with several hard links is one file under each name, so a write through one name
    changes it under all of them. The copy takes the name in this repository, and every other
    name keeps the original. agent6's Python opens no file in the folder.

    Measured once at `partial`, on a `.git` of 4,862 object files (88 MB) on a shared 4-core
    machine: it adds 0.11 s to a start that finds no shared file, the opening of the checkout's
    git jail included, and 18.8 s to one that copies every file.

    Args:
        repo: The repository, whose git jail the copy runs in.
        objects: Its objects folder, absolute.

    Returns:
        How many files and bytes were copied; none where the folder is missing.

    Raises:
        OSError: A file could not be copied or moved, or a symbolic link is at or under the
            folder; the reason names the failed step or each link.
        GitTimeoutError: The copy ran past `GIT_TIMEOUT_S`.
        GitError: The jail cannot open or run the copy.
        GitJailMissingError: A record covers the repository, and this process set up no jail.
    """
    if not objects.is_dir():
        return CopiedObjects(0, 0)
    printed = file_command(repo, _FIND_SHARED, str(objects), _COPY_OVER, _NAME_LINKS)
    # `find` passes the files in batches, and each batch prints its own two counts.
    counts = [int(count) for count in printed.split()]
    return CopiedObjects(sum(counts[::2]), sum(counts[1::2]))


def failure(
    args: tuple[str, ...],
    returncode: int,
    stdout: str,
    stderr: str,
    *,
    argv: Sequence[str],
    cwd: pathlib.Path,
) -> errors.GitError:
    """Return a Git failure with its diagnostic and an output-free review reason.

    On a git older than `git_policy.GIT_FLOOR`, both open with the unsupported-version line.
    A required filter agent6 blanked ends both with its cause and the remedies.

    Args:
        args: The git subcommand and its arguments.
        returncode: The exit code.
        stdout: The command's stdout.
        stderr: The command's stderr.
        argv: The full argv the command ran with, its overrides among them.
        cwd: The repository the command ran in.

    Returns:
        The full diagnostic and a safe reason naming only the command and exit status.
    """
    # `git commit` explains most failures on stdout, not stderr.
    stderr_msg = stderr.strip()
    stdout_msg = stdout.strip()
    if stderr_msg and stdout_msg:
        detail = f"{stderr_msg} | stdout: {stdout_msg}"
    else:
        detail = stderr_msg or stdout_msg or f"exit {returncode}"
    note = git_policy.unsupported_note()
    lead = f"{note}\n" if note else ""
    cause = git_policy.blanked_filter_note(argv, stderr, cwd)
    tail = f"\n{cause}" if cause else ""
    return errors.GitError(
        f"{lead}git {' '.join(args)} failed: {detail}{tail}",
        reason=stderr_msg or f"exit {returncode}",
        safe_message=(
            f"{lead}git {args[0]} failed (exit {returncode}); its diagnostic is withheld"
            f" because it may quote hidden file content.{tail}"
        ),
    )


def run(
    cwd: pathlib.Path,
    *args: str,
    check: bool = True,
    env_extra: dict[str, str] | None = None,
    stdin_text: str | None = None,
    repo: pathlib.Path | None = None,
    own_group: bool = False,
    timeout: float | None = None,
    stdout_limit: int | None = None,
) -> kinds.CommandResult:
    """Run one hardened git command in the repository.

    Args:
        cwd: The directory git runs in: the repository, unless `repo` names it.
        *args: The git subcommand and its arguments.
        check: Raise on a non-zero exit.
        env_extra: Environment entries added for this call.
        stdin_text: Text fed to git's stdin.
        repo: The repository, when git runs elsewhere; None means `cwd`.
        own_group: Signal git and its helpers together on timeout.
        timeout: Seconds before git is stopped; None means `GIT_TIMEOUT_S`.
        stdout_limit: End git once its stdout passes this many bytes, as `spawn` does.

    Returns:
        The command's result, its output decoded lossily.

    Raises:
        GitError: The command failed with check set or timed out, or agent6 could not list
            the repository's config or name its checkout.
    """
    full_argv, returncode, out, err = spawn(
        cwd,
        args,
        env_extra,
        stdin_text,
        repo=repo,
        own_group=own_group,
        timeout=timeout,
        stdout_limit=stdout_limit,
    )
    result = kinds.CommandResult(
        argv=full_argv,
        returncode=returncode,
        stdout=out.decode(errors="replace"),
        stderr=err.decode(errors="replace"),
        duration_s=0.0,
    )
    if check and not result.ok:
        error = failure(
            args, returncode, result.stdout, result.stderr, argv=full_argv, cwd=repo or cwd
        )
        raise error
    return result


def nul_fields(
    cwd: pathlib.Path,
    *args: str,
    check: bool = True,
    env_extra: dict[str, str] | None = None,
    stdin_text: str | None = None,
) -> list[str]:
    """Run one `-z` listing and return its NUL-separated fields.

    A name that is not valid UTF-8 decodes with surrogateescape, so it reaches a later
    argv or stdin byte for byte; `terminal.printable_name` escapes it for display.

    Args:
        cwd: The repository.
        *args: The git subcommand and its arguments, `-z` among them.
        check: Raise on a non-zero exit.
        env_extra: Environment entries added for this call.
        stdin_text: Text fed to git's stdin.

    Returns:
        The fields, the empty one after a trailing NUL included.

    Raises:
        GitError: The command failed with check set or timed out, or agent6 could not list
            the repository's config or name its checkout.
    """
    full_argv, returncode, out, err = spawn(cwd, args, env_extra, stdin_text)
    if check and returncode != 0:
        error = failure(
            args,
            returncode,
            out.decode(errors="replace"),
            err.decode(errors="replace"),
            argv=full_argv,
            cwd=cwd,
        )
        raise error
    return os.fsdecode(out).split("\0")
