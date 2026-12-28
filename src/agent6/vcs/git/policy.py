# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Share git hardening flags and the operator's hook and driver policy."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import threading
from collections.abc import Callable, Generator, Sequence
from typing import TYPE_CHECKING, Literal

from agent6 import child_env, errors, host_path, terminal
from agent6.vcs.git import jailed

if TYPE_CHECKING:
    from agent6.vcs.git import read as git_read


def git_path() -> str | None:
    """Return the first git on PATH, or None."""
    return shutil.which("git")


def git() -> str:
    """Return the git executable's path: the program of every git command agent6 starts.

    Returns:
        The path of the first `git` on PATH.

    Raises:
        OperatorError: `git.backend` names another backend, under which agent6 starts no git.
        GitError: git is not on PATH.
    """
    backend = current_policy().backend
    if backend != "git":
        raise errors.OperatorError(f'agent6 starts no git under git.backend = "{backend}"')
    executable = git_path()
    if executable is None:
        note = f". {skipped}" if (skipped := host_path.skipped_warning()) else ""
        raise errors.GitError(f"git executable not found on PATH{note}")
    return executable


# The oldest git agent6 supports: Debian 13's, the platform floor docs/installation.md names.
GIT_FLOOR: tuple[int, int] = (2, 47)


type Process = subprocess.Popen[bytes] | jailed.Process


def start(
    argv: Sequence[str],
    cwd: pathlib.Path,
    *,
    extra: dict[str, str] | None = None,
    stdin: bool = False,
    repo: pathlib.Path | None = None,
) -> Process:
    """Start one git process on pipes: the start of every git command agent6 runs.

    It runs in the jail of a recorded checkout at or above `repo`, else on the host.

    Args:
        argv: The full argv, git's path first.
        cwd: The directory git runs in.
        extra: Environment entries this call adds to `git_environment`'s.
        stdin: Give git a pipe to read; otherwise it reads /dev/null.
        repo: The repository git works on; None means `cwd`.

    Returns:
        The process, its stdout and stderr on pipes.

    Raises:
        GitJailMissingError: A record covers the repository, and this process set up no jail.
        GitError: The jail cannot open or start git.
    """
    with jail_at(repo or cwd) as found:
        if found is not None:
            env = git_environment(extra, in_jail=True)
            return jailed.start(found, argv, cwd=cwd, env=env, stdin=stdin)
    return subprocess.Popen(
        argv,
        cwd=cwd,
        stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
        # Bytes: diff and show emit raw file bytes, and a latin-1 file is not binary to git.
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=git_environment(extra),
        # No controlling terminal: ssh cannot ask for a passphrase or a host key on the
        # operator's terminal. git also leads a process group of its own.
        start_new_session=True,
    )


def fixed_query(
    argv: Sequence[str],
    *,
    cwd: pathlib.Path | None = None,
    timeout: float | None,
    repo: pathlib.Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one fixed git query, or one fixed file command, to its end, where `start` would start it.

    Args:
        argv: The full argv: git's path first, or `/bin/sh` for `command.file_command`.
        cwd: The directory git runs in; None keeps this process's on the host, and enters
            `repo` in a jail.
        timeout: Seconds before git is killed; None waits for its end.
        repo: The repository git works on; None means `cwd`.

    Returns:
        The finished process, its output decoded as file names are.

    Raises:
        TimeoutExpired: git gave no answer in time and was killed.
        OSError: git did not start on the host.
        GitJailMissingError: A record covers the repository, and this process set up no jail.
        GitError: The jail cannot open or run git.
    """
    where = repo or cwd
    with jail_at(where) if where is not None else contextlib.nullcontext() as found:
        if found is not None:
            env = git_environment(in_jail=True)
            with jailed.start(found, argv, cwd=cwd or found.checkout, env=env, stdin=False) as proc:
                try:
                    out, err = proc.communicate(timeout=timeout)
                except BaseException:
                    proc.kill()
                    raise
            # Decoded as the host's `run` below decodes.
            text = [data.decode("utf-8", "surrogateescape") for data in (out, err)]
            return subprocess.CompletedProcess(list(argv), proc.wait(), *text)
    return subprocess.run(
        argv,
        cwd=cwd,
        capture_output=True,
        # A name that is no UTF-8 goes back onto git's argv byte for byte.
        encoding="utf-8",
        errors="surrogateescape",
        timeout=timeout,
        check=False,
        env=git_environment(),
        start_new_session=True,
    )


def jail_at(repo: pathlib.Path) -> contextlib.AbstractContextManager[jailed.Found | None]:
    """Hold the jail agent6's git runs in at or under a repository.

    Args:
        repo: The repository, or a directory in it.

    Returns:
        A block that yields the recorded checkout and its jail, or None for the host.

    Raises:
        GitJailMissingError: A record covers the repository, and this process set up no jail.
        GitError: The jail cannot open.
    """
    return jailed.find(repo, current_policy().jail)


@functools.cache
def installed_version() -> tuple[int, ...] | None:
    """Return the version of the git on PATH, read once per process.

    Returns:
        The version's numbers, or None when `git --version` cannot run or names none.
    """
    try:
        # No repository: it starts on the host, wherever this process runs.
        proc = fixed_query([git(), "--version"], timeout=10)
    except (errors.GitError, OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", proc.stdout)
    if match is None:
        return None
    return tuple(int(part) for part in match.groups() if part is not None)


def unsupported_note() -> str:
    """Return the line naming an installed git older than `GIT_FLOOR`.

    Returns:
        The line, or "" when git is new enough or its version cannot be read.
    """
    version = installed_version()
    if version is None or version[:2] >= GIT_FLOOR:
        return ""
    found = ".".join(map(str, version))
    floor = ".".join(map(str, GIT_FLOOR))
    return f"unsupported git version {found}: agent6 needs git {floor} or newer"


# A nested repository (a submodule, a repository a command made in the workspace) has a config,
# attributes and hooks of its own, all workspace content, and git runs its commands inside one
# under them. These keep git out: no diff renders inside one, no status summarizes one, no
# checkout recurses, and a directory laid out as a git dir is a repository only as a `.git`.
_NESTED_REPOSITORY_HARDENING: tuple[str, ...] = (
    "-c",
    "diff.submodule=short",
    "-c",
    "safe.bareRepository=explicit",
    "-c",
    "status.submoduleSummary=false",
    "-c",
    "submodule.recurse=false",
)

# git prefers these keys to `user.name` and `user.email`, the identity a run's start checks and
# the gitoxide backend commits as. A blank one falls back to them.
_USER_IDENTITY: tuple[str, ...] = (
    "-c",
    "author.name=",
    "-c",
    "author.email=",
    "-c",
    "committer.name=",
    "-c",
    "committer.email=",
)

# Repo-config keys that run a repo-controlled command on the host, overridden with `-c` (highest
# precedence): fsmonitor on every index refresh, diff.external on every diff, a gpg program on
# a commit (commit.gpgsign) and on a log, show or stash list (log.showSignature),
# gc.recentObjectsHook after a commit or a fetch (maintenance.auto), and a credential helper
# on a fetch's bundle download (fetch.bundleURI). None costs correctness: agent6 signs and
# verifies nothing, and the operator's own git still runs maintenance.
# Content drivers (filter.*, merge.*.driver) have no blanket switch; `hardening` blanks each
# by name. The prefix keys pin the `a/` and `b/` headers every cited path reads.
_GIT_HARDENING: tuple[str, ...] = (
    "-c",
    "core.fsmonitor=false",
    "-c",
    "diff.external=",
    "-c",
    "commit.gpgsign=false",
    "-c",
    "log.showSignature=false",
    "-c",
    "maintenance.auto=false",
    "-c",
    "fetch.bundleURI=",
    "-c",
    "diff.noprefix=false",
    "-c",
    "diff.mnemonicPrefix=false",
    "-c",
    "diff.srcPrefix=a/",
    "-c",
    "diff.dstPrefix=b/",
    *_NESTED_REPOSITORY_HARDENING,
    *_USER_IDENTITY,
)


@dataclasses.dataclass(frozen=True, slots=True)
class GitPolicy:
    """How agent6's own git operations run: the backend, and the repo-controlled host code.

    By default they run git and neither hooks nor drivers.

    Attributes:
        honor_repo_hooks: `git.run_repo_hooks`: fire the repository's `.git/hooks/*`. A hook is
            repo-controlled host code, so honoring one on agent6's own commit is an RCE vector.
        honor_repo_drivers: `git.run_repo_drivers`: honor the content drivers in the
            repository's `.git/config`: what Git LFS installed in the repository needs, and an
            RCE vector for a poisoned clone.
        backend: `git.backend`: the program agent6's own git operations run.
        jail: Opens the jail of a checkout whose `.git` access record exists, for git at or
            under it. None, for a process that loaded no config, refuses git there.
        ref_identity: The run's commit overrides for clone, checkout and ref creation.
        check_checkout: Recheck held directories before each routed operation during prune.
    """

    honor_repo_hooks: bool = False
    honor_repo_drivers: bool = False
    backend: Literal["git", "gitoxide"] = "git"
    jail: jailed.Opener | None = None
    ref_identity: git_read.CommitIdentity | None = None
    check_checkout: Callable[[], None] | None = None


# The process's policy, set once at startup from `[git]`. Mutated, never rebound.
_process: dict[str, GitPolicy] = {"policy": GitPolicy()}
# The policy a command that sets none reads from its config, built on the first read.
_deferred: dict[str, Callable[[], GitPolicy]] = {}
# Orders a deferred build against `set_policy`, so a run's policy is never overwritten.
_lock = threading.Lock()
# One request of a long-lived process (the web server) under the config that request loaded.
_request: contextvars.ContextVar[GitPolicy | None] = contextvars.ContextVar(
    "agent6_git_policy", default=None
)


# The one sink of the process for the errors of a git command that exits 0.
_ERRORS_SINK: list[Callable[[str, tuple[str, ...]], None] | None] = [None]


def report_errors(sink: Callable[[str, tuple[str, ...]], None]) -> Callable[[], None]:
    """Send the errors of each git command that exits 0 to a sink, and return the restore.

    A command with one set of errors reaches the sink once for this installation.

    Args:
        sink: Takes the command, such as `git add`, and its distinct error lines.

    Returns:
        Puts the previous sink back.
    """
    previous = _ERRORS_SINK[0]
    reported: set[tuple[str, tuple[str, ...]]] = set()

    def once(command: str, found: tuple[str, ...]) -> None:
        if (command, found) not in reported:
            reported.add((command, found))
            sink(command, found)

    def restore() -> None:
        _ERRORS_SINK[0] = previous

    _ERRORS_SINK[0] = once
    return restore


def note_errors(args: tuple[str, ...], stderr: bytes) -> None:
    """Hand the sink the `error: ` lines that a git command printed before it exited 0.

    Args:
        args: The git subcommand and its arguments.
        stderr: What the command wrote to its standard error.
    """
    sink = _ERRORS_SINK[0]
    if sink is None or b"error: " not in stderr:
        return
    lines = stderr.decode(errors="replace").splitlines()
    # Each distinct line once, in git's order, its control characters escaped.
    found = dict.fromkeys(
        "".join(c if c.isprintable() else f"\\x{ord(c):02x}" for c in line.removeprefix("error: "))
        for line in lines
        if line.startswith("error: ")
    )
    if found:
        sink(f"git {args[0]}" if args else "git", tuple(found))


def set_policy(policy: GitPolicy) -> None:
    """Set the policy every git operation of this process runs under, a deferred one dropped."""
    with _lock:
        _deferred.clear()
        _process["policy"] = policy


def defer_policy(build: Callable[[], GitPolicy]) -> None:
    """Build the process's policy on its first read, unless `set_policy` sets one first.

    A build that raises raises again at the next read: no read falls back to the default.

    Args:
        build: Returns the policy; it starts no git.
    """
    with _lock:
        _deferred["policy"] = build


def current_policy() -> GitPolicy:
    """Return the policy in force: the request's inside `use`, else the process's."""
    request = _request.get()
    if request is not None:
        return request
    if _deferred:
        with _lock:
            if build := _deferred.get("policy"):
                _process["policy"] = build()
                _deferred.clear()
    return _process["policy"]


@contextlib.contextmanager
def use(policy: GitPolicy) -> Generator[None]:
    """Run the calling context's git operations under a policy of its own.

    A thread started inside it does not inherit it and runs under the process's policy.

    Args:
        policy: The policy of the config this request loaded.

    Yields:
        Nothing; the override ends with the block.
    """
    token = _request.set(policy)
    try:
        yield
    finally:
        _request.reset(token)


# The keys agent6's git answers by name in each repository: a driver command, and the work tree.
_REPO_KEY_RE = r"^(filter\..*\.(clean|smudge|process)|merge\..*\.driver|core\.worktree)$"

# The variable a driver's override reads its empty value from; `git_environment` sets it.
BLANK_ENV = "AGENT6_GIT_BLANK"

# git's line for a required filter that failed: it quotes a clean filter's name, not a smudge's.
_FILTER_FAILED_RE = re.compile(r": (?:clean filter '(.*)'|smudge filter (.*)) failed$", re.M)


def blanked_filter_note(argv: Sequence[str], stderr: str, cwd: pathlib.Path) -> str:
    """Return the cause and the remedies when a required filter agent6 blanked failed a call.

    Args:
        argv: The call's full argv, its driver overrides among them.
        stderr: git's diagnostic.
        cwd: The repository the call ran in.

    Returns:
        The note, or "" when no filter failed or the call ran the one that did as defined.
    """
    for match in _FILTER_FAILED_RE.finditer(stderr):
        name = match[1] if match[1] is not None else match[2]
        if note := required_filter_note(argv, name, cwd):
            return note
    return ""


def required_filter_note(argv: Sequence[str], name: str, cwd: pathlib.Path) -> str:
    """Return the cause and the remedies for a required filter a call blanks.

    Args:
        argv: The call's argv, or the hardening flags, its driver overrides among them.
        name: The filter's name.
        cwd: The repository, whose config files the remedy names.

    Returns:
        The note, or "" when the call runs the filter as defined.
    """
    if f"--config-env=filter.{name}.clean={BLANK_ENV}" not in argv:
        return ""
    # The repository chose the name: one line, its escapes shown, at most a preview long.
    shown = terminal.line_preview(terminal.printable_name(name))
    places = [
        # `--local` and `--worktree` reach only a scope's own file, and a name changed for
        # display names no section: those get the file.
        f"git config --{scope} --remove-section {shlex.quote(f'filter.{name}')}"
        if shown == name and own and scope in ("local", "worktree")
        else f"the section in {terminal.line_preview(terminal.printable_name(file))}"
        for scope, file, own in _filter_files(cwd, name)
    ]
    return (
        f"filter '{shown}' is marked required, and agent6 runs no filter command a"
        " repository's own git config defines (git.run_repo_drivers = false). Trust"
        " this repository's drivers with `agent6 config set --repo"
        f" git.run_repo_drivers true`, or define filter '{shown}' in your global git"
        " config and remove it from the repository's config"
        + (f": {'; '.join(places)}" if places else ".")
    )


def _filter_files(cwd: pathlib.Path, name: str) -> list[tuple[str, str, bool]]:
    """Return each scope and file of the repository's config that defines a filter.

    The listing `hardening` reads, with each key's file; read again without includes, it
    leaves out the keys an `[include]` brings in.

    Args:
        cwd: The repository.
        name: The filter's name.

    Returns:
        The scope, the file as git names it, and whether it is the scope's own file; empty
        when git cannot list them.
    """
    listed: dict[str, set[tuple[str, str]]] = {}
    for includes in ("--includes", "--no-includes"):
        args = ("--show-scope", "--show-origin", includes, "-z", "--name-only")
        try:
            unlisted = "git could not list the repository's config"
            proc = _query(cwd, unlisted, "config", *args, "--get-regexp", _REPO_KEY_RE)
        except errors.GitError:
            # The note goes out without the files: the call's own error is the one to raise.
            return []
        fields = proc.stdout.split("\0") if proc.returncode == 0 else []
        listed[includes] = {
            (scope, origin.removeprefix("file:"))
            for scope, origin, key in zip(fields[::3], fields[1::3], fields[2::3], strict=False)
            if scope not in ("global", "system")
            and key.startswith("filter.")
            and key[len("filter.") : key.rindex(".")] == name
        }
    own = listed["--no-includes"]
    return sorted((scope, file, (scope, file) in own) for scope, file in listed["--includes"])


@dataclasses.dataclass(frozen=True, slots=True)
class Hardening:
    """What one listing of a repository's own config gives agent6's git there.

    Attributes:
        flags: The overrides every invocation carries, placed before the subcommand:
            the fixed set, the hooks path unless the policy honors repo hooks, and a blank
            override per content driver the repo defines unless the policy honors drivers.
        sets_work_tree: Whether the repo's own config sets `core.worktree`.
    """

    flags: tuple[str, ...]
    sets_work_tree: bool


def _refusal(cwd: pathlib.Path, cause: str, said: str = "") -> errors.GitError:
    """Return the error for a directory agent6 runs no git in.

    On a git older than `GIT_FLOOR`, it opens with the unsupported-version line.

    Args:
        cwd: The directory.
        cause: What agent6 could not learn there.
        said: git's or the OS's own words, kept out of the safe reason.

    Returns:
        The error.
    """
    note = unsupported_note()
    lead = f"{note}\n" if note else ""
    reason = f"{lead}agent6 runs no git in {cwd}: {cause}"
    return errors.GitError(f"{reason} ({said})" if said else reason, safe_message=reason)


def _query(cwd: pathlib.Path, cause: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Ask git one fixed question about a directory, before any other git runs there.

    Args:
        cwd: The directory.
        cause: What a refusal says git could not do.
        *args: git's arguments.

    Returns:
        The finished process.

    Raises:
        GitError: git did not start, gave no answer or was killed.
    """
    try:
        proc = fixed_query([git(), "-C", str(cwd), *args], timeout=10, repo=cwd)
    except subprocess.TimeoutExpired as exc:
        error = _refusal(cwd, cause, f"no answer within {exc.timeout:g}s")
        raise error from exc
    except OSError as exc:
        error = _refusal(cwd, cause, str(exc))
        raise error from exc
    if proc.returncode < 0:
        error = _refusal(cwd, cause, f"killed by signal {-proc.returncode}")
        raise error
    return proc


def hardening(cwd: pathlib.Path) -> Hardening:
    """List the repository's own content drivers and work-tree key, in one git call.

    An empty `filter.<n>.clean` passes content through, or fails the call when the filter
    is marked required. An empty `merge.<n>.driver` reports a conflict instead of running.
    git names the scope of each key: one in the operator's global or system config is
    trusted, and every other scope is the repo's (`.git/config`, a worktree's
    `config.worktree`, their includes). Re-read per call, so a key a jailed command writes
    mid-run is caught too.

    Args:
        cwd: The repository.

    Returns:
        The overrides, and whether the repository names its work tree.

    Raises:
        GitError: git could not list the config.
    """
    # /dev/null is not a directory, so git finds no hooks there.
    hooks = () if current_policy().honor_repo_hooks else ("-c", "core.hooksPath=/dev/null")
    fixed = (*_GIT_HARDENING, *hooks)
    unlisted = "git could not list the repository's config"
    proc = _query(
        cwd,
        unlisted,
        "config",
        "--show-scope",
        # A git op follows `[include]` to a repo-controlled file; this enumeration must too.
        "--includes",
        "-z",
        "--name-only",
        "--get-regexp",
        _REPO_KEY_RE,
    )
    # git exits 1 when no key matches.
    if proc.returncode not in (0, 1):
        refusal = _refusal(cwd, unlisted, proc.stderr.strip() or f"exit {proc.returncode}")
        # git's own answer, which a probe reads as "no repository agent6 can use".
        error = errors.UnreadableRepositoryError(str(refusal), safe_message=refusal.safe_message)
        raise error
    sets_work_tree = False
    # A filter with both clean and smudge yields two keys for one driver.
    filters: set[str] = set()
    merges: set[str] = set()
    fields = proc.stdout.split("\0")
    for scope, key in zip(fields[::2], fields[1::2], strict=False):
        if scope in ("global", "system"):
            continue
        if key.startswith("filter."):
            filters.add(key[len("filter.") : key.rindex(".")])
        elif key.startswith("merge."):
            merges.add(key[len("merge.") : key.rindex(".")])
        else:
            sets_work_tree = True
    keys: list[str] = []
    if not current_policy().honor_repo_drivers:
        keys = [
            f"filter.{name}.{command}"
            for name in sorted(filters)
            for command in ("clean", "smudge", "process")
        ]
        keys += [f"merge.{name}.driver" for name in sorted(merges)]
    # A driver's name can hold `=`: git cuts `-c` at the first one, `--config-env` at the last.
    overrides = (f"--config-env={key}={BLANK_ENV}" for key in keys)
    return Hardening((*fixed, *overrides), sets_work_tree)


# Force git's builtin renderer on every diff-family verb (diff, diff-tree, log, show, blame):
# `diff.external` and per-file `diff.<d>.textconv` run host commands the `-c` overrides do not
# cover. Placed after the subcommand.
DIFF_SAFETY_FLAGS: tuple[str, ...] = ("--no-ext-diff", "--no-textconv")

# A worktree comparison asks each nested repository whether its files changed by running
# `git status` inside it, under its own config. This compares the commit it is at and no more;
# `diff.ignoreSubmodules` says the same and loses to a `.gitmodules` entry.
_NO_NESTED_STATUS = "--ignore-submodules=dirty"

# The flags each verb carries, placed after the subcommand. `checkout` and `switch` make the
# worktree comparison for the list of local changes that `--quiet` leaves out.
VERB_FLAGS: dict[str, tuple[str, ...]] = {
    "blame": DIFF_SAFETY_FLAGS,
    "checkout": ("--quiet",),
    "diff": (*DIFF_SAFETY_FLAGS, _NO_NESTED_STATUS),
    "diff-files": (_NO_NESTED_STATUS,),
    "diff-tree": DIFF_SAFETY_FLAGS,
    "log": DIFF_SAFETY_FLAGS,
    "show": DIFF_SAFETY_FLAGS,
    "status": (_NO_NESTED_STATUS,),
    "switch": ("--quiet",),
}


def git_hardening_flags(cwd: pathlib.Path) -> tuple[str, ...]:
    """Return the overrides every agent6 git invocation carries, placed before the subcommand.

    Public so the callers that shell out to git outside this module carry the same
    hardening; diff and show callers also add `DIFF_SAFETY_FLAGS` after the subcommand.
    git refuses a driver's override outside `git_environment`, which sets `BLANK_ENV`.

    Args:
        cwd: The repository, for its content drivers.

    Returns:
        The fixed set, the hooks path unless the policy honors repo hooks, and a blank
        override per content driver the repo defines.

    Raises:
        GitError: git could not list the repository's config.
    """
    return hardening(cwd).flags


def work_tree(cwd: pathlib.Path) -> str | None:
    """Return the checkout git works on from a directory, for `GIT_WORK_TREE`.

    Unnamed, git takes the work tree from the repository's `core.worktree`, a key a jailed
    command can write where `.git` is writable. The checkout is the directory holding `cwd`
    whose `.git` is the git dir git found: the one git names, or the parent of a `.git`
    directory when the key names another.

    Args:
        cwd: The directory git runs in.

    Returns:
        The checkout, or None where git finds no work tree: outside a repository, inside a
        git dir, in a bare one.

    Raises:
        GitError: git gave no answer, a path it names holds a line break, or the
            repository is reached through a `.git` file and its `core.worktree` names a
            directory that is not its checkout.
    """
    proc = _query(
        cwd,
        "git could not name the checkout",
        *_GIT_HARDENING,
        "rev-parse",
        "--absolute-git-dir",
        "--show-toplevel",
    )
    if proc.returncode != 0:
        return None
    found = proc.stdout.splitlines()
    if len(found) != 2:
        error = _refusal(cwd, "the path of its git dir or of its checkout holds a line break")
        raise error
    git_dir, named = (pathlib.Path(line).resolve() for line in found)
    here = cwd.resolve()
    for checkout in (named, git_dir.parent):
        if here.is_relative_to(checkout) and git_dir_of(checkout) == git_dir:
            return str(checkout)
    raise errors.GitError(
        f"core.worktree names {named}, which is not the checkout of {git_dir}; agent6 runs git"
        " on the checkout that holds .git (remove the key: git config --unset core.worktree,"
        " with --worktree in a linked worktree)"
    )


def git_dir_of(checkout: pathlib.Path) -> pathlib.Path | None:
    """Return the git dir a checkout's `.git` names, or None when it names none.

    git reads the `.git` file and no config, so nothing written in a config hides the answer.

    Args:
        checkout: The directory that holds `.git`.

    Returns:
        The git dir, resolved; for a linked worktree, its own entry in the repository's.

    Raises:
        GitError: git is not on PATH, or the checkout's jail cannot run it.
    """
    pointer = checkout / ".git"
    if pointer.is_dir():
        return pointer.resolve()
    try:
        # A `.git` file, a linked worktree's or a submodule's: git reads it.
        argv = [git(), "rev-parse", "--resolve-git-dir", str(pointer)]
        proc = fixed_query(argv, cwd=pathlib.Path("/"), timeout=10, repo=checkout)
    except (OSError, subprocess.SubprocessError):
        return None
    return pathlib.Path(proc.stdout.strip()).resolve() if proc.returncode == 0 else None


def git_environment(
    extra: dict[str, str] | None = None, *, in_jail: bool = False
) -> dict[str, str]:
    """Build Git's environment without shell overrides of its repository or command policy.

    Args:
        extra: Explicit agent6 settings, including temporary index paths.
        in_jail: For git in a checkout's jail, whose policy sets the rest of the environment.

    Returns:
        The inherited environment with Git overrides and provider keys removed, the
        operator's pager set, replace refs and graft files off and `BLANK_ENV` empty.
        In a jail, only `GIT_AUTHOR_DATE` and the committer variables are inherited.
    """
    # Inherit only GIT_{ASKPASS,AUTHOR_DATE,COMMITTER_*,EDITOR,SSH,SSH_COMMAND,SSH_VARIANT,TRACE*}.
    # git prefers GIT_AUTHOR_{NAME,EMAIL} to its config: `identity_env` alone sets them.
    allowed = {"GIT_ASKPASS", "GIT_AUTHOR_DATE", "GIT_EDITOR"}
    allowed |= {"GIT_SSH", "GIT_SSH_COMMAND", "GIT_SSH_VARIANT"}
    inherited = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("GIT_")
        or name in allowed
        or name.startswith(("GIT_COMMITTER_", "GIT_TRACE"))
    }
    if in_jail:
        kept = ("GIT_AUTHOR_DATE", "GIT_COMMITTER_")
        inherited = {name: value for name, value in inherited.items() if name.startswith(kept)}
    # The operator's pager, never the repository's: GIT_PAGER outranks `core.pager` and
    # `pager.<cmd>`, which a jailed command can write into .git/config under `partial`.
    pager = os.environ.get("GIT_PAGER") or os.environ.get("PAGER") or "less"
    # Disable terminal credential prompts; stable Git prose keeps the stash rescue parseable.
    # No lazy fetch: a promisor remote in .git/config would fetch a missing object through
    # the repository's own transport keys (`core.sshCommand`, a credential helper).
    # The stored commit: a jailed command can write `refs/replace/` and `info/grafts` too.
    # No file exists under /dev/null; for a graft file git can open, it prints a hint on stderr.
    env = child_env.without_provider_keys(
        {
            **inherited,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_GRAFT_FILE": "/dev/null/grafts",
            "GIT_PAGER": pager,
            "LC_ALL": "C",
            **(extra or {}),
        }
    )
    # Set last: no inherited variable and no dropped name changes what a driver's override reads.
    env[BLANK_ENV] = ""
    return env


def ref_env() -> dict[str, str] | None:
    """Return the run identity for Git operations that write reflogs."""
    return identity_env(current_policy().ref_identity)


def identity_env(identity: git_read.CommitIdentity | None) -> dict[str, str] | None:
    """Return the author and committer env for a commit, or None for the repo's own identity.

    Per field, the override, else `GIT_COMMITTER_*`, names both: git reads the author from
    `GIT_AUTHOR_*` and its config alone.

    Args:
        identity: The run's commit overrides; None has none.

    Returns:
        The variables of each field found; None when git's config names both fields.
    """
    env: dict[str, str] = {}
    for field, override in (
        ("NAME", identity.name if identity else None),
        ("EMAIL", identity.email if identity else None),
    ):
        if value := override or os.environ.get(f"GIT_COMMITTER_{field}", "").strip():
            env[f"GIT_AUTHOR_{field}"] = env[f"GIT_COMMITTER_{field}"] = value
    return env or None
