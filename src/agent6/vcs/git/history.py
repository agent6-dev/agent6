# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read the repository for display: refs, the log, a commit, its files, a patch, the working tree.

The web Git tab's reads. Every rev these take comes from the operator; `--end-of-options`
keeps a flag-shaped one from reaching git as an option, and a path follows `--`.
Repository state stays unchanged; working-tree listings use a temporary index copy.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re
import time
from collections.abc import Sequence

from agent6 import errors, path_safety
from agent6.vcs import backend
from agent6.vcs.git import command as git_command
from agent6.vcs.git import read as git_read
from agent6.vcs.git import tree_read

# The revision that names the working tree as the head of a diff or compare.
WORKTREE = "WORKTREE"


def tree_has_entry(path: pathlib.Path, rev: str, name: str) -> bool:
    """Return whether the tree at the rev holds the name as an entry a diff can show.

    A file, a symlink or a submodule pointer (whose patch is the pointer move), not a
    directory.

    Args:
        path: The repository.
        rev: The commit or tree.
        name: The entry's path in the tree.

    Returns:
        True for a blob or a gitlink entry.
    """
    metadata = tree_read.tree_entry(path, rev, name)
    return " blob " in metadata or " commit " in metadata


# Every rev these take comes from the operator; `--end-of-options` keeps a flag-shaped one
# from reaching git as an option, and a path follows `--`.


@dataclasses.dataclass(frozen=True, slots=True)
class RefRow:
    """One ref of the repository.

    Attributes:
        name: The short name: `main`, `origin/main`, `v1.0`, `agent6/<id>/head`.
        full: The full ref name.
        kind: "branch", "remote", "tag" or "agent6" (a run's chain ref).
        sha: The commit the ref points at; an annotated tag's is the commit it peels to.
        head: Whether HEAD is this branch.
    """

    name: str
    full: str
    kind: str
    sha: str
    head: bool


_REF_KINDS = (
    ("refs/heads/", "branch"),
    ("refs/remotes/", "remote"),
    ("refs/tags/", "tag"),
    ("refs/agent6/", "agent6"),
)


@backend.routed
def list_refs(path: pathlib.Path) -> tuple[RefRow, ...]:
    """Return every branch, remote-tracking ref, tag and agent6 chain ref, in git's order.

    Args:
        path: The repository.

    Returns:
        The refs, each with its kind, its tip and whether HEAD is on it.

    Raises:
        GitError: The path is not a repository.
    """
    out = git_command.run(
        path,
        "for-each-ref",
        "--format=%(refname)%00%(objectname)%00%(*objectname)%00%(HEAD)",
        *(prefix.rstrip("/") for prefix, _ in _REF_KINDS),
    ).stdout
    rows: list[RefRow] = []
    for line in out.splitlines():
        fields = line.split("\x00")
        if len(fields) != 4:
            continue
        full, sha, peeled, head = fields
        for prefix, kind in _REF_KINDS:
            if full.startswith(prefix):
                name = full.removeprefix("refs/" if kind == "agent6" else prefix)
                rows.append(RefRow(name, full, kind, peeled or sha, head == "*"))
                break
    return tuple(rows)


@backend.routed
def resolve_commit(path: pathlib.Path, rev: str) -> str:
    """Return the full sha of the commit a revision names, or "" when it names none.

    `^{commit}` peels a tag and rejects a tree or blob; a flag-shaped rev resolves to "".

    Args:
        path: The repository.
        rev: A branch, tag, ref name, sha prefix or revision expression.

    Returns:
        The full sha, or "" when the revision names no commit.
    """
    res = git_command.run(
        path,
        "rev-parse",
        "--verify",
        "--quiet",
        "--end-of-options",
        f"{rev}^{{commit}}",
        check=False,
    )
    return res.stdout.strip() if res.ok else ""


@backend.routed
def ahead_behind(path: pathlib.Path, base: str, head: str) -> tuple[int, int]:
    """Count commits unique to the head and to the base.

    Args:
        path: The repository.
        base: The resolved base commit.
        head: The resolved head commit.

    Returns:
        The head's ahead and behind counts, in that order.
    """
    counts = git_command.run(
        path, "rev-list", "--left-right", "--count", "--end-of-options", f"{base}...{head}", "--"
    ).stdout
    behind, ahead = counts.split()
    return int(ahead), int(behind)


@dataclasses.dataclass(frozen=True, slots=True)
class LogCommit:
    """One commit of a log walk.

    Attributes:
        sha: The full sha.
        parents: The parent shas, first parent first.
        author: The author's name.
        date: The author date, ISO 8601.
        epoch: The author date as epoch seconds.
        subject: The first line of the message.
    """

    sha: str
    parents: tuple[str, ...]
    author: str
    date: str
    epoch: int
    subject: str


def strict_iso_date(seconds: int, tz: int) -> str:
    """Return a commit date as git's `%aI` prints it.

    A time `gmtime` cannot convert prints as the epoch in UTC, as git prints it; so does a time
    the offset moves before the epoch, where git stops.

    Args:
        seconds: The time in seconds since the epoch.
        tz: The offset as git reads it, a signed `hhmm` number: `-130` is `-01:30`.

    Returns:
        The ISO 8601 date at the offset, `Z` for a zero offset.
    """
    hours, minutes = divmod(abs(tz), 100)
    local = seconds + (hours * 60 + minutes) * 60 * (-1 if tz < 0 else 1)
    try:
        tm = time.gmtime(local) if local >= 0 else None
    except (OverflowError, OSError):
        tm = None
    if tm is None:
        return "1970-01-01T00:00:00Z"
    zone = "Z" if tz == 0 else f"{'-' if tz < 0 else '+'}{hours:02d}:{minutes:02d}"
    clock = f"{tm.tm_hour:02d}:{tm.tm_min:02d}:{tm.tm_sec:02d}"
    return f"{tm.tm_year:04d}-{tm.tm_mon:02d}-{tm.tm_mday:02d}T{clock}{zone}"


# `%ad` under `--date=unix` is the time git read: 0 for one it cannot hold, where `%at` copies
# the commit's digits, however many.
_LOG_FORMAT = "%H%x1f%P%x1f%an%x1f%aI%x1f%ad%x1f%s"


def _parse_log(stdout: str) -> tuple[LogCommit, ...]:
    """Return the commits of a `-z` log in `_LOG_FORMAT`."""
    rows: list[LogCommit] = []
    for rec in stdout.split("\x00"):
        fields = rec.split("\x1f")
        if len(fields) != 6:
            continue
        sha, parents, author, date, epoch, subject = fields
        rows.append(LogCommit(sha, tuple(parents.split()), author, date, int(epoch), subject))
    return tuple(rows)


@backend.routed
def log_commits(
    path: pathlib.Path, revs: Sequence[str], *, limit: int, skip: int = 0
) -> tuple[LogCommit, ...]:
    """Walk the given revisions, newest first in topological order.

    Args:
        path: The repository.
        revs: The starting points, ref names or commit identifiers.
        limit: The most commits returned.
        skip: Commits passed over first; the walk is stable for the same revs, so this pages.

    Returns:
        The commits; empty when a rev does not resolve or the branch is unborn.
    """
    res = git_command.run(
        path,
        "log",
        "-z",
        "--topo-order",
        f"--max-count={limit}",
        f"--skip={skip}",
        "--date=unix",
        f"--format={_LOG_FORMAT}",
        "--end-of-options",
        *revs,
        "--",
        check=False,
    )
    return _parse_log(res.stdout) if res.ok else ()


@backend.routed
def search_log(
    path: pathlib.Path, text: str, *, limit: int, regex: bool = False
) -> tuple[LogCommit, ...]:
    """Return the newest commits on any ref whose message contains the text.

    Args:
        path: The repository.
        text: Case-insensitive literal text unless `regex` is set; "" matches every commit.
        limit: The most commits returned.
        regex: Match the text as a Perl-compatible pattern, still ignoring case.

    Returns:
        The matching commits, newest first.

    Raises:
        GitError: git failed; the message is its stderr.
    """
    matching = "--perl-regexp" if regex else "--fixed-strings"
    grep = ("-i", matching, f"--grep={text}") if text else ()
    res = git_command.run(
        path,
        "log",
        "-z",
        "--all",
        f"--max-count={limit}",
        "--date=unix",
        f"--format={_LOG_FORMAT}",
        *grep,
        check=False,
    )
    if not res.ok:
        raise errors.GitError(f"git log: {res.stderr.strip() or f'exit {res.returncode}'}")
    return _parse_log(res.stdout)


@dataclasses.dataclass(frozen=True, slots=True)
class CommitInfo:
    """One commit's header and message.

    Attributes:
        sha: The full sha.
        parents: The parent shas, first parent first.
        author: The author's name.
        author_email: The author's email.
        author_date: The author date, ISO 8601.
        committer: The committer's name.
        committer_email: The committer's email.
        committer_date: The commit date, ISO 8601.
        subject: The first line of the message.
        body: The message after the subject, without the trailing newline.
    """

    sha: str
    parents: tuple[str, ...]
    author: str
    author_email: str
    author_date: str
    committer: str
    committer_email: str
    committer_date: str
    subject: str
    body: str


@backend.routed
def commit_info(path: pathlib.Path, sha: str) -> CommitInfo:
    """Return a commit's header and message.

    Args:
        path: The repository.
        sha: A commit, as `resolve_commit` returned it.

    Returns:
        The header fields and the message.

    Raises:
        GitError: The sha is not a commit.
    """
    fmt = "%H%x1f%P%x1f%an%x1f%ae%x1f%aI%x1f%cn%x1f%ce%x1f%cI%x1f%s%x1f%b"
    out = git_command.run(
        path, "log", "--max-count=1", f"--format={fmt}", "--end-of-options", sha
    ).stdout
    fields = out.split("\x1f", 9)
    if len(fields) != 10:
        raise errors.GitError(f"git log printed no commit for {sha}")
    sha, parents, an, ae, ad, cn, ce, cd, subject, body = fields
    return CommitInfo(
        sha, tuple(parents.split()), an, ae, ad, cn, ce, cd, subject, body.rstrip("\n")
    )


@dataclasses.dataclass(frozen=True, slots=True)
class ChangedFile:
    """One file that differs between two trees.

    Attributes:
        status: The letter git gives: A, M, D, R (renamed) or T (type changed).
        path: The path in the newer tree; the older tree's for a deletion.
        old_path: The older tree's path when renamed, else "".
        additions: Lines added; None for a binary file.
        deletions: Lines deleted; None for a binary file.
        binary: Whether git counts the file as binary.
    """

    status: str
    path: str
    old_path: str
    additions: int | None
    deletions: int | None
    binary: bool


# The diff command for two trees, and for the working tree against one tree.
_TREES = ("diff-tree", "-r")
_WORKTREE = ("diff",)


def _listing(
    path: pathlib.Path,
    cmd: tuple[str, ...],
    what: str,
    revs: tuple[str, ...],
    env: dict[str, str] | None,
) -> list[str]:
    """Return the NUL-separated fields of a `--name-status` or `--numstat` diff listing."""
    return git_command.nul_fields(
        path, *cmd, "-M", "-z", what, "--end-of-options", *revs, env_extra=env
    )


def _numstat(
    path: pathlib.Path, cmd: tuple[str, ...], revs: tuple[str, ...], env: dict[str, str] | None
) -> dict[str, tuple[int, int] | None]:
    """Return each changed path's line counts, None for a binary file."""
    fields = _listing(path, cmd, "--numstat", revs, env)
    counts: dict[str, tuple[int, int] | None] = {}
    i = 0
    while i < len(fields) and fields[i]:
        added, deleted, name = fields[i].split("\t", 2)
        if name:
            i += 1
        else:
            # A rename's record is `added<TAB>deleted<TAB>` and then the two paths.
            name = fields[i + 2]
            i += 3
        counts[name] = None if added == "-" else (int(added), int(deleted))
    return counts


def _changed(
    path: pathlib.Path,
    cmd: tuple[str, ...],
    revs: tuple[str, ...],
    env: dict[str, str] | None = None,
) -> tuple[ChangedFile, ...]:
    """Return the files a diff listing names, renames detected, with their counts."""
    fields = _listing(path, cmd, "--name-status", revs, env)
    counts = _numstat(path, cmd, revs, env)
    rows: list[ChangedFile] = []
    i = 0
    while i < len(fields) and fields[i]:
        status = fields[i][:1]
        if status == "R":
            old_path, name = fields[i + 1], fields[i + 2]
            i += 3
        else:
            old_path, name = "", fields[i + 1]
            i += 2
        lines = counts.get(name)
        rows.append(
            ChangedFile(
                status,
                name,
                old_path,
                None if lines is None else lines[0],
                None if lines is None else lines[1],
                binary=lines is None,
            )
        )
    return tuple(rows)


@backend.routed
def changed_files(path: pathlib.Path, base: str, head: str) -> tuple[ChangedFile, ...]:
    """Return the files that differ between two trees, renames detected.

    Args:
        path: The repository.
        base: The older commit or tree; `tree_read.empty_tree` lists a root commit's files.
        head: The newer commit or tree.

    Returns:
        One row per changed path; a rename is one row carrying `old_path`.

    Raises:
        GitError: A rev cannot be read.
    """
    return _changed(path, _TREES, (base, head))


# git calls a file binary on a NUL in its first 8000 bytes.
_BINARY_PROBE = 8000


def looks_binary(data: bytes) -> bool:
    """Return whether git would call the bytes binary: a NUL in the first 8000."""
    return b"\0" in data[:_BINARY_PROBE]


def _added_counts(path: pathlib.Path, name: str) -> tuple[int | None, bool]:
    """Return an untracked file's line count and whether git calls it binary.

    A symlink is its one-line target, as `git diff` shows it; a file that is neither a
    symlink nor a regular file gets no counts. The file is opened through a descriptor
    walk that follows no link, so a link swapped in after the listing is never read.

    Args:
        path: The repository.
        name: The file's path in it.

    Returns:
        The lines `git diff --no-index` would add, or None with True for a binary file.

    Raises:
        OSError: The file cannot be read.
        ContainmentError: A component of the path is a link.
    """
    contained = path_safety.contain(path, name)
    if contained.abs_path.is_symlink():
        return 1, False
    try:
        fd = path_safety.open_contained(contained, os.O_RDONLY)
    except path_safety.NotRegularFileError:
        return None, True
    with os.fdopen(fd, "rb") as fh:
        chunk = fh.read(_BINARY_PROBE)
        if looks_binary(chunk):
            return None, True
        lines, tail = 0, b""
        while chunk:
            lines += chunk.count(b"\n")
            tail = chunk[-1:]
            chunk = fh.read(1 << 16)
    return lines + (1 if tail and tail != b"\n" else 0), False


@backend.routed
def worktree_files(path: pathlib.Path, base: str) -> tuple[ChangedFile, ...]:
    """Return the files the working tree changes against a tree, then its untracked files.

    Tracked changes, staged or not, come from `git diff <base>` with git's letters and
    counts. Untracked files honour `.gitignore` (`ls-files --others --exclude-standard`)
    and read `A`, with their line count or `binary`.

    Args:
        path: The repository.
        base: The commit or tree to diff against; `tree_read.empty_tree` on an unborn branch.

    Returns:
        One row per changed or untracked path; a file gone before it was read is left out.

    Raises:
        GitError: The base cannot be read.
    """
    with git_command.temp_root(path, prefix="agent6-worktree-diff-") as tmp:
        index_copy = tmp / "index"
        git_command.copy_index(path, index_copy)
        rows = list(_changed(path, _WORKTREE, (base,), {"GIT_INDEX_FILE": str(index_copy)}))
    names = git_command.nul_fields(path, "ls-files", "-z", "--others", "--exclude-standard")
    for name in names:
        if not name:
            continue
        try:
            added, binary = _added_counts(path, name)
        except (OSError, path_safety.ContainmentError):
            continue
        rows.append(ChangedFile("A", name, "", added, None if binary else 0, binary))
    return tuple(rows)


@backend.routed
def worktree_entry(path: pathlib.Path, name: str, *, ignored: bool = False) -> str:
    """Return a working-tree file's Git state, or an empty string when Git lists no file.

    A directory, or a path outside the repository or through a symlink, has no entry.

    Args:
        path: The repository.
        name: The repository-relative path.
        ignored: Include files matched by any of Git's exclude sources.

    Returns:
        "tracked", "untracked", "ignored" when requested, or "".
    """
    fields = git_command.nul_fields(
        path,
        "ls-files",
        "-z",
        "-t",
        "--cached",
        "--others",
        "--exclude-standard",
        "--",
        name,
        check=False,
        env_extra=git_read.LITERAL_PATHSPECS,
    )
    for entry in fields:
        tag, _, found = entry.partition(" ")
        if found == name:
            return "untracked" if tag == "?" else "tracked"
    if ignored and name in git_command.nul_fields(
        path,
        "ls-files",
        "-z",
        "--others",
        "--ignored",
        "--exclude-standard",
        "--",
        name,
        check=False,
        env_extra=git_read.LITERAL_PATHSPECS,
    ):
        return "ignored"
    return ""


_BINARY_DIFF_RE = re.compile(r"^Binary files .* differ$", re.MULTILINE)


@backend.routed
def file_patch(
    path: pathlib.Path,
    base: str,
    head: str,
    name: str,
    old_name: str = "",
    *,
    max_bytes: int | None,
    full_context: bool = False,
) -> tuple[str, bool]:
    """Return one file's unified diff between two trees, cut at a cap.

    Args:
        path: The repository.
        base: The older commit or tree.
        head: The newer commit or tree.
        name: The file's path in the newer tree (the older one's for a deletion).
        old_name: The older tree's path when renamed, so the rename shows as one.
        max_bytes: Where the patch is cut, at the last line boundary before it; None keeps
            every byte.
        full_context: Include every unchanged line in the hunks.

    Returns:
        The patch text (a binary file's says `Binary files ... differ`) and whether it was cut.

    Raises:
        GitError: A rev cannot be read.
    """
    context = ("--unified=2147483647",) if full_context else ()
    specs = (old_name, name) if old_name else (name,)
    args = ("diff", "-M", "--no-color", *context, "--end-of-options", base, head, "--", *specs)
    return _patch(path, args, ok=(0,), max_bytes=max_bytes)


@backend.routed
def worktree_patch(
    path: pathlib.Path,
    base: str,
    name: str,
    old_name: str = "",
    *,
    untracked: bool = False,
    max_bytes: int | None,
    full_context: bool = False,
) -> tuple[str, bool]:
    """Return one working-tree file's unified diff against a tree, cut at a cap.

    Args:
        path: The repository.
        base: The commit or tree to diff against.
        name: The file's path in the working tree (the tree's for a deletion).
        old_name: The tree's path when renamed, so the rename shows as one.
        untracked: The file is not in the index: it diffs against `/dev/null`.
        max_bytes: Where the patch is cut, at the last line boundary before it; None keeps
            every byte.
        full_context: Include every unchanged line in the hunks.

    Returns:
        The patch text and whether it was cut.

    Raises:
        GitError: The base cannot be read or the file cannot be diffed.
    """
    if untracked:
        # `--no-index` exits 1 when the two sides differ, as a new file always does.
        context = ("--unified=2147483647",) if full_context else ()
        args = ("diff", "--no-color", "--no-index", *context, "--", "/dev/null", name)
        return _patch(path, args, ok=(0, 1), max_bytes=max_bytes)
    context = ("--unified=2147483647",) if full_context else ()
    specs = (old_name, name) if old_name else (name,)
    args = ("diff", "-M", "--no-color", *context, "--end-of-options", base, "--", *specs)
    return _patch(path, args, ok=(0,), max_bytes=max_bytes)


def _patch(
    path: pathlib.Path, args: tuple[str, ...], *, ok: tuple[int, ...], max_bytes: int | None
) -> tuple[str, bool]:
    """Run a diff and return its text, cut at a cap.

    Args:
        path: The repository.
        args: The diff command, `diff` first.
        ok: The exit codes that are not failures.
        max_bytes: Where the text is cut, at the last line boundary before it; None keeps
            every byte.

    Returns:
        The text and whether it was cut.

    Raises:
        GitError: git exited with another code.
    """
    argv, rc, out, err = git_command.spawn(
        path, args, git_read.LITERAL_PATHSPECS, None, stdout_limit=max_bytes
    )
    if rc not in ok:
        error = git_command.failure(
            args,
            rc,
            out.decode(errors="replace"),
            err.decode(errors="replace"),
            argv=argv,
            cwd=path,
        )
        raise error
    if max_bytes is None or len(out) <= max_bytes:
        return out.decode(errors="replace"), False
    cut = out.rfind(b"\n", 0, max_bytes) + 1
    return out[:cut].decode(errors="replace"), True


def is_binary_patch(patch: str) -> bool:
    """Return whether a `file_patch` says the file is binary."""
    return _BINARY_DIFF_RE.search(patch) is not None
