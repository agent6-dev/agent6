# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.files`: blobs, blame and file listings through the helper."""

from __future__ import annotations

import datetime
import os
import pathlib
import stat

import pydantic

from agent6 import errors
from agent6.vcs.git import files as git_files
from agent6.vcs.git import history as git_history
from agent6.vcs.gitoxide import helper
from agent6.vcs.gitoxide import read as gitoxide_read

_BLOB = pydantic.TypeAdapter(helper.Blob)
_BLAME = pydantic.TypeAdapter(list[helper.BlameLine])
_TREE_FILES = pydantic.TypeAdapter(list[helper.TreeFile])
_BYTES_LIST = pydantic.TypeAdapter(list[helper.Bytes])
_INDEX = pydantic.TypeAdapter(list[helper.IndexEntry])

_GITLINK = 0o160000


def read_blob(path: pathlib.Path, sha: str, *, max_bytes: int) -> git_files.Blob:
    """Return a blob read by object ID under a byte cap."""
    blob = helper.run(path, "read_blob", _BLOB, sha=sha, max_bytes=max_bytes)
    return git_files.Blob(blob.size, blob.data)


def _date(person: helper.Person) -> str:
    """Return the author time in ISO 8601 at the author's offset, as the git twin writes it."""
    zone = datetime.timezone(datetime.timedelta(seconds=person.offset))
    try:
        return datetime.datetime.fromtimestamp(person.time, zone).isoformat()
    except (OverflowError, OSError, ValueError):
        return f"@{person.time}"


def blame_rows(
    path: pathlib.Path,
    rev: str,
    name: str,
    data: bytes,
    *,
    start_line: int,
    end_line: int,
    hide: tuple[str, ...],
) -> tuple[git_files.BlameLine, ...]:
    """Return git's attribution of a line range from one helper read.

    Args:
        path: The repository.
        rev: A resolved commit, or WORKTREE for the checked bytes over HEAD.
        name: The checked repository path.
        data: The bytes the regular-file reader returned, never reopened by blame.
        start_line: The first line to attribute, counted from one.
        end_line: The last line to attribute.
        hide: `[sandbox].hide_paths`; unused while ignore-revs inputs are refused.

    Returns:
        Attribution in displayed line order, each date at its author's offset.

    Raises:
        GitError: The repository sets `blame.ignoreRevsFile`, which this twin does not read.
    """
    del hide  # it bounds the ignore-revs files only, which this twin refuses
    if helper.run(path, "config_values", _BYTES_LIST, key=b"blame.ignoreRevsFile"):
        raise errors.GitError(
            'blame refused: under git.backend = "gitoxide" agent6 does not read'
            " blame.ignoreRevsFile yet"
        )
    working = rev == git_history.WORKTREE
    lines = helper.run(
        path,
        "blame",
        _BLAME,
        rev=b"HEAD" if working else os.fsencode(rev),
        path=os.fsencode(name),
        start=start_line,
        end=end_line,
        contents=data if working else None,
    )
    return tuple(
        git_files.BlameLine(
            line.line,
            line.sha or "",
            line.author.name.decode(errors="replace") if line.author else "not committed",
            _date(line.author) if line.sha and line.author else "",
            os.fsdecode(line.filename),
            line.original_line,
        )
        for line in lines
    )


def tree_files(path: pathlib.Path, rev: str) -> tuple[git_files.TreeFile, ...]:
    """Return every file of a commit or tree, in git's order."""
    rows: list[git_files.TreeFile] = []
    for entry in helper.run(path, "tree_files", _TREE_FILES, rev=os.fsencode(rev)):
        name = os.fsdecode(entry.path)
        if entry.kind == "submodule":
            rows.append(git_files.TreeFile(name, 0, "submodule"))
        elif entry.kind == "symlink":
            target = (entry.target or b"").decode(errors="replace")
            rows.append(git_files.TreeFile(name, entry.size, "symlink", target=target))
        else:
            rows.append(git_files.TreeFile(name, entry.size, "file"))
    return tuple(rows)


def ignored_paths(path: pathlib.Path) -> frozenset[pathlib.Path]:
    """Return the ignored files and directories, as `ls-files --ignored --directory` lists them."""
    entries = gitoxide_read.porcelain_entries(path, ignored=True)
    kept = [*gitoxide_read.tracked_files(path), *(n for code, n in entries if code == "??")]
    busy = {parent for name in kept for parent in pathlib.PurePosixPath(name).parents}
    found: set[pathlib.Path] = set()
    for code, name in entries:
        if code != "!!":
            continue
        found.add(path / name)
        for parent in pathlib.PurePosixPath(name.rstrip("/")).parents[:-1]:
            if parent in busy:
                break
            found.add(path / parent)
    return frozenset(found)


def _files_under(path: pathlib.Path, directory: str) -> list[str]:
    """Return the files and links under an ignored directory, as `ls-files --others` lists them.

    A nested repository is one entry of its own, which `ls-files` names and nothing reads.

    Args:
        path: The repository root.
        directory: The ignored directory, from the root, ending in `/`.

    Returns:
        Each file's path from the root.
    """
    found: list[str] = []
    for top, dirs, names in os.walk(path / directory):
        here = pathlib.Path(top)
        dirs[:] = [d for d in dirs if not (here / d / ".git").exists()]
        found.extend((here / n).relative_to(path).as_posix() for n in names)
    return found


def worktree_tree_files(
    path: pathlib.Path, *, ignored: bool = False
) -> tuple[git_files.TreeFile, ...]:
    """Return working-tree files, excluding Git's ignored files unless requested."""
    index = helper.run(path, "index_entries", _INDEX)
    status = gitoxide_read.porcelain_entries(path, ignored=ignored)
    changed = {name for code, name in status if code not in {"??", "!!"}}
    links = {os.fsdecode(e.path) for e in index if e.mode == _GITLINK}
    listed = [(os.fsdecode(e.path), "") for e in index]
    listed += [(name, "untracked") for code, name in status if code == "??"]
    for code, name in status:
        if code != "!!":
            continue
        names = _files_under(path, name) if name.endswith("/") else [name]
        listed += [(n, "ignored") for n in names]
    rows: list[git_files.TreeFile] = []
    seen: set[str] = set()
    for name, listed_state in listed:
        if name in seen:
            continue
        seen.add(name)
        state = listed_state or ("modified" if name in changed else "tracked")
        if name in links:
            rows.append(git_files.TreeFile(name, 0, "submodule", state))
            continue
        try:
            st = os.lstat(path / name)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode):
            rows.append(git_files.TreeFile(name, st.st_size, "file", state))
        elif stat.S_ISLNK(st.st_mode):
            try:
                target = str((path / name).readlink())
            except OSError:
                target = ""
            rows.append(git_files.TreeFile(name, st.st_size, "symlink", state, target=target))
    return tuple(sorted(rows, key=lambda f: f.path))
