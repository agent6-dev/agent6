"""Read file trees, regular file bytes and blame without following working-tree symlinks."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import os
import pathlib
import stat
import tempfile

from agent6 import errors, path_safety
from agent6.vcs import backend
from agent6.vcs.git import command as git_command
from agent6.vcs.git import history as git_history
from agent6.vcs.git import read as git_read

C_ESCAPES = {"a": 7, "b": 8, "f": 12, "n": 10, "r": 13, "t": 9, "v": 11, '"': 34, "\\": 92}


def unquote_git_path(p: str) -> str:
    """Return a path as git prints it with its C-string quoting decoded.

    Git quotes a path holding a byte outside printable ASCII (`core.quotePath`), a quote or a
    backslash, each such byte as three octal digits. A non-UTF-8 byte decodes as the listings
    do (`os.fsdecode`), so the name matches theirs.

    Args:
        p: The path text, quoted or bare.

    Returns:
        The decoded path, or the text unchanged when it is not quoted.
    """
    if len(p) < 2 or not (p.startswith('"') and p.endswith('"')):
        return p
    body, out, i = p[1:-1], bytearray(), 0
    while i < len(body):
        char = body[i]
        i += 1
        if char != "\\" or i >= len(body):
            # surrogatepass: a lone surrogate in a reviewer's reply is a name that grounds nothing.
            out += char.encode("utf-8", "surrogatepass")
            continue
        char = body[i]
        if char in "01234567":
            digits = body[i : i + 3]
            while digits and not all(d in "01234567" for d in digits):
                digits = digits[:-1]
            out.append(int(digits, 8) & 0xFF)
            i += len(digits)
        else:
            out.append(C_ESCAPES.get(char, ord(char)))
            i += 1
    return os.fsdecode(bytes(out))


@dataclasses.dataclass(frozen=True, slots=True)
class Blob:
    """A file's bytes, or only its size when it is over the reader's cap.

    Attributes:
        size: The file's size in bytes.
        data: The bytes; None when the size is over the cap.
    """

    size: int
    data: bytes | None


def blob_at(path: pathlib.Path, rev: str, name: str, *, max_bytes: int) -> Blob | None:
    """Return a regular file's bytes at a commit or tree.

    Args:
        path: The repository.
        rev: The commit or tree.
        name: The file's path in the tree.
        max_bytes: The most bytes read; a larger file comes back as its size only.

    Returns:
        The blob, or None when the tree holds no regular file there (a symlink or a
        directory is none).

    Raises:
        GitError: The rev cannot be read.
    """
    metadata = git_read.tree_entry(path, rev, name)
    if not metadata.startswith(("100644 blob ", "100755 blob ")):
        return None
    return read_blob(path, metadata.split()[2], max_bytes=max_bytes)


@backend.routed
def read_blob(path: pathlib.Path, sha: str, *, max_bytes: int) -> Blob:
    """Read a blob by object ID under a byte cap.

    Args:
        path: The repository.
        sha: The blob's object ID.
        max_bytes: The most bytes read; a larger blob comes back as its size only.

    Returns:
        The blob's size and, when within the cap, its bytes.

    Raises:
        GitError: The blob cannot be read.
    """
    size = int(git_command.run(path, "cat-file", "-s", sha).stdout)
    if size > max_bytes:
        return Blob(size, None)
    args = ("cat-file", "blob", sha)
    argv, rc, out, err = git_command.spawn(path, args, None, None)
    if rc != 0:
        error = git_command.failure(
            args,
            rc,
            out.decode(errors="replace"),
            err.decode(errors="replace"),
            argv=argv,
            cwd=path,
        )
        raise error
    return Blob(size, out)


def worktree_blob(
    path: pathlib.Path, name: str, *, max_bytes: int, ignored: bool = False
) -> Blob | None:
    """Return a working-tree file's bytes, read from disk.

    Only a path `worktree_entry` names is opened; no ancestor or leaf symlink is followed,
    and nonblocking opens plus fstat keep special files from blocking or being read.

    Args:
        path: The repository.
        name: The repository-relative path.
        max_bytes: The most bytes read; a larger file comes back as its size only.
        ignored: Permit a file Git reports ignored.

    Returns:
        The blob, or None when git lists no file there or it is not a regular file.
    """
    try:
        root = path.resolve(strict=True)
        full = root / name
        parts = pathlib.PurePosixPath(name).parts
        if (
            not parts
            or ".." in parts
            or pathlib.PurePosixPath(name).is_absolute()
            or not full.resolve(strict=True).is_relative_to(root)
            or not git_history.worktree_entry(path, name, ignored=ignored)
        ):
            return None
        with os.fdopen(_open_regular(root, parts), "rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            if size > max_bytes:
                return Blob(size, None)
            data = fh.read(max_bytes + 1)
    except (OSError, RuntimeError):
        return None
    return Blob(len(data), None if len(data) > max_bytes else data)


def _open_regular(root: pathlib.Path, parts: tuple[str, ...]) -> int:
    """Open a regular file under the root through descriptor-relative opens that follow no link.

    Args:
        root: The resolved repository root.
        parts: The file's path components under the root.

    Returns:
        The descriptor, fstat-checked as a regular file after the open.

    Raises:
        FileNotFoundError: A component is missing or a link, or the leaf is not a regular file.
        OSError: The open itself fails.
    """
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    # Descriptor-relative opens keep an ancestor swap from escaping the checked root.
    with contextlib.ExitStack() as stack:
        parent = os.open(root, flags | os.O_DIRECTORY)
        stack.callback(os.close, parent)
        for part in parts[:-1]:
            parent = os.open(part, flags | os.O_DIRECTORY, dir_fd=parent)
            stack.callback(os.close, parent)
        if not stat.S_ISREG(os.stat(parts[-1], dir_fd=parent, follow_symlinks=False).st_mode):
            raise FileNotFoundError("/".join(parts))
        fd = os.open(parts[-1], flags, dir_fd=parent)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise FileNotFoundError("/".join(parts))
        return fd


@dataclasses.dataclass(frozen=True, slots=True)
class BlameLine:
    """One line's last commit; an empty sha marks uncommitted content.

    Attributes:
        line: The one-based displayed line number.
        sha: The attribution commit, empty for uncommitted lines.
        author: The attribution author, or not committed for uncommitted lines.
        date: The author date in ISO 8601 at the author's offset, empty for uncommitted lines.
        filename: The file's historical path in the attribution commit.
        original_line: The one-based historical line number.
    """

    line: int
    sha: str
    author: str
    date: str
    filename: str
    original_line: int


# An ignore-revs file lists shas, one per line; a larger one is not that.
_IGNORE_REVS_MAX_BYTES = 1 << 20


def _ignore_revs_copies(path: pathlib.Path, into: pathlib.Path, hide: tuple[str, ...]) -> str:
    """Copy each `blame.ignoreRevsFile` into blame's work tree, or return why blame must not run.

    Git opens each configured file by its path when blame starts, after any check made here,
    so a jailed command could swap the real file for a link in between: blame runs with a
    private work tree holding copies read through descriptors that follow no link, and an
    absolute or outside path is refused.

    Args:
        path: The repository.
        into: The private work tree blame runs in.
        hide: `[sandbox].hide_paths`, refused before opening a configured file.

    Returns:
        The refusal naming the setting and failed constraint, or "".
    """
    res = git_command.run(
        path, "config", "--get-all", "-z", "--type=path", "blame.ignoreRevsFile", check=False
    )
    root = path.resolve()
    workspace = path_safety.host_workspace(root, hide)
    lexical_hidden = tuple(pathlib.Path(os.path.abspath(p)) for p in hide)  # noqa: PTH100
    workspace = dataclasses.replace(workspace, denied=(*workspace.denied, *lexical_hidden))
    # NUL-delimited: a value holding a newline is one path to git, and must be one here.
    for value in filter(None, res.stdout.split("\0")):
        parts = pathlib.PurePosixPath(value).parts
        refusal = (
            "blame refused: blame.ignoreRevsFile must name a readable, "
            "repository-relative regular file"
        )
        if not parts or pathlib.PurePosixPath(value).is_absolute() or ".." in parts:
            return refusal
        if workspace.is_denied(root.joinpath(*parts)):
            return "blame refused: blame.ignoreRevsFile is hidden by sandbox.hide_paths"
        try:
            with os.fdopen(_open_regular(root, parts), "rb") as fh:
                data = fh.read(_IGNORE_REVS_MAX_BYTES + 1)
        except OSError:
            return refusal
        if len(data) > _IGNORE_REVS_MAX_BYTES:
            return "blame refused: blame.ignoreRevsFile exceeds 1 MiB"
        copy = into.joinpath(*parts)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(data)
    return ""


def _author_date(seconds: str, tz: str) -> str:
    """Return the author time in ISO 8601 at the author's `+hhmm` offset, as `%aI` prints it.

    An offset Python cannot represent reads as UTC, and a time it cannot represent as `@seconds`.

    Args:
        seconds: The author time in seconds since the epoch, as blame's porcelain prints it.
        tz: The author's offset, `+hhmm` or `-hhmm`.

    Returns:
        The ISO 8601 time, or `@seconds` when the time is out of range.
    """
    try:
        offset = datetime.timedelta(hours=int(tz[1:3]), minutes=int(tz[3:5]))
        zone = datetime.timezone(-offset if tz.startswith("-") else offset)
    except ValueError:
        zone = datetime.UTC
    try:
        return datetime.datetime.fromtimestamp(int(seconds), zone).isoformat()
    except (OverflowError, OSError, ValueError):
        return f"@{seconds}"


def blame_lines(
    path: pathlib.Path,
    rev: str,
    name: str,
    data: bytes,
    *,
    lines: int,
    start_line: int = 1,
    hide: tuple[str, ...] = (),
) -> tuple[BlameLine, ...]:
    """Return attribution from one porcelain read, using checked bytes for the working tree.

    Args:
        path: The repository.
        rev: A resolved commit or WORKTREE.
        name: The checked repository path.
        data: The bytes the regular-file reader returned, never reopened by blame.
        lines: The number of lines to attribute.
        start_line: The first line to attribute, counted from one.
        hide: `[sandbox].hide_paths`, refused for ignore-revs inputs.

    Returns:
        Attribution in displayed line order, each date at its author's offset.

    Raises:
        GitError: The range is invalid, Git cannot attribute the file, or a
            `blame.ignoreRevsFile` is hidden or not a repository-relative regular file.
    """
    if start_line < 1 or lines < 0:
        raise errors.GitError("blame requires a positive start line and a nonnegative line count")
    if not lines:
        return ()
    end_line = start_line + lines - 1
    working = rev == git_history.WORKTREE
    if working and (
        git_history.worktree_entry(path, name) != "tracked" or not git_read.head_commit(path)[0]
    ):
        return tuple(
            BlameLine(n, "", "not committed", "", name, n) for n in range(start_line, end_line + 1)
        )
    return blame_rows(path, rev, name, data, start_line=start_line, end_line=end_line, hide=hide)


@backend.routed
def blame_rows(
    path: pathlib.Path,
    rev: str,
    name: str,
    data: bytes,
    *,
    start_line: int,
    end_line: int,
    hide: tuple[str, ...],
) -> tuple[BlameLine, ...]:
    """Return git's attribution of a line range from one porcelain read.

    Args:
        path: The repository.
        rev: A resolved commit, or WORKTREE for the checked bytes over HEAD.
        name: The checked repository path.
        data: The bytes the regular-file reader returned, never reopened by blame.
        start_line: The first line to attribute, counted from one.
        end_line: The last line to attribute.
        hide: `[sandbox].hide_paths`, refused for ignore-revs inputs.

    Returns:
        Attribution in displayed line order, each date at its author's offset.

    Raises:
        GitError: Git cannot attribute the file, or a `blame.ignoreRevsFile` is hidden or not
            a repository-relative regular file.
    """
    working = rev == git_history.WORKTREE
    args = ("--contents", "-") if working else ()
    revs = () if working else (rev,)
    with tempfile.TemporaryDirectory(
        prefix="agent6-blame-", dir=git_command.temp_root(path)
    ) as tmp:
        if reason := _ignore_revs_copies(path, pathlib.Path(tmp), hide):
            raise errors.GitError(reason)
        gitdir = git_command.run(path, "rev-parse", "--absolute-git-dir").stdout.strip()
        # Git 2.53 blame needs the verified sha before --end-of-options when a path follows --.
        out = git_command.run(
            pathlib.Path(tmp),
            "blame",
            "--porcelain",
            "-L",
            f"{start_line},{end_line}",
            *args,
            *revs,
            "--end-of-options",
            "--",
            name,
            env_extra={"GIT_DIR": gitdir, "GIT_WORK_TREE": tmp},
            stdin_text=os.fsdecode(data) if working else None,
            repo=path,
        ).stdout
    metadata: dict[str, dict[str, str]] = {}
    rows: list[BlameLine] = []
    sha, number, original = "", 0, 0
    for line in out.split("\n"):
        if line.startswith("\t"):
            meta = metadata[sha]
            committed = bool(sha.strip("0"))
            date = _author_date(meta["author-time"], meta["author-tz"]) if committed else ""
            rows.append(
                BlameLine(
                    number,
                    sha if committed else "",
                    meta["author"] if committed else "not committed",
                    date,
                    unquote_git_path(meta["filename"]),
                    original,
                )
            )
        elif len(line.split()) in (3, 4) and all(c in "0123456789abcdef" for c in line.split()[0]):
            fields = line.split()
            sha, original, number = fields[0], int(fields[1]), int(fields[2])
            metadata.setdefault(sha, {})
        else:
            key, _, value = line.partition(" ")
            if key in ("author", "author-time", "author-tz", "filename"):
                metadata[sha][key] = value
    return tuple(rows)


@dataclasses.dataclass(frozen=True, slots=True)
class TreeFile:
    """One entry of a tree listing.

    Attributes:
        path: The repository-relative path.
        size: The size in bytes; a symlink's is its target's length, a submodule's 0.
        kind: "file", "symlink" or "submodule".
        state: "tracked", "untracked", "modified" or "ignored" in the working tree, else "".
        target: A symlink's target as git or the filesystem stores it, else "".
    """

    path: str
    size: int
    kind: str
    state: str = ""
    target: str = ""


@backend.routed
def tree_files(path: pathlib.Path, rev: str) -> tuple[TreeFile, ...]:
    """Return every file of a commit or tree, in git's order.

    Args:
        path: The repository.
        rev: The commit or tree.

    Returns:
        The entries with their size and kind.

    Raises:
        GitError: The rev cannot be read.
    """
    fields = git_command.nul_fields(path, "ls-tree", "-r", "-z", "-l", "--end-of-options", rev)
    rows: list[TreeFile] = []
    for entry in fields:
        meta, _, name = entry.partition("\t")
        parts = meta.split()
        if len(parts) != 4:
            continue
        mode, kind, sha, size = parts
        if mode == "160000" and kind == "commit":
            rows.append(TreeFile(name, 0, "submodule"))
        elif mode == "120000":
            target = git_command.run(path, "cat-file", "blob", sha).stdout
            rows.append(TreeFile(name, int(size), "symlink", target=target))
        else:
            rows.append(TreeFile(name, int(size), "file"))
    return tuple(rows)


@backend.routed
def ignored_paths(path: pathlib.Path) -> frozenset[pathlib.Path]:
    """Return ignored files and directories from one working-tree listing.

    Args:
        path: The repository root.

    Returns:
        Paths under the root, with each wholly ignored directory listed once.

    Raises:
        GitError: Git cannot list the ignored paths.
    """
    return frozenset(
        path / name
        for name in git_command.nul_fields(
            path, "ls-files", "--others", "--ignored", "--exclude-standard", "--directory", "-z"
        )
        if name
    )


@backend.routed
def worktree_tree_files(path: pathlib.Path, *, ignored: bool = False) -> tuple[TreeFile, ...]:
    """Return working-tree files, excluding Git's ignored files unless requested.

    Args:
        path: The repository.
        ignored: Include files matched by any of Git's exclude sources.

    Returns:
        The entries on disk with their size and kind, sorted by path; a tracked file gone
        from disk is left out.
    """
    entries = git_command.nul_fields(
        path, "ls-files", "-z", "-t", "--stage", "--cached", "--others", "--exclude-standard"
    )
    status = git_read.porcelain_entries(path, ignored=ignored)
    changed = {name for code, name in status if code not in {"??", "!!"}}
    ignored_names = [name for code, name in status if code == "!!"]
    directories = [name for name in ignored_names if name.endswith("/")]
    if directories:
        # Matching directory rules collapse descendants in status; Git expands them here.
        ignored_names = [name for name in ignored_names if not name.endswith("/")] + list(
            git_command.nul_fields(
                path,
                "ls-files",
                "-z",
                "--others",
                "--ignored",
                "--exclude-standard",
                "--",
                *directories,
                env_extra=git_read.LITERAL_PATHSPECS,
            )
        )
    entries = [*entries, *(f"I {name}" for name in ignored_names)]
    rows: list[TreeFile] = []
    seen: set[str] = set()
    for entry in entries:
        if not entry:
            continue
        tag, _, rest = entry.partition(" ")
        metadata, _, name = rest.partition("\t") if tag not in {"?", "I"} else ("", "", rest)
        if name in seen:
            continue
        seen.add(name)
        state = {"?": "untracked", "I": "ignored"}.get(
            tag, "modified" if name in changed else "tracked"
        )
        if metadata.startswith("160000 "):
            rows.append(TreeFile(name, 0, "submodule", state))
            continue
        try:
            st = os.lstat(path / name)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode):
            rows.append(TreeFile(name, st.st_size, "file", state))
        elif stat.S_ISLNK(st.st_mode):
            try:
                target = str((path / name).readlink())
            except OSError:
                target = ""
            rows.append(TreeFile(name, st.st_size, "symlink", state, target=target))

    return tuple(sorted(rows, key=lambda f: f.path))
