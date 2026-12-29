# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build read-only Git and Files payloads with verified revisions and marked caps.

Revisions resolve through `rev-parse --verify --end-of-options`; paths follow `--`.
WORKTREE names disk content for files, or the head of a diff or comparison.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import pathlib
from collections.abc import Callable, Sequence
from typing import Any

from agent6 import errors, paths
from agent6.ui.web import diff_highlight, highlight
from agent6.vcs import backend
from agent6.vcs.git import diff as git_diff
from agent6.vcs.git import fetch as git_fetch
from agent6.vcs.git import files as git_files
from agent6.vcs.git import grep as git_grep
from agent6.vcs.git import history as git_history
from agent6.vcs.git import index_ops, ref_read, status_read, tree_read, worktree_ops
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from agent6.viewmodel import format, listing

# Commits per graph page, and the most a request may ask for.
GRAPH_PAGE = 200
GRAPH_PAGE_MAX = 500
# Files listed for one commit or compare before the list is cut.
FILES_MAX = 2000
# Where one file's patch is cut.
DIFF_MAX_BYTES = 256 * 1024
# Refs and commits a search answers, each.
SEARCH_MAX = 30
# The largest file `/api/git/blob` and `/api/git/text` serve.
BLOB_MAX_BYTES = 20 * 1024 * 1024
# Where a file's text is cut.
TEXT_MAX_BYTES = 1024 * 1024
# Files listed for one tree before the list is cut.
TREE_MAX = 20000
# The content types a blob is served under, by extension; every other file is an untyped
# download, so the browser never renders a repository file as a document.
IMAGE_TYPES = {
    "avif": "image/avif",
    "bmp": "image/bmp",
    "gif": "image/gif",
    "ico": "image/x-icon",
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
    "png": "image/png",
    "svg": "image/svg+xml",
    "webp": "image/webp",
}


class GitRequestError(Exception):
    """A Git tab request the server refuses: a malformed or unknown revision, ref or path."""


class BlobTooLargeError(GitRequestError):
    """A file over `BLOB_MAX_BYTES`, which the server answers 413."""


class GitWriteRefusedError(GitRequestError):
    """A Git page write refused for a live session or a remote's URL not shown; answered 409."""


@dataclasses.dataclass(frozen=True, slots=True)
class BlobResponse:
    """A file's bytes with the type the browser may read them as.

    Attributes:
        content_type: An image type by extension, else `application/octet-stream`.
        attachment: Whether the response downloads: true for everything but an image.
        data: The bytes.
    """

    content_type: str
    attachment: bool
    data: bytes


def _repo(repo: pathlib.Path) -> None:
    if not git_read.is_git_repo(repo):
        raise GitRequestError(f"not a git repository: {repo}")


def _check_regex(regex: bool) -> None:
    """Refuse a pattern search the backend cannot run, before `_repo` starts its program.

    Args:
        regex: Whether the browser asks for a pattern search.

    Raises:
        GitRequestError: `git.backend` names a backend that searches for literal text only.
    """
    name = git_policy.current_policy().backend
    if regex and name != "git":
        raise GitRequestError(str(backend.lacks_patterns(name)))


def _check_shape(value: str, what: str) -> str:
    """Return the value when it is a plausible revision or path.

    Args:
        value: The revision or path as the browser sent it.
        what: Its name in the refusal, "revision" or "path".

    Returns:
        The value unchanged.

    Raises:
        GitRequestError: The value is empty, starts with `-`, or holds a control character.
    """
    if not value:
        raise GitRequestError(f"a {what} is required")
    if value.startswith("-"):
        raise GitRequestError(f"a {what} cannot start with '-': {value!r}")
    if len(value) > 4096 or any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        raise GitRequestError(f"not a {what}: {value!r}")
    return value


def _check_path(value: str) -> str:
    """Return the value when it is shaped like a repository-relative path.

    Args:
        value: The path as the browser sent it.

    Returns:
        The value unchanged.

    Raises:
        GitRequestError: The value fails `_check_shape`, is absolute, or has a `..` part.
    """
    _check_shape(value, "path")
    if value.startswith("/") or ".." in value.split("/"):
        raise GitRequestError(f"not a repository path: {value!r}")
    return value


def _resolve(
    repo: pathlib.Path, rev: str, *, tree_ok: bool = False, worktree_ok: bool = False
) -> str:
    """Return the full sha a revision names.

    Args:
        repo: The repository.
        rev: The revision as the browser sent it.
        tree_ok: Accept the repository's empty tree, the base a root commit diffs against.
        worktree_ok: Accept `git_history.WORKTREE`, the working tree as a head.

    Returns:
        The full sha, or the empty tree's own, or `WORKTREE`.

    Raises:
        GitRequestError: The revision is malformed, unknown, or not a commit.
    """
    _check_shape(rev, "revision")
    if rev == git_history.WORKTREE:
        if worktree_ok:
            return rev
        raise GitRequestError(
            f"{rev} names the working tree: a file or tree read, or a diff or compare head,"
            " never a commit or a base"
        )
    sha = git_history.resolve_commit(repo, rev)
    if not sha and rev == tree_read.empty_tree(repo):
        if tree_ok:
            return rev
        raise GitRequestError(f"not a commit: {rev}")
    if not sha:
        raise GitRequestError(f"unknown revision {rev!r}")
    return sha


# The page's one order of ref kinds, which the Refs filter's groups follow.
_KIND_ORDER = ("branch", "remote", "tag", "agent6")


def _refs_by_kind(repo: pathlib.Path) -> tuple[git_history.RefRow, ...]:
    """Return the repository's refs in the page's order of kinds, each kind in git's order."""
    return tuple(sorted(git_history.list_refs(repo), key=lambda r: _KIND_ORDER.index(r.kind)))


def _decorations(refs: tuple[git_history.RefRow, ...]) -> dict[str, list[dict[str, Any]]]:
    """Return the refs at each sha, in listing order.

    Attributes:
        name: The ref's display name.
        kind: The ref's group.
        head: Whether this ref is the current branch.

    Args:
        refs: The listed refs.

    Returns:
        Ref decorations keyed by commit identifier.
    """
    out: dict[str, list[dict[str, Any]]] = {}
    for r in refs:
        out.setdefault(r.sha, []).append({"name": r.name, "kind": r.kind, "head": r.head})
    return out


def _ref_row(r: git_history.RefRow) -> dict[str, Any]:
    """Return one Git ref for the picker.

    Attributes:
        name: The ref's display name.
        full: The fully qualified ref name.
        kind: The ref group used by the picker.
        sha: The ref's commit identifier.
        head: Whether this ref is the current branch.

    Args:
        r: The listed ref.

    Returns:
        The ref row.
    """
    return {"name": r.name, "full": r.full, "kind": r.kind, "sha": r.sha, "head": r.head}


def _staged(state: str) -> bool:
    """Return whether a `git status` code says that the index differs from HEAD."""
    return state not in ("", "??") and state[0] != " "


def _file_row(f: git_history.ChangedFile, state: str = "") -> dict[str, Any]:
    """Return one changed file.

    Attributes:
        status: Git's change-status letter.
        path: The file's path on the head side, or the base path for a deletion.
        old_path: The base path of a renamed file, or an empty string.
        additions: The number of added lines.
        deletions: The number of deleted lines.
        binary: Whether Git reports a binary change.
        staged: Whether the index differs from HEAD for the file (working tree only).
        unstaged: Whether the working tree differs from the index (working tree only).
        untracked: Whether git does not track the file (working tree only).

    Args:
        f: The changed file.
        state: The file's `git status` code, "" for a file between two commits.

    Returns:
        The changed-file row.
    """
    return {
        "status": f.status,
        "path": f.path,
        "old_path": f.old_path,
        "additions": f.additions,
        "deletions": f.deletions,
        "binary": f.binary,
        "staged": _staged(state),
        "unstaged": bool(state) and state != "??" and state[1] != " ",
        "untracked": state == "??",
    }


def _files(repo: pathlib.Path, base: str, head: str) -> tuple[list[dict[str, Any]], int, list[str]]:
    """Return the first changed files, how many changed and a working-tree head's status codes."""
    if head == git_history.WORKTREE:
        rows = git_history.worktree_files(repo, base)
        entries: list[tuple[str, str]] = git_read.porcelain_entries(repo)
    else:
        rows = git_history.changed_files(repo, base, head)
        entries = []
    states = {rel: code for code, rel in entries}
    files = [_file_row(f, states.get(f.path, "")) for f in rows[:FILES_MAX]]
    return files, len(rows), [code for code, _ in entries]


def _log_row(c: git_history.LogCommit) -> dict[str, Any]:
    """Return one commit graph row.

    Attributes:
        sha: The full commit identifier.
        short: The seven-character commit identifier.
        parents: The parent commit identifiers in order.
        author: The commit author's name.
        date: The author date from Git.
        when: The rendered commit time; empty for a time git holds and the platform cannot show.
        subject: The commit's first message line.
        is_merge: Whether the commit has more than one parent.

    Args:
        c: The listed commit.

    Returns:
        The commit row.
    """
    try:
        when = format.format_when(c.epoch)
    except (OverflowError, OSError):  # past the year 2147483647, or past `time_t`
        when = ""
    return {
        "sha": c.sha,
        "short": c.sha[:7],
        "parents": list(c.parents),
        "author": c.author,
        "date": c.date,
        "when": when,
        "subject": c.subject,
        "is_merge": len(c.parents) > 1,
    }


def refs_payload(repo: pathlib.Path) -> dict[str, Any]:
    """Return every ref with its kind and tip, and HEAD's sha and branch.

    Attributes:
        head: The checkout's HEAD identity.
        head.sha: The HEAD commit identifier.
        head.branch: The current branch name.
        refs: The selectable ref rows.
        remotes: The remotes a fetch can name.
        remotes[].name: The remote's name.
        remotes[].url: Its URL, an http(s) URL's user and password left out.

    Args:
        repo: The repository.

    Returns:
        The current HEAD, the selectable refs and the remotes.
    """
    _repo(repo)
    sha, branch = status_read.head_commit(repo)
    return {
        "head": {"sha": sha, "branch": branch},
        "refs": [_ref_row(r) for r in _refs_by_kind(repo)],
        "remotes": [{"name": r.name, "url": r.shown_url} for r in git_fetch.list_remotes(repo)],
    }


def _whole_number(raw: str, name: str, default: int) -> int:
    if raw == "":
        return default
    if raw.isascii() and raw.isdigit():
        with contextlib.suppress(ValueError):  # past `sys.get_int_max_str_digits()` digits
            return int(raw)
    raise GitRequestError(f"{name} must be a whole number")


def graph_payload(
    repo: pathlib.Path, refs: list[str] | None, *, limit: str = "", skip: str = ""
) -> dict[str, Any]:
    """Return one page of the commit graph.

    Attributes:
        commits: Commit rows with their ref decorations.
        tips: The resolved commit tips to reuse for the next page.
        has_more: Whether another commit page exists.

        skip: The number of commits skipped.
        limit: The effective page size.

        commits[].refs: The ref decorations attached to this commit.

    Args:
        repo: The repository.
        refs: Full ref names, resolved shas or `HEAD`; None walks branches, remotes and tags
            plus HEAD, leaving out the `refs/agent6/*` chain refs.
        limit: Commits in the page, as the query gave it; "" is `GRAPH_PAGE`, more than
            `GRAPH_PAGE_MAX` is clamped.
        skip: Commits to pass over first, as the query gave it.

    Returns:
        `commits`, each with its refs, then `tips`, `has_more`, `skip` and `limit`.

    Raises:
        GitRequestError: A name is not a listed ref, or a number is not one.
    """
    _repo(repo)
    page = min(_whole_number(limit, "limit", GRAPH_PAGE), GRAPH_PAGE_MAX)
    start = _whole_number(skip, "skip", 0)
    listed = _refs_by_kind(repo)
    head_sha, _branch = status_read.head_commit(repo)
    known = {r.full: r.sha for r in listed}
    known["HEAD"] = head_sha
    if refs is None:
        refs = [r.full for r in listed if r.kind != "agent6"] + ["HEAD"]
    tips: list[str] = []
    for name in refs:
        if name in known:
            if known[name]:
                tips.append(known[name])
        elif (
            len(name) in (40, 64)
            and all(c in "0123456789abcdef" for c in name)
            and git_history.resolve_commit(repo, name) == name
        ):
            tips.append(name)
        else:
            raise GitRequestError(f"no such ref {name!r}")
    tips = list(dict.fromkeys(_resolve(repo, rev) for rev in tips))
    rows = git_history.log_commits(repo, tips, limit=page + 1, skip=start) if tips else ()
    decorated = _decorations(listed)
    commits = [{**_log_row(c), "refs": decorated.get(c.sha, [])} for c in rows[:page]]
    return {
        "commits": commits,
        "tips": tips,
        "has_more": len(rows) > page,
        "skip": start,
        "limit": page,
    }


def commit_payload(repo: pathlib.Path, rev: str) -> dict[str, Any]:
    """Return a commit's header, message, refs and the files it changed from its first parent.

    `base` is that parent, or the empty tree for a root commit, so a file's diff is read
    with `/api/git/diff?base=<base>&head=<sha>`.

    Attributes:
        sha: The full commit identifier.
        short: The seven-character commit identifier.
        parents: The parent commit identifiers in order.
        author: The commit author's identity and date.
        author.name: The author's name.
        author.email: The author's email address.
        author.date: The author date from Git.
        committer: The committer's identity and date.
        committer.name: The committer's name.
        committer.email: The committer's email address.
        committer.date: The committer date from Git.
        subject: The commit's first message line.
        body: The commit's remaining message.
        refs: The ref decorations at this commit.
        is_merge: Whether the commit has more than one parent.
        base: The first parent, or the empty tree for a root commit.
        files: Changed-file rows against the base.
        total: The number of files that changed, those past the cap included.
        truncated: Whether the file list reached its cap.

    Args:
        repo: The repository.
        rev: The revision as the browser sent it.

    Returns:
        The commit's header, message, refs, `base`, `files`, `total` and `truncated`.

    Raises:
        GitRequestError: The revision is malformed or unknown.
    """
    _repo(repo)
    sha = _resolve(repo, rev)
    info = git_history.commit_info(repo, sha)
    base = info.parents[0] if info.parents else tree_read.empty_tree(repo)
    files, total, _ = _files(repo, base, sha)
    return {
        "sha": sha,
        "short": sha[:7],
        "parents": list(info.parents),
        "author": {"name": info.author, "email": info.author_email, "date": info.author_date},
        "committer": {
            "name": info.committer,
            "email": info.committer_email,
            "date": info.committer_date,
        },
        "subject": info.subject,
        "body": info.body,
        "refs": _decorations(_refs_by_kind(repo)).get(sha, []),
        "is_merge": len(info.parents) > 1,
        "base": base,
        "files": files,
        "total": total,
        "truncated": total > len(files),
    }


def worktree_payload(repo: pathlib.Path) -> dict[str, Any]:
    """Return the working tree's uncommitted files, tracked changes first.

    Attributes:
        base: HEAD's commit, or the empty tree on an unborn branch.
        files: Changed-file rows, with tracked changes before untracked files.
        staged: The number of files with staged changes, those past the cap included.
        total: The number of files that changed, those past the cap included.
        truncated: Whether the file list reached its cap.

    Args:
        repo: The repository.

    Returns:
        `base` (HEAD's sha, the empty tree on an unborn branch), `files`, `staged`, `total` and
        `truncated`.
    """
    _repo(repo)
    sha, _branch = status_read.head_commit(repo)
    base = sha or tree_read.empty_tree(repo)
    files, total, states = _files(repo, base, git_history.WORKTREE)
    return {
        "base": base,
        "files": files,
        "staged": sum(map(_staged, states)),
        "total": total,
        "truncated": total > len(files),
    }


def write_refusal_payload(repo: pathlib.Path) -> dict[str, str]:
    """Return why every write is refused: a session live in this checkout owns its tree.

    It starts no git, since an open page polls it.

    Attributes:
        refusal: The reason, or empty while no session is live here.

    Args:
        repo: The repository.

    Returns:
        `refusal`.
    """
    live = listing.live_sessions_in_checkout(paths.state_dir(repo))
    if not live:
        return {"refusal": ""}
    who = f"session {', '.join(live)} is live in this checkout"
    return {"refusal": f"{who}; wait for it or stop it first"}


def _git_write(repo: pathlib.Path, act: Callable[[], str]) -> str:
    """Run one write, unless a live session refuses it.

    Args:
        repo: The repository.
        act: The write; it returns the one-line outcome.

    Returns:
        The outcome.

    Raises:
        GitWriteRefusedError: A live session works in the checkout.
        GitRequestError: Git refused the write; its words are the reason.
    """
    _repo(repo)
    if refusal := write_refusal_payload(repo)["refusal"]:
        raise GitWriteRefusedError(refusal)
    try:
        return act()
    except errors.GitError as exc:
        raise GitRequestError(str(exc).strip() or "git refused") from exc


def stage(repo: pathlib.Path, rel_paths: Sequence[str]) -> str:
    """Stage the named files.

    Args:
        repo: The repository.
        rel_paths: The repo-relative paths.

    Returns:
        The one-line outcome.
    """
    checked = [_check_path(p) for p in rel_paths]
    return _git_write(
        repo, lambda: (index_ops.stage_paths(repo, checked), f"staged {_count(checked)}")[1]
    )


def unstage(repo: pathlib.Path, rel_paths: Sequence[str]) -> str:
    """Take the named files out of the index; the working tree keeps its content.

    Args:
        repo: The repository.
        rel_paths: The repo-relative paths.

    Returns:
        The one-line outcome.
    """
    checked = [_check_path(p) for p in rel_paths]
    return _git_write(
        repo, lambda: (index_ops.unstage_paths(repo, checked), f"unstaged {_count(checked)}")[1]
    )


def discard(repo: pathlib.Path, rel_path: str) -> str:
    """Restore one tracked file's working-tree content from the index.

    An untracked file is refused: nothing the page does deletes a file git never saw.

    Args:
        repo: The repository.
        rel_path: The repo-relative path.

    Returns:
        The one-line outcome.

    Raises:
        GitRequestError: The file is untracked or has no unstaged change.
        GitError: Git cannot read the working tree.
    """
    rel = _check_path(rel_path)
    states = {path: code for code, path in git_read.porcelain_entries(repo)}
    state = states.get(rel, "")
    if state == "??":
        raise GitRequestError(f"{rel} is untracked: the page deletes no file")
    if state[1:2] in ("", " "):
        raise GitRequestError(f"{rel} has no unstaged change to discard")
    return _git_write(
        repo, lambda: (index_ops.restore_worktree_file(repo, rel), f"restored {rel}")[1]
    )


def commit(repo: pathlib.Path, message: str) -> dict[str, str]:
    """Commit the index with the operator's message under the repository's own identity.

    Attributes:
        sha: The new HEAD commit.
        message: The one-line outcome.

    Args:
        repo: The repository.
        message: The commit message; blank is refused.

    Returns:
        The new commit's sha and the outcome.

    Raises:
        GitRequestError: The message is blank.
    """
    if not message.strip():
        raise GitRequestError("a commit needs a message")
    sha = _git_write(repo, lambda: index_ops.commit_index(repo, message.strip()))
    return {"sha": sha, "message": f"committed {sha[:12]}"}


def create_branch(repo: pathlib.Path, name: str, start_point: str = "") -> str:
    """Create a branch at HEAD, or at `start_point`, and check it out.

    Args:
        repo: The repository.
        name: The new branch's name.
        start_point: The revision to cut from, "" for HEAD.

    Returns:
        The one-line outcome.

    Raises:
        GitRequestError: The name is not a branch name, or the branch exists.
        GitError: Git cannot read the repository.
    """
    _branch_name(name)
    if ref_read.branch_exists(repo, name):
        raise GitRequestError(f"branch {name!r} exists; switch to it instead")
    start = _resolve(repo, start_point) if start_point else None
    return _git_write(
        repo,
        lambda: (
            worktree_ops.create_branch(repo, name, start_point=start),
            f"on new branch {name}",
        )[1],
    )


def switch(repo: pathlib.Path, name: str) -> str:
    """Switch the checkout to an existing branch.

    Args:
        repo: The repository.
        name: The branch.

    Returns:
        The one-line outcome.

    Raises:
        GitRequestError: The name is not a branch name, or no such branch exists.
        GitError: Git cannot read the repository.
    """
    _branch_name(name)
    if not ref_read.branch_exists(repo, name):
        raise GitRequestError(f"no branch {name!r}")
    return _git_write(
        repo, lambda: (worktree_ops.switch_branch(repo, name), f"on branch {name}")[1]
    )


def fetch(repo: pathlib.Path, remote: str, url: str, pull: int | None = None) -> str:
    """Fetch a remote's branches, or one pull request, into its remote-tracking refs.

    No checkout, index or branch moves, so a live session does not block it.

    Args:
        repo: The repository.
        remote: The remote's name.
        url: The remote's URL as the page showed it; "" when its request has none.
        pull: The pull request's number; None fetches the remote's branches.

    Returns:
        The one-line outcome.

    Raises:
        GitRequestError: No such remote, a refused transport, or a fetch that failed.
        GitWriteRefusedError: The remote's URL is not the one shown; nothing was contacted.
    """
    _repo(repo)
    try:
        return git_fetch.fetch_remote(repo, remote, shown_url=url, pull=pull)
    except errors.RemoteNotShownError as exc:
        raise GitWriteRefusedError(str(exc)) from exc
    except errors.GitError as exc:
        raise GitRequestError(str(exc)) from exc


def _branch_name(name: str) -> None:
    """Refuse a name git would not take as a branch.

    Args:
        name: The bare branch name.

    Raises:
        GitRequestError: The name is empty, flag-shaped or fails `check-ref-format`.
    """
    if not name or name.startswith("-") or not ref_read.valid_branch_name(name):
        raise GitRequestError(f"not a branch name: {name!r}")


def _count(rel_paths: Sequence[str]) -> str:
    """Return `1 file` or `N files`."""
    return f"{len(rel_paths)} file{'' if len(rel_paths) == 1 else 's'}"


def _endpoint(repo: pathlib.Path, rev: str, sha: str, empty_tree: str) -> dict[str, Any]:
    """Return one side of a compare: the rev as sent, the sha it names, and its subject.

    Attributes:
        rev: The revision as requested.
        sha: The resolved commit, empty tree or WORKTREE identifier.
        short: The abbreviated identifier, or WORKTREE.
        subject: The commit subject or working-tree label.

    Args:
        repo: The repository.
        rev: The requested revision.
        sha: The resolved revision.
        empty_tree: The repository's empty tree identifier.

    Returns:
        The comparison endpoint.
    """
    if sha == git_history.WORKTREE:
        subject = "(working tree)"
    elif sha == empty_tree:
        subject = "(empty tree)"
    else:
        subject = git_history.commit_info(repo, sha).subject
    short = sha if sha == git_history.WORKTREE else sha[:7]
    return {"rev": rev, "sha": sha, "short": short, "subject": subject}


def compare_payload(repo: pathlib.Path, base: str, head: str) -> dict[str, Any]:
    """Return the files that differ between two revisions, as `git diff base head` lists them.

    Attributes:
        files: Changed-file rows between the endpoints.
        total: The number of files that changed, those past the cap included.
        truncated: Whether the file list reached its cap.

        base: The base revision as an endpoint object.
        head: The head revision as an endpoint object.
        commit_range: The counted commits, or null when an endpoint has no commit.
        commit_range.base: The resolved base commit.
        commit_range.head: The resolved head commit. A working-tree head uses HEAD.
        commit_range.ahead: Commits reachable only from the head.
        commit_range.behind: Commits reachable only from the base.
        worktree_dirty: True for a working-tree head with uncommitted changes against HEAD.

    Args:
        repo: The repository.
        base: The older revision as the browser sent it; the empty tree is accepted.
        head: The newer revision as the browser sent it; `WORKTREE` is the working tree.

    Returns:
        The endpoints, commit range and changed files.

    Raises:
        GitRequestError: A revision is malformed, unknown, or (for `head`) not a commit.
    """
    _repo(repo)
    base_sha = _resolve(repo, base, tree_ok=True)
    head_sha = _resolve(repo, head, worktree_ok=True)
    files, total, states = _files(repo, base_sha, head_sha)
    empty_tree = tree_read.empty_tree(repo)
    tip = git_history.resolve_commit(repo, "HEAD") if head_sha == git_history.WORKTREE else head_sha
    commit_range = None
    if base_sha != empty_tree and tip:
        ahead, behind = git_history.ahead_behind(repo, base_sha, tip)
        commit_range = {"base": base_sha, "head": tip, "ahead": ahead, "behind": behind}
    return {
        "base": _endpoint(repo, base, base_sha, empty_tree),
        "head": _endpoint(repo, head, head_sha, empty_tree),
        "commit_range": commit_range,
        "worktree_dirty": bool(states),
        "files": files,
        "total": total,
        "truncated": total > len(files),
    }


def diff_payload(
    repo: pathlib.Path,
    base: str,
    head: str,
    path: str,
    old_path: str = "",
    *,
    whole: bool = False,
    full_context: bool = False,
) -> dict[str, Any]:
    """Return one file's unified diff between two revisions.

    Attributes:
        base_digest: The base input's SHA-256 digest, or null when unavailable.
        head_digest: The head input's SHA-256 digest, or null when unavailable.
        context: File text for a full-context change without text hunks, or null.
        patch: The unified patch, subject to the byte cap.
        old_spans: Base paths to per-line [start, end, class] spans in UTF-16 units.
            Line 1 is index 0; undisplayed lines and unhighlighted sides are empty.
        new_spans: Head paths to per-line [start, end, class] spans in UTF-16 units.
            Line 1 is index 0; undisplayed lines and unhighlighted sides are empty.
        binary: Whether Git reports a binary patch.
        truncated: Whether the displayed content reached its cap.
        max_bytes: The byte cap, or null when whole content was requested.

        base: The resolved base revision.
        head: The resolved head revision, or WORKTREE.
        full_context: Whether all unchanged lines were requested.
        path: The file's head path, or its base path for a deletion.
        old_path: The base path for a rename, or an empty string.

    Args:
        repo: The repository.
        base: The older revision; the empty tree is accepted.
        head: The newer revision; `WORKTREE` is the working tree.
        path: The file's path in `head` (in `base` for a deletion).
        old_path: Its path in `base` when renamed, so the patch reads as a rename.
        whole: Keep every byte instead of cutting at `DIFF_MAX_BYTES`: the page is the one
            place that shows a whole patch.
        full_context: Include all unchanged lines without lifting the byte cap.

    Returns:
        The resolved shas, paths, patch, `binary`, `truncated` and `max_bytes` facts,
        per-side content digests, `full_context`, and file `context` for a change
        without text hunks (None otherwise).

    Raises:
        GitRequestError: A revision or path is malformed, the path is absolute or climbs out
            of the repository, or it is in neither tree.
    """
    _repo(repo)
    base_sha = _resolve(repo, base, tree_ok=True)
    head_sha = _resolve(repo, head, worktree_ok=True)
    _check_path(path)
    if old_path:
        _check_path(old_path)
    worktree = head_sha == git_history.WORKTREE
    entry = git_history.worktree_entry(repo, path) if worktree else ""
    in_head = bool(entry) if worktree else git_history.tree_has_entry(repo, head_sha, path)
    if not (in_head or git_history.tree_has_entry(repo, base_sha, path)):
        raise GitRequestError(f"no file {path!r} in either revision")
    if old_path and not git_history.tree_has_entry(repo, base_sha, old_path):
        raise GitRequestError(f"no file {old_path!r} in the base revision")
    cap = None if whole else DIFF_MAX_BYTES
    diff = git_diff.read(
        repo,
        base_sha,
        head_sha,
        path,
        old_path,
        max_bytes=cap,
        blob_max_bytes=BLOB_MAX_BYTES,
        full_context=full_context,
    )
    patch, truncated = diff.patch, diff.truncated
    context = None
    if full_context and not truncated and "\n@@ " not in patch and diff.after is not None:
        text, binary, truncated = _display_text(diff.after, cap)
        if not binary:
            context = text
    return {
        "base": base_sha,
        "head": head_sha,
        "base_digest": diff.base_digest,
        "head_digest": diff.head_digest,
        "full_context": full_context,
        "context": context,
        "path": path,
        "old_path": old_path,
        "patch": patch,
        "old_spans": {
            old_path or path: diff_highlight.side_spans(
                patch, diff.before, old_path or path, "old", context=context
            )
        },
        "new_spans": {
            path: diff_highlight.side_spans(patch, diff.after, path, "new", context=context)
        },
        "binary": git_history.is_binary_patch(patch),
        "truncated": truncated,
        "max_bytes": cap,
    }


def search_payload(repo: pathlib.Path, query: str, *, regex: bool = False) -> dict[str, Any]:
    """Return the refs whose name contains the text and the commits whose message or sha does.

    An empty query lists every ref and the newest commits, the picker's opening list.
    Each list stops at `SEARCH_MAX`; `truncated` says when one did.
    Refs come in the page's order of kinds, so the cap drops agent6 refs first.

    Attributes:
        refs: Matching ref rows; empty with `regex=1`.
        commits: Matching commit rows; with `regex=1`, by message alone.
        truncated: Whether either result list reached its cap.

    Args:
        repo: The repository.
        query: The text typed into a picker.
        regex: Match the text as a pattern, against the commit messages alone.

    Returns:
        `refs`, `commits` and `truncated`.

    Raises:
        GitRequestError: This is no repository, or the backend cannot run a pattern search.
    """
    _check_regex(regex)
    _repo(repo)
    q = query.strip()
    needle = q.lower()
    listed = () if regex else _refs_by_kind(repo)
    refs = [r for r in listed if needle in r.name.lower()]
    commits = list(git_history.search_log(repo, q, limit=SEARCH_MAX + 1, regex=regex))
    if not regex and q and all(c in "0123456789abcdef" for c in needle) and len(needle) >= 4:
        sha = git_history.resolve_commit(repo, needle)
        if sha and all(c.sha != sha for c in commits):
            commits[:0] = git_history.log_commits(repo, [sha], limit=1)
    truncated = len(refs) > SEARCH_MAX or len(commits) > SEARCH_MAX
    return {
        "refs": [_ref_row(r) for r in refs[:SEARCH_MAX]],
        "commits": [_log_row(c) for c in commits[:SEARCH_MAX]],
        "truncated": truncated,
    }


def _read(repo: pathlib.Path, rev: str, path: str, *, ignored: bool = False) -> tuple[str, bytes]:
    """Return a regular file's bytes at a revision or in the working tree.

    Args:
        repo: The repository.
        rev: The revision as the browser sent it; `WORKTREE` reads the file from disk.
        path: The file's repository-relative path.
        ignored: Permit working-tree files matched by any of Git's exclude sources.

    Returns:
        The resolved revision (`WORKTREE` for the working tree) and the bytes.

    Raises:
        GitRequestError: The revision or path is malformed, or no regular file is there.
        BlobTooLargeError: The file is over `BLOB_MAX_BYTES`.
    """
    sha = _resolve(repo, rev, worktree_ok=True)
    _check_path(path)
    if sha == git_history.WORKTREE:
        blob = git_files.worktree_blob(repo, path, max_bytes=BLOB_MAX_BYTES, ignored=ignored)
        where = "the working tree"
    else:
        blob = git_files.blob_at(repo, sha, path, max_bytes=BLOB_MAX_BYTES)
        where = sha[:7] if rev == sha else rev  # a full sha reads short, as the page shows one
    if blob is None:
        raise GitRequestError(f"no file {path!r} in {where}")
    if blob.data is None:
        raise BlobTooLargeError(
            f"{path!r} is {blob.size} bytes; the most served is {BLOB_MAX_BYTES} bytes"
            f" ({BLOB_MAX_BYTES >> 20}MiB)"
        )
    return sha, blob.data


def blob_payload(repo: pathlib.Path, rev: str, path: str, *, ignored: bool = False) -> BlobResponse:
    """Return a file's bytes at a revision or in the working tree.

    Args:
        repo: The repository.
        rev: The revision as the browser sent it; `WORKTREE` reads the file from disk.
        path: The file's repository-relative path.
        ignored: Permit working-tree files matched by any of Git's exclude sources.

    Returns:
        The bytes, typed by extension for an image, an attachment otherwise.

    Raises:
        GitRequestError: The revision or path is malformed, or no regular file is there.
        BlobTooLargeError: The file is over `BLOB_MAX_BYTES`.
    """
    _repo(repo)
    _sha, data = _read(repo, rev, path, ignored=ignored)
    ext = path.rpartition("/")[2].rpartition(".")[2].lower()
    ctype = IMAGE_TYPES.get(ext)
    return BlobResponse(ctype or "application/octet-stream", ctype is None, data)


def _line_count(text: str) -> int:
    """Return the lines in a text, as the page splits it: a final newline starts none."""
    return text.count("\n") + (0 if not text or text.endswith("\n") else 1)


def _display_text(data: bytes, cap: int | None) -> tuple[str, bool, bool]:
    """Return text, binary and truncated with the shared text and blame cap."""
    binary = git_history.looks_binary(data)
    truncated = not binary and cap is not None and len(data) > cap
    if truncated:
        data = data[: data.rfind(b"\n", 0, cap) + 1]
    return "" if binary else data.decode("utf-8", errors="replace"), binary, truncated


def blame_payload(
    repo: pathlib.Path, rev: str, path: str, *, whole: bool = False, ignored: bool = False
) -> dict[str, Any]:
    """Return per-line attribution with the text route's caps, refusals and digest.

    Attributes:
        rev: The resolved revision, or WORKTREE.
        path: The repository-relative file path.
        digest: The SHA-256 digest of the complete checked file bytes.
        binary: Whether the file is binary.
        truncated: Whether the displayed text reached its cap.
        max_bytes: The byte cap, or null when whole content was requested.
        lines: BlameLine records for the displayed text lines.

    Args:
        repo: The repository.
        rev: The requested revision.
        path: The repository-relative path.
        whole: Whether to omit the display byte cap.
        ignored: Permit working-tree files matched by any of Git's exclude sources.

    Returns:
        The attribution rows and capture facts.
    """
    _repo(repo)
    sha, data = _read(repo, rev, path, ignored=ignored)
    cap = None if whole else TEXT_MAX_BYTES
    text, binary, truncated = _display_text(data, cap)
    rows = git_files.blame_lines(repo, sha, path, data, lines=_line_count(text))
    return {
        "rev": sha,
        "path": path,
        "digest": hashlib.sha256(data).hexdigest(),
        "lines": [dataclasses.asdict(row) for row in rows],
        "binary": binary,
        "truncated": truncated,
        "max_bytes": cap,
    }


def text_payload(
    repo: pathlib.Path, rev: str, path: str, *, whole: bool = False, ignored: bool = False
) -> dict[str, Any]:
    """Return a file's text and highlight spans at a revision.

    Attributes:
        digest: The SHA-256 digest of the complete checked file bytes.
        binary: Whether the file is binary.
        truncated: Whether the displayed text reached its cap.
        max_bytes: The byte cap, or null when whole content was requested.
        text: The file text, or an empty string for binary content.
        lines: The number of displayed text lines.
        language: The tree-sitter language name, or an empty string when unknown.
        spans: Per-line highlight spans as start, end and CSS class triples.

        rev: The resolved revision, or WORKTREE.
        path: The repository-relative file path.

    Args:
        repo: The repository.
        rev: The revision as the browser sent it; `WORKTREE` reads the file from disk.
        path: The file's repository-relative path.
        whole: Keep every byte instead of cutting at `TEXT_MAX_BYTES`.
        ignored: Permit working-tree files matched by any of Git's exclude sources.

    Returns:
        `rev` resolved, `path`, `digest` (sha256 of the bytes read; the blame route sends
        the same, so rows attach only to the text shown), `text` ("" for a binary file),
        `lines`, `binary`, `truncated`, `max_bytes`, `language` (the pack's name, "" when
        none), `spans` (per line `[start, end, class]`, empty when nothing is highlighted).

    Raises:
        GitRequestError: The revision or path is malformed, or no regular file is there.
        BlobTooLargeError: The file is over `BLOB_MAX_BYTES`.
    """
    _repo(repo)
    sha, data = _read(repo, rev, path, ignored=ignored)
    cap = None if whole else TEXT_MAX_BYTES
    text, binary, truncated = _display_text(data, cap)
    language = highlight.language_of(path)
    return {
        "rev": sha,
        "path": path,
        "digest": hashlib.sha256(data).hexdigest(),
        "text": text,
        "lines": _line_count(text),
        "binary": binary,
        "truncated": truncated,
        "max_bytes": cap,
        "language": language,
        "spans": highlight.spans(text, language) if text else [],
    }


def grep_payload(
    repo: pathlib.Path, rev: str, query: str, *, regex: bool = False
) -> dict[str, Any]:
    """Find the lines the operator's text or pattern matches at one revision.

    Attributes:
        rev: The resolved commit or WORKTREE.
        hits: Matching lines as path, one-based line number and text. The text is the line, or
            `…` and the line from 26 characters before a match that starts further into it.
        truncated: Whether the hit limit, the output byte limit or a git warning cut the results.

    Args:
        repo: The checkout directory.
        rev: The requested revision.
        query: The case-sensitive search text, literal unless `regex` is set.
        regex: Match the text as a pattern.

    Returns:
        The searched revision, hits and truncation flag.

    Raises:
        GitRequestError: The revision or search text is invalid, or the backend cannot run a
            pattern search.
    """
    if not query or any(c in query for c in "\0\r\n") or len(query.encode()) > 4096:
        raise GitRequestError(
            "search text must be one nonempty line of at most 4096 UTF-8 bytes without NUL"
        )
    _check_regex(regex)
    _repo(repo)
    sha = _resolve(repo, rev, worktree_ok=True)
    hits, truncated = git_grep.search(repo, sha, query, regex=regex)
    return {"rev": sha, "hits": [dataclasses.asdict(hit) for hit in hits], "truncated": truncated}


def tree_payload(repo: pathlib.Path, rev: str, *, ignored: bool = False) -> dict[str, Any]:
    """Return the files at a revision or in the working tree.

    Attributes:
        files: TreeFile records in the selected tree.
        ignored: Whether the working-tree listing includes Git's ignored files.
        total: The number of files, those past the cap included.
        truncated: Whether the file list reached its cap.

        rev: The resolved revision, or WORKTREE.

    Args:
        repo: The repository.
        rev: The revision as the browser sent it; `WORKTREE` lists the index plus the
            untracked files `.gitignore` keeps.
        ignored: Permit working-tree files matched by any of Git's exclude sources.

    Returns:
        `rev` resolved, `files` as `{path, size, kind, state, target}` cut at `TREE_MAX`,
        `total` and `truncated`.

    Raises:
        GitRequestError: The revision is malformed or unknown.
    """
    _repo(repo)
    sha = _resolve(repo, rev, worktree_ok=True)
    ignored = ignored and sha == git_history.WORKTREE
    if sha == git_history.WORKTREE:
        rows = git_files.worktree_tree_files(repo, ignored=ignored)
    else:
        rows = git_files.tree_files(repo, sha)
    files = [dataclasses.asdict(f) for f in rows[:TREE_MAX]]
    return {
        "rev": sha,
        "files": files,
        "ignored": ignored,
        "total": len(rows),
        "truncated": len(rows) > TREE_MAX,
    }
