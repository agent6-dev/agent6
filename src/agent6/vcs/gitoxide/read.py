# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.read`: status, refs, trees and diffs through the helper.

Each function has the name and signature of the git module's routed function and answers as it
does. A name git prints is decoded with surrogateescape, so it goes back to the helper byte for
byte.
"""

from __future__ import annotations

import os
import pathlib
import re
from collections.abc import Collection, Sequence

import pydantic

from agent6 import errors
from agent6.vcs import commit_message
from agent6.vcs.git import read as git_read
from agent6.vcs.gitoxide import helper

_BYTES = pydantic.TypeAdapter(helper.Bytes)
_MAYBE_BYTES = pydantic.TypeAdapter(helper.Bytes | None)
_BYTES_LIST = pydantic.TypeAdapter(list[helper.Bytes])
_SHA = pydantic.TypeAdapter(helper.Sha)
_SHAS = pydantic.TypeAdapter(list[helper.Sha])
_FLAG = pydantic.TypeAdapter(bool)
_NOTHING = pydantic.TypeAdapter(None)
_HEAD = pydantic.TypeAdapter(helper.Head)
_REFS = pydantic.TypeAdapter(list[helper.Ref])
_LOG = pydantic.TypeAdapter(list[helper.Commit])
_STATUS = pydantic.TypeAdapter(list[helper.StatusRow])
_STASHES = pydantic.TypeAdapter(list[helper.StashEntry])
_ENTRIES = pydantic.TypeAdapter(list[helper.TreeEntry])
_ENTRY = pydantic.TypeAdapter(helper.TreeEntry | None)
_CHANGES = pydantic.TypeAdapter(list[helper.ChangedFile])
_NAME_STATUS = pydantic.TypeAdapter(list[helper.NameStatus])
_WORKTREES = pydantic.TypeAdapter(list[helper.Worktree])

_GITLINK = 0o160000
_TREE = 0o040000
_REGULAR = (0o100644, 0o100755)
# The largest blob read whole: the helper's own object limit.
_OBJECT_LIMIT = 64 << 20
# git's own bound on a chain of symbolic refs.
_SYMREF_DEPTH = 5


def _names(raw: Sequence[bytes]) -> tuple[str, ...]:
    return tuple(os.fsdecode(name) for name in raw)


def _refs(path: pathlib.Path, prefix: str | None) -> list[helper.Ref]:
    """Return the refs under the prefix, or every ref for None; the helper aborts on ""."""
    return helper.run(path, "refs", _REFS, prefix=None if prefix is None else os.fsencode(prefix))


def _resolves(path: pathlib.Path, spec: str) -> str | None:
    """Return the object a revision names, or None where git's `rev-parse --verify` fails."""
    try:
        return helper.run(path, "resolve", _SHA, spec=os.fsencode(spec))
    except (helper.NoAnswer, helper.NotARepository):
        return None


def _log(
    path: pathlib.Path, tips: Sequence[str], hidden: Sequence[str] = (), *, limit: int | None = None
) -> list[helper.Commit]:
    return helper.run(
        path,
        "log",
        _LOG,
        tips=[os.fsencode(t) for t in tips],
        hidden=[os.fsencode(h) for h in hidden],
        limit=limit,
    )


def subject(message: str) -> str:
    """Return git's `%s` of a commit message: the first paragraph, its lines joined by spaces."""
    return " ".join(message.strip("\n").split("\n\n", 1)[0].split("\n")).strip()


def _trailer(message: str, key: str) -> str:
    """Return the first value of a trailer in the message's last paragraph, or ""."""
    last = message.strip().rsplit("\n\n", 1)[-1]
    for line in last.splitlines():
        name, sep, value = line.partition(":")
        if sep and name.strip().lower() == key.lower():
            return value.strip()
    return ""


def verify_git_identity(path: pathlib.Path, identity: git_read.CommitIdentity) -> tuple[str, str]:
    """Resolve the author identity future commits use.

    Per field: the `[git.commit]` override, then `GIT_COMMITTER_*`, then the repository's own
    config. The helper reads no global or system git config.

    Args:
        path: The repository.
        identity: The configured overrides.

    Returns:
        The name and email.

    Raises:
        GitError: Either field is empty after every source.
    """
    found: list[str] = []
    for key, override, variable in (
        ("user.name", identity.name, "GIT_COMMITTER_NAME"),
        ("user.email", identity.email, "GIT_COMMITTER_EMAIL"),
    ):
        value = override or os.environ.get(variable, "").strip()
        if not value:
            values = helper.run(path, "config_values", _BYTES_LIST, key=key.encode())
            value = os.fsdecode(values[-1]).strip() if values else ""
        found.append(value)
    name, email = found
    return git_read.checked_identity(name, email, gitoxide=True)


def request_identity(
    path: pathlib.Path, identity: git_read.CommitIdentity | None = None
) -> tuple[bytes, bytes]:
    """Return the identity a request that writes a commit or a reflog carries.

    The helper takes none from a config file, so it is `verify_git_identity`'s, as bytes.

    Args:
        path: The repository.
        identity: The configured overrides; None has none.

    Returns:
        The name and email.
    """
    name, email = verify_git_identity(path, identity or git_read.CommitIdentity())
    return os.fsencode(name), os.fsencode(email)


def is_git_repo(path: pathlib.Path) -> bool:
    """Return whether the path is inside a git work tree that git can read."""
    return toplevel(path) is not None


def tracked_under(path: pathlib.Path, pathspec: str) -> bool:
    """Return whether the index tracks a path under the pathspec."""
    spec = pathspec.rstrip("/")
    return any(f == spec or f.startswith(f"{spec}/") for f in tracked_files(path))


def is_ignored(path: pathlib.Path, name: str) -> bool:
    """Return whether git would ignore an untracked path of the repository."""
    return not unignored(path, (name,))


def toplevel(path: pathlib.Path) -> pathlib.Path | None:
    """Return the enclosing work tree's root; None outside a readable repo or inside `.git`."""
    try:
        root = helper.run(path, "toplevel", _BYTES)
    except (helper.NotARepository, errors.UnreadableRepositoryError):
        return None
    return pathlib.Path(os.fsdecode(root))


def is_shallow(path: pathlib.Path) -> bool:
    """Return whether the repository's history is cut short, as a shallow clone's is."""
    return helper.run(path, "is_shallow", _FLAG)


def paths_dirty(path: pathlib.Path, rel_paths: tuple[str, ...]) -> bool:
    """Return whether a path-limited commit of these paths would record something."""
    if not rel_paths:
        return False
    named = {p.rstrip("/") for p in rel_paths}
    return any(git_read.excluded(code_path, named) for _, code_path in porcelain_entries(path))


def porcelain_entries(path: pathlib.Path, *, ignored: bool = False) -> list[tuple[str, str]]:
    """Return the status code and repo-relative path of every changed or untracked file."""
    try:
        rows = helper.run(path, "status", _STATUS, ignored=ignored)
    except helper.NotARepository:
        return []
    return [(row.index + row.worktree, os.fsdecode(row.path)) for row in rows]


def head_commit(path: pathlib.Path) -> tuple[str, str]:
    """Return HEAD's sha and branch, reading no file of the worktree."""
    head = helper.run(path, "head", _HEAD)
    referent = os.fsdecode(head.referent) if head.referent is not None else ""
    return head.sha or "", referent.removeprefix("refs/heads/")


def stash_subjects(path: pathlib.Path) -> tuple[tuple[git_read.StashEntry, str], ...]:
    """Return every stash, newest first, with its subject."""
    entries = helper.run(path, "stash_list", _STASHES)
    return tuple(
        (git_read.StashEntry(ref=e.ref, sha=e.sha), e.subject.decode(errors="replace"))
        for e in entries
    )


def branch_exists(path: pathlib.Path, name: str) -> bool:
    """Return whether the local branch exists."""
    return _resolves(path, f"refs/heads/{name}") is not None


def named_ref(path: pathlib.Path, rev: str) -> git_read.NamedRev | None:
    """Return the ref a revision starts from, read once, as git's DWIM names it."""
    name = re.split(r"[~^:]|@\{", rev, maxsplit=1)[0]
    suffix = rev[len(name) :]
    if suffix.startswith("@{") or (suffix and not name):
        return None
    name = name or "HEAD"
    rows = {os.fsdecode(r.name): r for r in _refs(path, None)}
    if name == "HEAD":
        referent = helper.run(path, "head", _HEAD).referent
        candidates = [os.fsdecode(referent)] if referent is not None else []
    else:
        candidates = [
            name if name.startswith("refs/") else f"refs/{name}",
            f"refs/tags/{name}",
            f"refs/heads/{name}",
            f"refs/remotes/{name}",
            f"refs/remotes/{name}/HEAD",
        ]
    ref = next((c for c in candidates if c in rows), None)
    # git names the ref a symbolic ref resolves to, as `rev-parse --symbolic-full-name` does.
    for _ in range(_SYMREF_DEPTH):
        row = rows.get(ref or "")
        if row is None or row.symbolic_target is None:
            break
        ref = os.fsdecode(row.symbolic_target)
    row = rows.get(ref or "")
    if ref is None or row is None or row.oid is None:
        return None
    return git_read.NamedRev(ref, row.oid, suffix)


def valid_branch_name(name: str) -> bool:
    """Return whether the name passes `git check-ref-format --branch`."""
    return helper.run(None, "valid_branch_name", _FLAG, name=os.fsencode(name))


def list_run_branches(path: pathlib.Path) -> tuple[str, ...]:
    """Return the local branches under `agent6/`, sorted."""
    try:
        rows = _refs(path, f"refs/heads/{git_read.BRANCH_PREFIX}")
    except errors.GitError:
        return ()
    return tuple(sorted(os.fsdecode(r.name).removeprefix("refs/heads/") for r in rows))


_CHAIN_HEAD = re.compile(rf"{re.escape(git_read.CHAIN_NS)}/[^/]+/{git_read.CHAIN_KIND}")


def run_ref_tips(path: pathlib.Path) -> dict[str, str]:
    """Return the tip sha of every run branch and chain ref."""
    try:
        rows = [
            *_refs(path, f"refs/heads/{git_read.BRANCH_PREFIX}"),
            *_refs(path, f"{git_read.CHAIN_NS}/"),
        ]
    except errors.GitError:
        return {}
    out: dict[str, str] = {}
    for row in sorted(rows, key=lambda r: r.name):
        ref = os.fsdecode(row.name)
        if row.oid and (ref.startswith("refs/heads/") or _CHAIN_HEAD.fullmatch(ref)):
            out[ref.removeprefix("refs/heads/")] = row.oid
    return out


def merge_commit_for(path: pathlib.Path, ref: str, tip: str) -> str | None:
    """Return the merge commit on `ref` whose second parent is `tip`, or None."""
    try:
        # A merge with `tip` as a parent is not reachable from `tip`: the walk stops there.
        commits = _log(path, [ref], [tip])
    except errors.GitError:
        return None
    return next((c.sha for c in commits if len(c.parents) > 1 and tip in c.parents[1:]), None)


def is_ancestor(path: pathlib.Path, maybe_ancestor: str, ref: str) -> bool:
    """Return whether the first commit is reachable from the second."""
    try:
        sha = helper.run(path, "resolve_commit", _SHA, spec=os.fsencode(maybe_ancestor))
        bases = helper.run(
            path,
            "merge_bases",
            _SHAS,
            one=os.fsencode(maybe_ancestor),
            two=os.fsencode(ref),
        )
    except (helper.NoAnswer, helper.NotARepository):
        return False
    return sha in bases


def branch_tip_sha(path: pathlib.Path, branch: str) -> str | None:
    """Return the sha the branch points at, or None when it does not resolve."""
    return _resolves(path, f"refs/heads/{branch}")


def list_chain_refs(path: pathlib.Path) -> tuple[tuple[str, str], ...]:
    """Return the session id and sha of every chain ref, sorted by id."""
    rows: list[tuple[str, str]] = []
    for row in _refs(path, f"{git_read.CHAIN_NS}/"):
        ref = os.fsdecode(row.name)
        if row.oid and _CHAIN_HEAD.fullmatch(ref):
            rows.append(
                (ref[len(git_read.CHAIN_NS) + 1 : -(len(git_read.CHAIN_KIND) + 1)], row.oid)
            )
    return tuple(sorted(rows))


def session_refs(path: pathlib.Path, session_id: str) -> tuple[str, ...]:
    """Return every hidden ref owned by this session, for record cleanup."""
    prefix = f"{git_read.CHAIN_NS}/{session_id}/"
    return tuple(sorted(os.fsdecode(r.name) for r in _refs(path, prefix)))


def git_common_dir(path: pathlib.Path) -> pathlib.Path:
    """Return the repository's shared `.git` directory, absolute: the main checkout's."""
    return pathlib.Path(os.fsdecode(helper.run(path, "common_dir", _BYTES))).resolve()


def worktree_of_branch(path: pathlib.Path, branch: str) -> pathlib.Path | None:
    """Return the checkout that has the branch checked out, or None when none does."""
    wanted = os.fsencode(f"refs/heads/{branch}")
    for tree in helper.run(path, "list_worktrees", _WORKTREES):
        if tree.branch == wanted:
            return pathlib.Path(os.fsdecode(tree.path))
    return None


def unignored(path: pathlib.Path, candidates: tuple[str, ...]) -> tuple[str, ...]:
    """Return the repo-relative candidates git does not ignore."""
    if not candidates:
        return ()
    kept = helper.run(path, "unignored", _BYTES_LIST, paths=[os.fsencode(c) for c in candidates])
    return _names(kept)


def chain_task_ranges(path: pathlib.Path, base: str | None, tip: str) -> list[tuple[str, str]]:
    """Return the chain's commits grouped into consecutive runs of one task, oldest first."""
    ranges: list[tuple[str, str]] = []
    for commit in reversed(_log(path, [tip], [base] if base else [])):
        task = _trailer(commit.message.decode(errors="replace"), git_read.TASK_TRAILER)
        task = task.split()[0] if task.split() else ""
        if ranges and ranges[-1][0] == task:
            ranges[-1] = (task, commit.sha)
        else:
            ranges.append((task, commit.sha))
    return ranges


def chain_tip(path: pathlib.Path, ref: str) -> str | None:
    """Return the commit sha the ref resolves to, or None when it does not exist."""
    return _resolves(path, f"{ref}^{{commit}}")


_FULL_ID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def object_exists(path: pathlib.Path, rev: str) -> bool:
    """Return whether the repository holds the object named by a ref or a full object id."""
    sha = rev if _FULL_ID.fullmatch(rev) else _resolves(path, rev)
    if sha is None:
        return False
    try:
        return helper.run(path, "object_exists", _FLAG, sha=sha)
    except (helper.NoAnswer, helper.NotARepository):
        return False


def commit_tips(path: pathlib.Path) -> tuple[str, ...]:
    """Return the commits at HEAD and every ref, for clone cleanup."""
    return tuple(helper.run(path, "commit_tips", _SHAS, head=True))


def commit_is_reachable(path: pathlib.Path, rev: str) -> bool:
    """Return whether any ref reaches the commit named by a ref or a full commit id."""
    sha = rev if _FULL_ID.fullmatch(rev) else chain_tip(path, rev)
    if sha is None:
        return False
    try:
        tips = helper.run(path, "commit_tips", _SHAS, head=False)
        return bool(tips) and any(c.sha == sha for c in _log(path, tips))
    except (helper.NoAnswer, helper.NotARepository):
        return False


def gitlinks(path: pathlib.Path, specs: Sequence[str] = (":/",)) -> tuple[str, ...]:
    """Return the nested repositories the index records under the pathspecs."""
    found = helper.run(path, "gitlinks", _BYTES_LIST, specs=[os.fsencode(s) for s in specs])
    return tuple(sorted(_names(found)))


def add_to_index(
    path: pathlib.Path,
    *flags: str,
    specs: Sequence[str] = (":/",),
    exclude: Collection[str] = (),
    env_extra: dict[str, str] | None = None,
) -> None:
    """Stage the pathspecs, recording a nested repository as its gitlink.

    Args:
        path: Any directory of the checkout.
        *flags: The flags of `git add`.
        specs: The pathspecs to add; the whole tree by default.
        exclude: Paths from the repository root left as the index has them, each with
            everything under it.
        env_extra: Refused when it names a variable: the helper stages into the shared index
            only.

    Raises:
        GitError: `env_extra` names a variable.
    """
    if env_extra:
        raise errors.GitError(
            "agent6-gitoxide add_to_index stages into the shared index only, not "
            + ", ".join(sorted(env_extra))
        )
    if not specs:
        return
    helper.run(
        path,
        "add_to_index",
        _NOTHING,
        specs=[os.fsencode(s) for s in specs],
        exclude=[os.fsencode(e) for e in sorted(exclude)],
        flags=list(flags),
    )


def worktree_tree(path: pathlib.Path, seed: str | None, exclude: Collection[str]) -> str:
    """Return the tree sha of the worktree's content, built in memory from the seed."""
    return helper.run(
        path,
        "worktree_tree",
        _SHA,
        seed=None if seed is None else os.fsencode(seed),
        exclude=[os.fsencode(e) for e in sorted(exclude)],
    )


def empty_tree(path: pathlib.Path) -> str:
    """Return the id of the repository's empty tree, the diff base where no commit exists yet."""
    return helper.run(path, "empty_tree", _SHA)


def worktree_matches(path: pathlib.Path, ref: str, paths: Collection[str]) -> bool:
    """Return whether the worktree's content of the paths equals the ref's, ignoring the index."""
    changes = helper.run(path, "worktree_changes", _CHANGES, rev=os.fsencode(ref), untracked=False)
    named = set(paths)
    return not any(
        git_read.excluded(os.fsdecode(name), named)
        for c in changes
        for name in (c.path, c.old_path)
        if name is not None
    )


def tree_sha(path: pathlib.Path, rev: str) -> str:
    """Return the tree sha of a commit-ish."""
    return helper.run(path, "resolve", _SHA, spec=os.fsencode(f"{rev}^{{tree}}"))


def tree_gitlinks(path: pathlib.Path, tree: str) -> dict[str, str]:
    """Return the commit the tree names for each nested repository, by its path."""
    entries = helper.run(path, "tree_entries", _ENTRIES, rev=os.fsencode(tree))
    return {os.fsdecode(e.path or b""): e.oid for e in entries if e.mode == _GITLINK}


def tree_paths(path: pathlib.Path, ref: str) -> frozenset[str]:
    """Return every path in the ref's tree, spelled as `status -z` spells it."""
    if _resolves(path, ref) is None:
        return frozenset()
    entries = helper.run(path, "tree_entries", _ENTRIES, rev=os.fsencode(ref))
    return frozenset(os.fsdecode(e.path or b"") for e in entries)


def index_tree(path: pathlib.Path) -> str:
    """Return the tree id of the staged content without staging the working copy."""
    return helper.run(path, "index_tree", _SHA)


def _name_status(
    path: pathlib.Path, base: str, head: str, *, renames: bool
) -> list[helper.NameStatus]:
    return helper.run(
        path,
        "name_status",
        _NAME_STATUS,
        base=os.fsencode(base),
        head=os.fsencode(head),
        renames=renames,
    )


def tree_diff_paths(path: pathlib.Path, old_tree: str, new_tree: str) -> list[str]:
    """Return the paths whose content differs between two trees, unquoted."""
    return [os.fsdecode(c.path) for c in _name_status(path, old_tree, new_tree, renames=False)]


def commit_count(path: pathlib.Path, base: str, tip: str) -> int | None:
    """Return the number of commits reachable from the tip but not the base."""
    try:
        return len(_log(path, [tip], [base]))
    except errors.GitError:
        return None


def list_run_commits(
    path: pathlib.Path, base_sha: str, run_branch: str
) -> tuple[commit_message.CommitRow, ...]:
    """Return the commits on the run branch since the base, oldest first."""
    try:
        commits = _log(path, [run_branch], [base_sha])
    except errors.GitError:
        return ()
    rows: list[commit_message.CommitRow] = []
    for commit in reversed(commits):
        message = commit.message.decode(errors="replace")
        rows.append(
            commit_message.CommitRow(sha=commit.sha, subject=subject(message), message=message)
        )
    return tuple(rows)


def _status_word(change: helper.NameStatus) -> str:
    """Return git's status column: a rename or copy carries its score, `R087`."""
    if change.status in "RC":
        return f"{change.status}{change.similarity:03d}"
    return change.status


def tree_name_status(
    path: pathlib.Path, old_tree: str, new_tree: str
) -> tuple[tuple[str, str], ...]:
    """Return the status and destination path of each change between two trees."""
    changes = _name_status(path, old_tree, new_tree, renames=True)
    return tuple((_status_word(c), os.fsdecode(c.path)) for c in changes)


def range_name_status(path: pathlib.Path, base: str, head: str) -> tuple[tuple[str, str], ...]:
    """Return the status letter and path of every change in a range, the deriver's squash input."""
    try:
        changes = _name_status(path, base, head, renames=True)
    except errors.GitError:
        return ()
    return tuple((c.status, os.fsdecode(c.path)) for c in changes)


def recent_log(path: pathlib.Path, n: int = 20) -> str:
    """Return the last commits as one-line log text; "" when the log cannot be read."""
    try:
        commits = _log(path, ["HEAD"], limit=n)
    except errors.GitError:
        return ""
    return "".join(f"{c.sha[:7]} {subject(c.message.decode(errors='replace'))}\n" for c in commits)


def read_file_at(path: pathlib.Path, ref: str, name: str) -> str:
    """Return a regular file's text at a git ref, or "" when the tree has no such file."""
    entry = helper.run(path, "tree_entry", _ENTRY, rev=os.fsencode(ref), path=os.fsencode(name))
    if entry is None or entry.mode not in _REGULAR:
        return ""
    data = helper.run(
        path,
        "blob_at",
        _MAYBE_BYTES,
        rev=os.fsencode(ref),
        path=os.fsencode(name),
        max_bytes=_OBJECT_LIMIT,
    )
    return "" if data is None else data.decode(errors="replace")


def tree_entry(path: pathlib.Path, rev: str, name: str) -> str:
    """Return the `<mode> <type> <sha>` of a tree entry, or "" when the tree has no such entry."""
    entry = helper.run(path, "tree_entry", _ENTRY, rev=os.fsencode(rev), path=os.fsencode(name))
    if entry is None:
        return ""
    kind = {_TREE: "tree", _GITLINK: "commit"}.get(entry.mode, "blob")
    return f"{entry.mode:06o} {kind} {entry.oid}"


def tracked_files(path: pathlib.Path) -> tuple[str, ...]:
    """Return the tracked files in git's own order."""
    try:
        return _names(helper.run(path, "tracked_files", _BYTES_LIST))
    except helper.NotARepository:
        return ()


def _patch_text(patch: bytes) -> str:
    return patch.decode(errors="replace")


def diff_since(path: pathlib.Path, base_sha: str, *, exclude: Collection[str] = ()) -> str:
    """Return the worktree's diff against a base, untracked files included as additions."""
    patch = helper.run(
        path,
        "worktree_patch",
        _BYTES,
        rev=os.fsencode(base_sha),
        exclude=[os.fsencode(e) for e in sorted(exclude)],
        untracked=True,
    )
    return _patch_text(patch)


def diff_range(path: pathlib.Path, base_sha: str, ref: str) -> str:
    """Return the diff a committed range introduces."""
    patch = helper.run(path, "patch", _BYTES, base=os.fsencode(base_sha), head=os.fsencode(ref))
    return _patch_text(patch)


def revision_diff(path: pathlib.Path, revisions: str) -> str:
    """Return `git diff <revisions>`: a range's changes, or the working tree's against a commit.

    Args:
        path: The repository.
        revisions: `A..B`, `A...B` or one commit.

    Returns:
        The patch.

    Raises:
        GitError: `A...B` has no merge base, or the helper failed.
    """
    if "..." in revisions:
        one, _, two = revisions.partition("...")
        bases = helper.run(
            path,
            "merge_bases",
            _SHAS,
            one=os.fsencode(one or "HEAD"),
            two=os.fsencode(two or "HEAD"),
        )
        if not bases:
            raise errors.GitError(f"agent6-gitoxide: {revisions}: no merge base")
        return diff_range(path, bases[0], two or "HEAD")
    if ".." in revisions:
        base, _, head = revisions.partition("..")
        return diff_range(path, base or "HEAD", head or "HEAD")
    patch = helper.run(path, "worktree_patch", _BYTES, rev=os.fsencode(revisions), untracked=False)
    return _patch_text(patch)


def commit_diff(
    path: pathlib.Path, sha: str, *, max_chars: int = 16384, check: bool = False
) -> str:
    """Return the patch one commit introduced, without its message.

    Args:
        path: The repository.
        sha: The commit.
        max_chars: The maximum number of decoded characters to return.
        check: Raise on failure so the checkpoint can record the reason.

    Returns:
        The patch text, or an empty string on an unchecked helper failure.

    Raises:
        GitError: The helper failed and `check` is set.
    """
    try:
        patch = helper.run(path, "commit_diff", _BYTES, rev=os.fsencode(sha))
    except errors.GitError:
        if check:
            raise
        return ""
    return _patch_text(patch)[:max_chars]
