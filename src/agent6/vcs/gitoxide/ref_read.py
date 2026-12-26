# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The twins of `agent6.vcs.git.ref_read` read refs and history through the helper."""

from __future__ import annotations

import os
import pathlib
import re

import pydantic

from agent6 import errors
from agent6.vcs.git import ref_read as git_ref_read
from agent6.vcs.gitoxide import helper
from agent6.vcs.gitoxide import read as gitoxide_read

REFS = pydantic.TypeAdapter(list[helper.Ref])
STASHES = pydantic.TypeAdapter(list[helper.StashEntry])
WORKTREES = pydantic.TypeAdapter(list[helper.Worktree])

# git's own bound on a chain of symbolic refs.
SYMREF_DEPTH = 5


def refs(path: pathlib.Path, prefix: str | None) -> list[helper.Ref]:
    """Return the refs under the prefix, or every ref for None; the helper aborts on ""."""
    return helper.run(path, "refs", REFS, prefix=None if prefix is None else os.fsencode(prefix))


def trailer(message: str, key: str) -> str:
    """Return the first value of a trailer in the message's last paragraph, or ""."""
    last = message.strip().rsplit("\n\n", 1)[-1]
    for line in last.splitlines():
        name, sep, value = line.partition(":")
        if sep and name.strip().lower() == key.lower():
            return value.strip()
    return ""


def stash_subjects(path: pathlib.Path) -> tuple[tuple[git_ref_read.StashEntry, str], ...]:
    """Return every stash, newest first, with its subject."""
    entries = helper.run(path, "stash_list", STASHES)
    return tuple(
        (git_ref_read.StashEntry(ref=e.ref, sha=e.sha), e.subject.decode(errors="replace"))
        for e in entries
    )


def branch_exists(path: pathlib.Path, name: str) -> bool:
    """Return whether the local branch exists."""
    return gitoxide_read._resolves(path, f"refs/heads/{name}") is not None


def named_ref(path: pathlib.Path, rev: str) -> git_ref_read.NamedRev | None:
    """Return the ref a revision starts from, read once, as git's DWIM names it."""
    name = re.split(r"[~^:]|@\{", rev, maxsplit=1)[0]
    suffix = rev[len(name) :]
    if suffix.startswith("@{") or (suffix and not name):
        return None
    name = name or "HEAD"
    rows = {os.fsdecode(r.name): r for r in refs(path, None)}
    if name == "HEAD":
        referent = helper.run(path, "head", gitoxide_read._HEAD).referent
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
    for _ in range(SYMREF_DEPTH):
        row = rows.get(ref or "")
        if row is None or row.symbolic_target is None:
            break
        ref = os.fsdecode(row.symbolic_target)
    row = rows.get(ref or "")
    if ref is None or row is None or row.oid is None:
        return None
    return git_ref_read.NamedRev(ref, row.oid, suffix)


def valid_branch_name(name: str) -> bool:
    """Return whether the name passes `git check-ref-format --branch`."""
    return helper.run(None, "valid_branch_name", gitoxide_read._FLAG, name=os.fsencode(name))


def list_run_branches(path: pathlib.Path) -> tuple[str, ...]:
    """Return the local branches under `agent6/`, sorted."""
    try:
        rows = refs(path, f"refs/heads/{git_ref_read.BRANCH_PREFIX}")
    except errors.GitError:
        return ()
    return tuple(sorted(os.fsdecode(r.name).removeprefix("refs/heads/") for r in rows))


CHAIN_HEAD = re.compile(rf"{re.escape(git_ref_read.CHAIN_NS)}/[^/]+/{git_ref_read.CHAIN_KIND}")


def run_ref_tips(path: pathlib.Path) -> dict[str, str]:
    """Return the tip sha of every run branch and chain ref."""
    try:
        rows = [
            *refs(path, f"refs/heads/{git_ref_read.BRANCH_PREFIX}"),
            *refs(path, f"{git_ref_read.CHAIN_NS}/"),
        ]
    except errors.GitError:
        return {}
    out: dict[str, str] = {}
    for row in sorted(rows, key=lambda r: r.name):
        ref = os.fsdecode(row.name)
        if row.oid and (ref.startswith("refs/heads/") or CHAIN_HEAD.fullmatch(ref)):
            out[ref.removeprefix("refs/heads/")] = row.oid
    return out


def merge_commit_for(path: pathlib.Path, ref: str, tip: str) -> str | None:
    """Return the merge commit on `ref` whose second parent is `tip`, or None."""
    try:
        # A merge with `tip` as a parent is not reachable from `tip`: the walk stops there.
        commits = gitoxide_read._log(path, [ref], [tip])
    except errors.GitError:
        return None
    return next((c.sha for c in commits if len(c.parents) > 1 and tip in c.parents[1:]), None)


def is_ancestor(path: pathlib.Path, maybe_ancestor: str, ref: str) -> bool:
    """Return whether the first commit is reachable from the second."""
    try:
        sha = helper.run(
            path, "resolve_commit", gitoxide_read._SHA, spec=os.fsencode(maybe_ancestor)
        )
        bases = helper.run(
            path,
            "merge_bases",
            gitoxide_read._SHAS,
            one=os.fsencode(maybe_ancestor),
            two=os.fsencode(ref),
        )
    except (helper.NoAnswer, helper.NotARepository):
        return False
    return sha in bases


def merge_base(path: pathlib.Path, one: str, two: str) -> str | None:
    """Return a best common ancestor of two commits, or None when they share none."""
    bases = helper.run(
        path, "merge_bases", gitoxide_read._SHAS, one=os.fsencode(one), two=os.fsencode(two)
    )
    return bases[0] if bases else None


def branch_tip_sha(path: pathlib.Path, branch: str) -> str | None:
    """Return the sha the branch points at, or None when it does not resolve."""
    return gitoxide_read._resolves(path, f"refs/heads/{branch}")


def list_chain_refs(path: pathlib.Path) -> tuple[tuple[str, str], ...]:
    """Return the session id and sha of every chain ref, sorted by id."""
    rows: list[tuple[str, str]] = []
    for row in refs(path, f"{git_ref_read.CHAIN_NS}/"):
        ref = os.fsdecode(row.name)
        if row.oid and CHAIN_HEAD.fullmatch(ref):
            rows.append(
                (ref[len(git_ref_read.CHAIN_NS) + 1 : -(len(git_ref_read.CHAIN_KIND) + 1)], row.oid)
            )
    return tuple(sorted(rows))


def session_refs(path: pathlib.Path, session_id: str) -> tuple[str, ...]:
    """Return every hidden ref owned by this session, for record cleanup."""
    prefix = f"{git_ref_read.CHAIN_NS}/{session_id}/"
    return tuple(sorted(os.fsdecode(r.name) for r in refs(path, prefix)))


def git_common_dir(path: pathlib.Path) -> pathlib.Path:
    """Return the repository's shared `.git` directory, absolute: the main checkout's."""
    return pathlib.Path(os.fsdecode(helper.run(path, "common_dir", gitoxide_read._BYTES))).resolve()


def worktree_of_branch(path: pathlib.Path, branch: str) -> pathlib.Path | None:
    """Return the checkout that has the branch checked out, or None when none does."""
    wanted = os.fsencode(f"refs/heads/{branch}")
    for tree in helper.run(path, "list_worktrees", WORKTREES):
        if tree.branch == wanted:
            return pathlib.Path(os.fsdecode(tree.path))
    return None


def chain_task_ranges(path: pathlib.Path, base: str | None, tip: str) -> list[tuple[str, str]]:
    """Return the chain's commits grouped into consecutive runs of one task, oldest first."""
    ranges: list[tuple[str, str]] = []
    for commit in reversed(gitoxide_read._log_since(path, base, tip)):
        task = trailer(commit.message.decode(errors="replace"), git_ref_read.TASK_TRAILER)
        task = task.split()[0] if task.split() else ""
        if ranges and ranges[-1][0] == task:
            ranges[-1] = (task, commit.sha)
        else:
            ranges.append((task, commit.sha))
    return ranges


def chain_tip(path: pathlib.Path, ref: str) -> str | None:
    """Return the commit sha the ref resolves to, or None when it does not exist."""
    return gitoxide_read._resolves(path, f"{ref}^{{commit}}")


FULL_ID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def object_exists(path: pathlib.Path, rev: str) -> bool:
    """Return whether the repository holds the object named by a ref or a full object id."""
    sha = rev if FULL_ID.fullmatch(rev) else gitoxide_read._resolves(path, rev)
    if sha is None:
        return False
    try:
        return helper.run(path, "object_exists", gitoxide_read._FLAG, sha=sha)
    except (helper.NoAnswer, helper.NotARepository):
        return False


def commit_tips(path: pathlib.Path) -> tuple[str, ...]:
    """Return the commits at HEAD and every ref, for clone cleanup."""
    return tuple(helper.run(path, "commit_tips", gitoxide_read._SHAS, head=True))


def commit_is_reachable(path: pathlib.Path, rev: str) -> bool:
    """Return whether any ref reaches the commit named by a ref or a full commit id."""
    sha = rev if FULL_ID.fullmatch(rev) else chain_tip(path, rev)
    if sha is None:
        return False
    try:
        tips = helper.run(path, "commit_tips", gitoxide_read._SHAS, head=False)
        return bool(tips) and any(c.sha == sha for c in gitoxide_read._log(path, tips))
    except (helper.NoAnswer, helper.NotARepository):
        return False
