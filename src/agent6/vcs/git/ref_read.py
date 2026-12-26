# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read refs, stashes, worktrees and commit history."""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import re
from collections.abc import Collection

from agent6 import errors
from agent6.vcs import backend
from agent6.vcs.git import command as git_command


@dataclasses.dataclass(frozen=True, slots=True)
class StashEntry:
    """One `git stash list` entry.

    Attributes:
        ref: The position at lookup time (`stash@{1}`), for hints only; it shifts the
            moment anyone pushes or drops a stash.
        sha: The immutable commit; anything that mutates restores by it.
    """

    ref: str
    sha: str


def find_stash(path: pathlib.Path, message: str) -> StashEntry | None:
    """Return the newest stash pushed with exactly this message, or None.

    The subject is `On <branch>: MSG`, so `: MSG` anchored at the end matches the whole
    message: child ids are ordinal, so one message can be a prefix of another.

    Args:
        path: The repository.
        message: The stash message.

    Returns:
        The entry, or None.
    """
    return next(
        (entry for entry, subject in stash_subjects(path) if subject.endswith(f": {message}")),
        None,
    )


@backend.routed
def stash_subjects(path: pathlib.Path) -> tuple[tuple[StashEntry, str], ...]:
    """Return every stash, newest first, with its subject.

    Args:
        path: The repository.

    Returns:
        Each entry and its subject; empty when git lists none.
    """
    res = git_command.run(path, "stash", "list", "--format=%gd%x09%H%x09%gs", check=False)
    listed: list[tuple[StashEntry, str]] = []
    for line in res.stdout.splitlines():
        ref, _, rest = line.partition("\t")
        sha, _, subject = rest.partition("\t")
        listed.append((StashEntry(ref=ref, sha=sha), subject))
    return tuple(listed)


@backend.routed
def branch_exists(path: pathlib.Path, name: str) -> bool:
    """Return whether the local branch exists."""
    return git_command.run(
        path, "rev-parse", "--verify", "--quiet", f"refs/heads/{name}", check=False
    ).ok


@dataclasses.dataclass(frozen=True, slots=True)
class NamedRev:
    """A revision that starts from a ref, with the ref read once.

    Attributes:
        ref: The full ref name, such as `refs/heads/main`.
        oid: The object the ref pointed at when read.
        suffix: The rest of the revision, such as `~2`; `oid + suffix` names what it named.
    """

    ref: str
    oid: str
    suffix: str


@backend.routed
def named_ref(path: pathlib.Path, rev: str) -> NamedRev | None:
    """Return the ref a revision starts from, read once.

    The name is the part before a `~`, `^`, `:` or `@{` suffix, which no ref name holds; an
    empty one is HEAD, which names the branch it is on.

    Args:
        path: The repository.
        rev: A revision, such as `main`, `feature~2` or `v1^{commit}`.

    Returns:
        The ref, its object id and the suffix; None when the revision starts from no ref (a
        commit id, a detached HEAD, `:/text`) or takes a reflog or upstream `@{...}` selector.
    """
    name = re.split(r"[~^:]|@\{", rev, maxsplit=1)[0]
    suffix = rev[len(name) :]
    # These select by reflog, upstream or message: the ref's id does not keep their meaning.
    if suffix.startswith("@{") or (suffix and not name):
        return None
    name = name or "HEAD"
    # `--verify` takes one revision and refuses a flag-shaped one.
    full = git_command.run(
        path, "rev-parse", "--verify", "--quiet", "--symbolic-full-name", name, check=False
    )
    ref = full.stdout.strip() if full.ok else ""
    if not ref.startswith("refs/"):
        return None
    target = git_command.run(path, "rev-parse", "--verify", "--quiet", ref, check=False)
    return NamedRev(ref, target.stdout.strip(), suffix) if target.ok else None


@backend.routed
def valid_branch_name(name: str) -> bool:
    """Return whether the name passes `git check-ref-format --branch`.

    A session id becomes a branch and a chain ref; a branch name is the stricter role,
    so this is the one check a session id needs. Run from "/": no repo is involved.

    Args:
        name: The bare name, without `refs/heads/`.

    Returns:
        True when git accepts it as a branch name.
    """
    return git_command.run(pathlib.Path("/"), "check-ref-format", "--branch", name, check=False).ok


@backend.routed
def list_run_branches(path: pathlib.Path) -> tuple[str, ...]:
    """Return the local branches under `agent6/`, sorted."""
    res = git_command.run(
        path, "for-each-ref", "--format=%(refname:short)", "refs/heads/agent6/", check=False
    )
    return tuple(b for b in res.stdout.splitlines() if b.strip())


@backend.routed
def run_ref_tips(path: pathlib.Path) -> dict[str, str]:
    """Return the tip sha of every run branch and chain ref, in one git call.

    A per-row rev-parse would put about 50 subprocesses on the hub's poll.

    Args:
        path: The repository.

    Returns:
        Branch short names and full chain ref names, each to its sha.
    """
    res = git_command.run(
        path,
        "for-each-ref",
        "--format=%(refname) %(objectname)",
        "refs/heads/agent6/",
        "refs/agent6/*/head",
        check=False,
    )
    out: dict[str, str] = {}
    for line in res.stdout.splitlines():
        ref, _, sha = line.partition(" ")
        if ref.startswith("refs/heads/"):
            ref = ref.removeprefix("refs/heads/")
        if ref and sha:
            out[ref] = sha
    return out


@backend.routed
def merge_commit_for(path: pathlib.Path, ref: str, tip: str) -> str | None:
    """Return the merge commit on `ref` whose second parent is `tip`, or None.

    Args:
        path: The repository.
        ref: The ref whose history holds the merge.
        tip: The commit merged in.

    Returns:
        The merge commit's sha, or None when no merge on the ref brought the tip in.
    """
    res = git_command.run(path, "rev-list", "--merges", "--parents", ref, check=False)
    if not res.ok:
        return None
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) > 2 and tip in parts[2:]:
            return parts[0]
    return None


@backend.routed
def is_ancestor(path: pathlib.Path, maybe_ancestor: str, ref: str) -> bool:
    """Return whether the first commit is reachable from the second."""
    return git_command.run(path, "merge-base", "--is-ancestor", maybe_ancestor, ref, check=False).ok


@backend.routed
def merge_base(path: pathlib.Path, one: str, two: str) -> str | None:
    """Return a best common ancestor of two commits.

    Args:
        path: The repository.
        one: A commit.
        two: Another commit.

    Returns:
        The ancestor's sha, or None when the two histories share no commit.

    Raises:
        GitError: git could not read a commit.
    """
    args = ("merge-base", one, two)
    res = git_command.run(path, *args, check=False)
    # `merge-base` exits 1 when there is no common ancestor.
    if res.returncode not in (0, 1):
        error = git_command.failure(
            args, res.returncode, res.stdout, res.stderr, argv=res.argv, cwd=path
        )
        raise error
    return res.stdout.strip() or None


@backend.routed
def branch_tip_sha(path: pathlib.Path, branch: str) -> str | None:
    """Return the sha the branch points at, or None when it does not resolve."""
    res = git_command.run(
        path, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}", check=False
    )
    sha = res.stdout.strip()
    return sha or None


def target_tip(path: pathlib.Path, branch: str) -> str | None:
    """Return the tip a merge into the branch starts from.

    Args:
        path: The repository.
        branch: The target branch.

    Returns:
        The sha; "" for a branch with no commit that a checkout is on, which a merge creates;
        None for any other missing branch, which takes no merge.
    """
    if (tip := branch_tip_sha(path, branch)) is not None:
        return tip
    return "" if worktree_of_branch(path, branch) is not None else None


def stamp_covers_tips(merged_tip: str, tips: Collection[str]) -> bool:
    """Return whether a checkout stamp covers the run refs, including a stamp without a tip."""
    return not merged_tip or not tips or merged_tip in tips


def merge_stamp_holds(
    path: pathlib.Path, session_id: str, run_branch: str, merged_tip: str
) -> bool:
    """Return whether a run's merged stamp still describes everything it committed.

    A resumed run keeps committing under a prior execution's stamp; the claim holds
    while the stamp's tip is the chain's or the run branch's. A gone chain and branch,
    unreadable git, or a stamp with no tip keeps the claim. Every surface reads this.

    Args:
        path: The repository.
        session_id: The run's session.
        run_branch: The run's visible branch.
        merged_tip: The tip the stamp recorded; "" keeps the claim.

    Returns:
        Whether the claim holds.
    """
    if not merged_tip:
        return True
    tips: set[str] = set()
    with contextlib.suppress(errors.GitError):
        chain = chain_tip(path, chain_ref_for(session_id)) if session_id else None
        branch = branch_tip_sha(path, run_branch) if run_branch else None
        tips = {t for t in (chain, branch) if t}
    return stamp_covers_tips(merged_tip, tips)


CHAIN_NS = "refs/agent6"

CHAIN_KIND = "head"


def machine_chain_ref_for(machine_id: str) -> str:
    """Return the chain ref a machine's states continue from."""
    return chain_ref_for(f"machine-{machine_id}")


# Every visible agent6 branch: a run's `agent6/<id>`, a machine's `agent6/machine-<id>`.
BRANCH_PREFIX = "agent6/"


def run_branch_for(session_id: str) -> str:
    """Return the visible branch a run's chain advances under `[git].branch_per_run`."""
    return f"{BRANCH_PREFIX}{session_id}"


def machine_branch_for(machine_id: str) -> str:
    """Return the visible branch a machine's `mode="run"` states advance."""
    return f"{BRANCH_PREFIX}machine-{machine_id}"


def chain_ref_for(session_id: str) -> str:
    """Return the ref holding a session's commit chain, `refs/agent6/<id>/head`.

    The id is a namespace, not the ref: git resolves `refs/<name>` before
    `refs/heads/<name>`, so a ref at `refs/agent6/<id>` would make the visible branch's
    short name ambiguous. The kind under the id follows `refs/pull/<n>/head`.

    Args:
        session_id: The ref's `<id>`.

    Returns:
        The full ref name.
    """
    return f"{CHAIN_NS}/{session_id}/{CHAIN_KIND}"


@backend.routed
def list_chain_refs(path: pathlib.Path) -> tuple[tuple[str, str], ...]:
    """Return the session id and sha of every chain ref, sorted by id.

    Globbed on the kind, so another per-session ref beside it is not read as a chain.

    Args:
        path: The repository.

    Returns:
        The (session id, sha) pairs.
    """
    pattern = f"{CHAIN_NS}/*/{CHAIN_KIND}"
    out = git_command.run(
        path, "for-each-ref", "--format=%(refname)%00%(objectname)", pattern
    ).stdout
    rows: list[tuple[str, str]] = []
    for line in out.splitlines():
        ref, _, sha = line.partition("\x00")
        if sha and ref.startswith(f"{CHAIN_NS}/") and ref.endswith(f"/{CHAIN_KIND}"):
            rows.append((ref[len(CHAIN_NS) + 1 : -(len(CHAIN_KIND) + 1)], sha))
    return tuple(sorted(rows))


def review_snapshot_ref_for(session_id: str, base_tree: str, head_tree: str) -> str:
    """Return the session-owned anchor for one immutable review comparison."""
    return f"{CHAIN_NS}/{session_id}/review/{base_tree}-{head_tree}"


@backend.routed
def session_refs(path: pathlib.Path, session_id: str) -> tuple[str, ...]:
    """Return every hidden ref owned by this session, for record cleanup."""
    prefix = f"{CHAIN_NS}/{session_id}/"
    out = git_command.run(path, "for-each-ref", "--format=%(refname)", prefix).stdout
    return tuple(sorted(ref for ref in out.splitlines() if ref.startswith(prefix)))


@backend.routed
def git_common_dir(path: pathlib.Path) -> pathlib.Path:
    """Return the repository's shared `.git` directory, absolute: the main checkout's."""
    out = git_command.run(
        path, "rev-parse", "--path-format=absolute", "--git-common-dir"
    ).stdout.strip()
    return pathlib.Path(out).resolve()


@backend.routed
def worktree_of_branch(path: pathlib.Path, branch: str) -> pathlib.Path | None:
    """Return the checkout that has the branch checked out, or None when none does."""
    out = git_command.run(path, "worktree", "list", "--porcelain").stdout
    where: pathlib.Path | None = None
    for line in out.splitlines():
        if line.startswith("worktree "):
            where = pathlib.Path(line[len("worktree ") :])
        elif line == f"branch refs/heads/{branch}" and where is not None:
            return where
    return None


# The trailer a checkpoint carries to name the task graph subtask it worked on.
TASK_TRAILER = "Agent6-Task"


@backend.routed
def chain_task_ranges(path: pathlib.Path, base: str | None, tip: str) -> list[tuple[str, str]]:
    """Return the chain's commits grouped into consecutive runs of one task, oldest first.

    A checkpoint names the subtask it worked on in its `Agent6-Task` trailer; a commit
    without one belongs to the run's root task, "". A task worked on in two separate
    stretches gives two ranges.

    Args:
        path: The repository.
        base: The commit the chain starts from, left out; None reads the whole history.
        tip: The chain's tip.

    Returns:
        One (task id, last commit of the range) pair per range.
    """
    span = f"{base}..{tip}" if base else tip
    out = git_command.run(
        path,
        "log",
        "--reverse",
        f"--format=%H %(trailers:key={TASK_TRAILER},valueonly,separator=%x20)",
        span,
    ).stdout
    ranges: list[tuple[str, str]] = []
    for line in out.splitlines():
        sha, _, rest = line.strip().partition(" ")
        if not sha:
            continue
        task = rest.split()[0] if rest.split() else ""
        if ranges and ranges[-1][0] == task:
            ranges[-1] = (task, sha)
        else:
            ranges.append((task, sha))
    return ranges


@backend.routed
def chain_tip(path: pathlib.Path, ref: str) -> str | None:
    """Return the commit sha the ref resolves to, or None when it does not exist."""
    res = git_command.run(
        path, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False
    )
    sha = res.stdout.strip()
    return sha if res.returncode == 0 and sha else None


@backend.routed
def object_exists(path: pathlib.Path, rev: str) -> bool:
    """Return whether the repository holds the object named by a ref or a full object id."""
    return git_command.run(path, "cat-file", "-e", "--", rev, check=False).ok


@backend.routed
def commit_tips(path: pathlib.Path) -> tuple[str, ...]:
    """Return the commits at HEAD and every ref, for clone cleanup.

    Args:
        path: The clone to inspect.

    Returns:
        The commit ids at its tips.

    Raises:
        GitError: Git could not enumerate the tips.
    """
    result = git_command.run(path, "rev-list", "--no-walk", "--all", "HEAD")
    return tuple(result.stdout.splitlines())


@backend.routed
def commit_is_reachable(path: pathlib.Path, rev: str) -> bool:
    """Return whether any ref reaches the commit named by a ref or a full commit id.

    Existence is a different question: a loose commit no ref reaches is one `git gc`
    from gone, and a sweep deleting the last copy of work asks this one.

    Args:
        path: The repository.
        rev: The commit to check.

    Returns:
        True when a ref contains it; False also for a commit the repository lacks.
    """
    res = git_command.run(
        path, "for-each-ref", "--contains", rev, "--count=1", "--format=%(refname)", check=False
    )
    return res.ok and bool(res.stdout.strip())
