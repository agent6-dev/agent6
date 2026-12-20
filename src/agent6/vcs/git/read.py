# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read git status, refs, trees and diffs without changing the shared index or refs."""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pathlib
import re
import shutil
import tempfile
from collections.abc import Collection, Sequence

from agent6 import errors, paths
from agent6.vcs import backend, commit_message
from agent6.vcs.git import command as git_command

# A name handed to git as a pathspec is the file, never a glob: `a*.txt` matches only itself.
LITERAL_PATHSPECS = {"GIT_LITERAL_PATHSPECS": "1"}


@dataclasses.dataclass(frozen=True, slots=True)
class GitStatus:
    """The worktree against HEAD.

    Attributes:
        branch: The checked-out branch; "" when HEAD is detached.
        head_sha: HEAD's sha; "" on an unborn branch.
        is_clean: No tracked file is modified and no untracked file exists outside the
            caller's exclude set.
        untracked_count: Untracked files outside the exclude set.
        modified_count: Tracked files with uncommitted changes, the operator's work a
            start gate reads.
    """

    branch: str
    head_sha: str
    is_clean: bool
    untracked_count: int
    modified_count: int


@dataclasses.dataclass(frozen=True, slots=True)
class CommitIdentity:
    """The identity and provenance trailer a run's commits carry.

    Attributes:
        name: The `[git.commit]` name override; None lets git's own config decide.
        email: The `[git.commit]` email override; None lets git's own config decide.
        trailer: A rendered trailer line, appended once per commit.
    """

    name: str | None = None
    email: str | None = None
    trailer: str | None = None


@backend.routed
def verify_git_identity(path: pathlib.Path, identity: CommitIdentity) -> tuple[str, str]:
    """Resolve the author identity future commits use.

    Per field, the `[git.commit]` override wins, then the `GIT_COMMITTER_*` variables git
    itself would use, then the repo's `git config`. A silently auto-generated identity is
    noticed weeks later in `git log`, so an empty field refuses.

    Args:
        path: The repository.
        identity: The configured overrides.

    Returns:
        The name and email.

    Raises:
        GitError: Either field is empty after both sources.
    """
    name = (
        identity.name
        or os.environ.get("GIT_COMMITTER_NAME", "").strip()
        or git_command.run(path, "config", "user.name", check=False).stdout.strip()
    )
    email = (
        identity.email
        or os.environ.get("GIT_COMMITTER_EMAIL", "").strip()
        or git_command.run(path, "config", "user.email", check=False).stdout.strip()
    )
    return checked_identity(name, email)


def checked_identity(name: str, email: str, *, gitoxide: bool = False) -> tuple[str, str]:
    """Refuse missing fields with advice that also works for a fresh clone.

    Args:
        name: The resolved name.
        email: The resolved email.
        gitoxide: The helper reads no global git config.

    Returns:
        The name and email.

    Raises:
        GitError: Either field is empty.
    """
    missing = [key for key, value in (("user.name", name), ("user.email", email)) if not value]
    if missing:
        note = (
            ' Under git.backend = "gitoxide" agent6 reads no global git config.'
            " Set GIT_COMMITTER_NAME and GIT_COMMITTER_EMAIL before starting agent6."
            if gitoxide
            else ""
        )
        raise errors.GitError(
            f"Git identity not configured: missing {' and '.join(missing)}.{note}"
            " For commits and new child clones, set name and email under [git.commit]"
            " in your agent6 config."
        )
    return name, email


@backend.routed
def is_git_repo(path: pathlib.Path) -> bool:
    """Return whether the path is inside a git work tree that git can read."""
    try:
        res = git_command.run(path, "rev-parse", "--is-inside-work-tree", check=False)
    except errors.UnreadableRepositoryError:
        return False  # a `.git` file that names no git dir, a config git cannot parse
    return res.ok and res.stdout.strip() == "true"


def pack_exclusion_error(path: pathlib.Path) -> str | None:
    """Check that a workspace pack is untracked and its manifest would be ignored.

    Args:
        path: The project root.

    Returns:
        The refusal with the tracking or ignore-rule correction, or None.

    Raises:
        GitError: Git cannot inspect the repository.
    """
    if tracked_under(path, ".agent6"):
        return f"{path / '.agent6'}: tracked paths must be removed from git's index before packing."
    if not pack_is_ignored(path):
        return (
            f"{path / '.agent6/pack.json'} is not ignored: a rule un-ignores it (such as"
            " !.agent6/ in a .gitignore). `git check-ignore -v --no-index .agent6/pack.json`"
            " names the rule; remove it to pack."
        )
    return None


@backend.routed
def tracked_under(path: pathlib.Path, pathspec: str) -> bool:
    """Return whether the index tracks a path under the pathspec.

    Args:
        path: The repository.
        pathspec: What `git ls-files` matches.

    Returns:
        True when git lists at least one tracked path.

    Raises:
        GitError: git could not list the index.
    """
    return bool(git_command.run(path, "ls-files", "-z", "--", pathspec).stdout)


def pack_is_ignored(path: pathlib.Path) -> bool:
    """Return whether git would ignore a workspace pack's manifest.

    Args:
        path: The project root.

    Returns:
        Git's decision over every ignore source: `.gitignore` files, the repository's own
        exclude file and the user's global one.

    Raises:
        GitError: Git cannot inspect the repository.
    """
    return is_ignored(path, ".agent6/pack.json")


@backend.routed
def is_ignored(path: pathlib.Path, name: str) -> bool:
    """Return whether git would ignore an untracked path of the repository.

    Args:
        path: The repository.
        name: The path, relative to the repository root.

    Returns:
        Git's decision over every ignore source: `.gitignore` files, the repository's own
        exclude file and the user's global one.

    Raises:
        GitError: Git cannot inspect the repository.
    """
    args = ("check-ignore", "-q", "--", name)
    result = git_command.run(path, *args, check=False)
    if result.returncode not in (0, 1):
        error = git_command.failure(
            args, result.returncode, result.stdout, result.stderr, argv=result.argv, cwd=path
        )
        raise error
    return result.ok


@backend.routed
def toplevel(path: pathlib.Path) -> pathlib.Path | None:
    """Return the enclosing work tree's root; None outside a readable repo or inside `.git`."""
    try:
        res = git_command.run(path, "rev-parse", "--show-toplevel", check=False)
    except errors.UnreadableRepositoryError:
        return None
    if not res.ok:
        return None
    text = res.stdout.strip()
    return pathlib.Path(text) if text else None


@backend.routed
def is_shallow(path: pathlib.Path) -> bool:
    """Return whether the repository's history is cut short, as a shallow clone's is."""
    return git_command.run(path, "rev-parse", "--is-shallow-repository").stdout.strip() == "true"


@backend.routed
def paths_dirty(path: pathlib.Path, rel_paths: tuple[str, ...]) -> bool:
    """Return whether a path-limited commit of these paths would record something.

    Args:
        path: The repository.
        rel_paths: Repo-relative paths.

    Returns:
        True when any path is untracked, modified or staged; dirt elsewhere is ignored.

    Raises:
        GitError: git could not read the paths.
    """
    if not rel_paths:
        return False
    res = git_command.run(
        path, "status", "--porcelain", "--", *rel_paths, env_extra=LITERAL_PATHSPECS
    )
    return bool(res.stdout.strip())


@backend.routed
def porcelain_entries(path: pathlib.Path, *, ignored: bool = False) -> list[tuple[str, str]]:
    """Return the status code and repo-relative path of every changed or untracked file.

    NUL-separated, so any filename round-trips; a rename's source path is skipped.

    Args:
        path: The repository.
        ignored: Include Git's matching ignored entries, from every exclude source.

    Returns:
        The (code, path) pairs, including ignored directories when requested; none where
        git finds no work tree.

    Raises:
        GitError: git could not read the worktree.
    """
    args = (
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
        *(("--ignored=matching",) if ignored else ()),
    )
    argv, returncode, stdout, stderr = git_command.spawn(
        path, args, {"GIT_OPTIONAL_LOCKS": "0"}, None
    )
    # A filter command's stderr can say anything: whether a work tree is there decides.
    if returncode == 128 and toplevel(path) is None:
        return []
    if returncode != 0:
        error = git_command.failure(
            args,
            returncode,
            stdout.decode(errors="replace"),
            stderr.decode(errors="replace"),
            argv=argv,
            cwd=path,
        )
        raise error
    fields = os.fsdecode(stdout).split("\0")
    out: list[tuple[str, str]] = []
    i = 0
    while i < len(fields):
        entry = fields[i]
        i += 1
        if len(entry) < 4:
            continue
        code, rel = entry[:2], entry[3:]
        out.append((code, rel))
        if code[0] in "RC":
            i += 1
    return out


def modified_paths(path: pathlib.Path) -> list[str]:
    """Return the tracked files with uncommitted changes; untracked ones are never listed."""
    return [rel for code, rel in porcelain_entries(path) if code != "??"]


def excluded(rel: str, exclude: Collection[str]) -> bool:
    """Return whether the path, or a directory above it, is in the exclude set.

    Args:
        rel: A repo-relative path; a directory may end in a slash, as `status` prints one.
        exclude: Repo-relative paths, each covering everything under it.

    Returns:
        True when the path or one of its ancestors is listed.
    """
    rel = rel.rstrip("/")
    while rel:
        if rel in exclude:
            return True
        rel = rel.rpartition("/")[0]
    return False


def hidden_in_repo(path: pathlib.Path, hide: Collection[str]) -> frozenset[str]:
    """Return hidden paths inside the repository, including workspace packs, repo-relative.

    Args:
        path: Any directory of the repository.
        hide: The entries, absolute paths.

    Returns:
        The repo-relative paths; an entry outside the repository, or the repository itself,
        is left out.
    """
    root = pathlib.Path(os.path.realpath(toplevel(path) or path))
    inside: set[str] = set()
    for entry in paths.hidden_paths(pathlib.Path(p) for p in hide):
        real = pathlib.Path(os.path.realpath(entry))
        if real != root and real.is_relative_to(root):
            inside.add(real.relative_to(root).as_posix())
    return frozenset(inside)


def untracked_paths(path: pathlib.Path) -> frozenset[str]:
    """Return every untracked, non-ignored file, repo-relative.

    Taken once at run start as `untracked_at_start`: those files are the operator's,
    so chain commits and dirty checks leave them out.

    Args:
        path: The repository.

    Returns:
        The paths; empty outside a repo.
    """
    return frozenset(rel for code, rel in porcelain_entries(path) if code == "??")


@backend.routed
def head_commit(path: pathlib.Path) -> tuple[str, str]:
    """Return HEAD's sha and branch, reading no file of the worktree.

    Args:
        path: The repository.

    Returns:
        The sha, "" on an unborn branch, and the branch, "" on a detached HEAD.

    Raises:
        GitError: git could not read HEAD, or HEAD names a commit git cannot read.
    """
    # `branch --show-current` names an unborn branch and prints nothing on a detached HEAD.
    branch = git_command.run(path, "branch", "--show-current").stdout.strip()
    args = ("rev-parse", "--verify", "--quiet", "HEAD^{commit}")
    res = git_command.run(path, *args, check=False)
    # `--verify --quiet` exits 1, silently, when HEAD names no commit or one git cannot read.
    if res.returncode not in (0, 1):
        error = git_command.failure(
            args, res.returncode, res.stdout, res.stderr, argv=res.argv, cwd=path
        )
        raise error
    if res.ok:
        return res.stdout.strip(), branch
    # Unpeeled, HEAD verifies when its ref exists, whatever the object it names.
    unpeeled = ("rev-parse", "--verify", "--quiet", "HEAD")
    named = git_command.run(path, *unpeeled, check=False)
    if named.returncode == 1:
        return "", branch
    error = (
        errors.GitError(f"HEAD names {named.stdout.strip()}, which git cannot read as a commit")
        if named.ok
        else git_command.failure(
            unpeeled, named.returncode, named.stdout, named.stderr, argv=named.argv, cwd=path
        )
    )
    raise error


def status(path: pathlib.Path, *, exclude: Collection[str] = ()) -> GitStatus:
    """Return the worktree's status against HEAD.

    Args:
        path: The repository.
        exclude: Repo-relative paths not counted, untracked or changed, each with everything
            under it: a run's `untracked_at_start` and its hidden paths.

    Returns:
        The status.

    Raises:
        GitError: The path is not a git repository, or git could not read the worktree.
    """
    if not is_git_repo(path):
        raise errors.GitError(f"Not a git repository: {path}")
    head_sha, branch = head_commit(path)
    untracked = 0
    modified = 0
    for code, rel in porcelain_entries(path):
        if excluded(rel, exclude):
            continue
        if code == "??":
            untracked += 1
        else:
            modified += 1
    return GitStatus(
        branch=branch,
        head_sha=head_sha,
        is_clean=(untracked == 0 and modified == 0),
        untracked_count=untracked,
        modified_count=modified,
    )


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
def branch_tip_sha(path: pathlib.Path, branch: str) -> str | None:
    """Return the sha the branch points at, or None when it does not resolve."""
    res = git_command.run(
        path, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}", check=False
    )
    sha = res.stdout.strip()
    return sha or None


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


@backend.routed
def unignored(path: pathlib.Path, candidates: tuple[str, ...]) -> tuple[str, ...]:
    """Return the repo-relative candidates git does not ignore.

    Args:
        path: The repository.
        candidates: Repo-relative paths.

    Returns:
        The candidates not matched by an ignore rule, in their given order.

    Raises:
        GitError: git could not read the ignore rules.
    """
    if not candidates:
        return ()
    # check-ignore prints the ignored inputs and exits 1 when none match.
    # The names go in on stdin, so one a model wrote never reaches the argv. check-ignore
    # refuses `--literal-pathspecs`; a leading `./` keeps a name like `:(glob)x` a name.
    args = ("check-ignore", "-z", "--stdin")
    names = "\0".join(f"./{c}" for c in candidates)
    argv, returncode, stdout, stderr = git_command.spawn(path, args, None, names)
    if returncode not in (0, 1):
        error = git_command.failure(
            args,
            returncode,
            stdout.decode(errors="replace"),
            stderr.decode(errors="replace"),
            argv=argv,
            cwd=path,
        )
        raise error
    ignored = {name.removeprefix("./") for name in os.fsdecode(stdout).split("\0")}
    return tuple(c for c in candidates if c not in ignored)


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
def object_exists(path: pathlib.Path, sha: str) -> bool:
    """Return whether the repository holds the object (a commit, tree or blob id).

    Args:
        path: The repository.
        sha: The object id.

    Returns:
        True when `git cat-file -e` finds it.
    """
    return git_command.run(path, "cat-file", "-e", sha, check=False).returncode == 0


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
def commit_is_reachable(path: pathlib.Path, sha: str) -> bool:
    """Return whether any ref reaches the commit.

    Existence is a different question: a loose commit no ref reaches is one `git gc`
    from gone, and a sweep deleting the last copy of work asks this one.

    Args:
        path: The repository.
        sha: The commit.

    Returns:
        True when a ref contains it; False also for a commit the repository lacks.
    """
    res = git_command.run(
        path, "for-each-ref", "--contains", sha, "--count=1", "--format=%(refname)", check=False
    )
    return res.ok and bool(res.stdout.strip())


@backend.routed
def gitlinks(path: pathlib.Path, specs: Sequence[str] = (":/",)) -> tuple[str, ...]:
    """Return the nested repositories the index records under the pathspecs.

    Args:
        path: Any directory of the checkout.
        specs: The pathspecs; the whole tree by default.

    Returns:
        The gitlinks' paths from the repository root, sorted.

    Raises:
        GitError: git could not list the index.
    """
    links, _ = _nested_repositories(path, specs)
    return links


def _nested_repositories(
    path: pathlib.Path, specs: Sequence[str], env_extra: dict[str, str] | None = None
) -> tuple[tuple[str, ...], list[str]]:
    """List gitlinks and, for automatic staging, untracked nested repositories.

    Args:
        path: Any directory of the checkout.
        specs: The pathspecs.
        env_extra: Environment entries, the index to read among them.

    Returns:
        The sorted gitlinks and the untracked repositories, relative to the root.

    Raises:
        GitError: git could not list the index.
    """
    automatic = env_extra is not None and "GIT_INDEX_FILE" in env_extra
    others = ("--others", "--exclude-standard") if automatic else ()
    entries = git_command.nul_fields(
        path,
        "ls-files",
        "--cached",
        "--stage",
        "--full-name",
        "-t",
        "-z",
        *others,
        "--",
        *specs,
        env_extra=env_extra,
    )
    # Without --directory, only untracked repositories end in a slash.
    links: set[str] = set()
    untracked: list[str] = []
    for entry in entries:
        tag, _, value = entry.partition(" ")
        if tag == "?":
            if value.endswith("/"):
                untracked.append(value[:-1])
        elif value.startswith("160000 "):
            links.add(value.partition("\t")[2])
    return tuple(sorted(links)), untracked


# The line `git add` prints, at exit status 1, above the ignored paths its pathspecs name.
_IGNORED_NOTICE = "The following paths are ignored by one of your .gitignore files:\n"


@backend.routed
def add_to_index(
    path: pathlib.Path,
    *flags: str,
    specs: Sequence[str] = (":/",),
    exclude: Collection[str] = (),
    env_extra: dict[str, str] | None = None,
) -> None:
    """Run `git add` over the pathspecs, running nothing inside a nested repository.

    `git add` runs `git status` inside each gitlink it visits, under that repository's own
    config, and has no switch for it. A pathspec leaves each gitlink out, and `update-index`
    records the commit it is at, which git reads in process. git has no pathspec that leaves
    a path out in silence: it names each ignored path at or above one and exits 1, the add
    done, which passes where it names nothing else.

    Args:
        path: Any directory of the checkout.
        *flags: The flags of `git add`.
        specs: The pathspecs to add; the whole tree by default.
        exclude: Paths from the repository root left as the index has them, each with
            everything under it.
        env_extra: Environment entries, the index to write among them; None writes the
            shared index.

    Raises:
        GitError: git could not list the index, add or record.
    """
    if not specs:
        return  # exclude pathspecs alone would select the whole tree
    links, untracked = _nested_repositories(path, specs, env_extra)
    left_out = [*exclude, *links]
    # Git's embedded repository warning would follow the ignored paths notice compared below.
    unwarned = "--no-warn-embedded-repo"
    for rel in untracked:
        if excluded(rel, exclude) or f"{rel}/" in exclude:
            continue
        # Ask the outer git whether it can record this directory, never the nested repository.
        try:
            git_command.run(
                path,
                "add",
                "--dry-run",
                unwarned,
                "--",
                f":(top,literal){rel}",
                env_extra=env_extra,
            )
        except errors.GitError as exc:
            name = os.fsencode(rel).decode(errors="replace")
            if not exc.reason.startswith(f"error: '{name}/' does not have a commit checked out\n"):
                raise
            left_out.append(rel)
    args = ("add", *flags, unwarned, "--pathspec-from-file=-", "--pathspec-file-nul")
    added = git_command.run(
        path,
        *args,
        check=False,
        # No advice: the notice is compared whole, without git's hint lines.
        env_extra={**(env_extra or {}), "GIT_ADVICE": "0"},
        stdin_text="\0".join([*specs, *(f":(top,exclude,literal){rel}" for rel in left_out)]),
    )
    named = added.stderr.removeprefix(_IGNORED_NOTICE).splitlines()
    done = added.ok or (
        added.returncode == 1
        and added.stderr.startswith(_IGNORED_NOTICE)
        and bool(named)
        and all(any(f"{rel}/".startswith(f"{name}/") for rel in left_out) for name in named)
    )
    if not done:
        error = git_command.failure(
            args, added.returncode, added.stdout, added.stderr, argv=added.argv, cwd=path
        )
        raise error
    recorded = [rel for rel in links if not excluded(rel, exclude)]
    if recorded:
        # `update-index` names its paths from the directory it runs in.
        git_command.run(
            toplevel(path) or path,
            "update-index",
            "--add",
            "--remove",
            "--ignore-skip-worktree-entries",
            "-z",
            "--stdin",
            env_extra=env_extra,
            stdin_text="".join(f"{rel}\0" for rel in recorded),
        )


# Passes of the staging add over a tree other processes may change under it.
_ADD_ATTEMPTS = 3


@backend.routed
def worktree_tree(path: pathlib.Path, seed: str | None, exclude: Collection[str]) -> str:
    """Return the tree sha of the worktree's content, staged into a temp index.

    The shared index is never read or written. The seed's tree fills the index first:
    ignore rules apply only to untracked files, so from an empty index `add -A` would
    drop every tracked-but-ignored file, which a later merge turns into deletions.

    Args:
        path: The repository.
        seed: The commit the tree is diffed or parented against; None in an unborn repo.
        exclude: Repo-relative paths kept out of the tree, each with everything under it:
            the run's `untracked_at_start` and its hidden paths, passed as pathspecs on
            stdin so any size and filename work.

    Returns:
        The tree sha.

    Raises:
        GitError: git could not stage or write the tree after its passes.
    """
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="agent6-chain-", dir=git_command.temp_root(path)))
    env = {"GIT_INDEX_FILE": str(tmp / "index")}
    try:
        if seed is not None:
            git_command.run(path, "read-tree", seed, env_extra=env)
        # git refuses a pathspec naming an ignored path, exclude or not, and `add -A` never
        # takes one: an excluded path the ignore rules cover by now needs no exclude.
        exclude = unignored(path, tuple(sorted(exclude)))
        # A file a background command removes between git's listing and its stat fails the
        # whole add; the next pass sees the tree without it.
        for attempt in range(_ADD_ATTEMPTS):
            try:
                add_to_index(path, "-A", exclude=exclude, env_extra=env)
                break
            except errors.GitError as exc:
                if attempt == _ADD_ATTEMPTS - 1 or "unable to stat" not in str(exc):
                    raise
        return git_command.run(path, "write-tree", env_extra=env).stdout.strip()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@backend.routed
def empty_tree(path: pathlib.Path) -> str:
    """Return the id of the repository's empty tree, the diff base where no commit exists yet.

    git computes it: the id follows the repository's object format, SHA-1 or SHA-256.

    Args:
        path: The repository.

    Returns:
        The id, which git reads as a tree without the object being stored.
    """
    return git_command.run(path, "hash-object", "-t", "tree", "/dev/null").stdout.strip()


@backend.routed
def worktree_matches(path: pathlib.Path, ref: str, paths: Collection[str]) -> bool:
    """Return whether the worktree's content of the paths equals the ref's, ignoring the index.

    Args:
        path: Any directory of the checkout.
        ref: The commit to compare against.
        paths: Repo-relative paths, whichever directory `path` is.

    Returns:
        True when the contents are equal.

    Raises:
        GitError: git could not compare them: a bad ref, or a file it could not read.
    """
    args = ("diff", "--quiet", ref, "--", *(f":(top,literal){p}" for p in sorted(paths)))
    res = git_command.run(path, *args, check=False)
    # `diff --quiet` exits 1 when the contents differ.
    if res.returncode not in (0, 1):
        error = git_command.failure(
            args, res.returncode, res.stdout, res.stderr, argv=res.argv, cwd=path
        )
        raise error
    return res.returncode == 0


@backend.routed
def tree_sha(path: pathlib.Path, rev: str) -> str:
    """Return the tree sha of a commit-ish."""
    return git_command.run(path, "rev-parse", f"{rev}^{{tree}}").stdout.strip()


def chain_dirty(
    path: pathlib.Path, ref: str, fallback_parent: str | None, *, exclude: Collection[str] = ()
) -> bool:
    """Return whether the worktree's content differs from the chain tip's tree.

    Args:
        path: The repository.
        ref: The chain ref.
        fallback_parent: The base when the ref does not exist; None means the empty tree.
        exclude: Repo-relative paths left out of the comparison.

    Returns:
        Whether the trees differ.

    Raises:
        GitError: git could not read the worktree, or the path is not a repository.
    """
    base = chain_tip(path, ref) or fallback_parent
    base_tree = tree_sha(path, base) if base else empty_tree(path)
    return base_tree != worktree_tree(path, base, exclude)


def chain_dirty_paths(
    path: pathlib.Path,
    ref: str,
    fallback_parent: str | None,
    limit: int,
    *,
    exclude: Collection[str] = (),
) -> list[str]:
    """Return the paths whose worktree content differs from the chain tip's tree.

    Args:
        path: The repository.
        ref: The chain ref.
        fallback_parent: The base when the ref does not exist; None means the empty tree.
        limit: The most paths returned.
        exclude: Repo-relative paths left out of the comparison.

    Returns:
        The differing paths, at most the limit.
    """
    base = chain_tip(path, ref) or fallback_parent
    base_tree = tree_sha(path, base) if base else empty_tree(path)
    return tree_diff_paths(path, base_tree, worktree_tree(path, base, exclude))[:limit]


@backend.routed
def tree_gitlinks(path: pathlib.Path, tree: str) -> dict[str, str]:
    """Return the commit the tree names for each nested repository, by its path."""
    entries = git_command.nul_fields(path, "ls-tree", "-r", "-z", "--end-of-options", tree)
    links: dict[str, str] = {}
    for entry in entries:
        meta, _, name = entry.partition("\t")
        if meta.startswith("160000 "):
            links[name] = meta.rpartition(" ")[2]
    return links


@backend.routed
def tree_paths(path: pathlib.Path, ref: str) -> frozenset[str]:
    """Return every path in the ref's tree, spelled as `status -z` spells it.

    Args:
        path: The repository.
        ref: The tree-ish.

    Returns:
        The paths; empty for a ref that does not exist.

    Raises:
        GitError: The ref is not a tree.
    """
    if git_command.run(path, "rev-parse", "--verify", "--quiet", ref, check=False).returncode != 0:
        return frozenset()
    return frozenset(
        filter(
            None,
            git_command.nul_fields(path, "ls-tree", "--full-tree", "-r", "--name-only", "-z", ref),
        )
    )


@backend.routed
def index_tree(path: pathlib.Path) -> str:
    """Return the tree id of the staged content without staging the working copy."""
    return git_command.run(path, "write-tree").stdout.strip()


@backend.routed
def tree_diff_paths(path: pathlib.Path, old_tree: str, new_tree: str) -> list[str]:
    """Return the paths whose content differs between two trees, unquoted.

    Print one through `terminal.printable_name`: a name can hold a newline.

    Args:
        path: The repository.
        old_tree: The tree or commit diffed from.
        new_tree: The tree or commit diffed to.

    Returns:
        The repo-relative paths; empty when the trees match.
    """
    return list(
        filter(
            None,
            git_command.nul_fields(
                path, "diff-tree", "-r", "-z", "--name-only", old_tree, new_tree
            ),
        )
    )


@backend.routed
def commit_count(path: pathlib.Path, base: str, tip: str) -> int | None:
    """Return the number of commits reachable from the tip but not the base.

    Args:
        path: The repository.
        base: The starting commit.
        tip: The tip commit or ref.

    Returns:
        The count, or None for an unreadable range.
    """
    result = git_command.run(
        path, "rev-list", "--count", "--end-of-options", f"{base}..{tip}", "--", check=False
    )
    return int(result.stdout) if result.ok else None


@backend.routed
def list_run_commits(
    path: pathlib.Path, base_sha: str, run_branch: str
) -> tuple[commit_message.CommitRow, ...]:
    """Return the commits on the run branch since the base, oldest first."""
    # A body can hold any byte but NUL, so records split on NUL and fields at most twice.
    fmt = "%H%x1f%s%x1f%B"
    res = git_command.run(
        path, "log", "-z", "--reverse", f"--format={fmt}", f"{base_sha}..{run_branch}", check=False
    )
    if not res.ok:
        return ()
    rows: list[commit_message.CommitRow] = []
    for rec in res.stdout.split("\x00"):
        if not rec.strip():
            continue
        fields = rec.split("\x1f", 2)
        if len(fields) >= 3:
            rows.append(
                commit_message.CommitRow(
                    sha=fields[0].strip(), subject=fields[1], message=fields[2]
                )
            )
    return tuple(rows)


@backend.routed
def tree_name_status(
    path: pathlib.Path, old_tree: str, new_tree: str
) -> tuple[tuple[str, str], ...]:
    """Return the status and destination path of each change between two trees.

    Args:
        path: The repository.
        old_tree: The preceding tree.
        new_tree: The tree to commit.

    Returns:
        The pairs in git's order, with rename similarity scores and unquoted paths.
    """
    fields = iter(
        git_command.nul_fields(
            path, "diff-tree", "-r", "--name-status", "-M", "-z", old_tree, new_tree
        )
    )
    pairs: list[tuple[str, str]] = []
    for status in fields:
        if not status:
            continue
        name = next(fields)
        if status.startswith(("R", "C")):
            name = next(fields)
        pairs.append((status, name))
    return tuple(pairs)


@backend.routed
def range_name_status(path: pathlib.Path, base: str, head: str) -> tuple[tuple[str, str], ...]:
    """Return the status letter and path of every change in a range, the deriver's squash input."""
    res = git_command.run(path, "diff", "--name-status", f"{base}..{head}", check=False)
    pairs: list[tuple[str, str]] = []
    for line in res.stdout.splitlines():
        cols = line.split("\t")
        if len(cols) >= 2:
            pairs.append((cols[0][:1], cols[-1]))
    return tuple(pairs)


@backend.routed
def recent_log(path: pathlib.Path, n: int = 20) -> str:
    """Return the last commits as one-line log text; "" when the log cannot be read."""
    res = git_command.run(path, "log", f"-n{n}", "--oneline", check=False)
    return res.stdout if res.ok else ""


@backend.routed
def read_file_at(path: pathlib.Path, ref: str, name: str) -> str:
    """Return a regular file's text at a git ref, or "" when the tree has no such file.

    Args:
        path: The repository.
        ref: The commit or tree to read.
        name: The repository-relative file name.

    Returns:
        The blob's text, with undecodable bytes replaced; symlinks and directories give "".

    Raises:
        GitError: The ref cannot be read or git fails.
    """
    metadata = tree_entry(path, ref, name)
    if metadata.startswith(("100644 blob ", "100755 blob ")):
        return git_command.run(path, "cat-file", "blob", metadata.split()[2]).stdout
    return ""


@backend.routed
def tree_entry(path: pathlib.Path, rev: str, name: str) -> str:
    """Return the `<mode> <type> <sha>` of a tree entry, or "" when the tree has no such entry.

    Args:
        path: The repository.
        rev: The tree or commit.
        name: The entry's path from the repository root, whichever directory `path` is.

    Returns:
        The entry's `<mode> <type> <sha>`, or "".

    Raises:
        GitError: The rev cannot be read or git fails.
    """
    entries = git_command.nul_fields(
        path, "ls-tree", "-z", "--full-tree", rev, "--", name, env_extra=LITERAL_PATHSPECS
    )
    for entry in entries:
        metadata, _, found = entry.partition("\t")
        if found == name:
            return metadata
    return ""


@backend.routed
def tracked_files(path: pathlib.Path) -> tuple[str, ...]:
    """Return the tracked files in git's own order.

    Args:
        path: The repository; a subdirectory lists only the files under it, relative to it.

    Returns:
        The paths with POSIX separators; empty outside a repo, which callers read as no
        map available rather than an empty repo.
    """
    # Outside a repo git exits nonzero and lists nothing; a timeout still raises.
    return tuple(filter(None, git_command.nul_fields(path, "ls-files", "-z", check=False)))


@backend.routed
def diff_since(path: pathlib.Path, base_sha: str, *, exclude: Collection[str] = ()) -> str:
    """Return the worktree's diff against a base, untracked files included as additions.

    Untracked files are registered with an intent-to-add on a temp copy of the index:
    an intent entry left in the real index turns a later plumbing merge into a staged
    deletion that reads as dirt.

    Args:
        path: The repository.
        base_sha: The diff base.
        exclude: Repo-relative paths left out, each with everything under it: the run's
            `untracked_at_start` and its hidden paths; a review diff showing them as the
            run's additions would have a panel order their removal.

    Returns:
        The diff text.

    Raises:
        GitError: git could not read the base or the worktree.
    """
    specs = [f":(top,exclude,literal){rel}" for rel in sorted(exclude)]
    tmp = pathlib.Path(
        tempfile.mkdtemp(prefix="agent6-review-diff-", dir=git_command.temp_root(path))
    )
    try:
        index_copy = tmp / "index"
        git_command.copy_index(path, index_copy)
        env = {"GIT_INDEX_FILE": str(index_copy)}
        add_to_index(path, "-N", specs=(".",), exclude=sorted(exclude), env_extra=env)
        return git_command.run(path, "diff", base_sha, "--", ".", *specs, env_extra=env).stdout
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@backend.routed
def diff_range(path: pathlib.Path, base_sha: str, ref: str) -> str:
    """Return the diff a committed range introduces.

    Args:
        path: The repository.
        base_sha: The range's start.
        ref: Its end.

    Returns:
        The diff; "" when the range changes nothing.

    Raises:
        GitError: git could not read the range.
    """
    return git_command.run(path, "diff", "--end-of-options", f"{base_sha}..{ref}").stdout


@backend.routed
def revision_diff(path: pathlib.Path, revisions: str) -> str:
    """Return `git diff <revisions>`: a range's changes, or the working tree's against a commit.

    Args:
        path: The repository.
        revisions: A range such as `base..tip`, or one revision.

    Returns:
        The diff, decoded lossily; "" when nothing changed.

    Raises:
        GitError: git could not read the revisions.
    """
    return git_command.run(path, "diff", "--end-of-options", revisions).stdout


@backend.routed
def commit_diff(
    path: pathlib.Path, sha: str, *, max_chars: int = 16384, check: bool = False
) -> str:
    """Return the patch one commit introduced, without its message.

    Args:
        path: The repository.
        sha: The commit.
        max_chars: The maximum number of decoded characters to return.
        check: Raise on a non-zero exit so the checkpoint can record the reason.

    Returns:
        The patch text, or "" on an unchecked non-zero exit.

    Raises:
        GitError: The checked command failed, or git could not run or timed out.
    """
    res = git_command.run(
        path, "show", "--format=", "--no-color", "--end-of-options", sha, "--", ".", check=check
    )
    if not res.ok:
        return ""
    return res.stdout[:max_chars]
