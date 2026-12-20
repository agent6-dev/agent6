# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read repository metadata and refs and build the index."""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pathlib
import re
from collections.abc import Collection, Sequence

from agent6 import errors
from agent6.vcs import backend
from agent6.vcs.git import command as git_command

# A name handed to git as a pathspec is the file, never a glob: `a*.txt` matches only itself.
LITERAL_PATHSPECS = {"GIT_LITERAL_PATHSPECS": "1"}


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
    with git_command.temp_root(path, prefix="agent6-chain-") as tmp:
        env = {"GIT_INDEX_FILE": str(tmp / "index")}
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
