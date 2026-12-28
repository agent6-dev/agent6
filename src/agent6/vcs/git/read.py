# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read repository metadata and build the index."""

from __future__ import annotations

import dataclasses
import os
import pathlib
from collections.abc import Collection, Sequence

from agent6 import errors
from agent6.vcs import backend
from agent6.vcs.git import command as git_command
from agent6.vcs.git import policy as git_policy

# A name handed to git as a pathspec is the file, never a glob: `a*.txt` matches only itself.
LITERAL_PATHSPECS = {"GIT_LITERAL_PATHSPECS": "1"}


@dataclasses.dataclass(frozen=True, slots=True)
class CommitIdentity:
    """The identity and provenance trailer a run's commits carry.

    Attributes:
        name: The `[git.commit]` name override; None reads `GIT_COMMITTER_NAME`, then git config.
        email: The `[git.commit]` email override; None reads `GIT_COMMITTER_EMAIL`, then git
            config.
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
def separate_git_dir(checkout: pathlib.Path) -> pathlib.Path | None:
    """Return the git dir that a `.git` file names, or None when it names none.

    Args:
        checkout: A submodule, or a checkout made with `git init --separate-git-dir`. For a linked
            worktree, `paths.linked_worktree_git_dir` has the answer.

    Returns:
        The git dir, resolved. `gitoxide` opens the repository to tell: None also where it cannot.

    Raises:
        GitError: The backend could not read the checkout.
    """
    return git_policy.git_dir_of(checkout)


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


@backend.routed
def unignored(path: pathlib.Path, candidates: tuple[str, ...]) -> tuple[str, ...]:
    """Return the repo-relative candidates git does not ignore.

    Args:
        path: The repository.
        candidates: Repo-relative paths, none in a submodule: git fails the whole check on one.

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
