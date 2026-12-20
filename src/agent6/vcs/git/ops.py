# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Run git for agent6 with hard safety invariants.

No code path here spells a push, a force flag or a history rewrite, so there is
nothing to refuse at runtime (pinned by `test_the_vcs_package_never_spells_a_destructive_verb`);
the one sanctioned exception is `force_delete_squash_merged_branch`. Config can
loosen benign options (auto-stash, branch-per-run) and never these.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pathlib
import re
import shutil
import tempfile
from collections.abc import Collection, Sequence

from agent6 import errors, kinds, paths, terminal
from agent6.sandbox import jail
from agent6.vcs import backend
from agent6.vcs.git import command as git_command
from agent6.vcs.git import fetch as git_fetch
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from agent6.vcs.git import upload_pack


@backend.routed
def stash_tracked_changes(path: pathlib.Path, message: str, paths: Collection[str] = ()) -> None:
    """Stash the tracked files' uncommitted changes; untracked files stay in place.

    A nested repository the index records is left out: `git stash push` runs `git status`
    inside one under its own config, and a stash moves no nested checkout.

    Args:
        path: The repository.
        message: The stash message, which the finalizer finds it by.
        paths: The repo-relative paths to stash; empty stashes every tracked change.
    """
    kept = set(git_read.gitlinks(path))
    if not paths and not kept:
        git_command.run(path, "stash", "push", "--message", message, env_extra=git_policy.ref_env())
        return
    if paths:
        tracked = git_read.tree_paths(path, "HEAD") | set(git_read.tracked_files(path))
        kept |= tracked - set(paths)
    # Select the root and exclude other tracked paths: stash's add rejects a staged deletion.
    specs = [":/", *(f":(top,exclude,literal){rel}" for rel in sorted(kept))]
    git_command.run(
        path,
        "stash",
        "push",
        "--message",
        message,
        "--pathspec-from-file=-",
        "--pathspec-file-nul",
        stdin_text="\0".join(specs),
        env_extra=git_policy.ref_env(),
    )


def auto_stash_message(session_id: str) -> str:
    """Return the auto-stash message the finalizer finds the stash by, never by position."""
    return f"agent6 auto-stash before run {session_id}"


# `git stash drop` prints "Dropped stash@{0} (<sha>)".
_DROPPED_SHA_RE = re.compile(r"^Dropped .*\(([0-9a-f]{7,64})\)", re.MULTILINE)


@backend.routed
def restore_stash(path: pathlib.Path, stash: git_read.StashEntry) -> bool:
    """Apply the stash back onto the working tree by sha, dropping it on a clean apply.

    A conflicted apply leaves the markers and the stash in place: nothing undoes it.

    Args:
        path: The repository.
        stash: The entry to restore.

    Returns:
        True on a clean apply; False when the apply failed and everything stays put.

    Raises:
        GitError: The stash applied but the drop displaced a concurrent stash that could
            not be restored. The error includes the recovery command.
    """
    # Quiet: the `git status` an apply ends with asks each nested repository for its own.
    if not git_command.run(path, "stash", "apply", "--quiet", stash.sha, check=False).ok:
        return False
    _drop_by_sha(path, stash.sha)
    return True


def _drop_by_sha(path: pathlib.Path, sha: str) -> None:
    """Drop the stash entry with this commit, putting back a bystander taken by mistake.

    `git stash drop` takes a position, and a stash pushed between the lookup and the
    drop shifts every position. git names the commit it dropped: a stranger's is stored
    straight back under its own subject, and agent6's own then stays listed, since a
    second attempt would race the same way.

    Args:
        path: The repository.
        sha: The stash commit; nothing is dropped when no entry has it.

    Raises:
        GitError: The bystander could not be stored back.
    """
    listed = git_command.run(path, "stash", "list", "--format=%gd%x09%H", check=False)
    ref = ""
    for line in listed.stdout.splitlines():
        entry_ref, _, entry_sha = line.partition("\t")
        if entry_sha == sha:
            ref = entry_ref
            break
    if not ref:
        return
    dropped = _DROPPED_SHA_RE.search(
        git_command.run(path, "stash", "drop", ref, check=False).stdout
    )
    if dropped is None:
        return
    taken = dropped.group(1)
    # Prefix either way: an abbreviated oid must not read as a stranger's stash.
    if sha.startswith(taken) or taken.startswith(sha):
        return
    # The stash commit's subject is the reflog's "On <branch>: <message>".
    subject = git_command.run(path, "log", "-1", "--format=%s", taken, check=False).stdout.strip()
    subject = subject or "restored by agent6"
    store = git_command.run(
        path, "stash", "store", "-m", subject, taken, env_extra=git_policy.ref_env(), check=False
    )
    if not store.ok:
        # The commit still exists under `taken`, so the message carries the recovery.
        detail = store.stderr.strip() or store.stdout.strip() or f"exit {store.returncode}"
        raise errors.GitError(
            f"a stash pushed concurrently ({subject!r}) was taken by a raced drop and "
            f"putting it back failed ({detail}); restore it with:\n"
            f"    git stash store -m {subject!r} {taken}"
        )


@backend.routed
def exclude_locally(path: pathlib.Path, pattern: str) -> pathlib.Path | None:
    """Add an ignore pattern to the repository's own exclude file, which no commit carries.

    agent6 keeps its own paths out of git here, never in a `.gitignore` the project shares.

    The file is under `.git`, which a jailed command may write: it is read and appended where
    the repository's git runs.

    Args:
        path: The repository.
        pattern: The pattern, one line.

    Returns:
        The exclude file when the line was added; None when it already held the pattern.

    Raises:
        OSError: The file cannot be read or written.
        GitError: git could not name the file, or the jail cannot open.
    """
    # Absolute: in a jail the script runs from the checkout, not from this process's folder.
    target = exclude_file(path).absolute()
    return target if git_command.add_line(path, target, pattern) else None


@backend.routed
def exclude_file(path: pathlib.Path) -> pathlib.Path:
    """Return the repository's own exclude file, `info/exclude` under its git dir.

    Args:
        path: The repository.

    Returns:
        The file's path; it may not exist yet.

    Raises:
        GitError: git could not name the git dir.
    """
    listed = git_command.run(path, "rev-parse", "--git-path", "info/exclude").stdout.strip()
    return path / listed  # an absolute answer stands by itself


@backend.routed
def delete_branch_if_merged(path: pathlib.Path, branch: str) -> bool:
    """Delete the branch with the safe delete, which git refuses unless it is reachable-merged.

    Args:
        path: The repository.
        branch: The branch.

    Returns:
        True when deleted; False when git refused, a squash-merged or unmerged branch.
    """
    return git_command.run(path, "branch", "-d", branch, check=False).ok


@backend.routed
def force_delete_squash_merged_branch(path: pathlib.Path, branch: str) -> bool:
    """Force-delete a squash-merged run branch, the one sanctioned force-delete.

    The safe delete refuses a squash-merged branch, since its commits are not reachable
    from the base even though its content is. Only `sessions prune --delete-squashed`
    calls this, for a branch the manifest confirms was squash-merged.

    Args:
        path: The repository.
        branch: The branch.

    Returns:
        True when deleted.
    """
    return git_command.run(path, "branch", "-D", branch, check=False).ok


@backend.routed
def create_branch(path: pathlib.Path, name: str, *, start_point: str | None = None) -> None:
    """Create the branch and check it out, or only check it out when it exists.

    An existing branch is never moved, so a resumed run reuses its branch.

    Args:
        path: The repository.
        name: The branch.
        start_point: Where a new branch is cut from; None is HEAD.
    """
    existing = git_command.run(path, "branch", "--list", name, check=False)
    if existing.ok and existing.stdout.strip():
        args = (name,)
    else:
        args = ("-b", name, start_point) if start_point else ("-b", name)
    git_command.run(path, "checkout", *args, env_extra=git_policy.ref_env())


@backend.routed
def set_ref(path: pathlib.Path, ref: str, sha: str) -> None:
    """Point a ref at a sha with no checkout; the operator's branches use `create_branch_at`."""
    git_command.run(path, "update-ref", ref, sha, env_extra=git_policy.ref_env())


@backend.routed
def delete_ref(path: pathlib.Path, ref: str) -> None:
    """Delete the ref; a missing one is a no-op."""
    git_command.run(path, "update-ref", "-d", ref, check=False)


@backend.routed
def checkout_detached(path: pathlib.Path, rev: str) -> None:
    """Check out the rev detached, in an agent6-owned clone, never the operator's checkout."""
    git_command.run(path, "checkout", "-q", "--detach", rev, env_extra=git_policy.ref_env())


@backend.routed
def add_worktree(path: pathlib.Path, dest: pathlib.Path, sha: str) -> None:
    """Add a linked worktree detached at the sha, a fork's own checkout.

    It shares the repository's refs and objects, so a chain commit made there is
    visible from every checkout; the operator's checkout, HEAD and index are untouched.
    Where the git jail of a recorded repository (`paths.git_exposure_record`) confines, git
    runs once in it, and `dest` is the one folder it can write beyond the jail's own grants.

    Args:
        path: The repository.
        dest: Where the worktree goes.
        sha: The commit to check out.

    Raises:
        GitError: git refused the worktree or ran past `GIT_TIMEOUT_S`, or the repository's git
            jail cannot open or run git.
        OSError: A folder for the worktree could not be made; in a git jail, that includes
            `dest`, which must not exist yet.
        GitJailMissingError: A record covers the repository, and this process set up no jail.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    with git_policy.jail_at(path) as found:
        if found is not None:
            _add_worktree_in_jail(path, dest, sha, found.jail.policy)
            return
    git_command.run(
        path,
        "worktree",
        "add",
        "--detach",
        str(dest.absolute()),
        sha,
        env_extra=git_policy.ref_env(),
    )


def _add_worktree_in_jail(
    path: pathlib.Path, dest: pathlib.Path, sha: str, held: kinds.JailPolicy
) -> None:
    """Run `git worktree add` under the policy of the repository's git jail, `dest` writable too.

    Args:
        path: The repository.
        dest: Where the worktree goes.
        sha: The commit to check out.
        held: The policy of the repository's git jail, which the caller holds open.

    Raises:
        GitError: git refused the worktree, or the jail could not run git.
        GitTimeoutError: git ran past `GIT_TIMEOUT_S`.
        OSError: `dest` exists already, or could not be made.
    """
    # Made here, so the grant holds nothing else; the launcher skips a grant that does not exist.
    where = dest.parent.resolve() / dest.name
    where.mkdir()
    args = ("worktree", "add", "--detach", str(where), sha)
    try:
        argv, extra = git_command.invocation(path, args, git_policy.ref_env())
        env = {**dict(held.env), **git_policy.git_environment(extra, in_jail=True)}
        adding = dataclasses.replace(
            held,
            # git starts in the checkout the jail mounts, and `-C` takes it to the repository.
            argv=(argv[0], "-C", str(path.resolve()), *argv[1:]),
            env=tuple(sorted(env.items())),
            extra_rw_paths=(*held.extra_rw_paths, where),
            timeout_s=git_command.GIT_TIMEOUT_S,
        )
        try:
            added = jail.run_in_jail(adding)
        except jail.JailUnavailableError as exc:
            said = f"agent6's git cannot run in the jail of {held.cwd}: {exc}"
            raise errors.GitError(said) from exc
        if added.timed_out:
            reason = f"timed out after {git_command.GIT_TIMEOUT_S:.0f}s (a stuck filesystem?)"
            raise errors.GitTimeoutError(f"git {' '.join(args)} {reason}", reason=reason)
        if not added.ok:
            error = git_command.failure(
                args, added.returncode, added.stdout, added.stderr, argv=adding.argv, cwd=path
            )
            raise error
    except BaseException:
        with contextlib.suppress(OSError):
            where.rmdir()  # the empty folder made above, where git's own cleanup left it
        raise


@backend.routed
def remove_worktree(path: pathlib.Path, dest: pathlib.Path) -> bool:
    """Delete a linked worktree of the repository and git's record of it.

    git lists its linked worktrees and drops the record it holds for this one: the
    worktree's own `.git` pointer, which a jailed command there can write, is never read.
    Only that entry goes: a repo-wide `worktree prune` would also drop the record of an
    operator's worktree whose directory is missing for the moment.

    Args:
        path: The repository.
        dest: The worktree.

    Returns:
        True when deleted; False when git lists no such linked worktree, lists it locked,
        or the directory could not be removed.
    """
    fields = git_command.nul_fields(path, "worktree", "list", "--porcelain", "-z", check=False)
    # One record per worktree, an empty field after each; record 0 is the main checkout.
    name = f"worktree {dest.resolve()}"
    start = fields.index(name) if name in fields else 0
    if not start or any(
        field.split(" ")[0] == "locked" for field in fields[start : fields.index("", start)]
    ):
        return False
    try:
        shutil.rmtree(dest)
    except OSError:
        return False  # what stayed keeps its record, so git and the caller still see it
    # With the directory gone, git removes only its record of the path.
    return git_command.run(path, "worktree", "remove", str(dest), check=False).ok


def create_branch_at(path: pathlib.Path, name: str, sha: str) -> None:
    """Create the branch at the sha without checking it out.

    Additive only: HEAD and the working tree are untouched, so a fork cuts its branch
    at a historical sha while the operator's checkout stays put.

    Args:
        path: The repository.
        name: The branch.
        sha: The commit it points at.

    Raises:
        GitError: The branch exists pointing elsewhere; a branch is never moved.
    """
    existing = git_read.branch_tip_sha(path, name)
    if existing:
        if existing == sha:
            return
        raise errors.GitError(
            f"branch {name!r} already exists at {existing[:12]}, not {sha[:12]}; "
            "refusing to move it"
        )
    add_branch(path, name, sha)


@backend.routed
def add_branch(path: pathlib.Path, name: str, sha: str) -> None:
    """Create a branch at a commit; git refuses a branch that exists.

    Args:
        path: The repository.
        name: The branch.
        sha: The commit it points at.

    Raises:
        GitError: The name is no valid branch name, or the branch exists.
    """
    git_command.run(path, "branch", name, sha, env_extra=git_policy.ref_env())


@backend.routed
def init_repo(path: pathlib.Path) -> None:
    """Initialize a repository at the path."""
    git_command.run(path, "init")


@backend.routed
def clone_repo(
    origin: pathlib.Path,
    dest: pathlib.Path,
    *,
    holding: str | None = None,
    copy_objects: bool = True,
) -> None:
    """Clone one local repository into a destination, with git on the host as the receiver.

    git runs from "/", so a missing origin fails as a GitError from git itself. A recorded
    origin (`paths.git_exposure_record`) whose git jail confines is cloned by git's transfer
    protocol (`git clone --no-local`): its `git upload-pack` runs in that jail, so the clone
    holds only what that jail can read. Any other origin, a recorded one at `none` included,
    is cloned locally: git takes its object files as they are, unreachable objects included.

    Args:
        origin: The repository to clone.
        dest: Where the clone goes.
        holding: The commit the caller checks out in the clone next; a clone by transfer
            fetches it when no ref brought it. None for none.
        copy_objects: Copy the object files of a local clone. False lets git share them by
            hard link on one filesystem, and a write to a shared file changes the origin's
            stored object. A clone by transfer writes a pack of its own either way.

    Raises:
        GitError: The clone or a fetch failed or ran past `GIT_TRANSFER_TIMEOUT_S`, or the
            origin's git jail cannot open.
        GitJailMissingError: A record covers the origin, and this process set up no jail.
    """
    with git_policy.jail_at(origin) as found:
        if found is not None:
            _clone_by_transfer(origin, dest, found.jail.policy, holding)
            return
    git_command.run(
        pathlib.Path("/"),
        "clone",
        *(("--no-hardlinks",) if copy_objects else ()),
        str(origin.absolute()),
        str(dest.absolute()),
        env_extra=git_policy.ref_env(),
    )


def _clone_by_transfer(
    origin: pathlib.Path, dest: pathlib.Path, sender: kinds.JailPolicy, holding: str | None
) -> None:
    """Clone a recorded repository, its `git upload-pack` under the policy of its git jail.

    `git clone` brings the branches and tags. Two fetches bring the commits the origin's
    `refs/agent6/` refs hold, then `holding`; the clone gains none of their refs.

    Args:
        origin: The repository.
        dest: Where the clone goes.
        sender: The policy of the origin's git jail, which the caller holds open.
        holding: The commit the clone must hold; None for none.

    Raises:
        GitError: The clone or a fetch failed or ran past `GIT_TRANSFER_TIMEOUT_S`, or
            agent6's temp folder cannot be made.
    """
    url = str(origin.absolute())
    try:
        # The sender's record goes where no jail reaches.
        folder = pathlib.Path(tempfile.mkdtemp(prefix="agent6-clone-", dir=paths.private_temp()))
    except OSError as exc:
        raise errors.GitError(f"cannot make a folder for the clone's sender: {exc}") from exc
    limit = git_command.GIT_TRANSFER_TIMEOUT_S
    try:
        serving = upload_pack.command(sender, origin, folder / "sender.json")
        cloned = git_command.run(
            pathlib.Path("/"),
            "clone",
            "--no-local",
            f"--upload-pack={serving}",
            url,
            str(dest.absolute()),
            check=False,
            env_extra={**(git_policy.ref_env() or {}), "GIT_ALLOW_PROTOCOL": "file"},
            timeout=limit,
        )
    except errors.GitTimeoutError as exc:
        raise errors.GitError(
            f"the clone of {origin} took longer than the transfer limit of {limit:.0f}s"
            " and was stopped"
        ) from exc
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if not cloned.ok:
        said = cloned.stderr.strip() or f"git clone exited {cloned.returncode}"
        raise errors.GitError(f"the clone of {origin} failed: {said}")
    # A jailed git cannot enter this process's procfs, where a child's clone is reserved;
    # where a record covers the clone, the jail bounds where its resolved name leads.
    into = dest.resolve() if paths.recorded_checkout(dest) else dest
    hidden = ["+refs/agent6/*:refs/agent6/*"]
    git_fetch.scratch_fetch(into, url, hidden, protocols="file", source=url, sender=sender)
    if holding is not None and not git_read.object_exists(into, holding):
        git_fetch.scratch_fetch(into, url, [holding], protocols="file", source=url, sender=sender)


@dataclasses.dataclass(frozen=True, slots=True)
class CopiedObjects:
    """What `copy_shared_objects` copied.

    Attributes:
        files: The number of object files copied.
        size: Their total size in bytes.
    """

    files: int
    size: int


# Runs the script `$2` over each regular file under `$1` that has another hard link.
_FIND_SHARED = 'exec find "$1" -type f -links +1 -exec /bin/sh -c "$2" sh {} +'
# Copies each file to a temporary name in its folder, first removing whatever is there, and
# renames the copy over it; then prints how many files and bytes it copied. A failed step
# removes the copy and ends the script. A `mktemp` and a `wc` per file made it 3.2 times slower.
_COPY_OVER = (
    'for file do copy="${file%/*}/tmp_agent6_${file##*/}";'
    ' if [ -e "$copy" ] || [ -L "$copy" ]; then rm -f -- "$copy" || exit; fi;'
    ' if ! { cp -p -- "$file" "$copy" && mv -f -- "$copy" "$file"; };'
    ' then rm -f -- "$copy"; exit 1; fi;'
    ' done; echo "$# $(cat -- "$@" | wc -c)"'
)


def copy_shared_objects(repo: pathlib.Path, objects: pathlib.Path) -> CopiedObjects:
    """Replace each object file that has another hard link with a copy, where the repo's git runs.

    A file with several hard links is one file under each name, so a write through one name
    changes it under all of them. The copy takes the name in this repository, and every other
    name keeps the original. agent6's Python opens no file in the folder.

    Args:
        repo: The repository, whose git jail the copy runs in.
        objects: Its objects folder, absolute.

    Returns:
        How many files and bytes were copied; none where the folder is missing.

    Raises:
        OSError: A file could not be copied or moved; the reason is the failed step's.
        GitTimeoutError: The copy ran past `GIT_TIMEOUT_S`.
        GitError: The jail cannot open or run the copy.
        GitJailMissingError: A record covers the repository, and this process set up no jail.
    """
    if not objects.is_dir():
        return CopiedObjects(0, 0)
    printed = git_command.file_command(repo, _FIND_SHARED, str(objects), _COPY_OVER)
    # `find` passes the files in batches, and each batch prints its own two counts.
    counts = [int(count) for count in printed.split()]
    return CopiedObjects(sum(counts[::2]), sum(counts[1::2]))


@backend.routed
def commit_paths(
    path: pathlib.Path,
    message: str,
    paths: tuple[str, ...],
    *,
    trailers: dict[str, str] | None = None,
    identity: git_read.CommitIdentity | None = None,
) -> str:
    """Stage and commit only these repo-relative paths.

    Unrelated staged changes stay staged and uncommitted, so `agent6 init`'s scaffold
    commit never folds the operator's work in.

    Args:
        path: The repository.
        message: The commit message.
        paths: The repo-relative paths to record.
        trailers: Trailer lines appended to the message.
        identity: The author and committer overrides; None uses the repo's config.

    Returns:
        The new HEAD sha.

    Raises:
        GitError: No paths were given, or the paths hold nothing to commit.
    """
    if not paths:
        raise errors.GitError("commit_paths requires at least one path")
    stage_paths(path, paths)
    literal = git_read.LITERAL_PATHSPECS
    # git refuses an empty commit with a status, which runs git inside nested repositories.
    if git_command.run(
        path, "diff", "--cached", "--quiet", "--", *paths, check=False, env_extra=literal
    ).ok:
        raise errors.GitError("nothing to commit: the paths hold no change")
    env_extra = {**(git_policy.identity_env(identity) or {}), **literal}
    full_message = _full_message(message, trailers, identity)
    git_command.run(
        path, "commit", "--allow-empty", "-m", full_message, "--", *paths, env_extra=env_extra
    )
    return git_command.run(path, "rev-parse", "HEAD").stdout.strip()


def stage_paths(path: pathlib.Path, paths: Sequence[str]) -> None:
    """Stage these repo-relative paths, literally named.

    Args:
        path: The repository.
        paths: The paths to add to the index.
    """
    git_read.add_to_index(path, specs=[f":(literal){rel}" for rel in paths])


@backend.routed
def unstage_paths(path: pathlib.Path, paths: Sequence[str]) -> None:
    """Take these repo-relative paths out of the index; the working tree keeps its content.

    Args:
        path: The repository.
        paths: The paths to restore in the index from HEAD.
    """
    git_command.run(path, "restore", "--staged", "--", *paths, env_extra=git_read.LITERAL_PATHSPECS)


@backend.routed
def restore_worktree_file(path: pathlib.Path, rel: str) -> None:
    """Restore one file's working-tree content from the index, dropping its unstaged edits.

    git removes the file before it runs the file's smudge filter, so the file waits beside
    itself while git restores it, and goes back in place when git fails.

    Args:
        path: The repository root.
        rel: The repo-relative path of a tracked file.

    Raises:
        GitError: The file's filter is marked required and agent6 does not run it, so git
            would delete the file and then fail on the filter; the file could not be moved
            aside; or git failed, and the file is as it was or, when it could not be put
            back, at the name the message gives.
    """
    _check_required_filters(path, (rel,))
    try:
        aside = _set_aside(path / rel)
    except OSError as exc:
        kept = _put_back(path, rel, None)
        raise errors.GitError(f"{kept}\nIt could not be moved aside: {_reason(exc)}.") from exc
    try:
        git_command.run(
            path, "restore", "--worktree", "--", rel, env_extra=git_read.LITERAL_PATHSPECS
        )
    except errors.GitError as exc:
        kept = _put_back(path, rel, aside)
        error = errors.GitError(f"{kept}\n{exc}", safe_message=f"{kept}\n{exc.safe_message}")
        raise error from exc
    except BaseException:
        _put_back(path, rel, aside)
        raise
    if aside is not None:
        aside.unlink()


def _put_back(root: pathlib.Path, rel: str, aside: pathlib.Path | None) -> str:
    """Return a failed restore's outcome line, after moving the file set aside back in place."""
    name = terminal.printable_name(rel)
    if aside is not None:
        try:
            aside.replace(root / rel)
        except OSError as exc:
            held = terminal.printable_name(str(aside.relative_to(root)))
            return (
                f"{name} was not restored, and could not be put back ({_reason(exc)}):"
                f" it is at {held}."
            )
    return f"{name} was not restored and is as it was."


def _reason(exc: OSError) -> str:
    """Return the system's words for a failed file operation."""
    return exc.strerror or str(exc)


def _set_aside(target: pathlib.Path) -> pathlib.Path | None:
    """Move a file, or a symlink, to a fresh name in its own directory; return that name.

    `mkstemp` creates the name exclusively, so it held nothing; git's restore names only its
    literal path, so it never touches the copy.

    Args:
        target: The file a restore replaces.

    Returns:
        The copy's path; None when no file is there or it is a directory, which git keeps.

    Raises:
        OSError: The directory takes no new name, or the file went away; nothing moved.
    """
    if not target.is_symlink() and (target.is_dir() or not target.exists()):
        return None
    fd, name = tempfile.mkstemp(prefix=".agent6-discard-", dir=target.parent)
    os.close(fd)
    try:
        return target.replace(name)
    except OSError:
        pathlib.Path(name).unlink()
        raise


def _check_required_filters(
    path: pathlib.Path, paths: Sequence[str], *, target: str | None = None
) -> None:
    """Refuse before git removes files it cannot check out.

    Args:
        path: The repository.
        paths: The file to restore, or the paths that differ between two trees.
        target: The incoming tree, whose attributes git can use during checkout.

    Raises:
        GitError: A path carries a required filter agent6 does not run.
    """
    if not paths:
        return
    flags = git_policy.git_hardening_flags(path)
    # A checkout can take attributes from the incoming tree or the worktree.
    sources = ((), (f"--source={target}",)) if target is not None else ((),)
    stdin = "\0".join(paths)
    names = [
        git_command.nul_fields(
            path, "check-attr", *source, "-z", "--stdin", "filter", stdin_text=stdin
        )[2::3]
        for source in sources
    ]
    checked: set[str] = set()
    for rel, *filters in zip(paths, *names, strict=True):
        for name in filters:
            if name in checked:
                continue
            checked.add(name)
            if not (note := git_policy.required_filter_note(flags, name, path)):
                continue
            required = git_command.run(
                path, "config", "--type=bool", "--get", f"filter.{name}.required", check=False
            )
            if required.stdout.strip() == "true":
                reason = (
                    f"checkout refused at {terminal.printable_name(rel)}."
                    if target is not None
                    else f"{rel} was not restored: git would delete it and then fail on its filter."
                )
                raise errors.GitError(f"{reason}\n{note}")


@backend.routed
def commit_index(
    path: pathlib.Path, message: str, *, identity: git_read.CommitIdentity | None = None
) -> str:
    """Commit what the index holds, nothing more.

    Args:
        path: The repository.
        message: The commit message.
        identity: The author and committer overrides; None uses the repo's config.

    Returns:
        The new HEAD sha.

    Raises:
        GitError: Nothing is staged.
    """
    # git refuses an empty commit with a status, which runs git inside nested repositories.
    if git_command.run(path, "diff", "--cached", "--quiet", check=False).ok:
        raise errors.GitError("nothing is staged")
    git_command.run(
        path, "commit", "--allow-empty", "-m", message, env_extra=git_policy.identity_env(identity)
    )
    return git_command.run(path, "rev-parse", "HEAD").stdout.strip()


@backend.routed
def switch_branch(path: pathlib.Path, name: str) -> None:
    """Switch the checkout to an existing branch; git refuses when local changes would be lost.

    Args:
        path: The repository.
        name: The branch, validated by the caller.
    """
    base = git_read.chain_tip(path, "HEAD") or git_read.empty_tree(path)
    target = f"refs/heads/{name}"
    _check_required_filters(path, git_read.tree_diff_paths(path, base, target), target=target)
    git_command.run(path, "switch", name, env_extra=git_policy.ref_env())


def _full_message(
    message: str, trailers: dict[str, str] | None, identity: git_read.CommitIdentity | None
) -> str:
    """Return the message with the identity trailer and any extra trailers appended once."""
    merged = dict(trailers or {})
    if identity is not None and identity.trailer and identity.trailer not in message:
        key, _, value = identity.trailer.partition(": ")
        merged[key] = value
    if not merged:
        return message
    trailer_lines = "\n".join(f"{k}: {v}" for k, v in merged.items())
    return f"{message}\n\n{trailer_lines}"


@backend.routed
def chain_commit(
    path: pathlib.Path,
    message: str,
    *,
    ref: str,
    fallback_parent: str | None,
    trailers: dict[str, str] | None = None,
    identity: git_read.CommitIdentity | None = None,
    also_branch: str | None = None,
    exclude: Collection[str] = (),
) -> str | None:
    """Record the worktree's content on the run's commit chain, touching no checkout.

    The tree is staged into a temp index and committed parented on the ref's current
    value: the ref is the chain state, so resume and concurrent runs compose without
    bookkeeping.

    Args:
        path: The repository.
        message: The commit message.
        ref: The chain ref, advanced to the new commit.
        fallback_parent: The parent when the ref does not exist yet, HEAD at run start;
            None makes a root commit in an unborn repo.
        trailers: Trailer lines appended to the message.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref; a checked-out one has its
            index brought forward.
        exclude: Repo-relative paths kept out, each with everything under it: the run's
            `untracked_at_start` and its hidden paths.

    Returns:
        The new sha, or None when the tree equals the parent's.
    """
    parent = git_read.chain_tip(path, ref) or fallback_parent
    tree = git_read.worktree_tree(path, parent, exclude)
    parent_args: list[str] = []
    if parent is not None:
        if git_read.tree_sha(path, parent) == tree:
            return None
        parent_args = ["-p", parent]
    full_message = _full_message(message, trailers, identity)
    # The message holds model text, so it goes on stdin; `-F` keeps the bytes `-m` would complete.
    if full_message and not full_message.endswith("\n"):
        full_message += "\n"
    sha = git_command.run(
        path,
        "commit-tree",
        tree,
        *parent_args,
        "-F",
        "-",
        env_extra=git_policy.identity_env(identity),
        stdin_text=full_message,
    ).stdout.strip()
    git_command.run(path, "update-ref", ref, sha)
    _advance_run_branch(path, also_branch, sha, expected=parent)
    return sha


def _advance_run_branch(
    path: pathlib.Path, branch: str | None, sha: str, *, expected: str | None
) -> None:
    """Move the run's visible branch to the sha, only from the tip the commit was built on.

    A compare-and-swap: a bare `update-ref` would rewind the operator's own commit on
    the branch. A branch that moved keeps its tip; the chain ref is the record either
    way. A checked-out branch has its index and worktree brought forward.

    Args:
        path: The repository.
        branch: The branch; None does nothing.
        sha: The new tip.
        expected: The tip the branch must still be at; None only creates a missing branch.
    """
    if not branch:
        return
    ref = f"refs/heads/{branch}"
    current = git_read.chain_tip(path, ref)
    if current is None:
        git_command.run(path, "update-ref", ref, sha)  # the run's first commit creates it
        return
    if expected is not None and current == expected:
        git_command.run(path, "update-ref", ref, sha, expected)
        _bring_index_forward(path, branch, expected, sha)


@dataclasses.dataclass(frozen=True, slots=True)
class ChainMerge:
    """What merging a branch into the run's chain left behind.

    Attributes:
        branch: The rev merged in, as the operator named it.
        sha: The chain's tip after the merge: the merge commit, or the unchanged tip when the
            chain already held the rev.
        merged: Whether a merge commit was made.
        conflicts: The paths git could not merge; a text conflict carries both sides between
            markers, a binary or a modify/delete keeps one side.
        notes: Git's `CONFLICT (...)` lines, one per conflict, naming its kind.
    """

    branch: str
    sha: str
    merged: bool
    conflicts: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@backend.routed
def chain_merge(
    path: pathlib.Path,
    merge_rev: str,
    message: str,
    *,
    ref: str,
    fallback_parent: str | None = None,
    identity: git_read.CommitIdentity | None = None,
    also_branch: str | None = None,
) -> str | None:
    """Merge a rev into the chain without touching HEAD, and sync the worktree to it.

    A rev descending from the tip fast-forwards instead of stacking an empty merge.

    Args:
        path: The repository.
        merge_rev: The commit to merge in.
        message: The merge commit's message.
        ref: The chain ref, advanced to the result.
        fallback_parent: The base when the ref does not exist yet.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref.

    Returns:
        The new tip, the old one when it already contained the rev, or None on a
        textual conflict, which leaves the chain and worktree untouched.

    Raises:
        GitError: The ref does not exist and no fallback parent was given.
    """
    merged = _chain_merge(
        path,
        merge_rev,
        message,
        ref=ref,
        fallback_parent=fallback_parent,
        identity=identity,
        also_branch=also_branch,
        keep_conflicts=False,
    )
    return None if merged is None else merged.sha


@backend.routed
def merge_conflicts(path: pathlib.Path, ours: str, theirs: str) -> tuple[str, ...]:
    """Return the paths git cannot merge between two commits, moving nothing.

    Args:
        path: The repository.
        ours: The commit merged onto.
        theirs: The commit merged in.

    Returns:
        The conflicted paths; empty when the two merge clean.
    """
    return _merge_tree(path, ours, theirs, merge_base=None).paths


@backend.routed
def chain_merge_with_markers(
    path: pathlib.Path,
    merge_rev: str,
    message: str,
    *,
    ref: str,
    fallback_parent: str | None = None,
    identity: git_read.CommitIdentity | None = None,
    also_branch: str | None = None,
) -> ChainMerge:
    """Merge a rev into the chain, committing a conflict's markers for the run to resolve.

    The merge commit's tree is what `git merge` would leave in a worktree: the clean merge
    where it merges, both sides between markers where it does not (one side for a binary or
    a modify/delete, named in the notes). The worktree follows it, so the resumed run's first
    task is the conflicts.

    Args:
        path: The repository.
        merge_rev: The commit to merge in.
        message: The merge commit's message.
        ref: The chain ref, advanced to the result.
        fallback_parent: The base when the ref does not exist yet.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref.

    Returns:
        The tip, whether a merge commit was made and the conflicted paths.

    Raises:
        GitError: The ref does not exist and no fallback parent was given, or the worktree
            holds an edit in a file the merge changes (nothing moves then).
    """
    merged = _chain_merge(
        path,
        merge_rev,
        message,
        ref=ref,
        fallback_parent=fallback_parent,
        identity=identity,
        also_branch=also_branch,
        keep_conflicts=True,
    )
    assert merged is not None  # a kept conflict is a result, never None
    return merged


def _chain_merge(
    path: pathlib.Path,
    merge_rev: str,
    message: str,
    *,
    ref: str,
    fallback_parent: str | None,
    identity: git_read.CommitIdentity | None,
    also_branch: str | None,
    keep_conflicts: bool,
) -> ChainMerge | None:
    """Merge a rev into the chain; a conflict is kept as markers or returned as None.

    Args:
        path: The repository.
        merge_rev: The commit to merge in.
        message: The merge commit's message.
        ref: The chain ref, advanced to the result.
        fallback_parent: The base when the ref does not exist yet.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref.
        keep_conflicts: Commit a conflicted tree with its markers instead of returning None.

    Returns:
        The merge, or None for a conflict not kept.

    Raises:
        GitError: The ref does not exist and no fallback parent was given.
    """
    ours = git_read.chain_tip(path, ref) or fallback_parent
    if ours is None:
        raise errors.GitError(f"chain ref {ref} does not exist and no fallback parent was given")
    theirs = git_command.run(
        path, "rev-parse", "--verify", f"{merge_rev}^{{commit}}"
    ).stdout.strip()
    if git_read.is_ancestor(path, theirs, ours):
        return ChainMerge(merge_rev, ours, merged=False)
    merged = MergedTree("", False)
    if git_read.is_ancestor(path, ours, theirs):
        sha = theirs
    else:
        merged = _merge_tree(path, ours, theirs, merge_base=None)
        if merged.conflicted and not keep_conflicts:
            return None
        sha = git_command.run(
            path,
            "commit-tree",
            merged.tree,
            "-p",
            ours,
            "-p",
            theirs,
            "-m",
            _full_message(message, None, identity),
            env_extra=git_policy.identity_env(identity),
        ).stdout.strip()
    # The worktree first: a file it cannot move (an edit the run never committed) refuses
    # here and leaves the refs where they were; the new commit dangles until they move.
    sync_worktree(path, ours, sha)
    git_command.run(path, "update-ref", ref, sha)
    _advance_run_branch(path, also_branch, sha, expected=ours)
    return ChainMerge(merge_rev, sha, merged=True, conflicts=merged.paths, notes=merged.notes)


@backend.routed
def chain_continue_from(
    path: pathlib.Path,
    head: str,
    message: str,
    *,
    ref: str,
    tip: str,
    identity: git_read.CommitIdentity | None = None,
    also_branch: str | None = None,
) -> str:
    """Make the chain continue from a commit that already holds its merged work.

    Refs only move forward: a tip the commit descends from fast-forwards to it, and any other
    tip gets a commit with the head's tree and both as parents, so the run's earlier commits
    stay reachable. No checkout and no working tree is touched.

    Args:
        path: The repository.
        head: The commit to continue from.
        message: The two-parent commit's message, if one is needed.
        ref: The chain ref, moved to the result.
        tip: The run's merged tip.
        identity: The author and committer overrides.
        also_branch: A visible branch moved with the ref.

    Returns:
        The commit the chain continues from; the tip itself when it already holds the head.
    """
    if git_read.is_ancestor(path, head, tip):
        sha = tip
    elif git_read.is_ancestor(path, tip, head):
        sha = head
    else:
        sha = git_command.run(
            path,
            "commit-tree",
            f"{head}^{{tree}}",
            "-p",
            tip,
            "-p",
            head,
            "-m",
            _full_message(message, None, identity),
            env_extra=git_policy.identity_env(identity),
        ).stdout.strip()
    git_command.run(path, "update-ref", ref, sha)
    _advance_run_branch(path, also_branch, sha, expected=tip)
    return sha


@backend.routed
def restore_child_trees(path: pathlib.Path, end: str, index: str) -> None:
    """Put a saved working tree and index over the fresh checkout without moving HEAD."""
    git_command.run(path, "read-tree", "--no-sparse-checkout", "-m", "-u", "HEAD", end)
    git_command.run(path, "read-tree", index or "HEAD")


@backend.routed
def sync_worktree(path: pathlib.Path, from_rev: str, to_rev: str) -> None:
    """Move the worktree's files from one tree to another through a temp index.

    HEAD and the shared index stay untouched. The worktree must match the first tree,
    the chain invariant after a chain commit. The temp index is refreshed before the
    merge: `read-tree` records no stat data, and the merge touches only entries it can
    prove up to date. The merge applies no sparse-checkout pattern: against a temp index
    that marks no entry skipped, git would delete each file it finds outside the patterns.

    Args:
        path: The repository.
        from_rev: The tree the worktree holds.
        to_rev: The tree to move it to.
    """
    _check_required_filters(path, git_read.tree_diff_paths(path, from_rev, to_rev), target=to_rev)
    with git_command.temp_root(path, prefix="agent6-chain-") as tmp:
        env = {"GIT_INDEX_FILE": str(tmp / "index")}
        git_command.run(path, "read-tree", from_rev, env_extra=env)
        git_command.run(path, "update-index", "--refresh", env_extra=env, check=False)
        merge = ("read-tree", "--no-sparse-checkout", "-m", "-u", from_rev, to_rev)
        git_command.run(path, *merge, env_extra=env)


@backend.routed
def tree_with_paths_from(path: pathlib.Path, tree: str, rev: str, paths: Sequence[str]) -> str:
    """Return a tree equal to `tree` with the given paths taken from a commit.

    A path the commit lacks is dropped. Built in a temp index: HEAD and the shared index
    stay untouched.

    Args:
        path: The repository.
        tree: The tree to start from.
        rev: The commit the paths are taken from.
        paths: The repo-relative paths.

    Returns:
        The tree sha.
    """
    with git_command.temp_root(path, prefix="agent6-tree-") as tmp:
        env = {"GIT_INDEX_FILE": str(tmp / "index")}
        git_command.run(path, "read-tree", tree, env_extra=env)
        if paths:
            specs = (f":(top,literal){p}" for p in paths)
            git_command.run(
                path, "restore", "--staged", f"--source={rev}", "--", *specs, env_extra=env
            )
        return git_command.run(path, "write-tree", env_extra=env).stdout.strip()


@dataclasses.dataclass(frozen=True, slots=True)
class MergeResult:
    """The outcome of merging a run branch into a target.

    Attributes:
        merged_sha: The target's new tip; "" on a conflict, where nothing moved.
        conflicted: Whether the merge conflicted.
        conflicts: The conflicted paths.
        left_behind: Paths the checkout keeps its own version of, so it does not hold
            what was merged.
    """

    merged_sha: str
    conflicted: bool
    conflicts: tuple[str, ...]
    left_behind: tuple[str, ...] = ()


@backend.routed
def mirror_session(
    path: pathlib.Path,
    clone: pathlib.Path,
    ref: str,
    branch: str | None,
    *,
    sender: kinds.JailPolicy | None,
    head: bool = False,
) -> None:
    """Copy a session's refs from its clone into the repository, as the clone holds them now.

    The session's hidden refs are forced, since an undo moves the chain back. The run branch
    is the session's own name, so it is forced too.

    Args:
        path: The repository.
        clone: The session's clone.
        ref: The session's chain ref; every ref beside it is copied with it.
        branch: The session's run branch, copied when the clone has it; None for none.
        sender: The clone's jail policy, as `fetch_branch` takes it.
        head: Copy the clone's HEAD onto the chain ref, for a model that commits itself.
    """
    space = ref.rsplit("/", 1)[0]
    specs = [f"+HEAD:{ref}"] if head else [f"+{space}/*:{space}/*"]
    if branch and git_read.branch_exists(clone, branch):
        specs.append(f"+refs/heads/{branch}:refs/heads/{branch}")
    _fetch_local(path, clone, specs, sender=sender, update_head_ok=True)


@backend.routed
def fetch_session_refs(
    path: pathlib.Path, clone: pathlib.Path, session_id: str, *, sender: kinds.JailPolicy
) -> None:
    """Fetch the session's retained refs in one transfer, without forcing an update.

    Args:
        path: The receiving repository.
        clone: The workspace that holds the refs.
        session_id: The owner of the retained refs.
        sender: The clone's command policy.
    """
    refs = git_read.session_refs(clone, session_id)
    if refs:
        _fetch_local(path, clone, [f"{ref}:{ref}" for ref in refs], sender=sender)


@backend.routed
def fetch_branch(
    path: pathlib.Path,
    remote_path: pathlib.Path,
    refspec: str,
    *,
    sender: kinds.JailPolicy | None,
) -> None:
    """Fetch a refspec from another repository's path, without adding a remote.

    Args:
        path: The repository fetched into.
        remote_path: The repository fetched from.
        refspec: What to fetch.
        sender: The policy the commands of the workspace at `remote_path` run under: its side
            of the fetch runs under it. None names no sender: that side runs in the git jail
            of a recorded `remote_path`, else on the host (`git_fetch.scratch_fetch`). The
            fetch refuses where no record covers `remote_path` and one covers
            `<remote_path>.git` whose git jail confines: git can send from that path instead.
    """
    _fetch_local(path, remote_path, [refspec], sender=sender)


def _fetch_local(
    path: pathlib.Path,
    source: pathlib.Path,
    refspecs: list[str],
    *,
    sender: kinds.JailPolicy | None,
    update_head_ok: bool = False,
) -> None:
    """Fetch from a repository on this machine, reading no key of the receiving config.

    The transport runs in `git_fetch.scratch_fetch`'s scratch repository, which has neither
    the receiving repository's refs nor its checkouts. So git's two rules are applied here:
    a branch checked out somewhere is left alone, and an update of any ref that no `+`
    forces must fast-forward.

    Args:
        path: The repository fetched into.
        source: The repository fetched from.
        refspecs: What to fetch; a refspec with no destination brings objects alone.
        sender: The source's jail policy, as `fetch_branch` takes it.
        update_head_ok: Move a branch that is checked out.

    Raises:
        GitError: The fetch failed, or a rule refused a ref; no ref moves then.
    """
    # Absolute, and local only: git refuses every other transport a global URL rewrite yields.
    fetched = git_fetch.scratch_fetch(
        path,
        str(source.absolute()),
        refspecs,
        protocols="file",
        source=str(source),
        sender=sender,
    )
    forced = all(spec.startswith("+") for spec in refspecs)
    held = git_fetch.refs(path, *fetched) if fetched else {}
    updates: list[str] = []
    for ref, sha in fetched.items():
        old = held.get(ref, "")
        if old == sha:
            continue
        branch = ref.removeprefix("refs/heads/")
        if branch != ref:
            checkout = None if update_head_ok else git_read.worktree_of_branch(path, branch)
            if checkout is not None:
                raise errors.GitError(
                    f"refusing to fetch into branch {branch!r}, checked out at {checkout}"
                )
        if old and not forced and not git_read.is_ancestor(path, old, sha):
            raise errors.GitError(
                f"{ref} is at {old[:12]}, which {sha[:12]} from {source} does not contain;"
                " refusing to move it"
            )
        # An unforced update names the value it was checked against: a ref that moved
        # meanwhile fails the whole update.
        expected = "" if forced else f" {old or '0' * len(sha)}"
        updates.append(f"update {ref} {sha}{expected}\n")
    if updates:
        git_command.run(
            path,
            "update-ref",
            "-m",
            f"agent6: fetch {source}",
            "--stdin",
            stdin_text="".join(updates),
            env_extra=git_policy.ref_env(),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class MergedTree:
    """What `git merge-tree` wrote for two commits.

    Attributes:
        tree: The merged tree's oid; a conflicted tree holds both sides between markers
            where git could, one side where it could not (a binary, a modify/delete).
        conflicted: Git's own verdict, whatever the path list says.
        paths: The conflicted paths git listed.
        notes: Git's `CONFLICT (...)` lines, one per conflict, naming its kind.
    """

    tree: str
    conflicted: bool
    paths: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


def _merge_tree(path: pathlib.Path, ours: str, theirs: str, merge_base: str | None) -> MergedTree:
    """Merge two commits into a tree without touching the worktree.

    Args:
        path: The repository.
        ours: The first parent.
        theirs: The commit merged in.
        merge_base: The base to use instead of the one git would find.

    Returns:
        The tree, and the conflict's paths and notes when git reported one.

    Raises:
        GitError: The merge failed outright; on an unsupported git, the error says so.
    """
    base = [f"--merge-base={merge_base}"] if merge_base else []
    args = ("merge-tree", "--write-tree", "--name-only", *base, ours, theirs)
    res = git_command.run(path, *args, check=False)
    lines = res.stdout.splitlines()
    if res.returncode == 1 and lines:
        # The tree oid, the conflicted paths, a blank line, then git's messages.
        paths: list[str] = []
        rest = iter(lines[1:])
        for line in rest:
            if not line.strip():
                break
            paths.append(line)
        notes = tuple(line.strip() for line in rest if line.startswith("CONFLICT"))
        return MergedTree(lines[0].strip(), True, tuple(paths), notes)
    if res.returncode != 0 or not lines:
        error = git_command.failure(
            args, res.returncode, res.stdout, res.stderr, argv=res.argv, cwd=path
        )
        raise error
    return MergedTree(lines[0].strip(), False)


def _merged_tree(path: pathlib.Path, ours: str, theirs: str, merge_base: str | None) -> MergedTree:
    """Return the tree for merging theirs into ours; a fast-forward takes their tree."""
    if git_read.is_ancestor(path, ours, theirs):
        return MergedTree(git_read.tree_sha(path, theirs), False)
    return _merge_tree(path, ours, theirs, merge_base)


@backend.routed
def holds_content(
    path: pathlib.Path, target: str, rev: str, *, merge_base: str | None = None
) -> bool:
    """Return whether merging a rev into the target would leave its tree unchanged.

    True for a rev the target contains, and for work the target took in by hand (a squash,
    a cherry-pick, a rebase). A later change of the same lines on the target conflicts.

    Args:
        path: The repository.
        target: The commit that may hold the content.
        rev: The commit whose changes are looked for.
        merge_base: The base instead of the one git would find.

    Returns:
        False on a conflict or when the merge would change a file.

    Raises:
        GitError: A commit is missing, or git cannot merge trees.
    """
    merged = _merged_tree(path, target, rev, merge_base)
    return not merged.conflicted and merged.tree == git_read.tree_sha(path, target)


@backend.routed
def plumb_merge(
    path: pathlib.Path,
    target: str,
    merge_rev: str,
    *,
    method: str,
    message: str | None = None,
    identity: git_read.CommitIdentity | None = None,
    merge_base: str | None = None,
) -> MergeResult:
    """Merge a rev into a branch with plumbing only: no checkout, no clean-tree requirement.

    The operator's worktree is never the medium, so a worktree carrying the run's own
    work does not block the merge. When the target is checked out, the index entries
    the merge changed and the operator did not are brought forward.

    Args:
        path: The repository.
        target: The target branch.
        merge_rev: The commit to merge.
        method: "merge" (a two-parent commit), "squash" (a single-parent commit) or
            "ff_only" (the ref moves to the rev).
        message: The merge commit's message.
        identity: The author and committer overrides.
        merge_base: The base instead of the one git would find: a run squash-merged
            earlier is content the target holds under a commit unrelated to the chain.

    Returns:
        The result; a rev the target already contains returns the unchanged tip, and a
        conflict moves nothing and lists the paths.

    Raises:
        GitError: The "ff_only" method cannot fast-forward, or the target moved concurrently.
    """
    ref = f"refs/heads/{target}"
    ours = git_command.run(path, "rev-parse", "--verify", f"{ref}^{{commit}}").stdout.strip()
    theirs = git_command.run(
        path, "rev-parse", "--verify", f"{merge_rev}^{{commit}}"
    ).stdout.strip()
    if git_read.is_ancestor(path, theirs, ours):
        return MergeResult(ours, False, ())
    if method == "ff_only":
        if not git_read.is_ancestor(path, ours, theirs):
            raise errors.GitError(
                f"{target!r} has moved; a fast-forward to {merge_rev!r} is impossible"
            )
        sha = theirs
    else:
        made = merge_commit(
            path,
            ours,
            theirs,
            method=method,
            message=message or f"Merge {merge_rev}",
            identity=identity,
            merge_base=merge_base,
        )
        if made.conflicted or made.merged_sha == ours:
            return made
        sha = made.merged_sha
    # Compare-and-swap: refuses when the target moved concurrently.
    git_command.run(path, "update-ref", ref, sha, ours)
    return MergeResult(sha, False, (), _bring_index_forward(path, target, ours, sha))


@backend.routed
def merge_commit(
    path: pathlib.Path,
    ours: str,
    theirs: str,
    *,
    method: str,
    message: str,
    identity: git_read.CommitIdentity | None = None,
    merge_base: str | None = None,
) -> MergeResult:
    """Make a squash or two-parent merge commit without moving any ref.

    `merge_tasks` chains these commits off the target and moves it once at the end, so
    a conflict in a later range leaves the target unchanged.

    Args:
        path: The repository.
        ours: The target commit.
        theirs: The commit to merge into it.
        method: "squash" (one parent) or "merge" (two parents).
        message: The commit message.
        identity: The author and committer overrides.
        merge_base: The base instead of the one git would find.

    Returns:
        The new commit as `merged_sha`; `ours` when theirs adds nothing to it; or the
        conflict, which lists its paths.
    """
    merged = _merged_tree(path, ours, theirs, merge_base)
    if merged.conflicted:
        return MergeResult("", True, merged.paths)
    tree = merged.tree
    if tree == git_read.tree_sha(path, ours):
        return MergeResult(ours, False, ())  # Same content: no new commit.
    text = message
    trailer = identity.trailer if identity else None
    if trailer and trailer not in text:
        text = f"{text}\n\n{trailer}"
    parent_args = ["-p", ours] if method == "squash" else ["-p", ours, "-p", theirs]
    sha = git_command.run(
        path,
        "commit-tree",
        tree,
        *parent_args,
        "-m",
        text,
        env_extra=git_policy.identity_env(identity),
    ).stdout.strip()
    return MergeResult(sha, False, ())


def _bring_index_forward(
    path: pathlib.Path, target: str, old_tip: str, new_tip: str
) -> tuple[str, ...]:
    """Bring a checked-out branch's index and worktree forward after its ref moved.

    Each path the move changed is updated only where it still matches the old tip, so
    the operator's own staged or edited content stays as it is. Without the index half
    `git git_read.status` shows a phantom staged reversal; without the worktree half a merge onto
    a reverted checkout leaves the files behind.

    Args:
        path: The repository.
        target: The branch; the checkout is whichever worktree has it checked out.
        old_tip: The tip before the move.
        new_tip: The tip after it.

    Returns:
        The paths the checkout keeps a third version of, which the move did not reach;
        empty when no live checkout has the branch.
    """
    checkout = git_read.worktree_of_branch(path, target)
    if checkout is None or not checkout.is_dir():
        return ()
    path = checkout
    records = git_command.nul_fields(
        path, "diff-tree", "-r", "--no-renames", "-z", old_tip, new_tip
    )
    staged = {
        entry.split("\t", 1)[1]: entry.split("\t", 1)[0].split()
        for entry in git_command.nul_fields(path, "ls-files", "--stage", "-z")
        if "\t" in entry
    }  # path -> [mode, sha, stage]
    # path -> `<mode> <sha>`; mode 000000 is no entry (a merge-side deletion or addition).
    updates: dict[str, str] = {}
    olds: dict[str, str] = {}
    news: dict[str, str] = {}
    i = 0
    while i + 1 < len(records):
        meta, rel = records[i], records[i + 1]
        i += 2
        if not meta.startswith(":"):
            continue
        old_mode, new_mode, old_sha, new_sha, _status = meta[1:].split(" ")[:5]
        entry = staged.get(rel)
        if (entry is None and old_mode == _NO_ENTRY) or (
            entry is not None and entry[0] == old_mode and entry[1] == old_sha
        ):
            updates[rel] = f"{new_mode} {new_sha}"
        # Symlinks and submodule pointers are left to the operator, never named as left behind.
        if not {old_mode, new_mode} & {"120000", "160000"}:
            olds[rel], news[rel] = f"{old_mode} {old_sha}", f"{new_mode} {new_sha}"
    left = _bring_worktree_forward(path, old_tip, olds, news)
    if updates:
        git_command.run(path, "update-index", "-z", "--index-info", stdin_text=_index_info(updates))
    return left


_NO_ENTRY = "000000"


def _index_info(entries: dict[str, str]) -> str:
    """Return `update-index -z --index-info` input setting each path to its `<mode> <sha>`."""
    return "".join(f"{entry}\t{rel}\0" for rel, entry in entries.items())


def _bring_worktree_forward(
    path: pathlib.Path, old_tip: str, olds: dict[str, str], news: dict[str, str]
) -> tuple[str, ...]:
    """Move the checkout's files that still hold the old tip's content to the new tip's.

    git compares and writes the files in one two-way merge. It follows no link out of the
    checkout, writes no path it would not check out (`..`, `.git`), and where it refuses
    one path it moves none. An added path moves only where nothing exists.

    Args:
        path: The checkout.
        old_tip: The tip before the move.
        olds: Each changed file's `<mode> <sha>` at the old tip.
        news: Each changed file's `<mode> <sha>` at the new tip.

    Returns:
        The paths that do not hold the new tip's content afterwards.
    """
    try:
        behind = _lacking(path, news)
        moving = behind - _lacking(path, {rel: olds[rel] for rel in behind})
        if moving:
            target = _tree_with_entries(path, old_tip, {rel: news[rel] for rel in moving})
            with contextlib.suppress(errors.GitError):
                sync_worktree(path, old_tip, target)
            behind = _lacking(path, news)
    except (errors.GitError, OSError):
        return tuple(news)  # nothing is known to hold the new content
    return tuple(rel for rel in news if rel in behind)


def _lacking(path: pathlib.Path, entries: dict[str, str]) -> set[str]:
    """Return the paths whose file in the checkout is not the given entry, as git compares them.

    A missing file, a file behind a link and a path git refuses to index (`..`, `.git`) all
    lack their blob. Where the entry is none, the path lacks it when anything exists there.

    Args:
        path: The checkout.
        entries: Each path's `<mode> <sha>`.

    Returns:
        The paths.
    """
    blobs = {rel: entry for rel, entry in entries.items() if not entry.startswith(_NO_ENTRY)}
    lacking = {
        rel for rel in entries.keys() - blobs.keys() if (path / rel).exists(follow_symlinks=False)
    }
    if not blobs:
        return lacking
    with git_command.temp_root(path, prefix="agent6-compare-") as tmp:
        env = {"GIT_INDEX_FILE": str(tmp / "index")}
        git_command.run(
            path, "update-index", "-z", "--index-info", env_extra=env, stdin_text=_index_info(blobs)
        )
        git_command.run(path, "update-index", "--refresh", env_extra=env, check=False)
        indexed = set(git_command.nul_fields(path, "ls-files", "-z", env_extra=env))
        changed = set(
            git_command.nul_fields(path, "diff-files", "--name-only", "-z", env_extra=env)
        )
        return lacking | (blobs.keys() - indexed) | (blobs.keys() & changed)


def _tree_with_entries(path: pathlib.Path, tree: str, entries: dict[str, str]) -> str:
    """Return a tree equal to `tree` with each path set to its `<mode> <sha>`.

    Mode 000000 drops the path, and git leaves out a path it would not check out.

    Args:
        path: The repository.
        tree: The tree to start from.
        entries: Each path's `<mode> <sha>`.

    Returns:
        The tree sha.
    """
    with git_command.temp_root(path, prefix="agent6-tree-") as tmp:
        env = {"GIT_INDEX_FILE": str(tmp / "index")}
        git_command.run(path, "read-tree", tree, env_extra=env)
        git_command.run(
            path,
            "update-index",
            "-z",
            "--index-info",
            env_extra=env,
            stdin_text=_index_info(entries),
        )
        return git_command.run(path, "write-tree", env_extra=env).stdout.strip()
