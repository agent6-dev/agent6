# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Manage git checkouts, stashes and refs, including transfers between local repositories."""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import shutil
import tempfile
from collections.abc import Collection

from agent6 import errors, kinds
from agent6 import paths as agent6_paths
from agent6.sandbox import jail, jail_launcher
from agent6.vcs import backend
from agent6.vcs.git import command as git_command
from agent6.vcs.git import fetch as git_fetch
from agent6.vcs.git import ops as git_ops
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from agent6.vcs.git import ref_read, tree_read, upload_pack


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
        tracked = tree_read.tree_paths(path, "HEAD") | set(git_read.tracked_files(path))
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


@backend.routed
def restore_stash(path: pathlib.Path, stash: ref_read.StashEntry) -> bool:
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
    git_ops._drop_by_sha(path, stash.sha)
    return True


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
        except jail_launcher.JailUnavailableError as exc:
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
    existing = ref_read.branch_tip_sha(path, name)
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

    Measured on a 144 MB `.git`: a local clone takes 0.42 to 0.48 s with hard links and 0.67 to
    0.79 s copied, and a copied clone holds 134 MB more.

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
            origin's git jail cannot open. The clone is gone: a folder the caller made for
            it stays, empty.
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

    Measured once at `partial`, on a 101 MB `.git` on a shared 4-core machine: 17.7 s by transfer
    against 5.4 s for a local clone with copies, for a `.git` of 37 MB against 101 MB.

    Args:
        origin: The repository.
        dest: Where the clone goes.
        sender: The policy of the origin's git jail, which the caller holds open.
        holding: The commit the clone must hold; None for none.

    Raises:
        GitError: The clone or a fetch failed or ran past `GIT_TRANSFER_TIMEOUT_S`, or
            agent6's temp folder cannot be made. A failed fetch removes the clone, as a
            failed `git clone` does: a folder the caller made for it stays, empty.
    """
    url = str(origin.absolute())
    reserved = dest.exists()
    try:
        # The sender's record goes where no jail reaches.
        folder = pathlib.Path(
            tempfile.mkdtemp(prefix="agent6-clone-", dir=agent6_paths.private_temp())
        )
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
    into = dest.resolve() if agent6_paths.recorded_checkout(dest) else dest
    hidden = ["+refs/agent6/*:refs/agent6/*"]
    try:
        git_fetch.scratch_fetch(into, url, hidden, protocols="file", source=url, sender=sender)
        if holding is not None and not ref_read.object_exists(into, holding):
            git_fetch.scratch_fetch(
                into, url, [holding], protocols="file", source=url, sender=sender
            )
    except BaseException as exc:
        try:
            _remove_clone(dest, reserved=reserved)
        except OSError as left:
            exc.add_note(f"the clone at {dest} stays: {left}")
        raise


def _remove_clone(dest: pathlib.Path, *, reserved: bool) -> None:
    """Remove a clone; empty a folder the caller reserved for it, and keep the folder.

    Args:
        dest: The clone.
        reserved: Whether the folder was there before `git clone`, which refuses one that
            holds anything.

    Raises:
        OSError: An entry could not be removed.
    """
    for entry in dest.iterdir() if reserved else (dest,):
        if entry.is_dir(follow_symlinks=False):
            shutil.rmtree(entry)
        else:
            entry.unlink()


@backend.routed
def copy_shared_objects(repo: pathlib.Path, objects: pathlib.Path) -> git_command.CopiedObjects:
    """Replace each object file that has another hard link with a copy, where the repo's git runs.

    The copy is the runner's fixed `/bin/sh` script, which starts no git; both backends run it.

    Args:
        repo: The repository, whose git jail the copy runs in.
        objects: Its objects folder, absolute.

    Returns:
        How many files and bytes were copied; none where the folder is missing.

    Raises:
        OSError: A file could not be copied or moved, or a symbolic link is at or under the
            folder; the reason names the failed step or each link.
        GitTimeoutError: The copy ran past `GIT_TIMEOUT_S`.
        GitError: The jail cannot open or run the copy.
        GitJailMissingError: A record covers the repository, and this process set up no jail.
    """
    return git_command.copy_shared_objects(repo, objects)


@backend.routed
def switch_branch(path: pathlib.Path, name: str) -> None:
    """Switch the checkout to an existing branch; git refuses when local changes would be lost.

    Args:
        path: The repository.
        name: The branch, validated by the caller.
    """
    base = ref_read.chain_tip(path, "HEAD") or tree_read.empty_tree(path)
    target = f"refs/heads/{name}"
    git_ops._check_required_filters(
        path, tree_read.tree_diff_paths(path, base, target), target=target
    )
    git_command.run(path, "switch", name, env_extra=git_policy.ref_env())


@backend.routed
def mirror_session(
    path: pathlib.Path,
    clone: pathlib.Path,
    ref: str | None,
    branch: str | None,
    *,
    sender: kinds.JailPolicy | None,
    head: bool = False,
) -> str:
    """Copy a session's refs from its clone into the repository, as the clone holds them now.

    The hidden refs hold the session's commits, so they move first and by themselves: the
    repository can refuse the run branch alone, as where it has a branch named `agent6`.
    Each ref carries the session's own name, so it is forced.

    Args:
        path: The repository.
        clone: The session's clone.
        ref: The session's chain ref; every ref beside it is copied with it. None copies the
            branch alone.
        branch: The session's run branch, copied when the clone has it; None for none.
        sender: The clone's jail policy, as `fetch_branch` takes it.
        head: Copy the clone's HEAD onto the chain ref, for a model that commits itself.

    Returns:
        Why the branch was refused, "" when it was copied or the clone has none.

    Raises:
        GitError: The commits or the hidden refs could not be copied; no ref moves then.
    """
    specs: list[str] = []
    if ref is not None:
        space = ref.rsplit("/", 1)[0]
        specs.append(f"+HEAD:{ref}" if head else f"+{space}/*:{space}/*")
    visible = f"refs/heads/{branch}"
    if branch and ref_read.branch_exists(clone, branch):
        specs.append(f"+{visible}:{visible}")
    hidden = git_ops._transfer(path, clone, specs, sender=sender)
    own = {visible: hidden.pop(visible)} if visible in hidden else {}
    git_ops._set_fetched(path, clone, hidden, forced=True)
    try:
        git_ops._set_fetched(path, clone, own, forced=True, update_head_ok=True)
    except errors.GitError as exc:
        return str(exc)
    return ""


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
    refs = ref_read.session_refs(clone, session_id)
    if refs:
        git_ops._fetch_local(path, clone, [f"{ref}:{ref}" for ref in refs], sender=sender)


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
    git_ops._fetch_local(path, remote_path, [refspec], sender=sender)
