# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Clone a child's workspace and import its finished branch.

Git plumbing over `agent6.vcs.git.worktree_ops`, with no model, UI or process spawning;
`app.parallel.child_runtime` drives a `ChildSpawner` over it.
"""

from __future__ import annotations

import pathlib

from agent6 import child_records, errors, evidence, kinds
from agent6.config import model as config_model
from agent6.sandbox import detect, jail_launcher
from agent6.sessions import lineage, process
from agent6.sessions import manifest as sessions_manifest
from agent6.tools import policy as tools_policy
from agent6.tools import target_policy
from agent6.vcs.git import ref_read, status_read, worktree_ops


class ChildRepoError(Exception):
    """A child clone or import failed."""


def copies_objects(
    config: config_model.Config, isolation: kinds.IsolationLevel | None = None
) -> bool:
    """Return whether a clone for a session under this config copies its repository's objects.

    A hard-linked object file is the repository's own file, so a write to it in the clone
    changes the repository. A copy keeps that write in the clone where a sandbox confines
    the commands that can write the clone's `.git`. Under `none` nothing confines them, and
    the clone shares. A clone of a recorded repository whose git jail confines holds a pack
    of its own whatever this returns (`worktree_ops.clone_repo`).

    Args:
        config: The config the clone's session runs under.
        isolation: The level its commands run under; None resolves the config's level on
            this host.

    Returns:
        True where `evidence.git_writable_in_sandbox` holds for the session's controls, and
        where the level cannot be resolved.
    """
    if config.sandbox.isolation == "container":
        return evidence.git_writable_in_sandbox(target_policy.container_controls(config))
    if isolation is None:
        try:
            isolation = detect.resolve_isolation(
                config.sandbox.isolation, detect.probed_environment()
            )
        except (detect.IsolationUnavailableError, jail_launcher.JailUnavailableError):
            # The session refuses at its start; until then the clone is the safe kind.
            return True
    return evidence.git_writable_in_sandbox(target_policy.effective_controls(config, isolation))


def clone_worktree(
    origin: pathlib.Path,
    dest: pathlib.Path,
    *,
    holding: str | None = None,
    copy_objects: bool = True,
) -> None:
    """Clone the origin repo into a child's own worktree.

    Args:
        origin: The repo to clone.
        dest: The worktree's path, absent or an empty directory reserved by the caller.
        holding: The commit the caller checks out in the clone next (`worktree_ops.clone_repo`);
            None for none.
        copy_objects: Copy the object files; False shares them by hard link (`copies_objects`).

    Raises:
        ChildRepoError: When the clone fails.
    """
    try:
        worktree_ops.clone_repo(origin, dest, holding=holding, copy_objects=copy_objects)
    except errors.GitError as exc:
        raise ChildRepoError(f"clone {origin} -> {dest} failed: {exc}") from exc


def sender_jail(
    child_worktree: pathlib.Path, child_session_dir: pathlib.Path, config: config_model.Config
) -> kinds.JailPolicy:
    """Return the jail the clone's side of a fetch runs under, no weaker than its child's.

    Args:
        child_worktree: The child's workspace clone.
        child_session_dir: The child's session dir, whose manifest records the level its
            commands last ran under.
        config: The config of the process that fetches.

    Returns:
        The policy a command in the clone gets under that config.

    Raises:
        IsolationUnavailableError: The host cannot provide the configured level.
        JailUnavailableError: The jail cannot be built, or the level this process resolves
            is weaker than the recorded one.
    """
    try:
        ran_under = sessions_manifest.read_manifest(child_session_dir).policy.isolation
    except sessions_manifest.ManifestError:
        ran_under = ""  # no readable record names a level
    return tools_policy.workspace_jail(child_worktree, config, ran_under=ran_under)


def import_run(
    origin: pathlib.Path,
    child_worktree: pathlib.Path,
    branch: str,
    child_session_dir: pathlib.Path,
    config: config_model.Config,
    *,
    model_control: bool = False,
    continuing: bool = False,
) -> child_records.Imported:
    """Import a finished child's branch in the origin; its record is there already.

    A model-controlled child imports HEAD on its chain ref and keeps a free branch name.
    A harness-controlled child without a branch imports nothing. The clone's side of every
    fetch runs under the jail a command in the clone gets.

    Args:
        origin: The parent's repo.
        child_worktree: The child's workspace clone.
        branch: The child's branch.
        child_session_dir: The child's session dir, under the origin's state.
        config: The origin's config, which the child's own is a snapshot of.
        model_control: Import HEAD instead of a harness-owned branch.
        continuing: Allow a fast-forward of an existing child ref.

    Returns:
        The session dir and the ref the work was imported into, with its tip; a child that committed
        nothing imports no ref.

    Raises:
        ChildRepoError: When the branch already exists in the origin, a descendant is still
            running, the clone's jail cannot be built or would be weaker than the child's own,
            or a fetch fails.
    """
    if not model_control and not continuing and ref_read.branch_exists(origin, branch):
        raise ChildRepoError(f"branch {branch!r} already exists in {origin}")
    try:
        sender = sender_jail(child_worktree, child_session_dir, config)
    except (detect.IsolationUnavailableError, jail_launcher.JailUnavailableError) as exc:
        raise ChildRepoError(f"no jail to read {child_worktree} in: {exc}") from exc
    fetch_retained_refs(origin, child_worktree, child_session_dir, sender)
    ref = tip = ""
    if model_control:
        try:
            head_sha, branch_name = status_read.head_commit(child_worktree)
            chain = ref_read.chain_ref_for(child_session_dir.name)
            worktree_ops.fetch_branch(origin, child_worktree, f"HEAD:{chain}", sender=sender)
            if branch_name and not ref_read.branch_exists(origin, branch_name):
                worktree_ops.create_branch_at(origin, branch_name, head_sha)
        except errors.GitError as exc:
            raise ChildRepoError(_unimported(f"import HEAD from {child_worktree}", exc)) from exc
        ref, tip = chain, head_sha
    elif ref_read.branch_exists(child_worktree, branch):
        try:
            worktree_ops.fetch_branch(origin, child_worktree, f"{branch}:{branch}", sender=sender)
        except errors.GitError as exc:
            what = f"fetch {branch!r} from {child_worktree}"
            raise ChildRepoError(_unimported(what, exc)) from exc
        ref, tip = branch, ref_read.branch_tip_sha(origin, branch) or ""
    return child_records.Imported(child_session_dir, ref, tip)


def _unimported(what: str, exc: errors.GitError) -> str:
    """Return why a fetch of a child's work moved no ref.

    Args:
        what: The fetch, as a failure of git names it.
        exc: Why no ref moved.

    Returns:
        Where the ref stays and that the repository holds both commits, for a commit the
        fetch brought that does not contain the ref's; else the fetch and git's own error.
    """
    if isinstance(exc, errors.RefNotContainedError):
        # agent6 never forces a ref, and the fetch brought the commit before the ref's check.
        return (
            f"{exc.ref} stays at {exc.held[:12]}, which the child's last commit"
            f" {exc.fetched[:12]} does not contain. This repository holds both commits."
        )
    return f"{what} failed: {exc}"


def fetch_retained_refs(
    origin: pathlib.Path,
    child_worktree: pathlib.Path,
    child_session_dir: pathlib.Path,
    sender: kinds.JailPolicy,
) -> None:
    """Fetch a child's and its descendants' session-owned refs before the child's clone goes.

    Hidden target refs keep evidence reachable after the clone and its object store go.

    Args:
        origin: The receiving repository.
        child_worktree: The child's clone, holding the retained targets.
        child_session_dir: The child's record.
        sender: The policy a command in the clone runs under.

    Raises:
        ChildRepoError: A descendant is live or a fetch fails.
    """
    descendants = lineage.descendants_of(child_session_dir)
    if any(process.worker_is_alive(child) for child in descendants):
        raise ChildRepoError("a descendant is still running; its worker clone must be retained")
    try:
        for session in (child_session_dir, *descendants):
            worktree_ops.fetch_session_refs(origin, child_worktree, session.name, sender=sender)
    except errors.GitError as exc:
        raise ChildRepoError(
            f"import retained session targets from {child_worktree} failed: {exc}"
        ) from exc
