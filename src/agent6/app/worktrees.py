# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Place children's worktrees and manage a child's files from config to cleanup."""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import re
import shlex
from collections.abc import Callable

from agent6 import child_records, errors, kinds, paths
from agent6.app.parallel import directories
from agent6.app.parallel import launch as child_launch
from agent6.app.parallel import trees as child_trees
from agent6.config import child_snapshot
from agent6.config import model as config_model
from agent6.harness.parallel import repo as child_repo
from agent6.sessions import child_dispatch, lineage, process
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from agent6.vcs.git import ref_read, worktree_ops


def child_worktree_root(cfg: config_model.Config, origin: pathlib.Path, group: str) -> pathlib.Path:
    """Return the base dir for a group of children's worktrees.

    Child group ids, `machine-<id>` and fork ids are all groups, so one prune sweep
    covers them; the dir is scoped by repo id, so another repo's clones never enter
    a sweep.

    Args:
        cfg: The run's config.
        origin: The repository.
        group: The group's name.

    Returns:
        `<worktree base>/<repo id>/<group>`, through operator links up to its anchor.
    """
    return worktree_base(cfg, origin) / group


def worktree_base(cfg: config_model.Config, origin: pathlib.Path) -> pathlib.Path:
    """Return the per-repo directory shared by dispatch, recovery and prune.

    Args:
        cfg: The run's config.
        origin: The repository.

    Returns:
        The worktree base plus the repo id, with links resolved only above the anchor.

    Raises:
        OperatorError: A parent component below a writable root makes the base unsafe.
        ParentTraversalError: A parent component below a writable root affects an implicit base.
        OSError: The anchor cannot be determined.
    """
    configured = cfg.git.worktree.base_dir
    implicit = configured == "auto" or cfg.sandbox.isolation == "container"
    path = base_dir(cfg, origin) if implicit else pathlib.Path(configured)
    if not path.is_absolute():
        # Only leading parents refer to the physical cwd, before any possible link.
        start = pathlib.Path.cwd()
        while path.parts[:1] == ("..",):
            start = start.parent
            path = path.relative_to("..")
        path = start / path
    try:
        _, base = directories.location(cfg, origin, path)
    except directories.ParentTraversalError as exc:
        if implicit:
            raise
        raise errors.OperatorError(
            f'git.worktree.base_dir: {exc}. Use "wt" inside the working directory'
            ' or "../wt" beside it.'
        ) from exc
    return base / paths.repo_id(origin)


def base_dir(cfg: config_model.Config, origin: pathlib.Path) -> pathlib.Path:
    """Return the directory that holds every repository's worktrees for this run."""
    if cfg.sandbox.isolation == "container":
        return paths.checkout_root(origin) / cfg.container.worktree_base_dir
    return paths.worktree_base(cfg.git.worktree.base_dir)


def place(cfg: config_model.Config, origin: pathlib.Path, group: str) -> pathlib.Path:
    """Return where a new group's worktrees go, kept out of the origin's git when inside it.

    A base inside the repository is written to its `.git/info/exclude`, never to a
    `.gitignore`: left visible, the run's own commits would take the worktrees in.

    Args:
        cfg: The run's config.
        origin: The repository.
        group: The group's name.

    Returns:
        `<base>/<repo id>/<group>`.

    Raises:
        OperatorError: A `.gitignore` rule un-ignores the base.
        GitError: Git cannot inspect the repository.
        OSError: The exclude file cannot be written.
    """
    path = child_worktree_root(cfg, origin, group)
    exclude_base(cfg, origin, path.parent.parent)
    return path


def exclude_base(cfg: config_model.Config, origin: pathlib.Path, base: pathlib.Path) -> None:
    """Keep a base inside the checkout out of commits.

    Args:
        cfg: The isolation setting selects the base key to report on failure.
        origin: The repository that needs the local exclusion.
        base: The worktree base directory.

    Raises:
        OperatorError: A `.gitignore` rule un-ignores the base.
    """
    root = paths.checkout_root(origin)
    if base != root and base.is_relative_to(root) and git_read.is_git_repo(root):
        name = base.relative_to(root).as_posix()
        probe = f"{name}/worktree"
        if not git_read.is_ignored(root, probe):
            worktree_ops.exclude_locally(root, f"/{name}/")
            if not git_read.is_ignored(root, probe):
                key = (
                    "[container].worktree_base_dir"
                    if cfg.sandbox.isolation == "container"
                    else "[git.worktree].base_dir"
                )
                raise errors.OperatorError(
                    f"{base} is inside this repository and a .gitignore rule un-ignores it, so"
                    " the run's commits would take the worktrees in. `git check-ignore -v"
                    f" --no-index {probe}` names the rule; remove it, or set {key} to a"
                    " directory git ignores."
                )


def holds(cfg: config_model.Config, tree: pathlib.Path) -> bool:
    """Return whether a directory lies under a base agent6 puts worktrees in.

    Args:
        cfg: The run's config.
        tree: The directory.

    Returns:
        True under `[git.worktree].base_dir`, or, under a container, below a
        `[container].worktree_base_dir` of any checkout above it.
    """
    if cfg.sandbox.isolation == "container":
        return mounted_workspace(cfg, tree) != tree.resolve()
    return tree.resolve().is_relative_to(paths.worktree_base(cfg.git.worktree.base_dir).resolve())


def mounted_workspace(cfg: config_model.Config, tree: pathlib.Path) -> pathlib.Path:
    """Return the workspace a container mounts for a tree: the checkout above every base.

    A child's clone sits under `[container].worktree_base_dir` of its origin, and a child of
    that child under the clone's own; the container mounts the outermost checkout.

    Args:
        cfg: The run's config.
        tree: A checkout commands run in.

    Returns:
        The directory above the first `[container].worktree_base_dir` in the tree's path, or
        the tree itself when its path holds none.
    """
    tree = tree.resolve()
    base = pathlib.PurePosixPath(cfg.container.worktree_base_dir).parts
    parts = tree.parts
    for i in range(1, len(parts) - len(base)):
        if parts[i : i + len(base)] == base:
            return pathlib.Path(*parts[:i])
    return tree


def adopt_orphan_child(
    origin: pathlib.Path,
    cfg: config_model.Config,
    layout: sessions_layout.SessionLayout,
    manifest: sessions_manifest.SessionManifest,
) -> str | None:
    """Import an orphaned child's branch for a later merge.

    A parent death leaves a finished child's branch only in its clone; its record is
    in the origin's state already.

    Args:
        origin: The repository.
        cfg: The run's config.
        layout: The child's layout in the origin.
        manifest: The child's manifest.

    Returns:
        The note to print, or None when the session is not an orphaned child.

    Raises:
        ChildRepoError: The import failed.
    """
    if (
        not manifest.run_branch
        or manifest.parallel is None
        or ref_read.branch_exists(origin, manifest.run_branch)
    ):
        return None
    lineage = manifest.parallel
    clone = child_worktree_root(cfg, origin, lineage.group) / f"child-{lineage.number}"
    if not (clone / ".git").exists() or not ref_read.branch_exists(clone, manifest.run_branch):
        return None
    child_repo.import_run(origin, clone, manifest.run_branch, layout.session_dir, cfg)
    return f"imported orphaned child branch {manifest.run_branch} from {clone}"


def child_sessions(record_state: pathlib.Path, session_id: str) -> tuple[pathlib.Path, ...]:
    """Find a child's record and its descendants' records.

    Args:
        record_state: The state dir the child's record lives under.
        session_id: The child's session id.

    Returns:
        The child's session dir and its descendants'; empty when the child wrote none.
    """
    matches = sessions_layout.session_matches(record_state, session_id)
    if not matches:
        return ()
    child = matches[0].session_dir
    return (child, *lineage.descendants_of(child))


def _sweep_child(
    state: pathlib.Path, clone: directories.Entry, git: directories.Entry
) -> tuple[pathlib.Path, str]:
    """Identify the child's session and jail home before inspecting its work.

    Args:
        state: The origin's state directory.
        clone: The open checkout.
        git: Its open `.git` directory.

    Returns:
        The session directory and the repo id from the launch receipt.

    Raises:
        LaunchError: No exact session or private receipt identifies this checkout.
    """
    group = clone.path.parent.name
    number = int(clone.path.name.removeprefix("child-"))
    spec = child_records.ChildSpec(number, f"{group}-l{number}", clone.path, None)
    layout = sessions_layout.session_layout(state, spec.session_id)
    if layout is None or layout.session_id != spec.session_id:
        raise child_launch.LaunchError(
            "no child session record uniquely identifies this clone; a child may still be starting."
            " Only after confirming no worker needs the clone and all work is saved elsewhere,"
            f" remove the clone with: rm -r -- {shlex.quote(str(clone.path))}"
        )
    refusal = f"no matching private launch receipt for {clone.path}"
    try:
        receipt = child_launch.import_receipt(
            spec, group=group, own_state=state, record_state=state
        )
    except child_launch.LaunchError as exc:
        # A validation error can quote the private launch payload.
        raise child_launch.LaunchError(refusal) from exc
    if (
        not clone.matches(receipt.directory)
        or not git.matches(receipt.git)
        or receipt.state != paths.state_base() / paths.repo_id(clone.destination())
    ):
        raise child_launch.LaunchError(refusal)
    return layout.session_dir, receipt.state.name


def _clone_keep_reason(
    held: directories.Existing, clone: directories.Entry, session: pathlib.Path | None
) -> str:
    """Return why this checkout keeps its group or an empty string if the proof holds.

    Args:
        held: The open paths checked before each Git operation.
        clone: The open checkout and its name for the jailed sender.
        session: The child's session directory, or None for a machine state.

    Returns:
        A missing machine chain, unpreserved files or unreachable commits.

    Raises:
        LaunchError: Git found another checkout or none at all.
    """
    origin = held.origin
    held.check()
    checkout = clone.checkout()
    # Git reports the physical name or the descriptor path. Never stat a returned name.
    if git_read.toplevel(checkout) not in (clone.path, checkout):
        raise child_launch.LaunchError(f"Git did not identify {clone.path} as the checkout root")
    if session is None:
        group = clone.path.parent.name
        # rev-parse alone can resolve a branch named like the missing chain.
        tip = dict(ref_read.list_chain_refs(checkout)).get(group)
        if not tip or ref_read.chain_tip(checkout, ref_read.chain_ref_for(group)) != tip:
            return "no machine chain ref; review this clone before removing it"
    else:
        held.check()
        # A reviewer's end records no tree, and its clone holds no work to keep.
        if session.parent.name != sessions_layout.EVIDENCE_BUCKET and (
            why := child_trees.preserve(origin, checkout, session, held.cfg, sender_root=clone.path)
        ):
            return why
    if not child_trees.tips_preserved(origin, checkout):
        return "commits this repo cannot reach; merge or archive the clone first"
    return ""


def _sweep_group(held: directories.Existing, repo: int, path: pathlib.Path) -> str | None:
    """Return a keep reason, an empty string for a swept group or None for a non-group."""
    group = held.open(repo, path)
    machine_id = path.name.removeprefix("machine-") if path.name.startswith("machine-") else ""
    prefix = "state-" if machine_id else "child-"
    entries = group.entries()
    if path / ".git" in entries or not any(p.name.startswith(prefix) for p in entries):
        return None
    state = paths.state_dir(held.origin)
    pattern = r"state-[0-9]{4,}" if machine_id else r"child-[1-9][0-9]*"
    clones: dict[directories.Entry, pathlib.Path | None] = {}
    homes: list[directories.Entry] = []
    for item in entries:
        if not re.fullmatch(pattern, item.name):
            return f"unexpected entry: {item}"
        clone = held.open(group.fd, item)
        git = held.open(clone.fd, clone.path / ".git")
        held.check()
        if machine_id:
            clones[clone] = None
            repo_id = paths.repo_id(clone.destination())
        else:
            clones[clone], repo_id = _sweep_child(state, clone, git)
        if home := held.jail_home(repo_id):
            homes.append(home)

    def keep_reason() -> str:
        if group.entries() != entries:
            return "the group contents changed during the sweep"
        if machine_id and process.worker_is_alive(
            sessions_layout.machines_root(state) / machine_id
        ):
            return "live machine; stop it before pruning"
        for session in clones.values():
            if session is None:
                continue
            records = child_sessions(state, session.name)
            if not records or records[0] != session:
                return f"the child session changed during the sweep: {session}"
            if any(process.worker_is_alive(d) for d in records):
                return "live child or descendant; stop it before pruning"
            if child_trees.awaits_steer(session, path.name):
                return "the parent still needs this clone for its pending or stopped child"
        return ""

    if why := keep_reason():
        return why
    policy = dataclasses.replace(git_policy.current_policy(), check_checkout=held.check)
    with git_policy.use(policy):
        for clone, session in clones.items():
            if why := _clone_keep_reason(held, clone, session):
                return why
    if why := keep_reason():
        return why
    for entry in (*homes, *clones):
        held.remove(entry)
    held.check()
    return "" if group.remove_group() else "the group is not empty"


def sweep_group_clones(
    origin: pathlib.Path,
    cfg: config_model.Config,
    *,
    note_keep: Callable[[pathlib.Path, str], None] = lambda _path, _why: None,
) -> tuple[int, int]:
    """Remove idle child and machine groups only when the origin retains their work.

    A spawn timeout can leave a live child before its first write. Even a reachable
    branch cannot replace the child's session directory or private launch receipt.

    Args:
        origin: The repository.
        cfg: The run's config.
        note_keep: Receives each kept group path and its reason.

    Returns:
        `(swept, kept)` group counts. Only a removed group counts as swept.

    Raises:
        OperatorError: The worktree base or repository directory is unsafe.
        OSError: The repository's groups could not be listed.
    """
    base = worktree_base(cfg, origin)
    swept = kept = 0
    with contextlib.ExitStack() as handles:
        held = directories.Existing(handles, cfg, origin)
        try:
            repo = held.open(held.base(base.parent), base)
        except FileNotFoundError:
            return 0, 0
        for path in repo.entries(directories_only=True):
            try:
                with contextlib.ExitStack() as group:
                    why = _sweep_group(held.for_group(group), repo.fd, path)
            except (OSError, child_dispatch.DispatchRecordError, child_launch.LaunchError) as exc:
                why = str(exc) or type(exc).__name__
            except errors.GitError as exc:
                why = (
                    f"git could not check its commits: {exc}; review this clone before removing it"
                )
            if why is None:
                continue
            if why:
                kept += 1
                note_keep(path, why)
            else:
                swept += 1
    return swept, kept


@dataclasses.dataclass(frozen=True, slots=True)
class ChildConfig:
    """The generated child config path and its serialization loss notes."""

    path: pathlib.Path
    notes: tuple[str, ...]


def write_child_config(
    cfg: config_model.Config,
    spec: child_records.ChildSpec,
    *,
    explicit_leaves: frozenset[str],
    into: pathlib.Path,
    publish: Callable[[pathlib.Path, str], None] = child_launch.write_private,
) -> ChildConfig:
    """Write the origin's explicit settings and non-default child values to `--config`.

    The clone's per-repo config is empty; unset defaults stay defaults in the child.

    Args:
        cfg: The origin's effective config.
        spec: The child.
        explicit_leaves: The dotted leaves the origin's config layers set.
        into: The child's private launch dir, created private when missing.
        publish: Write the file under the launcher's ownership.

    Returns:
        The config file's path and serialization loss notes.

    Raises:
        LaunchError: The dir cannot be private.
    """
    child_cfg = cfg.with_model_settings(kinds.session_kind(spec.mode).role, spec.settings)
    if spec.mode == "reviewer" and cfg.review.reviewers and spec.settings is not None:
        # A reviewer's selection must not change the routes counted toward its parent's quorum.
        reviewer = cfg.models.resolve("reviewer")
        reviewers = tuple(
            entry.model_copy(update={"model": f"{settings.provider}/{settings.model}"})
            if (settings := entry.resolve(reviewer)) is not None
            else entry
            for entry in cfg.review.reviewers
        )
        child_cfg = child_cfg.model_copy(
            update={"review": cfg.review.model_copy(update={"reviewers": reviewers})}
        )
    # The import fetches the child's branch, so branch_per_run stays on.
    child_cfg = child_cfg.model_copy(
        update={"git": child_cfg.git.model_copy(update={"branch_per_run": True})}
    )
    # A child has no `parallel` tool, so it ranks nothing and needs no judges.
    parallel = child_cfg.harness.parallel.model_copy(update={"judges": ()})
    child_cfg = child_cfg.model_copy(
        update={"harness": child_cfg.harness.model_copy(update={"parallel": parallel})}
    )
    config_path = into / f"child-{spec.number}-config.toml"
    snapshot = child_snapshot.build(child_cfg, explicit_leaves=explicit_leaves)
    publish(config_path, snapshot.text)
    return ChildConfig(config_path, snapshot.notes)


def _child_files(
    held: directories.Existing,
    state: pathlib.Path,
    private: pathlib.Path,
    number: int,
) -> tuple[list[directories.Entry], directories.Entry | None]:
    """Return the held child files and launch group, skipping absent entries."""
    files: list[directories.Entry] = []
    if home := held.jail_home(state.name):
        files.append(home)
    group = None
    with contextlib.suppress(FileNotFoundError):
        files.append(held.open(held.base(state.parent), state))
    with contextlib.suppress(FileNotFoundError):
        base = held.base(private.parents[2])
        owner = held.open(base, private.parents[1])
        launch = held.open(owner.fd, private.parent)
        group = held.open(launch.fd, private)
        child_launch.private_dir(private, fd=group.fd)
        for suffix in ("-config.toml", ".json"):
            with contextlib.suppress(FileNotFoundError):
                files.append(held.open(group.fd, private / f"child-{number}{suffix}", file=True))
    return files, group


def cleanup(
    spec: child_records.ChildSpec,
    receipt: child_launch.CloneReceipt,
    *,
    origin: pathlib.Path,
    record_state: pathlib.Path,
    launch_dir: pathlib.Path,
    cfg: config_model.Config,
    note_keep: Callable[[pathlib.Path, str], None] = lambda _path, _why: None,
    launching: Callable[[], bool] = lambda: False,
) -> None:
    """Tear down an imported child's clone, launch files and the state its receipt names.

    Best-effort. The group dir and the group's launch dir go once empty and no sibling is still
    launching, else the dispatch's last settle removes them; the directories above them stay,
    since another dispatch may hold them open.

    Args:
        spec: The child whose import succeeded.
        receipt: The same grant that supplied the child's memory.
        origin: The repository that must reach every clone tip.
        record_state: The state dir holding the child's record, which stays.
        note_keep: Receives the path and reason when cleanup stops.
        launch_dir: The group's private launch dir.
        cfg: The run's config.
        launching: Whether a sibling in the same dispatch has yet to settle its launch.
    """
    records = child_sessions(record_state, spec.session_id)
    if any(process.worker_is_alive(record) for record in records):
        note_keep(spec.worktree, "live descendant; stop it before cleanup")
        return
    session = (
        records[0]
        if records
        else sessions_layout.bucket_dir(record_state, "runs") / spec.session_id
    )
    with contextlib.ExitStack() as handles:
        held = directories.Existing(handles, cfg, origin)
        path = spec.worktree
        try:
            if child_trees.awaits_steer(session, launch_dir.name, importing=True):
                note_keep(path, "the parent still needs the checkout for continuation")
                return
            if receipt.state.parent != paths.state_base() or receipt.state in (
                record_state,
                launch_dir.parent.parent,
            ):
                note_keep(path, f"invalid child state directory: {receipt.state}")
                return
            group, clone = held.checkout(path, receipt)
            files, private = _child_files(held, receipt.state, launch_dir, spec.number)
            held.check()
            root = git_read.toplevel(clone.checkout())
            if root is None or not root.samefile(clone.destination()):
                note_keep(path, "Git did not identify this directory as the checkout root")
                return
            # A reviewer's end records no tree, and its clone holds no work to keep.
            if spec.mode == "run" and (
                why := child_trees.preserve(
                    origin, clone.checkout(), session, cfg, sender_root=path
                )
            ):
                note_keep(path, why)
                return
            held.check()
            if not child_trees.tips_preserved(origin, clone.checkout()):
                note_keep(path, "commits this repo cannot reach; merge or archive the clone first")
                return
            held.check()
            for entry in (clone, *files):
                path = entry.path
                entry.remove()
            # A sibling still launching writes into both groups: the dispatch's last settle
            # removes them.
            if not launching():
                for level in (private, group):
                    if level is not None:
                        path = level.path
                        level.remove_group()
        except errors.GitError as exc:
            note_keep(path, f"git could not check its commits: {exc}")
        except (OSError, child_dispatch.DispatchRecordError, child_launch.LaunchError) as exc:
            note_keep(path, str(exc))
