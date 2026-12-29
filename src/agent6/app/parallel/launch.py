# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The facts a parent hands a child, in one private file named by `AGENT6_LAUNCH`.

The bootstrap (`agent6.ui.cli.child_agent`) reads it to start the run; the child's config load
and manifest write read it again, so the grouping survives a parent death. A run outside
a child has no launch file. The task and pins travel here, never on the host argv, under the
state base every jail hides.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import signal
import stat
import sys
from collections.abc import Callable

import pydantic

from agent6 import budget_usage, child_records, errors, kinds, paths, portable
from agent6.config import model as config_model
from agent6.config import validation
from agent6.sessions import ipc_approvals, journal, layout, manifest
from agent6.vcs.git import status_read

ENV = "AGENT6_LAUNCH"
PARENT_EXIT_SIGNAL = signal.SIGUSR1
# The fixed bootstrap: `-P` keeps the cwd off `sys.path`, `-E` ignores `PYTHONPATH` and its
# siblings, so nothing in the clone or the environment chooses what the child imports.
BOOTSTRAP = "agent6.ui.cli.child_agent"
_FILE_MODE = 0o600
_DIR_MODE = 0o700


class LaunchError(validation.ConfigError):
    """A launch file or its directory is missing, malformed, foreign-owned or exposed."""


class ParentExited(KeyboardInterrupt):
    """The child received the death signal of its watch thread."""


class CloneReceipt(pydantic.BaseModel, frozen=True, extra="forbid"):
    """The independent checkout and state the parent granted for this execution.

    Attributes:
        state: The clone's project state directory.
        directory: The device and inode of the checkout directory.
        git: The device and inode of the checkout's git directory.
    """

    state: pathlib.Path
    directory: tuple[int, int]
    git: tuple[int, int]

    @classmethod
    def capture(cls, root: pathlib.Path) -> CloneReceipt:
        """Identify a plain clone without accepting links in place of it or its git dir.

        Args:
            root: The checkout granted to the child.

        Returns:
            The clone's state and directory identities.

        Raises:
            LaunchError: The checkout is missing or is not an independent clone.
        """
        try:
            directory, git = root.lstat(), (root / ".git").lstat()
        except OSError as exc:
            raise LaunchError(f"child clone is missing: {root}") from exc
        if not (stat.S_ISDIR(directory.st_mode) and stat.S_ISDIR(git.st_mode)) or (
            paths.project_root(root) != root.resolve()
        ):
            raise LaunchError(f"not an independent child clone: {root}")
        try:
            (root / ".git" / "commondir").lstat()
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise LaunchError(f"cannot check the child clone's common directory: {root}") from exc
        else:
            raise LaunchError(f"not an independent child clone: {root}")
        return cls(
            state=paths.state_base() / paths.repo_id(root),
            directory=(directory.st_dev, directory.st_ino),
            git=(git.st_dev, git.st_ino),
        )


class ChildLaunch(pydantic.BaseModel, frozen=True, extra="forbid"):
    """What a child needs to start, and what it knows about itself that no config layer holds.

    **Support: durable but private.** Written by the parent for one spawn; the child reads it,
    the parent reads it again to import or continue that child, and the lists of open questions
    read `parent_answers`.

    Attributes:
        worktree: The child's clone, the run's cwd.
        clone: The receipt for this checkout; an unbound launch cannot drive a checkout.
        record_state: The state dir of the repository that dispatched the child, where the
            child's record lives from its first event.
        repository: The repository of the dispatching checkout; None in a file written before the
            key.
        session_id: The child's session id.
        task: The task text, exactly as the child's manifest records it.
        task_source: Who supplied the task.
        parent_task_id: The task this child holds in the parent's graph, if any.
        sibling_notice: The other children at launch, separate from the task and pins.
        saved_notice: The commit the parent holds for a continued child, as the child's model
            reads it; empty when the parent holds none beyond the child's base.
        pins: The parent's pins, out of band of the task.
        max_usd: The parent's forwarded `--max-usd`; None keeps the config's.
        allowance: What the parent had left when the child started, which sets every cap;
            None for the config's caps.
        auto_approve: Whether the parent ran with `--auto-approve`.
        away: The child's away mode: `wait` parks a question for `agent6 attach`, `deny`
            answers it empty.
        standing_dir: The dir that holds the standing answers of the run that answers this
            child's prompts; None for a child nobody answers.
        config: The child's config snapshot, beside this file; the child's sole `--config`.
        preset: The preset the parent runs with, which the child applies in place of selecting
            one; "" in a file written before the key, where the child selects its own.
        settings: What the driving role runs with.
        driver_role: The role that names those settings, which the child's manifest records.
        parent: The session every listing nests the child under.
        ancestors: The executions above the child's, the top one first and the one that launches
            it last; empty for a judge of `agent6 sessions compare`, which no execution launches.
        group: The group the child belongs to.
        number: The child's number, from 1.
        gate_source: Where the verify gate in the snapshot came from; "" for none.
        operator_task: The task's words before composition; None when they are the task.
        limits: The turn cap and deadline the child runs under; None for the config's own.
        contract: The bounded conversation a `reviewer` child drives; None for a run child.
        continuation: The next instruction for the same child; empty starts a new session.
        parent_answers: Whether the parent's model holds `answer_child`, so the child's
            `ask_user` questions go to it.
    """

    worktree: pathlib.Path
    clone: CloneReceipt | None = None
    record_state: pathlib.Path
    repository: pathlib.Path | None = None
    session_id: str = pydantic.Field(min_length=1)
    task: str = pydantic.Field(min_length=1)
    task_source: child_records.DispatchSource = "operator"
    parent_task_id: str | None = None
    sibling_notice: str = ""
    saved_notice: str = ""
    pins: tuple[str, ...] = ()
    max_usd: float | None = None
    allowance: budget_usage.BudgetAllowance | None = None
    auto_approve: bool = False
    away: ipc_approvals.AwayMode = "wait"
    standing_dir: pathlib.Path | None
    config: pathlib.Path
    preset: str = ""
    settings: kinds.ModelSettings
    driver_role: str = pydantic.Field(min_length=1)
    parent: str = pydantic.Field(min_length=1)
    ancestors: tuple[journal.ExecutionRef, ...] = ()
    group: str = pydantic.Field(min_length=1)
    number: int = pydantic.Field(ge=1)
    gate_source: manifest.GateSource = ""
    operator_task: str | None = None
    limits: child_records.ChildLimits | None = None
    contract: kinds.ConversationContract | None = None
    continuation: str = ""
    parent_answers: bool = False

    def mismatch(
        self, spec: child_records.ChildSpec, *, group: str, record_state: pathlib.Path
    ) -> str:
        """Return the first mismatched launch field, or an empty string for this child.

        Compare the granted names, never the checkout their paths resolve to at import.

        Args:
            spec: The child the dispatcher started.
            group: The dispatch group id.
            record_state: The state directory holding the child's session.

        Returns:
            The field name, or "" for a match.
        """
        for field, saved, expected in (
            ("group", self.group, group),
            ("number", self.number, spec.number),
            ("session_id", self.session_id, spec.session_id),
            ("worktree", self.worktree, spec.worktree),
            ("record_state", self.record_state, record_state),
        ):
            if saved != expected:
                return field
        return ""

    def checked_clone(self, root: pathlib.Path) -> CloneReceipt:
        """Return the original grant, never a state dir selected by a replacement checkout.

        Args:
            root: The checkout the child would use.

        Returns:
            The receipt recorded for this checkout.

        Raises:
            LaunchError: The launch is unbound or its checkout changed.
        """
        if (
            self.clone is None
            or root.resolve() != self.worktree.resolve()
            or (CloneReceipt.capture(root) != self.clone)
        ):
            raise LaunchError(f"child clone does not match its private launch: {root}")
        return self.clone


def is_child() -> bool:
    """Return whether this process runs a child session."""
    return bool(os.environ.get("AGENT6_CHILD"))


def can_dispatch_work(mode: str) -> bool:
    """Return whether this execution can start child work outside a review panel."""
    return mode == "run" and not is_child() and not os.environ.get(ENV)


def operator_task(launch: ChildLaunch | None) -> bool:
    """Return whether the operator supplied this task, including in a child."""
    if launch is None:
        return not is_child()
    return launch.contract is None and launch.task_source == "operator"


def dispatch_authority(
    cfg: config_model.Config, *, mode: str, session_id: str, root: pathlib.Path
) -> child_records.DispatchAuthority:
    """Resolve authority from the private launch, never from a tool or steer argument.

    Args:
        cfg: The effective configuration, including review authorization.
        mode: The execution mode.
        session_id: The execution's session id, bound to its launch.
        root: The execution's checkout, bound to its launch.

    Returns:
        Work authority only in top-level runs; operator and scheduled panels also in ask/plan.
    """
    launch = read()
    in_child = launch is not None or is_child()
    worker = mode == "run"
    if in_child:
        worker = (
            worker
            and launch is not None
            and launch.contract is None
            and launch.session_id == session_id
            and launch.worktree.resolve() == root.resolve()
        )
    deadline = launch.limits.deadline_at if launch is not None and launch.limits else None
    operator_panel = operator_task(launch) and cfg.models.resolve("reviewer") is not None
    return child_records.DispatchAuthority(
        work=can_dispatch_work(mode),
        panels=(worker or (not in_child and mode in ("ask", "plan")))
        and (cfg.review.when != "never" or operator_panel),
        deadline_at=deadline,
    )


def apply_limits(
    cfg: config_model.Config, limits: child_records.ChildLimits | None
) -> config_model.Config:
    """Return the config with `harness.max_turns` clamped to the child's cap.

    Args:
        cfg: The child's loaded config.
        limits: The child's limits; None, or one without a turn cap, leaves the config alone.

    Returns:
        The config, the same object when nothing changes.
    """
    if limits is None or limits.max_turns is None:
        return cfg
    turns = limits.clamp_turns(cfg.harness.max_turns)
    if turns == cfg.harness.max_turns:
        return cfg
    return cfg.model_copy(update={"harness": cfg.harness.model_copy(update={"max_turns": turns})})


def bootstrap_argv() -> list[str]:
    """Return the fixed host argv that starts a child; the child's facts travel in its file."""
    return [sys.executable, "-P", "-E", "-m", BOOTSTRAP]


def private_dir(path: pathlib.Path, *, fd: int | None = None) -> None:
    """Create the dir `0700`, or accept one this user owns that nobody else can write.

    Args:
        path: The dir; missing parents are created with the process's umask.
        fd: Check this open directory instead of creating it.

    Raises:
        LaunchError: The path is a symlink, not a dir, foreign-owned or writable by others.
    """
    if fd is not None:
        _check_stat(path, os.fstat(fd), directory=True, exposed=0o022)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(FileExistsError):
        path.mkdir(mode=_DIR_MODE)
    _check_private(path, directory=True, exposed=0o022)


def write_private(path: pathlib.Path, text: str) -> None:
    """Write a `0600` file under a private dir, never through a symlink at its path.

    The text is written to a sibling created exclusively and then renamed, so a planted
    link at the path is replaced, not followed.

    Args:
        path: The file.
        text: Its content.
    """
    private_dir(path.parent)
    portable.atomic_write(path, text, mode=_FILE_MODE)


def write(
    directory: pathlib.Path,
    launch: ChildLaunch,
    *,
    publish: Callable[[pathlib.Path, str], None] = write_private,
) -> pathlib.Path:
    """Write the launch file `AGENT6_LAUNCH` names, as `child-<n>.json` under a private dir.

    Args:
        directory: The group's launch dir (`layout.launch_dir`), created private when missing.
        launch: The child's facts.
        publish: Write the file under the launcher's ownership.

    Returns:
        The file's path.

    Raises:
        LaunchError: The dir cannot be private.
    """
    path = directory / f"child-{launch.number}.json"
    publish(path, launch.model_dump_json(indent=2) + "\n")
    return path


def read() -> ChildLaunch | None:
    """Return the launch file `AGENT6_LAUNCH` names, or None outside a child.

    Returns:
        The child's facts, or None when the variable is unset.

    Raises:
        LaunchError: The variable names a missing, malformed, foreign-owned or exposed file.
    """
    raw = os.environ.get(ENV)
    if not raw:
        return None
    return read_file(pathlib.Path(raw))


def repository(checkout: pathlib.Path) -> pathlib.Path:
    """Return the repository a checkout belongs to.

    A child's clone does not name it, so the child's launch does.

    Args:
        checkout: The checkout this process works in.

    Returns:
        The repository, resolved: the checkout itself where it is one of its own. A pack there
        stops nothing.

    Raises:
        LaunchError: This process is a child and its launch file is unusable.
    """
    launch = read()
    if launch is not None and launch.repository is not None:
        return launch.repository.resolve()
    return paths.project_root(checkout, allow_pack=True)


def read_file(path: pathlib.Path) -> ChildLaunch:
    """Validate and return a launch file: a regular `0600` file of this user's in a private dir.

    Args:
        path: The file.

    Returns:
        The child's facts.

    Raises:
        LaunchError: The file is missing, a symlink, foreign-owned, readable by others or
            malformed, or its dir is writable by others.
    """
    text = read_private(path)
    try:
        return ChildLaunch.model_validate_json(text)
    except pydantic.ValidationError as exc:
        raise LaunchError(f"invalid child launch {path}: {errors.validation_words(exc)}") from exc


def import_receipt(
    spec: child_records.ChildSpec,
    *,
    group: str,
    own_state: pathlib.Path,
    record_state: pathlib.Path,
) -> CloneReceipt:
    """Read the store granted to this child, independent of the checkout's current contents.

    Args:
        spec: The imported child.
        group: The dispatch group id.
        own_state: The dispatcher's store, which holds the launch.
        record_state: The store holding the child's session.

    Returns:
        The receipt for carry-back and cleanup.

    Raises:
        LaunchError: The private launch does not identify this child's store.
    """
    path = layout.launch_dir(own_state, group) / f"child-{spec.number}.json"
    try:
        launch = read_file(path)
    except OSError as exc:
        raise LaunchError(f"cannot read child launch {path}: {exc}") from exc
    if field := launch.mismatch(spec, group=group, record_state=record_state):
        raise LaunchError(f"child launch {path} has a different {field}")
    if launch.clone is None:
        raise LaunchError(f"child launch {path} names no state directory")
    if launch.clone.state in (own_state, record_state):
        raise LaunchError(
            f"child launch {path} names a parent state directory: {launch.clone.state}"
        )
    return launch.clone


def read_private(path: pathlib.Path) -> str:
    """Return a private file's text after checking the file and its dir.

    Args:
        path: The file.

    Returns:
        The text.

    Raises:
        LaunchError: The file or its dir fails the private-file checks.
    """
    _check_private(path.parent, directory=True, exposed=0o022)
    _check_private(path, directory=False, exposed=0o077)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        raise LaunchError(f"invalid child launch {path}: {exc.strerror or exc}") from exc
    try:
        # The open file is checked again: the path check and the read must see one inode.
        _check_stat(path, os.fstat(fd), directory=False, exposed=0o077)
    except LaunchError:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as fh:
        return fh.read().decode("utf-8", errors="replace")


def _check_private(path: pathlib.Path, *, directory: bool, exposed: int) -> None:
    """Check a path without following a symlink at it.

    Args:
        path: The path.
        directory: Whether a dir is expected, else a regular file.
        exposed: The mode bits that must be clear.

    Raises:
        LaunchError: The path is missing or fails `_check_stat`.
    """
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise LaunchError(f"invalid child launch {path}: {exc.strerror or exc}") from exc
    _check_stat(path, st, directory=directory, exposed=exposed)


def _check_stat(path: pathlib.Path, st: os.stat_result, *, directory: bool, exposed: int) -> None:
    """Refuse a symlink, the wrong kind, a foreign owner or a mode with `exposed` bits set.

    Args:
        path: The path, for the message.
        st: Its stat result.
        directory: Whether a dir is expected, else a regular file.
        exposed: The mode bits that must be clear.

    Raises:
        LaunchError: One of those.
    """
    kind = "directory" if directory else "file"
    if stat.S_ISLNK(st.st_mode):
        raise LaunchError(f"invalid child launch {path}: a symlink where a {kind} must be")
    if directory != stat.S_ISDIR(st.st_mode) or not (directory or stat.S_ISREG(st.st_mode)):
        raise LaunchError(f"invalid child launch {path}: not a regular {kind}")
    if st.st_uid != os.geteuid():
        raise LaunchError(f"invalid child launch {path}: owned by uid {st.st_uid}, not this user")
    if st.st_mode & exposed:
        raise LaunchError(
            f"invalid child launch {path}: mode {stat.S_IMODE(st.st_mode):04o} lets others"
            f" {'write' if directory else 'read'} it"
        )


def no_commit_refusal(asked: str) -> str:
    """Return the refusal to start children in a repository that has no commit.

    Args:
        asked: What asked for them: `--parallel` or `/parallel`.

    Returns:
        The refusal, naming the fix.
    """
    return (
        f"{asked} starts each child from a commit, and this repository has none. Commit first"
        f' (`git add -- FILE... && git commit -m "initial commit"`), or run without {asked}.'
    )


def parallel_message_refusal(cwd: pathlib.Path) -> str | None:
    """Return why a first prompt that is a `/parallel` message starts no run here, or None.

    A front-end that starts one run per segment asks once, before the first.

    Args:
        cwd: The workspace.

    Returns:
        The refusal; None also where git cannot read the workspace, which the run's own checks
        refuse with the reason.
    """
    try:
        head, _branch = status_read.head_commit(cwd)
    except errors.GitError:
        return None
    return None if head else no_commit_refusal("/parallel")
