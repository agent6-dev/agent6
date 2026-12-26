# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Plan and dispatch groups of children on individual watch threads."""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import functools
import pathlib
import threading
from collections.abc import Callable, Generator

from agent6 import child_records, directive, errors, kinds, paths, task_text
from agent6.app import reporter as app_reporter
from agent6.app import role_providers, worktrees
from agent6.app.parallel import child_runtime, directories, preparation
from agent6.app.parallel import launch as child_launch
from agent6.app.parallel import relay as child_watch
from agent6.app.parallel import resume as child_resume
from agent6.app.parallel import wait as child_wait
from agent6.config import model as config_model
from agent6.config import validation
from agent6.harness.parallel import repo as child_repo
from agent6.models import validate
from agent6.prompts import notices
from agent6.sandbox import detect, jail_launcher
from agent6.sessions import event_log, ipc, ipc_approvals, journal, journal_operator
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.tools import policy as tools_policy
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import read as git_read
from agent6.viewmodel import children as vm_children
from agent6.viewmodel.session import status as session_status


class ParallelError(child_records.SelectionError):
    """The group could not be set up: over the child cap, or a route that names nothing."""


@dataclasses.dataclass(frozen=True, slots=True)
class GroupSpawner:
    """Start groups of children in the background, and end what still runs at teardown.

    Attributes:
        cfg: The parent's config, which each new child starts from.
        launch: Starts one group under a config and returns its children at once.
        teardown: Set to end every child's watch now, without the stop's grace.
        reporter: Where a submission's model warnings go.
    """

    cfg: config_model.Config
    launch: Callable[..., list[child_records.StartedChild]]
    teardown: threading.Event
    reporter: app_reporter.Reporter

    def under(self, cfg: config_model.Config) -> GroupSpawner:
        """Return this spawner for children that start from another config of the parent."""
        return dataclasses.replace(self, cfg=cfg)

    def start(
        self, children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        """Return the children of one resolved group, started in the background."""
        return self.launch(self.cfg, children, group, at=at)

    def resolve(self, children: list[child_records.ChildTask]) -> list[child_records.ChildTask]:
        """Return a submission with its selectors resolved and checked, before any clone."""
        return resolve(self.cfg, self.reporter, children)

    def __call__(
        self, children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        """Start the children as one group.

        Args:
            children: The children, in child order.
            group: The group id, `p<seq>`.
            at: The commit each clone is detached at.

        Returns:
            The started children, at once.
        """
        return self.start(self.resolve(children), group, at=at)

    def close(self) -> None:
        """End every child still running: its watch stops it by signal and imports nothing."""
        self.teardown.set()


def _watch_child(
    run: Callable[[], child_records.ChildResult],
    result: concurrent.futures.Future[child_records.ChildResult],
    session_id: str,
    parent_events: event_log.EventSink | None,
) -> None:
    """Report the child's end before making its result available to its parent.

    Args:
        run: The child execution on this thread.
        result: The result the parent waits on.
        session_id: The child's id.
        parent_events: The parent execution's sink when it has one.
    """
    try:
        try:
            ended = run()
        except Exception as exc:
            if parent_events is not None:
                parent_events.emit(
                    journal_operator.ParallelChildActivity(
                        child=session_id, activity="failed", detail=str(exc)
                    )
                )
            raise
        if parent_events is not None:
            parent_events.emit(_end_activity(session_id, ended))
        result.set_result(ended)
    except BaseException as exc:
        result.set_exception(exc)


@contextlib.contextmanager
def _watched(
    watch: child_watch.ChildWatch | None, child_dir: pathlib.Path, *, parent_answers: bool
) -> Generator[child_runtime.PollChild | None]:
    """Give one child's wait its side of the parent's watch.

    Args:
        watch: The parent's watch, or None when nobody answers the child.
        child_dir: The child's session dir.
        parent_answers: Whether the parent's model answers the questions the child's model asks.

    Yields:
        The watch as each poll calls it. A child its parent's model answers gets a last read
        once it has ended, so a question or an answer inside the last poll interval is journaled.
    """
    if watch is None or not parent_answers:
        yield watch
        return
    yield functools.partial(watch, parent_answers=True)
    watch.last_read(child_dir)


def _end_activity(
    session_id: str, ended: child_records.ChildResult
) -> journal_operator.ParallelChildActivity:
    """Return the activity row that tells a parent's journal how its child ended."""
    end = ended.end
    if end.status == "finished":
        return journal_operator.ParallelChildActivity(
            child=session_id, activity="finished", detail=ended.report
        )
    if end.status == "stopped":
        # A direct stop says no more than the activity.
        stop = child_records.STOP_WORDS[end.stopped_by] if end.stopped_by else ""
        return journal_operator.ParallelChildActivity(
            child=session_id, activity="stopped", detail=stop
        )
    if end.status == "never_started":
        # A launch's error already says what stopped it.
        why = end.error or (child_records.STOP_WORDS[end.stopped_by] if end.stopped_by else "")
        return journal_operator.ParallelChildActivity(
            child=session_id, activity="never_started", detail=why
        )
    return journal_operator.ParallelChildActivity(
        child=session_id, activity="failed", detail=end.words
    )


def _specs_with_siblings(
    parent_dir: pathlib.Path,
    specs: list[child_records.ChildSpec],
    children: list[child_records.ChildTask],
) -> list[child_records.ChildSpec]:
    """Attach the parent's other children to each launch.

    Args:
        parent_dir: The parent whose records name the earlier children.
        specs: The child launches in this batch.
        children: The tasks in launch order.

    Returns:
        The specs with a notice for each child that has siblings.
    """
    siblings: dict[str, tuple[str, str]] = {}
    for row in vm_children.children_of(parent_dir):
        if row.status == "queued":
            state = "queued"
        elif row.status in {"unreadable", "unreported", "?"}:
            state = "end unknown"
        elif row.status in session_status.LIVE_STATUS_WORDS or row.status in {
            "created",
            "not started",
            "parked",
        }:
            state = "not ended"
        else:
            state = "ended"
        siblings[row.session_id] = (state, row.task)
    # A new batch has ids before any of its journals exist.
    siblings.update(
        (spec.session_id, ("not ended", child.task))
        for spec, child in zip(specs, children, strict=True)
    )
    if len(siblings) < 2:
        return specs
    rows = {
        sid: f"[{sid}] {state}: {task_text.clip_title(task_text.task_headline(task))}"
        for sid, (state, task) in siblings.items()
    }
    launches: list[child_records.ChildSpec] = []
    for spec in specs:
        lines = [line for sid, line in rows.items() if sid != spec.session_id]
        launches.append(
            dataclasses.replace(
                spec, sibling_notice=notices.render(notices.Topic.SIBLINGS, "\n".join(lines))
            )
        )
    return launches


@contextlib.contextmanager
def _prepared_workspaces(
    specs: list[child_records.ChildSpec],
    children: list[child_records.ChildTask],
    cfg: config_model.Config,
    origin: pathlib.Path,
    group: str,
    parent: str,
    record_state: pathlib.Path,
) -> Generator[list[child_resume.Workspace | None]]:
    """Own restored checkouts until each watch thread takes over.

    Args:
        specs: Launch specifications in dispatch order.
        children: Tasks in the same order, including continuations.
        cfg: The parent's configuration.
        origin: The parent's repository.
        group: The dispatch group id.
        parent: The parent session id.
        record_state: Where the parent and children keep their records.

    Yields:
        The pending workspace per child, cleared on handoff.

    Raises:
        ParallelError: A continuation could not be prepared.
    """
    owner = directories.Group(len(specs))
    pending: list[child_resume.Workspace | None] = [
        child_resume.Workspace(
            preparation.Attempt(
                spec, child_wait.child_dir(record_state, spec.session_id, mode=spec.mode), owner
            )
        )
        for spec in specs
    ]
    try:
        try:
            private = sessions_layout.launch_dir(paths.state_dir(origin), group)
            if specs:
                root = specs[0].worktree.parent
                owner.open(cfg, origin, root, private)
                # Git rejects even an ignore probe beyond a link.
                if not owner.error:
                    worktrees.exclude_base(cfg, origin, root.parent.parent)
            for index, child in enumerate(children):
                if child.continuation is not None:
                    workspace = pending[index]
                    assert workspace is not None
                    pending[index] = child_resume.prepare(
                        workspace.attempt,
                        child.continuation,
                        origin=origin,
                        private=private,
                        parent=parent,
                        record_state=record_state,
                        copy_objects=child_repo.copies_objects(cfg),
                    )
        except (
            child_launch.LaunchError,
            child_repo.ChildRepoError,
            errors.GitError,
            errors.OperatorError,
            OSError,
        ) as exc:
            raise ParallelError(str(exc)) from exc
        yield pending
    except BaseException as exc:
        for workspace in reversed(pending):
            if workspace:
                workspace.attempt.abort(exc)
        raise


def resolve(
    cfg: config_model.Config,
    reporter: app_reporter.Reporter,
    children: list[child_records.ChildTask],
) -> list[child_records.ChildTask]:
    """Return the validated child settings before any part of a request launches.

    Args:
        cfg: The parent's configuration.
        reporter: Where to send model warnings.
        children: The requested tasks in dispatch order.

    Returns:
        The tasks with their resolved settings, in request order.

    Raises:
        ParallelError: A selector or route is invalid.
        WorkImportError: The backend cannot import work under the sender's isolation.
    """
    # The routes are validated before any clone; no model cache warns and proceeds.
    try:
        settings = [child.settings or cfg.child_settings(child.model) for child in children]
    except validation.ConfigError as exc:
        raise ParallelError(str(exc)) from exc
    # An id the run's model names, not a role's, passes its provider's own check.
    for child, chosen in zip(children, settings, strict=True):
        _, selector = directive.split_selector((child.model or "").strip())
        if (
            child.task_source == "model"
            and chosen is not None
            and selector not in cfg.models.roles
            and (refusal := role_providers.model_id_refusal(cfg, chosen.route))
        ):
            raise ParallelError(refusal)
    verdict = validate.validate_spec_models(
        [s.route if s is not None else None for s in settings], cfg
    )
    if verdict.refused:
        raise ParallelError(validate.refusal_message(verdict, directive=True))
    if cfg.git.backend == "gitoxide" and any(child.contract is None for child in children):
        try:
            isolation = tools_policy.host_isolation(cfg)
        except (detect.IsolationUnavailableError, jail_launcher.JailUnavailableError) as exc:
            raise child_records.WorkImportError(
                f'Cannot resolve sandbox.isolation = "{cfg.sandbox.isolation}" for the sender'
                " on the host."
            ) from exc
        if isolation != "none":
            raise child_records.WorkImportError(
                f'The sender\'s sandbox.isolation resolves to "{isolation}" on the host. '
                'git.backend = "gitoxide" cannot import child commits because agent6-gitoxide '
                'runs outside that jail. Set git.backend = "git".'
            )
    if verdict.warned:
        reporter.warn(validate.warning_message(verdict))
    return [
        dataclasses.replace(child, settings=chosen)
        for child, chosen in zip(children, settings, strict=True)
    ]


def driver_role(cfg: config_model.Config, child: child_records.ChildTask) -> str:
    """Return the role whose keys a new child runs, which its manifest records.

    Args:
        cfg: The parent's config.
        child: The child to start, with its selector as given.

    Returns:
        The role a reviewer or a judge was given, else the one that the selector of work reads.
    """
    return child.role or cfg.child_role(child.model)


def _verified_identity(
    origin: pathlib.Path, name: str | None, email: str | None
) -> tuple[str, str] | None:
    """Return the name and email the repository commits as under a config's, or None."""
    try:
        return git_read.verify_git_identity(origin, git_read.CommitIdentity(name=name, email=email))
    except errors.GitError:
        return None


def _identified(
    cfg: config_model.Config,
    verified: Callable[[str | None, str | None], tuple[str, str] | None],
) -> tuple[config_model.Config, git_policy.GitPolicy]:
    """Return the config and the git policy that name the identity the parent commits as.

    A clone holds none of its repository's git config. Where no identity is found neither
    names one, and the child's own start checks say what is missing.

    Args:
        cfg: The parent's config.
        verified: Returns the identity the repository commits as under a name and an email.

    Returns:
        The config the children start from, and the policy of the parent's git in their clones.
    """
    policy, commit = git_policy.current_policy(), cfg.git.commit
    found = verified(commit.name, commit.email)
    if found is None:
        return cfg, policy
    name, email = found
    commit = commit.model_copy(update={"name": name, "email": email})
    identity = git_read.CommitIdentity(name=name, email=email)
    return (
        cfg.model_copy(update={"git": cfg.git.model_copy(update={"commit": commit})}),
        dataclasses.replace(policy, ref_identity=identity),
    )


def build_child_spawner(
    cfg: config_model.Config,
    origin: pathlib.Path,
    record_state: pathlib.Path,
    *,
    explicit_leaves: frozenset[str],
    parent_session_id: str,
    ancestors: tuple[journal.ExecutionRef, ...] = (),
    parent_mode: str = "run",
    runtime: child_runtime.ChildRuntime,
    max_usd: float | None = None,
    auto_approve: bool = False,
    child_away: ipc_approvals.AwayMode = "wait",
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
    watch: child_watch.ChildWatch | None = None,
    parent_events: event_log.EventSink | None = None,
) -> GroupSpawner:
    """Build the group dispatcher the loop calls at a `/parallel` boundary.

    One call starts every child on a watch thread of its own and returns at once; each
    watch clones, spawns and awaits its child, imports it under a lock the execution's
    children share, and resolves the child's result. Child ids are `<parent>-<group>-l<i>`.

    Args:
        cfg: The parent's config.
        origin: The repository.
        record_state: The state dir the run's and its children's records live under.
        explicit_leaves: The dotted leaves the parent's config layers set.
        parent_session_id: The parent's session id.
        ancestors: The executions above each child's, the parent's own last; empty when no
            execution starts the children.
        parent_mode: The parent's session bucket owner.
        runtime: The front-end's primitives.
        max_usd: Each child's spend cap.
        auto_approve: The parent's own `--auto-approve`, forwarded to every child.
        child_away: Every child's away-mode, without a watch.
        reporter: Receives the notes.
        parent_events: The parent execution's sink for child activity.
        watch: The parent's side of each child's wait (`run_child_to_completion`); with it
            every child waits for the parent's operator to answer its prompts and shares the
            parent's standing answers.

    Returns:
        The dispatcher.
    """
    # A run that relays a child's prompts shares its standing answers with it.
    shared_standing: pathlib.Path | None = None
    if watch is not None:
        child_away = "wait"
        shared_standing = ipc_approvals.standing_dir(watch.parent_dir)
    # One fetch into the repository at a time, across every group this execution starts.
    import_lock = threading.Lock()
    hard_stop = threading.Event()
    verified = functools.cache(functools.partial(_verified_identity, origin))

    def dispatch(
        cfg: config_model.Config,
        children: list[child_records.ChildTask],
        group: str,
        *,
        at: str | None = None,
    ) -> list[child_records.StartedChild]:
        if len(children) > cfg.harness.parallel.concurrency:
            raise ParallelError("launch batch exceeds harness.parallel.concurrency")
        # One name for the worktree dir, the child ids and the stamped lineage: the sweeps derive
        # the clone path from it.
        group_id = f"{parent_session_id}-{group}"
        try:
            worktree_root = worktrees.child_worktree_root(cfg, origin, group_id)
        except (errors.OperatorError, errors.GitError, OSError) as exc:
            raise ParallelError(str(exc)) from exc
        specs = [
            child_records.ChildSpec(
                number=i,
                session_id=f"{group_id}-l{i}",
                worktree=worktree_root / f"child-{i}",
                settings=child.settings,
                driver_role=driver_role(cfg, child),
                mode="reviewer" if child.contract is not None else "run",
                task_source="panel" if child.contract is not None else child.task_source,
                parent_task_id=child.parent_task_id,
            )
            for position, child in enumerate(children, start=1)
            for i in (
                child.continuation.number
                if child.continuation is not None
                else child.number or position,
            )
        ]
        paths.mkdir_for_real_user(sessions_layout.bucket_dir(record_state, "runs"))
        parent_dir = (
            sessions_layout.bucket_dir(record_state, kinds.session_bucket(parent_mode))
            / parent_session_id
        )
        specs = _specs_with_siblings(parent_dir, specs, children)
        child_cfg, clone_policy = _identified(cfg, verified)

        with (
            git_policy.use(clone_policy),
            _prepared_workspaces(
                specs, children, cfg, origin, group_id, parent_session_id, record_state
            ) as workspaces,
        ):
            # The parent's manifest pins the gate the children's config carries.
            gate_source = ""
            if cfg.harness.verify.argv:
                with contextlib.suppress(sessions_manifest.ManifestError):
                    gate_source = sessions_manifest.read_manifest(parent_dir).harness.gate.source

            def one(
                spec: child_records.ChildSpec,
                child: child_records.ChildTask,
                asked: threading.Event,
                workspace: child_resume.Workspace,
            ) -> child_records.ChildResult:
                parent_stop = watch.stop if watch else ipc.worker_stop(parent_dir)

                def should_stop() -> bool:
                    return hard_stop.is_set() or asked.is_set() or parent_stop() is not None

                def stop_is_now() -> bool:
                    request = parent_stop()
                    return hard_stop.is_set() or (request.now if request else asked.is_set())

                with (
                    git_policy.use(clone_policy),
                    workspace.attempt.guard(),
                    _watched(
                        watch,
                        child_wait.child_dir(record_state, spec.session_id, mode=spec.mode),
                        parent_answers=child.parent_answers,
                    ) as watched,
                    runtime.observing(
                        spec, record_state, child.continuation is not None, parent_events, watched
                    ) as poll,
                ):
                    return child_runtime.run_child_to_completion(
                        spec,
                        child.task,
                        pins=child.pins,
                        at=at,
                        cfg=child_cfg,
                        gate_source=gate_source,
                        explicit_leaves=explicit_leaves,
                        origin=origin,
                        record_state=record_state,
                        group=group_id,
                        parent=parent_session_id,
                        ancestors=ancestors,
                        runtime=runtime,
                        max_usd=max_usd,
                        auto_approve=auto_approve,
                        child_away=child_away,
                        standing_dir=shared_standing,
                        import_lock=import_lock,
                        reporter=reporter,
                        should_stop=should_stop,
                        stop_is_now=stop_is_now,
                        hard_stop=hard_stop,
                        limits=child.limits,
                        allowance=child.allowance,
                        contract=child.contract,
                        continuation=child.continuation.instruction
                        if child.continuation is not None
                        else "",
                        parent_answers=child.parent_answers,
                        workspace=workspace,
                        watch=poll,
                        parent_events=parent_events,
                    )

            started: list[child_records.StartedChild] = []
            for index, (spec, child) in enumerate(zip(specs, children, strict=True)):
                workspace = workspaces[index]
                assert workspace is not None
                asked = threading.Event()
                result: concurrent.futures.Future[child_records.ChildResult] = (
                    concurrent.futures.Future()
                )
                # The kernel ties a child to the thread that forked it: its watch outlives it.
                watch_thread = threading.Thread(
                    target=_watch_child,
                    args=(
                        functools.partial(one, spec, child, asked, workspace),
                        result,
                        spec.session_id,
                        parent_events,
                    ),
                    name=f"agent6-child-{spec.session_id}",
                    daemon=True,
                )
                try:
                    watch_thread.start()
                except RuntimeError as exc:
                    # Siblings already watched run on; this child settles as never started.
                    why = f"the parent could not start the thread that watches this child: {exc}"
                    ended = workspace.attempt.finish(None, 0, why)
                    assert isinstance(ended, child_records.ChildResult)
                    if parent_events is not None:
                        parent_events.emit(_end_activity(spec.session_id, ended))
                    result.set_result(ended)
                workspaces[index] = None
                started.append(
                    child_records.StartedChild(
                        spec.session_id,
                        result,
                        asked.set,
                        workspace.notice,
                        functools.partial(watch.journal_asked, spec.session_id)
                        if watch is not None and child.parent_answers
                        else None,
                    )
                )
        return started

    return GroupSpawner(cfg, dispatch, hard_stop, reporter)


def build_parent_spawner(
    cfg: config_model.Config,
    origin: pathlib.Path,
    record_state: pathlib.Path,
    *,
    explicit_leaves: frozenset[str],
    mode: str,
    session_id: str,
    execution_id: str,
    runtime: child_runtime.ChildRuntime,
    max_usd: float | None = None,
    auto_approve: bool = False,
    child_away: ipc_approvals.AwayMode = "wait",
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
    watch: child_watch.ChildWatch | None = None,
    parent_events: event_log.EventSink | None = None,
) -> GroupSpawner | None:
    """Build the `/parallel` dispatcher for a run's loop, or None when dispatch is unavailable.

    A child worker retains the executor only for its configured harness panels.

    Args:
        cfg: The run's config.
        origin: The repository.
        record_state: The state dir the run's and its children's records live under.
        explicit_leaves: The dotted leaves the run's config layers set.
        mode: The session mode.
        session_id: The run's session id.
        execution_id: The run's current execution, which every child it starts names.
        runtime: The front-end's primitives.
        max_usd: Each child's spend cap.
        auto_approve: The run's own `--auto-approve`, forwarded to every child.
        child_away: Every child's away-mode, without a watch.
        reporter: Receives the notes.
        parent_events: The parent execution's sink for child activity.
        watch: The run's side of each child's wait: its prompts and its spend.

    Returns:
        The dispatcher, or None.
    """
    authority = child_launch.dispatch_authority(cfg, mode=mode, session_id=session_id, root=origin)
    if not (authority.work or authority.panels):
        return None
    launch = child_launch.read()
    above = launch.ancestors if launch is not None else ()
    itself = journal.ExecutionRef(session_id=session_id, execution_id=execution_id)
    return build_child_spawner(
        cfg,
        origin,
        record_state,
        explicit_leaves=explicit_leaves,
        parent_session_id=session_id,
        ancestors=(*above, itself),
        parent_mode=mode,
        runtime=runtime,
        max_usd=max_usd,
        auto_approve=auto_approve,
        child_away=child_away,
        reporter=reporter,
        watch=watch,
        parent_events=parent_events,
    )
