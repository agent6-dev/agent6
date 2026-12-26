# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Launch and supervise one child through import."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import os
import pathlib
import threading
import time
from collections.abc import Callable, Generator, Sequence
from typing import Any, Protocol

from agent6 import budget_usage, child_records, errors, kinds, paths
from agent6.app import reporter as app_reporter
from agent6.app import stop, worktrees
from agent6.app.parallel import child_results
from agent6.app.parallel import launch as child_launch
from agent6.app.parallel import relay as child_watch
from agent6.app.parallel import results as parallel_results
from agent6.app.parallel import resume as child_resume
from agent6.app.parallel import wait as child_wait
from agent6.config import model as config_model
from agent6.harness.parallel import repo as child_repo
from agent6.prompts import notices
from agent6.sessions import event_log, ipc, ipc_approvals, journal, journal_operator, process
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs.git import worktree_ops
from agent6.viewmodel import tail

type PollChild = Callable[
    [pathlib.Path, str, str | child_watch.ChildStartup, Callable[[], bool]], bool
]


class SpawnRun(Protocol):
    """Spawn an owned child and wait for its start report, exit or requested stop."""

    def __call__(
        self,
        argv: list[str],
        cwd: pathlib.Path,
        *,
        ready: Callable[[int], pathlib.Path | None],
        stop_reason: Callable[[int], str],
        env: dict[str, str],
    ) -> tuple[pathlib.Path | None, int, str]:
        """Spawn the command on its watch thread.

        Args:
            argv: The full command: the interpreter, its flags and the bootstrap module.
            cwd: Where to spawn.
            ready: The session dir once this process reports starting its execution.
            stop_reason: Why to stop and reap it, empty to keep waiting.
            env: The child's environment.

        Returns:
            `(session_dir, pid, "")` after the report, else `(None, pid, error)`
            after exit. The pid is zero if the command could not start.
        """
        ...


@dataclasses.dataclass(frozen=True, slots=True)
class ChildRuntime:
    """The front-end primitives the parallel pipeline drives.

    Attributes:
        spawn: Launches a detached agent6 run and locates its session dir.
        observe: Builds a listener for the new journal events of one child execution.
    """

    spawn: SpawnRun
    observe: Callable[[child_records.ChildSpec], Callable[[dict[str, Any]], None]] | None = None

    @contextlib.contextmanager
    def observing(
        self,
        spec: child_records.ChildSpec,
        state: pathlib.Path,
        continuing: bool,
        parent_events: event_log.EventSink | None,
        watch: PollChild | None,
    ) -> Generator[PollChild | None]:
        """Give the observer a last read before the parent can merge the child.

        Args:
            spec: The child to watch.
            state: The origin's record state.
            continuing: The child resumes in the same directory.
            parent_events: The parent journal where operator steers are reported.
            watch: Count spend and relay prompts while the child runs.

        Yields:
            The watch for this execution of the child.
        """
        if self.observe is None and parent_events is None:
            yield watch
            return
        directory = child_wait.child_dir(state, spec.session_id, mode=spec.mode)
        listener = self.observe(spec) if self.observe is not None else None
        reader = tail.LogTail(directory / sessions_layout.LOGS_NAME)
        if continuing:
            reader.read()  # The next execution appends to the same journal.

        def drain() -> None:
            for row in reader.read():
                if parent_events is not None and row.get("type") in (
                    journal_operator.SteerInjected.TYPE,
                    journal_operator.SteerFromParent.TYPE,
                ):
                    parent_events.emit(
                        journal_operator.ParallelChildActivity(
                            child=spec.session_id,
                            activity="steered",
                            detail=str(row.get("text", "")),
                        )
                    )
                if listener is not None:
                    listener(row)

        def poll(
            directory: pathlib.Path,
            label: str,
            status: str | child_watch.ChildStartup,
            interrupted: Callable[[], bool],
        ) -> bool:
            drain()
            return watch(directory, label, status, interrupted) if watch is not None else False

        try:
            yield poll
        finally:
            drain()


def child_settings(
    cfg: config_model.Config, selectors: Sequence[str | None]
) -> list[kinds.ModelSettings | None]:
    """Resolve each child's selector to its complete settings, in child order.

    Args:
        cfg: The run's config.
        selectors: One entry per child; None is the worker's own settings.

    Returns:
        The settings in child order, None where the child runs the worker's own.

    Raises:
        ConfigError: A selector names nothing.
    """
    return [cfg.child_settings(selector) for selector in selectors]


def bridge_spawner(
    spec: child_records.ChildSpec,
    task: str,
    *,
    operator_task: str | None = None,
    pins: Sequence[str] = (),
    cfg: config_model.Config,
    explicit_leaves: frozenset[str],
    origin: pathlib.Path,
    record_state: pathlib.Path,
    max_usd: float | None,
    auto_approve: bool = False,
    child_away: ipc_approvals.AwayMode = "wait",
    standing_dir: pathlib.Path | None = None,
    at: str | None = None,
    group_id: str,
    parent: str,
    ancestors: tuple[journal.ExecutionRef, ...] = (),
    gate_source: sessions_manifest.GateSource = "",
    limits: child_records.ChildLimits | None = None,
    allowance: budget_usage.BudgetAllowance | None = None,
    contract: kinds.ConversationContract | None = None,
    continuation: str = "",
    parent_answers: bool = False,
    workspace: child_resume.Workspace,
    runtime: ChildRuntime,
    stop_reason: Callable[[child_watch.ChildStartup], str] = lambda _: "",
) -> child_records.Launched | child_records.ChildResult:
    """Clone the origin and start the child bootstrap detached in the clone.

    The task, pins, caps and lineage travel in the child's launch file under the origin's
    state dir; the host argv is the fixed bootstrap.

    Args:
        spec: The child.
        task: The child's task.
        pins: The parent's pins, passed out of band of the task.
        operator_task: The words before composition; None means `task` is uncomposed.
        cfg: The origin's effective config.
        explicit_leaves: The dotted leaves the origin's config layers set.
        origin: The repository.
        record_state: The state dir the child's record goes under: its dispatcher's.
        max_usd: The child's spend cap.
        auto_approve: The group's own `--auto-approve`, forwarded.
        child_away: The child's away-mode: "wait" parks a question for `agent6 attach`,
            "deny" answers it empty.
        standing_dir: The dir that holds the standing answers of the run that answers the
            child's prompts; None for a child nobody answers.
        at: A commit to detach the clone at; the parent's chain tip.
        group_id: The group the child belongs to.
        parent: The session every listing nests the child under.
        ancestors: The executions above the child's, the one that launches it last.
        gate_source: Where the gate in the child's config came from, "" when it has none.
        limits: The turn cap and deadline the child runs under; None for the config's own.
        allowance: What the parent had left when the child started, which sets every
            cap; None for the config's.
        contract: The harness-owned read-only conversation; None for work.
        continuation: The next instruction for the child; empty starts a new child.
        parent_answers: Whether the parent's model answers the child's `ask_user` questions.
        workspace: The child's attempt over the dispatcher's open group, with the
            parent-validated checkout for a continuation.
        runtime: The front-end's spawn primitive.
        stop_reason: Why to end the child before its start report, empty to keep waiting.

    Returns:
        The launched child once its session dir is located, the run still going; the result
        of a child that never started when the clone or spawn failed.
    """
    private = sessions_layout.launch_dir(paths.state_dir(origin), group_id)
    own = kinds.session_kind(spec.mode).role
    attempt = workspace.attempt
    with attempt.guard():
        child_dir = attempt.session
        try:
            attempt.group.check()
            if continuation:
                clone = workspace.checked(spec.worktree)
            else:
                attempt.clone(origin, holding=at, copy_objects=child_repo.copies_objects(cfg))
                if at is not None:
                    worktree_ops.checkout_detached(attempt.checkout(), at)
                clone = attempt.receipt()
            attempt.prepare_private(private, reuse=bool(continuation))
            config_path = worktrees.write_child_config(
                cfg, spec, explicit_leaves=explicit_leaves, into=private, publish=attempt.write
            )
            launch_path = child_launch.write(
                private,
                child_launch.ChildLaunch(
                    worktree=spec.worktree,
                    clone=clone,
                    record_state=record_state,
                    repository=child_launch.repository(origin),
                    session_id=spec.session_id,
                    task=task,
                    task_source=spec.task_source,
                    parent_task_id=spec.parent_task_id,
                    sibling_notice=spec.sibling_notice,
                    saved_notice=notices.render(
                        notices.Topic.SAVED,
                        f"Your parent holds your commits up to {workspace.saved[:12]}."
                        " It imports only a tip that contains that commit.",
                    )
                    if workspace.saved
                    else "",
                    pins=tuple(pins),
                    max_usd=max_usd,
                    auto_approve=auto_approve,
                    away=child_away,
                    standing_dir=standing_dir,
                    config=config_path,
                    preset=cfg.agent6.preset,
                    settings=spec.settings or cfg.role_settings(own),
                    driver_role=(
                        workspace.driver_role or spec.driver_role or cfg.models.driver_role(own)
                    ),
                    parent=parent,
                    ancestors=ancestors,
                    group=group_id,
                    number=spec.number,
                    gate_source=gate_source,
                    operator_task=operator_task,
                    limits=limits,
                    allowance=allowance,
                    contract=contract,
                    continuation=continuation,
                    parent_answers=parent_answers,
                ),
                publish=attempt.write,
            )
            attempt.prepare_state(
                origin,
                clone.state,
                seed=cfg.harness.memory != "off",
            )
        except (
            child_launch.LaunchError,
            child_repo.ChildRepoError,
            errors.GitError,
            OSError,
        ) as exc:
            return attempt.finish(None, 0, str(exc))
        reader = tail.LogTail(child_dir / sessions_layout.LOGS_NAME)
        start_at = attempt.start_at
        report = journal.SessionResume.TYPE if continuation else journal.SessionStart.TYPE

        def ready(pid: int) -> pathlib.Path | None:
            attempt.pid = pid
            if process.read_worker_pid(child_dir) not in (None, pid):
                return None
            rows = reader.read(start_at=start_at)
            return (
                child_dir
                if any(row.get("type") == report and row.get("worker_pid") == pid for row in rows)
                else None
            )

        # A child's model cannot dispatch work; only the harness may dispatch reviewers.
        markers = {
            "AGENT6_STREAM_TO_LOG": "1",
            "AGENT6_CHILD": "1",
            child_launch.ENV: str(launch_path),
        }
        session_dir, pid, err = runtime.spawn(
            child_launch.bootstrap_argv(),
            spec.worktree,
            ready=ready,
            stop_reason=lambda pid: stop_reason(child_watch.ChildStartup(pid, start_at)),
            env={**os.environ, **markers},
        )
        return attempt.finish(session_dir, pid, err)


def _request_child_stop(
    res: child_records.Launched,
    worker: process.WorkerIdentity | None,
    by: child_records.StoppedBy,
    reporter: app_reporter.Reporter,
    *,
    now: bool,
) -> bool:
    """Ask the execution the watch launched to stop; one that took the session over is not asked.

    Args:
        res: The launched child.
        worker: The worker the watch read once the child started.
        by: Who requested the stop.
        reporter: Receives a request that could not be written.
        now: Interrupt the turn instead of waiting for its end.

    Returns:
        Whether the request reached the launched execution.
    """
    if worker is None or worker.execution is None:
        return False
    try:
        request = ipc.request_stop(res.session_dir, worker.execution, now=now, by=by)
    except ipc.StopError as exc:
        reporter.warn(f"could not write the stop request for {res.spec.session_id}: {exc}")
        return False
    return request is not None


def run_child_to_completion(
    spec: child_records.ChildSpec,
    task: str,
    *,
    pins: Sequence[str] = (),
    cfg: config_model.Config,
    explicit_leaves: frozenset[str],
    origin: pathlib.Path,
    record_state: pathlib.Path,
    group: str,
    parent: str,
    ancestors: tuple[journal.ExecutionRef, ...] = (),
    runtime: ChildRuntime,
    max_usd: float | None = None,
    auto_approve: bool = False,
    child_away: ipc_approvals.AwayMode = "wait",
    standing_dir: pathlib.Path | None = None,
    gate_source: sessions_manifest.GateSource = "",
    spawner: child_records.ChildSpawner | None = None,
    at: str | None = None,
    import_lock: threading.Lock | None = None,
    poll_interval_s: float = child_wait.POLL_INTERVAL_S,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
    should_stop: Callable[[], bool] | None = None,
    stop_is_now: Callable[[], bool] | None = None,
    hard_stop: threading.Event | None = None,
    limits: child_records.ChildLimits | None = None,
    allowance: budget_usage.BudgetAllowance | None = None,
    contract: kinds.ConversationContract | None = None,
    continuation: str = "",
    parent_answers: bool = False,
    workspace: child_resume.Workspace,
    clock: Callable[[], float] = time.time,
    watch: PollChild | None = None,
    parent_events: event_log.EventSink | None = None,
) -> child_records.ChildResult:
    """Run one child to its end and import it into the origin.

    The parent runs each of a group's children on its own thread, so each is
    self-contained. A child that failed to start, was still running at teardown or its
    deadline, refused its import, or ended without a result comes back with an end that
    says so; an imported branch is safe in the origin either way, and a clone that was not
    imported keeps its work. The child's process is owned to its end: one that does not stop when
    asked is killed and reaped, never left running.

    Args:
        spec: The child.
        task: The child's task.
        pins: The parent's pins.
        cfg: The origin's effective config.
        explicit_leaves: The dotted leaves the origin's config layers set.
        origin: The repository.
        record_state: The state dir the run's and its children's records live under.
        group: The group the child belongs to.
        parent: The session every listing nests the child under.
        ancestors: The executions above the child's, the one that launches it last.
        runtime: The front-end's primitives.
        max_usd: The child's spend cap.
        auto_approve: The parent's own `--auto-approve`, forwarded.
        child_away: The child's away-mode.
        standing_dir: The dir that holds the standing answers of the run that answers the
            child's prompts; None for a child nobody answers.
        gate_source: Where the gate in the config came from, "" when it has none.
        spawner: Clones and spawns the child; the bridge spawner by default.
        at: A commit to detach the clone at.
        import_lock: Serializes the import across the group, since concurrent fetches
            into one repo race.
        poll_interval_s: How often the await polls.
        reporter: Receives the notes.
        should_stop: Polled to interrupt the await; the child then gets a stop request
            with the parent's urgency.
        stop_is_now: Whether that request carries the `now` urgency; None reads as `now`. A
            plain request lets the child finish its turn and waits for it, escalating to
            `now` when one arrives; `now` hands its command back and waits a bounded grace.
        hard_stop: Set to skip the grace.
        limits: The turn cap and deadline the child runs under; None for the config's own.
        allowance: What the parent had left when the child started, as the child's caps;
            None for the config's caps.
        contract: The harness-owned read-only conversation; None for work.
        continuation: The next instruction for the child; empty starts a new child.
        parent_answers: Whether the parent's model answers the child's `ask_user` questions.
        workspace: The child's attempt over the dispatcher's open group, for the bridge spawner.
        clock: The wall clock the deadline is read against.
        parent_events: The parent execution's sink for child activity.
        watch: The parent's side of the wait, called on each poll with the child's dir,
            its label and its status: it counts the child's spend and answers its prompt,
            and returns whether the parent's budget is spent. None leaves the child's
            prompt to whoever attaches to it.

    Returns:
        The child's result, its `session_dir` the imported dir on success.
    """
    deadline_at = limits.deadline_at if limits is not None else None
    label = f"{spec.number_label} {spec.session_id}"

    startup_stop: child_records.StoppedBy = ""

    def parent_stop_reason() -> child_records.StoppedBy:
        if deadline_at is not None and clock() >= deadline_at:
            return "deadline"
        if (hard_stop is not None and hard_stop.is_set()) or (should_stop and should_stop()):
            return "parent"
        return ""

    def interrupted() -> bool:
        return bool(parent_stop_reason())

    def stop_before_start(startup: child_watch.ChildStartup) -> str:
        nonlocal startup_stop
        startup_stop = parent_stop_reason()
        if not startup_stop and watch is not None:
            directory = child_wait.child_dir(record_state, spec.session_id, mode=spec.mode)
            if watch(directory, label, startup, interrupted):
                startup_stop = "budget"
        return child_records.STOP_WORDS[startup_stop] if startup_stop else ""

    if spawner is None:
        spawner = functools.partial(
            bridge_spawner,
            pins=pins,
            cfg=cfg,
            origin=origin,
            record_state=record_state,
            max_usd=max_usd,
            auto_approve=auto_approve,
            child_away=child_away,
            standing_dir=standing_dir,
            at=at,
            explicit_leaves=explicit_leaves,
            group_id=group,
            parent=parent,
            ancestors=ancestors,
            gate_source=gate_source,
            limits=limits,
            allowance=allowance,
            contract=contract,
            continuation=continuation,
            parent_answers=parent_answers,
            workspace=workspace,
            runtime=runtime,
            stop_reason=stop_before_start,
        )
    res = spawner(spec, task)
    if isinstance(res, child_records.ChildResult):
        return dataclasses.replace(
            res, end=dataclasses.replace(res.end, stopped_by=startup_stop or res.end.stopped_by)
        )
    if parent_events is not None:
        parent_events.emit(
            journal_operator.ParallelChildActivity(
                child=spec.session_id, activity="started", detail=task[:200]
            )
        )
    worker = process.read_live_worker_identity(res.session_dir)
    overdue = over_budget = False

    def on_poll(status: str) -> bool:
        nonlocal over_budget
        over_budget = watch is not None and watch(res.session_dir, label, status, interrupted)
        return over_budget

    if not child_wait.await_child(
        res,
        poll_interval_s=poll_interval_s,
        should_stop=should_stop,
        deadline_at=deadline_at,
        clock=clock,
        on_poll=on_poll,
    ):
        if worker is not None and worker.execution is None:
            error = stop.missing_execution_refusal(spec.session_id, worker.process[0])
            return child_results.unimported(res, origin, error)
        overdue = deadline_at is not None and clock() >= deadline_at
        immediate = overdue or over_budget or stop_is_now is None or stop_is_now()
        by: child_records.StoppedBy = (
            "deadline" if overdue else "budget" if over_budget else "parent"
        )

        def escalate() -> bool:
            # The child finishes its turn; a later `now` or a teardown escalates.
            torn_down = hard_stop is not None and hard_stop.is_set()
            return torn_down or (stop_is_now is not None and stop_is_now())

        asked = _request_child_stop(res, worker, by, reporter, now=immediate)
        if not immediate and not child_wait.await_child(
            res, poll_interval_s=poll_interval_s, should_stop=escalate
        ):
            asked = _request_child_stop(res, worker, by, reporter, now=True)
            immediate = True
        if immediate and not child_wait.drain_child(
            res, poll_interval_s=poll_interval_s, hard_stop=hard_stop
        ):
            # Not reading its requests: ended by signal. The clone keeps its branch.
            how = child_wait.stop_child(
                res.pid,
                current=lambda: (
                    worker is not None
                    and not worker.shared
                    and worker.process[0] == res.pid
                    and process.read_live_worker_identity(res.session_dir) == worker
                ),
            )
            error = (
                "child "
                + ("was asked to stop and" if asked else "could not be asked to stop and")
                + f" did not end within the grace; its process {how}; not imported"
                " (its clone keeps its work)"
            )
            return child_results.unimported(res, origin, error)
    try:
        imported = parallel_results.import_child(
            res, origin, import_lock, cfg, continuing=bool(continuation)
        )
    except (child_repo.ChildRepoError, sessions_manifest.ManifestError) as exc:
        # The clone can hold the only copy of the child's work: the result's end names it.
        return child_results.unimported(res, origin, str(exc))
    return child_results.finish_import(
        res,
        imported,
        cfg=cfg,
        origin=origin,
        group=group,
        reporter=reporter,
        launching=workspace.attempt.group.launching,
    )
