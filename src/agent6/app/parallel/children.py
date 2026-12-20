# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The children of a group: the front-end runtime, planning, spawning, running and dispatch."""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import functools
import os
import pathlib
import threading
import time
from collections.abc import Callable, Generator, Sequence
from typing import Any, Protocol

from agent6 import budget as agent6_budget
from agent6 import child_records, directive, errors, kinds, paths, task_text, terminal
from agent6.app import compare as app_compare
from agent6.app import finalize, role_providers, stop, worktrees
from agent6.app import reporter as app_reporter
from agent6.app.parallel import directories, preparation
from agent6.app.parallel import launch as child_launch
from agent6.app.parallel import relay as child_watch
from agent6.app.parallel import results as parallel_results
from agent6.app.parallel import resume as child_resume
from agent6.app.parallel import wait as child_wait
from agent6.config import model as config_model
from agent6.config import validation
from agent6.harness.parallel import repo as child_repo
from agent6.models import validate
from agent6.prompts import notices
from agent6.sandbox import detect, jail
from agent6.sessions import (
    child_dispatch,
    event_log,
    ipc,
    journal,
    journal_model,
    journal_operator,
    journal_types,
    lineage,
    process,
)
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.tools import policy as tools_policy
from agent6.vcs.git import ops as git_ops
from agent6.vcs.git import read as git_read
from agent6.viewmodel import children as vm_children
from agent6.viewmodel import events, format, listing, tail, wire
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import state as session_state
from agent6.viewmodel.session import status as session_status


class ParallelError(child_records.SelectionError):
    """The group could not be set up: over the child cap, or a route that names nothing."""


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
    child_away: ipc.AwayMode = "wait",
    standing_dir: pathlib.Path | None = None,
    at: str | None = None,
    group_id: str,
    parent: str,
    gate_source: sessions_manifest.GateSource = "",
    limits: child_records.ChildLimits | None = None,
    allowance: agent6_budget.BudgetAllowance | None = None,
    contract: kinds.ConversationContract | None = None,
    continuation: str = "",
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
        gate_source: Where the gate in the child's config came from, "" when it has none.
        limits: The turn cap and deadline the child runs under; None for the config's own.
        allowance: What the parent had left when the child started, which sets every
            cap; None for the config's.
        contract: The harness-owned read-only conversation; None for work.
        continuation: The next instruction for the child; empty starts a new child.
        workspace: The child's attempt over the dispatcher's open group, with the
            parent-validated checkout for a continuation.
        runtime: The front-end's spawn primitive.
        stop_reason: Why to end the child before its start report, empty to keep waiting.

    Returns:
        The launched child once its session dir is located, the run still going; the result
        of a child that never started when the clone or spawn failed.
    """
    private = child_launch.launch_dir(paths.state_dir(origin), group_id)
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
                    git_ops.checkout_detached(attempt.checkout(), at)
                clone = attempt.receipt()
            attempt.prepare_private(private, reuse=bool(continuation))
            config = worktrees.write_child_config(
                cfg, spec, explicit_leaves=explicit_leaves, into=private, publish=attempt.write
            )
            launch_path = child_launch.write(
                private,
                child_launch.ChildLaunch(
                    worktree=spec.worktree,
                    clone=clone,
                    record_state=record_state,
                    session_id=spec.session_id,
                    task=task,
                    task_source=spec.task_source,
                    sibling_notice=spec.sibling_notice,
                    pins=tuple(pins),
                    max_usd=max_usd,
                    auto_approve=auto_approve,
                    away=child_away,
                    standing_dir=standing_dir,
                    config=config.path,
                    notes=config.notes,
                    parent=parent,
                    group=group_id,
                    number=spec.number,
                    gate_source=gate_source,
                    operator_task=operator_task,
                    limits=limits,
                    allowance=allowance,
                    contract=contract,
                    continuation=continuation,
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
    runtime: ChildRuntime,
    max_usd: float | None = None,
    auto_approve: bool = False,
    child_away: ipc.AwayMode = "wait",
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
    allowance: agent6_budget.BudgetAllowance | None = None,
    contract: kinds.ConversationContract | None = None,
    continuation: str = "",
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
            gate_source=gate_source,
            limits=limits,
            allowance=allowance,
            contract=contract,
            continuation=continuation,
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
            return _unimported(res, origin, error)
        overdue = deadline_at is not None and clock() >= deadline_at
        immediate = overdue or over_budget or stop_is_now is None or stop_is_now()
        by: child_records.StoppedBy = (
            "deadline" if overdue else "budget" if over_budget else "parent"
        )

        def ask(*, now: bool) -> bool:
            try:
                return ipc.request_live_stop(res.session_dir, now=now, by=by)
            except ipc.StopError as exc:
                reporter.warn(f"could not write the stop request for {spec.session_id}: {exc}")
                return False

        def escalate() -> bool:
            # The child finishes its turn; a later `now` or a teardown escalates.
            torn_down = hard_stop is not None and hard_stop.is_set()
            return torn_down or (stop_is_now is not None and stop_is_now())

        asked = ask(now=immediate)
        if not immediate and not child_wait.await_child(
            res, poll_interval_s=poll_interval_s, should_stop=escalate
        ):
            asked = ask(now=True)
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
            return _unimported(res, origin, error)
    try:
        imported = parallel_results.import_child(
            res, origin, import_lock, cfg, continuing=bool(continuation)
        )
    except (child_repo.ChildRepoError, sessions_manifest.ManifestError) as exc:
        # The clone holds the only copy of the child's work: say where it is.
        error = f"{exc}; its work is kept in {res.spec.worktree}"
        return _unimported(res, origin, error)
    return finish_import(
        res,
        imported,
        cfg=cfg,
        origin=origin,
        group=group,
        reporter=reporter,
    )


def finish_import(
    res: child_records.Launched,
    imported: child_records.Imported,
    *,
    cfg: config_model.Config,
    origin: pathlib.Path,
    group: str,
    reporter: app_reporter.Reporter,
) -> child_records.ChildResult:
    """Finish an imported child: carry its memory back, clean its clone, read its outcome.

    Args:
        res: The child as it ran.
        imported: What the import retained.
        cfg: The origin's effective config.
        origin: The repository.
        group: The group the child belongs to.
        reporter: Receives the notes.

    Returns:
        The child's result over the imported dir, its usage read from its record.
    """
    spec, dest = res.spec, imported.session_dir
    result = recorded_result(spec, res.branch, dest, imported, origin=origin)
    finalize.print_child_config_notes(dest, reporter=reporter, prefix=f"{spec.number_label}: ")
    # A worker's reviewer keeps its record with the outer run, its launch with the worker.
    record_state = sessions_layout.layout_of(dest).state_dir
    own_state = paths.state_dir(origin)
    try:
        receipt = child_launch.import_receipt(
            spec, group=group, own_state=own_state, record_state=record_state
        )
    except child_launch.LaunchError as exc:
        receipt = None
        reporter.note(
            f"{spec.number_label} [{spec.session_id}]: imported; kept {spec.worktree} and"
            f" the child's state. Did not carry back decisions or memory: {exc}"
        )
    else:
        parallel_results.carry_back(
            receipt.state, own_state, dest, label=spec.number_label, reporter=reporter
        )
    # A stopped child keeps its workspace and private launch for continuation.
    if result.end.status == "stopped":
        return result
    if receipt is not None:
        worktrees.cleanup(
            spec,
            receipt,
            origin=origin,
            note_keep=lambda path, why: reporter.note(f"kept {path}: {why}"),
            record_state=record_state,
            launch_dir=child_launch.launch_dir(own_state, group),
            cfg=cfg,
        )
    scan = session_log.scan_session_log(dest / sessions_layout.LOGS_NAME)
    if scan.stop_reason == "setup_command_failed" and scan.setup_output:
        reporter.note(f"{spec.number_label} [{spec.session_id}]: {scan.setup_output}")
    return result


def recorded_result(
    spec: child_records.ChildSpec,
    branch: str,
    dest: pathlib.Path,
    imported: child_records.Imported,
    *,
    origin: pathlib.Path,
) -> child_records.ChildResult:
    """Return a child's result from its imported record: its end, its work, its usage.

    Args:
        spec: The child.
        branch: Its branch.
        dest: Its imported session dir.
        imported: What the import retained.
        origin: The repository.

    Returns:
        The result; its end is `finished` or `stopped` only for a deliberate end, and its
        usage is read either way.
    """
    summary = listing.summarize_session_dir(dest)
    usage = child_usage(dest)
    recorded = session_state.fold_session(
        tail.tail_events(dest / sessions_layout.LOGS_NAME, follow=False)
    )
    call = recorded.last_model_call
    context = child_records.ChildContext(
        tokens=call.context_tokens if call is not None and call.context_tokens > 0 else None,
        last_run_at=recorded.last_event_at,
    )
    ok = session_status.produced_result(summary.status)
    # The import can outlive the child. Only the child's own end says what stopped it.
    status: child_records.EndStatus = (
        "failed" if not ok else "stopped" if summary.status == "stopped" else "finished"
    )
    end = child_records.ChildEnd(
        status,
        stopped_by=recorded.core.lifecycle.stopped_by if status == "stopped" else "",
        error="" if ok else format.status_label(summary.status, summary.detail),
        ref=imported.ref,
        commits=child_commits(origin, dest, imported),
        context=context,
        kept_clone=str(spec.worktree) if status == "stopped" and spec.worktree.is_dir() else "",
    )
    return child_records.ChildResult(
        spec,
        dest,
        branch,
        end,
        imported_tip=imported.tip,
        verification=summary.verification,
        usage=usage,
        report=recorded.finish_summary if ok else "",
    )


def _child_provider(session_dir: pathlib.Path) -> str:
    """Return the provider entry that drove a child, "" when its manifest names none."""
    try:
        driver = sessions_manifest.read_manifest(session_dir).models.driver
    except sessions_manifest.ManifestError:
        return ""
    return driver.provider if driver is not None else ""


def child_usage(session_dir: pathlib.Path) -> agent6_budget.UsageSettlement | None:
    """Read what a child used from its journal, as its parent settles it.

    Args:
        session_dir: The child's imported session dir.

    Returns:
        The inclusive cap reading, account balances and per-provider plan readings.
        Incomplete or unreadable descendant records leave the child unsettled (None), and so
        does a journal that is missing or unreadable, or whose model calls left no spend
        reading: what it spent is unknown. A child that made no model call spent nothing; one
        whose last call left no reading spent at least its last reading.
    """
    try:
        records = child_dispatch.read_records(session_dir)
    except child_dispatch.DispatchRecordError:
        return None
    if any(
        record.state != "complete" or any(not child.settled for child in record.children)
        for record in records
    ):
        return None
    # The journal includes settled descendants already. Never sum their journals again.
    scan = session_log.scan_session_log(session_dir / sessions_layout.LOGS_NAME)
    if any(
        child.session_id not in scan.budget.session.settled_children
        for record in records
        if record.source == "panel"
        for child in record.children
    ):
        return None
    readings: list[tuple[int, str, agent6_budget.PlanUsage]] = []
    called = cut_off = False
    try:
        for directory in (session_dir, *lineage.descendants_of(session_dir)):
            for raw in tail.tail_events(directory / sessions_layout.LOGS_NAME, follow=False):
                kind = raw.get("type")
                if directory == session_dir and kind in ("model.call", "budget.update"):
                    # Every model call ends with a reading, so one without was cut off.
                    cut_off = kind == "model.call"
                    called = called or cut_off
                if kind != "budget.update":
                    continue
                event = events.parse_event(raw)
                if not isinstance(event, journal_model.BudgetUpdate) or event.account is None:
                    continue
                account = event.account
                provider = account.provider or _child_provider(directory)
                if not provider or not account.windows:
                    continue
                # Balance readings have their own account and observation time.
                at = account.observed_ns or int((events.event_epoch(raw.get("ts")) or 0.0) * 1e9)
                plan = agent6_budget.PlanUsage(
                    windows=tuple(
                        agent6_budget.PlanWindow(
                            w.name, w.used_percent, w.window_minutes, w.resets_at
                        )
                        for w in account.windows
                    ),
                    observed_ns=at,
                )
                readings.append((at, provider, plan))
    except OSError:
        return None
    if not (session_dir / sessions_layout.LOGS_NAME).is_file() or (called and not scan.budget_seen):
        return None
    return agent6_budget.UsageSettlement(
        usd=scan.budget.session.usd,
        usd_observed_credits=scan.budget.session.usd_observed_credits,
        credit_readings=scan.credit_readings,
        usd_partial=scan.budget.session.usd_partial or cut_off,
        tokens=scan.budget.session.unmetered_tokens,
        model_tokens=scan.budget.model_tokens.total,
        plan_readings=tuple((p, r) for _, p, r in sorted(readings, key=lambda item: item[0])),
    )


def recover_children(
    group: str,
    children: Sequence[str],
    *,
    cfg: config_model.Config,
    origin: pathlib.Path,
    record_state: pathlib.Path,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> list[child_records.ChildResult]:
    """Return an interrupted group's children: the live stopped, the finished imported.

    Stop a live child as `agent6 stop` stops a run. Keep and report an interrupted
    launch's files. Import a started child whose clone remains, or read its prior import.

    Args:
        group: The group id.
        children: The children's session ids, in child order.
        cfg: The origin's effective config.
        origin: The repository.
        record_state: The state dir the run's and its children's records live under.
        reporter: Receives the notes.

    Returns:
        One result per child that left files, in child order.
    """
    worktree_root = worktrees.child_worktree_root(cfg, origin, group)
    private = child_launch.launch_dir(paths.state_dir(origin), group)
    # Preflight may write before the start. A lost start row cannot erase a charge or stop.
    ran = journal_types.SESSION_START_EVENTS | {
        journal_model.ModelCall.TYPE,
        journal_model.BudgetUpdate.TYPE,
        journal.SessionStop.TYPE,
    }
    results: list[child_records.ChildResult] = []
    for child, session_id in enumerate(children, start=1):
        matches = sessions_layout.session_matches(record_state, session_id)
        # These ids are complete: a missing -l1 must not stop or import -l10.
        match = next((m for m in matches if m.session_id == session_id), None)
        child_dir = match.session_dir if match else None
        mode = "reviewer" if match and match.subdir == "reviewers" else "run"
        spec = child_records.ChildSpec(
            child, session_id, worktree_root / f"child-{child}", None, mode=mode
        )
        branch = git_read.run_branch_for(session_id)
        if child_dir and listing.session_is_live(child_dir):
            outcome = stop.stop_session(child_dir, by_parent=True, wait_s=child_wait.STOP_GRACE_S)
            reporter.note(f"child {child} [{session_id}]: {outcome.message}")
        if child_dir is None or not any(
            row.get("type") in ran
            for row in tail.tail_events(child_dir / sessions_layout.LOGS_NAME, follow=False)
        ):
            # The launcher's open handles died with it. Names alone cannot authorize deletion.
            kept = [
                f"kept {label}: {terminal.printable_name(str(path))}"
                for label, path in (
                    ("clone", spec.worktree),
                    ("launch directory", private),
                    ("state directory", paths.state_base() / paths.repo_id(spec.worktree)),
                    ("session directory", child_dir),
                )
                if path is not None and path.is_dir()
            ]
            if kept:
                reason = "; ".join([child_records.INTERRUPTED_LAUNCH, *kept])
                end = child_records.ChildEnd("never_started", error=reason)
                results.append(
                    child_records.ChildResult(spec, child_dir or pathlib.Path(), branch, end)
                )
            continue
        if (spec.worktree / ".git").exists():
            res = child_records.Launched(spec, child_dir, branch)
            try:
                imported = parallel_results.import_child(res, origin, None, cfg, continuing=True)
            except child_repo.ChildRepoError as exc:
                results.append(
                    _unimported(res, origin, f"{exc}; its work is kept in {spec.worktree}")
                )
                continue
            results.append(
                finish_import(
                    res,
                    imported,
                    cfg=cfg,
                    origin=origin,
                    group=group,
                    reporter=reporter,
                )
            )
            continue
        try:
            manifest = sessions_manifest.read_manifest(child_dir)
        except sessions_manifest.ManifestError as exc:
            results.append(
                _unimported(child_records.Launched(spec, child_dir, branch), origin, str(exc))
            )
            continue
        ref = git_read.chain_ref_for(session_id) if manifest.git_control == "model" else branch
        tip = git_read.chain_tip(origin, ref) or ""
        ref = ref if tip else ""
        imported = child_records.Imported(child_dir, ref, tip)
        results.append(recorded_result(spec, branch, child_dir, imported, origin=origin))
    return results


def _unimported(
    res: child_records.Launched, origin: pathlib.Path, error: str
) -> child_records.ChildResult:
    """Return the journaled result even when the clone still holds the only copy of the work."""
    imported = child_records.Imported(res.session_dir, "", "")
    result = recorded_result(res.spec, res.branch, res.session_dir, imported, origin=origin)
    return dataclasses.replace(result, pid=res.pid, import_error=error)


def build_child_recoverer(
    cfg: config_model.Config,
    origin: pathlib.Path,
    record_state: pathlib.Path,
    *,
    mode: str,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> child_records.ChildRecoverer | None:
    """Build the recoverer a resumed run's loop reconciles interrupted dispatches with.

    Args:
        cfg: The run's config.
        origin: The repository.
        record_state: The state dir the run's and its children's records live under.
        mode: The session mode; only a run dispatches.
        reporter: Receives the notes.

    Returns:
        The recoverer, or None where no dispatch could have happened.
    """
    if mode != "run":
        return None

    def recover(group: str, children: Sequence[str]) -> list[child_records.ChildResult]:
        return recover_children(
            group, children, cfg=cfg, origin=origin, record_state=record_state, reporter=reporter
        )

    return recover


def child_commits(
    origin: pathlib.Path, session_dir: pathlib.Path, imported: child_records.Imported
) -> int | None:
    """Return how many commits the imported tip holds beyond the child's recorded base.

    Args:
        origin: The repository the child was imported into.
        session_dir: The imported child's session dir, whose manifest records its base.
        imported: What the import retained.

    Returns:
        The count; 0 for a record-only import or a tip at the base; None when the base is
        unrecorded or unreadable or git cannot count, so an uncounted tip still merges.
    """
    if not imported.tip:
        return 0
    try:
        base = sessions_manifest.read_manifest(session_dir).base_sha
    except sessions_manifest.ManifestError:
        return None
    if not base:
        return None
    return 0 if imported.tip == base else git_read.commit_count(origin, base, imported.tip)


def build_rank_recorder(
    origin: pathlib.Path,
    record_state: pathlib.Path,
    *,
    parent_dir: pathlib.Path,
    events: event_log.EventSink,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> child_records.RankRecorder:
    """Build what records a ranking the dispatcher made of a task's attempts.

    Each ranking is stamped on the parent and the children, journaled, and printed as the
    ranked table. The judges ran as the parent's reviewer children, so their spend is on its
    budget already.

    Args:
        origin: The repository.
        record_state: The state dir the run's and its children's records live under.
        parent_dir: The parent's session dir.
        events: The parent's journal.
        reporter: Receives the ranked table and why the mechanical order ranked.

    Returns:
        The recorder.
    """

    def record(
        candidates: Sequence[child_records.CandidateBrief],
        results: Sequence[child_records.ChildResult],
        ranking: child_records.Ranking,
        *,
        group: str,
    ) -> None:
        briefs = list(candidates)
        rows = {
            res.spec.session_id: listing.summarize_session_dir(res.session_dir) for res in results
        }
        outcome = app_compare.outcome_of(ranking)
        if ranking.fallback and len(briefs) > 1:
            reporter.note(f"ranked by verify result, then cost: {ranking.fallback}")
        parallel_results.stamp_compare_outcomes(
            briefs,
            outcome,
            winner=ranking.winner,
            record_state=record_state,
            parent_dir=parent_dir,
            group=group,
            reporter=reporter,
        )
        costs = {brief.session_id: brief.cost for brief in briefs}
        events.emit(
            journal_operator.ParallelCompared(
                group=group,
                ranked_by=outcome.ranked_by,
                rationale=outcome.rationale,
                ranking=[
                    {
                        "session_id": rid,
                        "verify": app_compare.verify_word(rows[rid].verification),
                        "cost_usd": rows[rid].cost_usd,
                        "cost": app_compare.cost_cell(rows[rid], costs.get(rid)),
                    }
                    for rid in outcome.ranking
                ],
                judge_cost_usd=outcome.judge_cost_usd,
                judge_cost_partial=outcome.judge_cost_partial,
            )
        )
        # A child whose model owned git has no branch of agent6's: the table names its ref.
        model_refs: dict[str, str] = {}
        for res in results:
            with contextlib.suppress(sessions_manifest.ManifestError):
                manifest = sessions_manifest.read_manifest(res.session_dir)
                if manifest.git_control == "model":
                    model_refs[res.spec.session_id] = wire.commits_ref(manifest, origin)
        app_compare.print_ranked_candidates(
            briefs,
            outcome,
            rows=rows,
            committed={res.spec.session_id: res.end.commits != 0 for res in results},
            model_refs=model_refs,
            merge_parents={ranking.winner: parent_dir.name} if ranking.winner else None,
            reporter=reporter,
        )

    return record


@dataclasses.dataclass(frozen=True, slots=True)
class GroupSpawner:
    """Start groups of children in the background, and end what still runs at teardown.

    Attributes:
        start: Starts one group and returns its children at once.
        resolve: Resolve and validate a submission before any clone.
        teardown: Set to end every child's watch now, without the stop's grace.
    """

    start: child_records.GroupChildSpawner
    teardown: threading.Event
    resolve: Callable[[list[child_records.ChildTask]], list[child_records.ChildTask]]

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
            private = child_launch.launch_dir(paths.state_dir(origin), group)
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
            and selector not in kinds.MODEL_ROLES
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
        except (detect.IsolationUnavailableError, jail.JailUnavailableError) as exc:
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


def build_child_spawner(
    cfg: config_model.Config,
    origin: pathlib.Path,
    record_state: pathlib.Path,
    *,
    explicit_leaves: frozenset[str],
    parent_session_id: str,
    parent_mode: str = "run",
    runtime: ChildRuntime,
    max_usd: float | None = None,
    auto_approve: bool = False,
    child_away: ipc.AwayMode = "wait",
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
        shared_standing = ipc.standing_dir(watch.parent_dir)
    # One fetch into the repository at a time, across every group this execution starts.
    import_lock = threading.Lock()
    hard_stop = threading.Event()

    def dispatch(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        if len(children) > cfg.harness.parallel.max_children:
            raise ParallelError("launch batch exceeds harness.parallel.max_children")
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
                mode="reviewer" if child.contract is not None else "run",
                task_source="panel" if child.contract is not None else child.task_source,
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

        with _prepared_workspaces(
            specs, children, cfg, origin, group_id, parent_session_id, record_state
        ) as workspaces:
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
                    workspace.attempt.guard(),
                    runtime.observing(
                        spec, record_state, child.continuation is not None, parent_events, watch
                    ) as poll,
                ):
                    return run_child_to_completion(
                        spec,
                        child.task,
                        pins=child.pins,
                        at=at,
                        cfg=cfg,
                        gate_source=gate_source,
                        explicit_leaves=explicit_leaves,
                        origin=origin,
                        record_state=record_state,
                        group=group_id,
                        parent=parent_session_id,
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
                threading.Thread(
                    target=_watch_child,
                    args=(
                        functools.partial(one, spec, child, asked, workspace),
                        result,
                        spec.session_id,
                        parent_events,
                    ),
                    name=f"agent6-child-{spec.session_id}",
                    daemon=True,
                ).start()
                workspaces[index] = None
                started.append(
                    child_records.StartedChild(spec.session_id, result, asked.set, workspace.notice)
                )
        return started

    return GroupSpawner(dispatch, hard_stop, functools.partial(resolve, cfg, reporter))


def build_parent_spawner(
    cfg: config_model.Config,
    origin: pathlib.Path,
    record_state: pathlib.Path,
    *,
    explicit_leaves: frozenset[str],
    mode: str,
    session_id: str,
    runtime: ChildRuntime,
    max_usd: float | None = None,
    auto_approve: bool = False,
    child_away: ipc.AwayMode = "wait",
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
    return build_child_spawner(
        cfg,
        origin,
        record_state,
        explicit_leaves=explicit_leaves,
        parent_session_id=session_id,
        parent_mode=mode,
        runtime=runtime,
        max_usd=max_usd,
        auto_approve=auto_approve,
        child_away=child_away,
        reporter=reporter,
        watch=watch,
        parent_events=parent_events,
    )
