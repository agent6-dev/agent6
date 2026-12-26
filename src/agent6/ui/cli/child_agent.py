# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Start one child from its launch file.

`python -P -E -m agent6.ui.cli.child_agent` reads the file named by `AGENT6_LAUNCH`.
It validates the launch and loads the checked config snapshot beside it.
A new child's task goes straight from the file to `agent6.app.run.run_task`, not through argv.
`run_task` checks `directive.steer_problem` and prepares a leading `/review`.
A valid opening `/parallel` is task text here.
A continuation resumes the child with the parent's steer as text.
"""

from __future__ import annotations

import os
import pathlib
import signal
import stat
import sys
import threading
import time
import uuid
from collections.abc import Callable

from agent6 import kinds, paths
from agent6.app import preflight, resume, stop
from agent6.app import reporter as app_reporter
from agent6.app import run as app_run
from agent6.app.parallel import launch as child_launch
from agent6.app.session import setup as session_setup
from agent6.config import validation
from agent6.harness import operator_bridge
from agent6.sandbox import container
from agent6.sessions import ipc, ipc_approvals, process
from agent6.sessions import layout as sessions_layout
from agent6.ui.cli import common, entry, run
from agent6.viewmodel.session import log as session_log


def arm_deadline(
    session_dir: pathlib.Path,
    deadline_at: float,
    execution: str,
    *,
    grace_s: float = stop.KILL_GRACE_S,
    clock: Callable[[], float] = time.time,
) -> tuple[threading.Timer, threading.Timer]:
    """Arm the child's own backstop: a stop at the deadline, SIGTERM a grace later.

    Args:
        session_dir: The child's session dir.
        execution: The id the child will publish.
        deadline_at: The wall-clock second the child must have ended by.
        grace_s: From the request to the signal.
        clock: The wall clock.

    Returns:
        The two daemon timers, for a caller that cancels them.
    """

    def ended() -> bool:
        scan = session_log.scan_session_log(session_dir / "logs.jsonl")
        return scan.execution_id == execution and scan.finished

    def ask() -> None:
        if ended():
            return
        try:
            ipc.request_stop(session_dir, execution=execution, now=True, by="deadline")
        except ipc.StopError as exc:
            common.error(f"could not write the stop request for {session_dir.name}: {exc}")

    def term() -> None:
        worker = process.read_live_worker_identity(session_dir)
        if (
            worker
            and not worker.shared
            and worker.process[0] == os.getpid()
            and worker.execution == execution
            and not ended()
        ):
            os.kill(os.getpid(), signal.SIGTERM)

    delay = max(0.0, deadline_at - clock())
    timers = (threading.Timer(delay, ask), threading.Timer(delay + grace_s, term))
    for timer in timers:
        timer.daemon = True
        timer.start()
    return timers


def trusted_launch() -> child_launch.ChildLaunch:
    """Return the launch `AGENT6_LAUNCH` names, its config snapshot checked beside it.

    Returns:
        The child's facts.

    Raises:
        LaunchError: The variable is unset, or either file fails the private-file checks.
    """
    launch = child_launch.read()
    if launch is None:
        raise child_launch.LaunchError(
            f"{child_launch.ENV} is unset: the child agent starts from a launch file"
        )
    # The snapshot is trusted only beside the launch file, under the same private checks.
    snapshot = pathlib.Path(os.environ[child_launch.ENV]).parent / launch.config.name
    if launch.config != snapshot:
        raise child_launch.LaunchError(
            f"invalid child launch: the config snapshot {launch.config} is not beside it"
        )
    child_launch.read_private(launch.config)
    return launch


def main(*, reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER) -> int:
    """Start the child `AGENT6_LAUNCH` describes.

    Args:
        reporter: Receives the launch diagnostics, including a preflight refusal.

    Returns:
        The run's exit code; 2 for a refused launch.

    Raises:
        ContainerError: Container setup failed outside the clone access check.
    """
    try:
        launch = trusted_launch()
        launch.checked_clone(launch.worktree)
    except validation.ConfigError as exc:
        reporter.error(str(exc))
        return 2
    # The away mode is the operator's resolved policy; the run's prompts read the marker.
    os.environ["AGENT6_CHILD"] = "1"
    os.environ["AGENT6_DETACHED_AWAY"] = launch.away
    os.chdir(launch.worktree)
    # The clone is recorded when its commands could write its `.git`: git there needs its jail.
    session_setup.defer_git_ops_policy(launch.worktree, (launch.config,))
    if not preflight.require_git_repo(launch.worktree, reporter=reporter):
        return 2
    budget = (
        session_setup.BudgetOverrides(
            max_usd=launch.allowance.usd,
            max_tokens_fallback=launch.allowance.tokens,
            max_plan_points=launch.allowance.plan_points,
        )
        if launch.allowance is not None
        else session_setup.BudgetOverrides(max_usd=launch.max_usd)
    )
    sandbox = session_setup.SandboxOverrides(auto_approve=launch.auto_approve)
    # A contract makes the child a reviewer; without one it is a run.
    mode: kinds.LoopMode = "reviewer" if launch.contract is not None else "run"
    try:
        effective = session_setup.load_session_config(
            launch.worktree,
            (launch.config,),
            mode=mode,
            budget_overrides=budget,
            sandbox_overrides=sandbox,
        )
    except validation.ConfigError as exc:
        reporter.error(str(exc))
        return 2
    cfg = child_launch.apply_limits(effective.config, launch.limits)
    bucket = sessions_layout.bucket_dir(launch.record_state, kinds.session_bucket(mode))
    session_dir = bucket / launch.session_id
    started_at = time.time()
    execution = uuid.uuid4().hex
    timers = ()
    if launch.limits is not None and launch.limits.deadline_at is not None:
        paths.mkdir_for_real_user(session_dir)
        timers = arm_deadline(session_dir, launch.limits.deadline_at, execution)
    try:
        if launch.standing_dir is not None:
            ipc_approvals.share_standing_answers(session_dir, launch.standing_dir)
        if launch.continuation:
            return resume.resume_task(
                (launch.config,),
                launch.session_id,
                frontend=run.session_frontend((launch.config,)),
                reporter=reporter,
                cwd=launch.worktree,
                force=False,
                started_at=started_at,
                execution_id=execution,
                budget_overrides=budget,
                sandbox_overrides=sandbox,
                steer=f"{operator_bridge.PARENT_STEERING}\n{launch.continuation}",
            )
        return app_run.run_task(
            cfg,
            launch.task,
            frontend=run.session_frontend((launch.config,)),
            reporter=reporter,
            cwd=launch.worktree,
            started_at=started_at,
            execution_id=execution,
            operator_task=launch.operator_task if launch.operator_task is not None else launch.task,
            session_id=launch.session_id,
            mode=mode,
            contract=launch.contract,
            budget_overrides=budget,
            sandbox_overrides=sandbox,
            pins=launch.pins,
            explicit_leaves=effective.explicit_leaves,
            config_paths=(launch.config,),
            effective=effective,
        )
    except container.ContainerError as exc:
        if not str(exc).endswith(
            "agent6-jail: workspace mapping directory: Permission denied (os error 13)"
        ):
            raise
        # The launcher reports the path walk, not which component denied access.
        mode_bits = stat.S_IMODE(pathlib.Path().stat().st_mode)
        reporter.error(
            "the container user could not enter the child clone: permission denied."
            f" Host directory: {launch.worktree} (mode {mode_bits:04o})."
            " Use a container user that can enter the clone or set harness.parallel.tool = false"
        )
        return 2
    finally:
        for timer in timers:
            timer.cancel()
            timer.join()


def bootstrap() -> int:
    """Return the exit code and send the terminal diagnostic to the parent on stdout."""
    reason = ""

    def report(message: str) -> None:
        nonlocal reason
        # A refusal is one reporter call, even when it spans several lines.
        reason = message.removeprefix("ERROR: ").removeprefix("REFUSING: ")
        app_reporter.STDIO_REPORTER.err(message)

    reporter = app_reporter.Reporter(out=app_reporter.STDIO_REPORTER.err, err=report)
    code = entry.run_guarded(lambda: main(reporter=reporter), reporter=reporter)
    if code and reason and not sys.stdout.isatty():
        print(reason)
    return code


if __name__ == "__main__":
    sys.exit(bootstrap())
