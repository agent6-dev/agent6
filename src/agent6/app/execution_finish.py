# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Record an escaping execution and settle the commits it leaves."""

from __future__ import annotations

import contextlib
import pathlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from agent6 import budget as agent6_budget
from agent6 import errors, kinds
from agent6.app import (
    finalize,
    fork_worktrees,
    worktree_setup,
)
from agent6.app import frontend as app_frontend
from agent6.app import reporter as app_reporter
from agent6.app.parallel import launch as child_launch
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.harness import loop, loop_snapshot, run_chain
from agent6.sandbox import detect, jail_launcher
from agent6.sessions import event_log, ipc, ipc_approvals, journal, lock, process
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.tools import target_policy
from agent6.vcs.git import ref_read, worktree_ops
from agent6.viewmodel.session import status as session_status

if TYPE_CHECKING:
    from agent6.app import execution


def detach_to_background(
    end: journal.SessionStop,
    *,
    frontend: app_frontend.SessionFrontend,
    cfg: config_model.Config,
    loaded: config_model.Config,
    mode: str,
    sandbox_overrides: session_setup.SandboxOverrides | None,
    isolation: kinds.IsolationLevel,
    layout: sessions_layout.SessionLayout,
    cwd: pathlib.Path,
    flags: Sequence[str],
    reporter: app_reporter.Reporter,
) -> int:
    """Hand a detached execution to a background `resume` under this invocation's flags.

    Called once the caller has released the run's locks. Where the resume will ask for commands,
    asks how approvals are answered while nothing watches; spawns, then prints the reattach line
    only for a spawn that happened. A refused resume makes the detach the session's end.

    Args:
        end: The end the execution left out of the journal.
        frontend: The injected front-end.
        cfg: The config of the execution that ended, which decides while its setup is still due.
        loaded: The config as the layers set it (`session_setup.loaded_config`).
        mode: The session mode.
        sandbox_overrides: This invocation's sandbox flags, which `flags` holds as options.
        isolation: The resolved isolation level.
        layout: The session's directory layout.
        cwd: The workspace.
        flags: This invocation's overrides as CLI options.
        reporter: Where the reattach line goes.

    Returns:
        The process exit code: 130 when the end was recorded, 0 when a worker took the session.
    """
    # Once the worktree is set up, the resume has the mode's own permission again.
    if not worktree_setup.session_needs_setup(layout.session_dir):
        cfg = session_setup.session_config(loaded, mode, sandbox_overrides)
    if (
        target_policy.resolve_run_commands(cfg, isolation) == "ask"
        and ipc_approvals.standing_answer(layout.session_dir, ipc_approvals.COMMAND_SCOPE)
        != "session"
    ):
        frontend.prompt_detach_away_mode(layout.session_dir, app_frontend.approval_scopes(cfg))
    err = frontend.spawn_detached_resume(cwd, layout.session_id, flags)
    if not err:
        reporter.out(f"\n[agent6] detached: {layout.session_id} continues in the background.")
        reporter.out(f"          reattach:  agent6 attach {layout.session_id}")
        return 0
    reporter.note(err)
    summary = (
        f"operator detached at turn {end.last_turn};"
        f" the background resume was refused: {err.splitlines()[0]}"
    )
    if not _record_end(layout, end.model_copy(update={"summary": summary})):
        return 0
    finalize.print_resume(layout, reporter=reporter)
    return session_status.EXIT_OPERATOR_STOP


def _record_end(layout: sessions_layout.SessionLayout, end: journal.SessionStop) -> bool:
    """Journal the end of an execution that released its locks, then clear its worker pid.

    The pid goes last, or a reader between the two finds a session with no worker and no end.

    Args:
        layout: The session's directory layout.
        end: The end.

    Returns:
        False when another worker holds the session or has held it since: its record stands.
    """
    writer = lock.acquire_single_writer(layout.session_dir)
    try:
        worker = process.read_worker_identity(layout.session_dir)
        if writer is None or worker is None or worker.execution != end.execution_id:
            return False
        event_log.EventSink(layout.logs_path).emit(end)
        return True
    finally:
        process.clear_worker_pid(layout.session_dir)
        lock.release_single_writer(writer)


def escape_reason(exc: BaseException) -> loop_snapshot.SessionEndReason:
    """Return the end reason an escaping exception stands for.

    Args:
        exc: The escaping exception.

    Returns:
        "interrupted" for Ctrl-C or a closed output pipe (`agent6 run ... | head`), the
        operator's side going away; "sandbox_unavailable" for a jail, container or isolation
        level the host refused; else "crashed".
    """
    if isinstance(exc, (KeyboardInterrupt, BrokenPipeError)):
        return "interrupted"
    if isinstance(exc, (jail_launcher.JailUnavailableError, detect.IsolationUnavailableError)):
        return "sandbox_unavailable"
    return "crashed"


def journal_escape(
    events: event_log.EventSink,
    exc: BaseException,
    *,
    execution_id: str,
    last_turn: int,
    trees: tuple[str, str] = ("", ""),
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> loop_snapshot.SessionEndReason:
    """Journal the end an escape leaves.

    Without one every surface reads the dead run as running until the silence window expires;
    a dead journal must not mask the exit code.

    Args:
        events: The run's event sink.
        exc: The escaping exception.
        execution_id: The execution that stopped.
        last_turn: The number of the turn it ended on, 0 when it reached none.
        trees: What `trees_left` measured, so the next resume tells the run's files from the
            operator's.
        reporter: Where to show the live count when a signal stops the run.

    Returns:
        The reason journaled.
    """
    reason = escape_reason(exc)
    left: dict[str, Any] = {
        key: tree for key, tree in zip(("tree", "index_tree"), trees, strict=True) if tree
    }
    # A blocked call can take the stop's SIGTERM before it reads the request.
    if reason == "interrupted":
        request = ipc.StopReader(events.path.parent, execution_id)()
        if request and request.by:
            left["stopped_by"] = request.by
        elif request is None and isinstance(exc, child_launch.ParentExited):
            left["stopped_by"] = "parent_exit"
        if request and (notice := request.live_notice):
            left["summary"] = notice
    with contextlib.suppress(event_log.EventWriteError):
        events.emit(
            journal.SessionStop(
                execution_id=execution_id,
                reason=reason,
                last_turn=last_turn,
                verification=None,
                **left,
            )
        )
    if summary := left.get("summary"):
        reporter.err(f"[agent6] {summary}")
    return reason


def trees_left(chain: run_chain.RunChain, mode: str) -> tuple[str, str]:
    """Return the working and staged trees a run leaves, for the end an escape journals.

    The read runs git inside the escape handler, where another Ctrl-C can land: the end is
    then written without the trees rather than not at all.

    Args:
        chain: The run's chain, which measures the trees as an end the loop declares does.
        mode: The session mode.

    Returns:
        The ids `RunChain.tree_ids` returns; both empty outside run mode or when the read is
        interrupted.
    """
    if mode != "run":
        return "", ""
    try:
        return chain.tree_ids()
    except KeyboardInterrupt:
        return "", ""


def _copy_last_commits(
    cfg: config_model.Config,
    layout: sessions_layout.SessionLayout,
    inputs: execution.ExecutionInputs,
    mirror: run_chain.MirrorTarget,
    *,
    wf: loop.Harness | None,
    end_block: bool,
    reporter: app_reporter.Reporter,
    cwd: pathlib.Path,
) -> str:
    """Copy a clone's commits into its repository once more, and warn of what git refused.

    A merge taken in or an undo moves the chain with no commit; under `git.control = "model"`
    the model's own commits are the record.

    Args:
        cfg: The config the tools resolved.
        layout: The session's directory layout.
        inputs: What the lifecycle hands the body.
        mirror: The repository the session copies its commits into.
        wf: The harness, or None when the execution escaped before it was built.
        end_block: The run ends in the block that names the commits only the clone holds.
        reporter: The output channels.
        cwd: The workspace.

    Returns:
        Why the repository's copy is not to be merged: the commits that only the clone holds, or
        that this copy failed; "" for neither.
    """
    failed = ""
    try:
        if cfg.git.control == "model":
            worktree_ops.mirror_session(
                mirror.repository,
                cwd,
                ref_read.chain_ref_for(inputs.session_id),
                None,
                sender=mirror.sender,
                head=True,
            )
        elif wf is not None and (refused := wf.parts.chain.mirror()):
            where = f"{inputs.chain_branch} could not be made in {inputs.mirror_into}"
            reporter.warn(f"branch {where}: {refused}")
    except errors.GitError as exc:
        failed = str(exc)
    lost = None
    with contextlib.suppress(sessions_manifest.ManifestError):
        manifest = sessions_manifest.read_manifest(layout.session_dir)
        lost = fork_worktrees.uncopied_commits(mirror.repository, layout.session_dir, manifest)
    if failed and not (lost and end_block):
        reporter.warn(
            f"the session's commits could not be copied into {inputs.mirror_into}: {failed};"
            f" they are in its worktree {cwd}"
        )
    if lost:
        return lost.text
    into = inputs.mirror_into
    return f"the last copy of the session's commits into {into} failed" if failed else ""


def finish_chain(
    cfg: config_model.Config,
    layout: sessions_layout.SessionLayout,
    inputs: execution.ExecutionInputs,
    *,
    wf: loop.Harness | None,
    result: loop_snapshot.SessionResult | None,
    interrupted: bool,
    mirror: run_chain.MirrorTarget | None,
    budget: agent6_budget.BudgetTracker,
    events: event_log.EventSink,
    reporter: app_reporter.Reporter,
    cwd: pathlib.Path,
) -> None:
    """Copy a clone's last commits into its repository, then merge a run that finished.

    Runs once every close succeeded: no merge runs on an execution whose teardown failed.

    Args:
        cfg: The config the tools resolved.
        layout: The session's directory layout.
        inputs: What the lifecycle hands the body.
        wf: The harness, or None when the execution escaped before it was built.
        result: How the run ended, or None when it escaped.
        interrupted: Whether the operator interrupted the run.
        mirror: The repository a session in a clone copies its commits into, or None.
        budget: The run's budget, which the merge's message spends from.
        events: The run's event sink.
        reporter: The output channels.
        cwd: The workspace.
    """
    mode = inputs.mode
    uncopied = ""
    if mirror is not None and mode == "run":
        # An undone, a detached and a crashed run end without the block.
        end_block = interrupted or (
            result is not None and result.unrecorded is None and result.reason != "undone"
        )
        uncopied = _copy_last_commits(
            cfg, layout, inputs, mirror, wf=wf, end_block=end_block, reporter=reporter, cwd=cwd
        )
    # A child's base branch belongs to its throwaway clone. Its parent owns the merge.
    auto_merge = cfg.git.auto_merge and mode == "run" and not child_launch.is_child()
    if interrupted or result is None or not auto_merge:
        return
    if finalize.auto_merge_eligible(result) and not uncopied:
        finalize.finalize_auto_merge(
            # The merge target is the repository's branch, not the clone's.
            inputs.mirror_into or cwd,
            layout=layout,
            cfg=cfg,
            reporter=reporter,
            budget=budget,
            events=events,
            worker_lock_fd=inputs.worker_lock_fd,
        )
        return
    if result.reason not in finalize.AUTO_MERGE_ENDS:
        reason = f"the run ended on {result.reason}, not finish_session or children_ranked"
    elif result.child_verification:
        child_id = result.child_verification.session_id
        reason = f"only child {child_id} verified the final tree"
    elif uncopied:
        reason = uncopied
    else:
        reason = f"the gate on the final tree is {result.verification}"
    reporter.note(f"auto_merge skipped: {reason}")
