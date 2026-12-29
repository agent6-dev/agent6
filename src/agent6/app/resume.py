# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `agent6 resume` lifecycle.

Picks a paused or crashed session back up from its snapshot, over the same
`SessionFrontend` seam `run_task` uses.
"""

from __future__ import annotations

import contextlib
import functools
import os
import pathlib
import uuid
from collections.abc import Callable

from agent6 import budget, kinds, operator_input, unicode_text
from agent6.app import (
    execution,
    execution_finish,
    fork_worktrees,
    preflight,
    resume_chain,
    resume_record,
    resume_setup,
    resume_tree,
)
from agent6.app import frontend as app_frontend
from agent6.app import reporter as app_reporter
from agent6.app.session import prepare as session_prepare
from agent6.app.session import setup as session_setup
from agent6.config import layer_data
from agent6.config import model as config_model
from agent6.harness import loop, loop_snapshot
from agent6.harness.prompt import repo_context
from agent6.sessions import event_log, process
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest


def replay_gate(
    cfg: config_model.Config,
    _budget: budget.BudgetTracker,
    _available: Callable[[str], bool],
    *,
    layout: sessions_layout.SessionLayout,
    snapshot: loop_snapshot.SessionSnapshot,
    isolation: kinds.IsolationLevel,
    events: event_log.EventSink,
    reporter: app_reporter.Reporter,
) -> config_model.Config:
    """Run a resumed execution's gate step: restore a guessed gate, then pin what it runs with.

    A config that names a gate, or `[]` for none, wins. Under `auto` the session's inferred or
    adopted gate comes back; with neither the execution starts with no gate.

    Args:
        cfg: The config with the execution's own gate, when it configures one.
        layout: The session's directory layout.
        snapshot: The run's last snapshot, whose gate a fork that has pinned none came from.
        isolation: The resolved isolation level.
        events: The run's event sink.
        reporter: Receives the reuse and change notes.

    Returns:
        The config with the gate this execution runs.
    """
    pinned = sessions_manifest.GateStamp(availability="pending")
    with contextlib.suppress(sessions_manifest.ManifestError, OSError):
        pinned = sessions_manifest.read_manifest(layout.session_dir).harness.gate
    execution_configured = not cfg.harness.verify.auto
    replayed = () if execution_configured else pinned.replay_command
    if replayed:
        cfg = cfg.with_verify_command(replayed)
    # Dropped last when commands are withheld, so nothing hands the gate back.
    cfg, withheld = session_prepare.settle_gate(
        cfg,
        layout,
        isolation,
        source="configured" if execution_configured else pinned.source,
        events=events,
        reporter=reporter,
    )
    # A withheld gate is neither a reuse nor a change.
    if replayed and not withheld:
        reporter.note(f"reusing this run's verify command: {preflight.gate_text(replayed)}")
    # A resolved pin outranks a snapshot that predates adoption or un-adoption.
    was = pinned.command if pinned.availability != "pending" else snapshot.verify_command
    if was != cfg.harness.verify.argv and not withheld:
        # Both directions: a gate that came and one that went each change what judges the work.
        reporter.note(
            "this run's verify gate changed:"
            f" was {preflight.gate_text(was)},"
            f" now {preflight.gate_text(cfg.harness.verify.argv)}"
        )
    return cfg


def resume_inputs(
    target: resume_record.ResumeTarget,
    snapshot: loop_snapshot.SessionSnapshot,
    start: resume_setup.ResumeStart,
    tree: resume_tree.TreeVerdict,
    held: session_prepare.Held,
    *,
    chain: resume_chain.ChainStart,
    kept: tuple[str, ...],
    config_paths: tuple[pathlib.Path, ...],
    steer: str,
    task: str | None,
    task_images: tuple[operator_input.ImageRef, ...],
    interactive: bool,
    budget_overrides: session_setup.BudgetOverrides | None,
    sandbox_overrides: session_setup.SandboxOverrides | None,
    reporter: app_reporter.Reporter,
) -> execution.ExecutionInputs:
    """Build what a resumed execution hands the body.

    Args:
        target: The session.
        snapshot: The run's last snapshot.
        start: The config and policy the execution starts under.
        tree: Whose the working tree's changes are.
        held: The teardown record, for the writer lock the auto-merge shares.
        chain: Where the execution's work starts, and the branch merged into the run's chain.
        kept: The outside paths left in the tree for the run.
        config_paths: The `--config` files an `/undo` fork is stamped under.
        steer: The `--steer` text.
        task: The task the session starts over on, composed from `steer`; None continues the
            snapshot.
        task_images: The images of the undone first message that go with `task`.
        interactive: Whether `-i` was given, or the question was typed at `ask>`.
        budget_overrides: The budget flags.
        sandbox_overrides: The sandbox flags.
        reporter: Receives the gate's and the fork's notes, and why a review's rules are missing.

    Returns:
        The inputs.
    """
    layout, manifest, cfg = target.layout, target.manifest, start.cfg
    base_rules = None
    if manifest.review is not None:
        rules = repo_context.review_rules(
            target.cwd, manifest.review.base_tree, cfg.sandbox.hide_paths
        )
        base_rules = rules.text
        if not rules.complete:
            # A review's start refuses here; its fork has to outlive a pruned base.
            reporter.warn(rules.reason or "review rules incomplete")
    return execution.ExecutionInputs(
        session_id=layout.session_id,
        mode=target.mode,
        role=target.role,
        explicit_leaves=start.effective.explicit_leaves,
        effective=start.effective,
        isolation=start.selection.isolation,
        resolved_skills=start.selection.resolved_skills,
        announced_plans=start.selection.announced_plans,
        tui_enabled=start.tui_enabled,
        interactive=interactive,
        task=task,
        operator_task=steer if task is not None else None,
        task_images=task_images,
        pins=snapshot.pins if task is not None else (),
        gate=functools.partial(
            replay_gate,
            layout=layout,
            snapshot=snapshot,
            isolation=start.selection.isolation,
            events=start.channels.events,
            reporter=reporter,
        ),
        chain_branch=manifest.run_branch or None,
        base_sha=chain.base_sha,
        untracked_at_start=tree.untracked_at_start,
        resume_state_path=target.snapshot_path,
        undo_forker=session_prepare.undo_forker(
            config_paths, layout.session_id, cwd=target.repo, reporter=reporter
        ),
        prompts=start.channels.prompts,
        # The question this execution answers: without a steer, the last one the conversation holds.
        ask_transcript_task=steer.strip() or snapshot.last_steer[1] or manifest.user_task,
        resume_steer=steer if task is None else "",
        resume_edits=loop.ResumeEdits(kept, has_end_tree=bool(tree.end_tree)) if kept else None,
        merged_in=chain.merged_in,
        budget_overrides=budget_overrides,
        sandbox_overrides=sandbox_overrides,
        resuming=True,
        worktree_git_dir=manifest.worktree_git_dir,
        mirror_into=fork_worktrees.mirror_origin(target.repo, target.cwd),
        worker_lock_fd=held.worker_lock_fd,
        base_rules=base_rules,
    )


def resume_task(
    config_paths: tuple[pathlib.Path, ...],
    session_id: str,
    *,
    frontend: app_frontend.SessionFrontend,
    cwd: pathlib.Path | None = None,
    force: bool,
    started_at: float,
    execution_id: str | None = None,
    shared_worker: bool = False,
    from_next_prompt: bool = False,
    tui: bool = False,
    budget_overrides: session_setup.BudgetOverrides | None = None,
    sandbox_overrides: session_setup.SandboxOverrides | None = None,
    preset: str = "",
    allow_task: bool = False,
    steer: str = "",
    interactive: bool = False,
    model: str = "",
    effort: kinds.EffortPick | None = None,
    merge_from: str = "",
    _child_config: layer_data.EffectiveConfig | None = None,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> int:
    """Resume a paused or crashed session from its snapshot.

    The budget is a fresh ceiling per execution.
    A fork's execution drives the fork's own worktree.
    A steer that replaces a first message `/undo` took back starts the session over on it.
    Each stage reports its refusal and raises it; the stages run in preflight order, and
    `hold` releases what they took.

    Args:
        config_paths: The `--config` files in command-line order; none means discovery alone.
        session_id: The session's id or prefix.
        frontend: The surface's seam: console, confirms, approvals, questions.
        cwd: The repository directory; None uses the process cwd.
        force: Whether to resume onto a chain tip that diverged from the snapshot.
        execution_id: The execution the caller started, allocated here if omitted.
        shared_worker: The worker also serves other executions.
        started_at: The instant this execution began; the stale-state clear keeps
            bridge markers written since.
        from_next_prompt: Whether the terminal command already started its first execution.
        tui: Whether `--tui` was asked for.
        budget_overrides: The budget flags the lifecycle re-reads.
        sandbox_overrides: The sandbox flags the lifecycle re-reads.
        preset: The `--preset` flag's value.
        allow_task: Whether this surface accepts `/task` on resume.
        steer: An operator follow-up queued for the loop's first boundary.
        interactive: Whether `-i` was given, or the question was typed at `ask>`.
        model: The `--model` value for this execution.
        effort: The reasoning effort from this execution on; `inherit` takes the role's from the
            config again; None keeps the recorded one, or takes the one of the role that `model`
            picks.
        merge_from: A branch to merge into the run's chain before the first turn, its
            conflicts left as markers for the run to resolve; "" merges nothing.
        _child_config: The snapshot the continuing child's Git preflight used.
        reporter: Receives every refusal and note.

    Returns:
        The process exit code.
    """
    repo = cwd if cwd is not None else pathlib.Path.cwd()
    # The steer enters the session here; an argv byte not in UTF-8 is a lone surrogate.
    steer = unicode_text.valid_unicode(steer)
    try:
        target = resume_record.find_resume(
            repo,
            session_id,
            allow_task=allow_task,
            steer=steer,
            model=model,
            reporter=reporter,
        )
        layout = target.layout
        with session_prepare.hold(layout, frontend=frontend, reporter=reporter) as held:
            # One writer per session dir, taken before any shared state is touched.
            held.worker_lock_fd = session_prepare.take_single_writer(layout, reporter=reporter)
            scan = resume_record.reopen_record(
                target, steer=steer, merge_from=merge_from, reporter=reporter
            )
            if target.manifest.parked is not None:
                # Before the bridge reset: a steer seeded here would stay beside run_task's own.
                held.in_session = True
                return resume_setup.start_parked(
                    target,
                    target.manifest.parked,
                    held,
                    config_paths=config_paths,
                    frontend=frontend,
                    started_at=started_at,
                    tui=tui,
                    interactive=interactive,
                    budget_overrides=budget_overrides,
                    sandbox_overrides=sandbox_overrides,
                    preset=preset,
                    steer=steer,
                    effort=effort,
                    reporter=reporter,
                )
            carried = resume_record.reset_bridge(target, started_at=started_at)
            held.in_session = True
            held.repo_lock_fd = resume_setup.take_checkout(target, reporter=reporter)
            snapshot = resume_record.read_snapshot(target, reporter=reporter)
            merged = resume_record.check_chain(target, force=force, reporter=reporter)
            start = resume_setup.resume_start(
                target,
                snapshot,
                carried,
                config_paths=config_paths,
                _child_config=_child_config,
                frontend=frontend,
                from_next_prompt=from_next_prompt,
                tui=tui,
                interactive=interactive,
                budget_overrides=budget_overrides,
                sandbox_overrides=sandbox_overrides,
                preset=preset,
                steer=steer,
                effort=effort,
                reporter=reporter,
            )
            chain = resume_setup.chain_start(
                target, merged, start.identity, merge_from=merge_from, reporter=reporter
            )
            tree = resume_tree.classify(
                target.cwd,
                layout,
                target.manifest,
                start.cfg,
                mode=target.mode,
                snapshot=snapshot,
                scan=scan,
                merged=merged,
                can_ask=frontend.capabilities.can_ask,
                reporter=reporter,
            )
            held.untracked_at_start = tree.untracked_at_start
            # Written once the preflight passed: a refused resume never had a live worker, and
            # the question the settle asks reaches `agent6 answer`.
            execution_id = execution_id or uuid.uuid4().hex
            process.write_worker_pid(
                layout.session_dir,
                os.getpid(),
                execution_id,
                shared=shared_worker or (interactive and target.mode == "ask"),
            )
            frontend.worker_registered()
            kept = resume_setup.settle_tree(target, start, tree, held, reporter=reporter)
            resume_chain.move_chain(
                target.cwd, layout, target.manifest, chain, start.identity, reporter=reporter
            )
            task = resume_record.new_opening(target, snapshot, steer, merge_from=merge_from)
            task_images: tuple[operator_input.ImageRef, ...] = ()
            if task is None:
                resume_record.queue_resume_steer(
                    layout, steer, allow_task=allow_task, reporter=reporter
                )
            else:
                task_images = resume_record.drop_opening(target, snapshot, steer)
            resume_setup.stamp_resume(
                target,
                start,
                tree,
                chain.base_sha,
                steer=steer,
                starts_over=task is not None,
                effort=effort,
                reporter=reporter,
            )
            end = execution.run_execution(
                start.cfg,
                layout,
                resume_inputs(
                    target,
                    snapshot,
                    start,
                    tree,
                    held,
                    chain=chain,
                    kept=kept,
                    config_paths=config_paths,
                    steer=steer,
                    task=task,
                    task_images=task_images,
                    interactive=interactive,
                    budget_overrides=budget_overrides,
                    sandbox_overrides=sandbox_overrides,
                    reporter=reporter,
                ),
                execution_id=execution_id,
                frontend=frontend,
                reporter=reporter,
                events=start.channels.events,
                transcript_sink=start.channels.transcript_sink,
                cwd=target.cwd,
                state_dir=target.state,
                from_next_prompt=from_next_prompt,
            )
            held.detached = end.detached is not None
    except preflight.SessionRefusedError as refusal:
        return refusal.rc
    finally:
        # With the session's locks released: a follow-up typed in the view starts.
        frontend.leave_view("resume")
    if end.detached is None:
        return end.rc
    return execution_finish.detach_to_background(
        end.detached,
        frontend=frontend,
        cfg=start.cfg,
        loaded=session_setup.loaded_config(start.effective, start.cfg),
        mode=target.mode,
        sandbox_overrides=sandbox_overrides,
        isolation=start.selection.isolation,
        layout=layout,
        cwd=repo,
        flags=session_setup.override_flags(budget_overrides, sandbox_overrides),
        reporter=reporter,
    )
