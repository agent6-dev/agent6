# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Read child results for completion and recovery, and record rankings."""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
from collections.abc import Callable, Sequence

from agent6 import budget_usage, child_records, errors, paths, terminal
from agent6.app import compare as app_compare
from agent6.app import reporter as app_reporter
from agent6.app import stop, worktrees
from agent6.app.parallel import launch as child_launch
from agent6.app.parallel import results as parallel_results
from agent6.app.parallel import trees as child_trees
from agent6.app.parallel import wait as child_wait
from agent6.config import model as config_model
from agent6.harness.parallel import repo as child_repo
from agent6.sandbox import detect, jail_launcher
from agent6.sessions import (
    child_dispatch,
    event_log,
    journal_model,
    journal_operator,
    lineage,
)
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs.git import ref_read, tree_read
from agent6.viewmodel import events, format, listing, tail, wire
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import state as session_state
from agent6.viewmodel.session import status as session_status


def finish_import(
    res: child_records.Launched,
    imported: child_records.Imported,
    *,
    cfg: config_model.Config,
    origin: pathlib.Path,
    group: str,
    reporter: app_reporter.Reporter,
    launching: Callable[[], bool] = lambda: False,
) -> child_records.ChildResult:
    """Finish an imported child: carry its memory back, clean its clone, read its outcome.

    Args:
        res: The child as it ran.
        imported: What the import retained.
        cfg: The origin's effective config.
        origin: The repository.
        group: The group the child belongs to.
        reporter: Receives the notes.
        launching: Whether a sibling in the same dispatch has yet to settle its launch.

    Returns:
        The child's result over the imported dir, its usage read from its record.
    """
    spec, dest = res.spec, imported.session_dir
    # The count of its uncommitted files reads the end tree here, and no cleanup follows a stop.
    with contextlib.suppress(
        errors.GitError,
        OSError,
        detect.IsolationUnavailableError,
        jail_launcher.JailUnavailableError,
    ):
        child_trees.pin_end(origin, spec.worktree, dest, cfg)
    result = recorded_result(spec, res.branch, dest, imported, origin=origin)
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
            f" the child's state. Did not carry back memory: {exc}"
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
            launch_dir=sessions_layout.launch_dir(own_state, group),
            cfg=cfg,
            launching=launching,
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
        The result; its end is `finished` or `stopped` only for a deliberate end, `failed` at
        a ceiling of its own, and its usage is read either way.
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
    ok = session_status.produced_result(summary.status, summary.stop_reason)
    # The import can outlive the child. Only the child's own end says what stopped it.
    status: child_records.EndStatus = (
        "failed" if not ok else "stopped" if summary.status == "stopped" else "finished"
    )
    error = "" if ok else format.status_label(summary.status, summary.detail)
    if error and recorded.stop_reason == "budget_exhausted" and recorded.end_summary:
        # The label holds the sentence's opening words; the rest names the cap.
        _, opening, cap = recorded.end_summary.partition("budget exhausted: ")
        error += f": {cap if opening else recorded.end_summary}"
    elif recorded.stop_reason == "provider_error" and recorded.end_summary:
        # The sentence opens with the label's words and can hold the provider's raw text.
        sentence = " ".join(terminal.scrub_terminal_controls(recorded.end_summary).split())
        error = error.replace("provider error", sentence, 1)
    end = child_records.ChildEnd(
        status,
        stopped_by=recorded.core.lifecycle.stopped_by if status == "stopped" else "",
        error=error,
        ref=imported.ref,
        commits=child_commits(origin, dest, imported),
        context=context,
        kept_clone=str(spec.worktree) if status == "stopped" and spec.worktree.is_dir() else "",
        uncommitted_files=child_trees.uncommitted(origin, dest, imported.tip)[0],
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


def child_provider(session_dir: pathlib.Path) -> str:
    """Return the provider entry that drove a child, "" when its manifest names none."""
    try:
        driver = sessions_manifest.read_manifest(session_dir).models.driver
    except sessions_manifest.ManifestError:
        return ""
    return driver.provider if driver is not None else ""


def child_usage(session_dir: pathlib.Path) -> budget_usage.UsageSettlement | None:
    """Read what a child used from its journal, as its parent settles it.

    Args:
        session_dir: The child's imported session dir.

    Returns:
        The inclusive cap reading, account balances and per-provider plan readings.
        Incomplete or unreadable descendant records leave the child unsettled (None), and so
        does a journal that is missing or unreadable, or whose model calls left no spend
        reading: what it spent is unknown. A child that made no model call spent nothing; one
        whose last call left no reading spent at least its last reading, and no more dollars
        when that call's provider had reported a plan.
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
    readings: list[tuple[int, str, budget_usage.PlanUsage]] = []
    called = False
    open_call: str | None = None  # the provider of a model call that no reading followed
    try:
        for directory in (session_dir, *lineage.descendants_of(session_dir)):
            for raw in tail.tail_events(directory / sessions_layout.LOGS_NAME, follow=False):
                kind = raw.get("type")
                if directory == session_dir and kind in ("model.call", "budget.update"):
                    # Every model call ends with a reading, so one without was cut off.
                    open_call = str(raw.get("provider") or "") if kind == "model.call" else None
                    called = called or open_call is not None
                if kind != "budget.update":
                    continue
                event = events.parse_event(raw)
                if not isinstance(event, journal_model.BudgetUpdate) or event.account is None:
                    continue
                account = event.account
                provider = account.provider or child_provider(directory)
                if not provider or not account.windows:
                    continue
                # Balance readings have their own account and observation time.
                at = account.observed_ns or int((events.event_epoch(raw.get("ts")) or 0.0) * 1e9)
                plan = budget_usage.PlanUsage(
                    windows=tuple(
                        budget_usage.PlanWindow(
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
    unpriced = scan.budget.session.usd_partial
    # A call on a subscription plan costs no dollars, whether or not it returned.
    cut_off = open_call is not None and open_call not in {plan for _, plan, _ in readings}
    return budget_usage.UsageSettlement(
        usd=scan.budget.session.usd,
        usd_observed_credits=scan.budget.session.usd_observed_credits,
        credit_readings=scan.credit_readings,
        usd_partial=unpriced or cut_off,
        cut_off=cut_off and not unpriced,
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
    private = sessions_layout.launch_dir(paths.state_dir(origin), group)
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
        branch = ref_read.run_branch_for(session_id)
        if child_dir and listing.session_is_live(child_dir):
            outcome = stop.stop_session(child_dir, by_parent=True, wait_s=child_wait.STOP_GRACE_S)
            reporter.note(f"child {child} [{session_id}]: {outcome.message}")
        if child_dir is None or not session_log.ran(child_dir / sessions_layout.LOGS_NAME):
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
            except (child_repo.ChildRepoError, sessions_manifest.ManifestError) as exc:
                results.append(unimported(res, origin, str(exc)))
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
                unimported(child_records.Launched(spec, child_dir, branch), origin, str(exc))
            )
            continue
        ref = ref_read.chain_ref_for(session_id) if manifest.git_control == "model" else branch
        tip = ref_read.chain_tip(origin, ref) or ""
        ref = ref if tip else ""
        imported = child_records.Imported(child_dir, ref, tip)
        results.append(recorded_result(spec, branch, child_dir, imported, origin=origin))
    return results


def unimported(
    res: child_records.Launched, origin: pathlib.Path, error: str
) -> child_records.ChildResult:
    """Return the journaled result even when the clone still holds the only copy of the work.

    Args:
        res: The launched child.
        origin: The parent's repository.
        error: Why nothing was imported.

    Returns:
        The result. Its end names the clone, when one is there, and its error says `its clone`
        for the clone's path: a reader whose commands cannot read the clone is told no path.
    """
    imported = child_records.Imported(res.session_dir, "", "")
    result = recorded_result(res.spec, res.branch, res.session_dir, imported, origin=origin)
    clone = str(res.spec.worktree)
    # The clone holds the files no commit holds, and the end names it.
    end = dataclasses.replace(
        result.end, uncommitted_files=0, kept_clone=clone if res.spec.worktree.is_dir() else ""
    )
    return dataclasses.replace(
        result, end=end, pid=res.pid, import_error=error.replace(clone, "its clone")
    )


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
    return 0 if imported.tip == base else tree_read.commit_count(origin, base, imported.tip)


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
