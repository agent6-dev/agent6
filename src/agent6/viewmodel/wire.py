# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build the one-object wire snapshots of a session and of a machine instance.

`agent6 attach --json` prints them and the web serves them from the same fold.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

from agent6 import budget_usage
from agent6.machine import journal as machine_journal
from agent6.machine import semantics
from agent6.sessions import ipc, layout, process
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs.git import ref_read
from agent6.viewmodel import children, comparison, format, listing, merges, tail
from agent6.viewmodel.machine import logs as machine_logs
from agent6.viewmodel.machine import state as machine_state
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import state as viewmodel_state
from agent6.viewmodel.session import status as session_status
from agent6.viewmodel.session import view as state_view


def existing_run_branch(
    manifest: sessions_manifest.SessionManifest, repo: pathlib.Path | None
) -> str:
    """Return the run's branch while it exists, else "".

    The manifest names the branch at run start and git creates it at the first
    commit, so a run that never committed has none to merge or prune.

    Args:
        manifest: The session's manifest.
        repo: The repository to ask; None lets the manifest's word stand.

    Returns:
        The branch name, or "" when the manifest names none or the repo lacks it.
    """
    name = manifest.run_branch or ""
    if not name or (repo is not None and not ref_read.branch_exists(repo, name)):
        return ""
    return name


def commits_ref(manifest: sessions_manifest.SessionManifest, repo: pathlib.Path) -> str:
    """Return the ref holding the run's commits, what merge, diff and the footer read.

    The chain is the record and the branch a view of it: an operator's commit on the
    run branch takes it off the chain, and the run's later commits go on the chain
    alone, so the branch would show a frozen prefix of the run.

    Args:
        manifest: The session's manifest.
        repo: The repository.

    Returns:
        The run branch while it exists and still covers the chain, else the chain ref
        while it has a tip, else "" (the run recorded nothing).
    """
    chain = ref_read.chain_ref_for(manifest.session_id)
    head = ref_read.chain_tip(repo, chain)
    branch = existing_run_branch(manifest, repo)
    if branch and (head is None or ref_read.is_ancestor(repo, head, branch)):
        return branch
    return chain if head is not None else ""


def manifest_branches(
    session_dir: pathlib.Path, *, repo: pathlib.Path | None = None
) -> dict[str, str]:
    """Return the run header's branch facts from the session's manifest.

    The event fold does not carry them, and an operator needs to see where a run's
    work lives and where Merge puts the work.

    Args:
        session_dir: The session's state dir.
        repo: The repository; with it, `run_branch` is claimed only while the branch
            exists and `merged_into_checkout` only while the merge stamp still describes it
            (a resumed run commits past its stamp).

    Returns:
        `run_branch`, `base_branch`, `merged_into_checkout`, `commits_ref` and `branch_line`
        (their one wording), each present when known; empty for a run with no manifest.
    """
    try:
        manifest = sessions_manifest.read_manifest(session_dir)
    except sessions_manifest.ManifestError:
        return {}
    return branch_facts(manifest, repo)


def branch_facts(
    manifest: sessions_manifest.SessionManifest, repo: pathlib.Path | None
) -> dict[str, str]:
    """Return `manifest_branches` for a manifest already read.

    Attributes:
        run_branch: The run's branch when it still exists.
        base_branch: The recorded base branch when known.
        worktree: The linked worktree's absolute path when recorded.
        commits_ref: The ref holding the run's commits when available.
        merged_into_checkout: The merge destination while the stamp still covers the run.
        branch_line: The rendered branch and merge facts.

    Args:
        manifest: The session's manifest.
        repo: The repository, or None to take the manifest's word.

    Returns:
        The branch facts, each present when known.
    """
    out: dict[str, str] = {}
    run_branch = existing_run_branch(manifest, repo)
    if run_branch:
        out["run_branch"] = run_branch
    if manifest.base_branch:
        out["base_branch"] = manifest.base_branch
    if manifest.worktree is not None:
        out["worktree"] = str(manifest.worktree)
    if repo is not None and (ref := commits_ref(manifest, repo)):
        out["commits_ref"] = ref
    stamp = manifest.merged
    merged_into_checkout = ""
    if stamp and stamp.into:
        holds = repo is None or ref_read.merge_stamp_holds(
            repo, manifest.session_id, manifest.run_branch or "", stamp.tip
        )
        merged_into_checkout = stamp.into if holds else ""
    if merged_into_checkout:
        out["merged_into_checkout"] = merged_into_checkout
    # The line names the manifest's branch when merged, pruned or not, else the existing one.
    named = (manifest.run_branch or "") if merged_into_checkout else run_branch
    line = format.format_branch(named, manifest.base_branch or "", merged_into_checkout)
    if line:
        out["branch_line"] = line
    return out


def manifest_header(
    session_dir: pathlib.Path, *, repo: pathlib.Path | None = None, status: str = ""
) -> dict[str, Any]:
    """Return the session-header fields the event fold does not carry.

    Merged into every session snapshot, one-shot and streamed, so the header a page
    paints from cannot drift.

    Attributes:
        unreadable: Why the manifest cannot be read, which refuses resume, fork and merge; such
            a record carries no other header field.
        session_actions: Whether each session action applies to this session kind.
        foreground_target: The live command a background request addresses, when available.
        manifest_resume_blocker: Why the manifest refuses every resume (a child's record, a
            worktree that is gone), naming the `agent6 fork` command when one continues the
            run; absent when it refuses none.
        git_control: The launch git-control policy.
        base_sha: The run chain's base commit.
        unmerged: Whether the run holds unmerged work, when a repository is supplied.
        merged_into_parent: The parent whose chain received this child, or null without a merge.
        parent_merge_sha: The recorded parent-chain merge commit, or null.
        forked_from: The rendered fork lineage when recorded.
        worktree: The linked worktree path when recorded.
        children: ChildView rows in dispatch order, including launch failures and reviewers.
        dispatches: The session's dispatch records, each with its children's outcomes.
        placement: The child's rank and group id when recorded.
        placement.line: The rendered comparison placement.
        comparison: The group record from the parent, directly or through the child's group.

    Args:
        session_dir: The session's state dir.
        repo: The repository, or None to take the manifest's word on branches.
        status: The status word from the caller's own fold; "" scans the log for it.

    Returns:
        The branch facts, `unmerged` when the repo is given, `git_control`, `base_sha`,
        the fork lineage as `forked_from`,
        the `worktree` and the child's `placement` with its `line`; only `unreadable` for a
        run whose manifest cannot be read, and nothing for one with none yet.
    """
    header: dict[str, Any] = {}
    try:
        m = sessions_manifest.read_manifest(session_dir)
    except sessions_manifest.ManifestError as exc:
        if unreadable := listing.unreadable_reason(session_dir, exc):
            header["unreadable"] = unreadable
        return header
    header.update(branch_facts(m, repo))
    if repo is not None and not status:
        scan = session_log.scan_session_log(session_dir / layout.LOGS_NAME)
        status, _reason = session_status.status_for_session_dir(session_dir, scan.status_facts())
    branch_tips = ref_read.run_ref_tips(repo) if repo else None
    merge = merges.read_merge_state(session_dir, m, status, branch_tips, repo)
    if repo is not None:
        header["unmerged"] = merge.unmerged
    header["merged_into_parent"] = merge.merged_into_parent
    header["parent_merge_sha"] = merge.parent_merge_sha
    dispatches = children.dispatches_of(session_dir, branch_tips=branch_tips)
    nested = children.children_of(session_dir, dispatches)
    if nested:
        header["children"] = [dataclasses.asdict(child) for child in nested]
    if dispatches:
        header["dispatches"] = [dataclasses.asdict(view) for view in dispatches]
    # A reviewer's record and a machine draft's are read, never acted on.
    can_act = m.mode not in ("machine", "reviewer")
    actions = dict.fromkeys(("fork", "merge", "resume", "review"), can_act)
    actions["clear"] = actions["compact"] = can_act and m.parallel is None
    if can_act and (target := ipc.foreground_target(session_dir)):
        actions["background"] = True
        header["foreground_target"] = target
    header["session_actions"] = actions
    if blocker := listing.manifest_resume_blocker(m, session_dir.name):
        header["manifest_resume_blocker"] = blocker
    header["git_control"] = m.git_control
    header["base_sha"] = m.base_sha
    lineage = format.format_lineage(m.forked_from_session_id, m.forked_from_turn, m.forked_from_sha)
    if lineage:
        header["forked_from"] = lineage
    if m.worktree is not None:
        header["worktree"] = str(m.worktree)
    group_record = comparison.session_comparison(session_dir)
    if group_record is not None:
        header["comparison"] = group_record.model_dump(mode="json")
    if m.placement is not None:
        header["placement"] = m.placement.model_dump(mode="json")
        line, _rationale = format.format_compare(m.placement, group_record) or ("", "")
        header["placement"]["line"] = line
    return header


class UnknownCommitError(ValueError):
    """A commit sha that is none of the run's commits."""


def session_snapshot(
    session_dir: pathlib.Path,
    *,
    repo: pathlib.Path | None = None,
    commit: str = "",
    config_paths: tuple[pathlib.Path, ...] = (),
) -> dict[str, Any]:
    """Fold a session's state into the wire dict.

    The dict carries the dir-aware status (parked, dead, waiting, not the fold's
    blanket "running"), the dir-backed identity fill and the manifest header. A
    session with no log yet (a parked submission, a `fork --no-run`) folds nothing
    and lets the dir supply the word.

    Attributes:
        as_of: The selected commit's turn and sha, or null for the current snapshot.

        as_of.turn: The selected commit's turn number.
        as_of.sha: The selected commit identifier.

    Args:
        session_dir: The session's state dir.
        repo: The repository, or None to take the manifest's word on branches.
        commit: A commit sha of the run; folds only up to that commit and stamps `as_of`.
        config_paths: The front-end's `--config` files, for the context window.

    Returns:
        The session snapshot.

    Raises:
        UnknownCommitError: `commit` is none of the run's commits.
    """
    events = tail.tail_events(session_dir / layout.LOGS_NAME, follow=False)
    as_of: dict[str, Any] | None = None
    if commit:
        at = viewmodel_state.fold_until_commit(events, commit)
        if at is None:
            raise UnknownCommitError(f"no commit {commit} in this session")
        state = at
        as_of = {"turn": at.commits[-1].turn, "sha": at.commits[-1].sha}
    else:
        state = viewmodel_state.fold_session(events)
    word, _reason = session_status.status_for_session_dir(
        session_dir, state_view.status_facts(state)
    )
    header = manifest_header(session_dir, repo=repo, status=word)
    snap = state_view.session_state_as_dict(
        state, session_dir, header=header, config_paths=config_paths
    )
    snap["as_of"] = as_of
    return snap


def machine_snapshot(
    machine_dir: pathlib.Path,
    *,
    repo: pathlib.Path,
    execution: machine_logs.AgentExecution | None = None,
) -> dict[str, Any]:
    """Fold a machine instance's state into the wire dict.

    Carries the instance's `spend`: a machine runs unattended against
    `[budget].max_usd`, so every surface that watches one reads the same figure.

    Attributes:
        spend: The machine's cumulative usage.
        spend.cost_usd: Cumulative spend in USD.
        spend.usd_partial: Whether unpriced usage makes spend a lower bound.
        spend.text: The rendered spend.
        spend.input_tokens: Recorded input tokens.
        spend.output_tokens: Recorded output tokens.
        spend.in_flight_state: The agent-state execution still in flight, or null.
        work_line: The branch that holds the machine's unmerged work and the command that merges
            it; absent when there is none.

    Args:
        machine_dir: The instance's dir.
        repo: The repository the machine ran in.
        execution: The newest agent execution to fold in, when the caller has it.

    Returns:
        The machine snapshot.

    Raises:
        MachineError: The machine source cannot be loaded.
        JournalError: The journal is corrupt.
    """
    spec = semantics.load_machine(machine_dir / "machine.asm.toml")
    events = machine_journal.MachineJournal(machine_dir).read()
    ms = machine_state.fold_machine(spec, events)
    d = machine_state.machine_state_as_dict(ms, machine_dir, execution=execution)
    alive = process.worker_is_alive(machine_dir)
    spend, in_flight = machine_logs.machine_spend(events, machine_dir, alive=alive)
    d["spend"] = {
        "cost_usd": spend.usd,
        "usd_partial": spend.partial,
        "text": budget_usage.format_usd(spend.usd, partial=spend.partial),
        "input_tokens": spend.input_tokens,
        "output_tokens": spend.output_tokens,
        "in_flight_state": in_flight,
    }
    if line := machine_state.work_line(repo, spec, ms, alive=alive):
        d["work_line"] = line
    return d
