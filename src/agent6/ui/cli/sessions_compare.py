# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 sessions compare`: the advisory ranked comparison across already-run candidates.

Its own module so `sessions list` does not load the ranking.
"""

from __future__ import annotations

import contextlib
import pathlib

from agent6 import child_records, errors, grammar
from agent6.app import compare, resume_record
from agent6.app.parallel import child_results
from agent6.config import layer
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.ui.cli import common, compare_ranking, sessions_cmds
from agent6.vcs.git import ref_read, tree_read
from agent6.viewmodel import comparison, format, listing, merges, wire
from agent6.viewmodel.session import status as session_status


def _candidate_diff(
    cwd: pathlib.Path, manifest: sessions_manifest.SessionManifest
) -> tuple[str, str, bool]:
    """Return the diff a run introduced, read-only, without checking out its branch.

    A pruned branch reads from the recorded merge.

    Args:
        cwd: The repo.
        manifest: The run's manifest.

    Returns:
        `(diff, error, from_merge)`; the diff is "" when nothing records the change, and the
        error says why git could not read a recorded one. Neither blocks the comparison.
    """
    ref, merged = wire.commits_ref(manifest, cwd), manifest.merged
    if not ref and merged is None:
        return "", "", False
    try:
        # As in `sessions diff`, a run that started with no commit starts at the empty tree.
        base_sha = manifest.base_sha or tree_read.empty_tree(cwd)
        if ref or merged is None:
            return tree_read.diff_range(cwd, base_sha, ref), "", False
    except errors.GitError as exc:
        return "", exc.safe_message, False
    return _merged_diff(cwd, base_sha, merged)


def _merged_diff(
    cwd: pathlib.Path, base_sha: str, merged: sessions_manifest.MergeStamp
) -> tuple[str, str, bool]:
    """Return a pruned run's diff from its recorded merge.

    The merged tip serves while its objects exist, else what the run's own squash or merge
    commit changed over the target. A merge recorded any other way cannot isolate the run's
    change, and the error says so.

    Args:
        cwd: The repo.
        base_sha: The run's base.
        merged: The run's merge record.

    Returns:
        `(diff, error, from_merge)`, as `_candidate_diff` returns them.
    """
    error = ""
    if merged.tip:
        try:
            return tree_read.diff_range(cwd, base_sha, merged.tip), "", True
        except errors.GitError as exc:
            error = exc.safe_message
    sha = merged.sha
    if not sha or sha == sessions_manifest.NO_MERGE_COMMIT:
        return "", error, False
    if merged.method not in ("merge", "squash") or merged.via:
        return "", "the recorded merge cannot isolate this session's change", False
    # The merge that gave its target the first commit made one with no parent.
    before = base_sha if merged.target_before == "" else f"{sha}^1"
    try:
        return tree_read.diff_range(cwd, before, sha), "", True
    except errors.GitError as exc:
        return "", exc.safe_message, False


def _screen_candidates(
    cwd: pathlib.Path,
    resolved: list[tuple[sessions_layout.SessionLayout, sessions_manifest.SessionManifest]],
) -> tuple[list[child_records.CandidateBrief], dict[str, listing.SessionSummary], list[str]]:
    """Return briefs for the comparable runs and a note for each excluded one.

    A run without a session end has no verdict and a truncated spend, so ranking it would
    float it to first place and offer a merge of a branch still moving; it is excluded and
    named rather than silently dropped.

    Args:
        cwd: The repo.
        resolved: The runs with their manifests.

    Returns:
        The candidates, each one's listing row by session id, and the notes to print.
    """
    candidates: list[child_records.CandidateBrief] = []
    rows: dict[str, listing.SessionSummary] = {}
    notes: list[str] = []
    tips = merges.read_branch_tips(cwd)
    for layout, manifest in resolved:
        summary = listing.summarize_session_dir(layout.session_dir, branch_tips=tips, repo=cwd)
        if summary.status in session_status.LIVE_STATUS_WORDS:
            notes.append(
                f"note: {layout.session_id} is still {summary.status};"
                " excluded (stop it or let it finish first)"
            )
            continue
        if session_status.died_without_end(summary.status):
            notes.append(
                f"note: {layout.session_id} never finished ({summary.status});"
                " excluded from the ranking"
            )
            continue
        diff, error, from_merge = _candidate_diff(cwd, manifest)
        if from_merge:
            notes.append(
                f"note: {layout.session_id}'s branch is pruned; its change is read from"
                " the recorded merge"
            )
        rows[layout.session_id] = summary
        named = manifest.run_branch or ""
        branch = named if named and ref_read.branch_exists(cwd, named) else ""
        candidates.append(
            child_records.CandidateBrief(
                session_id=layout.session_id,
                task=compare.manifest_task(layout.session_dir, fallback=layout.session_id),
                diff=diff,
                verification=summary.verification,
                cost=child_records.Cost.of(child_results.child_usage(layout.session_dir)),
                ref=branch,
                tip=(ref_read.branch_tip_sha(cwd, branch) or "") if branch else "",
                diff_error=error,
            )
        )
    return candidates, rows, notes


def _group_children(cwd: pathlib.Path, parallel_id: str) -> tuple[str, ...]:
    """Return the child ids of a ranked group in child order; empty when no run names it.

    Args:
        cwd: The repo.
        parallel_id: The group's id as each child's manifest records it, or the id of the
            run that ranked it.

    Returns:
        The child ids; empty when no run names the group.
    """
    children: list[tuple[int, str]] = []
    runs = common._runs_dir(cwd)
    # A run that ranked a group names it in its comparison stamp.
    record = comparison.session_comparison(runs / parallel_id) if runs.is_dir() else None
    if record is not None and record.group:
        parallel_id = record.group
    if runs.is_dir():
        for d in runs.iterdir():
            with contextlib.suppress(sessions_manifest.ManifestError):
                m = sessions_manifest.read_manifest(d)
                if m.parallel is not None and m.parallel.group == parallel_id:
                    children.append((m.parallel.number, d.name))
    return tuple(name for _, name in sorted(children))


def _recorded_outcome(
    resolved: list[tuple[sessions_layout.SessionLayout, sessions_manifest.SessionManifest]],
    candidates: list[child_records.CandidateBrief],
) -> compare.RankOutcome | None:
    """Return a group's stamped verdict as a `RankOutcome`, for the ranking table.

    Args:
        resolved: The runs with their manifests.
        candidates: The comparable runs.

    Returns:
        The outcome, or None when any candidate lacks an auto-compare stamp (then it is judged).
    """
    ids = {c.session_id for c in candidates}
    children = [(layout, manifest) for layout, manifest in resolved if layout.session_id in ids]
    if not children:
        return None
    record = comparison.session_comparison(children[0][0].session_dir)
    if record is None or not ids.issubset(record.ranking):
        return None
    if any(
        manifest.placement is None or manifest.placement.group != record.group
        for _, manifest in children
    ):
        return None
    return compare.RankOutcome(
        ranking=tuple(sid for sid in record.ranking if sid in ids),
        rationale=record.rationale,
        ranked_by=record.ranked_by,
        judge_cost_usd=record.judge_cost_usd,
        judge_cost_partial=record.judge_cost_partial,
    )


def _cmd_compare(
    *, session_ids: tuple[str, ...], config_paths: tuple[pathlib.Path, ...], rejudge: bool = False
) -> int:
    """Print an advisory ranking of two or more already-run candidates.

    The same ranked report a run's rank merge prints (each of `[harness.parallel].judges` a
    reviewer child that ranks the runs, else the mechanical verify-then-cost ranking), for
    runs picked by hand, not necessarily from one group or one task. No merges, no stamps;
    the judges' own sessions stay in the reviewers bucket. A group id prints the verdict it
    recorded; ids named one by one are judged; `rejudge` judges either way, and can rank
    differently from the stamp the listings read.

    Args:
        session_ids: Two or more run ids, or one group id.
        config_paths: The `--config` files in command-line order, if any.
        rejudge: Judge afresh even for a group with a recorded verdict.

    Returns:
        The exit code; 2 when the ids do not name two comparable runs.
    """
    cwd = pathlib.Path.cwd()
    by_group = False
    if len(session_ids) == 1:
        # One id is a group's, comparing its children; anything else is one run, too few.
        children = _group_children(cwd, session_ids[0])
        by_group = bool(children)
        session_ids = children or session_ids
    if len(session_ids) < 2:
        common.error(
            "sessions compare needs 2 or more session ids, or one --parallel group id"
            f" (its children); got {len(session_ids)}."
        )
        return 2
    resolved: list[tuple[sessions_layout.SessionLayout, sessions_manifest.SessionManifest]] = []
    seen: set[str] = set()
    for query in session_ids:
        res = sessions_cmds._resolve_session_manifest(cwd, query, allow_model=True)
        if isinstance(res, int):
            return res
        layout, manifest = res
        if layout.session_id in seen:
            common.error(f"run {layout.session_id!r} was given more than once.")
            return 2
        seen.add(layout.session_id)
        resolved.append((layout, manifest))
    effective = layer.load_effective(cwd, config_paths)
    cfg = effective.config

    candidates, rows, notes = _screen_candidates(cwd, resolved)
    for note in notes:
        print(note)
    if not candidates:
        common.error("no comparable sessions; every session given is still live or never finished.")
        return 2

    merged = {
        layout.session_id: stamp.into
        for layout, manifest in resolved
        if (stamp := resume_record.covering_stamp(cwd, manifest)) is not None
    }
    # A branch-per-run run's branch appears at its first commit; a chain run's is unknown here.
    committed = {
        layout.session_id: ref_read.branch_exists(cwd, manifest.run_branch)
        for layout, manifest in resolved
        if manifest.run_branch
    }
    model_refs = {
        layout.session_id: wire.commits_ref(manifest, cwd)
        for layout, manifest in resolved
        if manifest.git_control == "model"
    }
    recorded = _recorded_outcome(resolved, candidates) if by_group and not rejudge else None
    if recorded is not None:
        count = grammar.plural(len(candidates), "child", "children")
        print(f"[agent6] the recorded verdict for {count}:")
        compare.print_ranked_candidates(
            candidates,
            recorded,
            rows=rows,
            merged_into=merged,
            committed=committed,
            model_refs=model_refs,
        )
        return 0

    reviewer = cfg.models.resolve("reviewer")
    # Advisory and stateless: only the group's auto-compare stamps a manifest.
    outcome = compare_ranking.rank(effective, candidates, cwd=cwd)
    print(f"[agent6] comparing {len(candidates)} sessions:")
    compare.print_ranked_candidates(
        candidates,
        outcome,
        rows=rows,
        merged_into=merged,
        committed=committed,
        model_refs=model_refs,
    )
    # Re-judging one group's children can contradict its stamp, which the listings read: say so.
    groups = {manifest.parallel.group if manifest.parallel else None for _, manifest in resolved}
    if outcome.ranking and len(groups) == 1 and None not in groups:
        stamped = next(
            (
                layout.session_id
                for layout, manifest in resolved
                if manifest.placement is not None and manifest.placement.winner
            ),
            None,
        )
        if stamped is not None and stamped != outcome.ranking[0]:
            print(
                f"\nnote: the recorded group verdict picked {stamped}"
                f" (the {format.WINNER_GLYPH} in listings); this fresh ranking is advisory"
                " and nothing was re-stamped."
            )
    if reviewer is None:
        print(
            "\n(no reviewer model configured; ranked mechanically: verify-pass first, then"
            " lower cost)"
        )
    return 0
