# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Write the manifest.json a run starts with, and every stamp that rewrites it.

The reader and the on-disk shape (`SessionManifest`) live in `sessions.manifest`.
"""

from __future__ import annotations

import contextlib
import datetime
import pathlib
from collections.abc import Callable, Mapping
from typing import Any

from agent6 import __version__, evidence, kinds, portable, task_text
from agent6.app import reporter as app_reporter
from agent6.app.parallel import launch as child_launch
from agent6.config import harness_config, layer_data
from agent6.config import model as config_model
from agent6.models import registry
from agent6.sessions import event_log, manifest
from agent6.sessions import layout as sessions_layout
from agent6.tools import target_policy

_LEVELS: dict[str, kinds.IsolationLevel] = {"full": "full", "partial": "partial", "none": "none"}


def _policy_stamp(cfg: config_model.Config, isolation: str) -> manifest.PolicyStamp:
    """Return the policy stamp: the resolved level and the network its commands join.

    Args:
        cfg: The run's config.
        isolation: The resolved isolation level; "" for a stamp naming no level (a group
            parent's), which then knows no network either.

    Returns:
        The stamp, holding resolved words since `auto` degrades; with no level, the configured
        `run_commands`.
    """
    level = _LEVELS.get(isolation)
    if isolation and cfg.sandbox.isolation == "container":
        isolation = "container"  # the launcher's level inside is none; the surfaces say where
    return manifest.PolicyStamp(
        run_commands=(
            target_policy.resolve_run_commands(cfg, level)
            if level is not None
            else cfg.sandbox.run_commands
        ),
        isolation=isolation or str(cfg.sandbox.isolation),
        network=target_policy.resolve_network(cfg, level) if level is not None else "",
        commit_per_turn=cfg.git.commit_per_turn,
    )


def _model_brief(
    cfg: config_model.Config,
    rm: harness_config.RoleModel | None,
    source: str,
    sources: Mapping[str, str],
) -> manifest.ModelBrief | None:
    """Return the effective effort and origin, or None without a route."""
    if rm is None:
        return None
    effort = registry.model_effort(cfg, rm)
    replaced = registry.replacement(cfg, rm, "effort")
    return manifest.ModelBrief(
        provider=rm.provider,
        model=rm.model,
        effort=effort,
        effort_source=(
            f"{replaced.key} ({sources.get(replaced.leaf, 'configured')})"
            if replaced is not None
            else "provider default"
            if effort is None
            else "backend default"
            if rm.level is None
            else source
        ),
    )


def _models_brief(
    cfg: config_model.Config,
    mode: str,
    sources: Mapping[str, str],
    effort_source: str,
    *,
    review_requested: bool = False,
) -> manifest.ModelsBrief:
    """Return the execution's roles and reviewers with each effort's config origin."""
    # A reviewer reads the configured roles, also the one that a session's driver stands in for.
    configured = cfg.model_copy(update={"models": cfg.models.baseline})

    def role_source(role: str, leaf: str = "", *, of: config_model.Config = configured) -> str:
        key = layer_data.source_key(of, f"models.{role}.effort")
        return layer_data.source_text(
            leaf or f"models.{role}.effort", key, sources.get(key, "configured")
        )

    reviewers: dict[str, manifest.ModelBrief] = {}
    if review_requested or cfg.review.when != "never":
        roster = cfg.review.reviewers or (harness_config.ReviewerConfig(focus="security"),)
        for index, entry in enumerate(roster, 1):
            source = (
                sources.get("review.reviewers", "configured")
                if entry.effort is not None
                else role_source(entry.role, "review.reviewers")
            )
            brief = _model_brief(cfg, cfg.models.resolve_reviewer(entry), source, sources)
            if brief is not None:
                reviewers[f"reviewer {index} ({entry.focus})"] = brief
    own = kinds.session_kind(mode).role
    role = cfg.models.driver_role(own)
    return manifest.ModelsBrief(
        driver=_model_brief(
            cfg, cfg.models.resolve(own), effort_source or role_source(role, of=cfg), sources
        ),
        reviewer=_model_brief(
            cfg, configured.models.resolve("reviewer"), role_source("reviewer"), sources
        ),
        helper=_model_brief(cfg, cfg.models.resolve("helper"), role_source("helper"), sources),
        reviewers=reviewers,
        driver_role=role,
    )


def write_manifest(path: pathlib.Path, m: manifest.SessionManifest) -> None:
    """Serialize the manifest to disk atomically; the one place one reaches disk.

    An older manifest is upgraded to the shape written; a newer one never reaches here, since
    `read_manifest` refuses it.

    Args:
        path: The manifest file.
        m: The manifest to write.
    """
    if m.version != manifest.MANIFEST_VERSION:
        m = m.model_copy(update={"version": manifest.MANIFEST_VERSION})
    portable.atomic_write(path, m.model_dump_json(indent=2) + "\n")


def write_session_manifest(
    layout: sessions_layout.SessionLayout,
    *,
    session_id: str,
    source_session_id: str | None = None,
    user_task: str,
    operator_task: str | None = None,
    base_sha: str,
    base_branch: str,
    run_branch: str | None,
    cfg: config_model.Config,
    config_sources: Mapping[str, str] | None = None,
    effort_source: str = "",
    mode: str = "run",
    preset: kinds.RankedPreset = kinds.NO_PRESET,
    gate: manifest.GateStamp | None = None,
    isolation: str = "",
    forked_from_session_id: str | None = None,
    forked_from_turn: int | None = None,
    forked_from_sha: str | None = None,
    forked_from_journal_size: int | None = None,
    opening_undone: bool = False,
    worktree: pathlib.Path | None = None,
    worktree_git_dir: pathlib.Path | None = None,
    review: manifest.ReviewStamp | None = None,
    worktree_set_up: bool = False,
) -> None:
    """Write the manifest.json a new run or fork starts with.

    Args:
        layout: The session's directory layout.
        session_id: The new session's id.
        source_session_id: The session whose context `--from` seeded into this one.
        user_task: The operator's task.
        operator_task: The words before composition, when available.
        base_sha: The commit the run started from.
        base_branch: The branch the run started from.
        run_branch: The branch the start cut, when one was.
        cfg: The resolved config.
        config_sources: The layer that supplied each config leaf.
        effort_source: What set the driver's effort; "" for the key of its role.
        mode: The session's mode, a `kinds.SESSION_KINDS` name.
        preset: The preset the run uses and what named it, which a resume applies again.
        gate: A fork's pinned gate record from its source.
        isolation: The resolved isolation level.
        review: What a `/review` session compares, None for any other session.
        forked_from_session_id: A fork's source run.
        forked_from_turn: The turn a fork was cut at.
        forked_from_sha: The workspace sha at that turn.
        forked_from_journal_size: How much of the source's journal the fork's conversation holds,
            in bytes; None when unknown.
        opening_undone: Whether the fork is an `/undo` of the session's first message.
        worktree: The session's own checkout, a fork's or a `run --worktree`'s.
        worktree_git_dir: The repository git dir the worktree points into.
        worktree_set_up: Whether the checkout already ran its setup command (an `/undo`
            fork in its source's worktree).
    """
    lineage = parallel_lineage()
    if gate is None:
        gate = manifest.GateStamp(
            command=cfg.harness.verify.argv,
            source="configured" if cfg.harness.verify.argv else "",
            availability="pending" if mode in ("run", "plan") else "ready",
        )
    m = manifest.SessionManifest(
        agent6_version=__version__,
        session_id=session_id,
        # `fork` and `resume` act on session_mode(), never on this string.
        mode=mode,
        start_ts=datetime.datetime.now(tz=datetime.UTC).isoformat(timespec="microseconds"),
        user_task=(
            operator_task if operator_task is not None else task_text.operator_task_text(user_task)
        )[:4000],
        base_sha=base_sha,
        base_branch=base_branch,
        run_branch=run_branch,
        git_control=cfg.git.control,
        models=_models_brief(
            cfg,
            mode,
            config_sources or {},
            effort_source,
            review_requested=review is not None and child_launch.operator_task(child_launch.read()),
        ),
        harness=manifest.HarnessStamp(
            review_when=cfg.review.when,
            preset=preset.name,
            preset_source=preset.source,
            gate=gate,
        ),
        policy=_policy_stamp(cfg, isolation),
        source_session_id=source_session_id,
        forked_from_session_id=forked_from_session_id,
        forked_from_turn=forked_from_turn,
        forked_from_sha=forked_from_sha,
        forked_from_journal_size=forked_from_journal_size,
        opening_undone=opening_undone,
        worktree=worktree,
        worktree_git_dir=worktree_git_dir,
        review=review,
        worktree_set_up=worktree_set_up,
        parallel=lineage,
    )
    write_manifest(layout.manifest_path, m)


def child_gate_source() -> manifest.GateSource:
    """Return the origin of the gate a child's config carries, or "" outside a child.

    The parent resolves the gate in the origin, where the repo signals are, and writes it
    into the child's config; the child alone would read it as configured.

    Returns:
        The gate's origin, "" outside a child or when the parent passed none.
    """
    envelope = child_launch.read()
    return envelope.gate_source if envelope is not None else ""


def parallel_lineage() -> manifest.ParallelLineage | None:
    """Return the group lineage the parent handed this child, or None outside a child.

    Read at the manifest's write so the grouping survives a parent death.

    Returns:
        The lineage, or None.

    Raises:
        ConfigError: The child's envelope is missing or malformed.
    """
    envelope = child_launch.read()
    if envelope is None:
        return None
    return manifest.ParallelLineage(
        group=envelope.group, number=envelope.number, parent=envelope.parent
    )


def stamp_parked(session_dir: pathlib.Path, parked: manifest.ParkedStamp) -> None:
    """Record that the run was submitted and never started; `unpark` clears the stamp.

    Args:
        session_dir: The run.
        parked: What a resume starts the run with, and why it waits.
    """
    m = manifest.read_manifest(session_dir)
    write_manifest(
        session_dir / manifest.MANIFEST_NAME,
        m.model_copy(update={"parked": parked, "run_branch": None}),
    )


def parked_stamp(session_dir: pathlib.Path) -> manifest.ParkedStamp | None:
    """Return a parked submission, or None without a park or a readable manifest."""
    try:
        return manifest.read_manifest(session_dir).parked
    except manifest.ManifestError:
        return None


def unpark(session_dir: pathlib.Path, *, run_branch: str | None) -> None:
    """End the park at the execution's start and record the branch the start cut.

    A manifest carrying no park, or none readable, is left alone.

    Args:
        session_dir: The session directory.
        run_branch: The run's branch, None for a run without one.
    """
    try:
        m = manifest.read_manifest(session_dir)
    except manifest.ManifestError:
        return
    if m.parked is None:
        return
    write_manifest(
        session_dir / manifest.MANIFEST_NAME,
        m.model_copy(update={"parked": None, "run_branch": run_branch}),
    )


def stamp_execution(
    session_dir: pathlib.Path,
    cfg: config_model.Config,
    mode: str,
    isolation: str,
    *,
    config_sources: Mapping[str, str] | None = None,
    effort_source: str = "",
    preset: kinds.RankedPreset | None = None,
    review_requested: bool = False,
) -> None:
    """Re-stamp what an execution owns: the models driving it and the policy it runs under.

    `agent6 exec` joins the recorded policy's jail and `sessions show` reads the recorded model.
    It also settles an undone first message: a text replaced it, or the execution goes on from it.

    Args:
        session_dir: The session directory.
        cfg: The execution's config.
        mode: The session mode, which picks the driving role.
        isolation: The resolved isolation level.
        config_sources: The layer that supplied each config leaf.
        effort_source: What set the driver's effort; "" for the key of its role.
        preset: The preset the execution runs under; None keeps the recorded one.
        review_requested: Whether the execution has resolved a roster for an explicit review.
    """
    m = manifest.read_manifest(session_dir)
    harness = m.harness
    if preset is not None:
        named = {"preset": preset.name, "preset_source": preset.source}
        harness = harness.model_copy(update=named)
    write_manifest(
        session_dir / manifest.MANIFEST_NAME,
        m.model_copy(
            update={
                "models": _models_brief(
                    cfg,
                    mode,
                    config_sources or {},
                    effort_source,
                    review_requested=review_requested,
                ),
                "harness": harness,
                "policy": _policy_stamp(cfg, isolation),
                "opening_undone": False,
            }
        ),
    )


def track_execution_targets(
    session_dir: pathlib.Path, events: event_log.EventSink, *, note: Callable[[str], None]
) -> None:
    """Mirror journaled target history into the manifest, preserving older stamps."""

    def record(event: dict[str, Any]) -> None:
        if event.get("type") != "execution.target":
            return
        stamp = evidence.TARGET.validate_python(event)
        try:
            saved = manifest.read_manifest(session_dir)
            targets = {**saved.execution_targets, stamp.target_id: stamp.target}
            write_manifest(
                session_dir / manifest.MANIFEST_NAME,
                saved.model_copy(update={"execution_targets": targets}),
            )
        except (manifest.ManifestError, OSError) as exc:
            note(f"could not record this execution's target in the manifest: {exc}")

    events.subscribe(record)


def stamp_continued_from(session_dir: pathlib.Path, sha: str, branch: str) -> None:
    """Move the run's base to the commit its chain continues from after its work merged.

    The merge record's tip moves with it: the commit adds nothing to the merged work, so the
    run still reads merged, and its next merge starts from there.

    Args:
        session_dir: The session's directory.
        sha: The commit the chain continues from.
        branch: The base branch from here on.
    """
    m = manifest.read_manifest(session_dir)
    merged = m.merged.model_copy(update={"tip": sha}) if m.merged is not None else None
    write_manifest(
        session_dir / manifest.MANIFEST_NAME,
        m.model_copy(update={"base_sha": sha, "base_branch": branch, "merged": merged}),
    )


def stamp_opening(session_dir: pathlib.Path, text: str) -> None:
    """Record the text that takes the place of an undone first message as the session's task.

    The fork's conversation then holds nothing of its source's; the lineage stays.

    Args:
        session_dir: The fork's session directory.
        text: The new first message.
    """
    m = manifest.read_manifest(session_dir)
    write_manifest(
        session_dir / manifest.MANIFEST_NAME,
        m.model_copy(
            update={
                "user_task": task_text.operator_task_text(text)[:4000],
                "continued_task": "",
                "opening_undone": False,
                "forked_from_journal_size": None,
            }
        ),
    )


def stamp_fork_task(session_dir: pathlib.Path, steer: str, *, source_dir: pathlib.Path) -> None:
    """Record a fork's steer: its own task while it still carries the source's, else a continuation.

    A fork's journal opens with the steer that sent it elsewhere, so the fold names the fork by
    it; the manifest agrees. An unreadable manifest leaves the fork as it stands, and a pruned
    source makes the steer a continuation.

    Args:
        session_dir: The fork's session directory.
        steer: The steer that resumed the fork.
        source_dir: The source's session directory.
    """
    with contextlib.suppress(manifest.ManifestError, OSError):
        m = manifest.read_manifest(session_dir)
        try:
            source_task: str | None = manifest.read_manifest(source_dir).user_task
        except manifest.ManifestError:
            source_task = None
        field = (
            "user_task"
            if source_task is not None and m.user_task == source_task
            else "continued_task"
        )
        write_manifest(
            session_dir / manifest.MANIFEST_NAME,
            m.model_copy(update={field: task_text.operator_task_text(steer)[:4000]}),
        )


def stamp_continuation(session_dir: pathlib.Path, steer: str) -> None:
    """Record the steer as the run's latest continuation; the task stays as the run began.

    An empty steer clears it, as the journal's label clears its own on an unsteered resume.
    An unreadable manifest is left alone rather than failing the resume.

    Args:
        session_dir: The run's session directory.
        steer: The resume's steer, "" for an unsteered resume.
    """
    with contextlib.suppress(manifest.ManifestError, OSError):
        m = manifest.read_manifest(session_dir)
        write_manifest(
            session_dir / manifest.MANIFEST_NAME,
            m.model_copy(update={"continued_task": task_text.operator_task_text(steer)[:4000]}),
        )


def stamp_verify_gate(session_dir: pathlib.Path, gate: manifest.GateStamp) -> None:
    """Pin the gate record that viewers and the next execution read.

    Args:
        session_dir: The session directory.
        gate: The pinned command, source and execution availability.
    """
    m = manifest.read_manifest(session_dir)
    harness = m.harness.model_copy(update={"gate": gate})
    write_manifest(session_dir / manifest.MANIFEST_NAME, m.model_copy(update={"harness": harness}))


def pin_gate(
    session_dir: pathlib.Path,
    gate: manifest.GateStamp,
    *,
    events: event_log.EventSink,
    reporter: app_reporter.Reporter,
) -> None:
    """Pin the execution's gate, and re-pin it when the loop adopts or drops one.

    A failed stamp is reported because viewers and the next execution read it.

    Args:
        session_dir: The run.
        gate: The pinned command, source and execution availability.
        events: The run's event sink, watched for gate changes.
        reporter: Where a failed stamp is reported.
    """

    def _stamp(record: manifest.GateStamp) -> None:
        try:
            stamp_verify_gate(session_dir, record)
        except (manifest.ManifestError, OSError) as exc:
            reporter.note(f"could not record this run's verify gate: {exc}")

    _stamp(gate)

    def _repin(event: dict[str, Any]) -> None:
        """Re-pin only on a mid-run `verify.resolved` event."""
        if event.get("type") == "verify.resolved" and event.get("turn") is not None:
            command = tuple(event.get("command", ()))
            _stamp(manifest.GateStamp(command=command, source="adopted" if command else ""))

    # EventSink swallows a listener's exceptions; _stamp reports for itself.
    events.subscribe(_repin)
