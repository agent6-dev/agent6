# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `agent6 fork` lifecycle, and the `/undo` rewind built on the same clone.

A fork copies a source session's state as of a checkpoint into a fresh session
with a new id, recording the lineage; the source is never mutated. A run fork is
the repo at the checkpoint's committed HEAD in its own worktree (`git.worktree.kind`,
under `[git.worktree].base_dir`, recorded in the manifest, removed by `sessions prune`
once merged) plus the conversation up to that turn; an uncommitted edit at the forked
turn is absent from the tree. The DAG is rebuilt at the checkpoint's
`graph_version` by `graph.replay`, not copied. A plan or ask fork reads the
operator's checkout. `/undo` (`app/undo.py`) adds no worktree: the fork keeps the
undone session's checkout, with the run's paths put back to the checkpoint's tree.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import shutil
from collections.abc import Callable

from agent6 import errors, json_shape, kinds, paths, portable
from agent6.app import fork_worktrees, resume_record, stamps, worktree_setup, worktrees
from agent6.app import reporter as app_reporter
from agent6.app.session import setup as session_setup
from agent6.config import layer, validation
from agent6.config import model as config_model
from agent6.graph import replay, storage
from agent6.harness import loop_conversation, loop_snapshot
from agent6.harness.parallel import repo as child_repo
from agent6.sandbox import detect
from agent6.sessions import attachments, event_log, id, journal_gates, layout, outputs, retention
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs.git import policy as git_policy
from agent6.vcs.git import ref_read, status_read, worktree_ops
from agent6.viewmodel import listing, tail, transcript_text
from agent6.viewmodel.session import log as session_log

# The DAG artifacts copied verbatim when there is no version to rebuild at.
_DAG_ARTIFACTS: tuple[str, ...] = ("graph", "graph.jsonl", "cursor.json")


def resolve_source(
    state_dir: pathlib.Path, query: str, *, reporter: app_reporter.Reporter
) -> layout.SessionLayout | None:
    """Resolve the session to fork, across every resumable bucket.

    Args:
        state_dir: The repo's state directory.
        query: A session id or prefix; empty for the most recent session.
        reporter: Receives the error or the "most recent" note.

    Returns:
        The session's layout, or None after reporting why.
    """
    if not query:
        # The bucket set bare `resume` uses, so the two agree on "most recent".
        latest = listing.newest_session_dir(resume_record.resumable_bucket_dirs(state_dir))
        if latest is None:
            reporter.err('nothing to fork yet. Start a session with `agent6 run "<task>"`.')
            return None
        query = latest.name
        reporter.note(f"forking most recent session: {query}")
    try:
        return id.resolve_session(state_dir, query)
    except id.SessionIdError as exc:
        reporter.error((exc.no_match and id.live_elsewhere(query)) or str(exc))
        return None


def _copy_dag(src: layout.SessionLayout, dst: layout.SessionLayout, *, graph_version: int) -> None:
    """Write the destination's DAG as the source's stood at a graph version.

    The read holds the source curator's per-mutation lock, so a live source cannot
    tear it; a crashed source's lock releases with its process.

    Args:
        src: The source session.
        dst: The fork.
        graph_version: The version to rebuild at; 0 or less copies the DAG verbatim.
    """
    with storage.flock(src.lock_path):
        if graph_version <= 0:
            for name in _DAG_ARTIFACTS:
                src_path = src.session_dir / name
                if not src_path.exists():
                    continue
                dst_path = dst.session_dir / name
                if src_path.is_dir():
                    shutil.copytree(src_path, dst_path, dirs_exist_ok=True, symlinks=True)
                else:
                    shutil.copy2(src_path, dst_path)
            return
        nodes = storage.load_graph(src)
        journal = _read_journal(src)
        replayed = replay.graph_at_version(
            nodes, journal, graph_version, current_cursor=storage.read_cursor(src)
        )
    dst.ensure()
    for node in replayed.nodes.values():
        storage.write_node(dst, replayed.nodes, node)
    storage.write_cursor(dst, replayed.cursor)
    # The journal prefix, so the fork's curator numbers on from the version it holds.
    kept = replay.journal_prefix(journal, graph_version)
    portable.atomic_write(
        dst.journal_path, "".join(json.dumps(e, sort_keys=True) + "\n" for e in kept)
    )


def _read_journal(src: layout.SessionLayout) -> list[dict[str, object]]:
    """Read the source's graph journal, skipping torn and non-object lines.

    Args:
        src: The source session.

    Returns:
        The journal entries in order; empty when the file is unreadable.
    """
    out: list[dict[str, object]] = []
    try:
        text = src.journal_path.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            entry: object = json.loads(line)
        except ValueError:
            continue
        if json_shape.is_object(entry):
            out.append(entry)
    return out


def _select_checkpoint_path(
    src: layout.SessionLayout,
    at_turn: int | None,
    *,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> pathlib.Path | None:
    """Resolve which snapshot of the source to fork from.

    Args:
        src: The source session.
        at_turn: A checkpoint turn from the per-turn store; None takes the rolling
            `loop_state.json`, the newest state.
        reporter: Receives the error.

    Returns:
        The snapshot path, or None after reporting why.
    """
    turns = storage.list_checkpoint_turns(src)
    if at_turn is None:
        rolling = src.session_dir / "loop_state.json"
        if rolling.is_file():
            return rolling
        if turns:
            return src.checkpoint_path(turns[-1])
        reporter.error(
            f"{src.session_id} has no checkpoints and no loop_state.json; nothing to fork."
        )
        return None
    if at_turn in turns:
        return src.checkpoint_path(at_turn)
    avail = ", ".join(str(t) for t in turns) or "none"
    pruned = retention.read_pruned(src.session_dir)
    reporter.error(
        pruned.notice(src.session_id)
        if pruned is not None
        else f"no checkpoint at turn {at_turn} for {src.session_id}. Available turns: {avail}"
    )
    return None


def _newest_state_end(
    src: layout.SessionLayout, saved_at: int | None, mode: kinds.ResumableMode
) -> int | None:
    """Return how much of the source's journal its newest state stands for.

    The turn that ends an execution is saved before its end line, so the end after the save
    counts too, unless the session's own model was called in between: no state holds that call.

    Args:
        src: The source session.
        saved_at: The journal's size at the save; None when unknown.
        mode: The source's mode.

    Returns:
        The size in bytes, None when unknown.
    """
    if saved_at is None:
        return None
    end = saved_at

    def heard(position: int) -> None:
        nonlocal end
        end = position

    for row in tail.tail_events(src.logs_path, follow=False, start_at=saved_at, on_position=heard):
        if row.get("type") == "session.stop":
            return end
        if row.get("type") == "model.call" and not kinds.is_side_actor(
            str(row.get("actor", "")), mode=mode
        ):
            break
    return saved_at


class ForkRefusedError(Exception):
    """The fork was refused before anything was created; the reason is reported.

    Attributes:
        rc: The exit code.
    """

    def __init__(self, rc: int) -> None:
        super().__init__(rc)
        self.rc = rc


@dataclasses.dataclass(frozen=True, slots=True)
class ForkPlan:
    """Everything a fork writes, resolved first so a refusal creates nothing.

    Attributes:
        src: The source session.
        dst: The fork's layout.
        metric: The setting at that checkpoint, including an explicit retirement.
        checkpoint: The materialized snapshot the fork seeds from.
        graph_version: The DAG version to rebuild at.
        forked_from_turn: The turn the fork continues from.
        from_seed: The snapshot is the seed a forked source started from, which holds that
            turn before anything the source did.
        forked_from_sha: The committed HEAD at that turn.
        forked_from_journal_size: How much of the source's journal the fork's conversation holds,
            in bytes; None when unknown.
        opening_undone: An `/undo` took back the first message, which the snapshot still holds.
        base_sha: The source's base commit, carried forward.
        base_branch: The source's base branch, carried forward.
        user_task: The source's task, carried forward.
        mode: The source's mode, (record or sm).
        preset: The source's preset, at the rank it has there.
        cfg: The child's config.
        effort_source: What set the effort of its driver; "" for the key of its role.
        changed_driver: The note of a `--model` that is not the source's; "" for none.
        gate: The source's inferred or adopted gate, which no config can give again; one with no
            command where the source ran a configured gate or none.
        worktree_git_dir: The source's recorded git grant for a fork that keeps its checkout.
        review: What the source review compares, None for any other source.
    """

    src: layout.SessionLayout
    dst: layout.SessionLayout
    checkpoint: loop_snapshot.SessionSnapshot
    metric: journal_gates.MetricSet | None
    graph_version: int
    forked_from_turn: int
    from_seed: bool
    forked_from_sha: str
    forked_from_journal_size: int | None
    opening_undone: bool
    base_sha: str
    base_branch: str
    user_task: str
    mode: kinds.ResumableMode
    preset: kinds.RankedPreset
    cfg: config_model.Config
    effort_source: str
    changed_driver: str
    config_sources: dict[str, str]
    gate: sessions_manifest.GateStamp
    worktree_git_dir: pathlib.Path | None
    review: sessions_manifest.ReviewStamp | None


def plan_fork(
    config_paths: tuple[pathlib.Path, ...],
    source_session_id: str,
    *,
    at_turn: int | None = None,
    new_session_id: str = "",
    cwd: pathlib.Path,
    sandbox_overrides: session_setup.SandboxOverrides | None = None,
    refuse_continuation: Callable[[config_model.Config, str, str], str | None] | None = None,
    model: str = "",
    effort: kinds.EffortSetting | None = None,
    record: sessions_manifest.SessionManifest | None = None,
    opening_undone: bool = False,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> ForkPlan:
    """Resolve a fork of a source session at a checkpoint.

    The child's config is built as its continuation builds it, so the manifest
    stamps the policy the fork runs under.

    Args:
        config_paths: The `--config` files in command-line order; none means discovery alone.
        source_session_id: The source session's id; empty for the most recent.
        at_turn: The checkpoint turn; None takes the newest state.
        new_session_id: An explicit id for the fork; empty allocates one.
        cwd: The repository.
        sandbox_overrides: This invocation's sandbox flags.
        refuse_continuation: Given the child's config, its mode and `sandbox.run_commands`
            before the mode's clamp, returns why the continuation would refuse, or None; a
            reason refuses before anything is created, so the id stays free.
        model: The `--model` selector; "" keeps the source's role, model and effort.
        effort: The `--effort` value; None keeps the source's, or the picked role's.
        record: The manifest of the session an `/undo` was typed in, whose role, model, effort
            and preset the fork keeps and whose id a refusal names; None for the source's.
        opening_undone: Whether that `/undo` took back the session's first message.
        reporter: Receives each refusal's reason.

    Returns:
        The resolved plan.

    Raises:
        ForkRefusedError: The fork was refused; the reason is reported.
    """
    state = paths.state_dir(cwd)
    src = resolve_source(state, source_session_id, reporter=reporter)
    if src is None:
        raise ForkRefusedError(2)

    try:
        checkpoint_path = _select_checkpoint_path(src, at_turn, reporter=reporter)
        if checkpoint_path is None:
            raise ForkRefusedError(2)
        checkpoint = loop_snapshot.load_session_snapshot(checkpoint_path)
        metric = session_log.read_metric(src.logs_path, revision=checkpoint.metric_revision)
    except (OSError, ValueError) as exc:
        reporter.error(f"failed to load checkpoint for {src.session_id}: {exc}")
        raise ForkRefusedError(1) from exc

    # A damaged manifest fails loud: the mode must never fall open to "run".
    try:
        sm = sessions_manifest.read_manifest(src.session_dir)
        src_mode = sm.session_mode()
    except sessions_manifest.ManifestError as exc:
        reporter.error(f"cannot read source session manifest {src.manifest_path}: {exc}")
        raise ForkRefusedError(2) from exc
    refusal = sessions_manifest.model_git_refusal(sm, "fork")
    if refusal is not None:
        reporter.refuse(refusal)
        raise ForkRefusedError(2)

    forked_from_sha = checkpoint.head_sha
    if not forked_from_sha:
        reporter.error(
            "the chosen checkpoint records no head_sha, so the fork branch cannot be cut."
        )
        raise ForkRefusedError(1)

    try:
        # An `/undo` forks at a checkpoint that can lie in the source of the session it was
        # typed in, whose choices `record` holds.
        # The child's stamp derives from the config a resume of that session would load.
        effective = layer.load_effective(
            cwd, config_paths, preset=(record or sm).harness.ranked_preset
        )
        own = kinds.session_kind(src_mode).role
        driver = session_setup.session_driver(
            effective.config, own, model or (record or sm).recorded_driver, effort
        )
        driven = effective.config.with_session_driver(own, driver)
        cfg = session_setup.session_config(driven, src_mode, sandbox_overrides)
    except validation.RecordedChoiceError as exc:
        reporter.refuse(f"cannot fork {(record or sm).session_id or src.session_id}: {exc.fork}")
        raise ForkRefusedError(2) from exc
    except validation.ConfigError as exc:
        reporter.error(str(exc))
        raise ForkRefusedError(2) from exc
    if refuse_continuation is not None:
        refusal = refuse_continuation(cfg, src_mode, driven.sandbox.run_commands)
        if refusal is not None:
            reporter.refuse(refusal)
            raise ForkRefusedError(2)

    # The fork's git runs under the config it loaded, the preset it replays included.
    with git_policy.use(session_setup.git_ops_policy(cfg)):
        if new_session_id:
            _refuse_explicit_id(state, new_session_id, reporter=reporter)
        # If the source resumed after a merge, its base may be newer than the fork turn.
        # Check ancestry: a second merge updates the stamp before a resume moves the base.
        moved = sm.merged is not None and not ref_read.is_ancestor(
            cwd, sm.base_sha, forked_from_sha
        )
    return ForkPlan(
        src=src,
        # A fork keeps its source's mode, so its dir belongs in that mode's bucket.
        dst=layout.SessionLayout(
            state_dir=state,
            session_id=new_session_id
            or id.unused_session_id(state, kinds.session_bucket(src_mode)),
            subdir=kinds.session_bucket(src_mode),
        ),
        checkpoint=checkpoint,
        metric=metric,
        graph_version=checkpoint.graph_version,
        forked_from_turn=checkpoint.next_turn,
        # A fork's checkpoint 0 is its seed: it holds the source's turn, not turn 0.
        from_seed=at_turn == 0 and checkpoint.next_turn != 0,
        forked_from_sha=forked_from_sha,
        forked_from_journal_size=checkpoint.journal_size
        if at_turn is not None
        else _newest_state_end(src, checkpoint.journal_size, src_mode),
        opening_undone=opening_undone,
        base_sha=forked_from_sha if moved else sm.base_sha,
        base_branch=sm.base_branch,
        user_task=sm.user_task,
        mode=src_mode,
        preset=effective.preset,
        cfg=cfg,
        effort_source=driver.effort_source,
        changed_driver=resume_record.changed_driver(cfg, record or sm),
        config_sources=effective.sources,
        gate=sm.harness.gate
        if sm.harness.gate.command == sm.harness.gate.replay_command
        else sessions_manifest.GateStamp(availability="pending"),
        worktree_git_dir=sm.worktree_git_dir,
        review=sm.review,
    )


def _refuse_explicit_id(
    state: pathlib.Path, session_id: str, *, reporter: app_reporter.Reporter
) -> None:
    """Refuse an explicit fork id that git rejects as a branch name or any bucket holds.

    Args:
        state: The repo's state directory.
        session_id: The `--session-id` the fork was given.
        reporter: Receives the refusal's reason.

    Raises:
        ForkRefusedError: The id was refused; the reason is reported.
    """
    try:
        id.validate_explicit_session_id(session_id)
    except id.SessionIdError as exc:
        reporter.error(str(exc))
        raise ForkRefusedError(2) from exc
    # Ids are unique across buckets, so any bucket holding it refuses.
    if (held := id.session_id_bucket(state, session_id)) is not None:
        reporter.refuse(
            f"--session-id {session_id!r} already names a session under {held}/;"
            " ids are unique across every bucket. Pick another id."
        )
        raise ForkRefusedError(2)


def create_fork(
    config_paths: tuple[pathlib.Path, ...],
    source_session_id: str,
    *,
    at_turn: int | None = None,
    new_session_id: str = "",
    cwd: pathlib.Path,
    sandbox_overrides: session_setup.SandboxOverrides | None = None,
    refuse_continuation: Callable[[config_model.Config, str, str], str | None] | None = None,
    model: str = "",
    effort: kinds.EffortSetting | None = None,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> tuple[str, int]:
    """Create a new session cloned from a source at a checkpoint, without starting it.

    Writes the cloned checkpoint and DAG, the manifest, the refs cut at the
    checkpoint's committed HEAD, the lineage record and, for a run fork with
    `worktree` set, its own worktree (`git.worktree.kind`) detached at that sha. A plan or
    ask fork gets no worktree either way.

    Args:
        config_paths: The `--config` files in command-line order; none means discovery alone.
        source_session_id: The source session's id; empty for the most recent.
        at_turn: The checkpoint turn; None takes the newest state.
        new_session_id: An explicit id for the fork; empty allocates one.
        cwd: The repository.
        sandbox_overrides: This invocation's sandbox flags.
        refuse_continuation: Why the continuation would refuse, see `plan_fork`.
        model: The `--model` selector; "" keeps the source's role, model and effort.
        effort: The `--effort` value; None keeps the source's, or the picked role's.
        reporter: Receives the refusal or the "forked" note.

    Returns:
        `(child_id, 0)` on success, else `("", rc)` after reporting the reason.
    """
    try:
        plan = plan_fork(
            config_paths,
            source_session_id,
            at_turn=at_turn,
            new_session_id=new_session_id,
            cwd=cwd,
            sandbox_overrides=sandbox_overrides,
            refuse_continuation=refuse_continuation,
            model=model,
            effort=effort,
            reporter=reporter,
        )
    except ForkRefusedError as refused:
        return "", refused.rc
    return create_planned(plan, cwd=cwd, reporter=reporter)


def create_planned(
    plan: ForkPlan,
    *,
    cwd: pathlib.Path,
    worktree: bool = True,
    checkout: fork_worktrees.Checkout | None = None,
    checkout_untracked: frozenset[str] | None = None,
    reporter: app_reporter.Reporter,
) -> tuple[str, int]:
    """Create a planned fork under the config it loaded, the preset it replays included.

    Args:
        plan: The resolved fork.
        cwd: The repository.
        worktree: Whether a run fork gets its own worktree.
        checkout: With `worktree` off, the checkout the child works in; None for the
            operator's.
        checkout_untracked: The operator's untracked files in that checkout, which
            the source's set need not describe.
        reporter: Receives the refusal, or the "forked" note and the one of a changed driver.

    Returns:
        `(child_id, 0)` on success, else `("", rc)` after reporting the reason.
    """
    with git_policy.use(session_setup.git_ops_policy(plan.cfg)):
        child, rc = _create_planned(
            plan,
            cwd=cwd,
            worktree=worktree,
            checkout=checkout,
            checkout_untracked=checkout_untracked,
            reporter=reporter,
        )
    if rc == 0 and plan.changed_driver:
        reporter.note(plan.changed_driver)
    return child, rc


def _create_planned(
    plan: ForkPlan,
    *,
    cwd: pathlib.Path,
    worktree: bool,
    checkout: fork_worktrees.Checkout | None,
    checkout_untracked: frozenset[str] | None,
    reporter: app_reporter.Reporter,
) -> tuple[str, int]:
    """Create a planned fork: its worktree when it gets one, then its records.

    Args:
        plan: The resolved fork.
        cwd: The repository.
        worktree: Whether a run fork gets its own worktree.
        checkout: With `worktree` off, the checkout the child works in; None for the
            operator's.
        checkout_untracked: The operator's untracked files in that checkout.
        reporter: Receives the refusal or the "forked" note.

    Returns:
        `(child_id, 0)` on success, else `("", rc)` after reporting the reason.
    """
    added = worktree and plan.mode == "run"
    if added and plan.cfg.git.control == "model" and plan.cfg.git.worktree.kind == "linked":
        reporter.refuse(
            'a fork runs in a linked worktree (git.worktree.kind = "linked") whose .git is'
            ' read-only in the jail; under [git].control = "model" the model could not commit'
            ' there. Set git.worktree.kind = "clone" or [git].control = "agent6" for the fork,'
            " or take the run back with /undo in its checkout."
        )
        return "", 2
    if added and (
        gate_refusal := worktree_setup.gate_refusal(
            plan.cfg,
            cwd,
            # Config outranks the source's pin on the fork's first execution.
            plan.gate.command if plan.cfg.harness.verify.auto else plan.cfg.harness.verify.argv,
            worktree="a fork's new worktree",
            at=plan.forked_from_sha or None,
        )
    ):
        reporter.refuse(gate_refusal)
        return "", 2
    if added:
        review = plan.review
        # The fork's worktree or clone is made before any session holds its lifecycle.
        restore_git_errors = git_policy.report_errors(
            lambda command, found: reporter.warn(transcript_text.git_errors_words(command, found))
        )
        try:
            path = worktrees.place(plan.cfg, cwd, plan.dst.session_id)
            checkout = fork_worktrees.add_session_worktree(
                cwd,
                path,
                plan.forked_from_sha,
                plan.cfg.git.worktree.kind,
                refs=review.refs if review is not None else (),
                base=(review.base_commit or review.base_tree) if review is not None else None,
                copy_objects=child_repo.copies_objects(plan.cfg),
            )
        except (errors.OperatorError, errors.GitError, OSError) as exc:
            if isinstance(exc, errors.OperatorError):
                reporter.refuse(str(exc))
            else:
                reporter.error(f"could not add the fork's worktree: {exc}")
            return "", 2 if isinstance(exc, errors.OperatorError) else 1
        finally:
            restore_git_errors()
    rc = _materialize_fork(
        plan,
        cwd=cwd,
        checkout=checkout,
        fresh_checkout=added,
        checkout_untracked=checkout_untracked,
        reporter=reporter,
    )
    if rc != 0:
        if added and checkout is not None:
            fork_worktrees.remove_fork_worktree(cwd, checkout.worktree, (plan.forked_from_sha,))
        return "", rc
    return plan.dst.session_id, 0


def _materialize_fork(
    plan: ForkPlan,
    *,
    cwd: pathlib.Path,
    checkout: fork_worktrees.Checkout | None,
    fresh_checkout: bool,
    checkout_untracked: frozenset[str] | None = None,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> int:
    """Write the fork's state on disk; the source is never touched.

    Args:
        plan: The resolved fork.
        cwd: The repository.
        checkout: The worktree the fork works in and its git dir; None for the
            operator's checkout.
        fresh_checkout: Whether the checkout is a fresh worktree of the forked sha.
        checkout_untracked: The operator's untracked files in an existing checkout.
        reporter: Receives the error or the "forked" note.

    Returns:
        0 on success, else the exit code after reporting the reason.
    """
    src, dst = plan.src, plan.dst
    if dst.session_dir.exists():
        reporter.error(f"target session dir already exists: {dst.session_dir}")
        return 2
    dst.ensure()
    # The operator's images the checkpoint names: a fork reloads them from its own directory.
    attachments.copy(
        src.session_dir,
        dst.session_dir,
        loop_conversation.referenced_images(plan.checkpoint.messages),
    )
    outputs.copy(
        src.session_dir,
        dst.session_dir,
        loop_conversation.referenced_outputs(plan.checkpoint.messages),
    )

    if plan.metric is not None:
        event_log.EventSink(dst.logs_path).emit(plan.metric)

    # The resume pointer and origin checkpoint, then the DAG as of the checkpoint.
    # Nothing of the fork's own journal precedes them, so a fork of the seed holds none of it.
    state = plan.checkpoint.model_copy(update={"journal_size": 0})
    portable.atomic_write(dst.session_dir / "loop_state.json", state.model_dump_json())
    loop_snapshot.write_checkpoint(dst.checkpoint_path(0), state)
    _copy_dag(src, dst, graph_version=plan.graph_version)
    # The files the fork's commits leave out: observed in a fresh worktree, given for an
    # existing checkout (where the run's own work still reads untracked), else the source's.
    if fresh_checkout and checkout is not None:
        excluded = status_read.untracked_paths(checkout.worktree)
    elif checkout_untracked is not None:
        excluded = checkout_untracked
    else:
        excluded = layout.read_untracked_at_start(src.session_dir)
    layout.write_untracked_at_start(dst.session_dir, excluded)

    run_branch = (
        ref_read.run_branch_for(dst.session_id)
        if plan.mode == "run" and plan.cfg.git.branch_per_run
        else None
    )
    stamps.write_session_manifest(
        dst,
        session_id=dst.session_id,
        user_task=plan.user_task,
        base_sha=plan.base_sha,
        base_branch=plan.base_branch,
        run_branch=run_branch,
        cfg=plan.cfg,
        config_sources=plan.config_sources,
        effort_source=plan.effort_source,
        mode=plan.mode,
        preset=plan.preset,
        forked_from_session_id=src.session_id,
        forked_from_turn=plan.forked_from_turn,
        forked_from_sha=plan.forked_from_sha,
        forked_from_journal_size=plan.forked_from_journal_size,
        opening_undone=plan.opening_undone,
        gate=plan.gate,
        isolation=detect.resolve_isolation(plan.cfg.sandbox.isolation, detect.probed_environment()),
        worktree=checkout.worktree if checkout is not None else None,
        worktree_git_dir=checkout.git_dir if checkout is not None else plan.worktree_git_dir,
        worktree_set_up=checkout.set_up if checkout is not None else False,
        review=plan.review,
    )

    # Additive ref writes only, never a checkout; plan and ask sessions own no refs.
    try:
        # The branch can refuse (it may exist at another sha), so it goes first.
        if run_branch is not None:
            worktree_ops.create_branch_at(cwd, run_branch, plan.forked_from_sha)
        if plan.mode == "run":
            worktree_ops.set_ref(cwd, ref_read.chain_ref_for(dst.session_id), plan.forked_from_sha)
    except errors.GitError as exc:
        reporter.error(f"could not cut fork refs at {plan.forked_from_sha[:12]}: {exc}")
        # A fork exists only with its refs; a chain ref under this id predates the fork.
        shutil.rmtree(dst.session_dir, ignore_errors=True)
        return 1

    storage.append_jsonl(
        src.state_dir / "lineage.jsonl",
        {
            "child": dst.session_id,
            "parent": src.session_id,
            "turn": plan.forked_from_turn,
            "sha": plan.forked_from_sha,
            "ts": datetime.datetime.now(tz=datetime.UTC).isoformat(timespec="microseconds"),
        },
    )
    at = (
        f"(branch {run_branch} "
        if run_branch
        else f"({ref_read.chain_ref_for(dst.session_id)} "
        if plan.mode == "run"
        else "("
    )
    where = f" in {checkout.worktree}" if checkout is not None else ""
    seed = f" (the seed {src.session_id} started from)" if plan.from_seed else ""
    reporter.note(
        f"forked {src.session_id}@turn {plan.forked_from_turn}{seed} -> {dst.session_id} "
        f"{at}at {plan.forked_from_sha[:12]}){where}"
    )
    return 0
