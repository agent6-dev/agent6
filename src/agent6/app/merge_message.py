# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build squash messages from the base-to-tip diff and the run's execution summaries."""

from __future__ import annotations

import pathlib
from collections.abc import Callable

from agent6 import budget as agent6_budget
from agent6 import errors, task_text
from agent6.app import role_providers
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.config import secret_store, validation
from agent6.harness import advice
from agent6.harness.prompt import repo_context
from agent6.providers import provider_calls, provider_types
from agent6.sessions import event_log
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs import commit_message
from agent6.vcs.git import ref_read, tree_read
from agent6.viewmodel import events as viewmodel_events
from agent6.viewmodel import tail
from agent6.viewmodel.session import state as session_state


def squash_message(
    cwd: pathlib.Path,
    cfg: config_model.Config,
    manifest: sessions_manifest.SessionManifest,
    *,
    base_sha: str,
    run_branch: str,
    finish_summaries: tuple[str, ...],
    transcript_dir: pathlib.Path,
    budget: agent6_budget.BudgetTracker | None,
    events: event_log.EventSink | None,
    warn: Callable[[str], None],
) -> str | None:
    """Return the squash message per `[git.commit].squash_message`; None lets git combine."""
    style = cfg.git.commit.squash_message
    rows = tree_read.list_run_commits(cwd, base_sha, run_branch)
    if style == "combine":
        # Git's own SQUASH_MSG shape; the plumbing merge never runs `merge --squash`.
        parts = ["Squashed commit of the following:\n"]
        parts += [
            f"commit {r.sha}\n\n    {r.message.rstrip().replace(chr(10), chr(10) + '    ')}"
            for r in rows
        ]
        return "\n".join(parts) if rows else None
    task = manifest.user_task or "agent6 run"
    summary = finish_summaries[-1] if finish_summaries else ""
    continued = manifest.continued_task
    if style == "conventional":
        # The prefix goes on the uncut clause, so the subject is cut once.
        whole = commit_message.condense_commit_message(
            rows, subject=task, summary=summary, continued=(continued,), fit=False
        ).splitlines()
        subject = commit_message.conventional_commit_subject(
            tree_read.range_name_status(cwd, base_sha, run_branch), summary=whole[0]
        )
        return "\n".join([subject, *whole[1:]])
    if style == "model":
        msg = model_squash_message(
            cwd,
            cfg,
            rows,
            base_sha=base_sha,
            run_branch=run_branch,
            task=task,
            continued=continued,
            finish_summaries=finish_summaries,
            transcript_dir=transcript_dir,
            budget=budget,
            events=events,
            warn=warn,
        )
        if msg:
            return msg
    stamp = manifest.merged
    steers = (continued,)
    if stamp is not None and stamp.tip and ref_read.is_ancestor(cwd, stamp.tip, base_sha):
        summaries, steers = _closing_statements(
            transcript_dir.parent, {manifest.session_id}, {row.sha for row in rows}
        )
        summary = summaries[-1] if summaries else ""
        task = steers[0] if steers else continued.strip() or task
        steers = steers[1:]
    return commit_message.condense_commit_message(
        rows, subject=task, summary=summary, continued=steers
    )


# The most of a base-to-tip diff that the model reads, in bytes.
DIFF_BYTES = 65536


def diff_excerpt(cwd: pathlib.Path, base_sha: str, run_branch: str) -> str:
    """Return the base-to-tip diff, cut to whole lines within `DIFF_BYTES`.

    Args:
        cwd: The repository.
        base_sha: The commit the run started from.
        run_branch: The run's branch or chain ref.

    Returns:
        The diff; a cut one ends in a line that counts the lines kept.

    Raises:
        GitError: git could not read the range.
    """
    diff = tree_read.diff_range(cwd, base_sha, run_branch, max_bytes=DIFF_BYTES)
    diff_bytes = diff.encode("utf-8")
    if len(diff_bytes) <= DIFF_BYTES:
        return diff
    # Keep whole lines, including when one line alone exceeds the byte budget.
    kept = diff_bytes[:DIFF_BYTES].rpartition(b"\n")[0].decode("utf-8")
    return f"{kept}\n[diff truncated after {len(kept.splitlines())} lines]"


def model_squash_message(
    cwd: pathlib.Path,
    cfg: config_model.Config,
    rows: tuple[commit_message.CommitRow, ...],
    *,
    base_sha: str,
    run_branch: str,
    task: str,
    continued: str = "",
    finish_summaries: tuple[str, ...] = (),
    transcript_dir: pathlib.Path | None,
    budget: agent6_budget.BudgetTracker | None,
    events: event_log.EventSink | None,
    warn: Callable[[str], None] = lambda _m: None,
) -> str | None:
    """Write the squash message from the base-to-tip diff and the run's context.

    Args:
        cwd: The repository.
        cfg: The resolved config.
        rows: The run's commits.
        base_sha: The commit the run started from.
        run_branch: The run's branch or chain ref.
        task: The run's task.
        continued: The latest resume steer, "" when the run was never steered.
        finish_summaries: The worker's closing statements, subordinate to the diff.
        transcript_dir: Where the call is transcribed; None skips the call.
        budget: The run's tracker when auto_merge runs inside a run, so the call spends the
            run's remainder; None takes a fresh per-invocation cap.
        events: The run's event sink; with it the call's spend reaches the log.
        warn: Where a failure is reported.

    Returns:
        The message, or None on any failure (the caller degrades to the agent6 style).
    """
    if transcript_dir is None:
        return None
    try:
        tracker = budget if budget is not None else session_setup.budget_tracker(cfg)
        provider = role_providers.build_role_provider(
            cfg,
            "worker",
            actor="worker:squash",
            transcript_sink=provider_types.TranscriptSink(
                transcript_dir, objects_dir=transcript_dir.parent / "objects"
            ),
            budget=tracker,
            events=events,
        )
        if events is not None:
            rm = cfg.models.resolve("worker")
            provider = role_providers.InstrumentedProvider(
                inner=provider,
                actor="worker:squash",
                model=rm.model if rm is not None else "",
                provider_name=rm.provider if rm is not None else "",
                events=events,
                budget=tracker,
            )
        subjects = "\n".join(f"- {r.subject}" for r in rows[:100])
        files = "\n".join(
            f"{s}\t{p}" for s, p in tree_read.range_name_status(cwd, base_sha, run_branch)[:200]
        )
        diff = diff_excerpt(cwd, base_sha, run_branch)
        conventions = repo_context.agents_md_text(cwd, cfg.sandbox.hide_paths)
        system = (
            "Write a git commit message describing the entire base-to-tip diff being merged,"
            " not just the latest execution or review feedback. The diff is authoritative;"
            " the task, its continuation, finish summaries and commit subjects are context only."
            " Use only"
            " the facts given. Write one imperative subject line under 72 characters, a blank"
            " line, then a short body. Output the message text only."
        )
        if conventions:
            system += (
                "\nFollow the repository's commit-message conventions stated in AGENTS.md."
                f"\n\nAGENTS.md (project conventions):\n{conventions}"
            )
        summaries = "\n\n".join(finish_summaries)
        msg = provider_calls.call_for_text(
            provider,
            system=system,
            user=(
                f"Task: {task}\n"
                + (f"Continued: {continued}\n" if continued else "")
                + f"Finish summaries (execution order):\n{summaries}\n"
                f"Commit subjects:\n{subjects}\nChanged files (status\tpath):\n{files}\n"
                f"Base-to-tip diff ({base_sha}..{run_branch}):\n{diff}"
            ),
            max_tokens=500,
        )
    except (
        agent6_budget.BudgetExceededError,
        validation.ConfigError,
        errors.GitError,
        OSError,
        provider_types.ProviderError,
        secret_store.SecretsError,
    ) as exc:
        # auto_merge runs the draft in a finished run's teardown, which must not crash on it.
        warn(f"model squash message failed ({exc}); using the agent6 style")
        return None
    if not msg:
        warn("model squash message failed (the model returned nothing); using the agent6 style")
    return msg or None


def finish_summaries(layout: sessions_layout.SessionLayout) -> tuple[str, ...]:
    """Return the worker's closing statements, in journal order.

    An execution that ended on `finish_session` gives its finish summary, one that ended on
    `silent_finish` its closing answer. A child merged into the run's chain gives its own
    statements where the run took it. A harness end, such as a metric plateau, states no work.

    Args:
        layout: The run's directory layout.

    Returns:
        The statements, the latest last.
    """
    summaries, _ = _closing_statements(layout.session_dir, {layout.session_id})
    return summaries


def _closing_statements(
    session_dir: pathlib.Path, taken: set[str], commits: set[str] | None = None
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return closing statements and, for a range, resume steers from its first execution on."""
    state = session_state.initial_state()
    summaries: list[str] = []
    steers: list[str] = []
    steer = ""
    started = commits is None
    for event in tail.tail_events(session_dir / sessions_layout.LOGS_NAME, follow=False):
        state = session_state.apply_event(state, event)
        kind: object = event.get("type")
        children = viewmodel_events.merged_children(event)
        if commits is not None and kind == "session.resume":
            steer = task_text.operator_task_text(str(event.get("steer") or ""))[:4000]
        # The merge stamp has only whole seconds. Locate the first new work by commit.
        if commits is not None and not started:
            checkpoint = kind == "checkpoint.committed" and str(event.get("sha")) in commits
            if not checkpoint and commits.isdisjoint(children.values()):
                continue
            started = True
        if steer:
            steers.append(steer)
            steer = ""
        for sid in children:
            if sid not in taken and sessions_layout.is_safe_session_id(sid):
                taken.add(sid)
                child, _ = _closing_statements(session_dir.with_name(sid), taken)
                summaries.extend(child)
        if kind == "session.stop" and state.stop_reason == "finish_session":
            summaries.append(state.finish_summary)
        elif kind == "session.stop" and state.stop_reason == "silent_finish":
            answer = str(event.get("summary") or "")
            summaries.append(answer.removesuffix(advice.open_tasks_note(answer)).strip())
    return tuple(text for text in summaries if text), tuple(steers)
