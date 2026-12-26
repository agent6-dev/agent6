# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 resume`: adapt argv and hand the lifecycle to `agent6.app.resume.resume_task`.

The presentation seam is the one `agent6 run` injects (`ui.cli.run.session_frontend`).
"""

from __future__ import annotations

import dataclasses
import pathlib
import time
import uuid
from collections.abc import Callable

from agent6 import budget, errors, kinds
from agent6.app import finalize, reporter, resume, undo
from agent6.app.session import setup as session_setup
from agent6.ui.cli import common, run


def _undo(config_paths: tuple[pathlib.Path, ...], session_id: str) -> bool:
    """Take back the last message of a session that is not running, without a model call.

    Args:
        config_paths: The `--config` files the fork is stamped under.
        session_id: The session.

    Returns:
        Whether the fork exists; the reason it does not, or how to continue it, is printed.
    """
    try:
        undone = undo.undo_fork(config_paths, session_id, cwd=pathlib.Path.cwd())
    except errors.GitError as exc:
        common.error(str(exc))
        return False
    if undone is None:
        return False
    finalize.print_undone(*undone, reporter=reporter.STDIO_REPORTER)
    return True


def _cmd_resume(
    config_paths: tuple[pathlib.Path, ...],
    session_id: str,
    *,
    force: bool,
    from_next_prompt: bool = False,
    tui: bool = False,
    budget_overrides: session_setup.BudgetOverrides | None = None,
    sandbox_overrides: session_setup.SandboxOverrides | None = None,
    preset: str = "",
    steer: str = "",
    interactive: bool = False,
    model: str = "",
    effort: kinds.EffortSetting | None = None,
    merge_from: str = "",
    budget_settled: Callable[[budget.BudgetTracker], None] = lambda _budget: None,
) -> int:
    """Resume a paused or crashed run from its snapshot.

    Args:
        config_paths: The `--config` files in command-line order, if any.
        session_id: The session, or "" for the newest resumable one.
        force: Resume past a head mismatch.
        from_next_prompt: Whether this execution continues the same terminal command.
        tui: Open the dashboard.
        budget_overrides: The budget flags.
        sandbox_overrides: The sandbox flags.
        preset: The `--preset` name.
        steer: A steering instruction for the first safe boundary.
        interactive: Stay attached for a conversation.
        model: The `--model` selector.
        effort: The `--effort` value.
        merge_from: The `--merge BRANCH` value; "" merges nothing.
        budget_settled: Receives the execution's budget tracker once its spend is settled.

    Returns:
        The exit code from `app.resume.resume_task`; for an `/undo`, which starts no execution, 0
        or 2 when it was declined.
    """
    mode = common.recorded_mode(session_id)
    if (problem := common.steer_problem(steer, "next", mode)) is not None:
        common.error(f"--steer: {problem}")
        return 2
    if steer.strip().lower() == "/undo" and not merge_from:
        return 0 if _undo(config_paths, session_id) else 2
    return resume.resume_task(
        config_paths,
        session_id,
        frontend=dataclasses.replace(
            run.session_frontend(config_paths, budget_overrides), budget_settled=budget_settled
        ),
        force=force,
        from_next_prompt=from_next_prompt,
        started_at=time.time(),
        execution_id=uuid.uuid4().hex,
        tui=tui,
        budget_overrides=budget_overrides,
        sandbox_overrides=sandbox_overrides,
        preset=preset,
        allow_task=True,
        steer=steer,
        interactive=interactive,
        model=model,
        effort=effort,
        merge_from=merge_from,
    )
