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

from agent6 import budget
from agent6.app import resume
from agent6.app.session import setup as session_setup
from agent6.ui.cli import common, run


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
        model: The `--model` override.
        merge_from: The `--merge BRANCH` value; "" merges nothing.
        budget_settled: Receives the execution's budget tracker once its spend is settled.

    Returns:
        The exit code from `app.resume.resume_task`.
    """
    if (problem := common.steer_problem(steer, resuming=True)) is not None:
        common.error(f"--steer: {problem}")
        return 2
    return resume.resume_task(
        config_paths,
        session_id,
        frontend=dataclasses.replace(
            run.session_frontend(config_paths), budget_settled=budget_settled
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
        merge_from=merge_from,
    )
