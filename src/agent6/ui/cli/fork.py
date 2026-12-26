# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 fork`: adapt argv, materialize the fork, then continue it over the resume path.

`--no-run` stops after `agent6.app.fork` has created the fork.
"""

from __future__ import annotations

import os
import pathlib
import sys
import time
import uuid

from agent6 import kinds
from agent6.app import fork, preflight, resume
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sessions import id
from agent6.tools import policy as tools_policy
from agent6.tools import target_policy
from agent6.ui.cli import common, run
from agent6.viewmodel import listing
from agent6.viewmodel.session import log as session_log


def _cmd_fork(
    config_paths: tuple[pathlib.Path, ...],
    source_session_id: str,
    *,
    at_turn: int | None = None,
    new_session_id: str = "",
    no_run: bool = False,
    tui: bool = False,
    budget_overrides: session_setup.BudgetOverrides | None = None,
    sandbox_overrides: session_setup.SandboxOverrides | None = None,
    steer: str = "",
    model: str = "",
    effort: kinds.EffortSetting | None = None,
) -> int:
    """Create a session cloned from a source at a checkpoint, then continue it.

    The default forks the latest checkpoint and continues from that turn; `--steer` seeds
    the new direction at the first safe boundary; `--no-run` only creates the fork dir.

    Args:
        config_paths: The `--config` files in command-line order, if any.
        source_session_id: The session to fork, or "" for the newest.
        at_turn: The checkpoint turn; None takes the latest.
        new_session_id: The fork's id; "" allocates one.
        no_run: Create the fork without continuing it.
        tui: Open the dashboard for the continuation.
        budget_overrides: The budget flags.
        sandbox_overrides: The sandbox flags.
        steer: A steering instruction for the continuation's first safe boundary.
        model: The `--model` selector, which the fork alone records.
        effort: The `--effort` value, which the fork alone records.

    Returns:
        The exit code; 2 when the flags conflict, the steer is no instruction or the source
        already finished.
    """
    if no_run and steer.strip():
        common.error(
            "--steer seeds the immediate continuation, which --no-run skips."
            " Drop --no-run, or start the fork later with `agent6 resume ID --steer ...`."
        )
        return 2
    # The resume below would refuse the same way, after the fork existed.
    source_mode = common.recorded_mode(source_session_id)
    if (problem := common.steer_problem(steer, "next", source_mode)) is not None:
        common.error(f"--steer: {problem}")
        return 2
    source_finished = False
    if at_turn is None:
        # `resume` cannot see a finished parent from the child's empty log, so it is read here.
        try:
            source = common.resolve_or_newest_layout(pathlib.Path.cwd(), source_session_id)
        except id.SessionIdError:
            source = None
        if source is not None:
            # The child has no saved answer of its own, so one on the source is no new work here.
            scan = session_log.scan_session_log(source.logs_path)
            source_finished = listing.needs_new_work(
                finished=scan.finished, stop_reason=scan.stop_reason, verification=scan.verification
            )
        if source is not None and source_finished and not no_run and not steer.strip():
            common.error(
                f"run {source.session_id!r} already finished (the agent called"
                " finish_session), so a fork of its last turn has nothing to do."
                ' Give the fork new work with --steer "<what to do next>",'
                " or fork an earlier turn with --at-turn N."
            )
            return 2
    frontend = run.session_frontend(config_paths, budget_overrides)

    def refuse_continuation(cfg: config_model.Config, mode: str, configured: str) -> str | None:
        # The resume below would refuse the same way, after the fork existed.
        """Return why the continuation would refuse, before the fork exists."""
        # The resume selects the level by the same resolver over the same probe.
        isolation = tools_policy.startup_isolation(cfg.sandbox.isolation)
        return preflight.headless_approval_refusal(
            cfg,
            isolation=isolation,
            tui_enabled=frontend.should_spawn_tui(tui, False, mode),
            away=os.environ.get("AGENT6_DETACHED_AWAY", ""),
            can_ask=frontend.capabilities.can_ask,
            clamped=kinds.session_kind(mode).clamps_commands
            and not target_policy.workspace_protected(cfg, isolation, mode),
            configured=configured,
        )

    child_id, rc = fork.create_fork(
        config_paths,
        source_session_id,
        at_turn=at_turn,
        new_session_id=new_session_id,
        cwd=pathlib.Path.cwd(),
        sandbox_overrides=None if no_run else sandbox_overrides,
        refuse_continuation=None if no_run else refuse_continuation,
        model=model,
        effort=effort,
    )
    if rc != 0:
        return rc

    if no_run:
        print(f"[agent6] fork created (not started): {child_id}", file=sys.stderr)
        # A fork of a finished run's last turn has nothing to do until it is given new work.
        work = ' --steer "<what to do next>"' if source_finished else ""
        print(f"  resume it with: agent6 resume {child_id}{work}", file=sys.stderr)
        return 0

    # The fork's branch sits at the checkpoint's sha, so the head guard passes; force stays off.
    return resume.resume_task(
        config_paths,
        child_id,
        frontend=frontend,
        force=False,
        started_at=time.time(),
        execution_id=uuid.uuid4().hex,
        tui=tui,
        budget_overrides=budget_overrides,
        sandbox_overrides=sandbox_overrides,
        steer=steer,
    )
