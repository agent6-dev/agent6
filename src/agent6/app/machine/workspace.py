# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Prepare a tool state's clone under its jail policy."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import uuid

from agent6 import evidence, kinds
from agent6.app import reporter as app_reporter
from agent6.app import worktree_setup
from agent6.config import model as config_model
from agent6.machine import contracts
from agent6.sandbox import jail
from agent6.sessions import event_log, journal
from agent6.tools import target_policy


@dataclasses.dataclass(frozen=True, slots=True)
class _Runner:
    config: config_model.Config
    policy: kinds.JailPolicy
    events_log: pathlib.Path | None

    @property
    def isolation(self) -> kinds.IsolationLevel:
        return self.policy.isolation

    def command_policy(self) -> str:
        return target_policy.resolve_run_commands(self.config, self.policy.isolation)

    def run_setup(self, argv: tuple[str, ...]) -> kinds.CommandResult:
        execution_id, target_id = uuid.uuid4().hex, uuid.uuid4().hex
        events = event_log.EventSink(self.events_log) if self.events_log is not None else None
        if events is not None:
            target = kinds.ExecutionTarget(
                transport="local",
                host_root=self.policy.cwd,
                command_root=self.policy.cwd,
                user=str(os.getuid()),
                home=dict(self.policy.env).get("HOME"),
                environment=kinds.ExecutionEnvironment(self.policy.env),
                controls=target_policy.effective_controls(self.config, self.policy.isolation),
            )
            stamp = evidence.target_record(target_id, execution_id, target)
            events.emit(journal.ExecutionTarget(**evidence.TARGET.dump_python(stamp, mode="json")))
        result = jail.run_in_jail(dataclasses.replace(self.policy, argv=argv))
        if events is not None:
            events.emit(
                journal.WorktreeSetup(
                    execution_id=execution_id,
                    target_id=target_id,
                    **kinds.worktree_setup_fields(result),
                )
            )
        return result


def tool_setup_failure(
    cfg: config_model.Config,
    policy: kinds.JailPolicy,
    events_log: pathlib.Path | None,
    reporter: app_reporter.Reporter,
) -> kinds.CommandResult | None:
    """Return a setup failure, or None when the tool can run.

    Host failures propagate to LiveWorld, which aborts the machine with EngineError.

    Args:
        cfg: The tool state's config, whose `[git.worktree].setup_command` runs.
        policy: The tool's jail policy, which the setup command runs under.
        events_log: The log the `worktree.setup` event goes to; None writes none.
        reporter: Receives the setup's notes.

    Returns:
        The failed setup command's result, or None when the tool can run.

    Raises:
        EngineError: Setup failed without a command result.
    """
    prepared = worktree_setup.setup(cfg, runner=_Runner(cfg, policy, events_log), reporter=reporter)
    if prepared.problem is None:
        return None
    if prepared.result is not None:
        return prepared.result
    raise contracts.EngineError(prepared.problem)
