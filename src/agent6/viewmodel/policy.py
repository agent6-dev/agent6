# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Fold a session's policy facts from its dir.

The driving model, the isolation, the network, whether commands ask and the verify gate:
one fold, so the CLI banner, the TUI composer and the web header cannot drift apart.
"""

from __future__ import annotations

import dataclasses
import pathlib
import shlex

from agent6 import evidence, kinds
from agent6.sessions import ipc_approvals, layout, lineage, manifest
from agent6.viewmodel import format
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import records as state_types


def model_lines(m: manifest.SessionManifest) -> tuple[str, ...]:
    """Return the recorded model lines, never consulting the current config."""
    briefs = [
        (m.driver_role or "driver", m.models.driver),
        ("reviewer", m.models.reviewer),
        ("helper", m.models.helper),
        *m.models.reviewers.items(),
    ]
    if m.mode == "reviewer":
        del briefs[1]  # its driver runs as the reviewer
    lines: list[str] = []
    for role, brief in briefs:
        if brief is None:
            continue
        effort = format.format_model_effort(brief) or "not recorded"
        lines.append(f"{role} {format.format_model_route(brief)} effort {effort}")
    return tuple(lines)


@dataclasses.dataclass(frozen=True, slots=True)
class SessionPolicy:
    """What a session was launched under.

    Attributes:
        model: The driving model, "" when the manifest names none.
        run_commands: The commands mode ("allow", "deny", "ask"; "auto" where the stamp names
            no level), "" when unknown.
        isolation: The sandbox isolation word, "" when unknown.
        network: The network the run's commands join ("session", "listed", "host"), "" when
            unknown.
        verify_gate: The pinned gate, its source and execution availability.
        mode: "run", "plan" or "ask"; an ask has no gate to name.
        models: The recorded per-role route, effort and origin lines.
        sandbox_facts: What the current execution recorded beside those settings: the isolation
            level's reason, that commands could write `.git`, and its container. `sessions show`
            and the receipt hold the rest of its target.
    """

    model: str
    run_commands: str
    isolation: str
    network: str
    verify_gate: manifest.GateStamp
    mode: str = ""
    models: tuple[str, ...] = ()
    sandbox_facts: tuple[str, ...] = ()

    def gate(self) -> str:
        """Return the gate and its origin.

        An operator's `configured` gate certifies differently from one `inferred`
        off a file the model can edit.

        Returns:
            `gate` plus the shell line with its origin in parentheses, `gate withheld:` plus
            the shell line, or "no verify gate".
        """
        if self.verify_gate.availability == "pending" and not self.verify_gate.command:
            return "verify gate not settled yet"
        if self.verify_gate.availability == "withheld" and self.verify_gate.command:
            return f"gate withheld: {shlex.join(self.verify_gate.command)}"
        if not self.verify_gate.command:
            return "no verify gate"
        origin = self.verify_gate.source or "unknown origin"
        if self.verify_gate.availability == "pending":
            origin += ", pending"
        return f"gate {shlex.join(self.verify_gate.command)} ({origin})"

    def short(self) -> str:
        """Return the compact form for a border or header: isolation, network, commands mode."""
        return short_form(self.isolation, self.network, self.run_commands)

    def line(self) -> str:
        """Return the one-line form every surface shows.

        Returns:
            The models, isolation, network, commands mode, sandbox facts and gate joined by
            " · ", or "" for a run whose manifest could not be read (an all-empty policy must
            not claim "no verify gate" about a run it knows nothing of).
        """
        known = (
            self.model,
            self.isolation,
            self.network,
            self.run_commands,
            self.verify_gate.command,
            self.sandbox_facts,
        )
        if not any(known):
            return ""
        models = self.models or (self.model,)
        parts = [p for p in (*models, self.short(), *self.sandbox_facts) if p]
        if self.mode != "ask":
            parts.append(self.gate())
        return " · ".join(parts)


def short_form(isolation: str, network: str, run_commands: str) -> str:
    """Return the sandbox settings, each named before its resolved value.

    Args:
        isolation: The resolved `sandbox.isolation` word, "" when unknown.
        network: The resolved `sandbox.network` word, "" when unknown.
        run_commands: The `sandbox.run_commands` word, "" when unknown.

    Returns:
        `isolation full · network session · run_commands ask`, with an unknown setting left out.
    """
    parts = [
        f"isolation {isolation}" if isolation else "",
        f"network {network}" if network else "",
        f"run_commands {run_commands}" if run_commands else "",
    ]
    return " · ".join(p for p in parts if p)


def relays_child(prompt: str, sandbox: kinds.ApprovalSandbox | None) -> bool:
    """Return whether an approval is a child's: its relay sets a bracketed label and the sandbox."""
    return sandbox is not None or prompt.startswith("[")


def approval_sandbox(
    target: evidence.ExecutionTargetEvidence | None,
    prompt: str,
    sandbox: kinds.ApprovalSandbox | None,
) -> kinds.ApprovalSandbox | None:
    """Return the sandbox of the commands an approval is about.

    Args:
        target: The current target binding of the execution that asks, if recorded.
        prompt: The approval text, including the relay label for a child.
        sandbox: What the relay carried of the child's sandbox.

    Returns:
        A relayed child's own sandbox, else the execution's; None when it is not recorded.
    """
    if relays_child(prompt, sandbox) or target is None:
        return sandbox
    effective = {control.leaf: control.effective for control in target.target.controls}
    isolation, network = effective.get("sandbox.isolation"), effective.get("sandbox.network")
    return kinds.ApprovalSandbox(
        isolation if isolation in ("full", "partial", "none", "container") else "unknown",
        network if network in ("session", "listed", "host", "container") else "unknown",
    )


def approval_line(
    target: evidence.ExecutionTargetEvidence | None,
    scope: str | None,
    prompt: str,
    sandbox: kinds.ApprovalSandbox | None,
) -> str:
    """Describe the command sandbox at an approval.

    Args:
        target: The current target binding, if recorded.
        scope: What a standing answer covers, if offered.
        prompt: The approval text, including the relay label for a child.
        sandbox: What the relay carried of the child's sandbox.

    Returns:
        The effective isolation and network, with unknowns for missing evidence.
    """
    known = approval_sandbox(target, prompt, sandbox)
    isolation = known.isolation if known is not None else "unknown"
    network = known.network if known is not None else "unknown"
    unnamed = known is None and relays_child(prompt, sandbox)
    if unnamed or scope != ipc_approvals.COMMAND_SCOPE:
        return f"command sandbox: isolation {isolation} · network {network}"
    if isolation == "none":
        return f"runs unsandboxed on this machine · network {network}"
    return f"runs under isolation {isolation} · network {network}"


def border_line(session_dir: pathlib.Path) -> str:
    """Describe a session's command sandbox as it holds now, for its message box's border.

    An answer for the session or its away mode replaces a `run_commands` of `ask`.

    Args:
        session_dir: The session's state dir.

    Returns:
        `short_form` of the launch, with `run_commands allow (this session)` where the session's
        commands no longer follow it; "" when the manifest cannot be read.
    """
    try:
        launched = manifest_policy(manifest.read_manifest(session_dir))
    except manifest.ManifestError:
        return ""
    # The run that answers a child's prompts holds the child's standing answers too.
    shared = lineage.live_launch(session_dir).get("standing_dir")
    holder = pathlib.Path(shared) if isinstance(shared, str) else session_dir
    holds = ipc_approvals.effective_run_commands(launched.run_commands, holder)
    if holds != launched.run_commands:
        holds += " (this session)"
    return short_form(launched.isolation, launched.network, holds)


def session_policy(
    session_dir: pathlib.Path,
    *,
    targets: evidence.ExecutionTargets | None = None,
    environment: state_types.EnvironmentView | None = None,
) -> SessionPolicy:
    """Fold a session's manifest and journal into its policy facts.

    Args:
        session_dir: The session's state dir.
        targets: A live view's target fold; None reads the journal's tail.
        environment: A live view's container; None reads the journal's tail when `targets` is
            None too.

    Returns:
        The policy, all-empty when the manifest cannot be read.
    """
    try:
        m = manifest.read_manifest(session_dir)
    except manifest.ManifestError:
        m = None
    logs = session_dir / layout.LOGS_NAME
    target = targets.current if targets is not None else session_log.current_target(logs)
    if targets is None and environment is None:
        environment = session_log.current_environment(logs)
    return manifest_policy(m, target=target, environment=environment)


def environment_lines(view: state_types.EnvironmentView | None) -> tuple[str, ...]:
    """Return the container line the policy row shows, () outside a container."""
    if view is None:
        return ()
    if not view.role:
        if not view.starting:
            return ()
        return (f"Container: starting ({shlex.join(view.starting)})",)
    line = f"Container: {view.role} ({view.reason})"
    if view.started and view.start_s is not None:
        line += f"; started by this run in {view.start_s:.0f}s"
    ends = {"left_running": "left running", "stopped": "stopped", "unknown": "lifecycle unknown"}
    if view.outcome in ends:
        line += f"; {ends[view.outcome]}"
    return (line,)


def manifest_policy(
    m: manifest.SessionManifest | None,
    *,
    target: evidence.ExecutionTargetEvidence | None = None,
    environment: state_types.EnvironmentView | None = None,
) -> SessionPolicy:
    """Return recorded launch policy with the journal's current target, never the mirror's last."""
    if m is None:
        return SessionPolicy("", "", "", "", manifest.GateStamp())
    driver = m.models.driver
    # A manifest an older agent6 wrote holds the configured word; `auto` names no network.
    network = m.policy.network if m.policy.network in ("session", "listed", "host") else ""
    controls = target.target.controls if target is not None else ()
    facts = (
        evidence.isolation_reason(controls),
        evidence.GIT_WRITABLE if evidence.git_writable(controls) else "",
        *environment_lines(environment),
    )
    return SessionPolicy(
        model=driver.model if driver else "",
        run_commands=m.policy.run_commands,
        isolation=m.policy.isolation,
        network=network,
        verify_gate=m.harness.gate,
        mode=m.mode,
        models=model_lines(m) if m.models.driver and m.models.driver.effort_source else (),
        sandbox_facts=tuple(fact for fact in facts if fact),
    )
