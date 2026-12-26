# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The two sides of a machine `agent` state: the host-side launcher and the runner.

The machine engine is a supervisor that makes no network calls itself. Each
`agent` state runs the loop in its own process (`ui/cli/machine_agent` is the
`python -m` entry), unconfined like every agent process, with the jail bounding
the commands it dispatches. `build_machine_agent_runner` spawns that process with
a fixed argv, hands it the request through a temp file and enforces the timeout
by killing the process group; `run_one` reads the request, validates it, runs the
loop and writes the result. `MachineAgentRequest` owns the `request.json` shape
and `AgentExecResult` owns `result.json`. The live view is injected as
`attach_console`, so this module never imports `agent6.ui`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from typing import Any

import pydantic

from agent6 import budget as agent6_budget
from agent6 import errors, host_path, kinds, paths
from agent6.app import confine, resume_questions, role_providers, worktree_setup
from agent6.app import reporter as app_reporter
from agent6.app.machine import crash_spend, state_configs
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import layer, layer_data, validation
from agent6.config import model as config_model
from agent6.harness import loop, operator_bridge, run_chain
from agent6.harness.compaction import window as compaction_window
from agent6.harness.parallel import repo as child_repo
from agent6.machine import contracts, semantics
from agent6.machine import journal as machine_journal
from agent6.providers import provider_calls, provider_types
from agent6.sandbox import jail_launcher
from agent6.sessions import (
    event_log,
    ipc,
    ipc_approvals,
    ipc_questions,
    ipc_steer,
    journal,
    process,
)
from agent6.tools import dispatch, git_jail, operator_prompts
from agent6.tools import policy as tools_policy
from agent6.vcs import commit_message
from agent6.vcs.git import read as git_read
from agent6.vcs.git import ref_read, status_read, worktree_ops
from agent6.viewmodel import execution_settings
from agent6.viewmodel.machine import logs as machine_logs


def _no_console(_events: event_log.EventSink) -> None:
    """Attach no live view: the headless default."""


class MachineAgentRequest(pydantic.BaseModel):
    """The `request.json` envelope of the machine-agent subprocess IPC.

    Both sides are the same install, and the bytes are pinned by
    `tests/unit/test_machine_agent_ipc.py`.

    Attributes:
        cwd: The operator's checkout; config layers and cross-run memory resolve from it.
        root: Where the harness, the dispatcher and the jail work: the clone for a
            `mode="run"` state, else `cwd`.
        overlay: The state's complete config, applied over the effective config.
        isolation: The isolation level the engine validated.
        setting_origins: The source and file of each non-default setting.
        transcript_dir: Where the subprocess records transcripts.
        events_log: Where the subprocess writes a watchable event log, when set.
        protect_paths: The bundle paths the state may not rewrite.
        shared_writes: The regions any state of the machine may write; a grant inside one is
            dropped as inside the state's own.
        commit_identity: The host-resolved git identity for a `mode="run"` state, since
            the confined subprocess cannot read `~/.gitconfig`; None for read-only states.
        request: The state's request.
    """

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    cwd: pathlib.Path
    root: pathlib.Path
    overlay: dict[str, Any]
    setting_origins: dict[str, tuple[str, str | None]] = pydantic.Field(default_factory=dict)
    isolation: kinds.IsolationLevel
    transcript_dir: pathlib.Path
    events_log: pathlib.Path | None = None
    protect_paths: tuple[pathlib.Path, ...] = ()
    shared_writes: tuple[pathlib.Path, ...] = ()
    commit_identity: git_read.CommitIdentity | None = None
    request: contracts.AgentRequest

    def settings(
        self, cfg: config_model.Config, base: config_model.Config
    ) -> tuple[journal.SettingObservation, ...]:
        """Keep the host source for each setting the state runs unchanged.

        Args:
            cfg: The config this state runs under.
            base: The config before execution limits and role resolution.

        Returns:
            The non-default settings and their origins.
        """
        original = layer_data.config_leaves(base)
        current = layer_data.config_leaves(cfg)
        rows: list[journal.SettingObservation] = []
        for row in execution_settings.observations(cfg, None):
            origin = self.setting_origins.get(row.key)
            if origin and current[row.key] == original.get(row.key):
                rows.append(row.model_copy(update={"source": origin[0], "file": origin[1]}))
            else:
                rows.append(row)
        return tuple(rows)


def _machine_head_sha(root: pathlib.Path) -> str | None:
    """Read HEAD at state start, the chain's first parent; None when unreadable.

    Args:
        root: The working tree.

    Returns:
        The sha, or None for an unborn or unreadable repo.
    """
    try:
        return status_read.head_commit(root)[0] or None
    except (errors.GitError, OSError):
        return None


def _finish_validator(
    r: contracts.AgentRequest,
) -> Callable[[dict[str, Any] | None], list[str]] | None:
    """Build the finish-payload check for a request whose output has a record schema.

    Args:
        r: The state's request.

    Returns:
        The check the engine also judges the recorded fact with, or None.
    """
    name = r.output_schema
    if name is None:
        return None

    def check(payload: dict[str, Any] | None) -> list[str]:
        return semantics.validate_record_payload(
            r.schemas, name, payload, where="finish_session payload"
        )

    return check


def _task_with_contract(r: contracts.AgentRequest) -> str:
    """Render the state prompt plus its finish contract as `field: type` lines.

    Args:
        r: The state's request.

    Returns:
        The task text the execution runs.
    """
    if r.output_schema is None:
        return r.prompt
    lines = [
        f"{r.prompt}",
        "",
        "finish_session must include `result` as a JSON object matching schema"
        f" {r.output_schema!r}:",
    ]
    seen: set[str] = set()
    queue = [r.output_schema]
    while queue:
        name = queue.pop(0)
        if name in seen or name not in r.schemas:
            continue
        seen.add(name)
        parts = []
        for fname, f in r.schemas[name].items():
            t = f.type + (" (optional)" if f.optional else "")
            if f.enum is not None:
                t += " one of [" + ", ".join(f.enum) + "]"
            parts.append(f"{fname}: {t}")
            if f.type in r.schemas:
                queue.append(f.type)
        lines.append(f"  {name} = {{{'; '.join(parts)}}}")
    return "\n".join(lines)


def _result(
    reason: str,
    payload: dict[str, Any] | None,
    budget: agent6_budget.BudgetTracker | None,
    turns: int = 0,
) -> contracts.AgentExecResult:
    """Build the state's result.

    Args:
        reason: The end reason.
        payload: The finish payload, when the state finished with one.
        budget: The tracker whose spend the result carries; None books zero.
        turns: The turns the loop reached; 0 for a result from before the loop.

    Returns:
        The result.
    """
    usd = own = 0.0
    partial = False
    inp = out = 0
    plan = 0.0
    if budget is not None:
        snap = budget.snapshot()
        usd, own, partial = snap.usd_total, snap.usd_own_calls, snap.usd_partial
        inp, out, plan = snap.input_total, snap.output_total, snap.plan_observed_points
    return contracts.AgentExecResult(
        reason=reason,
        payload=payload,
        usd=usd,
        usd_own_calls=own,
        usd_partial=partial,
        input_tokens=inp,
        output_tokens=out,
        plan_observed_points=plan,
        turns=turns,
    )


def apply_operator_env_grants(cfg: config_model.Config) -> config_model.Config:
    """Apply the operator's `AGENT6_AUTO_APPROVE=1` and `AGENT6_NO_COMMANDS=1` from the env.

    The flags travel in the state's overlay; the two env names are the operator's own, read
    here and applied after the overlays.

    Args:
        cfg: The state's config.

    Returns:
        The config with the overrides applied.
    """
    return cfg.with_sandbox_overrides(
        auto_approve=os.environ.get("AGENT6_AUTO_APPROVE") == "1",
        no_commands=os.environ.get("AGENT6_NO_COMMANDS") == "1",
    )


@dataclasses.dataclass(frozen=True, slots=True)
class _MachineBridges:
    """The interactivity bridges for one machine `agent` state.

    The instance holds standing answers and front-end claims. Individual replies stay in the state.

    Attributes:
        prompts: The approval and question gate.
        steer_requested: Whether a steer request is pending.
        steer_clear: Clears the steer request and its answer.
        steer_prompt: Reads the steer answer, or None.
    """

    prompts: operator_prompts.OperatorPrompts
    steer_requested: Callable[[], bool]
    steer_clear: Callable[[], None]
    steer_prompt: Callable[[], str | None]


def _first_question(instance_dir: pathlib.Path, log: pathlib.Path) -> int:
    """Return the number the state's first question takes.

    A front-end names a prompt by the instance, the state dir's name and the question id, so
    the count carries on from every earlier start under that dir name: the log itself, the dirs
    a crash retired, and the same dirs in each archive `machine run --restart` made.

    Args:
        instance_dir: The instance dir.
        log: The state's log, in its `<seq>-<state>` dir.

    Returns:
        One more than the highest `question-N` those starts asked.
    """
    state_dir = log.parent
    homes = [state_dir]
    if state_dir.is_relative_to(instance_dir):
        inside = state_dir.relative_to(instance_dir)
        homes += [archive / inside for archive in machine_journal.archives(instance_dir)]
    starts = [d / log.name for home in homes for d in (home, *crash_spend.retired_dirs(home))]
    return 1 + max(map(resume_questions.highest_question_number, starts))


def _build_machine_bridges(
    instance_dir: pathlib.Path, agent_state: pathlib.Path, events: event_log.EventSink
) -> _MachineBridges:
    """Wire the approval, question and steer bridges to a machine agent state.

    A standing answer covers its scope across states. Without one, the gate asks
    a live front-end, waits for one under `wait` and otherwise denies approval.

    Args:
        instance_dir: The instance dir for standing answers and front-end claims.
        agent_state: The per-state dir for individual replies.
        events: The per-state log the prompt events go to.

    Returns:
        The bridges.
    """
    # No question of an earlier start in this dir is put again, so nothing reads its answer.
    ipc_steer.clear_pending_answers(agent_state, started_at=time.time())
    ipc_approvals.share_standing_answers(agent_state, instance_dir)

    def approve(request: operator_prompts.ApprovalRequest, /) -> operator_prompts.ApprovalAnswer:
        if process.frontend_is_live(instance_dir):
            answer = ipc_approvals.read_answer(
                agent_state, request.id, live_dir=instance_dir, interrupted=request.interrupted
            )
            if answer is not None:
                return operator_prompts.ApprovalAnswer(answer, "frontend")
        if ipc_approvals.away_mode(instance_dir) == "wait":
            reply = ipc.await_frontend_reply(
                instance_dir,
                lambda: ipc_approvals.read_answer(
                    agent_state,
                    request.id,
                    timeout_s=20.0,
                    dead_grace_s=8.0,
                    live_dir=instance_dir,
                    interrupted=request.interrupted,
                ),
                interrupted=request.interrupted,
            )
            return operator_prompts.ApprovalAnswer(reply or "", "await-frontend")
        # No operator to ask, unless a stop ended a front-end's wait above.
        return operator_prompts.ApprovalAnswer("" if request.interrupted() else "no", "headless")

    def ask(request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        empty = tuple("" for _ in request.questions)
        if process.frontend_is_live(instance_dir):
            answers = ipc_questions.read_question_answers(
                agent_state, request.id, live_dir=instance_dir, interrupted=request.interrupted
            )
            if answers is not None:
                return operator_prompts.QuestionAnswer(answers, "frontend")
        if ipc_approvals.away_mode(instance_dir) == "wait":
            # Park for the front-end rather than inventing "".
            reply = ipc.await_frontend_reply(
                instance_dir,
                lambda: ipc_questions.read_question_answers(
                    agent_state,
                    request.id,
                    timeout_s=20.0,
                    dead_grace_s=8.0,
                    live_dir=instance_dir,
                    interrupted=request.interrupted,
                ),
                interrupted=request.interrupted,
            )
            if isinstance(reply, tuple):
                return operator_prompts.QuestionAnswer(reply, "frontend")
            return operator_prompts.QuestionAnswer(
                empty,
                "await-frontend",
                status="unanswered",
                note="the wait for a front-end was stopped: no answer",
            )
        return operator_prompts.QuestionAnswer(
            empty,
            "headless",
            status="unanswered",
            note="no front-end attached (a machine agent): not queued, no answer",
        )

    prompts = operator_prompts.OperatorPrompts(
        approver=approve,
        questioner=ask,
        journal=events.emit,
        session_dir=agent_state,
        first_question=_first_question(instance_dir, events.path),
    )

    def steer_requested() -> bool:
        return ipc_steer.steer_request_pending(agent_state)

    def steer_clear() -> None:
        ipc_steer.clear_steer_answer(agent_state)
        ipc_steer.clear_steer_request(agent_state)

    def steer_prompt() -> str | None:
        # A steer already on disk is taken, as a run takes it, whether or not its writer stayed.
        answer = ipc_steer.take_steer_answer(agent_state)
        if answer is None and process.frontend_is_live(instance_dir):
            answer = ipc_steer.read_steer_answer(agent_state, live_dir=instance_dir)
        if answer is None:
            ipc_steer.clear_steer_request(agent_state)
        return answer

    return _MachineBridges(prompts, steer_requested, steer_clear, steer_prompt)


def _build_agent_providers(
    cfg: config_model.Config,
    req: MachineAgentRequest,
    *,
    budget: agent6_budget.BudgetTracker,
    attach_console: Callable[[event_log.EventSink], None],
) -> tuple[
    role_providers.InstrumentedProvider, provider_calls.Provider, event_log.EventSink | None
]:
    """Build the state's worker provider, its summarizer and its event sink.

    The worker always streams: machine agents run headless and generate long, and
    a gateway's SSE heartbeats corrupt a non-streaming body mid-read.

    Args:
        cfg: The state's config.
        req: The state's request envelope.
        budget: The tracker both providers bill.
        attach_console: Given the event sink, attaches the live view.

    Returns:
        The instrumented worker, the summarizer, and the sink or None without a log.
    """
    transcript_sink = provider_types.TranscriptSink(
        req.transcript_dir, objects_dir=req.transcript_dir.parent / "objects"
    )
    events_sink = event_log.EventSink(req.events_log) if req.events_log is not None else None
    inner_provider = role_providers.build_role_provider(
        cfg, "worker", transcript_sink=transcript_sink, budget=budget, events=events_sink
    )
    rm = cfg.models.resolve("worker")
    if events_sink is not None:
        attach_console(events_sink)
    provider = role_providers.InstrumentedProvider(
        inner=inner_provider,
        actor="worker",
        model=rm.model if rm is not None else "",
        provider_name=rm.provider if rm is not None else "",
        events=events_sink,
        budget=budget,
        stream_text=True,
    )
    summarizer_provider = role_providers.side_actor_provider(
        cfg, "helper:summarizer", transcript_sink=transcript_sink, budget=budget, events=events_sink
    )
    return provider, summarizer_provider, events_sink


def run_one(
    req: MachineAgentRequest,
    *,
    attach_console: Callable[[event_log.EventSink], None] = _no_console,
    reporter: app_reporter.Reporter = app_reporter.STDIO_REPORTER,
) -> contracts.AgentExecResult:
    """Run one machine `agent` state to completion inside its subprocess.

    Args:
        req: The request envelope.
        attach_console: Given the event sink, attaches the live view.
        reporter: Receives the refusals and the loop's log lines.

    Returns:
        The state's result; a config or isolation refusal is an error result.
    """
    isolation = req.isolation
    r = req.request
    # A config error becomes an error result, not a traceback the host must salvage.
    try:
        base_config = layer.load_effective_with_overlay(req.cwd, req.overlay).config
        cfg = state_configs.agent_config(
            base_config,
            effort=r.effort,
            remaining_usd=r.remaining_usd,
            max_plan_points=r.max_plan_points,
        )
        cfg = apply_operator_env_grants(cfg)
    except (validation.ConfigError, pydantic.ValidationError) as exc:
        reporter.refuse(f"machine agent config error: {exc}")
        return _result("error", None, None)
    session_setup.apply_git_ops_policy(cfg)
    # A state's clone has no user.name and the jail's HOME none, so the host-resolved identity
    # becomes the state's `[git.commit]`: the chain's commits and a jailed `git commit` read it.
    if req.commit_identity is not None:
        data = cfg.model_dump(mode="python")
        given = {"name": req.commit_identity.name, "email": req.commit_identity.email}
        data.setdefault("git", {}).setdefault("commit", {}).update(
            {key: value for key, value in given.items() if value}
        )
        cfg = config_model.Config.model_validate(data)
    # The engine validated the isolation already; re-check and fail closed.
    net_err = confine.check_network_support(cfg, isolation)
    if net_err is not None:
        reporter.refuse(net_err)
        return _result("error", None, None)
    hide_err = confine.check_hide_paths_support(cfg, isolation, req.root)
    if hide_err is not None:
        reporter.refuse(hide_err)
        return _result("error", None, None)
    budget = session_setup.budget_tracker(cfg)
    provider, summarizer_provider, events_sink = _build_agent_providers(
        cfg, req, budget=budget, attach_console=attach_console
    )
    # Re-confirm the containment invariant at the subprocess boundary.
    root_r = req.root.resolve()
    protect = tuple(rp for p in req.protect_paths if (rp := p.resolve()).is_relative_to(root_r))
    # "machine" and "read_only" loops refuse edits and commands at the dispatcher.
    mode = r.mode
    read_only = mode in ("machine", "read_only")
    # The bridges need a per-state log for the front-end to see the prompt.
    bridges: _MachineBridges | None = None
    if events_sink is not None and req.events_log is not None:
        agent_state = req.events_log.parent
        instance_dir = req.transcript_dir.parent
        bridges = _build_machine_bridges(instance_dir, agent_state, events_sink)
    # One gate to the operator: the dispatcher asks through it, the loop drains its answers.
    prompts = bridges.prompts if bridges is not None else operator_prompts.OperatorPrompts()
    # The same prepared command session a run has, so a long command hands back at the
    # check-in and the background roster lives beside the state's log.
    access = session_runtime.prepare_local_execution(
        cfg,
        req.root,
        isolation,
        name=f"machine-{req.transcript_dir.parent.name}",
        # The door reads the host answers the state's gate records.
        session_dir=req.events_log.parent if req.events_log is not None else None,
        extra_protect_paths=protect,
        shared_writes=req.shared_writes,
        mode="machine" if read_only else "run",
        reporter=reporter,
    )
    try:
        dispatcher = dispatch.ToolDispatcher(
            root=req.root,
            config=cfg,
            isolation=isolation,
            prompts=prompts,
            events=events_sink,
            curator=None,
            run_root_node_id=None,
            mcp_manager=None,
            extra_protect_paths=protect,
            mode="machine" if read_only else "run",
            # The repo's state dir, keyed on the checkout: a clone has no memory of its own.
            state_dir=paths.state_dir(req.cwd),
            session_dir=req.events_log.parent if req.events_log is not None else None,
            command_access=access,
        )
    except BaseException:
        access.close()
        raise
    try:
        if req.events_log is not None and r.state_name:
            process.write_worker_pid(
                req.events_log.parent, os.getpid(), dispatcher.execution_id, shared=True
            )
        return _drive_state(
            req,
            r,
            cfg,
            dispatcher,
            base_config=base_config,
            prompts=prompts,
            bridges=bridges,
            provider=provider,
            summarizer_provider=summarizer_provider,
            budget=budget,
            reporter=reporter,
            # The authoring agent's draft log is `machine create`'s, which opens and closes it.
            events=events_sink if r.state_name else None,
        )
    finally:
        if req.events_log is not None and r.state_name:
            process.clear_worker_pid(req.events_log.parent)
        dispatcher.close()


def _drive_state(
    req: MachineAgentRequest,
    r: contracts.AgentRequest,
    cfg: config_model.Config,
    dispatcher: dispatch.ToolDispatcher,
    *,
    base_config: config_model.Config,
    prompts: operator_prompts.OperatorPrompts,
    bridges: _MachineBridges | None,
    provider: provider_calls.Provider,
    summarizer_provider: provider_calls.Provider | None,
    budget: agent6_budget.BudgetTracker,
    reporter: app_reporter.Reporter,
    events: event_log.EventSink | None,
) -> contracts.AgentExecResult:
    """Run the setup command, build the harness and drive the state to its end.

    Args:
        req: The state's request envelope.
        r: The state's agent request.
        cfg: The state's config.
        dispatcher: The state's dispatcher, its command session prepared.
        base_config: The config before execution limits and role resolution.
        prompts: The operator prompt gate.
        bridges: The front-end bridges, when the state has a log.
        provider: The worker.
        summarizer_provider: The compaction summarizer.
        budget: The tracker both providers bill.
        reporter: Where status and refusals go.
        events: The state's log, which the harness opens with `session.start` and closes
            with `session.stop`; None emits nothing.

    Returns:
        The state's result.
    """
    mode = r.mode
    read_only = mode in ("machine", "read_only")
    # A state's clone is fresh; a state in the checkout has the operator's environment.
    in_clone = req.root != req.cwd
    setup_left: frozenset[str] = frozenset()
    if in_clone:
        prepared = worktree_setup.prepare(cfg, req.root, runner=dispatcher, reporter=reporter)
        if prepared.problem is not None:
            reporter.error(prepared.problem)
            return _result("setup_command_failed", None, budget)
        if prepared.ran:
            # What the command left untracked is the environment, never the state's work.
            setup_left = status_read.untracked_paths(req.root)
    rm = cfg.models.resolve("worker")
    assert rm is not None
    compact_drop, compact_summarize, keep_recent = role_providers.resolve_compaction_thresholds(
        cfg, rm, log=reporter.err
    )
    wf = loop.Harness(
        settings=req.settings(cfg, base_config),
        media_input=role_providers.input_capabilities(cfg, rm),
        # A run-mode state commits on its own chain, named by the instance dir.
        chain=run_chain.RunChain(
            req.root,
            ref=ref_read.machine_chain_ref_for(req.transcript_dir.parent.name)
            if not read_only
            else None,
            fallback_parent=_machine_head_sha(req.root) if not read_only else None,
            untracked_at_start=setup_left,
            hidden=status_read.hidden_in_repo(req.root, cfg.sandbox.hide_paths),
            identity=run_chain.commit_identity(
                cfg.git.commit,
                commit_message.render_commit_trailer(cfg.git.commit.trailer, models=(rm.model,)),
            ),
            per_turn=cfg.git.commit_per_turn,
        ),
        config=cfg,
        max_turns=cfg.harness.max_turns,
        provider=provider,
        budget=budget,
        dispatcher=dispatcher,
        call=role_providers._call_settings(cfg, "worker"),
        task_source="operator" if r.operator_task is not None else "harness",
        prompts=prompts,
        logger=reporter.err,
        events=events,
        mode="read_only" if mode == "read_only" else "run",
        state_dir=paths.state_dir(req.cwd),
        compaction=compaction_window.CompactionSettings(
            cold_start=cfg.compaction.cold_start,
            drop_at_chars=compact_drop,
            summarize_at_chars=compact_summarize,
            tool_result_cap_bytes=session_runtime.tool_result_cap_bytes(cfg, "worker"),
            keep_recent_chars=keep_recent,
            keep_operator_messages=cfg.compaction.keep_operator_messages,
            keep_recent_turns=cfg.compaction.keep_recent_turns,
            keep_thinking_turns=cfg.compaction.keep_thinking_turns,
            elision_gists=cfg.compaction.elision_gists,
            summary_max_tokens=cfg.compaction.summary_max_tokens,
            summarizer=cfg.compaction.summarizer,
            helper=summarizer_provider,
            helper_temperature=role_providers.role_temperature(cfg, "helper"),
            helper_context_tokens=role_providers.helper_context_window(cfg),
            endpoint=role_providers.endpoint_compaction(cfg, rm),
            idle=role_providers.idle_compaction(cfg, rm),
        ),
        bridge=operator_bridge.OperatorBridge(
            stop=dispatcher.stop,
            steer_requested=bridges.steer_requested,
            steer_clear=bridges.steer_clear,
            steer_prompt=bridges.steer_prompt,
        )
        if bridges is not None
        else operator_bridge.OperatorBridge(),
        finish_validator=_finish_validator(r),
    )
    result = wf.run(
        _task_with_contract(r),
        operator_task=r.operator_task if r.operator_task is not None else r.prompt,
    )
    payload = result.finish_payload if result.reason == "finish_session" else None
    return _result(result.reason, payload, budget, wf.turns_reached)


@dataclasses.dataclass(frozen=True, slots=True)
class StateOverlay:
    """What one agent state's subprocess runs under.

    Attributes:
        overlay: The state's complete config: the child cannot rediscover a `--config`
            layer, and omitting values equal to defaults loses an explicit reset.
        isolation: The isolation level the engine validated for the state.
        setting_origins: The source and file of each non-default setting.
    """

    overlay: dict[str, Any]
    isolation: kinds.IsolationLevel
    setting_origins: dict[str, tuple[str, str | None]] = dataclasses.field(default_factory=dict)


def state_overlay(state: state_configs.StateConfig, path: pathlib.Path) -> StateOverlay:
    """Return the overlay a state's resolved config travels as.

    Args:
        state: The state's resolved config and isolation level.
        path: The machine file that supplied both overlays.

    Returns:
        The whole config except `agent6.preset`, with the isolation level.
    """
    cfg = state.config
    overlay = cfg.model_dump(mode="json")
    overlay["agent6"].pop("preset", None)  # an overlay cannot select a preset
    origins = {
        row.key: (
            "flag" if state.effective and row.source == "execution" else row.source,
            str(path.resolve()) if row.source in ("machine", "state") else row.file,
        )
        for row in execution_settings.observations(cfg, state.effective)
    }
    return StateOverlay(overlay, state.isolation, origins)


def build_machine_agent_runner(
    overlays: Mapping[str, StateOverlay],
    cwd: pathlib.Path,
    transcript_dir: pathlib.Path,
    protect_paths: tuple[pathlib.Path, ...] = (),
    commit_identity: git_read.CommitIdentity | None = None,
    machine_id: str | None = None,
    clone_root: pathlib.Path | None = None,
    shared_writes: tuple[pathlib.Path, ...] = (),
) -> Callable[[contracts.AgentRequest, pathlib.Path | None], contracts.AgentExecResult]:
    """Build the host-side runner an `agent` state fires.

    The runner spawns the subprocess with a fixed argv, hands it the request through
    a temp file (the prompt never rides the command line) and enforces the timeout
    by killing the whole process group. With `machine_id` and `clone_root` set,
    every state executes in a fresh clone checked out at the machine chain's tip,
    and the runner copies a run-mode state's commits back to the chain ref and the
    visible machine branch. The operator's checkout is never touched.

    Args:
        overlays: Each state's config and isolation level, by state name; a request naming
            no entry ends as an error, never under another state's config.
        cwd: The operator's checkout.
        transcript_dir: Where the subprocess records transcripts.
        protect_paths: The bundle paths a state may not rewrite.
        commit_identity: The host-resolved git identity for run-mode states.
        machine_id: The machine's id, when its states run in clones.
        clone_root: Where the per-state clones live, when they do.
        shared_writes: The regions any state of the machine may write.

    Returns:
        The runner: given a request and an optional per-call event log, the result.
    """

    def run_agent(
        request: contracts.AgentRequest, events_log: pathlib.Path | None = None
    ) -> contracts.AgentExecResult:
        # The salvage reads this call's events only: `machine create` shares one draft log.
        start_offset = 0
        if events_log is not None:
            with contextlib.suppress(OSError):
                start_offset = events_log.stat().st_size

        def salvaged(reason: str) -> contracts.AgentExecResult:
            # Without a result file the spend comes from the event log, so the guard trips.
            spend = (
                machine_logs.read_budget_totals(events_log, from_offset=start_offset)
                if events_log is not None
                else machine_logs.Spend()
            )
            return contracts.AgentExecResult(
                reason=reason,
                payload=None,
                usd=spend.usd,
                usd_own_calls=spend.usd_own_calls,
                usd_partial=spend.partial,
                input_tokens=spend.input_tokens,
                output_tokens=spend.output_tokens,
                # No result says how many turns the loop reached.
                turns=None,
            )

        resolved = overlays.get(request.state_name)
        if resolved is None:
            return salvaged(f"error: no config was resolved for state {request.state_name!r}")
        clone: pathlib.Path | None = None
        chain = ref_read.machine_chain_ref_for(machine_id) if machine_id is not None else None
        if chain is not None and clone_root is not None:
            clone = clone_root / f"state-{request.step_seq:04d}"
            copy = child_repo.copies_objects(
                config_model.Config.model_validate(resolved.overlay), resolved.isolation
            )
            try:
                clone_at_machine_chain(cwd, clone, chain, copy_objects=copy)
            except (child_repo.ChildRepoError, errors.GitError) as exc:
                return salvaged(f"error: clone for machine {machine_id!r} failed: {exc}")
        workdir = clone or cwd
        payload = MachineAgentRequest(
            # `cwd` stays the checkout: config and memory load from it; `root` is the work.
            cwd=cwd,
            root=workdir,
            overlay=resolved.overlay,
            setting_origins=resolved.setting_origins,
            isolation=resolved.isolation,
            transcript_dir=transcript_dir,
            events_log=events_log,
            # The clone's copy of the bundle is protected too, though the origin's executes.
            protect_paths=tuple(
                workdir / p.relative_to(cwd) if clone is not None and p.is_relative_to(cwd) else p
                for p in protect_paths
            ),
            shared_writes=shared_writes,
            commit_identity=commit_identity,
            request=request,
        )
        with tempfile.TemporaryDirectory(prefix="agent6-machine-agent-") as td:
            req_file = pathlib.Path(td) / "request.json"
            out_file = pathlib.Path(td) / "result.json"
            req_file.write_text(payload.model_dump_json(), encoding="utf-8")
            argv = [
                sys.executable,
                # -P keeps the workspace off sys.path, so a planted `agent6/` cannot shadow.
                "-P",
                "-m",
                "agent6.ui.cli.machine_agent",
                str(req_file),
                str(out_file),
            ]
            # An own process group so the timeout kill takes the jail children too; PDEATHSIG
            # so the tree dies with the supervisor. The preexec hook is async-signal-minimal.
            try:
                proc = subprocess.Popen(
                    argv,
                    start_new_session=True,
                    env=host_path.agent6_env() | {"AGENT6_CHILD": "1"},
                    preexec_fn=jail_launcher.die_with_parent(os.getpid()),  # noqa: PLW1509
                )
            except OSError as exc:
                result = salvaged(f"error: machine agent failed to start: {exc}")
            else:
                try:
                    proc.wait(timeout=request.timeout_s)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        # By pid: the unreaped leader's pgid cannot have been recycled.
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    result = salvaged("timeout")
                else:
                    if proc.returncode != 0 or not out_file.is_file():
                        result = salvaged("error")
                    else:
                        try:
                            result = contracts.AgentExecResult.model_validate_json(
                                out_file.read_bytes()
                            )
                        except (OSError, pydantic.ValidationError):
                            # A malformed result file counts as missing.
                            result = salvaged("error")
        if clone is not None and chain is not None and machine_id is not None:
            result = _import_machine_clone(
                cwd,
                clone,
                chain,
                ref_read.machine_branch_for(machine_id),
                result,
                resolved,
                shared_writes,
            )
        return result

    return run_agent


def clone_at_machine_chain(
    origin: pathlib.Path, dest: pathlib.Path, chain_ref: str, *, copy_objects: bool = True
) -> None:
    """Make a fresh clone checked out at the machine chain's tip.

    A clone copies branches, not `refs/agent6/*`, so the chain ref is fetched in;
    with no chain yet the clone's own HEAD is the start.

    Args:
        origin: The repository to clone.
        dest: Where the clone goes; an existing one is replaced.
        chain_ref: The machine's chain ref.
        copy_objects: Whether the clone copies the repository's object files
            (`harness.parallel.repo.copies_objects`).

    Raises:
        ChildRepoError: The clone failed.
        GitError: The fetch or checkout failed.
    """
    if dest.exists():
        git_jail.close_checkout(dest)
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    child_repo.clone_worktree(origin, dest, copy_objects=copy_objects)
    tip = ref_read.chain_tip(origin, chain_ref)
    if tip is not None:
        # No sender: the checkout's `.git` access record decides where its side runs.
        worktree_ops.fetch_branch(dest, origin, f"{chain_ref}:{chain_ref}", sender=None)
        worktree_ops.checkout_detached(dest, tip)


def _import_machine_clone(
    origin: pathlib.Path,
    clone: pathlib.Path,
    chain_ref: str,
    branch: str,
    result: contracts.AgentExecResult,
    state: StateOverlay,
    shared_writes: tuple[pathlib.Path, ...],
) -> contracts.AgentExecResult:
    """Import the state's commits into the origin on every outcome, then drop the clone.

    Serial states make both ref updates fast-forwards. An import failure keeps the
    clone, the only copy, and routes the state as failed with no payload. The clone's side
    of each fetch runs under the jail the state's commands ran under.

    Args:
        origin: The repository that receives the commits.
        clone: The state's clone.
        chain_ref: The machine's chain ref.
        branch: The visible machine branch.
        result: The state's result.
        state: The config and isolation level the state ran under.
        shared_writes: The regions any state of the machine may write.

    Returns:
        The result, or a failed one when the import failed.
    """
    advanced = ref_read.chain_tip(clone, chain_ref)
    if advanced is None or advanced == ref_read.chain_tip(origin, chain_ref):
        drop_clone(clone)
        return result
    try:
        cfg = config_model.Config.model_validate(state.overlay)
        sender = tools_policy.jail_policy(
            clone,
            cfg,
            state.isolation,
            (),
            grants=tools_policy.resolve_grants(cfg, clone, shared_writes=shared_writes),
        )
        worktree_ops.fetch_branch(origin, clone, f"{chain_ref}:{chain_ref}", sender=sender)
        worktree_ops.fetch_branch(origin, clone, f"{chain_ref}:refs/heads/{branch}", sender=sender)
    except (errors.GitError, jail_launcher.JailUnavailableError) as exc:
        return result.model_copy(
            update={"reason": f"import of machine work failed: {exc}", "payload": None}
        )
    drop_clone(clone)
    return result


def drop_clone(clone: pathlib.Path) -> None:
    """Remove a state's clone, its jail home and its git exposure record.

    Args:
        clone: The checkout to discard.
    """
    git_jail.close_checkout(clone)
    shutil.rmtree(clone, ignore_errors=True)
    shutil.rmtree(paths.jail_cache_home(clone), ignore_errors=True)
    if not clone.exists(follow_symlinks=False):
        record = paths.git_exposure_record(clone)
        record.unlink(missing_ok=True)
        # Other state under this checkout id does not belong to the clone cleanup.
        with contextlib.suppress(OSError):
            record.parent.rmdir()
