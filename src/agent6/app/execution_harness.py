# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build the shared harness from the inputs of a fresh or resumed execution."""

from __future__ import annotations

import dataclasses
import functools
import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, get_args

from agent6 import kinds
from agent6.app import frontend as app_frontend
from agent6.app import (
    preflight,
    role_providers,
    stamps,
)
from agent6.app import reporter as app_reporter
from agent6.app.parallel import child_results
from agent6.app.parallel import children as app_children
from agent6.app.parallel import launch as child_launch
from agent6.app.parallel import resume as child_resume
from agent6.app.review import actions as review_actions
from agent6.app.review import directive as review_directive
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import layer_data, validation
from agent6.config import model as config_model
from agent6.harness import driver_parts, loop, operator_bridge, run_chain
from agent6.harness.compaction import window as compaction_window
from agent6.harness.review import gate as review_gate
from agent6.models import validate
from agent6.providers import provider_calls, provider_types
from agent6.sessions import (
    event_log,
    ipc,
    ipc_requests,
    ipc_steer,
    journal,
    journal_context,
    journal_types,
)
from agent6.sessions import layout as sessions_layout
from agent6.sessions import manifest as sessions_manifest
from agent6.vcs import commit_message
from agent6.viewmodel import execution_settings, policy, transcript_text

if TYPE_CHECKING:
    from agent6.app import execution


def headless_marker(event: dict[str, Any], *, log: Callable[[str], None]) -> None:
    """Print warnings, AGENTS.md loads and child activity through the run's text log.

    Args:
        event: One journal event.
        log: The run's text logger.
    """
    listed = event.get("type") in (
        "agents_md.loaded",
        "compact.cold_start",
        "compact.refused",
        "compact.too_long",
        "directive.refused",
        "driver.set",
        "git.errors",
        "jail.degraded",
        "pack.quarantined",
        "parallel.child_activity",
        "parallel.child_continued",
        "parallel.child_merged",
        "parallel.returned",
        "verify.resolved",
        "verify.scoped",
        "verify.swapped",
    ) or (event.get("type") == "compact.summarize.done" and event.get("reason") == "too_long")
    # A builder returns None for a row that is no line, such as the gate of a start.
    if listed and (body := transcript_text.MARKER_BODIES[event["type"]](event)) is not None:
        log(f"[agent6] {body}")


def start_header(
    event: dict[str, Any],
    *,
    session_dir: pathlib.Path,
    settings: tuple[journal.SettingObservation, ...],
    mode: kinds.LoopMode,
    log: Callable[[str], None],
) -> None:
    """Print an execution's settings, sandbox facts and gate when it starts.

    Args:
        event: One journal event.
        session_dir: The session directory.
        settings: The settings this execution runs under.
        mode: The session mode; an ask has no gate to name.
        log: Where the line goes.
    """
    if event.get("type") not in journal_types.SESSION_START_EVENTS:
        return
    facts = policy.session_policy(session_dir)
    own = execution_settings.summary(settings, kinds.session_kind(mode).role)
    parts = [own, *facts.sandbox_facts]
    if mode != "ask":
        parts.append(facts.gate())
    if line := " · ".join(p for p in parts if p):
        log(line)


def build_driver_parts(
    wf: loop.Harness,
    *,
    cfg: config_model.Config,
    role: kinds.BuiltinRole,
    provider: provider_calls.Provider,
    helper: provider_calls.Provider | None,
    chain: run_chain.RunChain,
    settings: tuple[journal.SettingObservation, ...],
    web_search: bool,
    spawner: app_children.GroupSpawner | None,
    log: Callable[[str], None],
) -> driver_parts.DriverParts:
    """Build what an execution builds from its driver: the one place a config becomes them.

    Args:
        wf: The harness the parts serve.
        cfg: The config, its driver standing in the place of the mode's own role.
        role: The role that drives the session's mode.
        provider: The driver's provider client.
        helper: The summarizer's provider, when one is configured.
        chain: The execution's chain, without the identity its commits carry.
        settings: The settings the execution runs under.
        web_search: Whether the worker's own turns offer the provider's hosted web search.
        spawner: The execution's child spawner, or None.
        log: Receives the compaction thresholds chosen for the model.

    Returns:
        The parts.
    """
    rm = cfg.models.resolve(role)
    thresholds = role_providers.resolve_compaction_thresholds(cfg, rm, log=log)
    return driver_parts.assemble(
        wf,
        config=cfg,
        provider=provider,
        chain=dataclasses.replace(
            chain,
            identity=run_chain.commit_identity(
                cfg.git.commit,
                commit_message.render_commit_trailer(
                    cfg.git.commit.trailer, models=(cfg.models.effective(role).model,)
                ),
            ),
        ),
        call=role_providers._call_settings(cfg, role),
        compaction=compaction_window.CompactionSettings(
            cold_start=cfg.compaction.cold_start,
            drop_at_chars=thresholds.drop_at_chars,
            summarize_at_chars=thresholds.summarize_at_chars,
            limits_from=thresholds.limits_from,
            window=thresholds.window,
            tool_result_cap=session_runtime.tool_result_cap(cfg, role),
            keep_recent_chars=cfg.compaction.keep_recent_chars,
            keep_operator_messages=cfg.compaction.keep_operator_messages,
            keep_recent_turns=cfg.compaction.keep_recent_turns,
            keep_thinking_turns=cfg.compaction.keep_thinking_turns,
            elision_gists=cfg.compaction.elision_gists,
            summary_max_tokens=cfg.compaction.summary_max_tokens,
            summarizer=cfg.compaction.summarizer,
            helper=helper,
            helper_temperature=role_providers.role_temperature(cfg, "helper"),
            helper_context_tokens=role_providers.helper_context_window(cfg),
            endpoint=role_providers.endpoint_compaction(cfg, rm),
            idle=role_providers.idle_compaction(cfg, rm),
        ),
        media_input=role_providers.input_capabilities(cfg, rm),
        web_search=web_search,
        settings=settings,
        child_spawner=spawner.under(cfg) if spawner is not None else None,
    )


@dataclasses.dataclass(slots=True)
class DriverChange:
    """Build the parts of a picked driver, as a stop and a resume with the pick as flags would.

    Attributes:
        session_dir: The session directory, whose manifest records the present driver.
        mode: The session mode.
        role: The role that drives the session's mode.
        isolation: The resolved isolation level.
        effective: The origins of the present config's values; a change replaces them.
        session: The execution's providers.
        chain: The execution's chain, without the identity its commits carry.
        mcp_settings: The editor's MCP transports, without connection details.
        spawner: The execution's child spawner, or None.
        log: The loop's logger.
        reporter: Receives the notes and warnings of the checks.
        announced_plans: The plan routes announced since this execution started.
    """

    session_dir: pathlib.Path
    mode: kinds.LoopMode
    role: kinds.BuiltinRole
    isolation: kinds.IsolationLevel
    effective: layer_data.EffectiveConfig | None
    session: session_runtime.SessionProviders
    chain: run_chain.RunChain
    mcp_settings: tuple[journal.SettingObservation, ...]
    spawner: app_children.GroupSpawner | None
    log: Callable[[str], None]
    reporter: app_reporter.Reporter
    announced_plans: set[kinds.ModelRoute]

    def __call__(
        self, wf: loop.Harness, pick: ipc_requests.DriverPick
    ) -> driver_parts.DriverParts | None:
        """Apply a pick to the config this execution loaded, check it and build its parts.

        Args:
            wf: The harness whose driver the pick changes.
            pick: The model, the effort or both.

        Returns:
            The parts of the picked driver; None when it equals the present one.

        Raises:
            PickRefusedError: A check that a start runs on a pick refused, or the parts could
                not be built; the reason is the start's.
        """
        own, cfg = self.role, wf.parts.config
        picked = self._picked(cfg, pick)
        if _driver(picked, own) == _driver(cfg, own):
            return None
        self._check(picked, pick)
        effective = self.effective
        if effective is not None:
            kept = {
                leaf: source
                for leaf, source in effective.applied_sources.items()
                if not leaf.startswith(f"models.{own}.")
            }
            effective = dataclasses.replace(
                effective,
                config=effective.config.model_copy(update={"models": picked.config.models}),
                applied_sources=kept | picked.sources,
                effort_source=picked.effort_source,
            )
        new = picked.config
        try:
            client = self.session.driver_client(new)
        except provider_types.ProviderError as exc:
            raise driver_parts.PickRefusedError(str(exc)) from exc
        try:
            parts = build_driver_parts(
                wf,
                cfg=new,
                role=own,
                provider=client,
                helper=self.session.summarizer_provider,
                chain=self.chain,
                settings=execution_settings.observations(new, effective) + self.mcp_settings,
                web_search=new.offers_web_search(self.mode),
                spawner=self.spawner,
                log=self.log,
            )
        except (provider_types.ProviderError, validation.ConfigError, OSError, ValueError) as exc:
            provider_calls.close_provider(client)
            raise driver_parts.PickRefusedError(str(exc)) from exc
        # The teardown closes the client the harness holds then.
        self.session.changed.append(client)
        self.effective = effective
        return parts

    def record(self, wf: loop.Harness) -> None:
        """Stamp the manifest with the driver the harness holds, as a resume stamps it.

        Args:
            wf: The harness, after a change of its driver.
        """
        effective = self.effective
        stamps.stamp_execution(
            self.session_dir,
            wf.parts.config,
            self.mode,
            self.isolation,
            config_sources=effective.roster_sources if effective is not None else None,
            effort_source=effective.effort_source if effective is not None else "",
            review_requested=bool(self.session.reviewers),
        )

    def _picked(self, cfg: config_model.Config, pick: ipc_requests.DriverPick) -> _Picked:
        """Return the config a pick gives, by the function a resume applies its flags with.

        Args:
            cfg: The present config.
            pick: The model, the effort or both.

        Returns:
            The config, and what set the keys of its driving role.

        Raises:
            PickRefusedError: The selector, the effort or the role's temperature is refused.
        """
        own, effective = self.role, self.effective
        efforts: tuple[kinds.EffortPick, ...] = get_args(kinds.EffortPick)
        effort = next((word for word in efforts if word == pick.effort), None)
        if pick.effort and effort is None:
            raise driver_parts.PickRefusedError(
                f"{pick.effort!r}: not an effort (one of {', '.join(efforts)})"
            )
        loaded = effective.undriven if effective is not None else None
        try:
            # The record of the driver, which a resume without `--model` reads too.
            present = sessions_manifest.read_manifest(self.session_dir).recorded_driver
            driven, sources, effort_source = session_setup.with_driver(
                cfg.model_copy(update={"models": (loaded or cfg).models}),
                own,
                child_launch.read(),
                pick.model or present,
                effort,
            )
            config = cfg.model_copy(update={"models": driven.models})
            config.require_runnable(own)
        except (validation.ConfigError, sessions_manifest.ManifestError) as exc:
            raise driver_parts.PickRefusedError(str(exc)) from exc
        flag = session_setup.route_text(pick.model or present)
        return _Picked(config, sources, effort_source, flag)

    def _check(self, picked: _Picked, pick: ipc_requests.DriverPick) -> None:
        """Run the checks a start runs on its route, its model id and its budget.

        Args:
            picked: The config with the pick applied.
            pick: The model, the effort or both.

        Raises:
            PickRefusedError: A provider lacks its key, the provider does not list the model or
                refuses its id, or the budget does not admit it.
        """
        cfg, own = picked.config, self.role
        if (missing := session_setup.check_provider_keys(cfg)) is not None:
            raise driver_parts.PickRefusedError(missing)
        verdict = validate.validate_configured_model(cfg, own)
        if verdict.refused:
            raise driver_parts.PickRefusedError(
                validate.flag_model_refusal(verdict, cfg, own, picked.flag)
                if picked.flag
                else validate.configured_model_refusal(verdict, cfg, own)
            )
        if verdict.warned:
            self.reporter.warn(validate.warning_message(verdict))
        now = cfg.models.effective(own)
        if (
            "/" in pick.model
            and pick.model not in cfg.models.roles
            and (
                refusal := role_providers.model_id_refusal(
                    cfg, kinds.ModelRoute(now.provider, now.model)
                )
            )
        ):
            raise driver_parts.PickRefusedError(refusal)
        unpaid = preflight.budget_preflight(
            cfg, reporter=self.reporter, announced_plans=self.announced_plans
        )
        if unpaid is not None:
            raise driver_parts.PickRefusedError(unpaid)
        preflight.note_unpriced_search(cfg, self.mode, reporter=self.reporter)


@dataclasses.dataclass(frozen=True, slots=True)
class _Picked:
    """A config with a pick applied.

    Attributes:
        config: The config.
        sources: What set each key of the driving role that its own layers did not.
        effort_source: What set the driver's effort; "" for the key of its role.
        flag: The `provider/model` that a refusal of the model names; "" for a role's own.
    """

    config: config_model.Config
    sources: dict[str, str]
    effort_source: str
    flag: str


def _driver(
    picked: _Picked | config_model.Config, own: kinds.BuiltinRole
) -> tuple[str, str, str, kinds.EffortLevel | None]:
    """Return the role, the provider, the model and the effort that drive a config."""
    cfg = picked.config if isinstance(picked, _Picked) else picked
    now = cfg.models.effective(own)
    return cfg.models.driver_role(own), now.provider, now.model, now.level


def build_harness(
    cfg: config_model.Config,
    layout: sessions_layout.SessionLayout,
    inputs: execution.ExecutionInputs,
    *,
    session: session_runtime.SessionProviders,
    tools: session_runtime.SessionTools,
    mcp_settings: tuple[journal.SettingObservation, ...],
    steer_state: app_frontend.SteerHooks,
    spawner: app_children.GroupSpawner | None,
    after_auto_commit: Callable[[int, str], kinds.AutoCommitDirective],
    undo_outcome: list[tuple[str, str]],
    chain: run_chain.RunChain,
    loop_log: Callable[[str], None],
    console_stream: bool,
    events: event_log.EventSink,
    reporter: app_reporter.Reporter,
    cwd: pathlib.Path,
    state_dir: pathlib.Path,
    from_next_prompt: bool = False,
) -> loop.Harness:
    """Wire the Harness an execution drives: the one place a fresh and a resumed one meet.

    Args:
        cfg: The config the tools resolved.
        layout: The session's directory layout.
        inputs: What the lifecycle hands the body.
        session: The run's providers.
        tools: The curator and dispatcher pair.
        mcp_settings: The editor's MCP transports, without connection details.
        steer_state: The steer state the bridge polls.
        spawner: The dispatch spawner, or None.
        after_auto_commit: The hook a `run -i` calls after each commit.
        undo_outcome: Takes each `/undo` fork's outcome, for the end block.
        chain: The execution's chain, without the identity its commits carry.
        loop_log: The loop's logger.
        console_stream: Whether a console view prints the run's markers.
        events: The run's event sink.
        reporter: The output channels.
        cwd: The workspace.
        state_dir: The repo's state directory.
        from_next_prompt: Whether the terminal command already printed its start lines.

    Returns:
        The harness.
    """
    mode, role = inputs.mode, inputs.role

    def undo_forker() -> tuple[str, str] | str:
        """Return the `/undo` fork's outcome, kept for the end block.

        Returns:
            The fork's id and the text taken back, or the reason it refused.
        """
        got = inputs.undo_forker()
        if not isinstance(got, str):
            undo_outcome.append(got)
        return got

    def steer_requested() -> bool:
        review_actions.drain(events, execution_id=wf.execution_id, resume_steer=inputs.resume_steer)
        ipc_steer.promote_queued_steer(layout.session_dir)
        return steer_state.requested()

    def refuse_context(reason: str) -> None:
        events.emit(journal_context.CompactRefused(reason=reason))

    @functools.cache
    def requested_panel() -> review_gate.ReviewSettings:
        """Return the panel resolved when the worker accepts its first review steer."""
        session.reviewers.extend(role_providers.resolve_reviewers(cfg))
        merger = session.repeat_client() if session.repeat_client is not None else None
        if merger is not None:
            session.changed.append(merger)
        change.record(wf)
        return dataclasses.replace(
            wf.review, reviewers=tuple(session.reviewers), repeat_provider=merger, on_request=None
        )

    launch = child_launch.read()
    authority = child_launch.dispatch_authority(
        cfg, mode=mode, session_id=inputs.session_id, root=cwd
    )
    settings = execution_settings.observations(cfg, inputs.effective) + mcp_settings
    change = DriverChange(
        session_dir=layout.session_dir,
        mode=mode,
        role=role,
        isolation=inputs.isolation,
        effective=inputs.effective,
        session=session,
        chain=chain,
        mcp_settings=mcp_settings,
        spawner=spawner,
        log=loop_log,
        reporter=reporter,
        announced_plans=set(inputs.announced_plans),
    )
    if not inputs.tui_enabled and not from_next_prompt:
        events.subscribe(
            functools.partial(
                start_header,
                session_dir=layout.session_dir,
                settings=settings,
                mode=mode,
                log=loop_log if console_stream else reporter.note,
            )
        )
    wf = loop.Harness(
        build_parts=functools.partial(
            build_driver_parts,
            cfg=cfg,
            role=role,
            provider=session.provider,
            helper=session.summarizer_provider,
            chain=chain,
            settings=settings,
            web_search=cfg.offers_web_search(mode),
            spawner=spawner,
            log=loop_log,
        ),
        task_source=launch.task_source if launch is not None else "operator",
        is_child=launch is not None,
        ancestors=launch.ancestors if launch is not None else (),
        sibling_notice=launch.sibling_notice if launch is not None else "",
        saved_notice=launch.saved_notice if launch is not None else "",
        parent_may_answer=launch is not None and launch.parent_answers,
        base_rules=inputs.base_rules,
        review_target=inputs.review_target,
        standing_goal=inputs.standing_goal,
        interactive=inputs.interactive and mode == "run",
        initial_pins=inputs.pins,
        task_images=inputs.task_images,
        max_turns=cfg.harness.max_turns,
        dispatcher=tools.dispatcher,
        prompts=inputs.prompts,
        logger=loop_log,
        events=events,
        curator=tools.curator,
        bridge=operator_bridge.OperatorBridge(
            steer_requested=steer_requested,
            steer_clear=steer_state.clear,
            steer_prompt=steer_state.prompt,
            steer_reset=steer_state.reset_stage,
            compact_requested=lambda: ipc.read_compact_request(
                layout.session_dir, refuse=refuse_context
            ),
            compact_clear=lambda: ipc.clear_compact_request(layout.session_dir),
            clear_requested=lambda: ipc.clear_requested(layout.session_dir),
            take_clear=lambda: ipc.take_clear_request(layout.session_dir, refuse=refuse_context),
            stop=tools.dispatcher.stop,
            should_interrupt=steer_state.interrupt,
            take_requests=lambda: ipc_requests.drain_requests(layout.session_dir),
            take_pick=lambda: ipc_requests.take_driver_pick(layout.session_dir),
            change_driver=change,
            record_driver=change.record,
            after_auto_commit=after_auto_commit,
            undo_forker=undo_forker,
            review_preparer=functools.partial(
                review_directive.live, root=cwd, hide=cfg.sandbox.hide_paths
            ),
            child_authority=authority,
            child_spawner=spawner,
            child_continue_error=functools.partial(
                child_resume.continue_error,
                cfg=cfg,
                origin=cwd,
                record_state=layout.state_dir,
                parent=inputs.session_id,
            ),
            child_recoverer=child_results.build_child_recoverer(
                cfg, cwd, layout.state_dir, mode=mode, reporter=reporter
            ),
            rank_recorder=child_results.build_rank_recorder(
                cwd,
                layout.state_dir,
                parent_dir=layout.session_dir,
                events=events,
                reporter=reporter,
            )
            if mode == "run"
            else None,
        ),
        budget=session.budget,
        state_dir=state_dir,
        resume_state_path=inputs.resume_state_path,
        operator_edits=inputs.operator_edits,
        merged_in=inputs.merged_in,
        mode=mode,
        contract=inputs.contract,
        opening=inputs.opening,
        plan_output_path=(layout.session_dir / "plan.md" if mode == "plan" else None),
        review=review_gate.ReviewSettings(
            when=cfg.review.when,
            interval_turns=cfg.review.interval_turns,
            reviewers=tuple(session.reviewers),
            repeat_provider=session.repeat_provider if cfg.review.merge_repeats else None,
            on_request=requested_panel if authority.panels and not session.reviewers else None,
            block_on=cfg.review.block_on,
            min_blocking_models=cfg.review.min_blocking_models,
            max_rejections=cfg.review.max_rejections,
            min_remaining_budget_fraction=cfg.review.min_remaining_budget_fraction,
            concurrency=cfg.review.concurrency,
            max_turns=cfg.review.max_turns,
        ),
    )
    return wf
