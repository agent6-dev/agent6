# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Hold what an execution builds from its driver: the role, model and effort the session runs."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from agent6 import child_records, kinds, media
from agent6.config import harness_config
from agent6.config import model as config_model
from agent6.harness import provider_call, run_chain, run_checkpoint
from agent6.harness.compaction import driver as compaction_driver
from agent6.harness.compaction import strategy
from agent6.harness.compaction import window as compaction_window
from agent6.harness.verify import gate as verify_gate
from agent6.models import registry as models_registry
from agent6.providers import provider_calls
from agent6.sessions import journal

if TYPE_CHECKING:
    from agent6.harness import loop


class PickRefusedError(Exception):
    """A pick of the model or the effort was refused: the execution keeps its driver."""


@dataclasses.dataclass(frozen=True, slots=True)
class DriverParts:
    """Hold the parts of one execution that depend on its driver.

    Attributes:
        config: The effective config.
        provider: The model provider the worker's calls go to.
        call: The worker call's knobs: retries, temperature, output caps.
        caller: The retrying caller of `provider`.
        chain: The run's commit chain; the trailer of its commits names the model.
        checkpoints: The per-turn commit writer.
        media_input: The driving route and the media it takes.
        context_window: The driving model's window for the worker's budget line; None when it
            is unknown, and in a bounded conversation.
        compaction: The compaction tiers' thresholds, the tail kept, the summarizer.
        compactor: The in-process compaction strategy.
        driver: The settings of the role the session runs.
        gate: The verify gate over the config's command.
        web_search: Whether the worker's own turns offer the provider's hosted web search;
            a summary call never does.
        settings: The non-default settings written at each execution start.
        child_spawner: The executor that starts children under this config; None refuses
            dispatch.
    """

    config: config_model.Config
    provider: provider_calls.Provider
    call: provider_call.CallSettings
    caller: provider_call.ProviderCaller
    chain: run_chain.RunChain
    checkpoints: run_checkpoint.Checkpoints
    media_input: media.InputCapabilities
    context_window: int | None
    compaction: compaction_window.CompactionSettings
    compactor: strategy.Strategy
    driver: harness_config.RoleModel
    gate: verify_gate.VerifyGate
    web_search: bool
    settings: tuple[journal.SettingObservation, ...]
    child_spawner: child_records.GroupChildSpawner | None


def assemble(
    harness: loop.Harness,
    *,
    config: config_model.Config,
    provider: provider_calls.Provider,
    chain: run_chain.RunChain,
    call: provider_call.CallSettings | None = None,
    compaction: compaction_window.CompactionSettings | None = None,
    compactor: strategy.Strategy | None = None,
    media_input: media.InputCapabilities | None = None,
    web_search: bool = False,
    settings: tuple[journal.SettingObservation, ...] = (),
    child_spawner: child_records.GroupChildSpawner | None = None,
) -> DriverParts:
    """Return the parts of a harness's execution over what a config resolved to.

    Args:
        harness: The harness the parts serve, which supplies the log, the journal, the
            dispatcher and the operator's stop.
        config: The effective config.
        provider: The model provider the worker's calls go to.
        chain: The run's commit chain.
        call: The worker call's knobs; None for the defaults.
        compaction: The compaction settings; None for the defaults.
        compactor: The compaction strategy; None for the built-in one of the route.
        media_input: The driving route and the media it takes; None for an unknown route.
        web_search: Whether the worker's own turns offer the provider's hosted web search.
        settings: The non-default settings written at each execution start.
        child_spawner: The executor that starts children under this config; None for the one
            the front-end injected.

    Returns:
        The parts.
    """
    call = call or provider_call.CallSettings()
    compaction = compaction or compaction_window.CompactionSettings()
    media_input = media_input or media.InputCapabilities()
    role = kinds.session_kind(harness.mode).role
    driver = config.models.effective(role)
    route = media_input.route
    verify = config.harness.verify
    return DriverParts(
        config=config,
        provider=provider,
        call=call,
        caller=provider_call.ProviderCaller(
            provider=provider,
            retry_count=call.retry_count,
            retry_delay_s=call.retry_delay_s,
            retry_max_delay_s=call.retry_max_delay_s,
            temperature=call.temperature,
            should_abort=harness.bridge.stop_now,
            should_interrupt=harness.bridge.should_interrupt,
            log=harness.log,
            emit=harness.emit,
            counter=harness.calls,
        ),
        chain=chain,
        checkpoints=run_checkpoint.Checkpoints(
            chain=chain,
            style=config.git.commit.checkpoint_message,
            enabled=harness.mode == "run",
            provider=provider,
            log=harness.log,
            emit=harness.emit,
        ),
        media_input=media_input,
        context_window=(
            None
            if harness.contract is not None or not route.model
            else models_registry.context_window(
                route.provider, config.providers.get(route.provider), route.model
            )
        ),
        compaction=compaction,
        compactor=compactor or compaction_driver.default_strategy(compaction.endpoint),
        driver=driver,
        gate=verify_gate.VerifyGate(
            store=harness.output_store,
            configured=() if verify.command == "auto" else tuple(verify.command),
            when=driver.verify,
            role=config.models.driver_role(role),
            at_start=verify.at_start,
            retries=verify.retries,
            timeout_s=verify.timeout_s,
            # `[]` pins gatelessness; `auto` or a command leaves mid-run adoption on.
            infer=verify.command != (),
            hide=config.sandbox.hide_paths,
            mode=harness.mode,
            chain=chain,
            dispatcher=harness.dispatcher,
            log=harness.log,
            emit=harness.emit,
        ),
        web_search=web_search,
        settings=settings,
        child_spawner=(
            child_spawner if child_spawner is not None else harness.bridge.child_spawner
        ),
    )
