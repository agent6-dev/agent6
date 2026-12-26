# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Run the agent loop: one system prompt, one model driving tool calls, a harness around it.

The harness bounds the loop (jail, budget, verify timeout, turn cap) and records it (events,
the task graph, per-turn commits of every tree a verify certified). The heuristics that nudge or
end a run are advisor functions (`guards`, `metric_rules`, `quiet_turns`) and finish gates
(`finish_gates`), run in a declared order; `loop_advice` applies their answers. The review panel
gates checkpoints and never steers.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from agent6 import budget as agent6_budget
from agent6 import (
    directive,
    kinds,
    media,
    operator_input,
    review_records,
    task_text,
    terminal,
)
from agent6.config import harness_config
from agent6.config import model as config_model
from agent6.graph import curator as graph_curator
from agent6.harness import (
    loop_conversation,
    loop_drive,
    loop_opening,
    loop_resume,
    loop_snapshot,
    loop_state,
    loop_steer,
    metric_sampler,
    operator_bridge,
    provider_call,
    result_fit,
    run_chain,
    run_checkpoint,
    toolset,
)
from agent6.harness.compaction import driver as compaction_driver
from agent6.harness.compaction import strategy
from agent6.harness.compaction import window as compaction_window
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.parallel import rank as parallel_rank
from agent6.harness.parallel import work as child_work
from agent6.harness.review import gate as harness_review_gate
from agent6.harness.tasks import operator_tasks as harness_operator_tasks
from agent6.harness.tasks import standing as harness_standing_goal
from agent6.harness.verify import gate as verify_gate
from agent6.models import registry as models_registry
from agent6.prompts import notices
from agent6.providers import provider_calls, provider_types
from agent6.sessions import ipc_steer, journal, journal_gates
from agent6.tools import dispatch, operator_prompts
from agent6.vcs.git import commit_data

if TYPE_CHECKING:
    from agent6.sessions import event_log


def _first_eight(paths: Sequence[str]) -> str:
    """Return the first eight paths, then how many more there are."""
    shown = [terminal.printable_name(p) for p in paths[:8]]
    more = len(paths) - len(shown)
    return ", ".join(shown) + (f", +{more} more" if more else "")


@dataclasses.dataclass
class Harness:
    """Drive one execution of the agent loop over a session.

    The model decides everything through tool calls in one loop: when to read, edit, verify,
    measure and stop. The harness keeps the loop bounded and observable.

    Attributes:
        chain: The run's commit chain: the repository root, the per-turn commits, the worktree.
        config: The effective config.
        provider: The model provider the worker calls go to.
        dispatcher: The tool dispatcher.
        logger: Where log lines go.
        events: The run's event sink; None emits nothing.
        curator: The task graph; None runs without task persistence (bench and one-off runs).
        budget: The budget tracker the provider shares; None degrades the metric plateau rule
            to fixed counts.
        state_dir: The per-repo state dir for memory and rulings; None when memory is off.
        max_turns: The cap on turns for this execution (-1 unbounded); a resumed
            execution re-arms it.
        finish_validator: A machine state's finish contract, returning the problems with a
            finish_session payload; None leaves finishes ungated.
        bridge: What the operator can do to the run, as the front-end injects it.
        task_source: Who supplied the initial task.
        is_child: Another run started this one.
        ancestors: The executions above this one, as its start row names them.
        sibling_notice: The other children as the parent saw them at launch.
        saved_notice: The commit the parent holds for a continued child, from its launch file.
        parent_may_answer: The launch file says the parent's model answers `ask_user`.
        settings: The non-default settings written at each execution start.
        call: The worker call's knobs: retries, temperature, output caps.
        compactor: The in-process compaction strategy.
        compaction: The compaction tiers' thresholds, the tail kept, the summarizer.
        review: The in-loop review panel's trigger, reviewers and decision rule.
        initial_pins: Pins seeded before the first turn (a child inherits the parent's);
            fresh runs only, a resume restores pins from the snapshot.
        resume_state_path: Where the provider-agnostic resume snapshot is written before
            every model call; None writes none.
        merged_in: A branch merged into the run's chain before this execution, with the
            paths its conflict markers wait in; the model hears it at its first turn.
        operator_edits: The paths the operator changed between executions and left in the
            tree; a resumed execution names them to the model before its first call.
        standing_goal: The operator's `run --standing` goal, seeded under the root; "" is none.
        review_target: A `/review` session's comparison and its diff; the panel sits on it
            once as the session starts, so the Findings card reads the reviewed branch.
        base_rules: A review session's base-tree AGENTS.md, which binds it in place of the
            checkout's; None outside a review.
        interactive: An operator is watching and can steer live, so a quiet turn parks for a
            steer instead of ending.
        web_search: Whether the worker's own turns offer the provider's hosted web search;
            a summary call never does.
        mode: The mode; `plan` uses the planning prompt and tool list, never auto-commits,
            and writes `plan_markdown` to `plan_output_path` on finish_planning.
        plan_output_path: Where a plan is written; required when `mode="plan"`.
        contract: The bounded conversation a `reviewer` session drives in place of a
            worker's: its own system prompt and opening, a call ceiling told on every turn,
            no gates, no advisors; None for the worker's execution.
        opening: The dispatch a fresh run makes in place of its first model call, merged by
            rank: `run --parallel`'s spec and task. The run ends after the dispatch completes.
            None for a run that opens with the model.
        turns_reached: The turn being driven, 0 before the loop starts; the app's
            interrupt fallbacks read it for a truthful `session.stop`.
    """

    chain: run_chain.RunChain
    config: config_model.Config
    provider: provider_calls.Provider
    dispatcher: dispatch.ToolDispatcher
    logger: Callable[[str], None] = dataclasses.field(default=print)
    events: event_log.EventSink | None = None
    task_source: loop_conversation.TaskSource = "operator"
    is_child: bool = False
    ancestors: tuple[journal.ExecutionRef, ...] = ()
    sibling_notice: str = ""
    saved_notice: str = ""
    parent_may_answer: bool = False
    settings: tuple[journal.SettingObservation, ...] = ()
    curator: graph_curator.GraphCurator | None = None
    budget: agent6_budget.BudgetTracker | None = None
    state_dir: pathlib.Path | None = None
    max_turns: int = -1
    finish_validator: Callable[[dict[str, Any] | None], list[str]] | None = None
    bridge: operator_bridge.OperatorBridge = dataclasses.field(
        default_factory=operator_bridge.OperatorBridge
    )
    # The one gate to the operator: its queued questions and the presence it reads.
    prompts: operator_prompts.OperatorPrompts = dataclasses.field(
        default_factory=operator_prompts.OperatorPrompts
    )
    call: provider_call.CallSettings = dataclasses.field(default_factory=provider_call.CallSettings)
    compaction: compaction_window.CompactionSettings = dataclasses.field(
        default_factory=compaction_window.CompactionSettings
    )
    compactor: strategy.Strategy | None = None
    review: harness_review_gate.ReviewSettings = dataclasses.field(
        default_factory=harness_review_gate.ReviewSettings
    )
    media_input: media.InputCapabilities = dataclasses.field(
        default_factory=media.InputCapabilities
    )
    media_rejections: provider_call.MediaRejections = dataclasses.field(default_factory=dict)
    initial_pins: Sequence[str] = ()
    resume_state_path: pathlib.Path | None = None
    operator_edits: Sequence[str] = ()
    merged_in: commit_data.ChainMerge | None = None
    standing_goal: str = ""
    base_rules: str | None = None
    review_target: tuple[review_records.ReviewTarget, str] | None = None
    interactive: bool = False
    web_search: bool = False
    mode: kinds.LoopMode = "run"
    plan_output_path: pathlib.Path | None = None
    contract: kinds.ConversationContract | None = None
    opening: tuple[directive.Segment, ...] = ()
    # A snapshot write fault warns once, not every turn; it disables resume, never the run.
    snapshot_write_failed: bool = dataclasses.field(default=False, init=False)
    turns_reached: int = dataclasses.field(default=0, init=False)
    # What a contract's ceiling cut, for its completion record.
    contract_diagnostics: list[str] = dataclasses.field(default_factory=list, init=False)
    contract_response: provider_types.ProviderResponse | None = dataclasses.field(
        default=None, init=False
    )
    # The turn whose tools are running, for the `parallel` tool's dispatch.
    tool_turn: tuple[loop_conversation.Conversation, loop_state.LoopState, int] | None = (
        dataclasses.field(default=None, init=False)
    )

    def __post_init__(self) -> None:
        """Hand the dispatcher the run's children, which the loop owns."""
        if self.state_dir is not None and self.config.harness.memory == "off":
            self.state_dir = None
        if self.compactor is None:
            self.compactor = compaction_driver.default_strategy(self.compaction.endpoint)
        self.dispatcher.metric = None
        self.dispatcher.children = child_work.ChildWork(self)
        self.dispatcher.parent_may_answer = self.parent_may_answer

    # ---- run / resume entry --------------------------------------------------

    def run(
        self, user_task: str, *, operator_task: str | None = None
    ) -> loop_snapshot.SessionResult:
        """Drive a fresh execution of the loop to its end.

        Args:
            user_task: The task, with any seed digest or skill block prepended.
            operator_task: The words before composition; None means `user_task` is uncomposed.

        Returns:
            How the execution ended.

        Raises:
            ValueError: Plan mode with no `plan_output_path`.
        """
        self.bridge.steer_reset()  # an execution starts with no armed Ctrl-C
        if self.mode == "plan" and self.plan_output_path is None:
            raise ValueError("Harness(mode='plan') requires plan_output_path to be set")
        if operator_task is None:
            operator_task = user_task
        # The task as a front-end recorded it before it launched the run: its images and its id.
        launch = (
            ipc_steer.take_launch_input(self.session_dir, operator_task)
            if self.session_dir is not None and self.contract is None
            else operator_input.OperatorInput()
        )
        images = launch.images
        start = journal.SessionStart(
            session_id=self.session_id,
            user_task=operator_task,
            task_source=self.task_source,
            mode=self.mode,
            execution_id=self.execution_id,
            images=images,
        )
        if launch.message_id:
            # The row names a message id only when the front-end gave one.
            start = start.model_copy(update={"message_id": launch.message_id})
        loop_opening.emit_start(self, start)
        if self.mode == "run" and self.events is not None:
            self.metrics.restore(self.events.path)
        system, conversation, root_id, given = (
            loop_opening.open_task(self, user_task, images)
            if self.contract is None
            else loop_opening.open_contract(self, self.contract)
        )
        return loop_drive.drive_loop(
            self,
            system=system,
            conversation=conversation,
            tool_calls=0,
            start_turn=1,
            root_task_id=root_id,
            original_task=user_task,
            operator_task=operator_task,
            agents_md_files=given,
        )

    def resume(self, *, steer: str = "") -> loop_snapshot.SessionResult:
        """Resume a session from its snapshot and drive the new execution to its end.

        The snapshot is the one written before the last model call; the root task id is
        reattached to the dispatcher and the loop re-enters at the saved turn with the
        saved conversation. The budget tracker is fresh per execution.

        Args:
            steer: The operator's steer that started this resumed execution.

        Returns:
            How the execution ended.

        Raises:
            ResumeError: No snapshot path, or a snapshot that cannot be read.
        """
        self.bridge.steer_reset()  # an execution starts with no armed Ctrl-C
        if self.resume_state_path is None:
            raise loop_snapshot.ResumeError("resume() called but resume_state_path is None")
        loop_opening.prepare_rulings_file(self)
        unshown: list[str] = []  # told to the operator once the execution's log has opened

        def reload(ref: operator_input.ImageRef) -> kinds.MediaAttachment | str:
            """Return an operator's image from the session's attachments, or why it is gone."""
            loaded = operator_bridge.stored_image(self.session_dir, ref)
            if isinstance(loaded, str):
                unshown.append(loop_conversation.unshown_image_line(ref, loaded))
            return loaded

        try:
            snapshot = loop_snapshot.load_session_snapshot(self.resume_state_path)
            snapshot, interrupted = loop_resume.fold_interrupted_turn(self, snapshot, reload)
            conversation = loop_conversation.Conversation.from_wire(
                snapshot.messages, load_image=reload
            )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise loop_snapshot.ResumeError(
                f"failed to load resume snapshot from {self.resume_state_path}: {exc}"
            ) from exc

        # The execution's log opens with this event, so it identifies itself like session.start.
        self.task_source = snapshot.task_source
        loop_opening.emit_start(
            self,
            journal.SessionResume(
                session_id=self.session_id,
                user_task=snapshot.operator_task
                or task_text.operator_task_text(snapshot.original_task),
                steer=steer,
                mode=self.mode,
                turn=snapshot.next_turn,
                messages=len(snapshot.messages),
                execution_id=self.execution_id,
            ),
        )
        for line in unshown:
            self.steering.tell_operator(line)
        self.log(
            f"LOOP: RESUME from {self.resume_state_path} "
            f"(turn={snapshot.next_turn}, messages={len(snapshot.messages)}, "
            f"tool_calls={snapshot.tool_calls})"
        )
        if interrupted:
            self.log(
                f"LOOP: the last execution died in turn {snapshot.next_turn - 1};"
                f" not re-run: {', '.join(interrupted)}"
            )
            self.emit(
                journal.SessionResumeInterrupted(
                    turn=snapshot.next_turn - 1,
                    tools=list(interrupted),
                )
            )

        if snapshot.root_task_id is not None:
            self.dispatcher.set_run_root_node_id(snapshot.root_task_id)
            self.log(f"LOOP: DAG root task restored: {snapshot.root_task_id}")

        # The system prompt is frozen, so a gate that changed between executions is announced.
        gate = self.gate.configured
        withheld = (
            not gate
            and bool(snapshot.verify_command)
            and self.dispatcher.command_policy() == "deny"
        )
        if gate != snapshot.verify_command and not withheld:
            was = " ".join(snapshot.verify_command) or "none"
            now = " ".join(gate) or "none"
            conversation.notice(
                notices.render(
                    notices.Topic.RESUME,
                    f"This run's verify gate changed between executions: it was `{was}`,"
                    f" it is now `{now}`. The instructions above still name the old one.",
                )
            )
            self.log(f"LOOP: verify gate swapped on resume: {was} -> {now}")
            self.emit(
                journal_gates.VerifySwapped(was=list(snapshot.verify_command), now=list(gate))
            )

        if snapshot.verify_withheld and gate and self.dispatcher.command_policy() != "deny":
            # Denial resets per execution; its notice can survive even in a compacted summary.
            conversation.notice(
                notices.render(
                    notices.Topic.VERIFY,
                    "Resumed: run_verify_command is available in this execution."
                    " Any earlier notice withholding the gate"
                    " applied only to that execution. This is not a verify verdict.",
                )
            )
        if self.merged_in is not None:
            conversation.notice(loop_steer.merged_in_notice(self.merged_in))
        if self.operator_edits:
            # The model's last read of these files is stale; said before the steer that
            # started this execution, so the steer stays the operator's last word.
            names = _first_eight(self.operator_edits)
            uncommitted = self.chain.uncommitted(self.operator_edits)
            edits = "the edits"
            if len(uncommitted) < len(self.operator_edits):
                edits += f" to {_first_eight(uncommitted)}"
            left = f" and left {edits} uncommitted in the working tree" if uncommitted else ""
            conversation.notice(
                notices.render(
                    notices.Topic.RESUME,
                    f"The operator changed {names} since the last execution{left}.",
                )
            )
            self.log(f"LOOP: operator edits kept in the tree: {names}")

        return loop_drive.drive_loop(
            self,
            system=snapshot.system,
            conversation=conversation,
            tool_calls=snapshot.tool_calls,
            start_turn=snapshot.next_turn,
            root_task_id=snapshot.root_task_id,
            original_task=snapshot.original_task,
            operator_task=snapshot.operator_task,
            resume_from=snapshot,
        )

    # ---- the run's helpers ---------------------------------------------------

    @functools.cached_property
    def context_window(self) -> int | None:
        """Return the driving model's window for the worker budget line."""
        route = self.media_input.route
        if self.contract is not None or not route.model:
            return None
        entry = self.config.providers.get(route.provider)
        return models_registry.context_window(route.provider, entry, route.model)

    @functools.cached_property
    def output_store(self) -> result_fit.OutputStore:
        """Return the session store for tool results and verify notices."""
        return result_fit.OutputStore(self.session_dir, self.emit, self.dispatcher.output_copier)

    @functools.cached_property
    def driver(self) -> harness_config.RoleModel:
        """Return the settings of the role this session runs."""
        return self.config.models.effective(kinds.session_kind(self.mode).role)

    @functools.cached_property
    def gate(self) -> verify_gate.VerifyGate:
        """Return the verify gate over the config's command."""
        verify = self.config.harness.verify
        return verify_gate.VerifyGate(
            store=self.output_store,
            configured=() if verify.command == "auto" else tuple(verify.command),
            when=self.driver.verify,
            role=self.config.models.driver_role(kinds.session_kind(self.mode).role),
            at_start=verify.at_start,
            retries=verify.retries,
            timeout_s=verify.timeout_s,
            # `[]` pins gatelessness; `auto` or a command leaves mid-run adoption on.
            infer=verify.command != (),
            hide=self.config.sandbox.hide_paths,
            mode=self.mode,
            chain=self.chain,
            dispatcher=self.dispatcher,
            log=self.log,
            emit=self.emit,
        )

    @functools.cached_property
    def checkpoints(self) -> run_checkpoint.Checkpoints:
        """Return the per-turn commit writer."""
        return run_checkpoint.Checkpoints(
            chain=self.chain,
            style=self.config.git.commit.checkpoint_message,
            enabled=self.mode == "run",
            provider=self.provider,
            log=self.log,
            emit=self.emit,
        )

    @functools.cached_property
    def standing(self) -> harness_standing_goal.Standing:
        """Return the standing goal, the re-entry a soft end converts into."""
        return harness_standing_goal.Standing(
            curator=self.curator,
            patience=self.config.harness.standing_patience,
            budget_remaining=functools.partial(loop_opening.budget_fraction_remaining, self),
            log=self.log,
            emit=self.emit,
        )

    @functools.cached_property
    def metrics(self) -> metric_sampler.MetricSampler:
        """Return the metric sampler."""
        return metric_sampler.MetricSampler(
            enabled=self.mode == "run",
            dispatcher=self.dispatcher,
            log=self.log,
            emit=self.emit,
        )

    @functools.cached_property
    def operator_tasks(self) -> harness_operator_tasks.OperatorTasks:
        """Return the taker of the operator's queued tasks."""
        return harness_operator_tasks.OperatorTasks(
            curator=self.curator,
            log=self.log,
            emit=self.emit,
            emit_graph_snapshot=functools.partial(loop_opening.emit_graph_snapshot, self),
        )

    @property
    def children(self) -> parallel_dispatch.ParallelDispatcher | None:
        """Return the dispatcher once a dispatch built it; None in a run that started no child."""
        return self.__dict__.get("parallel")

    @functools.cached_property
    def parallel(self) -> parallel_dispatch.ParallelDispatcher:
        """Return the `/parallel` child dispatcher."""

        def save_snapshot(*args: Any, **kwargs: Any) -> None:
            loop_resume.save_resume_snapshot(self, *args, **kwargs)

        return parallel_dispatch.ParallelDispatcher(
            chain=self.chain,
            curator=self.curator,
            max_children=self.config.harness.parallel.max_children,
            child_spawner=self.bridge.child_spawner,
            authority=self.bridge.child_authority,
            save_snapshot=save_snapshot,
            log=self.log,
            emit=self.emit,
            emit_graph_snapshot=functools.partial(loop_opening.emit_graph_snapshot, self),
            session_id=self.session_id,
            execution_id=self.execution_id,
            budget=self.budget,
            session_dir=(
                self.resume_state_path.parent if self.resume_state_path is not None else None
            ),
            child_recoverer=self.bridge.child_recoverer,
            child_recoverable=self.bridge.child_recoverable,
            judges=parallel_rank.configured_judges(self.config, log=self.log),
            reviewer_turns=self.review.max_turns,
            # A judge inherits the state of the world its parent has now, tools included.
            reviewer_tools=lambda: tuple(
                d.name for d in toolset.tool_definitions(self.dispatcher, mode=self.mode)
            ),
            worker_verify=self.config.models.effective("worker").verify,
            rank_recorder=self.bridge.rank_recorder,
            stop_pending=lambda: self.bridge.stop() is not None,
            answers_children=self.dispatcher.answer_child_available,
            commands_read=self.dispatcher.commands_read,
        )

    @functools.cached_property
    def steering(self) -> operator_bridge.Steering:
        """Return the reader of a steer's text."""
        return operator_bridge.Steering(
            bridge=self.bridge,
            parallel=lambda: self.parallel,
            dispatcher=self.dispatcher,
            record_decision=functools.partial(loop_opening.record_decision, self),
            log=self.log,
            emit=self.emit,
            session_dir=self.session_dir,
        )

    @functools.cached_property
    def review_gate(self) -> harness_review_gate.ReviewGate:
        """Return the in-loop review panel."""
        return harness_review_gate.ReviewGate(
            # An ask or a plan writes no diff of its own: the in-loop panel sits only in a run.
            settings=self.review
            if self.mode == "run"
            else dataclasses.replace(self.review, when="never"),
            session_id=self.session_id,
            chain=self.chain,
            hide=self.config.sandbox.hide_paths,
            executor=lambda: self.parallel,
            # A reviewer inherits the state of the world its parent has now, tools included.
            tools=lambda: tuple(
                d.name for d in toolset.tool_definitions(self.dispatcher, mode=self.mode)
            ),
            budget_remaining=functools.partial(loop_opening.budget_fraction_remaining, self),
            log=self.log,
            emit=self.emit,
        )

    @functools.cached_property
    def caller(self) -> provider_call.ProviderCaller:
        """Return the provider caller with the driving role's call settings."""
        return provider_call.ProviderCaller(
            provider=self.provider,
            retry_count=self.call.retry_count,
            retry_delay_s=self.call.retry_delay_s,
            retry_max_delay_s=self.call.retry_max_delay_s,
            temperature=self.call.temperature,
            should_abort=self.bridge.stop_now,
            should_interrupt=self.bridge.should_interrupt,
            log=self.log,
            emit=self.emit,
        )

    # ---- the log and the events ----------------------------------------------

    @property
    def execution_id(self) -> str:
        """The identity shared with setup and command evidence, including before loop start."""
        return self.dispatcher.execution_id

    @property
    def session_id(self) -> str:
        """Return the session id, the session dir's name; "" without a log."""
        return self.events.path.parent.name if self.events is not None else ""

    @property
    def session_dir(self) -> pathlib.Path | None:
        """Return the session directory, where the journal sits; None without a log."""
        return self.events.path.parent if self.events is not None else None

    def log(self, msg: str) -> None:
        """Write one line to the run log."""
        self.logger(f"[agent6] {msg}")

    def emit(self, event: journal.Event) -> None:
        """Emit one record when a log is wired."""
        if self.events is not None:
            self.events.emit(event)
