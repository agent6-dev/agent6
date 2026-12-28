# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Schedule the review panel and apply its verdict to the run."""

from __future__ import annotations

import dataclasses
import uuid
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal

import pydantic

from agent6 import budget, child_records, errors, kinds, review_records, terminal
from agent6.harness import run_chain
from agent6.harness.parallel import dispatch as parallel_dispatch
from agent6.harness.parallel import panel as parallel_panel
from agent6.harness.prompt import repo_context
from agent6.harness.review import history as review_history
from agent6.harness.review import panel as review_panel
from agent6.harness.review import repeats
from agent6.harness.review import verdict as review_verdict
from agent6.prompts import notices, review
from agent6.providers import provider_calls
from agent6.sessions import completion, journal_gates, layout
from agent6.tools import schema as tools_schema
from agent6.vcs.git import tree_read

if TYPE_CHECKING:
    from agent6.harness import loop_state


@dataclasses.dataclass(frozen=True, slots=True)
class CritiqueResult:
    """Hold the panel's verdict as the triggers consume it.

    Attributes:
        text: The findings text injected for the worker.
        satisfied: False only when a blocking block_on mode rejects.
        capped: The panel blocked but the run's rejected finishes reached the cap, so the end
            stands with the findings.
        blocking: The number of distinct routes reporting a new grounded block.
        inconclusive: The first line reports missing reviewers or an all-abstain panel.
        has_findings: The critique carries findings or launch diagnostics for the worker.
    """

    text: str
    satisfied: bool
    capped: bool = False
    blocking: int = 0
    inconclusive: bool = False
    has_findings: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class Reviewer:
    """Resolve one roster entry without holding a live provider.

    Attributes:
        focus: The entry's review stance.
        settings: What the reviewer runs with.
        role: The role that names those settings.
    """

    focus: str
    settings: kinds.ModelSettings
    role: str = "reviewer"

    @property
    def model(self) -> str:
        """Return the resolved route for events and quorum."""
        route = self.settings.route
        return f"{route.provider}/{route.model}" if route.provider else route.model

    @property
    def temperature(self) -> float | None:
        """Return the resolved sampling temperature."""
        return self.settings.temperature


@dataclasses.dataclass(frozen=True, slots=True)
class ReviewSettings:
    """Hold the in-loop review panel's settings, from `[review]`.

    The findings return to the model on the next user message whatever the blocking rule.

    Attributes:
        when: When the panel sits: after a verify failure, at a finish, or periodically.
        interval_turns: The turns between periodic panels.
        reviewers: The resolved reviewers.
        on_request: Resolves an unscheduled panel at its first explicit request.
        block_on: `none` advises; `any`, `all` and `model_quorum` can reject an end.
        min_blocking_models: The distinct blocking routes a `model_quorum` rejection needs.
        max_rejections: The ends the gate may reject in the run; from then on the panel
            advises and every end stands.
        min_remaining_budget_fraction: Skip panels below this remaining budget fraction.
        concurrency: The reviewer calls run at once.
        max_turns: The model calls each reviewer may make, calls that ask for tools included.
    """

    when: Literal["never", "verify_fail", "finish", "periodic"] = "never"
    interval_turns: int = 10
    reviewers: Sequence[Reviewer] = ()
    block_on: review_panel.ReviewBlockOn = "none"
    min_blocking_models: int = 2
    max_rejections: int = 4
    min_remaining_budget_fraction: float = 0.25
    concurrency: int = 1
    max_turns: int = 20
    repeat_provider: provider_calls.Provider | None = None
    on_request: Callable[[], ReviewSettings] | None = None


def run_panel(
    reviewers: Sequence[Reviewer],
    ctx: review_panel.ReviewContext,
    *,
    target: review_records.ReviewTarget,
    executor: parallel_dispatch.ParallelDispatcher,
    block_on: review_panel.ReviewBlockOn,
    min_blocking_models: int,
    panel_id: str,
    max_turns: int,
    tools: Sequence[str],
    concurrency: int = 1,
    turn: int = 0,
) -> review_panel.PanelResult:
    """Submit the roster as bounded children and aggregate only their bound artifacts.

    Every reviewer is the same child: it opens on the task, the rules, the verification and the
    diff, investigates with the tools its parent hands down, and passes a judgement up.

    Args:
        reviewers: The resolved roster in reviewer order.
        ctx: The shared task, rules, verification and diff.
        target: The retained immutable comparison.
        executor: The common child dispatcher.
        block_on: The blocking rule.
        min_blocking_models: The distinct blocking routes needed for quorum.
        panel_id: The parent-assigned panel identity.
        max_turns: Each reviewer's call ceiling.
        tools: The tools the parent's own model is offered now; a reviewer gets the ones a
            contract may carry.
        concurrency: The most reviewers at once, also bounded by harness.parallel.concurrency.
        turn: The owning worker's turn.

    Returns:
        The grounded panel result, including every abstention in roster order.
    """
    if not ctx.rules.complete:
        return review_panel.PanelResult(
            panel_id, block_on, False, (), (), 0, 0, skipped_reason=ctx.rules.reason
        )
    requests: list[child_records.ChildTask] = []
    carried = tools_schema.mode_tools("reviewer").names
    handed = tuple(name for name in tools if name in carried)
    for i, reviewer in enumerate(reviewers):
        contract = kinds.ConversationContract(
            system=review.panel_prompt(reviewer.focus, max_turns=max_turns),
            opening=review_verdict.build_user_message(
                dataclasses.replace(ctx, focus=reviewer.focus)
            ),
            max_turns=max_turns,
            actor=f"reviewer:{reviewer.focus}",
            review_binding=review_records.ReviewBinding(panel_id, i, target),
            allowed_tools=handed,
        )
        requests.append(
            child_records.ChildTask(
                task=f"Review: {reviewer.focus}",
                model=reviewer.model,
                settings=reviewer.settings,
                role=reviewer.role,
                contract=contract,
            )
        )
    dispatched = parallel_panel.dispatch_panel(
        executor,
        requests,
        panel_id=panel_id,
        at=target.snapshot_commit,
        turn=turn,
        concurrency=concurrency,
    )
    verdicts: list[review_records.ReviewVerdict] = []
    for i, (reviewer, request) in enumerate(zip(reviewers, requests, strict=True)):
        assert request.contract is not None and request.contract.review_binding is not None
        outcome = dispatched.children[i] if i < len(dispatched.children) else None
        sid = outcome.session_id if outcome is not None else ""
        error = dispatched.message if outcome is None else None
        if not dispatched.dispatched:
            error = child_records.ChildEnd("never_started", error=dispatched.message).words
        end = outcome.end if outcome is not None else None
        artifact = None
        if sid and executor.session_dir is not None:
            try:
                state_dir = layout.layout_of(executor.session_dir).state_dir
                artifact = completion.read_completion(
                    layout.bucket_dir(state_dir, kinds.session_bucket("reviewer")) / sid
                )
            except completion.CompletionError as exc:
                error = str(exc)
        # A turn limit and a cut reply have their own diagnostics unless the deadline stopped it.
        if end is not None and not end.has_result:
            ceiling = artifact is not None and artifact.stop_reason in ("max_turns", "reply_cut")
            if not ceiling or end.stopped_by == "deadline":
                diagnostic = (
                    "; ".join(artifact.diagnostics)
                    if artifact is not None and artifact.stop_reason == "provider_error"
                    else ""
                )
                error = error or diagnostic or end.words
        if artifact is None:
            error = error or "missing completion artifact"
        verdicts.append(
            review_verdict.verdict_from_completion(
                artifact,
                binding=request.contract.review_binding,
                session_id=sid,
                focus=reviewer.focus,
                model_route=reviewer.model,
                max_turns=request.contract.max_turns,
                error=error,
            )
        )
    executor.record_delivery(dispatched)
    return review_panel.aggregate_verdicts(
        verdicts, ctx, block_on=block_on, min_blocking_models=min_blocking_models, panel_id=panel_id
    )


# The before-finish panel's rejection by the ending it rejected; the findings follow.
# Room in the review notice for a rejection prefix and the "more findings" line.
_NOTICE_ROOM = 256


def _launch_note(missing: str) -> str:
    """Return the diagnostic with room left for findings."""
    if notices.body_bytes(missing) > 1000:
        return notices.head(missing, 1000) + " [reviewer diagnostics cut]"
    return missing


def reusable_panel(
    panels: tuple[review_records.ReviewPanel, ...],
    target: review_records.ReviewTarget,
    roster: tuple[review_records.ReviewerAssignment, ...],
) -> review_records.ReviewPanel | None:
    """Return the latest complete panel that reviewed this target with these reviewers.

    The rules follow the base tree and the hidden paths, so the same trees carry the same
    rules; a record written without a roster is never reused.

    Args:
        panels: The run's durable panel records, prior executions included.
        target: The trees and path coverage about to be reviewed.
        roster: The reviewers that would sit.

    Returns:
        The panel to reuse, or None when every record differs in trees, paths or reviewers.
    """
    for panel in reversed(panels):
        same_target = (
            panel.target.base_tree == target.base_tree
            and panel.target.head_tree == target.head_tree
            and panel.target.paths == target.paths
            and panel.target.hidden_paths == target.hidden_paths
        )
        if (
            panel.completion == "complete"
            and same_target
            and panel.roster == roster != ()
            and all({"effort", "max_turns"} <= r.model_fields_set for r in panel.roster)
        ):
            return panel
    return None


REVIEW_REJECTED = {
    "finish_session": (
        "The review panel rejected your finish_session call. Address the"
        " issues below before calling finish_session again.\n\n"
    ),
    "silent_finish": (
        "The review panel rejected your silent finish (no tool_use, just"
        " text). Address the issues below and continue the task.\n\n"
    ),
    "metric_plateau": (
        "The review panel rejected the end at the metric plateau. Address the"
        " issues below; the run ends when the plateau holds again or"
        " finish_session passes.\n\n"
    ),
}


def take_notice(turn: loop_state.TurnState) -> str | None:
    """Return the turn's findings as its review notice, once; None when it has none."""
    text, turn.review_text = turn.review_text, None
    return review_panel.review_notice(text) if text else None


@dataclasses.dataclass(frozen=True, slots=True)
class PreparedReview:
    """Keep the worker's bounded message with the comparison the panel reviews.

    Attributes:
        message: The instruction with the bounded patch.
        comparison: The captured trees and their whole diff.
    """

    message: str
    comparison: tuple[review_records.ReviewTarget, str]


@dataclasses.dataclass(frozen=True, slots=True)
class ReviewInput:
    """Bind parent-owned panel identity, immutable target and complete reviewer context."""

    panel_id: str
    target: review_records.ReviewTarget
    context: review_panel.ReviewContext
    known_findings: tuple[tuple[str, str], ...]
    excluded_paths: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ReviewGate:
    """Sit the in-loop review panel for one run.

    Attributes:
        settings: The panel's settings.
        chain: Returns the run's chain: the diff the panel grounds on and the AGENTS.md it
            reads.
        hide: `[sandbox].hide_paths`, which no AGENTS.md is read from.
        executor: The common child dispatcher, resolved lazily.
        tools: The tools the run's own model is offered now, which a reviewer inherits.
        budget_remaining: The fraction of the budget left, or None without a tracker.
        log: The run's text logger.
        emit: The run's event emitter.
    """

    settings: ReviewSettings
    chain: Callable[[], run_chain.RunChain]
    hide: tuple[str, ...]
    executor: Callable[[], parallel_dispatch.ParallelDispatcher]
    tools: Callable[[], Sequence[str]]
    budget_remaining: Callable[[], float | None]
    log: Callable[[str], None]
    emit: Callable[..., None]
    session_id: str = ""

    def prepare(
        self,
        state: loop_state.LoopState,
        target: review_records.ReviewTarget,
        diff: str,
        *,
        panel_id: str,
    ) -> ReviewInput:
        """Freeze the panel's input and retain its exact comparison for later child cloning.

        Args:
            state: The parent state whose evidence is captured once.
            target: The already captured comparison, never replaced by the live checkout.
            diff: Its whole diff with the original path coverage.
            panel_id: The parent-assigned panel identity.

        Returns:
            Immutable input shared by every reviewer; embedders without a session retain no ref.

        Raises:
            GitError: A session-owned comparison cannot be retained.
            OSError: The repository cannot be read.
        """
        if self.session_id:
            target = self.chain().retain_review_target(target, self.session_id)
        known, prior_findings = review_history.matching_findings(
            self.chain().root, target, state.review_panels
        )
        context = review_panel.ReviewContext(
            task=state.original_task,
            rules=repo_context.review_rules(self.chain().root, target.base_tree, self.hide),
            diff=diff,
            verification=(
                "passed"
                if state.verify.last_ok is True
                else "failed"
                if state.verify.last_ok is False
                else None
            ),
            verify_output=state.verify.last_tail,
            prior_findings=prior_findings,
        )
        return ReviewInput(
            panel_id, target, context, tuple(known.items()), tuple(sorted(self.chain().excluded))
        )

    def triggers(self, state: loop_state.LoopState, turn: loop_state.TurnState) -> None:
        """Sit the observe-only panels after a verify failure or at the configured interval.

        The before-finish panel, which can revoke an end, is `end_rejected`.

        Args:
            state: The execution's state.
            turn: The turn, which receives the findings text.
        """
        if self.settings.when == "verify_fail" and turn.verify_just_failed and self.available():
            critique = self.critique(state, trigger="verify_fail", turn=turn.number)
            if critique is not None:
                turn.review_text = critique.text
        elif (
            self.settings.when == "periodic"
            and self.available()
            and turn.number % max(1, self.settings.interval_turns) == 0
        ):
            critique = self.critique(state, trigger="periodic", turn=turn.number)
            if critique is not None:
                turn.review_text = critique.text

    def end_rejected(
        self, state: loop_state.LoopState, turn: loop_state.TurnState, *, ending: str
    ) -> bool:
        """Sit the before-finish panel over an end, once per turn.

        After `max_rejections` rejected ends the panel advises and the end goes through
        with the findings injected. A turn that declares two ends gets one verdict for both.

        Args:
            state: The execution's state.
            turn: The turn, which receives the findings text.
            ending: The end declared, a key of `REVIEW_REJECTED`.

        Returns:
            True when the panel rejected the end and the run carries on.
        """
        if turn.end_rejected is None:
            turn.end_rejected = self._judge_end(state, turn, ending=ending)
        return turn.end_rejected

    def _judge_end(
        self, state: loop_state.LoopState, turn: loop_state.TurnState, *, ending: str
    ) -> bool:
        if not (self.settings.when == "finish" and self.available()):
            return False
        critique = self.critique(state, trigger="finish", turn=turn.number)
        if critique is None:
            return False
        diagnostic = critique.text.partition("\n")[0] if critique.inconclusive else ""
        suffix = f"; {diagnostic}" if diagnostic else ""
        if not critique.satisfied:
            state.gates.review_rejections += 1
            self.log(f"  review rejected {ending} at turn {turn.number}{suffix}")
            self.emit(journal_gates.FinishRefusedReview(turn=turn.number, ending=ending))
            turn.review_text = REVIEW_REJECTED[ending] + critique.text
            return True
        if critique.has_findings:
            turn.review_text = critique.text
        if critique.capped:
            self.log(
                f"  review rejected {ending} at turn {turn.number} but the rejection cap"
                f" ({self.settings.max_rejections}) is reached: the end stands{suffix}"
            )
            self.emit(
                journal_gates.ReviewRejectionCapReached(
                    turn=turn.number,
                    rejections=state.gates.review_rejections,
                )
            )
            turn.review_text = (
                "The review panel flagged issues but the rejection cap was"
                " reached; the end stands. Findings:\n\n" + critique.text
            )
        elif critique.blocking:
            # An advising panel never rejects: the log says what it returned.
            self.log(
                f"  review did not reject {ending}: routes with a new block: {critique.blocking};"
                f' review.block_on = "{self.settings.block_on}", the end stands{suffix}'
            )
        elif diagnostic:
            self.log(f"  {diagnostic}; {ending} stands")
        else:
            self.log(f"  review approved {ending}")
        return False

    def available(self) -> bool:
        """Return whether the panel has reviewers; every in-loop trigger gates on it."""
        return bool(self.settings.reviewers)

    def _reviewable(
        self, identity: dict[str, Any]
    ) -> tuple[review_records.ReviewTarget, str] | None:
        """Return the run's review target and diff, recording a skip when there is none."""
        try:
            target = self.chain().review_target()
            diff = (
                tree_read.diff_range(self.chain().root, target.base_tree, target.head_tree)
                if target
                else ""
            )
        except (errors.GitError, OSError) as exc:
            error = exc.safe_message if isinstance(exc, errors.GitError) else str(exc)
            self.emit(
                journal_gates.ReviewSkipped(**identity, reason="target_unreadable", error=error)
            )
            return None
        if target is None or not diff.strip():
            self.emit(
                journal_gates.ReviewSkipped(
                    **identity,
                    reason="no_target" if target is None else "no_diff",
                )
            )
            return None
        return target, diff

    def _reuse(self, prior: review_records.ReviewPanel, identity: dict[str, Any]) -> CritiqueResult:
        """Record the prior panel over the unchanged target instead of sitting reviewers.

        A fresh panel would raise nothing new: its reviewers are told the recorded findings and
        a repeat neither rejects nor reaches the worker again. The reuse says the same.

        Args:
            prior: The complete panel that reviewed these trees.
            identity: The new panel's identity fields for the event.

        Returns:
            A satisfied critique naming the panel whose findings stand.
        """
        self.emit(
            journal_gates.ReviewReused(
                **identity,
                reused_panel_id=prior.panel_id,
                target=pydantic.TypeAdapter(review_records.ReviewTarget).dump_python(
                    prior.target, mode="json"
                ),
                finding_count=len(prior.findings),
            )
        )
        self.log(f"  review panel {prior.panel_id[:12]} reused: the reviewed trees are unchanged")
        count = len(prior.findings)
        noun, verb = ("finding", "stands") if count == 1 else ("findings", "stand")
        stand = f"its {count} recorded {noun} {verb}" if count else "it recorded no findings"
        return CritiqueResult(
            text=(
                "Review panel reused: the reviewed trees are unchanged since panel"
                f" {prior.panel_id[:12]} sat at turn {prior.turn}; {stand}, and nothing new"
                " was raised."
            ),
            satisfied=True,
            capped=False,
        )

    def critique(
        self, state: loop_state.LoopState, *, trigger: str, turn: int
    ) -> CritiqueResult | None:
        """Run the panel over the run diff.

        Past `max_rejections` rejected ends the panel still sits and its findings still
        reach the model, but nothing blocks: a gating panel cannot stall the run.

        Args:
            state: The execution's state.
            trigger: What called the panel, for the events.
            turn: The current turn.

        Returns:
            The critique, `satisfied` False only when the panel blocks and the gate is armed,
            `capped` when it blocks past the cap; None when the panel was skipped (no diff, a
            scarce budget, a spent budget).
        """
        panel_id = uuid.uuid4().hex
        identity: dict[str, Any] = dict(
            panel_id=panel_id, execution_id=state.execution_id, turn=turn, trigger=trigger
        )
        reviewable = self._reviewable(identity)
        if reviewable is None:
            return None
        target, diff = reviewable
        # Only the before-finish panel gates.
        block_on: review_panel.ReviewBlockOn = (
            self.settings.block_on if trigger == "finish" else "none"
        )
        return self._sit(
            state, identity, target, diff, block_on=block_on, turn=turn, trigger=trigger
        )

    def review_target(
        self,
        state: loop_state.LoopState,
        target: review_records.ReviewTarget,
        diff: str,
        *,
        turn: int = 0,
    ) -> CritiqueResult | None:
        """Sit the panel over the comparison captured for an explicit `/review`.

        The findings land in the journal like an in-loop panel's, so the Findings card,
        Resolve and Fix read them; the worker's next message carries them too.

        Args:
            state: The execution's state.
            target: The reviewed comparison.
            diff: Its whole diff.
            turn: The steer's turn, or zero for an opening review.

        Returns:
            The critique, never blocking; None when the panel was skipped.
        """
        panel_id = uuid.uuid4().hex
        identity: dict[str, Any] = dict(
            panel_id=panel_id, execution_id=state.execution_id, turn=turn, trigger="review_target"
        )
        if not diff.strip():
            self.emit(journal_gates.ReviewSkipped(**identity, reason="no_diff"))
            return None
        return self._sit(
            state, identity, target, diff, block_on="none", turn=turn, trigger="review_target"
        )

    def target_notice(
        self,
        state: loop_state.LoopState,
        target: tuple[review_records.ReviewTarget, str] | None,
        *,
        turn: int = 0,
    ) -> str | None:
        """Sit the panel on a `/review` comparison before the worker reads it.

        Args:
            state: The execution's state.
            target: The reviewed comparison and its diff; None without a request.
            turn: The steer's turn, or zero for an opening review.

        Returns:
            The review notice of the findings; None when no panel sat.
        """
        if target is None:
            return None
        gate = self
        if self.settings.on_request is not None:
            gate = dataclasses.replace(self, settings=self.settings.on_request())
        if not gate.available():
            return None
        critique = gate.review_target(state, *target, turn=turn)
        return None if critique is None else review_panel.review_notice(critique.text)

    def _sit(
        self,
        state: loop_state.LoopState,
        identity: dict[str, Any],
        target: review_records.ReviewTarget,
        diff: str,
        *,
        block_on: review_panel.ReviewBlockOn,
        turn: int,
        trigger: str,
    ) -> CritiqueResult | None:
        """Run the reviewers over one target and record the panel.

        Args:
            state: The execution's state.
            identity: The panel's identity fields for its events.
            target: The reviewed comparison.
            diff: Its diff.
            block_on: The gating rule.
            turn: The turn the panel sits at.
            trigger: What called the panel.

        Returns:
            The critique, a reuse's included; None when the panel was skipped.
        """
        panel_id = str(identity["panel_id"])
        roster = tuple(
            review_records.ReviewerAssignment(
                reviewer_index=i,
                model_route=s.model,
                focus=s.focus,
                temperature=s.temperature,
                effort=s.settings.effort,
                max_turns=self.settings.max_turns,
            )
            for i, s in enumerate(self.settings.reviewers)
        )
        prior = reusable_panel(state.review_panels, target, roster)
        if prior is not None:
            return self._reuse(prior, identity)
        remaining = self.budget_remaining()
        if remaining is not None and remaining < self.settings.min_remaining_budget_fraction:
            self.emit(
                journal_gates.ReviewSkipped(
                    **identity,
                    reason="min_remaining_budget_fraction",
                    remaining=round(remaining, 3),
                )
            )
            return None
        try:
            prepared = self.prepare(state, target, diff, panel_id=panel_id)
        except (errors.GitError, OSError) as exc:
            self.emit(
                journal_gates.ReviewSkipped(
                    **identity,
                    reason="target_unreadable",
                    error=exc.safe_message if isinstance(exc, errors.GitError) else str(exc),
                )
            )
            return None
        target, ctx = prepared.target, prepared.context
        self.emit(
            journal_gates.ReviewStart(
                **identity,
                target=pydantic.TypeAdapter(review_records.ReviewTarget).dump_python(
                    target, mode="json"
                ),
                rule_sources=[dataclasses.asdict(s) for s in ctx.rules.sources],
                rules_complete=ctx.rules.complete,
                rules_reason=ctx.rules.reason,
                roster=[reviewer.model_dump() for reviewer in roster],
            )
        )
        if not ctx.rules.complete:
            self.log(terminal.printable_name(ctx.rules.reason or "review rules incomplete"))
            self.emit(
                journal_gates.ReviewSkipped(
                    **identity, reason=ctx.rules.reason or "review rules incomplete"
                )
            )
            return None
        try:
            result = run_panel(
                self.settings.reviewers,
                ctx,
                block_on=block_on,
                min_blocking_models=self.settings.min_blocking_models,
                panel_id=panel_id,
                max_turns=self.settings.max_turns,
                tools=self.tools(),
                concurrency=self.settings.concurrency,
                target=target,
                executor=self.executor(),
                turn=turn,
            )
        except budget.BudgetExceededError:
            self.emit(journal_gates.ReviewSkipped(**identity, reason="budget"))
            return None
        for verdict in result.per_reviewer:
            self.emit(
                journal_gates.ReviewVerdict(
                    **identity,
                    **pydantic.TypeAdapter(review_records.ReviewVerdict).dump_python(
                        verdict, mode="json"
                    ),
                )
            )
        disarmed = state.gates.review_rejections >= self.settings.max_rejections
        effective_blocked = result.blocked and not disarmed
        inconclusive = review_panel.panel_is_inconclusive(result)
        missing = review_records._start_failures(result.per_reviewer)
        if missing and trigger != "finish":
            self.log(f"  review inconclusive; {missing}")
        note = _launch_note(missing)
        observations = review_history.observations(
            prepared.panel_id,
            result.per_reviewer,
            dict(prepared.known_findings),
            root=self.chain().root,
            target=target,
            hide=self.hide,
        )
        merged = (
            repeats.merge(self.settings.repeat_provider, observations)
            if self.settings.repeat_provider is not None
            else None
        )
        labels: dict[str, str] = {}
        feedback = result.merged_findings
        if merged is not None and not merged.skipped:
            by_id = {o.finding_id: o.finding for o in observations}
            feedback = tuple(
                sorted(
                    (by_id[g.kept] for g in merged.groups),
                    key=lambda f: (("block", "warn", "nit").index(f.severity), str(f.location)),
                )
            )
            labels = {review_records.finding_key(by_id[g.kept]): g.label for g in merged.groups}
        shown = (
            ()
            if inconclusive
            else review_panel.findings_within(
                feedback,
                review_panel.REVIEW_NOTICE_BYTES - _NOTICE_ROOM - notices.body_bytes(note),
                labels,
            )
        )
        shown_keys = {review_records.finding_key(f) for f in shown}
        record = review_records.ReviewPanel(
            panel_id=panel_id,
            execution_id=state.execution_id,
            turn=turn,
            trigger=trigger,
            target=target,
            roster=roster,
            findings=observations,
            repeat_merge=merged,
            injected_finding_ids=tuple(
                o.finding_id
                for o in observations
                if review_records.finding_key(o.finding) in shown_keys
            ),
            block_on=block_on,
            blocked=effective_blocked,
            raw_blocked=result.blocked,
            disarmed=disarmed,
            blocking_model_count=result.blocking_model_count,
            abstaining_reviewer_count=result.abstaining_reviewer_count,
            completion="inconclusive" if inconclusive or missing else "complete",
        )
        # A full dump sets every nested field: the sink leaves unset fields out at any depth.
        self.emit(
            journal_gates.ReviewPanel(
                **record.model_dump(
                    mode="json", exclude={"repeat_merge"} if merged is None else set()
                )
            )
        )
        state.review_panels += (record,)
        if inconclusive:
            text = review_panel.inconclusive_note(result)
        else:
            text = review_panel.render_findings(shown, labels)
            if cut := len(feedback) - len(shown):
                text = (text + f"\n[{cut} more finding{'s' if cut > 1 else ''} not shown]").strip()
            elif not text:
                text = "No new findings."
        return CritiqueResult(
            text=f"review inconclusive: {note}\n{text}" if note else text,
            satisfied=not effective_blocked,
            capped=result.blocked and disarmed and trigger == "finish",
            blocking=result.blocking_model_count,
            inconclusive=record.completion == "inconclusive",
            has_findings=bool(feedback or missing),
        )
