# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Hold the operator's side of a run.

The callables a front-end injects for steering, stopping and compacting the loop, the steer
verbs, and the pin invariant.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from agent6 import child_records, grammar, kinds, operator_input, task_text
from agent6 import directive as agent6_directive
from agent6.context import skills
from agent6.harness import loop_conversation
from agent6.harness.parallel import merge as parallel_merge
from agent6.prompts import notices
from agent6.sessions import (
    attachments,
    child_dispatch,
    ipc,
    ipc_requests,
    ipc_steer,
    journal,
    journal_context,
    journal_operator,
)

if TYPE_CHECKING:
    from agent6.harness import driver_parts, loop, loop_state
    from agent6.harness.parallel import dispatch as parallel_dispatch
    from agent6.harness.review import gate as review_gate
    from agent6.tools import dispatch

# `/pin` instructions are re-injected after every tier-2 restart, so their total is capped.
# Over the cap a pin lands as an ordinary steer; only its survival across compaction is refused.
PINS_MAX_CHARS = 4_000

# The steer texts that end or hand over the run: the verb, its event, its log line.
STEER_VERBS: dict[str, tuple[str, type[journal.Event], str]] = {
    "exit": (
        "exit",
        journal_operator.SteerExited,
        "exit - halting the run and leaving the terminal",
    ),
    "/undo": ("undo", journal_operator.SteerUndo, "/undo - forking back before the last message"),
    "detach": (
        "detach",
        journal_operator.SteerDetached,
        "detach - stopping to resume in the background",
    ),
}


def stored_image(
    session_dir: pathlib.Path | None, ref: operator_input.ImageRef
) -> kinds.MediaAttachment | str:
    """Return an operator's image from the session's attachments, or why it cannot be shown.

    Args:
        session_dir: The session directory; None holds no image.
        ref: The image a message, a journal event or a checkpoint names.

    Returns:
        The image, or the reason as a clause.
    """
    if session_dir is None:
        return "this run has no session directory"
    try:
        return attachments.load(session_dir, ref)
    except attachments.AttachmentError as exc:
        return str(exc)


def stored_images(
    session_dir: pathlib.Path | None,
    refs: Sequence[operator_input.ImageRef],
    report: Callable[[str], None],
) -> tuple[tuple[kinds.MediaAttachment, ...], str]:
    """Load the images of an operator message from the session's attachments.

    Args:
        session_dir: The session directory; None holds no image.
        refs: The images the message names.
        report: Tells the operator each image that cannot be shown.

    Returns:
        The images that loaded, and the lines to add to the message for those that did not,
        each on a new line.
    """
    images: list[kinds.MediaAttachment] = []
    lines: list[str] = []
    for ref in refs:
        loaded = stored_image(session_dir, ref)
        if isinstance(loaded, str):
            line = loop_conversation.unshown_image_line(ref, loaded)
            report(line)
            lines.append(notices.render(notices.Topic.MEDIA, line))
        else:
            images.append(loaded)
    return tuple(images), "".join(f"\n{line}" for line in lines)


# The heading of a steer a child's parent sent with `steer_child`: the first line of the text
# in the child's steer channel, and of the notice its model reads.
PARENT_STEERING = "PARENT STEERING (an instruction from the run that started this child):"


@dataclasses.dataclass(frozen=True, slots=True)
class OperatorBridge:
    """What the operator can do to a running loop, as the front-end injects it.

    The defaults do nothing: a loop with no operator runs unattended.

    Attributes:
        steer_requested: Polled between turns; a positive asks `steer_prompt`.
        steer_clear: Consumes the steer request.
        steer_prompt: The operator's instruction, or None.
        steer_reset: Called at each execution entry; disarms a SIGINT stage the prior execution
            never consumed, leaving the steer marker files alone.
        compact_requested: Polled at the pre-call boundary; a positive forces the tier-2
            summarize-and-restart. The marker travels the same file bridge as steer.
        compact_clear: Consumes the compact request.
        clear_requested: Whether a pending clear supersedes a summary during this turn.
        take_clear: Consume a clear before the next worker call.
        stop: The strongest request seen for this execution.
        should_interrupt: Polled during a streaming call; True once the operator asked to steer,
            so the watchdog ends the turn and the loop reaches its steer boundary at once.
        take_requests: What the operator queued for the graph or metric
            since the last call, oldest first.
        take_pick: The waiting picks of the model and the effort, joined into one and taken
            from the queue; None when none waits.
        change_driver: Builds the parts of a pick's driver for the harness, after the checks a
            start runs on a pick; returns None for a pick that equals the present driver, and
            raises `PickRefusedError` with the reason of a refusal. None where the front-end
            hands the loop no way to change its driver.
        record_driver: Records the driver the harness holds after a change, where a resume
            reads it.
        driver_fixed: Why this session keeps the driver it was started with, as the reason of
            a refused pick; "" where a pick can change it.
        after_auto_commit: Called with the turn and sha of each auto-commit; "stop"
            ends the loop as interactive_stop, "undo" takes the `/undo` path, "continue" runs on.
        undo_forker: `/undo`: commits the tree onto the session's ref, forks the session before
            its last operator message and restores that tree; returns the new session id and
            the undone text, or the reason it refused. Injected: harness never imports app.
        review_preparer: Captures a comparison for this checkout, or returns operator feedback.
            Injected by app, which owns range resolution and checkout selection.
        child_authority: Work and harness-panel permissions, resolved from trusted launch data.
        child_spawner: The shared executor for work and harness-panel batches; None refuses
            dispatch. `child_authority` controls which entry point may use it.
        child_continue_error: Says why the saved workspace and record take no continuation, or "".
        child_recoverer: Finds an interrupted dispatch's children on resume: stops what runs,
            imports what finished; None leaves such a dispatch diagnosed from its record.
        rank_recorder: Stamps, journals and prints the order a dispatch's attempts were
            ranked in; None leaves it on the dispatch record alone.
    """

    steer_requested: Callable[[], bool] = dataclasses.field(default=lambda: False)
    steer_clear: Callable[[], None] = dataclasses.field(default=lambda: None)
    steer_prompt: Callable[[], str | None] = dataclasses.field(default=lambda: None)
    steer_reset: Callable[[], None] = dataclasses.field(default=lambda: None)
    compact_requested: Callable[[], str | None] = dataclasses.field(default=lambda: None)
    compact_clear: Callable[[], None] = dataclasses.field(default=lambda: None)
    clear_requested: Callable[[], bool] = dataclasses.field(default=lambda: False)
    take_clear: Callable[[], bool] = dataclasses.field(default=lambda: False)
    stop: Callable[[], ipc.StopRequest | None] = dataclasses.field(default=lambda: None)
    should_interrupt: Callable[[], bool] = dataclasses.field(default=lambda: False)
    take_requests: Callable[[], list[ipc_requests.OperatorRequest]] = dataclasses.field(
        default=list
    )
    take_pick: Callable[[], ipc_requests.DriverPick | None] = dataclasses.field(
        default=lambda: None
    )
    change_driver: (
        Callable[[loop.Harness, ipc_requests.DriverPick], driver_parts.DriverParts | None] | None
    ) = None
    record_driver: Callable[[loop.Harness], None] = dataclasses.field(default=lambda _harness: None)
    driver_fixed: str = ""
    after_auto_commit: Callable[[int, str], kinds.AutoCommitDirective] = dataclasses.field(
        default=lambda _i, _sha: "continue"
    )
    undo_forker: Callable[[], tuple[str, str] | str] | None = None
    child_authority: child_records.DispatchAuthority = dataclasses.field(
        default_factory=child_records.DispatchAuthority
    )
    child_spawner: child_records.GroupChildSpawner | None = None
    child_recoverer: child_records.ChildRecoverer | None = None
    child_continue_error: Callable[[str, child_dispatch.ChildRecord], str] = lambda _g, _c: ""
    rank_recorder: child_records.RankRecorder | None = None
    review_preparer: Callable[[str], review_gate.PreparedReview | str] | None = None

    def stop_now(self) -> bool:
        """Return whether the operator asked to interrupt work in flight."""
        return bool((request := self.stop()) and request.now)


def review_message(bridge: OperatorBridge, text: str) -> review_gate.PreparedReview | str | None:
    """Prepare a review steer or ask follow-up, or return None for an ordinary message.

    Args:
        bridge: The session's operator callbacks.
        text: The message as typed.

    Returns:
        The prepared review or the operator feedback, None for an ordinary instruction.
    """
    try:
        target = agent6_directive.parse_review(text)
    except agent6_directive.DirectiveError as exc:
        return str(exc)
    if target is None:
        return None
    if bridge.review_preparer is None:
        return "/review is unavailable in this session; start one with agent6 ask"
    return bridge.review_preparer(target)


def _named(row: journal_operator.SteerInjected, message_id: str) -> journal_operator.SteerInjected:
    """Return the row with the id its front-end gave the steer; unchanged when it gave none."""
    return row.model_copy(update={"message_id": message_id}) if message_id else row


def try_pin(pins: list[str], instruction: str) -> bool:
    """Append an instruction to the pins when it is non-empty and fits `PINS_MAX_CHARS`.

    The one owner of the pin invariants: `/pin` and the pre-run `--pin` seeding both go through
    it.

    Args:
        pins: The run's pins, appended in place.
        instruction: The instruction text.

    Returns:
        Whether it was pinned.
    """
    instruction = instruction.strip()
    if not instruction:
        return False
    if sum(len(p) for p in pins) + len(instruction) > PINS_MAX_CHARS:
        return False
    pins.append(instruction)
    return True


@dataclasses.dataclass(frozen=True, slots=True)
class Steering:
    """What a steer's text means for the run, taken at an operator boundary or a park.

    A verb (`STEER_VERBS`), a `/parallel` directive started at once, a `/pin` that survives
    compaction, a `/<skill>` expanded to its text, or an instruction injected into the
    conversation. A steer from the session's parent (`PARENT_STEERING`) is an instruction and
    none of the rest.

    Attributes:
        bridge: The operator's callables.
        parallel: Builds the dispatcher on the first `/parallel`.
        dispatcher: The run's tool dispatcher, for the resolved skills.
        log: The run's text logger.
        emit: The run's event sink.
        session_dir: The session directory, which holds the images sent with a steer.
        mode: The session mode: a plan and an ask cannot dispatch work.
        review: The harness's gate for explicit review requests.
    """

    bridge: OperatorBridge
    parallel: Callable[[], parallel_dispatch.ParallelDispatcher]
    dispatcher: dispatch.ToolDispatcher
    log: Callable[[str], None]
    emit: Callable[..., None]
    session_dir: pathlib.Path | None = None
    mode: str = "run"
    review: review_gate.ReviewGate | None = None

    def handle(
        self,
        conversation: loop_conversation.Conversation,
        turn: int,
        state: loop_state.LoopState,
        *,
        heading: str = "OPERATOR STEERING (a mid-run instruction from the operator):",
        next_turn: int | None = None,
    ) -> str | None:
        """Take the operator's steer between turns.

        The boundary is between completed turns, so a tool_use and tool_result pair is
        never split.

        Args:
            conversation: The run's conversation.
            turn: The opening turn or the turn just completed.
            state: The loop state.
            heading: The notice introducing the operator's instruction.
            next_turn: The turn a review resumes at. None takes the turn after `turn`.

        Returns:
            The verb's name ("exit", "undo", "detach") when the steer was one; None
            otherwise (no request, an empty steer, a directive, a pin, a skill, an injected
            instruction, or a parent's steer).
        """
        if not self.bridge.steer_requested():
            return None
        self.emit(journal_operator.SteerRequested(turn=turn))
        self.log(f"STEER: operator steering at turn {turn}")
        images: tuple[operator_input.ImageRef, ...] = ()
        message_id = ""
        try:
            text = self.bridge.steer_prompt() or ""
            # Read before the clear, which drops the slot's images and message id with its answer.
            if self.session_dir is not None:
                images = ipc_steer.take_steer_images(self.session_dir)
                message_id = ipc_steer.take_steer_message_id(self.session_dir)
        finally:
            self.bridge.steer_clear()
        if not text.strip() and not images:
            self.log("  (empty - continuing)")
            return None
        steer_text = text.strip()
        if steer_text.startswith(PARENT_STEERING):
            # The parent's model wrote this: text for this model, with none of the operator's
            # verbs or directives.
            said = steer_text.removeprefix(PARENT_STEERING).strip()
            state.settled.restart()
            self.log(f"  injecting the parent's steer ({len(said)} chars)")
            self.emit(journal_operator.SteerFromParent(chars=len(said), text=said))
            conversation.notice(steer_text, origin="parent")
            return None
        action = self.operator_steer(
            conversation, turn, state, text, heading=heading, images=images, message_id=message_id
        )
        if action is None or isinstance(action, str):
            return action
        # A stop or the turn limit can leave the worker without another pre-call snapshot.
        save_snapshot = self.parallel().save_snapshot
        if next_turn is None:
            next_turn = turn + 1
        save_snapshot(state, conversation.to_wire(snapshot=True), next_turn=next_turn)
        if self.review is not None and (
            notice := self.review.target_notice(state, action, turn=turn)
        ):
            conversation.notice(notice)
            save_snapshot(state, conversation.to_wire(snapshot=True), next_turn=next_turn)
        return None

    def tell_operator(self, line: str) -> None:
        """Say a line to the operator: in the run's log and as feedback on the journal."""
        self.log(f"  {line}")
        self.emit(journal_operator.SteerFeedback(text=line))

    def operator_steer(
        self,
        conversation: loop_conversation.Conversation,
        turn: int,
        state: loop_state.LoopState,
        text: str,
        *,
        heading: str,
        images: tuple[operator_input.ImageRef, ...] = (),
        message_id: str = "",
    ) -> str | review_gate.PreparedReview | None:
        """Take the operator's own words: a verb, a review, a directive, or an instruction.

        Args:
            conversation: The run's conversation.
            turn: The turn just completed.
            state: The loop state.
            text: The steer as the operator sent it; blank only beside images.
            heading: The notice introducing the operator's instruction.
            images: The images sent with it, which only an instruction carries.
            message_id: The id its front-end gave the steer, journaled with an instruction.

        Returns:
            A verb's name, the review for the panel, or None for a handled steer.
        """
        before = len(conversation)
        action = self._route_steer(
            conversation, turn, state, text, heading=heading, images=images, message_id=message_id
        )
        if any(
            isinstance(item, loop_conversation.Notice) and item.origin == "operator"
            for message in conversation.messages[before:]
            if isinstance(message, loop_conversation.UserMessage)
            for item in message.items
        ):
            state.last_steer = (state.last_steer[0] + 1, text)
        return action

    def _route_steer(
        self,
        conversation: loop_conversation.Conversation,
        turn: int,
        state: loop_state.LoopState,
        text: str,
        *,
        heading: str,
        images: tuple[operator_input.ImageRef, ...] = (),
        message_id: str = "",
    ) -> str | review_gate.PreparedReview | None:
        """Route an operator verb, directive or message.

        Args:
            conversation: The run's conversation.
            turn: The turn just completed.
            state: The loop state.
            text: The steer as the operator sent it; blank only beside images.
            heading: The notice introducing the operator's instruction.
            images: The images sent with it.
            message_id: The id its front-end gave the steer.

        Returns:
            A verb's name, the review for the panel, or None for a handled steer.
        """
        steer_text = text.strip()
        if not self._takes_images(steer_text) and images:
            self.tell_operator(
                f"{grammar.plural(len(images), 'image')} not delivered:"
                " only an ordinary instruction carries one"
            )
            images = ()
        if verb := STEER_VERBS.get(steer_text.lower()):
            name, record, line = verb
            self.emit(record())
            self.log(f"  {line}")
            return name
        if (prepared := review_message(self.bridge, steer_text)) is not None:
            if isinstance(prepared, str):
                self.log(prepared)
                self.emit(journal_operator.SteerFeedback(text=prepared))
                return None
            state.settled.restart()
            self.emit(
                _named(journal_operator.SteerInjected(chars=len(text), text=text), message_id)
            )
            conversation.notice(
                f"{heading}\n{prepared.message}", origin="operator", operator_words=(text,)
            )
            return prepared
        # The steer is new work: the idle turns before it say nothing about the turns after.
        state.settled.restart()
        if (
            self.directive(conversation, turn, state, steer_text)
            or self.pin(conversation, state, steer_text)
            or self.skill(conversation, steer_text)
        ):
            return None
        self.log(f"  injecting steering instruction ({len(steer_text)} chars)")
        injected = journal_operator.SteerInjected(chars=len(text), text=text, images=images)
        self.emit(_named(injected, message_id))
        loaded, unshown = stored_images(self.session_dir, images, self.tell_operator)
        conversation.notice(
            f"{heading}\n{steer_text}{unshown}",
            origin="operator",
            operator_words=(text,),
            images=loaded,
        )
        return None

    def _takes_images(self, steer_text: str) -> bool:
        """Return whether the steer is an ordinary instruction, the one kind that carries images."""
        return steer_text.lower() not in STEER_VERBS and not steer_text.startswith("/")

    def skill(self, conversation: loop_conversation.Conversation, steer_text: str) -> bool:
        """Handle a `/<skill> [args]` steer: the skill's full text is injected as the instruction.

        Args:
            conversation: The run's conversation.
            steer_text: The steer as typed.

        Returns:
            True when handled; False when the text names no enabled skill.
        """
        if not steer_text.startswith("/"):
            return False
        found = skills.skill_command(steer_text, self.dispatcher.resolved_skills())
        if found is None:
            return False
        skill, args = found
        self.log(f"  skill steer: {skill.name}")
        self.emit(journal_operator.SteerSkill(name=skill.name, args=args))
        conversation.notice(
            "OPERATOR STEERING (a mid-run instruction from the operator):\n"
            + skills.skill_steer_payload(skill.name, skill.text, args),
            origin="operator",
            # A restart quotes the skill by name: `use_skill` loads its text again.
            operator_words=(skills.skill_steer_instruction(skill.name, args),),
        )
        return True

    def pin(
        self,
        conversation: loop_conversation.Conversation,
        state: loop_state.LoopState,
        steer_text: str,
    ) -> bool:
        """Handle a `/pin` steer.

        A recorded pin is injected as a marked instruction and re-injected after every tier-2
        restart. Over the total cap the instruction is delivered as an ordinary steer, and only
        the durability is refused, loudly.

        Args:
            conversation: The run's conversation.
            state: The loop state holding the pins.
            steer_text: The steer as typed.

        Returns:
            True when handled; False when the text is not a pin directive.
        """
        try:
            instruction = agent6_directive.parse_pin(steer_text)
        except agent6_directive.DirectiveError as exc:
            conversation.notice(notices.render(notices.Topic.PIN, f"nothing pinned: {exc}"))
            self.log(f"  /pin refused: {exc}")
            self.emit(journal_operator.DirectiveRefused(kind="pin", text="", error=str(exc)))
            return True
        if instruction is None:
            return False
        if not try_pin(state.pins, instruction):
            # parse_pin rejects an empty directive, so a refusal here is always the cap.
            self.log(f"  /pin over cap (> {PINS_MAX_CHARS}); delivered as an ordinary steer")
            self.emit(
                journal_operator.DirectiveRefused(
                    kind="pin",
                    text=task_text.clip_title(instruction),
                    error=f"over the {PINS_MAX_CHARS}-char pin cap;"
                    " sent as an ordinary instruction",
                )
            )
            conversation.notice(
                f"OPERATOR STEERING (not pinned: it would pass the {PINS_MAX_CHARS}-char pin cap,"
                " so this instruction is an ordinary steer):\n"
                f"{instruction}",
                origin="operator",
                operator_words=(steer_text,),
            )
            return True
        self.log(f"  pinned instruction ({len(instruction)} chars, {len(state.pins)} pins)")
        self.emit(
            journal_context.PinAdded(
                text=instruction, chars=len(instruction), count=len(state.pins)
            )
        )
        conversation.notice(
            "OPERATOR STEERING (pinned: this instruction survives context compaction"
            " and binds for the rest of the run):\n"
            f"{instruction}",
            origin="operator",
            operator_words=(instruction,),
        )
        return True

    def directive(
        self,
        conversation: loop_conversation.Conversation,
        turn: int,
        state: loop_state.LoopState,
        steer_text: str,
    ) -> bool:
        """Handle a `/parallel` steer: dispatch a valid one, answer a refused one and continue.

        A refusal reaches the model and, as steer feedback, the operator who sent it. What the
        session may start comes before the spec: no form of the line starts a child in a plan.

        Args:
            conversation: The run's conversation.
            turn: The turn just completed.
            state: The loop state.
            steer_text: The steer as typed.

        Returns:
            True when handled; False when the text is ordinary steering to inject.
        """
        if not agent6_directive.is_parallel(steer_text):
            return False
        dispatcher = self.parallel()
        refusal = agent6_directive.no_children(steer_text, self.mode)
        segments: list[agent6_directive.Segment] = []
        # The dispatch of a child refuses whatever the spec says, so the spec is not read there.
        if not refusal and dispatcher.authority.work:
            try:
                segments = agent6_directive.parse_directive(steer_text) or []
            except agent6_directive.DirectiveError as exc:
                refusal = str(exc)
        # The children run while the run goes on; the boundary after they end merges their work.
        started = (
            dispatcher.refused("operator", f"nothing dispatched: {refusal}")
            if refusal
            else dispatcher.dispatch(conversation, turn, state, segments, source="operator")
        )
        conversation.notice("\n".join(parallel_merge.delivery(line) for line in started.messages))
        return True
