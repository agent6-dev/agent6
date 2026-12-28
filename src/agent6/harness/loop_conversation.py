# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The loop-owned conversation: typed messages over the provider wire.

`Conversation` holds the history as typed messages, one shape for every
consumer, and produces the Anthropic-wire dict list only at the boundary.
`to_wire` builds the list providers and snapshots take, with `cache_control`
stamped from the mark positions and assistant blocks verbatim, so thinking
blocks and unknown block types round-trip. `from_wire` accepts exactly the
shapes the loop writes and fails loudly on anything else.

Pair safety is structural: a `tool_use` message can only be followed by
`results` covering exactly its ids, `pop_quiet_assistant` removes only a
message with no tool calls, `restart` keeps whole messages, and compaction
rewrites result content in place. No operation strands a `tool_use`.

Rolling cache breakpoints: Anthropic bills a request's prefix up to a
`cache_control` breakpoint at 0.1x once cached (1.25x to write), and the
conversation dominates input tokens in a long run. The roll keeps two marks,
the previous call's position (the guaranteed hit) and the last user message's
final block (the next write), for four breakpoints with the provider's two
static ones, Anthropic's per-request maximum. Marks persist into resume
snapshots; tier-1 elision costs one re-write on the next call. OpenAI-format
providers never forward the field.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import json
from collections.abc import Buffer, Callable, Iterable, Sequence
from typing import Any, Literal

import pydantic

from agent6 import errors, json_shape, kinds, media, operator_input, unicode_text
from agent6.prompts import notices
from agent6.sessions import outputs as session_outputs

TaskSource = Literal["harness", "operator", "model", "panel"]
NoticeOrigin = TaskSource | Literal["contract", "parent", "plan", "reply_count", "restart"]
# Reloads an operator's image a snapshot names; a string says why it cannot be shown.
ImageLoader = Callable[[operator_input.ImageRef], "kinds.MediaAttachment | str"]

_EPHEMERAL = {"type": "ephemeral"}
# Why an older image leaves a request: `media.AttachmentBudget` counts the newest first.
_OVER_BUDGET = "a request holds at most four images and 4 MiB of images, 2 MiB each"
_SEEN_OVER_BUDGET = (
    f"it was in an earlier request and is no longer in the request, because {_OVER_BUDGET}"
)


def image_block(image: kinds.MediaAttachment) -> dict[str, Any]:
    """Return the wire block that carries an image or a document inline.

    Args:
        image: The media.

    Returns:
        The block tool results and operator messages share.
    """
    return {
        "type": image.modality,
        "source": {
            "type": "base64",
            "media_type": image.media_type,
            "data": base64.b64encode(image.data).decode("ascii"),
        },
    }


def unshown_image_line(ref: operator_input.ImageRef, reason: str) -> str:
    """Return the line that stands in a message for an operator image the model is not shown.

    Args:
        ref: The image.
        reason: Why it is not shown, as a clause.

    Returns:
        The line, naming the image as its label in the message does.
    """
    return f"[{ref.label()} is not shown: {reason}]"


def image_ref(image: kinds.MediaAttachment) -> operator_input.ImageRef:
    """Return the reference that names an operator's image."""
    return operator_input.ImageRef.model_validate(
        {"media_type": image.media_type, "byte_size": image.byte_size, "sha256": image.sha256}
    )


@dataclasses.dataclass(frozen=True, slots=True)
class ToolUse:
    """One tool call from an assistant message, parsed once from the raw blocks.

    Attributes:
        id: The provider's tool_use id.
        name: The tool's name.
        input: Whatever the provider parsed; the dispatcher's schema validation
            owns its shape.
    """

    id: str
    name: str
    input: Any


@dataclasses.dataclass(frozen=True, slots=True)
class ToolResultItem:
    """One tool_result block.

    Attributes:
        tool_use_id: The id the wire carries.
        content: The result text.
        for_call: The ToolUse it answers, paired at construction so compaction
            never rebuilds an id index; in-memory only.
        attachments: The media in result order, kept separately from the text.
        unshown_answer: Operator words the tool payload cap or repeat stub omitted.
        outputs: Saved text the model can read again.
    """

    tool_use_id: str
    content: str
    for_call: ToolUse
    attachments: tuple[kinds.MediaAttachment, ...] = ()
    unshown_answer: str | None = None
    outputs: tuple[session_outputs.OutputRef, ...] = ()

    @property
    def context_chars(self) -> int:
        """The text size and the context reserved for every attachment."""
        return len(self.content) + media.MEDIA_CONTEXT_CHARS * len(self.attachments)


@dataclasses.dataclass(frozen=True, slots=True)
class Notice:
    """Harness or operator text in a user message.

    The initial task, nudges, critiques, steering and the tier-2 restart summary
    are notices. Snapshots and requests to Claude Code keep the origin. Other providers
    receive plain text.

    Attributes:
        text: The text.
        origin: Who delivered the notice. A local summary is a `restart`, a steer or an answer
            from the parent run a `parent`.
        operator_words: Verbatim inputs within a rendered task, steer, answer notice or restart.
        result_index: Zero-based position of this answer's capped result in the same message.
        images: The images the operator sent with the text, which names each by its label.
        outputs: Saved output a verify notice names.
    """

    text: str
    origin: NoticeOrigin = "harness"
    operator_words: tuple[str, ...] = ()
    result_index: int | None = None
    images: tuple[kinds.MediaAttachment, ...] = ()
    outputs: tuple[session_outputs.OutputRef, ...] = ()

    def __post_init__(self) -> None:
        # Harness and operator text enters the conversation here, valid for every writer after.
        object.__setattr__(self, "text", unicode_text.valid_unicode(self.text))
        object.__setattr__(self, "operator_words", unicode_text.valid_unicode(self.operator_words))


@dataclasses.dataclass(frozen=True, slots=True)
class AssistantMessage:
    """One assistant message.

    Attributes:
        raw_content: The verbatim block tuple the provider returned; tool_use ids,
            thinking blocks and unknown block types round-trip untouched.
        tool_uses: The parsed tool_use view of those blocks.
    """

    raw_content: tuple[Any, ...]
    tool_uses: tuple[ToolUse, ...]

    def without_thinking(self) -> tuple[AssistantMessage, int]:
        """Remove thinking and redacted thinking without changing any tool calls.

        Returns:
            The stripped reply and the number of characters removed.
        """
        kept: list[object] = []
        removed = 0
        for b in self.raw_content:
            if json_shape.is_object(b) and b.get("type") in ("thinking", "redacted_thinking"):
                removed += sum(len(str(v)) for k, v in b.items() if k != "type" and v is not None)
            else:
                kept.append(b)
        if len(kept) == len(self.raw_content):
            return self, 0
        return AssistantMessage(tuple(kept), self.tool_uses), removed

    def is_substantive(self) -> bool:
        """Return whether the message carries visible text or a tool call.

        An empty or thinking-only message is dead context: Anthropic rejects empty
        assistant content and strict OpenAI-compatible backends refuse the
        translation.

        Returns:
            True when a text block has content or a tool_use block is present.
        """
        return any(
            json_shape.is_object(b)
            and (
                (b.get("type") == "text" and str(b.get("text", "")).strip())
                or b.get("type") == "tool_use"
            )
            for b in self.raw_content
        )


@dataclasses.dataclass(frozen=True, slots=True)
class UserMessage:
    """One user message.

    Attributes:
        items: Tool results and notices in wire order, results first.
    """

    items: tuple[ToolResultItem | Notice, ...]

    @property
    def plan_text(self) -> str | None:
        """Return the standalone planner notice, including its header."""
        if len(self.items) != 1 or not isinstance(notice := self.items[0], Notice):
            return None
        if notice.origin == "plan":
            return notice.text
        return None


Message = AssistantMessage | UserMessage


def latest_plan(messages: Sequence[Message]) -> UserMessage | None:
    """Return the most recent saved plan notice, if the planner has seen one."""
    return next(
        (m for m in reversed(messages) if isinstance(m, UserMessage) and m.plan_text is not None),
        None,
    )


def _parse_tool_uses(blocks: Sequence[object]) -> tuple[ToolUse, ...]:
    return tuple(
        ToolUse(id=str(b.get("id", "")), name=str(b.get("name", "")), input=b.get("input", {}))
        for b in blocks
        if json_shape.is_object(b) and b.get("type") == "tool_use"
    )


def _result_ids(message: UserMessage) -> list[str]:
    return [it.tool_use_id for it in message.items if isinstance(it, ToolResultItem)]


def _results_first[T](items: Sequence[T], *, key: Callable[[T], object] = lambda it: it) -> list[T]:
    """Return the items with tool results first and notices after, each in order.

    Args:
        items: A user message's items, or pairs the key maps to an item.
        key: Reads the item from an element.

    Returns:
        The stable partition.
    """
    return sorted(items, key=lambda it: isinstance(key(it), Notice))


class Conversation:
    """The history as frozen messages plus the rolling cache-mark pair.

    Marks are (message index, item index) positions into user messages; `to_wire`
    stamps `cache_control` there. They live here rather than on the items
    because breakpoint placement moves as the tail grows, while the messages are
    history.
    """

    __slots__ = ("_after_results", "_marks", "_messages")

    def __init__(self) -> None:
        self._after_results: str | None = None
        self._messages: list[Message] = []
        self._marks: list[tuple[int, int]] = []

    # ---- reads ----------------------------------------------------------

    @property
    def messages(self) -> tuple[Message, ...]:
        """The messages, as a copy: no caller appends around the guarded mutators."""
        return tuple(self._messages)

    def __len__(self) -> int:
        return len(self._messages)

    def complete(self, *, keep_reply: bool = False) -> Conversation:
        """Return the history up to the last complete turn, with its cache marks.

        Args:
            keep_reply: Leave even a prose reply after an endpoint summary of its request.

        Returns:
            This conversation, or its prefix without the assistant awaiting tool results.
        """
        if (
            self._messages
            and isinstance(last := self._messages[-1], AssistantMessage)
            and (keep_reply or last.tool_uses)
        ):
            prefix = Conversation()
            prefix._messages = self._messages[:-1]
            # Only user blocks carry marks.
            prefix._marks = self._marks.copy()
            return prefix
        return self

    # ---- appends (each preserves pair safety) ---------------------------

    def _require_no_open_call(self, what: str) -> None:
        if (
            self._messages
            and isinstance(prev := self._messages[-1], AssistantMessage)
            and prev.tool_uses
        ):
            raise ValueError(
                f"conversation invariant: cannot append {what} after an unanswered"
                " tool_use message; append its results first"
            )

    def assistant(self, raw_blocks: Iterable[object]) -> AssistantMessage:
        """Append the assistant message exactly as the provider returned it.

        Args:
            raw_blocks: The provider's content blocks.

        Returns:
            The appended message.

        Raises:
            ValueError: A previous message's tool calls have no results yet.
        """
        self._require_no_open_call("an assistant message")
        blocks = tuple(raw_blocks)
        message = AssistantMessage(raw_content=blocks, tool_uses=_parse_tool_uses(blocks))
        self._messages.append(message)
        if not message.tool_uses and message.is_substantive():
            self._deliver_restart_notice()
        return message

    def results(self, items: Sequence[ToolResultItem | Notice]) -> None:
        """Append the user message answering the preceding tool_use message.

        The wire requires a user message to lead with its tool_result blocks, so
        notices are moved after the results here rather than trusted per call
        site.

        Args:
            items: The results, covering exactly the pending tool_use ids in
                order, plus any notices.

        Raises:
            ValueError: The result ids do not answer the pending tool_use ids.
        """
        prev = self._messages[-1] if self._messages else None
        want = [tu.id for tu in prev.tool_uses] if isinstance(prev, AssistantMessage) else []
        message = UserMessage(items=tuple(_results_first(items)))
        if _result_ids(message) != want:
            raise ValueError(
                f"conversation invariant: tool_result ids {_result_ids(message)} do not"
                f" answer the pending tool_use ids {want}"
            )
        self._messages.append(message)
        self._deliver_restart_notice()

    @property
    def pending_notice_chars(self) -> int:
        """Count the restart text reserved after the waiting reply or tool result."""
        return len(self._after_results or "")

    def _deliver_restart_notice(self) -> None:
        if self._after_results is not None:
            self.notice(self._after_results, origin="restart")
            self._after_results = None

    def adopt(
        self,
        block: dict[str, Any],
        keep: Sequence[Message],
        notice: str,
        *,
        awaiting_reply: bool = False,
    ) -> None:
        """Put the endpoint's block before the kept turns and the restart notice after them.

        Args:
            block: The unmodified summary block.
            keep: Messages after the request the block covers.
            awaiting_reply: The response to the summarized request has yet to enter history.
            notice: The task and restart instructions to repeat after the last complete turn.
        """
        self._messages.clear()
        self._marks.clear()
        self.assistant([block])
        self._messages.extend(keep)
        if awaiting_reply or (
            keep and isinstance(last := keep[-1], AssistantMessage) and last.tool_uses
        ):
            self._after_results = notice
        else:
            self.notice(notice, origin="restart")

    def unsign(self, notice: Callable[[str], str]) -> None:
        """Replace a leading summary block with a notice any route can read.

        Args:
            notice: Build the notice from the summary text.
        """
        first = self._messages[0] if self._messages else None
        if (
            isinstance(first, AssistantMessage)
            and len(first.raw_content) == 1
            and first.raw_content[0].get("type") == "compaction"
        ):
            text = notice(str(first.raw_content[0].get("content", "")))
            self._messages[0] = UserMessage(items=(Notice(text, "restart"),))

    def notice(
        self,
        text: str,
        *,
        origin: NoticeOrigin = "harness",
        operator_words: tuple[str, ...] = (),
        images: tuple[kinds.MediaAttachment, ...] = (),
        outputs: tuple[session_outputs.OutputRef, ...] = (),
    ) -> None:
        """Append harness or operator text as its own user message.

        Args:
            text: The notice.
            origin: `operator` for the task, a steer or an answer; `parent` for a parent's
                steer or answer.
            operator_words: The operator input without its harness framing.
            images: The images the operator sent with the text.
            outputs: The saved output a verify notice names.
        """
        self._append_notices(
            (Notice(text, origin, operator_words, images=images, outputs=outputs),)
        )

    def show_plan(self, text: str, *, restarted: bool) -> bool:
        """Show a changed plan without duplicating the notice kept by a restart.

        Args:
            text: The plan notice from disk, including its header.
            restarted: The history holds at most one retained plan notice.

        Returns:
            Whether the plan notice changed.
        """
        saved = latest_plan(self._messages)
        if saved is not None and saved.plan_text == text:
            return False
        if restarted and saved is not None:
            self._messages[self._messages.index(saved)] = UserMessage((Notice(text, "plan"),))
        else:
            self.notice(text, origin="plan")
        return True

    def latest_notice(self, topic: notices.Topic) -> str | None:
        """Return the newest harness notice on the topic, as far as the history still holds it.

        Args:
            topic: The subject to find.

        Returns:
            The notice's text, or None when a restart replaced it or none was shown.
        """
        for message in reversed(self._messages):
            if isinstance(message, UserMessage):
                for item in reversed(message.items):
                    if (
                        isinstance(item, Notice)
                        and item.origin == "harness"
                        and item.text.startswith(topic.opener)
                    ):
                        return item.text
        return None

    @property
    def initiator(self) -> str:
        """Who the next call answers: `user` when operator text arrived since the last reply.

        A harness notice after the operator's text (a gate baseline, a presence note) does
        not make the turn the harness's; a nudge after the model's own reply does.
        """
        for message in reversed(self._messages):
            if isinstance(message, AssistantMessage):
                break
            if any(isinstance(it, Notice) and it.origin == "operator" for it in message.items):
                return "user"
        return "agent"

    def _append_notices(self, items: tuple[ToolResultItem | Notice, ...]) -> None:
        self._require_no_open_call("a notice")
        self._messages.append(UserMessage(items=items))

    def pop_quiet_assistant(self) -> None:
        """Drop a trailing non-substantive assistant message.

        Such a message has no tool_uses, so no pair can split; any other tail is left
        alone.
        """
        if (
            self._messages
            and isinstance(last := self._messages[-1], AssistantMessage)
            and not last.is_substantive()
        ):
            self._messages.pop()
            self._deliver_restart_notice()

    def restart(
        self,
        summary_text: str,
        keep: Sequence[Message] = (),
        *,
        quotes: tuple[str, ...] = (),
        endpoint_opening: UserMessage | None = None,
    ) -> None:
        """Replace the history with a restart notice and paired messages.

        Args:
            summary_text: The rendered restart, including any quoted operator words.
            keep: The turns and pending inputs to replay.
            quotes: The quotes in the notice, for selection on a subsequent restart.
            endpoint_opening: The opening task to repeat on the endpoint route.

        Raises:
            ValueError: The kept tail starts with results whose calls are missing.
        """
        if keep and isinstance(keep[0], UserMessage) and _result_ids(keep[0]):
            raise ValueError("conversation invariant: a kept tail cannot lead with tool_results")
        notice = UserMessage(items=(Notice(summary_text, "restart", quotes),))
        opening = [endpoint_opening] if endpoint_opening is not None else []
        self._messages[:] = [*opening, notice, *keep]
        self._marks = [m for m in self._marks if opening and m[0] == 0]

    def strip_thinking(self, message_idx: int) -> int:
        """Drop the thinking blocks from one assistant message, in place.

        The tool_use blocks survive verbatim, so pairing is untouched.

        Args:
            message_idx: The assistant message's index.

        Returns:
            The characters removed, 0 when the message had no thinking.

        Raises:
            ValueError: The index names a user message.
        """
        message = self._messages[message_idx]
        if not isinstance(message, AssistantMessage):
            raise ValueError("strip_thinking targets an assistant message")
        self._messages[message_idx], removed = message.without_thinking()
        return removed

    def set_result_content(
        self,
        message_idx: int,
        item_idx: int,
        content: str,
        *,
        attachments: tuple[kinds.MediaAttachment, ...] | None = None,
        outputs: tuple[session_outputs.OutputRef, ...] | None = None,
    ) -> None:
        """Rewrite one tool_result's content in place.

        The id and pairing are untouched, so the wire stays balanced.

        Args:
            message_idx: The user message's index.
            item_idx: The result's index in the message.
            content: The new content.
            attachments: The remaining media, or None to keep all attachments.
            outputs: Saved texts the placeholder names, or None to keep the same references.

        Raises:
            ValueError: The position is not a tool_result in a user message.
        """
        message = self._messages[message_idx]
        if not isinstance(message, UserMessage):
            raise ValueError("set_result_content targets a user message")
        item = message.items[item_idx]
        if not isinstance(item, ToolResultItem):
            raise ValueError("set_result_content targets a tool_result")
        items = list(message.items)
        items[item_idx] = dataclasses.replace(
            item,
            content=content,
            attachments=item.attachments if attachments is None else attachments,
            outputs=item.outputs if outputs is None else outputs,
        )
        self._messages[message_idx] = UserMessage(items=tuple(items))

    def refuse_attachments(
        self, message_idx: int, item_idx: int, item: ToolResultItem, refusals: dict[int, str]
    ) -> None:
        """Remove refused attachments without dropping other content.

        Args:
            message_idx: The user message's index.
            item_idx: The result's index in the message.
            item: The result to update.
            refusals: Each refused attachment's index and reason.
        """
        if item.for_call.name == "read_file":
            content = refusals[0]
        else:
            content = _refused_image_labels(item, refusals)
        kept = tuple(a for i, a in enumerate(item.attachments) if i not in refusals)
        self.set_result_content(message_idx, item_idx, content, attachments=kept)

    def drop_notice_images(
        self,
        message_idx: int,
        item_idx: int,
        drop: Callable[[kinds.MediaAttachment], str],
    ) -> tuple[str, ...]:
        """Take images out of an operator's notice, leaving a line that says why for each.

        Args:
            message_idx: The user message's index.
            item_idx: The notice's index in the message.
            drop: Returns why an image is not shown, or "" to keep it; called newest first.

        Returns:
            The lines added to the notice, one per dropped image.

        Raises:
            ValueError: The position is not a notice in a user message.
        """
        message = self._messages[message_idx]
        if not isinstance(message, UserMessage):
            raise ValueError("drop_notice_images targets a user message")
        item = message.items[item_idx]
        if not isinstance(item, Notice):
            raise ValueError("drop_notice_images targets a notice")
        reasons = {id(image): drop(image) for image in reversed(item.images)}
        lines = tuple(
            unshown_image_line(image_ref(image), reasons[id(image)])
            for image in item.images
            if reasons[id(image)]
        )
        if not lines:
            return ()
        items = list(message.items)
        items[item_idx] = dataclasses.replace(
            item,
            text="\n".join(
                (item.text, *(notices.render(notices.Topic.MEDIA, line) for line in lines))
            ),
            images=tuple(image for image in item.images if not reasons[id(image)]),
        )
        self._messages[message_idx] = UserMessage(items=tuple(items))
        return lines

    def limit_attachments(self, *, append_only: bool = False) -> tuple[tuple[str, str], ...]:
        """Keep attachments inside the outbound request limits.

        Args:
            append_only: Give previously delivered media priority over new results.

        Returns:
            The call IDs and refusal texts of attachments replaced in canonical history; an
            operator's image has no call ID.
        """
        budget = media.AttachmentBudget(append_only=append_only)
        refused: list[tuple[str, str]] = []
        positions = range(len(self._messages))
        # The newest reply answered a request that held every message before it.
        reply = max(
            (i for i in positions if isinstance(self._messages[i], AssistantMessage)), default=-1
        )
        for mi in positions if append_only else reversed(positions):
            message = self._messages[mi]
            if not isinstance(message, UserMessage):
                continue
            indices = range(len(message.items))
            for ii in indices if append_only else reversed(indices):
                item = message.items[ii]
                if isinstance(item, Notice):
                    why = _SEEN_OVER_BUDGET if mi < reply else _OVER_BUDGET
                    lines = self.drop_notice_images(
                        mi, ii, lambda image, why=why: why if budget.refusal(image) else ""
                    )
                    refused.extend(("", line) for line in lines)
                elif item.attachments:
                    file = item.for_call.name == "read_file"
                    refusals = {
                        i: reason
                        for i, attachment in enumerate(item.attachments)
                        if (reason := budget.refusal(attachment, seen=mi < reply, file=file))
                    }
                    if refusals:
                        self.refuse_attachments(mi, ii, item, refusals)
                        refused.extend((item.tool_use_id, reason) for reason in refusals.values())
        return tuple(refused)

    # ---- rolling cache breakpoints --------------------------------------

    def roll_cache_marks(self) -> None:
        """Advance the rolling cache-mark pair.

        The newest existing mark stays (the previous call's write, the guaranteed hit)
        and the final item of the newest user message is marked (the new write).
        Idempotent, so a crash-resume re-issuing the same call keeps its
        positions; positions survive content rewrites.
        """
        target: tuple[int, int] | None = None
        for m_idx in range(len(self._messages) - 1, -1, -1):
            message = self._messages[m_idx]
            # Assistant raw blocks are verbatim history and are never stamped.
            if isinstance(message, UserMessage) and message.items:
                target = (m_idx, len(message.items) - 1)
                break
        if target is None:
            self._marks = []
            return
        # The newest non-target mark is the previous call's breakpoint; the newest mark
        # is the target itself when nothing was appended.
        prev = next((m for m in reversed(self._marks) if m != target), None)
        self._marks = ([prev] if prev is not None else []) + [target]

    # ---- the wire boundary ----------------------------------------------

    def to_wire(self, *, snapshot: bool = False, origins: bool = False) -> list[dict[str, Any]]:
        """Return the provider or snapshot message list.

        Args:
            snapshot: Include notice origins, operator words and saved outputs for resume.
            origins: Include notice origins, for a provider that reads them.

        Returns:
            Fresh dicts for user messages with `cache_control` stamped at the mark
            positions, the verbatim raw blocks for assistant messages.
        """
        marks = set(self._marks)
        out: list[dict[str, Any]] = []
        for m_idx, message in enumerate(self._messages):
            if isinstance(message, AssistantMessage):
                out.append({"role": "assistant", "content": list(message.raw_content)})
                continue
            blocks: list[dict[str, Any]] = []
            for i_idx, item in enumerate(message.items):
                if isinstance(item, ToolResultItem):
                    block: dict[str, Any] = {
                        "type": "tool_result",
                        "tool_use_id": item.tool_use_id,
                        "content": (
                            [
                                {"type": "text", "text": item.content},
                                *map(image_block, item.attachments),
                            ]
                            if item.attachments
                            else item.content
                        ),
                    }
                    if snapshot and item.unshown_answer is not None:
                        block["unshown_answer"] = item.unshown_answer
                else:
                    block = {"type": "text", "text": item.text}
                    if (snapshot or origins) and item.origin != "harness":
                        block["origin"] = item.origin
                    if snapshot and item.operator_words:
                        block["operator_words"] = list(item.operator_words)
                    if snapshot and item.result_index is not None:
                        block["result_index"] = item.result_index
                if snapshot and item.outputs:
                    block["outputs"] = [ref.model_dump(mode="json") for ref in item.outputs]
                blocks.append(block)
                if isinstance(item, Notice):
                    blocks.extend(image_block(image) for image in item.images)
                if (m_idx, i_idx) in marks:
                    # The item's last block, so the cached prefix covers its images.
                    blocks[-1]["cache_control"] = dict(_EPHEMERAL)
            out.append({"role": "user", "content": blocks})
        return out

    @classmethod
    def from_wire(
        cls, messages: Sequence[object], *, load_image: ImageLoader | None = None
    ) -> Conversation:
        """Parse a persisted message list.

        A message in canonical order round-trips byte-for-byte through `to_wire`; a
        notice ahead of its results is moved after them on load, each mark kept
        on its own block. A snapshot holds an operator's image as its reference: the
        loader's image returns to its notice, and one it cannot load becomes a line there.

        Args:
            messages: The snapshot's message list.
            load_image: Reloads an operator's image from the session's attachments; without
                one, a referenced image is not shown.

        Returns:
            The conversation with its marks.

        Raises:
            ValueError: A message has a shape this loop cannot have written.
        """
        conv = cls()
        marks: list[tuple[int, int]] = []
        for m_idx, msg in enumerate(messages):
            where = f"message {m_idx}"
            if not json_shape.is_object(msg) or set(msg) != {"role", "content"}:
                raise ValueError(f"malformed conversation: {where} is not a role/content object")
            role, content = msg["role"], msg["content"]
            if not json_shape.is_array(content):
                raise ValueError(f"malformed conversation: {where} content is not a block list")
            if role == "assistant":
                conv.assistant(content)
                continue
            if role != "user":
                raise ValueError(f"malformed conversation: {where} has role {role!r}")
            prev = conv._messages[-1] if conv._messages else None
            pending = list(prev.tool_uses) if isinstance(prev, AssistantMessage) else []
            parsed: list[tuple[ToolResultItem | Notice, bool]] = []
            for i_idx, block in enumerate(content):
                at = f"{where} block {i_idx}"
                if not json_shape.is_object(block):
                    raise ValueError(f"malformed conversation: {at} is not a block object")
                last = parsed[-1][0] if parsed else None
                # An operator's image follows the text it came with.
                if block.get("type") == "image" and isinstance(last, Notice):
                    notice = _with_image(last, block, load_image, where=at)
                    parsed[-1] = (notice, parsed[-1][1] or _block_mark(block, where=at))
                    continue
                item = _parse_user_block(block, pending, where=at)
                parsed.append((item, _block_mark(block, where=at)))
            # Canonicalize before recording positions, so each mark stays on its block.
            parsed = _results_first(parsed, key=lambda pair: pair[0])
            for i_idx, (_, marked) in enumerate(parsed):
                if marked:
                    marks.append((m_idx, i_idx))
            items = [item for item, _ in parsed]
            if any(isinstance(it, ToolResultItem) for it in items):
                conv.results(items)  # validates the pairing against the tool_use message
            else:
                conv._append_notices(tuple(items))
        conv._marks = marks
        return conv


def _snapshot_ref(source: dict[str, object]) -> operator_input.ImageRef:
    """Return the reference a snapshot keeps in place of an operator image's bytes."""
    return operator_input.ImageRef.model_validate(
        {key: source.get(key) for key in ("media_type", "byte_size", "sha256")}
    )


def referenced_images(messages: Sequence[object]) -> tuple[operator_input.ImageRef, ...]:
    """Return the operator images a snapshot's messages name, in order.

    Args:
        messages: A snapshot's or a checkpoint's message list.

    Returns:
        The references; a block that is not a well-formed reference is left out.
    """
    refs: list[operator_input.ImageRef] = []
    for message in messages:
        content = message.get("content") if json_shape.is_object(message) else None
        for block in content if json_shape.is_array(content) else ():
            if not json_shape.is_object(block) or block.get("type") != "image":
                continue
            source = block.get("source")
            if json_shape.is_object(source) and source.get("payload_omitted") is True:
                with contextlib.suppress(ValueError):
                    refs.append(_snapshot_ref(source))
    return tuple(refs)


def referenced_outputs(messages: Sequence[object]) -> tuple[session_outputs.OutputRef, ...]:
    """Return the saved output references in a checkpoint's tool results and verify notices."""
    refs: list[session_outputs.OutputRef] = []
    for message in messages:
        if not json_shape.is_object(message) or message.get("role") != "user":
            continue
        content = message.get("content")
        for block in content if json_shape.is_array(content) else ():
            if not json_shape.is_object(block) or block.get("type") not in ("text", "tool_result"):
                continue
            outputs = block.get("outputs")
            for ref in outputs if json_shape.is_array(outputs) else ():
                with contextlib.suppress(ValueError):
                    refs.append(session_outputs.OutputRef.model_validate(ref))
    return tuple(refs)


def _with_image(
    notice: Notice, block: dict[str, object], load_image: ImageLoader | None, *, where: str
) -> Notice:
    """Return the notice with the image a following wire block carries or names.

    Args:
        notice: The notice the image came with.
        block: The image block: inline base64, or the reference a snapshot keeps.
        load_image: Reloads a referenced image.
        where: The block's position, for the error.

    Returns:
        The notice with the image, or with the line that says why it is not shown.

    Raises:
        ValueError: The block is neither shape.
    """
    source = block.get("source")
    if set(block) - {"cache_control"} != {"type", "source"} or not json_shape.is_object(source):
        raise ValueError(f"malformed conversation: {where} is not an image block")
    try:
        if source.get("payload_omitted") is True:
            ref = _snapshot_ref(source)
            loaded = load_image(ref) if load_image is not None else "its file was not reloaded"
            if isinstance(loaded, str):
                line = notices.render(notices.Topic.MEDIA, unshown_image_line(ref, loaded))
                return dataclasses.replace(notice, text=f"{notice.text}\n{line}")
        else:
            encoded, media_type = source.get("data"), source.get("media_type")
            if (
                set(source) != {"type", "media_type", "data"}
                or source["type"] != "base64"
                or not isinstance(encoded, (str, Buffer))
                or not isinstance(media_type, str)
            ):
                raise ValueError("not a base64 source")
            data = base64.b64decode(encoded, validate=True)
            loaded = kinds.MediaAttachment(data, media_type, "")
            image_ref(loaded)  # an operator's image is never a document
    except pydantic.ValidationError as exc:
        words = errors.validation_words(exc)
        raise ValueError(f"malformed conversation: {where}: {words}") from exc
    except (ValueError, TypeError) as exc:
        raise ValueError(f"malformed conversation: {where} is not an image block") from exc
    return dataclasses.replace(notice, images=(*notice.images, loaded))


def _block_mark(block: dict[str, object], *, where: str) -> bool:
    """Return whether a user block carries the cache mark.

    Args:
        block: The wire block.
        where: The block's position, for the error.

    Returns:
        True when the block is marked.

    Raises:
        ValueError: The mark is not the ephemeral one.
    """
    if "cache_control" not in block:
        return False
    if block["cache_control"] != _EPHEMERAL:
        raise ValueError(f"malformed conversation: {where} has a non-ephemeral cache_control")
    return True


def saved_words(value: object) -> tuple[str, ...] | None:
    """Return all operator strings in order, or None for a malformed list."""
    if not json_shape.is_array(value):
        return None
    words: list[str] = []
    for word in value:
        if not isinstance(word, str):
            return None
        words.append(word)
    return tuple(words)


def _parse_user_block(
    block: dict[str, object], pending: list[ToolUse], *, where: str
) -> ToolResultItem | Notice:
    """Return the typed item for one user-message wire block.

    Args:
        block: The wire block.
        pending: The preceding assistant message's unanswered tool_uses; a result
            consumes the first.
        where: The block's position, for the error.

    Returns:
        The notice or the result.

    Raises:
        ValueError: The block is not a plain text or tool_result block, or answers
            a tool_use that is not the next open call.
    """
    keys = set(block) - {"cache_control", "outputs"}
    outputs = block.get("outputs", [])
    if not json_shape.is_array(outputs):
        raise ValueError(f"malformed conversation: {where} has invalid output references")
    try:
        refs = tuple(session_outputs.OutputRef.model_validate(ref) for ref in outputs)
    except pydantic.ValidationError as exc:
        words = errors.validation_words(exc)
        raise ValueError(f"malformed conversation: {where}: {words}") from exc
    if block.get("type") == "text":
        text = block.get("text")
        origin = block.get("origin", "harness")
        words = saved_words(block.get("operator_words", []))
        result_index = None
        if "result_index" in keys:
            result_index = block["result_index"]
            if type(result_index) is not int or result_index < 0:
                raise ValueError(f"malformed conversation: {where} is not a plain text block")
        if (
            keys - {"origin", "operator_words", "result_index"} != {"type", "text"}
            or not isinstance(text, str)
            or words is None
            or origin
            not in (
                "contract",
                "harness",
                "model",
                "operator",
                "panel",
                "parent",
                "plan",
                "reply_count",
                "restart",
            )
        ):
            raise ValueError(f"malformed conversation: {where} is not a plain text block")
        return Notice(text, origin, words, result_index, outputs=refs)
    if block.get("type") == "tool_result":
        tool_use_id = block.get("tool_use_id")
        content = block.get("content")
        answer = None
        if "unshown_answer" in keys:
            answer = block["unshown_answer"]
            if not isinstance(answer, str):
                raise ValueError(
                    f"malformed conversation: {where} is not a plain tool_result block"
                )
        if (
            keys - {"unshown_answer"} != {"type", "tool_use_id", "content"}
            or not isinstance(tool_use_id, str)
            or not (isinstance(content, str) or json_shape.is_array(content))
        ):
            raise ValueError(f"malformed conversation: {where} is not a plain tool_result block")
        if not pending or pending[0].id != tool_use_id:
            raise ValueError(
                f"malformed conversation: {where} answers tool_use {tool_use_id!r}, which is not"
                " the next open call"
            )
        call = pending.pop(0)
        text, attachments = _parse_result_content(content, call)
        return ToolResultItem(tool_use_id, text, call, attachments, answer, refs)
    raise ValueError(f"malformed conversation: {where} has unsupported type {block.get('type')!r}")


def _refused_image_labels(item: ToolResultItem, refusals: dict[int, str]) -> str:
    """Mark only the affected images, even if the server quotes one of our labels.

    Args:
        item: The text and images in reply order.
        refusals: The attachment indices that lost their place, with reasons.

    Returns:
        The text with the refused labels in their original positions.
    """
    content = item.content
    if item.attachments[0].result_block is not None:
        result = json.loads(content)
        if blocks := result.get("content"):
            for i in refusals:
                block = blocks[item.attachments[i].result_block]
                block["text"] = block["text"][:-1] + ": not shown]"
            return json.dumps(result, ensure_ascii=False)
    # A text cap can fold the blocks into one excerpt.
    offset = 0
    for i, image in enumerate(item.attachments):
        label = f"[{image.media_type}, {image.byte_size} bytes]"
        start = content.find(label, offset)
        if start < 0:
            continue
        offset = start + len(label)
        if i in refusals:
            content = content[: offset - 1] + ": not shown]" + content[offset:]
    return content


def _parse_result_content(
    content: str | list[object], call: ToolUse
) -> tuple[str, tuple[kinds.MediaAttachment, ...]]:
    """Parse text or a text-plus-media result at the wire boundary.

    Args:
        content: The result's wire content.
        call: The answered tool call, carrying the source path.

    Returns:
        The text and attachments in wire order.

    Raises:
        ValueError: The content is not a supported result shape.
    """
    if isinstance(content, str):
        return content, ()
    if (
        len(content) < 2
        or not json_shape.is_object(text_block := content[0])
        or set(text_block) != {"type", "text"}
        or text_block["type"] != "text"
        or not isinstance(text := text_block["text"], str)
    ):
        raise ValueError("malformed conversation: not a text-plus-media tool_result")
    path = media.tool_source(call.name, call.input)
    return text, tuple(_parse_attachment(block, path) for block in content[1:])


def _parse_attachment(media_block: object, path: str) -> kinds.MediaAttachment:
    """Decode a tool result's image or document block.

    Args:
        media_block: The block that follows the text.
        path: The file path or tool name.

    Returns:
        The decoded attachment.

    Raises:
        ValueError: The block, encoding or media type is invalid.
    """
    if (
        not json_shape.is_object(media_block)
        or set(media_block) != {"type", "source"}
        or media_block["type"] not in ("image", "document")
    ):
        raise ValueError("malformed conversation: not a text-plus-media tool_result")
    source = media_block["source"]
    if (
        not json_shape.is_object(source)
        or set(source) != {"type", "media_type", "data"}
        or source["type"] != "base64"
        or not isinstance(encoded := source["data"], str)
        or not isinstance(media_type := source["media_type"], str)
    ):
        raise ValueError("malformed conversation: invalid media source")
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise ValueError("malformed conversation: invalid media base64") from exc
    attachment = kinds.MediaAttachment(data, media_type, path)
    if attachment.modality != media_block["type"]:
        raise ValueError("malformed conversation: media type disagrees with block type")
    return attachment


def format_transcript_tail(
    messages: Sequence[Message], *, max_messages: int = 6, max_chars: int = 6000
) -> str:
    """Render the last few messages as a plain-text transcript for a summarizer call.

    Tool calls and results are clipped, and thinking blocks are skipped.

    Args:
        messages: The messages to render, newest last.
        max_messages: How many of the newest messages to render.
        max_chars: The cap, applied from the end.

    Returns:
        The transcript.
    """
    parts: list[str] = []
    for message in messages[-max_messages:]:
        if isinstance(message, AssistantMessage):
            for block in message.raw_content:
                if not json_shape.is_object(block):
                    continue
                btype = block.get("type")
                if btype == "text":
                    parts.append(f"[assistant:text] {str(block.get('text', ''))[:1500]}")
                elif btype == "tool_use":
                    inp = json.dumps(block.get("input") or {}, ensure_ascii=False)
                    parts.append(f"[assistant:tool_use {block.get('name', '')}] {inp[:800]}")
            continue
        for item in message.items:
            if isinstance(item, Notice):
                parts.append(f"[user:text] {item.text[:1500]}")
            else:
                parts.append(f"[user:tool_result] {item.content[:800]}")
    joined = "\n".join(parts)
    if len(joined) > max_chars:
        joined = joined[-max_chars:]
    return joined
