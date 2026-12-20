# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Context-window management for the agent loop: the compaction rules.

Tier 1 (`compact_old_tool_results`) replaces the oldest tool_result blocks
with placeholders at `compaction_window.DROP_BLOCKS_AT_CHARS`; a large read_file result decays
through a distilled-gist placeholder first when the caller provides a
`gister`. Tier 2 compares `compaction_window.context_chars` against
`compaction_window.SUMMARIZE_AT_CHARS` for the restart `compaction_driver` runs.
`result_fit.fit` bounds a single tool_result on the turn it arrives. The loop
supplies the `gister` and the session's output store.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
from collections.abc import Sequence

from agent6 import json_shape, media
from agent6.harness import loop_conversation, result_fit
from agent6.harness.compaction import elision as compaction_elision
from agent6.providers import provider_types
from agent6.tools import schema

ASK_USER_TOOL = schema.AskUserInput.TOOL_NAME


@dataclasses.dataclass(frozen=True, slots=True)
class CompactionStats:
    """What one tier-1 pass did; a count is the length of its tuple.

    Attributes:
        elided_calls: The `compaction_elision.call_label` of each tool_result elided.
        gist_paths: The paths whose elision kept a gist.
        demoted_paths: The paths whose gist was demoted to the bare marker.
        deduped_calls: The `compaction_elision.call_label` of each duplicate result replaced.
    """

    elided_calls: tuple[str, ...] = ()
    gist_paths: tuple[str, ...] = ()
    demoted_paths: tuple[str, ...] = ()
    deduped_calls: tuple[str, ...] = ()


# Target headers in a unified diff (`+++ b/PATH`) or a v4a patch (`*** Update File:`).
_PATCH_TARGET_RE = re.compile(
    r"^(?:\+\+\+ b/(?P<u>\S+)|\*\*\* (?:Update|Add) File: (?P<v>.+))$", re.MULTILINE
)


def recently_edited_paths(
    conversation: loop_conversation.Conversation, *, last_messages: int = 8
) -> frozenset[str]:
    """Return the paths apply_edit and apply_patch targeted in the newest messages.

    Tier-1 elision deprioritises these files' reads, since a placeholder there
    triggers a paid re-read before the next edit. An apply_patch without a
    `path` argument falls back to the patch headers; an unparseable patch goes
    unprotected.

    Args:
        conversation: The loop's history.
        last_messages: How many of the newest assistant messages count.

    Returns:
        The paths.
    """
    out: set[str] = set()
    seen_assistant = 0
    for message in reversed(conversation.messages):
        if not isinstance(message, loop_conversation.AssistantMessage):
            continue
        seen_assistant += 1
        if seen_assistant > last_messages:
            break
        for tu in message.tool_uses:
            if tu.name not in ("apply_edit", "apply_patch") or not json_shape.is_object(tu.input):
                continue
            path = str(tu.input.get("path", "") or "")
            if not path and tu.name == "apply_patch":
                for match in _PATCH_TARGET_RE.finditer(str(tu.input.get("patch", ""))):
                    target = (match.group("u") or match.group("v") or "").strip()
                    if target:
                        out.add(target)
            if path:
                out.add(path)
    return frozenset(out)


def _tool_result_pointers(
    conversation: loop_conversation.Conversation,
) -> tuple[list[tuple[int, int, int]], int]:
    """Return every tool_result's position and size, in order.

    Args:
        conversation: The loop's history.

    Returns:
        ((message index, item index, size) per result, total size).
    """
    pointers: list[tuple[int, int, int]] = []
    total = 0
    for message_idx, message in enumerate(conversation.messages):
        if isinstance(message, loop_conversation.AssistantMessage):
            continue
        for item_idx, item in enumerate(message.items):
            if not isinstance(item, loop_conversation.ToolResultItem):
                continue
            size = len(item.content) + (media.MEDIA_CONTEXT_CHARS if item.attachment else 0)
            pointers.append((message_idx, item_idx, size))
            total += size
    return pointers, total


def clearing(
    conversation: loop_conversation.Conversation, limit: int, cleared: Sequence[str]
) -> tuple[tuple[str, ...], provider_types.ClearToolResults | None]:
    """Move the endpoint's clearing point in steps, as the local drop does.

    Past the limit the point moves until the results after it fit in half the limit. It
    stays there until the next step, so every request clears the same results and the
    cached prefix holds.

    Args:
        conversation: The whole history, which the endpoint clears on each request.
        limit: The tool-output threshold in characters.
        cleared: The tool-use ids of the results cleared on the last request, oldest first.

    Returns:
        The ids of the results this request clears and the edit, or None with none to clear.
    """
    # The endpoint leaves operator answers whole and out of its count.
    clearable: list[tuple[str, int]] = []
    kept = unread = 0
    for message in conversation.messages:
        if isinstance(message, loop_conversation.AssistantMessage):
            unread = 0
            continue
        for item in message.items:
            if not isinstance(item, loop_conversation.ToolResultItem):
                continue
            size = len(item.content) + (media.MEDIA_CONTEXT_CHARS if item.attachment else 0)
            kept += size
            if item.for_call.name != ASK_USER_TOOL:
                clearable.append((item.tool_use_id, size))
                unread += 1
    ids = tuple(tool_use_id for tool_use_id, _ in clearable)
    # A restart replaces the history, and the point starts again with it.
    point = ids.index(cleared[-1]) + 1 if cleared and cleared[-1] in ids else 0
    kept -= sum(size for _, size in clearable[:point])
    if kept > limit:
        # The newest two stay whole, and so does every result the model has yet to read.
        stop = len(clearable) - max(2, unread)
        while kept > limit // 2 and point < stop:
            kept -= clearable[point][1]
            point += 1
    if not point:
        return (), None
    return ids[:point], provider_types.ClearToolResults(len(ids) - point, (ASK_USER_TOOL,))


def count_elisions(conversation: loop_conversation.Conversation) -> tuple[int, int]:
    """Count the elision markers in the context, and the live gists among them.

    A resumed or forked execution re-announces these, since its fresh log has
    no compaction events to fold.

    Args:
        conversation: The loop's history.

    Returns:
        (markers, gists).
    """
    elided = gists = 0
    for message in conversation.messages:
        for item in getattr(message, "items", ()):
            body = getattr(item, "content", "")
            if isinstance(body, str) and body.startswith(compaction_elision.ELISION_PREFIX):
                elided += 1
                gists += body.startswith(compaction_elision.ELISION_GIST_PREFIX)
    return elided, gists


def compact_old_tool_results(
    conversation: loop_conversation.Conversation,
    *,
    max_total_bytes: int | None,
    keep_recent: int = 2,
    protect_paths: frozenset[str] = frozenset(),
    gister: compaction_elision.Gister | None = None,
    store: result_fit.OutputStore = result_fit.NO_SESSION,
) -> CompactionStats:
    """Elide old tool_result blocks once their content exceeds the threshold.

    The walk is oldest-first and aims for half the bound to leave room for growth.
    The newest `keep_recent` results stay, as does every result in the newest
    result message until an assistant message has consumed it: the loop compacts
    before the provider call that would deliver it, and a placeholder there
    triggers a paid re-call. Protected reads are elided only after every other
    candidate. With a gister, a large unprotected read decays to a gist
    placeholder; when the total still exceeds the target, gists are demoted
    oldest-first to the bare marker, after even the protected reads: losing a
    gist costs correctness, losing a hot read one paid re-read. Idempotent on
    already-elided entries.

    Args:
        conversation: The loop's history, rewritten in place.
        max_total_bytes: The bound on tool_result content. None replaces every eligible
            result without touching reads of recently edited files.
        keep_recent: How many of the newest results always stay.
        protect_paths: The actively-edited paths from `recently_edited_paths`.
        gister: The distiller; None elides to bare markers.
        store: Where to save results when first replacing them.

    Returns:
        What the pass did.
    """
    pointers, total = _tool_result_pointers(conversation)
    if len(pointers) <= keep_recent or (max_total_bytes is not None and total <= max_total_bytes):
        return CompactionStats()

    target = max_total_bytes // 2 if max_total_bytes is not None else None
    edited = frozenset(map(pathlib.PurePath, protect_paths))
    # Dedup first: freeing duplicate bytes is lossless and may spare real content.
    deduped_calls = _dedupe_identical_results(
        conversation,
        pointers,
        store=store,
        keep_recent=keep_recent,
        protect_paths=edited if target is None else frozenset(),
    )
    if deduped_calls:
        pointers, total = _tool_result_pointers(conversation)
        if target is not None and total <= target:
            return CompactionStats(deduped_calls=deduped_calls)

    undelivered_message = _undelivered_result_message(conversation, pointers)
    older = pointers[:-keep_recent] if keep_recent else pointers
    candidates = [
        c
        for c in older
        if c[0] != undelivered_message
        and not _is_operator_answer(_result_at(conversation, c[0], c[1]))
    ]
    if edited:
        hot = [
            c for c in candidates if _protected_read(_result_at(conversation, c[0], c[1]), edited)
        ]
        exempt = set(hot)
        candidates = [c for c in candidates if c not in exempt]
        if target is not None:
            candidates.extend(hot)

    walk = _Tier1Pass(
        conversation=conversation,
        store=store,
        max_total_bytes=target,
        protect_paths=edited,
        candidates=candidates,
        total=total,
    )
    walk.plan()
    if gister is not None:
        walk.distill(gister)
    walk.apply()
    walk.demote()
    return CompactionStats(
        elided_calls=tuple(walk.elided_calls),
        gist_paths=tuple(walk.gist_paths),
        demoted_paths=tuple(walk.demoted_paths),
        deduped_calls=deduped_calls,
    )


def _is_operator_answer(item: loop_conversation.ToolResultItem) -> bool:
    """Return whether the result is the operator's answer to an `ask_user`.

    An answer is exempt from elision and dedup: it is a binding ruling that
    exists nowhere else in the context, and a re-run would re-ask the operator.

    Args:
        item: The result.

    Returns:
        True for an `ask_user` result.
    """
    return item.for_call.name == ASK_USER_TOOL


def _protected_read(
    item: loop_conversation.ToolResultItem, paths: frozenset[pathlib.PurePath]
) -> bool:
    """Return whether this read supplied a recently edited file."""
    call = item.for_call
    return (
        bool(paths)
        and call.name == "read_file"
        and json_shape.is_object(call.input)
        and pathlib.PurePath(str(call.input.get("path", ""))) in paths
    )


def _result_at(
    conversation: loop_conversation.Conversation, message_idx: int, item_idx: int
) -> loop_conversation.ToolResultItem:
    message = conversation.messages[message_idx]
    assert not isinstance(message, loop_conversation.AssistantMessage)
    item = message.items[item_idx]
    assert isinstance(
        item, loop_conversation.ToolResultItem
    )  # pointers only ever index tool_results
    return item


def _undelivered_result_message(
    conversation: loop_conversation.Conversation, pointers: list[tuple[int, int, int]]
) -> int | None:
    """Return the newest result message when no assistant message has consumed it yet.

    Args:
        conversation: The loop's history.
        pointers: The result positions from `_tool_result_pointers`.

    Returns:
        The message index, or None once an assistant message follows it.
    """
    last_result = max(message_idx for message_idx, _, _ in pointers)
    if any(
        isinstance(message, loop_conversation.AssistantMessage)
        for message in conversation.messages[last_result + 1 :]
    ):
        return None
    return last_result


_DEDUP_MIN_CHARS = 200


def _dedupe_identical_results(
    conversation: loop_conversation.Conversation,
    pointers: list[tuple[int, int, int]],
    *,
    keep_recent: int,
    protect_paths: frozenset[pathlib.PurePath],
    store: result_fit.OutputStore,
) -> tuple[str, ...]:
    """Replace every copy but the newest of a byte-identical result with a placeholder.

    It runs only where history is being rewritten anyway, so it adds no
    cache-invalidation points. The placeholder points at no other block, since
    the elision pass can take the newest copy in the same call. The undelivered
    final batch, the newest `keep_recent` results, already-elided placeholders,
    operator answers and results under `_DEDUP_MIN_CHARS` are never rewritten.

    Args:
        conversation: The loop's history, rewritten in place.
        pointers: The result positions from `_tool_result_pointers`.
        keep_recent: How many of the newest results always stay.
        protect_paths: Reads to leave whole on a cold drop.
        store: The session's output store.

    Returns:
        The `compaction_elision.call_label` of each copy replaced.
    """
    if len(pointers) <= keep_recent:
        return ()
    undelivered_message = _undelivered_result_message(conversation, pointers)
    recent = pointers[-keep_recent:] if keep_recent else []
    exempt = {(t, i) for t, i, _ in recent}
    by_key: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
    for message_idx, item_idx, _size in pointers:
        item = _result_at(conversation, message_idx, item_idx)
        if (
            item.content.startswith((compaction_elision.ELISION_PREFIX, '{"repeated":'))
            or len(item.content) < _DEDUP_MIN_CHARS
            or _is_operator_answer(item)
            or _protected_read(item, protect_paths)
            or item.attachment is not None
        ):
            continue
        call = item.for_call
        try:
            input_key = json.dumps(call.input, sort_keys=True, default=str)
        except (TypeError, ValueError):
            continue
        by_key.setdefault((call.name, input_key, item.content), []).append((message_idx, item_idx))
    labels: list[str] = []
    for locs in by_key.values():
        for message_idx, item_idx in locs[:-1]:  # every copy but the newest
            if message_idx == undelivered_message or (message_idx, item_idx) in exempt:
                continue
            item = _result_at(conversation, message_idx, item_idx)
            label = compaction_elision.call_label(item.for_call.name, item.for_call.input)
            marker = (
                f"{compaction_elision.ELISION_PREFIX} (duplicate): {label} returned byte-identical"
                " content again later in this conversation.>"
            )
            files = result_fit.placeholder_files(
                item, store, room=len(item.content) - len(marker) - 1
            )
            if files is None:
                continue
            conversation.set_result_content(
                message_idx, item_idx, files.render(marker), outputs=files.refs
            )
            labels.append(label)
    return tuple(labels)


@dataclasses.dataclass(slots=True)
class _Tier1Pass:
    """The state shared by the phases of one tier-1 pass.

    Attributes:
        conversation: The loop's history, rewritten in place.
        max_total_bytes: The bound on tool_result content.
        protect_paths: The actively-edited paths, never gisted.
        candidates: The results the pass may rewrite, oldest-first, protected
            reads last.
        total: The tool_result content size as the pass stands.
        store: The session's output store.
        victims: The candidates the plan elides and their saved texts.
        gist_headroom: What a gist may add back on top of the bare plan.
        gists: The distilled gists by victim position.
        elided_calls: The `compaction_elision.call_label` of each result elided.
        gist_paths: The paths whose elision kept a gist.
        demoted_paths: The paths whose gist was demoted.
    """

    conversation: loop_conversation.Conversation
    max_total_bytes: int | None
    protect_paths: frozenset[pathlib.PurePath]
    candidates: list[tuple[int, int, int]]
    total: int
    store: result_fit.OutputStore
    victims: dict[tuple[int, int, int], result_fit.PlaceholderFiles] = dataclasses.field(
        default_factory=dict
    )
    gist_headroom: int = 0
    gists: dict[tuple[int, int], str] = dataclasses.field(default_factory=dict)
    elided_calls: list[str] = dataclasses.field(default_factory=list)
    gist_paths: list[str] = dataclasses.field(default_factory=list)
    demoted_paths: list[str] = dataclasses.field(default_factory=list)

    def _item(self, message_idx: int, item_idx: int) -> loop_conversation.ToolResultItem:
        return _result_at(self.conversation, message_idx, item_idx)

    def plan(self) -> None:
        """Pick the victims under bare-placeholder accounting, the maximum shrink.

        Nothing is mutated yet, so the distiller can still read the content.
        """
        planned = self.total
        for message_idx, item_idx, size in self.candidates:
            if self.max_total_bytes is not None and planned <= self.max_total_bytes:
                break
            item = self._item(message_idx, item_idx)
            if item.content.startswith((compaction_elision.ELISION_PREFIX, '{"repeated":')):
                continue
            placeholder = compaction_elision.elision_placeholder(
                item.for_call.name, item.for_call.input
            )
            files = result_fit.placeholder_files(item, self.store, room=size - len(placeholder) - 1)
            if files is None:
                continue
            self.victims[message_idx, item_idx, size] = files
            planned -= size - len(placeholder) - len(files.suffix)
        # What a gist may add back on top of the bare-placeholder plan.
        self.gist_headroom = (
            self.total if self.max_total_bytes is None else self.max_total_bytes
        ) - planned

    def distill(self, gister: compaction_elision.Gister) -> None:
        """Make one batched distiller call over the eligible victims.

        Eligible is a large unprotected read_file result, the newest read per
        path, largest files first under the input caps.

        Args:
            gister: The distiller.
        """
        newest_by_path: dict[str, tuple[int, int, int]] = {}
        for message_idx, item_idx, size in self.victims:
            item = self._item(message_idx, item_idx)
            if item.attachment is not None:
                continue
            call = item.for_call
            if call.name != "read_file" or not json_shape.is_object(call.input):
                continue
            path = str(call.input.get("path", ""))
            if (
                not path
                or _protected_read(item, self.protect_paths)
                or size < compaction_elision.GIST_MIN_SOURCE_CHARS
            ):
                continue
            newest_by_path[path] = (message_idx, item_idx, size)  # victims are oldest-first
        batch: list[compaction_elision.GistRequest] = []
        keys: dict[str, tuple[int, int]] = {}
        input_budget = compaction_elision.GIST_INPUT_CAP_CHARS
        by_size = sorted(newest_by_path.items(), key=lambda kv: kv[1][2], reverse=True)
        for path, (message_idx, item_idx, _size) in by_size:
            if len(batch) >= compaction_elision.GIST_MAX_FILES_PER_CALL or input_budget <= 0:
                break
            text = compaction_elision.read_file_text_from_result(
                self._item(message_idx, item_idx).content
            )
            if len(text) < compaction_elision.GIST_MIN_SOURCE_CHARS:
                continue
            excerpt = text[: min(compaction_elision.GIST_FILE_SLICE_CHARS, input_budget)]
            input_budget -= len(excerpt)
            batch.append(compaction_elision.GistRequest(path=path, content=excerpt))
            keys[path] = (message_idx, item_idx)
        if not batch:
            return
        for path, gist in gister(tuple(batch)).items():
            flat = " ".join(gist.split())
            if path in keys and flat:
                self.gists[keys[path]] = flat[: compaction_elision.GIST_MAX_CHARS]

    def _landing_gists(self) -> dict[tuple[int, int], str]:
        """Return the gist placeholders that land, chosen newest-first.

        The newest read of a path is the one a later turn needs. A gist no
        smaller than the content it replaces never lands, nor one costing more
        than the plan's headroom, which `demote` would strip in this same pass.

        Returns:
            The placeholder by victim position.
        """
        headroom = max(self.gist_headroom, 0)
        landing: dict[tuple[int, int], str] = {}
        for (message_idx, item_idx, size), files in reversed(self.victims.items()):
            gist = self.gists.get((message_idx, item_idx))
            call = self._item(message_idx, item_idx).for_call
            if gist is None or not json_shape.is_object(call.input):
                continue
            candidate = compaction_elision.elision_gist_placeholder(
                compaction_elision.call_label(call.name, call.input), gist
            )
            extra = len(candidate) - len(
                compaction_elision.elision_placeholder(call.name, call.input)
            )
            if len(candidate) + len(files.suffix) < size and extra <= headroom:
                headroom -= extra
                landing[(message_idx, item_idx)] = candidate
        return landing

    def apply(self) -> None:
        """Rewrite every victim with its gist or bare placeholder."""
        landing = self._landing_gists()
        for (message_idx, item_idx, size), files in self.victims.items():
            call = self._item(message_idx, item_idx).for_call
            gist_placeholder = landing.get((message_idx, item_idx))
            placeholder = gist_placeholder or compaction_elision.elision_placeholder(
                call.name, call.input
            )
            if gist_placeholder is not None and json_shape.is_object(call.input):
                self.gist_paths.append(str(call.input.get("path", "")))
            marker = files.render(placeholder)
            self.conversation.set_result_content(
                message_idx, item_idx, marker, drop_attachment=True, outputs=files.refs
            )
            self.total -= size - len(marker)
            self.elided_calls.append(compaction_elision.call_label(call.name, call.input))

    def demote(self) -> None:
        """Demote gist placeholders oldest-first to the bare marker while over budget."""
        if self.max_total_bytes is None or self.total <= self.max_total_bytes:
            return
        for message_idx, item_idx, _size in self.candidates:
            if self.total <= self.max_total_bytes:
                break
            item = self._item(message_idx, item_idx)
            if not item.content.startswith(compaction_elision.ELISION_GIST_PREFIX):
                continue
            bare = compaction_elision.elision_placeholder(item.for_call.name, item.for_call.input)
            bare = result_fit.demoted_files(item).render(bare)
            if len(item.content) <= len(bare):
                continue
            self.conversation.set_result_content(message_idx, item_idx, bare)
            self.total -= len(item.content) - len(bare)
            call = item.for_call
            self.demoted_paths.append(
                str(call.input.get("path", "")) if json_shape.is_object(call.input) else ""
            )
