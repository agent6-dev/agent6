# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Give a run each AGENTS.md below its start folder when a path tool first touches the folder.

The text rides the end of that tool's result, so the system prompt and its cache stay fixed.
`Given.carriers` records every AGENTS.md the run was given and what carries its text. A file
counts as given while its carrier still holds it: once compaction elides, summarizes or clears
that result, the next touch of the folder appends the file again.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import posixpath
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from agent6.harness import loop_conversation
from agent6.harness.compaction import strategy
from agent6.harness.prompt import repo_context
from agent6.sessions import journal
from agent6.tools import results, schema

if TYPE_CHECKING:
    from agent6.harness import loop, loop_state

# The tools whose path names a folder of the workspace; `run_command` is left out.
PATH_TOOLS = frozenset(
    {
        schema.ApplyEditInput.TOOL_NAME,
        schema.ApplyPatchInput.TOOL_NAME,
        schema.ListDirInput.TOOL_NAME,
        schema.OutlineInput.TOOL_NAME,
        schema.ReadFileInput.TOOL_NAME,
    }
)

# The carrier of a file the system prompt holds.
SYSTEM_PROMPT = ""


@dataclasses.dataclass(slots=True)
class Given:
    """The AGENTS.md files a run was given.

    Attributes:
        carriers: Each file, relative to the git root, and the id of the tool result whose
            text holds it; `SYSTEM_PROMPT` for the start chain. A file named only by its size
            is absent, so the next touch of its folder tries again. Persisted.
        base: The git root, the run's start folder outside git; found at the execution's
            first touch.
        start: The start folder, relative to `base`.
    """

    carriers: dict[str, str] = dataclasses.field(default_factory=dict)
    base: pathlib.Path | None = None
    start: pathlib.PurePath = dataclasses.field(default_factory=pathlib.PurePath)


@dataclasses.dataclass(frozen=True, slots=True)
class Load:
    """One AGENTS.md a touch gives.

    Attributes:
        name: The file, relative to the git root.
        text: Its text, as written.
    """

    name: str
    text: str

    @property
    def heading(self) -> str:
        """The line that names the file's scope, as the loaded chain's headings do."""
        folder = posixpath.dirname(self.name)
        return f"# AGENTS.md in {folder}/ (applies to {folder}/ and below)"


def on_touch(wf: loop.Harness) -> bool:
    """Return whether the run loads AGENTS.md on touch: when its system prompt holds the chain.

    A `/review` session holds the review base tree's rules, and the checkout it reads is the
    change under review. A contract conversation (a panel reviewer, a ranker) holds its
    parent's prompt and none.

    Args:
        wf: The harness driving the execution.

    Returns:
        True for a worker or a child given a task.
    """
    return wf.contract is None and wf.base_rules is None


def _touched(name: str, tool_input: Any, result: results.ToolResult) -> tuple[str, ...]:
    """Return the folders a successful path-tool call touched, as the call named them.

    Args:
        name: The tool.
        tool_input: The model's input to it.
        result: Its result.

    Returns:
        Each folder, relative to the workspace root or absolute; () for any other tool.
    """
    if name not in PATH_TOOLS:
        return ()
    if isinstance(result, results.PatchResult):
        files = (*(p for p, _ in result.files), *result.deleted) or (result.path,)
    elif isinstance(result, results.PreviewResult):
        files = result.files or (result.path,)
    elif isinstance(result, results.EditResult):
        files = (result.path,)
    else:
        path = str(tool_input.get("path", "") or ".") if isinstance(tool_input, dict) else "."
        if name == schema.ListDirInput.TOOL_NAME:
            return (path,)
        files = (path,)
    return tuple(posixpath.dirname(f) or "." for f in files)


def _below_start(
    start: pathlib.PurePath, root: pathlib.Path, folder: str
) -> Iterable[pathlib.PurePath]:
    """Yield the folders below the start folder down to a touched one, relative to the base.

    Args:
        start: The start folder, relative to the base.
        root: The start folder, resolved.
        folder: The touched folder, relative to the root or absolute.

    Yields:
        The folders, outermost first; none when the folder's real path leaves the root.
    """
    real = pathlib.Path(os.path.realpath(root / folder))
    if not real.is_relative_to(root):
        return
    directory = start
    for part in real.relative_to(root).parts:
        directory /= part
        yield directory


def _contents(wf: loop.Harness, turn: loop_state.TurnState) -> dict[str, str]:
    """Return the text of every tool result the model still sees, by the result's id.

    Elision, a gist, dedupe and a refused attachment rewrite a result's text in place; a
    restart drops it; the endpoint's clearing leaves it in history but not in the request.

    Args:
        wf: The harness driving the execution.
        turn: This turn's state, whose results are not in the conversation yet.

    Returns:
        The texts; a result the endpoint clears is absent.
    """
    items: list[loop_conversation.ToolResultItem | loop_conversation.Notice] = []
    if wf.tool_turn is not None:
        for message in wf.tool_turn[0].messages:
            if isinstance(message, loop_conversation.UserMessage):
                items.extend(message.items)
    items.extend(turn.tool_results)
    cleared = (
        frozenset(wf.compactor.cleared)
        if isinstance(wf.compactor, strategy.ClearingStrategy)
        else frozenset()
    )
    return {
        item.tool_use_id: item.content
        for item in items
        if isinstance(item, loop_conversation.ToolResultItem) and item.tool_use_id not in cleared
    }


def _due(
    wf: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    folders: Sequence[str],
) -> tuple[Load, ...]:
    """Return the AGENTS.md files below the start folder the touch gives, outermost first.

    Args:
        wf: The harness driving the execution.
        state: The execution's state, holding the record.
        turn: This turn's state.
        folders: The touched folders.

    Returns:
        Each readable file the run was not given, or whose carrier no longer holds it.
    """
    given = state.agents_md
    if given.base is None:
        base, directories = repo_context.ancestor_directories(wf.chain.root)
        given.base, given.start = base, directories[-1]
    assert given.base is not None
    root = wf.chain.root.resolve()
    directories = dict.fromkeys(d for f in folders for d in _below_start(given.start, root, f))
    contents: dict[str, str] | None = None
    pending: list[pathlib.PurePath] = []
    for directory in directories:
        name = (directory / "AGENTS.md").as_posix()
        carrier = given.carriers.get(name)
        if carrier == SYSTEM_PROMPT:
            continue
        if carrier is not None:
            contents = _contents(wf, turn) if contents is None else contents
            if Load(name, "").heading in contents.get(carrier, ""):
                continue
        pending.append(directory)
    hide = wf.config.sandbox.hide_paths
    return tuple(Load(n, t) for n, t in repo_context.read_agents_md(given.base, pending, hide))


def append(
    item: loop_conversation.ToolResultItem, loads: Sequence[Load], *, cap: int
) -> tuple[loop_conversation.ToolResultItem, tuple[tuple[Load, bool], ...]]:
    """Append each file after the tool's answer, whole when it fits under the cap.

    Reserve the smaller of each file and its notice before spending spare bytes on text.

    Args:
        item: The tool's bounded result.
        loads: The files, outermost first.
        cap: The bound on the whole result, in bytes of UTF-8.

    Returns:
        The result and the files it names, each with whether it rode whole.
    """
    room = cap - len(item.content.encode())
    reserved: list[tuple[Load, str, str, int]] = []
    for load in loads:
        size = len(load.text.encode())
        prefix = f"\n\n{load.heading}\n\n"
        notice = f"Its text ({size:,} bytes) did not fit in this result."
        least = min(size, len(notice.encode()))
        cost = len(prefix.encode()) + least
        if cost <= room:
            room -= cost
            reserved.append((load, prefix, notice, size - least))

    blocks = [item.content]
    shown: list[tuple[Load, bool]] = []
    for load, prefix, notice, extra in reserved:
        whole = extra <= room
        if whole:
            room -= extra
        blocks.extend((prefix, load.text if whole else notice))
        shown.append((load, whole))
    return dataclasses.replace(item, content="".join(blocks)), tuple(shown)


def give(
    wf: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    item: loop_conversation.ToolResultItem,
    result: results.ToolResult | None,
) -> loop_conversation.ToolResultItem:
    """Append the AGENTS.md files a path tool's touch gives to its result, and record them.

    Args:
        wf: The harness driving the execution.
        state: The execution's state, holding the record.
        turn: This turn's state.
        item: The tool's bounded result.
        result: The tool's typed result; None when the call failed, which touches nothing.

    Returns:
        The result with the files appended; unchanged when the touch gives none.
    """
    if result is None or not on_touch(wf):
        return item
    folders = _touched(item.for_call.name, item.for_call.input, result)
    loads = _due(wf, state, turn, folders) if folders else ()
    if not loads:
        return item
    item, shown = append(item, loads, cap=wf.compaction.tool_result_cap_bytes)
    for load, carried in shown:
        if carried:
            state.agents_md.carriers[load.name] = item.tool_use_id
        size = len(load.text.encode())
        wf.emit(journal.AgentsMdLoaded(path=load.name, size_bytes=size, whole=carried))
    return item
