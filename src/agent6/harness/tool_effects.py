# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Note what a dispatched tool did to the turn.

The verify result, the metric sample, the tree edit, the memory touch, the finish and the
error each feed the commit, the review panel and the finish gates through the turn's state.
"""

from __future__ import annotations

import json
import pathlib
from typing import TYPE_CHECKING, Any

from agent6 import errors, kinds, paths, task_text
from agent6.harness import (
    finish_gates,
    loop_conversation,
    loop_opening,
    loop_state,
    memory_touch,
    nudges,
    result_fit,
)
from agent6.harness.tasks import focus as dag_focus
from agent6.sessions import journal_context, journal_tools
from agent6.tools import mcp_catalog, results, tool_errors

if TYPE_CHECKING:
    from agent6.harness import loop, loop_snapshot


def bounded_result(
    call: loop_conversation.ToolUse,
    content: str,
    served: str | None,
    attachment: kinds.MediaAttachment | None,
    result: results.ToolResult | None,
    cap: int,
    store: result_fit.OutputStore = result_fit.NO_SESSION,
) -> loop_conversation.ToolResultItem:
    """Keep the bounded tool payload and any operator answer it omits.

    Args:
        call: The call the result answers.
        content: The serialized result or error.
        served: The text of a repeat stub, if any.
        attachment: The accepted media, if any.
        result: The tool's typed result, if the call returned.
        cap: The text payload limit in bytes.
        store: Where a cut saves the text.

    Returns:
        A paired result with omitted operator words available for a local restart.
    """
    payload, refs = result_fit.fit(
        content, result, tool_name=call.name, call_id=call.id, cap=cap, store=store
    )
    if served is not None:
        source = loop_conversation.ToolResultItem(call.id, content, call, outputs=refs)
        files = result_fit.placeholder_files(source, store)
        assert files is not None  # A repeat has no marker size test.
        payload = json.dumps({"repeated": served + files.suffix}, ensure_ascii=False)
        refs = files.refs
    answer = None
    if (
        payload != content
        and isinstance(result, results.AnswersResult)
        and result.status == "answered"
        and result.answers
        # A parent's answer is its model's text: no restart reserves it as the operator's.
        and not result.answered_by
    ):
        answer = "\n".join(result.answers)
    return loop_conversation.ToolResultItem(call.id, payload, call, attachment, answer, refs)


def left_out_note(wf: loop.Harness, turn: loop_state.TurnState, result: results.ToolResult) -> str:
    """Return the sentence for an edit the run's commits leave out, and log the paths.

    An ignore check git fails is logged as a failed checkpoint read, and the execution goes on.

    Args:
        wf: The harness driving the execution.
        turn: This turn's state.
        result: The dispatched tool's result.

    Returns:
        One sentence per left-out path; "" when the commits hold every path written. After a
        failed ignore check, only the paths untracked when the run started.
    """
    if wf.mode != "run":
        return ""
    if isinstance(result, results.EditResult):
        written: tuple[str, ...] = (result.path,)
    elif isinstance(result, results.PatchResult):
        written = tuple(p for p, _ in result.files) or (result.path,)
        written = tuple(p for p in written if p not in result.deleted)
    else:
        return ""
    # A write under a grant or the memory store has an absolute path, none of the repository's.
    rels = tuple(p for p in written if not pathlib.PurePath(p).is_absolute())
    try:
        ignored, untracked, nested = wf.chain.left_out(rels)
    except (errors.GitError, OSError) as exc:
        wf.checkpoints.report_failure(exc, "", turn=turn.number, label="ignore check")
        ignored, nested = (), ()
        untracked = tuple(p for p in rels if p in wf.chain.untracked_at_start)
    if ignored or untracked:
        wf.emit(
            journal_tools.CheckpointLeftOut(
                turn=turn.number,
                ignored=list(ignored),
                untracked=list(untracked),
            )
        )
    tail = ": the edit is on disk, and this run's commits leave it out."
    return " ".join(
        [f"{p} is ignored by git{tail}" for p in ignored]
        + [f"{p} was untracked when the run started{tail}" for p in untracked]
        + [f"{p} is in a submodule{tail}" for p in nested]
    )


def tree_before_command(wf: loop.Harness, name: str) -> str:
    """Return the tree's content sha before a child-process tool's call.

    The operator's own gates are excluded: the caches they drop must not invalidate
    the pass they just produced.

    Args:
        wf: The harness driving the execution.
        name: The tool about to run.

    Returns:
        The sha, or "" for a tool that cannot touch the tree.
    """
    if name != "run_command" and not name.startswith(mcp_catalog.MCP_TOOL_PREFIX):
        return ""
    return wf.chain.tree_sha()


def _left_the_tree_dirty(wf: loop.Harness, tree_before: str) -> bool:
    """Report whether a child-process tool changed the tree.

    Git decides, so a read-only probe costs its pass nothing and gitignored build
    output never counts.

    Args:
        wf: The harness driving the execution.
        tree_before: The sha from `tree_before_command`; "" reads as unchanged.

    Returns:
        True when the tree's content sha differs from `tree_before`.
    """
    if not tree_before:
        return False
    after = wf.chain.tree_sha()
    return bool(after) and after != tree_before


def note(
    wf: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    name: str,
    result: results.ToolResult,
    tool_input: Any,
    tree_before: str = "",
) -> None:
    """Note a dispatched tool's effects on the turn.

    Verify results, metric samples, tree edits and graph mutations feed the commit,
    the review panel and the finish gates.

    Args:
        wf: The harness driving the execution.
        state: The execution's state.
        turn: This turn's state.
        name: The tool that ran.
        result: Its result.
        tool_input: Its input.
        tree_before: The sha from `tree_before_command` for a child-process tool.
    """
    if (
        name == "ask_user"
        and isinstance(result, results.AnswersResult)
        and result.answers is not None
        # Only the operator rules: a parent's answer records no decision.
        and not result.answered_by
    ):
        # The result carries the questions the dispatcher accepted; the input is not reparsed.
        for question, answer in zip(result.asked, result.answers, strict=False):
            loop_opening.record_decision(wf, state, question, answer)
    state.command_cut = state.command_cut or (
        isinstance(result, results.ExecResult) and result.stopped_by_operator
    )
    if name == "run_verify_command" and isinstance(result, results.ExecResult):
        # A timed-out model gate gets the scoped follow-up, whatever the gate policy.
        if not (
            wf.mode == "run"
            and result.timed_out
            and not state.verify.scoped
            and wf.gate.scoped_followup(state, turn) is not None
        ):
            if result.returncode == 0:
                # The model's call runs the full argv, so its green is a full pass.
                state.verify.scoped = False
            wf.gate.note_result(state, turn, result)
    elif name == "run_metric_command" and isinstance(result, results.MetricResult):
        turn.metric_sampled = True
        # The tree this reading covers, so the auto path does not sample it again.
        state.metric.tree = wf.chain.tree_sha()
        turn.metric_feedback = wf.metrics.record(
            state.metric.history,
            result,
            turn=turn.number,
            label=f"manual turn {turn.number}",
            sha="",
        )
        if turn.verify_just_passed:
            turn.metric_plateau_finish = wf.metrics.plateau_finish(state.metric.history)
    turn.ran_command |= name == "run_command" and isinstance(result, results.ExecResult)
    turn.waited_on_background |= (
        name == "read_background"
        and isinstance(result, results.BackgroundResult)
        and result.running
    ) or (isinstance(result, results.StartedResult) and bool(result.children))
    if name in ("apply_edit", "apply_patch") and isinstance(result, results.PreviewResult):
        return  # a dry run writes nothing: no memory write, no tree edit
    if _note_memory_touch(wf, state, name, result, tool_input):
        # A memory write is not workspace work: the tree bookkeeping below does not apply.
        turn.wrote_memory = True
        return
    if name in ("apply_edit", "apply_patch"):
        turn.edited = True
        state.ever_edited = True
        # A same-turn verify pass no longer covers this tree.
        turn.edit_since_verify_pass = True
        state.verify.note_edit()
    elif _left_the_tree_dirty(wf, tree_before):
        # A command or an MCP tool changed the tree, so a green verify no longer covers it.
        turn.edit_since_verify_pass = True
        state.verify.note_edit()
    if name in dag_focus.DAG_MUTATING_TOOLS:
        turn.dag_mutated = True  # snapshot once after the turn


def _note_memory_touch(
    wf: loop.Harness,
    state: loop_state.LoopState,
    name: str,
    result: results.ToolResult,
    tool_input: Any,
) -> bool:
    """Count a read of a memory fact, or record an edit tool's write to the store.

    Args:
        wf: The harness driving the execution.
        state: The execution's state; holds the memory bookkeeping.
        name: The tool that ran.
        result: Its result.
        tool_input: Its input.

    Returns:
        True for a write to the store, which is not workspace work.
    """
    touch = memory_touch.memory_store_touch(wf.state_dir, name, result, tool_input)
    if touch is None:
        return False
    if name == "read_file":
        for fact in touch.facts:
            state.memory.read[fact] = state.memory.read.get(fact, 0) + 1
        return False
    if name in ("apply_edit", "apply_patch"):
        for fact, op in touch.facts.items():
            state.memory.note_write(fact, op)
        return touch.whole_store
    return False


def capture_finish(
    wf: loop.Harness,
    state: loop_state.LoopState,
    turn: loop_state.TurnState,
    name: str,
    tool_input: Any,
) -> None:
    """Record a dispatched finish on the turn.

    The finish gates may still revoke it; a gate proposal it carried stays for the end.

    Args:
        wf: The harness driving the execution.
        state: The execution's state.
        turn: This turn's state.
        name: The tool that ran.
        tool_input: Its input.
    """
    finish = finish_gates.FinishCall.parse(name, tool_input)
    if finish is None:
        return
    turn.finish = finish
    if finish.stale_gate:
        state.gates.stale_gate = finish.stale_gate
    if finish.plan_salvaged:
        wf.log("  plan salvaged: folded summary into a title-only plan_markdown")


def write_plan(wf: loop.Harness, state: loop_state.LoopState, end: loop_snapshot.End) -> None:
    """Write a plan only on an accepted planning finish.

    Args:
        wf: The harness driving the execution.
        state: The execution's state.
        end: The end after the final stop check.
    """
    if not end.completed or end.reason != "finish_planning":
        return
    if wf.plan_output_path is None or not end.plan_markdown:
        return
    plan_md = finish_gates.with_original_task(
        end.plan_markdown,
        state.operator_task or task_text.operator_task_text(state.original_task),
    )
    try:
        paths.mkdir_for_real_user(wf.plan_output_path.parent)
        wf.plan_output_path.write_text(plan_md, encoding="utf-8")
        wf.log(f"  plan written: {wf.plan_output_path} ({len(plan_md)} chars)")
        wf.emit(
            journal_context.PlanWritten(
                path=str(wf.plan_output_path),
                bytes=len(plan_md.encode("utf-8")),
            )
        )
    except OSError as exc:
        wf.log(f"  plan write failed: {exc}")
        wf.emit(journal_context.PlanWriteFailed(path=str(wf.plan_output_path), error=str(exc)))


def note_tool_error(
    wf: loop.Harness,
    state: loop_state.LoopState,
    name: str,
    tool_input: dict[str, Any],
    exc: tool_errors.ToolError,
) -> str:
    """Note one failed dispatch for the spiral guard and the reachability note.

    Args:
        wf: The harness driving the execution.
        state: The execution's state.
        name: The tool that failed.
        tool_input: Its input.
        exc: The error.

    Returns:
        The error content served as the tool result.
    """
    content = json.dumps({"error": str(exc)})
    wf.log(f"  tool_error: {name}: {exc}")
    state.spiral.note_error(
        nudges.tool_error_signature(name, str(exc)),
        denial=isinstance(exc, tool_errors.ToolDeniedError),
        content=content,
    )
    return content
