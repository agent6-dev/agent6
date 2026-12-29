"""Render the system prompt, open tasks and supply the execution's graph and budget facts."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pydantic

from agent6 import kinds, operator_input
from agent6.context import memory as agent6_memory
from agent6.context import skills
from agent6.graph import curator as graph_curator
from agent6.graph import models
from agent6.harness import (
    advice,
    loop_conversation,
    loop_snapshot,
    loop_state,
    operator_bridge,
)
from agent6.harness.prompt import blocks as prompt_blocks
from agent6.harness.prompt import repo_context
from agent6.harness.tasks import focus as dag_focus
from agent6.prompts import notices
from agent6.sessions import journal, journal_context, journal_operator, process
from agent6.tools import policy as tools_policy

if TYPE_CHECKING:
    from agent6.harness import loop


def prepare_prompt(
    harness: loop.Harness, observed: loop_snapshot.StartObservations | None = None
) -> prompt_blocks.PromptInputs:
    """Read what the execution's system prompt takes from files, once for the execution.

    Args:
        harness: The execution's harness.
        observed: What the session's first start saw, from the snapshot; None observes now.

    Returns:
        What `render_prompt` makes the text from.
    """
    harness.log("LOOP: LOAD_CONTEXT")
    root, hide = harness.parts.chain.root, harness.parts.config.sandbox.hide_paths
    if observed is None:
        observed = repo_context.observe_start(root, hide)
    if observed.memory_index is None:
        # Drawn once per session: a second draw over the cap would show other facts.
        observed = observed.model_copy(update={"memory_index": load_memory_index(harness)})
    repo = repo_context.load_repo_summary(root, hide, observed)
    if harness.base_rules is not None:
        # The checkout is the reviewed head: its rules are evidence, the base's bind.
        repo = dataclasses.replace(repo, agents_md=harness.base_rules, agents_md_files=())
    return prompt_blocks.PromptInputs(
        repo=repo,
        observed=observed,
        skills=load_skills(harness),
        base=prompt_blocks.read_base_override(harness.parts.config, harness.mode),
        git_file_read_only=tools_policy.git_file_read_only(root, harness.dispatcher.isolation),
    )


def render_prompt(
    harness: loop.Harness,
    inputs: prompt_blocks.PromptInputs,
    *,
    policy: str,
    metric_denied: bool = False,
) -> str:
    """Render the worker's system prompt with the rules in force now.

    Args:
        harness: The execution's harness, which holds the driver, the gate and the metric.
        inputs: What the execution read at its start; nothing of it is read again.
        policy: The command policy that the request's tool list is built from.
        metric_denied: Whether a denial withholds the harness's own readings of the metric.

    Returns:
        The prompt text.
    """
    return prompt_blocks.build_system_prompt(
        config=harness.parts.config,
        repo=inputs.repo,
        mode=harness.mode,
        memory_index=inputs.observed.memory_index or "",
        memory_dir_path=str(agent6_memory.memory_dir(harness.state_dir))
        if harness.state_dir is not None
        else "",
        skills=inputs.skills,
        base=inputs.base,
        git_file_read_only=inputs.git_file_read_only,
        isolation=harness.dispatcher.isolation,
        # The tool list reads the gate there too: an adopted one is in no other config.
        gate=harness.dispatcher.config.harness.verify,
        gate_withheld=harness.dispatcher.verify_withheld,
        metric=harness.dispatcher.metric,
        metric_denied=metric_denied,
        commands_allowed=policy != "deny",
        protected_paths=bool(harness.dispatcher.extra_protect_paths),
        dag_available=harness.dispatcher.dag_available,
        container_roots=container_roots(harness),
        is_child=harness.is_child,
    )


def open_task(
    harness: loop.Harness, user_task: str, images: tuple[operator_input.ImageRef, ...] = ()
) -> tuple[prompt_blocks.PromptInputs, loop_conversation.Conversation, str | None]:
    """Open a worker's execution: the system prompt's inputs, the task block, the root task.

    Args:
        harness: The execution's harness.
        user_task: The task, with any seed digest or skill block prepended.
        images: The images the operator sent with the task.

    Returns:
        The inputs of the system prompt, the conversation holding the task block, and the root
        task's id (None without a curator).
    """
    inputs = prepare_prompt(harness)

    # The root task is what `add_task` with `parent_id=None` attaches under.
    root_id = harness.operator_tasks.seed_root(user_task)
    if root_id is not None:
        harness.dispatcher.set_run_root_node_id(root_id)
        harness.log(f"LOOP: DAG root task seeded: {root_id}")
        if harness.mode == "run":
            mark_in_progress(harness, root_id)
        harness.operator_tasks.seed_standing(root_id, harness.standing_goal)
        emit_graph_snapshot(harness)  # show the root in the live task view

    system = render_prompt(harness, inputs, policy=harness.dispatcher.command_policy())
    harness.log(
        f"LOOP: mode={harness.mode} system={len(system)} chars, task={len(user_task)} chars"
    )

    dag_hint = dag_focus.initial_dag_hint(root_id, harness.mode)
    instructions = prompt_blocks.initial_instructions(harness.mode)
    loaded, unshown = operator_bridge.stored_images(
        harness.session_dir, images, harness.steering.tell_operator
    )
    initial_user = f"TASK:\n{user_task}{unshown}\n\n{instructions}{dag_hint}"
    conversation = loop_conversation.Conversation()
    conversation.notice(
        initial_user, origin=harness.task_source, operator_words=(user_task,), images=loaded
    )
    return inputs, conversation, root_id


def open_contract(
    harness: loop.Harness, contract: kinds.ConversationContract
) -> tuple[str, loop_conversation.Conversation, None]:
    """Open a bounded conversation: the contract's system prompt and opening, no task block.

    Args:
        harness: The execution's harness.
        contract: The contract.

    Returns:
        The contract's system prompt, the conversation holding the opening, and no root task.
    """
    harness.dispatcher.allowed_tools = contract.allowed_tools
    harness.log(
        f"LOOP: contract max_turns={contract.max_turns}"
        f" tools={','.join(contract.allowed_tools) or 'none'}"
    )
    conversation = loop_conversation.Conversation()
    conversation.notice(contract.opening, origin="contract")
    return contract.system + "\n\n" + notices.SYSTEM_LINE, conversation, None


def container_roots(harness: loop.Harness) -> tuple[str, str] | None:
    """Return the command and host roots when the commands run in a container, else None."""
    target = harness.dispatcher.execution_target
    if target is None or target.transport != "container":
        return None
    return str(target.command_root), str(target.host_root)


def verify_fact(harness: loop.Harness, state: loop_state.LoopState) -> str:
    """Return the verify fact the worker reads at a resume or a restart.

    Args:
        harness: The execution's harness.
        state: The execution's state.

    Returns:
        `VerifyVerdict.fact`, or "" when no gate can judge the run and none has.
    """
    verdict = state.verify
    if not (
        harness.parts.gate.present(verdict) or verdict.verify_tree or verdict.last_ok is not None
    ):
        return ""
    return verdict.fact()


def mark_in_progress(harness: loop.Harness, task_id: str) -> None:
    """Claim the opening job or a newly focused subtask in the graph."""
    assert harness.curator is not None
    try:
        harness.curator.update_status(
            models.UpdateStatusIntent(id=task_id, new_status="in_progress")
        )
    except (graph_curator.CuratorError, OSError, pydantic.ValidationError) as exc:
        harness.log(f"LOOP: mark in_progress skipped: {exc}")


def move_cursor(harness: loop.Harness, task_id: str | None) -> None:
    """Move the focus or log why the cursor stayed in place."""
    assert harness.curator is not None
    try:
        harness.curator.set_cursor(models.SetCursorIntent(id=task_id))
    except (graph_curator.CuratorError, OSError, pydantic.ValidationError) as exc:
        harness.log(f"LOOP: cursor advance skipped: {exc}")


def emit_graph_snapshot(harness: loop.Harness) -> None:
    """Release focus on held or accepted child work and emit the graph for live viewers.

    Each node projects to the fields the viewers render; a full dump would carry
    unbounded model text into the event log.

    Args:
        harness: The execution's harness.
    """
    if harness.curator is None:
        return
    graph = harness.curator.nodes()
    cursor = harness.curator.cursor()
    if cursor and (node := graph.get(cursor)) and node.held_by:
        move_cursor(harness, dag_focus.current_task_id(graph, cursor))
        cursor = harness.curator.cursor()
    if harness.tool_turn:
        state = harness.tool_turn[1]
        focus = state.focus
        surfaced = graph.get(focus.surfaced_task_id or "")
        if surfaced and surfaced.held_by:
            focus.surfaced_task_id = None
        elif surfaced and surfaced.status == "passed" and surfaced.commit_sha:
            # The child's work already has a commit. This turn's checkpoint is the parent's.
            focus.surfaced_task_id = None
            if cursor == surfaced.id:
                move_cursor(harness, dag_focus.current_task_id(graph, cursor) or state.root_task_id)
                cursor = harness.curator.cursor()
    # A frozen wire shape, pinned by test_graph_update_snapshot_payload_is_wire_stable.
    nodes = {
        nid: {
            "title": n.title,
            **({"rationale": n.rationale} if n.rationale else {}),
            "status": n.status,
            "parent_id": n.parent_id,
            "children": list(n.children),
            "created_by": n.created_by,
            "standing": n.standing,
            **({"held_by": list(n.held_by)} if n.held_by else {}),
            **({"queued": list(n.queued)} if n.queued else {}),
            **({"notes": n.notes} if n.notes else {}),
            **({"awaiting_mark": True} if n.awaiting_mark else {}),
        }
        for nid, n in graph.items()
    }
    harness.emit(journal_operator.GraphUpdate(nodes=nodes, cursor=cursor))


def open_subtasks(
    harness: loop.Harness, *, awaiting_mark_only: bool = False
) -> list[tuple[str, str]]:
    """List the worker's open subtasks as (id, title) pairs, in run mode.

    A plan's tasks are its deliverable, open by design.

    Args:
        harness: The execution's harness.
        awaiting_mark_only: Include only tasks whose children returned for a verdict.

    Returns:
        The open subtasks; empty without a curator or outside run mode.
    """
    if harness.curator is None or harness.mode != "run":
        return []
    nodes = harness.curator.nodes()
    if awaiting_mark_only:
        nodes = {nid: node for nid, node in nodes.items() if node.awaiting_mark}
    return advice.open_subtasks(nodes)


def checkpoint_graph_version(harness: loop.Harness) -> int:
    """Return the graph version for the per-turn checkpoint, 0 without a curator."""
    if harness.curator is None:
        return 0
    return harness.curator.graph_version


def load_memory_index(harness: loop.Harness) -> str | None:
    """Return the repo memory index for the system prompt.

    Args:
        harness: The execution's harness.

    Returns:
        The index text, "" when the memory is empty or unreadable; None without a state dir
        or in read_only mode.
    """
    if harness.state_dir is None or harness.mode == "read_only":
        return None
    return agent6_memory.index_text(
        harness.state_dir, session_id=harness.session_id, execution_id=harness.execution_id
    )


def load_skills(harness: loop.Harness) -> skills.ResolvedSkills | None:
    """Return the installed skills for the system prompt, in run mode.

    The dispatcher's resolution is reused, so the index and what use_skill serves
    cannot diverge.

    Args:
        harness: The execution's harness.

    Returns:
        The resolved skills, or None when nothing renders.
    """
    if harness.mode != "run":
        return None
    resolved = harness.dispatcher.resolved_skills()
    for w in resolved.warnings:
        harness.log(f"LOOP: skills: WARNING: {w}")
        harness.emit(journal_context.SkillsWarning(warning=w))
    if resolved.enabled or resolved.always:
        harness.log(
            f"LOOP: skills: {len(resolved.enabled)} indexed, {len(resolved.always)} always-on"
        )
        return resolved
    return None


def emit_start(harness: loop.Harness, event: journal.SessionStart | journal.SessionResume) -> None:
    """Emit a start-family record through the emitter that stamps the worker pid."""
    harness.dispatcher.verify_tree = harness.parts.chain.tree_sha
    if harness.ancestors:
        # Only an execution that another one launched names any.
        event = event.model_copy(update={"ancestors": harness.ancestors})
    if harness.events is not None:
        process.emit_session_start(
            harness.events, harness.events.path.parent, event, settings=harness.parts.settings
        )


def budget_fraction_remaining(harness: loop.Harness) -> float | None:
    """Return the fraction of the token budget left, or None without a tracker."""
    if harness.budget is None:
        return None
    return harness.budget.fraction_remaining()
