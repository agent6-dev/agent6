"""Open tasks and supply the execution's graph, memory and budget facts."""

from __future__ import annotations

import dataclasses
import uuid
from typing import TYPE_CHECKING

import pydantic

from agent6 import kinds, operator_input
from agent6.context import memory as agent6_memory
from agent6.context import skills
from agent6.graph import curator as graph_curator
from agent6.graph import models
from agent6.harness import advice, loop_conversation, loop_state, operator_bridge
from agent6.harness.prompt import blocks as prompt_blocks
from agent6.harness.prompt import repo_context
from agent6.harness.tasks import focus as dag_focus
from agent6.prompts import notices
from agent6.sessions import journal, journal_context, journal_operator, process

if TYPE_CHECKING:
    from agent6.harness import loop


def open_task(
    harness: loop.Harness, user_task: str, images: tuple[operator_input.ImageRef, ...] = ()
) -> tuple[str, loop_conversation.Conversation, str | None, tuple[str, ...]]:
    """Open a worker's execution: the assembled system prompt, the task block, the root task.

    Args:
        harness: The execution's harness.
        user_task: The task, with any seed digest or skill block prepended.
        images: The images the operator sent with the task.

    Returns:
        The system prompt, the conversation holding the task block, the root task's
        id (None without a curator), and the AGENTS.md files the system prompt holds.
    """
    harness.log("LOOP: LOAD_CONTEXT")
    prepare_rulings_file(harness)
    repo = repo_context.load_repo_summary(harness.chain.root, harness.config.sandbox.hide_paths)
    if harness.base_rules is not None:
        # The checkout is the reviewed head: its rules are evidence, the base's bind.
        repo = dataclasses.replace(repo, agents_md=harness.base_rules, agents_md_files=())
    system = prompt_blocks.build_system_prompt(
        config=harness.config,
        repo=repo,
        mode=harness.mode,
        memory_index=load_memory_index(harness),
        memory_dir_path=str(agent6_memory.memory_dir(harness.state_dir))
        if harness.state_dir is not None
        else "",
        decisions=load_decisions(harness),
        skills=load_skills(harness),
        isolation=harness.dispatcher.isolation,
        metric=harness.dispatcher.metric,
        commands_allowed=harness.dispatcher.command_policy() != "deny",
        protected_paths=bool(harness.dispatcher.extra_protect_paths),
        dag_available=harness.dispatcher.dag_available,
        container_roots=container_roots(harness),
        web_search=harness.web_search,
    )

    # The root task is what `add_task` with `parent_id=None` attaches under.
    root_id = harness.operator_tasks.seed_root(user_task)
    if root_id is not None:
        harness.dispatcher.set_run_root_node_id(root_id)
        harness.log(f"LOOP: DAG root task seeded: {root_id}")
        if harness.mode == "run":
            mark_in_progress(harness, root_id)
        harness.operator_tasks.seed_standing(root_id, harness.standing_goal)
        emit_graph_snapshot(harness)  # show the root in the live task view

    harness.log(
        f"LOOP: mode={harness.mode} system={len(system)} chars, task={len(user_task)} chars"
    )

    dag_hint = dag_focus.initial_dag_hint(
        root_id, harness.mode, harness.config.harness.prompt.decompose == "on"
    )
    instructions = prompt_blocks.initial_instructions(harness.mode)
    loaded, unshown = operator_bridge.stored_images(
        harness.session_dir, images, harness.steering.tell_operator
    )
    initial_user = f"TASK:\n{user_task}{unshown}\n\n{instructions}{dag_hint}"
    conversation = loop_conversation.Conversation()
    conversation.notice(
        initial_user, origin=harness.task_source, operator_words=(user_task,), images=loaded
    )
    return system, conversation, root_id, repo.agents_md_files


def open_contract(
    harness: loop.Harness, contract: kinds.ConversationContract
) -> tuple[str, loop_conversation.Conversation, None, tuple[str, ...]]:
    """Open a bounded conversation: the contract's system prompt and opening, no task block.

    Args:
        harness: The execution's harness.
        contract: The contract.

    Returns:
        The system prompt, the conversation holding the opening, no root task, and no
        AGENTS.md.
    """
    harness.dispatcher.allowed_tools = contract.allowed_tools
    harness.log(
        f"LOOP: contract max_turns={contract.max_turns}"
        f" tools={','.join(contract.allowed_tools) or 'none'}"
    )
    conversation = loop_conversation.Conversation()
    conversation.notice(contract.opening, origin="contract")
    return contract.system + "\n\n" + notices.SYSTEM_LINE, conversation, None, ()


def container_roots(harness: loop.Harness) -> tuple[str, str] | None:
    """Return the command and host roots when the commands run in a container, else None."""
    target = harness.dispatcher.execution_target
    if target is None or target.transport != "container":
        return None
    return str(target.command_root), str(target.host_root)


def prepare_rulings_file(harness: loop.Harness) -> None:
    """Move a store's legacy rulings file out of the model's reach and ensure the new one.

    Every execution does this before its first turn: a resumed pre-upgrade session would
    otherwise leave `memory/DECISIONS.md` writable, and the next start would read what the
    model wrote there as the operator's rulings.

    Args:
        harness: The execution's harness.
    """
    if harness.state_dir is None:
        return
    if note := agent6_memory.migrate_legacy_decisions(harness.state_dir):
        harness.log(f"LOOP: {note}")
    agent6_memory.ensure_decisions_file(harness.state_dir)


def verify_fact(harness: loop.Harness, state: loop_state.LoopState) -> str:
    """Return the verify fact the worker reads at a resume or a restart.

    Args:
        harness: The execution's harness.
        state: The execution's state.

    Returns:
        `VerifyVerdict.fact`, or "" when no gate can judge the run and none has.
    """
    verdict = state.verify
    if not (harness.gate.present(verdict) or verdict.verify_tree or verdict.last_ok is not None):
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
    """Release focus on held work and emit the task graph for the live viewers.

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
        focus = harness.tool_turn[1].focus
        if (surfaced := graph.get(focus.surfaced_task_id or "")) and surfaced.held_by:
            focus.surfaced_task_id = None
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


def load_memory_index(harness: loop.Harness) -> str:
    """Return the repo memory index for the system prompt.

    Args:
        harness: The execution's harness.

    Returns:
        The index text; "" without a state dir, in read_only mode, or when unreadable.
    """
    if harness.state_dir is None or harness.mode == "read_only":
        return ""
    return agent6_memory.index_text(
        harness.state_dir, session_id=harness.session_id, execution_id=harness.execution_id
    )


def load_decisions(harness: loop.Harness) -> str:
    """Return the operator's recorded rulings for the prompt, "" without a state dir."""
    return agent6_memory.decisions_text(harness.state_dir) if harness.state_dir is not None else ""


def record_decision(
    harness: loop.Harness, state: loop_state.LoopState, question: str, answer: str
) -> None:
    """Append an operator's answer to the repo's decisions.md as a ruling.

    Args:
        harness: The execution's harness.
        state: The execution's state; remembers the entry for the finish-time check.
        question: The question asked.
        answer: The operator's answer.
    """
    if harness.state_dir is None or not answer.strip():
        return
    try:
        entry = agent6_memory.record_decision(
            harness.state_dir, question=question, answer=answer, session=harness.session_id
        )
    except OSError as exc:
        harness.log(f"LOOP: decision not recorded: {exc}")
        harness.emit(journal_context.DecisionUnrecorded(error=str(exc)))
        return
    state.decisions_recorded.append(entry)
    harness.log(f"LOOP: decision recorded ({len(answer)} chars)")
    harness.emit(journal_context.DecisionRecorded(question=question[:200], answer=answer[:200]))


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
    if harness.execution_started:
        harness.dispatcher.execution_id = uuid.uuid4().hex
    harness.execution_started = True
    harness.dispatcher.verify_tree = harness.chain.tree_sha
    if harness.events is not None:
        # The id is read after the rotation above, so a second start names its own execution.
        event = event.model_copy(update={"execution_id": harness.execution_id})
        process.emit_session_start(
            harness.events, harness.events.path.parent, event, settings=harness.settings
        )


def budget_fraction_remaining(harness: loop.Harness) -> float | None:
    """Return the fraction of the token budget left, or None without a tracker."""
    if harness.budget is None:
        return None
    return harness.budget.fraction_remaining()
