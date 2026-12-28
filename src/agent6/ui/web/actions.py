# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Drive a run or a machine from the browser.

Mutations use the answer-file contract (`agent6.sessions.ipc`), the config writer or the
same `agent6` CLI a user would run (`agent6.ui.spawn`) with fixed argv: the task
is one argv element, the quick ops shell fixed subcommands, nothing executes
arbitrary input. The browser is trusted as far as the operator behind the bind.
"""

from __future__ import annotations

import contextlib
import pathlib
from collections.abc import Sequence
from typing import Any

from agent6 import directive, errors, grammar
from agent6 import paths as agent6_paths
from agent6.app import fork, merge_plan, stop, undo
from agent6.app import reporter as app_reporter
from agent6.app.machine import listing as machine_listing
from agent6.config import io, notices, validation, write, write_entries
from agent6.machine import journal as machine_journal
from agent6.machine import schema, semantics
from agent6.sessions import ipc, ipc_approvals, ipc_questions, ipc_steer, layout
from agent6.sessions import manifest as sessions_manifest
from agent6.ui import directive_actions, operator_images, spawn
from agent6.ui.web import model
from agent6.viewmodel import listing
from agent6.viewmodel.machine import logs as machine_logs
from agent6.viewmodel.machine import state as machine_state
from agent6.viewmodel.session import records as state_types
from agent6.viewmodel.session import state as session_state


def spawn_machine_create(
    cwd: pathlib.Path, task: str, config_paths: tuple[pathlib.Path, ...] = ()
) -> tuple[str | None, str]:
    """Spawn `agent6 machine create <task>` detached.

    Args:
        cwd: The repository.
        task: What the machine is for.
        config_paths: The `--config` files in command-line order.

    Returns:
        The draft dir name to watch and "", or None and the reason.
    """
    if not task.strip():
        return None, "empty task"
    draft, err = spawn.spawn_and_locate(
        [*spawn.agent6_argv(config_paths), "machine", "create", "--", task],
        cwd,
        before=set(model.draft_dir_paths(cwd)),
        list_dirs=lambda: model.draft_dir_paths(cwd),
    )
    return (draft.name if draft is not None else None), err


def spawn_machine_run(
    cwd: pathlib.Path,
    machine_file: str,
    config_paths: tuple[pathlib.Path, ...] = (),
    *,
    restart: bool = False,
) -> tuple[bool, str]:
    """Spawn `agent6 machine run <file>` detached.

    Started means the child wrote its pid as the instance's worker.pid, so a refusal
    before that surfaces its stderr instead of a false "started".

    Args:
        cwd: The repository.
        machine_file: A listed machine file, by path or by the name it declares (never an
            arbitrary path).
        config_paths: The `--config` files in command-line order.
        restart: Archive the previous run before starting.

    Returns:
        Whether it started, and the note or the refusal.
    """
    listed = {str(file) for file in machine_listing.listed_files(cwd)}
    if machine_file not in listed:
        try:
            machine_file = str(machine_listing.machine_file(machine_file, cwd))
        except errors.OperatorError as exc:
            return False, str(exc)
    if machine_file not in listed:
        return False, f"unknown machine file {machine_file!r}: give a listed path or name"
    try:
        spec = semantics.load_machine(pathlib.Path(machine_file))
    except schema.MachineError as exc:
        return False, f"invalid machine file: {exc}"
    instance = layout.machines_root(agent6_paths.state_dir(cwd)) / spec.machine
    err = spawn.start_machine(
        cwd, pathlib.Path(machine_file), instance, config_paths, restart=restart
    )
    return (err == ""), (err or "started")


def _live_session_dir(cwd: pathlib.Path, session_id: str) -> pathlib.Path | tuple[bool, str]:
    """Return the session dir a verb acts on, or its refusal.

    A dead run is refused whatever the page still offers: nothing would consume the
    answer or the marker, and the next resume drops them.

    Args:
        cwd: The repository.
        session_id: The run.

    Returns:
        The session dir, or False and the refusal for an unknown or dead run.
    """
    session_dir = model.session_dir_for(cwd, session_id)
    if session_dir is None:
        return False, f"no session {session_id!r}"
    if not listing.session_is_live(session_dir):
        return False, "the session is not live; resume it instead"
    return session_dir


def approve(cwd: pathlib.Path, session_id: str, prompt_id: str, answer: str) -> tuple[bool, str]:
    """Answer a pending approval prompt with the operator's literal choice.

    Args:
        cwd: The repository.
        session_id: The run.
        prompt_id: The prompt's id; refused unless that prompt is still open.
        answer: `yes`, `no`, `session`, `session-deny` or `deny-unlisted`.

    Returns:
        Whether the answer landed, and the note or the refusal.
    """
    session_dir = _live_session_dir(cwd, session_id)
    if isinstance(session_dir, tuple):
        return session_dir
    prompt = session_state.open_approval(session_dir)
    if prompt is None or prompt.id != prompt_id:
        return False, "that approval is no longer open"
    if not ipc_approvals.write_answer(session_dir, prompt_id, answer):
        return False, ipc.ANSWERED_ELSEWHERE
    return True, "answered"


def answer_question(
    cwd: pathlib.Path, session_id: str, question_id: str, answers: list[str]
) -> tuple[bool, str]:
    """Answer a pending `ask_user` prompt, one answer per question by index.

    A queued question's answer reaches the run at its next turn; an ended run's waits for
    the resume that delivers it.

    Args:
        cwd: The repository.
        session_id: The run.
        question_id: The prompt's id; refused unless that prompt is still pending.
        answers: A count mismatch is refused.

    Returns:
        Whether the answers landed, and the note or the refusal.
    """
    session_dir = model.session_dir_for(cwd, session_id)
    if session_dir is None:
        return False, f"no session {session_id!r}"
    prompt = _pending_set(session_dir, question_id, len(answers))
    if isinstance(prompt, str):
        return False, prompt
    if not ipc_questions.write_question_answers(session_dir, question_id, answers):
        return False, ipc.ANSWERED_ELSEWHERE
    if not listing.session_is_live(session_dir):
        return True, "saved; the resume delivers it"
    return (
        True,
        "answered" if prompt.blocking else "answered; the session reads it at its next turn",
    )


def save_question_draft(
    cwd: pathlib.Path, session_id: str, question_id: str, draft: list[str]
) -> tuple[bool, str]:
    """Save the operator's unsent answers to a pending `ask_user` prompt; nothing is sent.

    Args:
        cwd: The repository.
        session_id: The run.
        question_id: The prompt's id; refused unless that prompt is still pending.
        draft: One entry per question, "" for one not drafted; a count mismatch is refused.

    Returns:
        Whether the draft was saved, and the note or the refusal.
    """
    session_dir = model.session_dir_for(cwd, session_id)
    if session_dir is None:
        return False, f"no session {session_id!r}"
    return _save_draft(session_dir, question_id, draft)


def _save_draft(answer_dir: pathlib.Path, question_id: str, draft: list[str]) -> tuple[bool, str]:
    """Save a pending set's draft in the dir its answer goes to: a run's or an agent state's.

    Args:
        answer_dir: The dir holding the set's journal and its `questions/`.
        question_id: The prompt's id; refused unless that prompt is still pending.
        draft: One entry per question; a count mismatch is refused.

    Returns:
        Whether the draft was saved, and the note or the refusal.
    """
    refusal = _pending_set(answer_dir, question_id, len(draft))
    if isinstance(refusal, str):
        return False, refusal
    if ipc_questions.question_answers_written(answer_dir, question_id):
        return False, ipc.ANSWERED_ELSEWHERE
    ipc_questions.write_question_draft(answer_dir, question_id, draft)
    return True, ipc_questions.DRAFT_SAVED


def question_draft_payload(answer_dir: pathlib.Path | None, question_id: str) -> dict[str, Any]:
    """Return the draft of a pending `ask_user` prompt, for its form.

    Attributes:
        draft: One entry per question; null for no draft or a prompt no longer pending.

    Args:
        answer_dir: The run's or agent state's dir; None for one that does not exist.
        question_id: The prompt's id.

    Returns:
        The draft payload.
    """
    if answer_dir is None:
        return {"draft": None}
    prompt = next(
        (q for q in session_state.pending_questions(answer_dir) if q.id == question_id), None
    )
    draft = (
        None
        if prompt is None
        else ipc_questions.read_question_draft(answer_dir, question_id, len(prompt.questions))
    )
    return {"draft": None if draft is None else list(draft)}


def _pending_set(
    session_dir: pathlib.Path, question_id: str, count: int
) -> state_types.QuestionPrompt | str:
    """Return a pending `ask_user` prompt, or the refusal.

    Args:
        session_dir: The run's dir.
        question_id: The prompt's id.
        count: The entries the request carries, one per question.

    Returns:
        The prompt; the refusal for a prompt that is no longer pending, or a count other
        than its questions'.
    """
    prompt = next(
        (q for q in session_state.pending_questions(session_dir) if q.id == question_id), None
    )
    if prompt is None:
        return ipc_questions.NO_LONGER_OPEN
    if count != len(prompt.questions):
        # The asking side raises on a mismatch after consuming the file, losing the text.
        return f"that prompt has {grammar.plural(len(prompt.questions), 'question')}"
    return prompt


def steer(
    cwd: pathlib.Path,
    session_id: str,
    text: str,
    *,
    foreground_target: str | None = None,
    config_paths: tuple[pathlib.Path, ...] = (),
    images: Sequence[operator_images.EncodedImage] = (),
) -> tuple[bool, str]:
    """Steer a live run at its next safe boundary.

    Args:
        cwd: The repository.
        session_id: The run.
        text: A free instruction; "" continues, "abort" stops the run.
        foreground_target: The displayed command for a button press, None for a typed directive.
        config_paths: The server's `--config`, which a `/btw` asks on.
        images: The images sent with the instruction.

    Returns:
        Whether the request landed, and the note or the refusal.
    """
    arg = directive.parse_background(text)
    if directive.parse_stop(text) is not None or arg is not None:
        session_dir = model.session_dir_for(cwd, session_id)
        if session_dir is None:
            return False, f"no session {session_id!r}"
        if arg is not None and not images:
            return directive_actions.background_command(session_dir, arg, target=foreground_target)
    else:
        session_dir = _live_session_dir(cwd, session_id)
        if isinstance(session_dir, tuple):
            return session_dir
    return directive_actions.submit_composer_line(
        session_dir, text, config_paths=config_paths, images=images
    )


def fork_run(
    cwd: pathlib.Path, session_id: str, config_paths: tuple[pathlib.Path, ...] = ()
) -> tuple[dict[str, str] | None, str]:
    """Fork a run at its latest checkpoint into a new, unstarted run.

    Attributes:
        new_session_id: The forked session identifier.

    Args:
        cwd: The repository.
        session_id: The run.
        config_paths: The `--config` files in command-line order.

    Returns:
        The new session id in a dict and "", or None and the reason.
    """
    session_dir = model.session_dir_for(cwd, session_id)
    if session_dir is None:
        return None, f"no session {session_id!r}"
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    child, rc = fork.create_fork(config_paths, session_dir.name, cwd=cwd, reporter=reporter)
    if rc != 0:
        return None, (spawn.capture_message(said[-1]) if said else "fork failed")
    return {"new_session_id": child}, ""


def undo_session(
    cwd: pathlib.Path, session_id: str, config_paths: tuple[pathlib.Path, ...] = ()
) -> tuple[dict[str, str] | None, str]:
    """Fork a finished run at the state before its last operator message, unstarted.

    A live run is refused: its `/undo` rides the steer channel.

    Attributes:
        new_session_id: The child session created by undo.
        undone_text: The instruction removed by undo.
        notice: The undo result message.

    Args:
        cwd: The repository.
        session_id: The run.
        config_paths: The `--config` files in command-line order.

    Returns:
        The new session id, the undone text and the rewind notice in a dict and "", or None
        and the reason.
    """
    session_dir = model.session_dir_for(cwd, session_id)
    if session_dir is None:
        return None, f"no session {session_id!r}"
    if listing.session_is_live(session_dir):
        return None, "the session is live; /undo rides the steer channel from the composer"
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    result = undo.undo_fork(config_paths, session_dir.name, cwd=cwd, reporter=reporter)
    if result is None:
        return None, (spawn.capture_message(said[-1]) if said else "undo failed")
    child, text = result
    notice = "\n".join(line.removeprefix("[agent6] ") for line in said)
    return {"new_session_id": child, "undone_text": text, "notice": notice}, ""


def resume_run(
    cwd: pathlib.Path,
    session_id: str,
    text: str = "",
    *,
    preset: str = "",
    route: str = "",
    effort: str = "",
    merge: str = "",
    config_paths: tuple[pathlib.Path, ...] = (),
    images: Sequence[operator_images.EncodedImage] = (),
) -> tuple[bool, str]:
    """Resume a finished or stopped run detached.

    Args:
        cwd: The repository.
        session_id: The run.
        text: The first steering instruction, or "".
        preset: The preset to continue under; "" as recorded.
        route: The role or `provider/model` to continue as; "" as recorded.
        effort: The reasoning effort to continue at; "" as recorded, or the picked model's.
        merge: The branch to merge into the run's work before its first turn, or "".
        config_paths: The `--config` files in command-line order.
        images: The images sent with the instruction.

    Returns:
        Whether it started, and the note or the refusal; a live run and a run whose manifest
        refuses every resume are refused.
    """
    session_dir = model.session_dir_for(cwd, session_id)
    if session_dir is None:
        return False, f"no session {session_id!r}"
    if listing.session_is_live(session_dir):
        return False, "the session is still live; steer it instead"
    # The resume itself reads the manifest first and refuses one it cannot read.
    with contextlib.suppress(sessions_manifest.ManifestError):
        manifest = sessions_manifest.read_manifest(session_dir)
        if blocker := listing.manifest_resume_blocker(manifest, session_dir.name):
            return False, f"cannot resume {session_dir.name}: {blocker}"
    if not (text.strip() or merge or images) and listing.finished_needs_new_work(session_dir):
        return False, (
            f"session {session_id!r} already finished (the agent called finish_session);"
            " type what to do next"
        )
    err = spawn.spawn_detached_resume(
        cwd,
        session_dir.name,
        steer=text,
        preset=preset,
        model=route,
        effort=effort,
        config_paths=config_paths,
        flags=(f"--merge={merge}",) if merge else (),
        images=images,
    )
    return (err == ""), (err or "resuming")


def stop_run(cwd: pathlib.Path, session_id: str, *, after_turn: bool) -> stop.StopOutcome:
    """Stop a run now, or after the current turn's tool results and auto-commit.

    Args:
        cwd: The repository.
        session_id: The run.
        after_turn: Let the current turn finish first.

    Returns:
        What the stop did.
    """
    session_dir = model.session_dir_for(cwd, session_id)
    if session_dir is None:
        return stop.StopOutcome(session_id, False, "not_live", f"no session {session_id!r}")
    return stop.stop_session(session_dir, after_turn=after_turn)


def stop_child(cwd: pathlib.Path, session_id: str, child: str) -> tuple[bool, str]:
    """Stop one child of a run, running or queued.

    Args:
        cwd: The repository.
        session_id: The run that dispatched the child.
        child: The child's session id.

    Returns:
        Whether the stop landed, and the message or the refusal.
    """
    session_dir = model.session_dir_for(cwd, session_id)
    if session_dir is None:
        return False, f"no session {session_id!r}"
    out = stop.stop_child(session_dir, child)
    return (out.ok, out.message) if out else (False, directive_actions.stop_refusal(child))


def compact_run(cwd: pathlib.Path, session_id: str) -> tuple[bool, str]:
    """Ask a live run to compact its context at the next safe boundary.

    Args:
        cwd: The repository.
        session_id: The run.

    Returns:
        Whether the request landed, and the note or the refusal.
    """
    session_dir = _live_session_dir(cwd, session_id)
    if isinstance(session_dir, tuple):
        return session_dir
    if reason := ipc.context_refusal(session_dir, "compact"):
        return False, reason
    if not ipc.request_compact(session_dir):
        return False, "could not write the compaction request"
    return True, "compaction requested"


def machine_state_dir(cwd: pathlib.Path, name: str, state_dir: str = "") -> pathlib.Path | None:
    """Return the per-state dir an answer belongs in.

    Args:
        cwd: The repository.
        name: The machine instance.
        state_dir: The state dir the client rendered the prompt from (`0001-work`), or ""
            for the newest state; validated as one existing path component.

    Returns:
        The state dir, or None for an unknown machine or no active agent state.
    """
    machine_dir = model.machine_dir_for(cwd, name)
    if machine_dir is None:
        return None
    if state_dir:
        if not layout.is_safe_session_id(state_dir):
            return None
        target = machine_dir / "states" / state_dir
        return target if target.is_dir() else None
    log = machine_logs.newest_state_log(machine_dir)
    return log.parent if log is not None else None


def _machine_dir_or_missing(cwd: pathlib.Path, name: str) -> pathlib.Path:
    """Return the instance dir the verb refusal reads; a missing one names the machine unknown."""
    return (
        model.machine_dir_for(cwd, name) or layout.machines_root(agent6_paths.state_dir(cwd)) / name
    )


def machine_stop(cwd: pathlib.Path, name: str) -> tuple[bool, str]:
    """Write the stop marker for a running machine; it parks at its next transition.

    Args:
        cwd: The repository.
        name: The machine instance.

    Returns:
        Whether it succeeded, and the note or the refusal; nothing to stop is a note.
    """
    machine_dir = _machine_dir_or_missing(cwd, name)
    ok, answer = machine_state.verb_answer(machine_dir, name, "stop")
    if not ok or answer:
        return ok, answer
    machine_journal.write_stop_request(machine_dir)
    return True, "stop requested; the machine parks at its next transition boundary"


def machine_poke(
    cwd: pathlib.Path, name: str, *, data: Any = None, message: str = ""
) -> tuple[bool, str]:
    """Poke a waiting machine, optionally with a payload the next tool reads.

    Args:
        cwd: The repository.
        name: The machine instance.
        data: Any JSON payload; wins over the message.
        message: A string payload.

    Returns:
        Whether the poke landed, and the note or the refusal.
    """
    machine_dir = _machine_dir_or_missing(cwd, name)
    ok, refusal = machine_state.verb_answer(machine_dir, name, "poke")
    if not ok or refusal:
        return False, refusal
    payload: Any = data if data is not None else (message or None)
    try:
        machine_journal.MachineJournal(machine_dir).poke(payload)
    except machine_journal.JournalError as exc:
        return False, str(exc)
    return True, "poked"


def _state_dir_for_verb(
    cwd: pathlib.Path, name: str, verb: machine_state.MachineVerb, state_dir: str
) -> pathlib.Path | tuple[bool, str]:
    """Return the agent-state dir a prompt answer or a steer lands in, or the refusal.

    A state the machine has left reads nothing and its question ids repeat in the next,
    so it is refused rather than rerouted.

    Args:
        cwd: The repository.
        name: The machine instance.
        verb: The verb, for the refusal.
        state_dir: The state dir the client rendered, or "" for the newest.

    Returns:
        The state dir, or False and the refusal.
    """
    machine_dir = _machine_dir_or_missing(cwd, name)
    ok, refusal = machine_state.verb_answer(machine_dir, name, verb)
    if not ok or refusal:
        return False, refusal
    agent_state = machine_state_dir(cwd, name, state_dir)
    if agent_state is None:
        return False, f"no active agent state for machine {name!r}"
    newest = machine_logs.newest_state_log(machine_dir)
    if newest is not None and agent_state != newest.parent:
        return False, (
            f"machine {name!r} has moved on from {agent_state.name} to {newest.parent.name}:"
            " the prompt shown is closed"
        )
    return agent_state


def machine_approve(
    cwd: pathlib.Path, name: str, prompt_id: str, answer: str, *, state_dir: str = ""
) -> tuple[bool, str]:
    """Answer a pending approval in the agent state the prompt was rendered from.

    Args:
        cwd: The repository.
        name: The machine instance.
        prompt_id: The prompt's id; refused unless that prompt is still open.
        answer: `yes`, `no`, `session`, `session-deny` or `deny-unlisted`.
        state_dir: The state dir the client rendered, or "" for the newest.

    Returns:
        Whether the answer landed, and the note or the refusal.
    """
    target = _state_dir_for_verb(cwd, name, "answer", state_dir)
    if not isinstance(target, pathlib.Path):
        return target
    prompt = session_state.open_approval(target)
    if prompt is None or prompt.id != prompt_id:
        return False, "that approval is no longer open"
    if not ipc_approvals.write_answer(target, prompt_id, answer):
        return False, ipc.ANSWERED_ELSEWHERE
    return True, "answered"


def machine_answer(
    cwd: pathlib.Path, name: str, question_id: str, answers: list[str], *, state_dir: str = ""
) -> tuple[bool, str]:
    """Answer a pending `ask_user` prompt in the agent state it was rendered from.

    Args:
        cwd: The repository.
        name: The machine instance.
        question_id: The prompt's id; refused unless that prompt is still open.
        answers: One per question, in order; a count mismatch is refused.
        state_dir: The state dir the client rendered, or "" for the newest.

    Returns:
        Whether the answers landed, and the note or the refusal.
    """
    target = _state_dir_for_verb(cwd, name, "answer", state_dir)
    if not isinstance(target, pathlib.Path):
        return target
    prompt = next((q for q in session_state.pending_questions(target) if q.id == question_id), None)
    if prompt is None:
        return False, ipc_questions.NO_LONGER_OPEN
    if len(answers) != len(prompt.questions):
        return False, f"that prompt has {grammar.plural(len(prompt.questions), 'question')}"
    if not ipc_questions.write_question_answers(target, question_id, answers):
        return False, ipc.ANSWERED_ELSEWHERE
    return True, "answered"


def machine_save_draft(
    cwd: pathlib.Path, name: str, question_id: str, draft: list[str], *, state_dir: str = ""
) -> tuple[bool, str]:
    """Save the draft of a pending `ask_user` prompt in the agent state it was rendered from.

    Args:
        cwd: The repository.
        name: The machine instance.
        question_id: The prompt's id; refused unless that prompt is still open.
        draft: One entry per question; a count mismatch is refused.
        state_dir: The state dir the client rendered, or "" for the newest.

    Returns:
        Whether the draft was saved, and the note or the refusal.
    """
    target = _state_dir_for_verb(cwd, name, "answer", state_dir)
    if not isinstance(target, pathlib.Path):
        return target
    return _save_draft(target, question_id, draft)


def machine_steer(
    cwd: pathlib.Path, name: str, text: str, *, state_dir: str = ""
) -> tuple[bool, str]:
    """Steer the agent state the operator is viewing, under the run steer's contract.

    Args:
        cwd: The repository.
        name: The machine instance.
        text: A free instruction; "" continues, "abort" stops the agent state.
        state_dir: The state dir the client rendered, or "" for the newest.

    Returns:
        Whether the request landed, and the note or the refusal.
    """
    target = _state_dir_for_verb(cwd, name, "steer", state_dir)
    if not isinstance(target, pathlib.Path):
        return target
    if not ipc_steer.submit_steer(target, text):
        return False, "could not write the steer request"
    return True, "steer requested"


def merge_run(
    cwd: pathlib.Path,
    session_id: str,
    method: str = "",
    config_paths: tuple[pathlib.Path, ...] = (),
    titles: Sequence[str] = (),
) -> tuple[merge_plan.MergeEnd, str]:
    """Merge a run's branch in this process, as `agent6 sessions merge` does.

    Args:
        cwd: The repository.
        session_id: The run.
        method: `tasks`, `squash`, `merge` or `ff_only`; "" takes `git.merge_method`.
        config_paths: The `--config` files in command-line order.
        titles: The operator's title for each commit, "" to keep the commit's own; empty for
            none.

    Returns:
        How the merge ended, and what it said.
    """
    session_dir = model.session_dir_for(cwd, session_id)
    if session_dir is None:
        return merge_plan.MergeEnd(2), f"no session {session_id!r}"
    end, said = merge_plan.merge_session_dir(
        cwd, session_dir, method=method or None, config_paths=config_paths, titles=titles
    )
    return end, spawn.capture_message(said)


def review_run(
    cwd: pathlib.Path, session_id: str, config_paths: tuple[pathlib.Path, ...] = ()
) -> tuple[dict[str, str] | None, str]:
    """Review a finished run's record through `agent6 sessions review`, a call of minutes.

    Attributes:
        review: The completed run review as Markdown.

    Args:
        cwd: The repository.
        session_id: The run.
        config_paths: The `--config` files in command-line order.

    Returns:
        The review markdown in a dict and "", or None and the CLI's refusal.
    """
    ok, text = spawn.run_cli_output(
        [*spawn.agent6_argv(config_paths), "sessions", "review", "--", session_id],
        cwd,
        timeout_s=900.0,
    )
    return ({"review": text}, "") if ok else (None, text)


def prune_sessions(
    cwd: pathlib.Path,
    *,
    delete_squashed: bool = False,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> tuple[bool, str]:
    """Prune merged run branches through `agent6 sessions prune`.

    Args:
        cwd: The repository.
        delete_squashed: Pass `--delete-squashed`, without which a squash-merged branch stays.
        config_paths: The `--config` files in command-line order.

    Returns:
        Whether the CLI succeeded, and its message.
    """
    argv = [*spawn.agent6_argv(config_paths), "sessions", "prune"]
    if delete_squashed:
        argv.append("--delete-squashed")
    return spawn.run_cli_capture(argv, cwd)


def remove_session(
    cwd: pathlib.Path, session_id: str, config_paths: tuple[pathlib.Path, ...] = ()
) -> tuple[bool, str]:
    """Delete one run's history through `agent6 sessions remove`; the branch is prune's.

    Args:
        cwd: The repository.
        session_id: The run.
        config_paths: The `--config` files in command-line order.

    Returns:
        Whether the CLI succeeded, and its message; a live run is refused.
    """
    return spawn.run_cli_capture(
        [*spawn.agent6_argv(config_paths), "sessions", "remove", "--yes", "--", session_id], cwd
    )


def remove_asks(cwd: pathlib.Path, config_paths: tuple[pathlib.Path, ...] = ()) -> tuple[bool, str]:
    """Clear every saved ask through `agent6 sessions remove --asks`.

    Args:
        cwd: The repository.
        config_paths: The `--config` files in command-line order.

    Returns:
        Whether the CLI succeeded, and its message.
    """
    return spawn.run_cli_capture(
        [*spawn.agent6_argv(config_paths), "sessions", "remove", "--asks", "--yes"], cwd
    )


def set_config(
    cwd: pathlib.Path,
    key: str,
    value: str,
    *,
    repo: bool = False,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> tuple[bool, str]:
    """Set a config leaf or update a section through the validated `agent6 config set` writer.

    Under a selected preset the key lands in its `[presets.<name>]` table, as the page shows
    the config.

    Args:
        cwd: The repository.
        key: The setting's dotted name, such as `sandbox.network`.
        value: The value as typed.
        repo: Write to the per-repo config instead of the global one.
        config_paths: The `--config` files in command-line order.

    Returns:
        Whether the CLI succeeded, and its message.
    """
    argv = [*spawn.agent6_argv(config_paths), "config", "set"]
    if repo:
        argv.append("--repo")
    argv += ["--", write.preset_key(model.selected_preset(cwd, config_paths), key), value]
    return spawn.run_cli_capture(argv, cwd)


def add_preset(cwd: pathlib.Path, name: str, *, repo: bool = False) -> tuple[bool, str]:
    """Create an empty `[presets.<name>]` table in the chosen layer and select it there.

    Args:
        cwd: The repository.
        name: The preset name.
        repo: The repo layer instead of the global one.

    Returns:
        Whether the table exists and is selected now, and the note or the refusal.
    """
    try:
        err = write.add_preset(cwd, name, to_repo=repo)
    except (validation.ConfigError, errors.OperatorError) as exc:
        return False, str(exc)
    if err:
        return False, err
    layer = "repo" if repo else "global"
    return True, f"[presets.{name.strip()}] is in the {layer} config and selected there."


def remove_preset(cwd: pathlib.Path, name: str) -> tuple[bool, str]:
    """Remove a `[presets.<name>]` table from both config layers and reset `agent6.preset`.

    Args:
        cwd: The repository.
        name: The preset name.

    Returns:
        Whether anything was removed, and the note or the refusal.
    """
    had_table = write.preset_layer(cwd, name) is not None
    try:
        result = write.remove_preset(cwd, name)
    except (validation.ConfigError, errors.OperatorError) as exc:
        return False, str(exc)
    if result.error:
        return False, result.error
    if not result.removed:
        return False, f"[presets.{name}] is not in the global or repo config, and not selected."
    if had_table:
        return True, f"Removed [presets.{name}]; preset is none."
    return True, f"preset is none; {name} is a built-in preset and has no table."


def add_entry(
    cwd: pathlib.Path,
    table: str,
    name: str,
    fields: dict[str, str],
    *,
    repo: bool = False,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> tuple[bool, str]:
    """Add or update a named entry through the shared config writer.

    Args:
        cwd: The repository.
        table: The registry table's path.
        name: The entry's name, stripped; blank is refused.
        fields: Form values; blank fields keep their existing values.
        repo: Write to the per-repo config instead of the global one.
        config_paths: The editor's `--config` files.

    Returns:
        Whether the write landed, and the note or the refusal.
    """
    entry_table = next((t for t in write_entries.ENTRY_TABLES if t.path == table), None)
    if entry_table is None:
        return False, f"unknown entry table: {table}"
    if unknown := fields.keys() - set(entry_table.fields):
        return False, f"unknown fields for {table}: {', '.join(sorted(unknown))}"
    preset = model.selected_preset(cwd, config_paths)
    try:
        err = write_entries.add_entry(cwd, entry_table, name, fields, to_repo=repo, preset=preset)
    except (validation.ConfigError, errors.OperatorError) as exc:
        return False, str(exc)
    if err:
        return False, err
    key = write.preset_key(preset, io.render_key((*io.split_key(table), name.strip())))
    keys = (
        [key]
        if entry_table.leaf
        else [io.render_key((*io.split_key(key), f)) for f, raw in fields.items() if raw.strip()]
    )
    return True, notices.write_message(
        cwd,
        keys,
        f"set {key}" if entry_table.leaf else f"set [{key}]",
        to_repo=repo,
        config_paths=config_paths,
    )


def remove_entry(
    cwd: pathlib.Path,
    table: str,
    name: str,
    *,
    preset: str,
    repo: bool,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> tuple[bool, str]:
    """Remove a whole named entry from the confirmed preset and layer.

    Args:
        cwd: The repository.
        table: The registry table's path.
        name: The entry's name, stripped; blank is refused.
        preset: The confirmed preset name, or an empty string for no preset.
        repo: Remove from the per-repo config instead of the global one.
        config_paths: The editor's `--config` files.

    Returns:
        Whether the write succeeded, and the note or the refusal.
    """
    entry_table = next((t for t in write_entries.ENTRY_TABLES if t.path == table), None)
    if entry_table is None:
        return False, f"unknown entry table: {table}"
    name = name.strip()
    if not name:
        return False, f"{entry_table.label} name is required"
    source = "repo" if repo else "global"
    try:
        if preset != model.selected_preset(cwd, config_paths) or (
            preset and write.preset_remove_layer(cwd, preset) != source
        ):
            return False, "The preset or config layer changed. Nothing was removed."
        result = write_entries.remove_entry(cwd, entry_table, name, to_repo=repo, preset=preset)
    except (validation.ConfigError, errors.OperatorError) as exc:
        return False, str(exc)
    if result.error:
        return False, result.error
    key = write.preset_key(preset, io.render_key((*io.split_key(table), name)))
    message = (
        f"removed {key} from {source} config"
        if result.removed
        else f"{key} is not set in {source} config"
    )
    return True, notices.write_message(cwd, [key], message, to_repo=repo, config_paths=config_paths)


def add_reviewer(
    cwd: pathlib.Path,
    fields: dict[str, str],
    *,
    repo: bool = False,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> tuple[bool, str]:
    """Append the form's reviewer, to the selected preset's roster when one is selected.

    Args:
        cwd: The repository.
        fields: The reviewer fields as typed.
        repo: Write to the repo config instead of the global one.
        config_paths: The editor's `--config` files.

    Returns:
        Whether the write landed, and the confirmation or validation error.
    """
    preset = model.selected_preset(cwd, config_paths)
    try:
        err = write_entries.add_reviewer(cwd, fields, to_repo=repo, preset=preset)
    except errors.OperatorError as exc:
        return False, str(exc)
    if err:
        return False, err
    return True, notices.write_message(
        cwd,
        [write.preset_key(preset, "review.reviewers")],
        "added reviewer",
        to_repo=repo,
        config_paths=config_paths,
    )


def remove_reviewer(
    cwd: pathlib.Path,
    index: int,
    *,
    repo: bool,
    preset: str,
    expected: write_entries.ReviewerSnapshot,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> tuple[bool, str]:
    """Remove a zero-based reviewer position; a selected preset's roster when one is selected.

    Args:
        cwd: The repository.
        index: The position to remove.
        repo: Write to the repo config instead of the global one.
        preset: The confirmed preset, or an empty string for no preset.
        expected: The confirmed roster and its source.
        config_paths: The editor's `--config` files.

    Returns:
        Whether the write landed, and the confirmation or validation error.
    """
    try:
        err = write_entries.remove_reviewer(
            cwd, index, to_repo=repo, preset=preset, expected=expected, config_paths=config_paths
        )
    except (validation.ConfigError, errors.OperatorError) as exc:
        return False, str(exc)
    if err:
        return False, err
    return True, notices.write_message(
        cwd,
        [write.preset_key(preset, "review.reviewers")],
        f"removed reviewer {index + 1}",
        to_repo=repo,
        config_paths=config_paths,
    )


def unset_config(
    cwd: pathlib.Path,
    key: str,
    *,
    repo: bool = False,
    config_paths: tuple[pathlib.Path, ...] = (),
) -> tuple[bool, str]:
    """Unset one config leaf through `agent6 config unset`.

    Under a selected preset the key is read in its `[presets.<name>]` table.

    Args:
        cwd: The repository.
        key: The setting's dotted name, such as `sandbox.network`.
        repo: Remove it from the per-repo config instead of the global one.
        config_paths: The `--config` files in command-line order.

    Returns:
        Whether the CLI succeeded, and its message.
    """
    argv = [*spawn.agent6_argv(config_paths), "config", "unset"]
    if repo:
        argv.append("--repo")
    argv += ["--", write.preset_key(model.selected_preset(cwd, config_paths), key)]
    return spawn.run_cli_capture(argv, cwd)
