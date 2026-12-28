# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The questions a run's children ask, as the run's model is told of them.

With `harness.parallel.parent_answers` a child's `ask_user` question goes to its parent's
model. The dispatcher reads each running child's journal for the questions nobody has
answered and tells the model of each once, at a turn boundary.
"""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

from agent6 import grammar
from agent6.harness import loop_conversation
from agent6.harness.parallel import merge as parallel_merge
from agent6.prompts import notices
from agent6.sessions import ipc_questions
from agent6.sessions import layout as sessions_layout
from agent6.tools import tool_errors
from agent6.viewmodel.session import records as state_types

if TYPE_CHECKING:
    from agent6 import child_records
    from agent6.harness.parallel import admission
    from agent6.harness.parallel import dispatch as parallel_dispatch

# The state of a running child that is paused on a question its parent's model can answer.
WAITING_ON = "waiting on "


def child_dir(dispatcher: parallel_dispatch.ParallelDispatcher, child: str) -> pathlib.Path | None:
    """Return the session dir of one of the run's children, beside the run's own; None without."""
    if dispatcher.session_dir is None or not sessions_layout.is_safe_session_id(child):
        return None
    return dispatcher.session_dir.with_name(child)


def unanswered(
    dispatcher: parallel_dispatch.ParallelDispatcher,
    task: admission.OpenDispatch,
    started: child_records.StartedChild,
) -> tuple[state_types.QuestionPrompt, ...]:
    """Return the questions a running child's model asked that its journal holds no answer to.

    Args:
        dispatcher: The run's dispatcher.
        task: The child's dispatch.
        started: The child.

    Returns:
        The prompts, oldest first. None for a child whose launch named no parent model, one
        that has ended, and one whose execution has not reported its start.
    """
    launched = task.tasks.get(started.session_id)
    directory = child_dir(dispatcher, started.session_id)
    if launched is None or not launched.parent_answers or started.result.done() or not directory:
        return ()
    with dispatcher.question_folds.lock:
        state = dispatcher.question_folds.fold(directory / sessions_layout.LOGS_NAME)
    if state is None:
        return ()
    life = state.core.lifecycle
    continued = task.record.child(started.session_id).continuation
    if (
        life.finished
        or not life.started
        or life.executions <= (continued.sequence if continued is not None else 0)
    ):
        return ()
    return tuple(q for q in state.questions if not q.answered and not q.from_harness)


def waiting_on(
    dispatcher: parallel_dispatch.ParallelDispatcher,
    task: admission.OpenDispatch,
    started: child_records.StartedChild,
) -> str:
    """Return the id of the question a running child is paused on.

    Args:
        dispatcher: The run's dispatcher.
        task: The child's dispatch.
        started: The child.

    Returns:
        The id, or "" when it waits on none. A question whose answer is on disk no longer holds
        the child: it reads the file next.
    """
    directory = child_dir(dispatcher, started.session_id)
    return next(
        (
            question.id
            for question in unanswered(dispatcher, task, started)
            if question.blocking
            and directory is not None
            and not ipc_questions.question_answers_written(directory, question.id)
        ),
        "",
    )


def untold(
    dispatcher: parallel_dispatch.ParallelDispatcher,
) -> list[tuple[child_records.StartedChild, state_types.QuestionPrompt]]:
    """Return each open question no notice of this execution has told the model of.

    Args:
        dispatcher: The run's dispatcher.

    Returns:
        The child and the prompt, in dispatch order. A question with an answer on disk is
        closed: nobody is told of it.
    """
    found: list[tuple[child_records.StartedChild, state_types.QuestionPrompt]] = []
    for task in dispatcher.open.values():
        if task.record.source == "panel":
            continue
        for started in task.children:
            directory = child_dir(dispatcher, started.session_id)
            found.extend(
                (started, question)
                for question in unanswered(dispatcher, task, started)
                if (started.session_id, question.id) not in dispatcher.told_questions
                and directory is not None
                and not ipc_questions.question_answers_written(directory, question.id)
            )
    return found


def tell(
    dispatcher: parallel_dispatch.ParallelDispatcher, conversation: loop_conversation.Conversation
) -> bool:
    """Put the notice of each untold question in the conversation, once per question.

    A resumed run's dispatcher remembers no notice: one the conversation holds is not
    repeated, and one it lacks is told.

    Args:
        dispatcher: The run's dispatcher.
        conversation: The run's conversation.

    Returns:
        Whether the conversation gained a notice.
    """
    told = False
    for started, question in untold(dispatcher):
        child = started.session_id
        dispatcher.told_questions.add((child, question.id))
        opening = notices.Topic.PARALLEL.opener + parallel_merge.question_opening(
            child, question.id
        )
        if any(opening in held for held in _notices(conversation)):
            continue
        if started.question_asked is not None:
            # The journal says the child asked before the model is told, and so before it answers.
            started.question_asked(question.id)
        conversation.notice(
            parallel_merge.delivery(parallel_merge.question_notice(child, question))
        )
        told = True
    return told


def answer(
    dispatcher: parallel_dispatch.ParallelDispatcher,
    task: admission.OpenDispatch,
    started: child_records.StartedChild,
    question_id: str,
    answers: tuple[str, ...],
) -> bool:
    """Write the model's answers to a pending question of a running child.

    A pending question is one the child's model asked with `ask_user`, with no answer in the
    child's journal and none of this run's on disk. Only its own answer file is written.

    Args:
        dispatcher: The run's dispatcher.
        task: The child's dispatch.
        started: The child.
        question_id: The id of the pending set of questions.
        answers: One answer per question of the set, in order.

    Returns:
        False when the operator's answer was on disk first or won the link; it stands.

    Raises:
        ToolError: The child has no such pending question, or the answers miscount it.
    """
    child = started.session_id
    directory = child_dir(dispatcher, child)
    pending = [
        asked
        for asked in unanswered(dispatcher, task, started)
        if directory is not None and not _answered_by_this_run(directory, asked.id)
    ]
    prompt = next((asked for asked in pending if asked.id == question_id), None)
    if prompt is None or directory is None:
        others = ", ".join(asked.id for asked in pending)
        named = f" '{question_id}'; pending: {others}" if pending else ""
        raise tool_errors.ToolError(f"child {child} has no pending question{named}.")
    if len(answers) != len(prompt.questions):
        raise tool_errors.ToolError(
            f"{question_id} has {grammar.plural(len(prompt.questions), 'question')};"
            f" {grammar.plural(len(answers), 'answer')} given."
        )
    return ipc_questions.write_parent_answers(directory, question_id, answers)


def _answered_by_this_run(directory: pathlib.Path, question_id: str) -> bool:
    """Return whether the run's own answer to the question waits on disk for the child."""
    try:
        reply = ipc_questions.peek_question_reply(directory, question_id)
    except ValueError:
        return True  # An id that names no file is nobody's to answer.
    return reply is not None and reply.answered_by == ipc_questions.PARENT


def _notices(conversation: loop_conversation.Conversation) -> list[str]:
    """Return the text of every notice the conversation holds."""
    return [
        item.text
        for message in conversation.messages
        if isinstance(message, loop_conversation.UserMessage)
        for item in message.items
        if isinstance(item, loop_conversation.Notice)
    ]
