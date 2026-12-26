# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Build the `SessionFrontend` an ACP client provides.

Every prompt the lifecycle raises becomes a `session/request_permission`; what a
terminal would draw becomes nothing, since the editor renders `session/update`.
A client that declared it cannot be asked gets the cautious default instead.
"""

from __future__ import annotations

import contextlib
import functools
import os
import pathlib
import time
from collections.abc import Callable, Sequence
from typing import Protocol

from agent6 import budget, kinds
from agent6.app import frontend
from agent6.config import model as config_model
from agent6.sessions import event_log, ipc_approvals, ipc_questions, process
from agent6.tools import operator_prompts, target_policy
from agent6.ui import keymap, steer
from agent6.ui.acp import child_stream

# Silence past the wait is the cautious answer: an approval denies, a question has none.
PERMISSION_TIMEOUT_S = 300.0


class Asker(Protocol):
    """Ask the editor one prompt.

    Args:
        prompt: The text.
        options: The choices, in order.
        standing: Whether "always" may be offered; None for a question, whose
            options the model wrote and which is never a permission.
        call_id: The dispatcher's stamp on the gated tool call, or None for a
            prompt that gates no call.
        until: Polled while the answer is pending; True ends the wait with None,
            the prompt having been answered by another route.

    Returns:
        The chosen option, or None for no answer.

    Raises:
        TimeoutError: No answer came within `PERMISSION_TIMEOUT_S` of sending the request.
    """

    def __call__(  # noqa: D102  # the protocol's docstring documents the call
        self,
        prompt: str,
        options: tuple[str, ...],
        standing: bool | None,
        call_id: int | None,
        until: Callable[[], bool] | None = None,
        /,
    ) -> str | None: ...


def _said_yes(answer: Callable[[str], str | None], prompt: str) -> bool:
    """Return whether the editor answered yes; silence past the wait is a no."""
    try:
        return answer(prompt) == "yes"
    except TimeoutError:
        return False


def _options(answers: tuple[str, ...], scope: str | None) -> tuple[dict[str, str], bool]:
    """Return the editor's options for a prompt, and whether any answer stands for the session.

    The labels are the ones every front-end shares. A prompt with no standing answer offers
    one call or a deny, so an "always allow" cannot cover it.

    Args:
        answers: The answers the prompt offers.
        scope: What a standing answer grants.

    Returns:
        Each option's label mapped to its answer, and whether one stands.
    """
    choices = keymap.offered(answers, host=ipc_approvals.is_host_scope(scope))
    if not any(entry.standing for entry in choices):
        return {"allow once": "yes", "deny": "no"}, False
    return {entry.label: entry.answer for entry in choices}, True


def _ask_each(
    ask: Asker, request: operator_prompts.QuestionRequest, session_dir: pathlib.Path
) -> operator_prompts.QuestionAnswer:
    """Put a set of option questions to the editor, one at a time, under one deadline.

    A stop or the time limit ends the set: no later question is put to the editor. A set the
    operator had begun, with a choice or a dismissal, then keeps its answers; one that ended
    before any answer is unanswered. A dismissed question goes on to the next one.

    Args:
        ask: The editor's prompt.
        request: The question set, each question with options.
        session_dir: The session directory, where another front-end files its answers.

    Returns:
        Another front-end's answers when it filed some; else the editor's, a dismissed or
        unasked question as ""; else the unanswered outcome, whose note the model reads.
    """
    empty = tuple("" for _ in request.questions)
    # One deadline for the request, or N questions wait N times the bound.
    deadline = time.monotonic() + PERMISSION_TIMEOUT_S
    answers: list[str] = []
    for question in request.questions:
        timed_out = False
        try:
            answer = ask(
                question.question,
                question.options,
                None,
                request.call_id,
                lambda: (
                    request.interrupted()
                    or ipc_questions.question_answers_written(session_dir, request.id)
                    or time.monotonic() >= deadline
                ),
            )
        except TimeoutError:
            answer, timed_out = None, True
        if answer is None:
            filed = ipc_questions.read_question_answers(session_dir, request.id, timeout_s=0.0)
            if filed is not None:
                return operator_prompts.QuestionAnswer(filed, "frontend")
            stopped = request.interrupted()
            if stopped or timed_out or time.monotonic() >= deadline:
                if answers:
                    break
                if stopped:
                    return operator_prompts.QuestionAnswer(
                        empty,
                        "acp",
                        status="unanswered",
                        note="the wait for the editor was stopped: no answer",
                    )
                return operator_prompts.QuestionAnswer(
                    empty,
                    "timeout",
                    status="unanswered",
                    note=f"the editor gave no answer within {PERMISSION_TIMEOUT_S:g} s:"
                    " not queued, no answer",
                )
        answers.append(answer or "")
    return operator_prompts.QuestionAnswer(tuple(answers), "acp")


def acp_frontend(  # noqa: C901  # one callable per ACP capability, built in one place
    *,
    ask: Asker,
    say: Callable[[str], None],
    capabilities: frontend.FrontendCapabilities,
    agent6_exe: Callable[[], str],
    spawn_detached_resume: Callable[[pathlib.Path, str, Sequence[str]], str],
) -> frontend.SessionFrontend:
    """Wire the lifecycle to one ACP client.

    Args:
        ask: Asks the editor one prompt.
        say: Sends labelled child activity to the editor.
        capabilities: What the client said it can do.
        agent6_exe: The agent6 executable a spawn uses.
        spawn_detached_resume: Spawns a detached resume.

    Returns:
        The front-end the lifecycle drives.
    """

    def _answer(
        prompt: str,
        /,
        *,
        answers: tuple[str, ...] = ipc_approvals.ONE_CALL_ANSWERS,
        scope: str | None = None,
        call_id: int | None = None,
        until: Callable[[], bool] | None = None,
    ) -> str | None:
        """Return the editor's answer as the bridge spells it; None when another route answered.

        Args:
            prompt: The question the editor shows.
            answers: The answers the prompt offers.
            scope: What a standing answer grants.
            call_id: The dispatcher's stamp on the gated tool call, if any.
            until: True once another route answered, ending the wait with None.

        Returns:
            The answer; `no` when the client cannot be asked.

        Raises:
            TimeoutError: The editor gave no answer within the wait.
        """
        if not capabilities.can_ask:
            return "no"
        offered, standing = _options(answers, scope)
        chosen = ask(prompt, tuple(offered), standing, call_id, until)
        return None if chosen is None else offered.get(chosen, "no")

    def _build_approver(session_dir: pathlib.Path) -> operator_prompts.Approver:
        def approve(
            request: operator_prompts.ApprovalRequest, /
        ) -> operator_prompts.ApprovalAnswer:
            if not capabilities.can_ask:
                return operator_prompts.ApprovalAnswer("no", "headless")
            timed_out = False
            try:
                answer = _answer(
                    request.prompt,
                    answers=request.answers,
                    scope=request.scope,
                    call_id=request.call_id,
                    until=lambda: (
                        request.interrupted()
                        or ipc_approvals.answer_written(session_dir, request.id)
                    ),
                )
            except TimeoutError:
                answer, timed_out = None, True
            if answer is not None:
                return operator_prompts.ApprovalAnswer(answer, "acp")
            filed = ipc_approvals.read_answer(session_dir, request.id, timeout_s=0.0)
            if filed is not None:
                return operator_prompts.ApprovalAnswer(filed, "frontend")
            if timed_out:
                return operator_prompts.ApprovalAnswer("no", "timeout")
            return operator_prompts.ApprovalAnswer("", "acp")

        return approve

    def _build_questioner(session_dir: pathlib.Path) -> operator_prompts.Questioner:
        def ask_questions(
            request: operator_prompts.QuestionRequest, /
        ) -> operator_prompts.QuestionAnswer:
            empty = tuple("" for _ in request.questions)
            if not capabilities.can_ask:
                return operator_prompts.QuestionAnswer(
                    empty,
                    "headless",
                    status="unanswered",
                    note="the editor cannot take questions: not queued, no answer",
                )
            if not all(question.options for question in request.questions):
                filed = ipc_questions.read_question_answers(session_dir, request.id, timeout_s=0.0)
                if filed is not None:
                    return operator_prompts.QuestionAnswer(filed, "frontend")
                # ACP v1 renders option buttons only, so a free-form question reached nobody.
                return operator_prompts.QuestionAnswer(
                    empty,
                    "headless",
                    status="unanswered",
                    note="the editor answers only with an option, and a question offers none:"
                    " not queued, no answer",
                )
            return _ask_each(ask, request, session_dir)

        return ask_questions

    def _confirm_unconfined(isolation: kinds.IsolationLevel, cfg: config_model.Config) -> bool:
        """Ask only when the run is unconfined, so the approval never becomes reflexive.

        Args:
            isolation: The resolved isolation level, "none" for an unconfined run.
            cfg: The run's config, whose `[sandbox].run_commands` is "allow" for an unconfined
                run that asks here; `auto` asks before each command there.

        Returns:
            Whether the run may go ahead.
        """
        if isolation != "none" or target_policy.resolve_run_commands(cfg, isolation) != "allow":
            return True
        # No scope: docs/security.md makes this a one-time gate, never an "always".
        return _said_yes(
            _answer, "Run commands UNSANDBOXED on this host, with no per-command prompt?"
        )

    def _steer(
        _events: event_log.EventSink,
        session_dir: pathlib.Path,
        _facts: Callable[[], frontend.SessionFacts],
    ) -> frontend.SteerHooks:
        # A later prompt resumes the run with its text seeded through the steer files.
        return steer.file_bridge_steer(session_dir)

    def _no_repl(
        _session_dir: pathlib.Path, _budget: budget.BudgetTracker, _task: str, _mcp: object
    ) -> Callable[[int, str], kinds.AutoCommitDirective]:
        # ACP has its own prompt loop; a REPL inside it would be a second reader of stdin.
        return lambda _turn, _summary: "continue"

    claimed: list[pathlib.Path] = []

    def _attach(events: event_log.EventSink, _mode: str) -> None:
        # The editor answers the run's prompts: while the run executes it is the attached front-end.
        session_dir = events.path.parent
        process.register_frontend(session_dir, os.getpid())
        claimed.append(session_dir)

    def _close() -> None:
        for session_dir in claimed:
            process.unregister_frontend(session_dir, os.getpid())
        claimed.clear()

    return frontend.SessionFrontend(
        capabilities=capabilities,
        should_spawn_tui=lambda _tui, _interactive, _mode: False,
        # The editor is the live view.
        console_stream=lambda _tui_enabled: True,
        attach_console_view=_attach,
        close_console_view=_close,
        loop_logger=lambda _mode: lambda _line: None,
        tui_session=lambda _session_dir, _enabled: contextlib.nullcontext(),
        build_approver=_build_approver,
        build_questioner=_build_questioner,
        make_steer_state=_steer,
        confirm_unconfined_autorun=_confirm_unconfined,
        confirm_run_on_run_branch=lambda branch: _said_yes(
            _answer, f"Continue this run on {branch!r}, which is already a run branch?"
        ),
        prompt_detach_away_mode=lambda _session_dir, _scopes: None,
        build_repl_hook=_no_repl,
        save_ask_transcript=lambda _layout, _question, _answer: None,
        build_parent_spawner=functools.partial(child_stream.parent_spawner, say=say),
        agent6_exe=agent6_exe,
        spawn_detached_resume=spawn_detached_resume,
    )
