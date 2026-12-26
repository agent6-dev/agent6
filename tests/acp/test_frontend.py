# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The SessionFrontend an ACP client provides.

The rule every case here pins: a client that cannot be asked is never asked,
and the answer is the CAUTIOUS one. A session that cannot ask is a session that
does less, never one that does something unwatched.
"""

from __future__ import annotations

import os
import pathlib
import time
from collections.abc import Callable

import pytest

from agent6 import kinds
from agent6.app import frontend
from agent6.app.parallel import relay
from agent6.config import model as config_model
from agent6.sandbox import jail_session
from agent6.sessions import (
    event_log,
    ipc,
    ipc_approvals,
    ipc_questions,
    ipc_steer,
    journal_tools,
    process,
)
from agent6.tools import dispatch, fetch, operator_prompts, schema, tool_errors
from agent6.ui.acp import frontend as acp_frontend

# The answers a scoped approval offers, the ones every front-end shares.
_FOUR = ("allow", "allow all", "deny", "deny all")


def _frontend(*, can_ask: bool = True, reply: str | None = "allow"):
    asked: list[tuple[str, tuple[str, ...], bool | None]] = []

    def _ask(
        prompt: str,
        options: tuple[str, ...],
        standing: bool | None,
        _call_id: int | None,
        until: Callable[[], bool] | None = None,
    ) -> str | None:
        asked.append((prompt, options, standing))
        return reply

    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=_ask,
        capabilities=frontend.FrontendCapabilities(can_ask=can_ask),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _rid, _flags: "",
    )
    return front, asked


def _prompts(
    front: frontend.SessionFrontend, session_dir: pathlib.Path, log: str = "logs.jsonl"
) -> operator_prompts.OperatorPrompts:
    """The gate over this front-end's approver and questioner, journaling into the session dir."""
    return operator_prompts.OperatorPrompts(
        approver=front.build_approver(session_dir),
        questioner=front.build_questioner(session_dir),
        journal=event_log.EventSink(session_dir / log).emit,
        session_dir=session_dir,
    )


def test_an_approval_becomes_a_request_to_the_editor(tmp_path: pathlib.Path) -> None:
    front, asked = _frontend()
    approve = _prompts(front, tmp_path).approve
    assert approve("Allow run_command: ls", scope="command").approved is True
    assert asked == [("Allow run_command: ls", _FOUR, True)]
    assert _journal(tmp_path / "logs.jsonl")[-1]["source"] == "acp"


def test_allow_from_the_editor_grants_one_call(tmp_path: pathlib.Path) -> None:
    """The editor's "allow" covers the call it gates, and the next call asks again."""
    front, asked = _frontend(reply="allow")
    approve = _prompts(front, tmp_path).approve
    assert approve("Allow run_command: ls", scope="command").approved is True
    assert not ipc_approvals.session_allow_set(tmp_path, "command")
    assert approve("Allow run_command: ls", scope="command").approved is True
    assert len(asked) == 2


def test_allow_all_from_the_editor_grants_the_scope_for_the_session(
    tmp_path: pathlib.Path,
) -> None:
    """The editor's "allow all" grants the scope, so its later prompts are not asked.

    The one allow button was advertised as `allow_always` and granted one call, so an editor
    that remembered the choice and the run that asked again disagreed.
    """
    front, asked = _frontend(reply="allow all")
    approve = _prompts(front, tmp_path).approve
    assert approve("Allow run_command: ls", scope="command").approved is True
    assert ipc_approvals.session_allow_set(tmp_path, "command")
    assert approve("Allow run_command: make", scope="command").approved is True
    assert len(asked) == 1
    assert _journal(tmp_path / "logs.jsonl")[-1]["source"] == "session"
    # One scope's grant is never consent for another.
    assert not ipc_approvals.session_allow_set(tmp_path, "mcp.files")


def _ask_commands(
    tmp_path: pathlib.Path,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
    monkeypatch: pytest.MonkeyPatch,
    reply: str,
) -> tuple[dispatch.ToolDispatcher, list[tuple[str, tuple[str, ...], bool | None]]]:
    """A dispatcher under `run_commands = "ask"` whose prompts the editor answers with `reply`."""

    def _ran(
        _self: jail_session.JailSession, argv: tuple[str, ...], **_kw: object
    ) -> kinds.CommandResult:
        return kinds.CommandResult(argv=argv, returncode=0, stdout="", stderr="", duration_s=0.01)

    monkeypatch.setattr(jail_session.JailSession, "run", _ran)
    front, asked = _frontend(reply=reply)
    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "ask"}})
    prompts = _prompts(front, tmp_path)
    d = build_dispatcher(root=tmp_path, config=cfg, session_dir=tmp_path, prompts=prompts)
    return d, asked


def _answers(path: pathlib.Path) -> list[tuple[object, object, object]]:
    return [
        (row["approved"], row.get("standing", False), row["source"])
        for row in _journal(path)
        if row["type"] == "approval.answer"
    ]


def test_allow_all_journals_the_choice_and_each_later_command(
    tmp_path: pathlib.Path,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The editor's "allow all" read as a single allow, and the commands it covered left no row.

    The grant switched the command policy, so later commands skipped the gate.
    """
    d, asked = _ask_commands(tmp_path, build_dispatcher, monkeypatch, "allow all")
    d.dispatch("run_command", {"argv": ["ls"]})
    d.dispatch("run_command", {"argv": ["make"]})
    assert len(asked) == 1
    assert _answers(tmp_path / "logs.jsonl") == [(True, True, "acp"), (True, False, "session")]


def test_a_single_allow_journals_no_standing_choice(
    tmp_path: pathlib.Path,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d, asked = _ask_commands(tmp_path, build_dispatcher, monkeypatch, "allow")
    d.dispatch("run_command", {"argv": ["ls"]})
    d.dispatch("run_command", {"argv": ["make"]})
    assert len(asked) == 2
    assert _answers(tmp_path / "logs.jsonl") == [(True, False, "acp"), (True, False, "acp")]


def test_deny_all_journals_the_choice_and_withdraws_later_commands(
    tmp_path: pathlib.Path,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The editor's "deny all" read as a single deny."""
    d, asked = _ask_commands(tmp_path, build_dispatcher, monkeypatch, "deny all")
    with pytest.raises(tool_errors.ToolDeniedError):
        d.dispatch("run_command", {"argv": ["ls"]})
    assert "run_command" not in d.available_tool_names()
    with pytest.raises(tool_errors.ToolError):
        d.dispatch("run_command", {"argv": ["make"]})
    assert len(asked) == 1
    assert _answers(tmp_path / "logs.jsonl") == [(False, True, "acp")]


def test_deny_all_from_the_editor_withdraws_the_scope(tmp_path: pathlib.Path) -> None:
    """The editor's "deny all" denies the call and records the session deny for its scope."""
    front, _asked = _frontend(reply="deny all")
    approve = _prompts(front, tmp_path).approve
    assert approve("Allow run_command: ls", scope="command").approved is False
    assert ipc_approvals.session_deny_set(tmp_path, "command")
    assert not ipc_approvals.session_allow_set(tmp_path, "command")


def test_a_client_that_cannot_be_asked_gets_a_no(tmp_path: pathlib.Path) -> None:
    """Not a hang, and not an invented yes."""
    front, asked = _frontend(can_ask=False)
    approve = _prompts(front, tmp_path).approve
    assert approve("Allow run_command: rm -rf /").approved is False
    assert asked == [], "it must not even try"
    # The journal says nobody was asked, the CLI's word for a deny with no front-end to prompt.
    assert _journal(tmp_path / "logs.jsonl")[-1]["source"] == "headless"


def test_declining_is_a_no(tmp_path: pathlib.Path) -> None:
    front, _asked = _frontend(reply="deny")
    approve = _prompts(front, tmp_path).approve
    assert approve("Allow run_command: ls").approved is False


def test_a_question_carries_its_options_and_an_unanswered_one_is_empty(
    tmp_path: pathlib.Path,
) -> None:
    """The loop reads an empty answer as "the operator said nothing", which differs from a value."""
    front, asked = _frontend(reply="dark")
    ask_user = _prompts(front, tmp_path).ask
    assert ask_user(
        (schema.UserQuestion(question="Theme?", options=("dark", "light")),)
    ).answers == ("dark",)
    assert asked[0] == ("Theme?", ("dark", "light"), None)
    assert _journal(tmp_path / "logs.jsonl")[-1]["source"] == "acp"

    mute, _ = _frontend(can_ask=False)
    silent = _prompts(mute, tmp_path, "silent.jsonl").ask
    assert silent((schema.UserQuestion(question="Theme?"),)).answers == ("",)
    assert _journal(tmp_path / "silent.jsonl")[-1]["source"] == "headless"


def test_a_free_form_question_says_that_no_editor_could_answer_it(tmp_path: pathlib.Path) -> None:
    """ACP v1 has no free-form answer control, so a blank is not an answer.

    Silently returning an ordinary blank told the model an operator chose to say nothing.
    """
    front, asked = _frontend()
    answer = _prompts(front, tmp_path).ask((schema.UserQuestion(question="Which port?"),))
    assert asked == []
    assert answer.answers == ("",)
    assert answer.status == "unanswered" and "option" in answer.note
    # The status is per request: a blank beside an answered button would read as deliberate.
    mixed = (
        schema.UserQuestion(question="Proxy?", options=("yes", "no")),
        schema.UserQuestion(question="Port?"),
    )
    answer = _prompts(front, tmp_path).ask(mixed)
    assert asked == []
    assert answer.answers == ("", "")
    assert answer.status == "unanswered" and "option" in answer.note


def test_the_unsandboxed_prompt_fires_only_when_it_is_true() -> None:
    """The lifecycle calls this on EVERY run; the "is this dangerous" test lives in the answer.

    Asking regardless told the editor a confined run was unsandboxed, a false statement about the
    run, on the one approval that must never become reflexive.
    """
    from agent6.config import model as config_model

    front, asked = _frontend(reply="allow once")  # the option this gate offers
    assert front.confirm_unconfined_autorun("full", config_model.Config()) is True
    assert asked == [], "a confined run is not dangerous and must not prompt"

    dangerous = config_model.Config.model_validate(
        {"sandbox": {"isolation": "none", "run_commands": "allow"}}
    )
    assert front.confirm_unconfined_autorun("none", dangerous) is True
    assert len(asked) == 1 and "UNSANDBOXED" in asked[0][0]


def test_an_unsandboxed_autorun_still_needs_a_human() -> None:
    from agent6.config import model as config_model

    dangerous = config_model.Config.model_validate(
        {"sandbox": {"isolation": "none", "run_commands": "allow"}}
    )
    mute, _ = _frontend(can_ask=False)
    assert mute.confirm_unconfined_autorun("none", dangerous) is False
    denied, _ = _frontend(reply="deny")
    assert denied.confirm_unconfined_autorun("none", dangerous) is False


def test_an_approval_that_must_not_be_remembered_says_so(tmp_path: pathlib.Path) -> None:
    """A prompt with no scope offers one call, and a host's ask names the host on its options.

    An editor that offers "always allow" needs something to key that decision on.
    """
    front, asked = _frontend(reply="allow once")
    approve = _prompts(front, tmp_path).approve
    assert approve("Allow fetch: [2606:4700::1111] /x").approved is True
    assert asked[-1][1:] == (("allow once", "deny"), False)

    approve("Allow run_command: ls", scope="command")
    assert asked[-1][1:] == (_FOUR, True)
    approve("Allow fetch: docs.example /x", scope="host.docs.example")
    assert asked[-1][1:] == (("allow", "allow host", "deny", "deny host"), True)
    approve("Allow fetch: docs.example /x", scope="host.docs.example", answers=fetch.ANSWERS)
    host = ("allow", "allow host", "deny", "deny host", "deny unlisted")
    assert asked[-1][1:] == (host, True)


def test_the_editor_is_the_live_view_and_nothing_is_drawn() -> None:
    """The editor is the live view: deltas are emitted and no headless end block is printed.

    The lifecycle prints its headline and summary only when no live view rendered the run, and
    the reporter repeats every line to the editor, which already has the fold's done item.
    """
    front, _asked = _frontend()
    assert front.console_stream(False) is True
    assert front.should_spawn_tui(True, True, "run") is False


def test_the_steer_seam_is_inert(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ACP steers by prompting into a live session; a pause menu has no terminal to draw on."""
    monkeypatch.setattr(ipc, "FRONTEND_DEAD_GRACE_S", 0.0)
    front, _asked = _frontend()
    steer = front.make_steer_state(None, tmp_path, lambda: None)  # pyrefly: ignore[bad-argument-type]
    assert steer.requested() is False
    assert steer.prompt() is None
    steer.clear()
    steer.restore()
    steer.reset_stage()


def test_a_child_cannot_dispatch_work_through_acp(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parent spawner does not grant work dispatch in a child."""
    monkeypatch.setenv("AGENT6_CHILD", "1")
    from agent6.config import model as config_model

    front, _asked = _frontend()
    spawner = front.build_parent_spawner(
        config_model.Config(),
        frozenset(),
        pathlib.Path("/x"),
        pathlib.Path("/y"),
        "run",
        "r",
        "e",
        None,
        False,
        event_log.EventSink(tmp_path / "logs.jsonl"),
        relay.ChildWatch(operator_prompts.OperatorPrompts(), tmp_path),
    )
    assert spawner is None


def test_steer_hooks_consume_a_seeded_resume_steer(tmp_path: pathlib.Path) -> None:
    """A later ACP prompt reaches the resumed run through the steer files.

    The frontend's hooks are the file bridge that reads them; inert hooks dropped the seeded
    instruction, so the resumed model re-finished the old task.
    """
    front, _ = _frontend()
    hooks = front.make_steer_state(
        None,  # pyrefly: ignore[bad-argument-type]
        tmp_path,
        lambda: None,  # pyrefly: ignore[bad-argument-type]
    )
    assert hooks.requested() is False
    ipc_steer.request_steer(tmp_path)
    ipc_steer.write_steer_answer(tmp_path, "append the line 'second turn'")
    assert hooks.requested() is True
    assert hooks.prompt() == "append the line 'second turn'"
    hooks.clear()
    assert hooks.requested() is False


def _journal(path: pathlib.Path) -> list[dict[str, object]]:
    import json

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_a_request_names_the_call_the_prompt_carries(tmp_path: pathlib.Path) -> None:
    """The editor is asked under the id the gate stamped on the prompt.

    With two calls in flight the gated one is not the newest, so an id re-derived from the
    front-end's own event stream names the wrong call.
    """
    calls: list[int | None] = []

    def _ask(
        prompt: str,
        options: tuple[str, ...],
        standing: bool | None,
        call_id: int | None,
        until: Callable[[], bool] | None = None,
    ) -> str | None:
        calls.append(call_id)
        return options[0]

    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=_ask,
        capabilities=frontend.FrontendCapabilities(can_ask=True),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _rid, _flags: "",
    )
    prompts = _prompts(front, tmp_path)
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    events.emit(
        journal_tools.ToolCall(name="run_command", args_preview={"argv": ["ls"]}, call_id=1)
    )
    events.emit(journal_tools.ToolCall(name="read_file", args_preview={"path": "x"}, call_id=2))
    assert prompts.approve("Allow run_command: ls", scope="command", call_id=1).approved is True
    assert prompts.ask(
        (schema.UserQuestion(question="Theme?", options=("dark", "light")),), call_id=1
    )
    prompts.approve("Run commands UNSANDBOXED on this host?")  # gates no call
    assert calls == [1, 1, None]


def test_a_multi_question_ask_shares_one_deadline(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One deadline covers a whole ask_user request, not one per question.

    Each question got the whole permission timeout, so a three-question request held a run
    three times the documented bound when the editor never answered.
    """
    from agent6.ui.acp import frontend as frontend_mod

    monkeypatch.setattr(frontend_mod, "PERMISSION_TIMEOUT_S", 0.0)
    held: list[bool] = []

    def _ask(
        _prompt: str,
        _options: tuple[str, ...],
        _standing: bool | None,
        _call_id: int | None,
        until: Callable[[], bool] | None = None,
    ) -> str | None:
        assert until is not None
        held.append(until())  # the request's deadline has passed: holds at once
        return None

    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=_ask,
        capabilities=frontend.FrontendCapabilities(can_ask=True),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _rid, _flags: "",
    )
    answer = front.build_questioner(tmp_path)(
        operator_prompts.QuestionRequest(
            id="question-1",
            questions=(
                schema.UserQuestion(question="a?", options=("yes", "no")),
                schema.UserQuestion(question="b?", options=("yes", "no")),
            ),
            call_id=1,
        )
    )
    # The time limit ends the set: the second question is not put to the editor.
    assert held == [True]
    assert (answer.answers, answer.source, answer.status) == (("", ""), "timeout", "unanswered")
    assert answer.note == "the editor gave no answer within 0 s: not queued, no answer"


_THEME: dict[str, object] = {"question": "Theme?", "options": ["dark", "light"]}
_FONT: dict[str, object] = {"question": "Font?", "options": ["mono", "serif"]}


def _questions(
    tmp_path: pathlib.Path, *steps: object, asked: tuple[dict[str, object], ...] = (_THEME,)
) -> tuple[dict[str, object], dict[str, object], int]:
    """Put questions to an editor through the real gate, as the `ask_user` tool does.

    Each step is what the editor does with one question: a string chooses that option, None
    dismisses the question, an exception class is raised, and a callable runs and then
    dismisses.

    Returns:
        The tool result the model reads, the journal's `question.answer` row, and how many
        questions reached the editor.
    """
    script = list(steps)
    reached = 0

    def _ask(
        _prompt: str,
        _options: tuple[str, ...],
        _standing: bool | None,
        _call_id: int | None,
        until: Callable[[], bool] | None = None,
    ) -> str | None:
        nonlocal reached
        reached += 1
        step = script.pop(0)
        if isinstance(step, type) and issubclass(step, Exception):
            raise step
        if callable(step):
            step()
            assert until is not None and until()
            return None
        assert step is None or isinstance(step, str)
        return step

    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=_ask,
        capabilities=frontend.FrontendCapabilities(can_ask=True),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _rid, _flags: "",
    )
    process.write_worker_pid(tmp_path, os.getpid(), execution="e1")
    dispatcher = dispatch.ToolDispatcher(
        root=tmp_path,
        config=config_model.Config(),
        session_dir=tmp_path,
        prompts=_prompts(front, tmp_path),
        execution_id="e1",
    )
    result = dispatcher.dispatch("ask_user", {"questions": list(asked)}).to_wire()
    (row,) = [r for r in _journal(tmp_path / "logs.jsonl") if r["type"] == "question.answer"]
    return result, row, reached


def test_a_dismissed_question_is_an_answer_with_a_blank(tmp_path: pathlib.Path) -> None:
    """The operator saw the question and chose nothing: `answered`, as a skip elsewhere is."""
    result, row, _ = _questions(tmp_path, None)
    assert result == {"id": "question-1", "status": "answered", "answers": [""]}
    assert (row["source"], row["unseen"], row["answers"]) == ("acp", False, [""])


def test_a_question_a_stop_ended_is_unanswered(tmp_path: pathlib.Path) -> None:
    """A stop read `answered` with a blank, as if the operator had chosen to say nothing."""

    def stop() -> None:
        assert ipc.request_stop(tmp_path, "e1", now=True)

    result, row, _ = _questions(tmp_path, stop)
    assert result == {
        "id": "question-1",
        "status": "unanswered",
        "answers": [""],
        "note": "the wait for the editor was stopped: no answer",
    }
    assert (row["source"], row["unseen"], row["answers"]) == ("acp", True, [""])


@pytest.mark.parametrize("limit", ["the editor's own", "the shared deadline"])
def test_a_question_the_time_limit_ended_is_unanswered(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    """A timeout read `answered` with a blank and `source: acp`; an approval's reads `timeout`."""
    seconds = "300"
    step: object = TimeoutError
    if limit == "the shared deadline":
        monkeypatch.setattr(acp_frontend, "PERMISSION_TIMEOUT_S", 0.0)
        seconds, step = "0", lambda: None
    result, row, _ = _questions(tmp_path, step)
    assert result == {
        "id": "question-1",
        "status": "unanswered",
        "answers": [""],
        "note": f"the editor gave no answer within {seconds} s: not queued, no answer",
    }
    assert (row["source"], row["unseen"], row["answers"]) == ("timeout", True, [""])


@pytest.mark.parametrize("first", ["dark", None], ids=["a choice", "a dismissal"])
@pytest.mark.parametrize("ended_by", ["time limit", "stop"])
def test_a_set_the_operator_had_begun_keeps_its_answers(
    tmp_path: pathlib.Path, first: str | None, ended_by: str
) -> None:
    """A stop or the time limit after a first answer leaves the row an answered set had."""

    def stop() -> None:
        assert ipc.request_stop(tmp_path, "e1", now=True)

    second: object = TimeoutError if ended_by == "time limit" else stop
    result, row, reached = _questions(tmp_path, first, second, asked=(_THEME, _FONT, _THEME))
    answers = [first or "", "", ""]
    assert result == {"id": "question-1", "status": "answered", "answers": answers}
    assert (row["source"], row["unseen"], row["answers"]) == ("acp", False, answers)
    # The stop or the time limit ended the set: the third question reached nobody.
    assert reached == 2


def test_a_dismissal_and_then_a_choice_are_both_answers(tmp_path: pathlib.Path) -> None:
    result, row, reached = _questions(tmp_path, None, "serif", asked=(_THEME, _FONT))
    assert result == {"id": "question-1", "status": "answered", "answers": ["", "serif"]}
    assert (row["source"], row["unseen"], reached) == ("acp", False, 2)


@pytest.mark.parametrize("ended_by", ["time limit", "stop"])
def test_a_stop_or_the_time_limit_ends_the_set_at_its_first_question(
    tmp_path: pathlib.Path, ended_by: str
) -> None:
    """No later question is put to the editor, and every answer is a blank."""

    def stop() -> None:
        assert ipc.request_stop(tmp_path, "e1", now=True)

    step: object = TimeoutError if ended_by == "time limit" else stop
    result, row, reached = _questions(tmp_path, step, asked=(_THEME, _FONT))
    assert (result["status"], result["answers"], reached) == ("unanswered", ["", ""], 1)
    assert (row["source"], row["unseen"]) == (
        ("timeout", True) if ended_by == "time limit" else ("acp", True)
    )


def test_an_answer_from_another_front_end_wins_at_the_moment_of_a_stop(
    tmp_path: pathlib.Path,
) -> None:
    """The web's answer and a stop land together: the answer stands, as before."""

    def answer_then_stop() -> None:
        assert ipc_questions.write_question_answers(tmp_path, "question-1", ["light"])
        assert ipc.request_stop(tmp_path, "e1", now=True)

    result, row, _ = _questions(tmp_path, answer_then_stop)
    assert result == {"id": "question-1", "status": "answered", "answers": ["light"]}
    assert (row["source"], row["unseen"]) == ("frontend", False)


def test_the_editor_is_the_attached_front_end_while_the_run_executes(
    tmp_path: pathlib.Path,
) -> None:
    """The run reads the editor as present from the console attach to the close, not before."""
    front, _asked = _frontend()
    session_dir = tmp_path / "run"
    session_dir.mkdir()
    assert not process.frontend_is_live(session_dir)
    front.attach_console_view(event_log.EventSink(session_dir / "logs.jsonl"), "run")
    assert process.frontend_is_live(session_dir)
    assert (session_dir / "frontends" / str(os.getpid())).exists()
    front.close_console_view()
    assert not process.frontend_is_live(session_dir)


def test_an_unanswered_approval_journals_a_timeout(tmp_path: pathlib.Path) -> None:
    """An approval nobody answered within the wait was journaled as the editor's deny."""

    def _silent(
        _prompt: str,
        _options: tuple[str, ...],
        _standing: bool | None,
        _call_id: int | None,
        _until: Callable[[], bool] | None = None,
    ) -> str | None:
        raise TimeoutError  # the server's wait ran out with no answer

    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=_silent,
        capabilities=frontend.FrontendCapabilities(can_ask=True),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _rid, _flags: "",
    )
    assert not _prompts(front, tmp_path).approve("Allow run_command: ls", scope="command").approved
    answer = _journal(tmp_path / "logs.jsonl")[-1]
    assert (answer["approved"], answer["source"]) == (False, "timeout")
    assert not ipc_approvals.session_deny_set(tmp_path, "command")


@pytest.mark.parametrize("stopped", [True, False])
def test_a_fetch_the_editor_left_unanswered_names_the_stop_that_ended_it(
    tmp_path: pathlib.Path, stopped: bool
) -> None:
    """A cancel at an open `fetch` permission told the model to add the host to `sandbox.hosts`.

    An editor that dismisses the prompt and cancels nothing is no stop.
    """

    def _unanswered(
        _prompt: str,
        _options: tuple[str, ...],
        _standing: bool | None,
        _call_id: int | None,
        until: Callable[[], bool] | None = None,
    ) -> str | None:
        if stopped:
            assert ipc.request_stop(tmp_path, "e1", now=True)
        assert until is not None and until() is stopped
        return None

    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=_unanswered,
        capabilities=frontend.FrontendCapabilities(can_ask=True),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _rid, _flags: "",
    )
    process.write_worker_pid(tmp_path, os.getpid(), execution="e1")
    dispatcher = dispatch.ToolDispatcher(
        root=tmp_path,
        config=config_model.Config(),
        isolation="full",
        session_dir=tmp_path,
        prompts=_prompts(front, tmp_path),
        execution_id="e1",
    )
    with pytest.raises(tool_errors.ToolDeniedError) as refused:
        dispatcher.dispatch("fetch", {"url": "https://docs.example/a"})
    assert str(refused.value) == (
        "fetch not run: the run was asked to stop while awaiting approval"
        if stopped
        else "fetch not approved for docs.example (add it to sandbox.hosts to allow it)"
    )
    answer = _journal(tmp_path / "logs.jsonl")[-1]
    assert (answer["approved"], answer["source"]) == (False, "acp")


def test_the_answer_clock_starts_when_the_request_is_sent(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wait for the call's announcement used up the clock, so the editor was never asked."""
    monkeypatch.setattr(acp_frontend, "PERMISSION_TIMEOUT_S", 0.2)

    def _announced_late(
        _prompt: str,
        options: tuple[str, ...],
        _standing: bool | None,
        _call_id: int | None,
        until: Callable[[], bool] | None = None,
    ) -> str | None:
        time.sleep(0.4)  # the call is announced only now
        if until is not None and until():
            return None  # the server sends no request once the wait is over
        return options[0]

    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=_announced_late,
        capabilities=frontend.FrontendCapabilities(can_ask=True),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _rid, _flags: "",
    )
    assert _prompts(front, tmp_path).approve("Allow run_command: ls", scope="command").approved
    answer = _journal(tmp_path / "logs.jsonl")[-1]
    assert answer["source"] == "acp"


def test_an_unanswered_pre_run_confirmation_is_a_no() -> None:
    """A confirmation the editor left past the wait does not start the run."""

    def _silent(
        _prompt: str,
        _options: tuple[str, ...],
        _standing: bool | None,
        _call_id: int | None,
        _until: Callable[[], bool] | None = None,
    ) -> str | None:
        raise TimeoutError

    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=_silent,
        capabilities=frontend.FrontendCapabilities(can_ask=True),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _rid, _flags: "",
    )
    assert not front.confirm_run_on_run_branch("agent6/r-1")
