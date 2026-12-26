# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 answer` answers questions and approvals without a terminal."""

from __future__ import annotations

import json
import os
import pathlib
from collections.abc import Callable

import pytest

from agent6 import paths
from agent6.sessions import ipc, ipc_approvals, ipc_questions, ipc_steer, process
from agent6.sessions import layout as sessions_layout
from agent6.tools import host_gate
from agent6.ui.cli import answer_cmd as cli_answer_cmd
from agent6.viewmodel.session import state as session_state
from tests import launch_env


def _run_with_question(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, questions: list[dict[str, object]]
) -> sessions_layout.SessionLayout:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(repo), session_id="curious-fox-AAAA11"
    )
    layout.ensure()
    events: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "question.prompt", "id": "question-1", "questions": questions},
    ]
    layout.logs_path.write_text(
        "".join(json.dumps(e) + "\n" for e in events),
        encoding="utf-8",
    )
    # this process = a live worker
    process.write_worker_pid(layout.session_dir, os.getpid())
    # A detached run left on "wait" is the reviewer this verb exists for.
    ipc_approvals.set_away_mode(layout.session_dir, "wait")
    return layout


def test_answer_writes_the_file_the_run_is_waiting_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _run_with_question(
        tmp_path,
        monkeypatch,
        questions=[{"question": "Which port?", "options": ["8080", "9090"]}],
    )

    assert cli_answer_cmd._cmd_answer("curious-fox", ("9090",)) == 0

    assert ipc_questions.read_question_answers(layout.session_dir, "question-1", timeout_s=1.0) == (
        "9090",
    )
    assert "answered curious-fox-AAAA11" in capsys.readouterr().out


def test_each_answer_prints_on_its_own_line(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Answers joined by commas made "Installation, Security" read as two answers."""
    _run_with_question(
        tmp_path,
        monkeypatch,
        questions=[{"question": "Which pages?"}, {"question": "Anything else?"}],
    )

    assert cli_answer_cmd._cmd_answer("curious-fox", ("Installation, Security", "No.")) == 0

    assert capsys.readouterr().out.splitlines() == [
        "answered curious-fox-AAAA11 question-1",
        "  1. Installation, Security",
        "  2. No.",
    ]


def test_answer_with_no_text_prints_the_question_and_its_options(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bare call prints the question and its options."""
    _run_with_question(
        tmp_path,
        monkeypatch,
        questions=[{"question": "Which port?", "options": ["8080", "9090"]}],
    )

    assert cli_answer_cmd._cmd_answer("curious-fox", ()) == 0

    out = capsys.readouterr().out
    assert "Which port?" in out
    assert "options: 8080, 9090" in out


def test_terminal_questions_from_the_journal_escape_options_and_drafts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The listing, draft and receipt printed invisible characters raw."""
    option = "p\u200bg"
    layout = _run_with_question(
        tmp_path, monkeypatch, questions=[{"question": "A\u202eB?", "options": [option]}]
    )
    ipc_questions.write_question_draft(layout.session_dir, "question-1", [option])
    assert cli_answer_cmd._cmd_answer("curious-fox", ()) == 0
    assert cli_answer_cmd._cmd_answer("curious-fox", (option,)) == 0
    shown = capsys.readouterr().out
    assert r"A\u202eB?" in shown and shown.count(r"p\u200bg") == 3
    assert "\u202e" not in shown and "\u200b" not in shown
    assert ipc_questions.peek_question_answers(layout.session_dir, "question-1") == (option,)


def test_a_short_answer_list_is_refused_rather_than_misaligned(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A short answer list is refused rather than misaligned.

    Answers align to the prompt's questions by index.
    """
    layout = _run_with_question(
        tmp_path,
        monkeypatch,
        questions=[{"question": "Which port?"}, {"question": "Which host?"}],
    )

    assert cli_answer_cmd._cmd_answer("curious-fox", ("9090",)) == 2

    err = capsys.readouterr().err
    assert "2 questions; 1 answer given" in err
    assert not (layout.session_dir / "questions" / "question-1.answer").exists()


def test_answer_refuses_a_run_that_is_not_waiting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(repo), session_id="curious-fox-AAAA11"
    )
    layout.ensure()
    layout.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    process.write_worker_pid(layout.session_dir, os.getpid())
    ipc_approvals.set_away_mode(layout.session_dir, "wait")

    assert cli_answer_cmd._cmd_answer("curious-fox", ("yes",)) == 2

    assert "no pending question" in capsys.readouterr().err


def test_answer_on_an_ended_run_saves_it_for_the_resume(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An ended run's question stays answerable; the answer waits for the resume that reads it."""
    layout = _run_with_question(tmp_path, monkeypatch, questions=[{"question": "Which port?"}])
    process.write_worker_pid(layout.session_dir, 999_999_999)

    assert cli_answer_cmd._cmd_answer("curious-fox", ("9090",)) == 0

    assert ipc_questions.read_question_answers(layout.session_dir, "question-1", timeout_s=1.0) == (
        "9090",
    )
    out = capsys.readouterr().out
    assert "saved" in out and "agent6 resume curious-fox-AAAA11" in out


def test_a_listing_on_an_ended_run_says_a_resume_delivers_the_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An ended run's question listed as waiting, though nothing waits on it."""
    layout = _run_with_question(tmp_path, monkeypatch, questions=[{"question": "Which port?"}])
    process.write_worker_pid(layout.session_dir, 999_999_999)

    assert cli_answer_cmd._cmd_answer("curious-fox", ()) == 0

    assert capsys.readouterr().out.splitlines()[:2] == [
        "curious-fox-AAAA11 question-1 (ended): 1 question",
        "  the session has ended; a resume reads the answer",
    ]


def test_a_listing_shows_a_sets_draft_under_its_questions(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bare call marks a set with a draft and prints each drafted answer under its question."""
    layout = _run_with_question(
        tmp_path,
        monkeypatch,
        questions=[{"question": "Which port?", "options": ["8080", "9090"]}, {"question": "Why?"}],
    )
    ipc_questions.write_question_draft(layout.session_dir, "question-1", ["9090", ""])

    assert cli_answer_cmd._cmd_answer("curious-fox", ()) == 0

    assert capsys.readouterr().out.splitlines()[:5] == [
        "curious-fox-AAAA11 question-1 (waiting; draft saved): 2 questions",
        "  1. Which port?",
        "     options: 8080, 9090",
        "     draft: 9090",
        "  2. Why?",
    ]


def test_answers_on_the_command_line_are_sent_in_place_of_the_draft(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """TEXT given is a Send: the answer is written and the draft removed."""
    layout = _run_with_question(tmp_path, monkeypatch, questions=[{"question": "Which port?"}])
    ipc_questions.write_question_draft(layout.session_dir, "question-1", ["8080"])

    assert cli_answer_cmd._cmd_answer("curious-fox", ("9090",)) == 0

    assert not (layout.session_dir / "questions" / "question-1.draft").exists()
    assert ipc_questions.read_question_answers(layout.session_dir, "question-1", timeout_s=1.0) == (
        "9090",
    )
    capsys.readouterr()


def test_answer_refuses_a_question_another_surface_answered(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first answer stands: a second, from this verb, is refused and named."""
    layout = _run_with_question(tmp_path, monkeypatch, questions=[{"question": "Which port?"}])
    assert ipc_questions.write_question_answers(layout.session_dir, "question-1", ["8080"])

    assert cli_answer_cmd._cmd_answer("curious-fox", ("9090",)) == 2

    assert "already answered from another surface" in capsys.readouterr().err
    assert ipc_questions.read_question_answers(layout.session_dir, "question-1", timeout_s=1.0) == (
        "8080",
    )


def test_answer_reaches_a_run_waiting_at_its_own_terminal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Answer reaches a run waiting at its own terminal.

    A foreground run's terminal prompt reads the answer file while it waits, so the verb takes a
    run with no away-mode and no front-end too.
    """
    layout = _run_with_question(tmp_path, monkeypatch, questions=[{"question": "Which port?"}])
    (layout.session_dir / "approvals" / "away.mode").unlink()  # no away-mode, no front-end

    assert cli_answer_cmd._cmd_answer("curious-fox", ("9090",)) == 0

    assert ipc_questions.read_question_answers(layout.session_dir, "question-1", timeout_s=1.0) == (
        "9090",
    )
    assert "answered curious-fox-AAAA11" in capsys.readouterr().out


def test_a_bare_call_prints_the_question_even_on_a_terminal_bound_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reading the question needs no delivery channel."""
    layout = _run_with_question(
        tmp_path, monkeypatch, questions=[{"question": "Which port?", "options": ["8080"]}]
    )
    (layout.session_dir / "approvals" / "away.mode").unlink()  # terminal-bound

    assert cli_answer_cmd._cmd_answer("curious-fox", ()) == 0

    assert "Which port?" in capsys.readouterr().out


def test_a_live_run_with_no_question_says_so(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A live run with no question says so.

    The refusal names the state the run is in, not one it is not.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(repo), session_id="curious-fox-AAAA11"
    )
    layout.ensure()
    layout.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
        encoding="utf-8",
    )
    # live, no away-mode, no front-end
    process.write_worker_pid(layout.session_dir, os.getpid())

    assert cli_answer_cmd._cmd_answer("curious-fox", ("yes",)) == 2

    assert "has no pending question" in capsys.readouterr().err


def test_answer_asks_the_affordance_question_the_other_verbs_ask(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command words the run's state through the one liveness predicate the verbs share.

    `answer`, `steer` and the web's approve read the same status word; a run with nothing
    pending is refused for that, whether it runs or not.
    """
    import inspect

    from agent6.ui.cli import answer_cmd

    assert "session_is_live" in inspect.getsource(answer_cmd)
    assert "worker_is_alive" not in inspect.getsource(answer_cmd)

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    d = paths.state_dir(tmp_path) / "sessions" / "runs" / "gone-run-AAAA11"
    d.mkdir(parents=True)
    (d / "logs.jsonl").write_text("", encoding="utf-8")

    assert cli_answer_cmd._cmd_answer("gone-run", ("yes",)) == 2

    assert "gone-run-AAAA11 has no pending question" in capsys.readouterr().err


def _run_with_events(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, events: list[dict[str, object]]
) -> sessions_layout.SessionLayout:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    layout = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(repo), session_id="curious-fox-AAAA11"
    )
    layout.ensure()
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    process.write_worker_pid(layout.session_dir, os.getpid())
    return layout


def test_answer_lists_every_pending_set_and_picks_one_by_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With several sets pending, a bare call lists them and an answer names its set."""
    layout = _run_with_events(
        tmp_path,
        monkeypatch,
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {
                "type": "question.prompt",
                "id": "question-1",
                "questions": [{"question": "Which port?"}],
                "wait": False,
            },
            {
                "type": "question.prompt",
                "id": "question-2",
                "questions": [{"question": "Keep the cache?"}, {"question": "Which DB?"}],
                "wait": False,
            },
        ],
    )
    assert cli_answer_cmd._cmd_answer("curious-fox", ()) == 0
    listed = capsys.readouterr().out
    assert "question-1" in listed and "question-2" in listed and "Which DB?" in listed
    assert "--question question-2 TEXT TEXT" in listed

    assert cli_answer_cmd._cmd_answer("curious-fox", ("yes", "pg")) == 2
    assert "--question" in capsys.readouterr().err

    assert cli_answer_cmd._cmd_answer("curious-fox", ("yes", "pg"), question_id="question-2") == 0
    assert ipc_questions.read_question_answers(layout.session_dir, "question-2", timeout_s=1.0) == (
        "yes",
        "pg",
    )
    assert "question-2" in capsys.readouterr().out
    assert not ipc_questions.question_answers_written(layout.session_dir, "question-1")

    assert cli_answer_cmd._cmd_answer("curious-fox", ("x",), question_id="question-9") == 2
    assert "no pending question 'question-9'" in capsys.readouterr().err


def test_an_answer_to_a_queued_question_names_the_next_turn(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A live run reads a queued question's answer at its next turn, and the command says so."""
    _run_with_events(
        tmp_path,
        monkeypatch,
        [
            {"type": "session.start", "mode": "run", "user_task": "t"},
            {
                "type": "question.prompt",
                "id": "question-1",
                "questions": [{"question": "Which port?"}],
                "wait": False,
            },
        ],
    )
    assert cli_answer_cmd._cmd_answer("curious-fox", ("9090",)) == 0
    assert "next turn" in capsys.readouterr().out


def test_the_printed_answer_form_parses() -> None:
    """`agent6 answer RUN --question ID TEXT...`, the form the listing prints, parses as printed."""
    from agent6.ui.cli import parser as cli_parser

    ns = cli_parser.build_parser().parse_args(
        ["answer", "curious-fox", "--question", "question-2", "yes", "pg"]
    )
    assert (ns.target, ns.question, ns.answers) == ("curious-fox", "question-2", ["yes", "pg"])
    bare = cli_parser.build_parser().parse_args(["answer", "curious-fox"])
    assert (bare.question, bare.answers) == (None, [])


def test_answer_reaches_a_detached_resumes_start_gate(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resume's own start question takes an answer while the resume waits, not after."""
    layout = _run_with_question(tmp_path, monkeypatch, questions=[{"question": "Which port?"}])
    events: list[dict[str, object]] = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"},
        {"type": "question.prompt", "id": "question-1", "questions": [{"question": "stash?"}]},
    ]
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    assert cli_answer_cmd._cmd_answer("curious-fox", ("stash",)) == 0
    assert ipc_questions.read_question_answers(layout.session_dir, "question-1", timeout_s=1.0) == (
        "stash",
    )
    capsys.readouterr()
    process.write_worker_pid(layout.session_dir, 999_999_999)
    assert cli_answer_cmd._cmd_answer("curious-fox", ("stash",)) != 0


_COMMAND_OPTIONS = (
    "yes (allow), no (deny), session (allow all for this session), "
    "session-deny (deny all for this session)"
)
_HOST_OPTIONS = (
    "no (deny), session (allow host for this session), session-deny (deny host for this session), "
    "deny-unlisted (deny unlisted for this session)"
)


@pytest.mark.parametrize("option", [*ipc_approvals.SCOPE_ANSWERS, "allow all"])
def test_answer_releases_a_headless_approval(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    option: str,
) -> None:
    """A claimless CLI answer releases the real parked approval bridge."""
    import concurrent.futures
    import time

    from agent6 import portable
    from agent6.sessions import event_log
    from agent6.tools import operator_prompts
    from agent6.ui.cli import interact

    layout = _run_with_events(tmp_path, monkeypatch, [{"type": "session.start", "mode": "ask"}])
    monkeypatch.setattr(portable, "has_controlling_tty", lambda: False)
    events = event_log.EventSink(layout.logs_path)
    prompts = operator_prompts.OperatorPrompts(
        approver=interact.build_approver(layout.session_dir, None),
        questioner=interact.build_questioner(layout.session_dir),
        journal=events.emit,
        session_dir=layout.session_dir,
    )
    with concurrent.futures.ThreadPoolExecutor() as pool:
        waiting = pool.submit(
            prompts.approve, "fetch https://github.com", scope=ipc_approvals.COMMAND_SCOPE
        )
        try:
            deadline = time.monotonic() + 5
            while (
                session_state.open_approval(layout.session_dir) is None
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            assert session_state.open_approval(layout.session_dir) is not None
            assert not waiting.done()
            assert cli_answer_cmd._cmd_answer("curious-fox", ()) == 0
            out = capsys.readouterr().out
            assert "fetch https://github.com" in out
            assert f"  options: {_COMMAND_OPTIONS}" in out.splitlines()
            assert cli_answer_cmd._cmd_answer("curious-fox", (option,)) == 0
            assert waiting.result(timeout=5).approved is (option in ("yes", "session", "allow all"))
        finally:
            ipc_steer.submit_steer(layout.session_dir, "abort")


def _run_with_approval(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, host: bool
) -> sessions_layout.SessionLayout:
    return _run_with_events(
        tmp_path,
        monkeypatch,
        [
            {"type": "session.start", "mode": "run"},
            {
                "type": "approval.prompt",
                "id": "approval-1",
                "prompt": "Allow host: pypi.org" if host else "Allow run_command: pwd",
                "answers": host_gate.COMMAND_ANSWERS if host else ipc_approvals.SCOPE_ANSWERS,
                "scope": "host.pypi.org" if host else ipc_approvals.COMMAND_SCOPE,
            },
        ],
    )


@pytest.mark.parametrize(
    ("host", "answers", "value"),
    [
        (False, (" Allow ",), "yes"),
        (False, ("deny",), "no"),
        (False, ("allow", "all"), "session"),
        (False, (" Allow All FOR this session ",), "session"),
        (False, ("deny all",), "session-deny"),
        (False, ("deny all for this session",), "session-deny"),
        (True, ("allow host",), "session"),
        (True, ("allow", "host", "for", "this", "session"), "session"),
        (True, ("deny", "host"), "session-deny"),
        (True, ("deny host for this session",), "session-deny"),
        (True, ("deny unlisted",), "deny-unlisted"),
        (True, ("deny unlisted for this session",), "deny-unlisted"),
        (True, ("deny-unlisted",), "deny-unlisted"),
    ],
)
def test_answer_writes_and_confirms_the_offered_value(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    host: bool,
    answers: tuple[str, ...],
    value: str,
) -> None:
    layout = _run_with_approval(tmp_path, monkeypatch, host=host)
    assert cli_answer_cmd._cmd_answer("curious-fox", answers) == 0
    assert capsys.readouterr().out == f"answered {layout.session_id} approval-1: {value}\n"
    assert ipc_approvals.read_answer(layout.session_dir, "approval-1", timeout_s=0) == value


@pytest.mark.parametrize(
    "answers",
    [
        ("maybe",),
        ("yes", "no"),
        ("",),
        ("allow  all",),
        ("allow host",),
        ("deny unlisted",),
        ("deny host for this session",),
        ("a",),
        ("never",),
        ("allow", ""),
    ],
)
def test_answer_refuses_invalid_approval_options(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answers: tuple[str, ...],
) -> None:
    """An invalid option must not write stdin's default denial."""
    layout = _run_with_approval(tmp_path, monkeypatch, host=False)
    assert cli_answer_cmd._cmd_answer("curious-fox", answers) == 2
    err = capsys.readouterr().err
    assert f"approval-1: give one option: {_COMMAND_OPTIONS}." in err
    assert not ipc_approvals.answer_written(layout.session_dir, "approval-1")


@pytest.mark.parametrize("typed", ["y", "yes", "allow", "allow all", "deny all for this session"])
def test_answer_refuses_unoffered_labels_on_a_commands_host_ask(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    typed: str,
) -> None:
    layout = _run_with_approval(tmp_path, monkeypatch, host=True)
    assert cli_answer_cmd._cmd_answer("curious-fox", ()) == 0
    assert f"  options: {_HOST_OPTIONS}" in capsys.readouterr().out.splitlines()
    assert cli_answer_cmd._cmd_answer("curious-fox", (typed,)) == 2
    err = capsys.readouterr().err
    assert f"approval-1: give one option: {_HOST_OPTIONS}." in err
    assert not ipc_approvals.answer_written(layout.session_dir, "approval-1")


def test_a_label_cannot_replace_another_surfaces_approval_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _run_with_approval(tmp_path, monkeypatch, host=False)
    assert ipc_approvals.write_answer(layout.session_dir, "approval-1", "no")
    assert cli_answer_cmd._cmd_answer("curious-fox", ("allow all",)) == 2
    assert ipc.ANSWERED_ELSEWHERE in capsys.readouterr().err
    assert ipc_approvals.read_answer(layout.session_dir, "approval-1", timeout_s=0) == "no"


def test_an_answer_that_names_a_replaced_approval_answers_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 answer ID yes`, typed for one approval, allowed the approval that replaced it."""
    first = {"type": "approval.prompt", "id": "approval-1", "prompt": "Allow run_command: ls"}
    layout = _run_with_events(
        tmp_path,
        monkeypatch,
        [
            {"type": "session.start", "mode": "run"},
            {**first, "answers": ipc_approvals.SCOPE_ANSWERS},
            {"type": "approval.answer", "id": "approval-1", "approved": False, "source": "web"},
            {**first, "id": "approval-2", "prompt": "Allow run_command: rm -rf build"},
        ],
    )
    name = layout.session_id
    second = (
        f"{name} approval-2 (approval): Allow run_command: rm -rf build\n"
        "  options: yes (allow), no (deny)\n"
        f"  answer with: agent6 answer {name} --approval approval-2 OPTION\n"
    )
    assert cli_answer_cmd._cmd_answer("curious-fox", ("yes",), approval_id="approval-1") == 2
    refused = capsys.readouterr()
    assert refused.err == (
        f"REFUSING: {name}: no pending approval 'approval-1'; pending: approval-2.\n"
    )
    assert refused.out == second
    assert not list(ipc_approvals.approvals_path(layout.session_dir).glob("*.answer"))
    open_now = session_state.open_approval(layout.session_dir)
    assert open_now is not None and open_now.id == "approval-2"

    assert cli_answer_cmd._cmd_answer("curious-fox", (), approval_id="approval-2") == 0
    assert capsys.readouterr().out == second
    assert cli_answer_cmd._cmd_answer("curious-fox", ("no",), approval_id="approval-2") == 0
    assert ipc_approvals.read_answer(layout.session_dir, "approval-2", timeout_s=0) == "no"


def test_an_approval_flag_for_a_run_with_no_open_approval_lists_what_is_pending(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--approval` for an approval that is gone says so, then lists what stays pending."""
    layout = _run_with_question(tmp_path, monkeypatch, questions=[{"question": "Which port?"}])
    name = layout.session_id
    assert cli_answer_cmd._cmd_answer("curious-fox", ("yes",), approval_id="approval-1") == 2
    refused = capsys.readouterr()
    assert refused.err == f"REFUSING: {name}: no pending approval 'approval-1'; pending: none.\n"
    assert f"answer with: agent6 answer {name} --question question-1 TEXT" in refused.out
    assert not ipc_questions.question_answers_written(layout.session_dir, "question-1")
    layout.logs_path.write_text('{"type": "session.start", "mode": "run"}\n', encoding="utf-8")
    assert cli_answer_cmd._cmd_answer("curious-fox", ("yes",), approval_id="approval-1") == 2
    assert capsys.readouterr().err == (f"REFUSING: {name} has no pending question or approval.\n")


@pytest.mark.parametrize("answers", [(), ("yes",)], ids=["no answer", "an answer"])
def test_a_question_flag_beside_an_open_approval_names_the_approval(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answers: tuple[str, ...],
) -> None:
    """It said `has no pending question or approval` while the approval waited."""
    layout = _run_with_approval(tmp_path, monkeypatch, host=False)
    name = layout.session_id
    assert cli_answer_cmd._cmd_answer("curious-fox", ()) == 0
    listed = capsys.readouterr().out
    assert listed.startswith(f"{name} approval-1 (approval): ")
    assert cli_answer_cmd._cmd_answer("curious-fox", answers, question_id="question-9") == 2
    assert capsys.readouterr() == (
        listed,
        f"REFUSING: {name}: no pending question 'question-9'. An approval is open:\n",
    )
    assert not list(ipc_approvals.approvals_path(layout.session_dir).glob("*.answer"))


def test_the_approval_flag_parses_as_printed_and_refuses_the_question_flag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The printed `agent6 answer ID --approval AID OPTION` parses; both selectors do not."""
    from agent6.ui.cli import parser as cli_parser

    parser = cli_parser.build_parser()
    ns = parser.parse_args(["answer", "curious-fox", "--approval", "approval-2", "allow", "all"])
    assert (ns.target, ns.approval, ns.question) == ("curious-fox", "approval-2", None)
    assert ns.answers == ["allow", "all"]
    with pytest.raises(SystemExit) as refused:
        parser.parse_args(["answer", "curious-fox", "--approval", "a", "--question", "q", "yes"])
    assert refused.value.code == 2
    assert "argument --question: not allowed with argument --approval" in capsys.readouterr().err
    assert cli_answer_cmd._cmd_answer_open(None, "approval-2") == 2
    assert capsys.readouterr().err == (
        "REFUSING: --approval needs a session: `agent6 answer ID --approval AID`.\n"
    )


def test_answer_completes_a_live_approval(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completion offers a live approval, not a dead worker's leftover prompt."""
    from agent6.ui.cli import completers

    layout = _run_with_events(
        tmp_path,
        monkeypatch,
        [
            {"type": "session.start", "mode": "ask"},
            {"type": "approval.prompt", "id": "approval-1", "prompt": "Fetch?"},
        ],
    )
    assert completers._complete_answerable_ids("curious") == [layout.session_id]
    process.write_worker_pid(layout.session_dir, 999_999_999)
    assert completers._complete_answerable_ids("curious") == []


def test_question_beside_an_approval_prints_an_explicit_selector(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The listed question command cannot accidentally answer the approval."""
    layout = _run_with_question(tmp_path, monkeypatch, questions=[{"question": "Which port?"}])
    with layout.logs_path.open("a") as log:
        log.write(
            json.dumps({"type": "approval.prompt", "id": "approval-1", "prompt": "Fetch?"}) + "\n"
        )
    assert cli_answer_cmd._cmd_answer("curious-fox", ()) == 0
    assert "--question question-1 TEXT" in capsys.readouterr().out
    assert cli_answer_cmd._cmd_answer("curious-fox", ("allow all",)) == 2
    assert not ipc_questions.question_answers_written(layout.session_dir, "question-1")
    assert cli_answer_cmd._cmd_answer("curious-fox", ("allow",)) == 0
    assert ipc_approvals.read_answer(layout.session_dir, "approval-1", timeout_s=0) == "yes"
    assert cli_answer_cmd._cmd_answer("curious-fox", ("allow",), "question-1") == 0
    assert ipc_questions.read_question_answers(layout.session_dir, "question-1", timeout_s=1) == (
        "allow",
    )
    assert not ipc_approvals.answer_written(layout.session_dir, "approval-1")


def _second_run(repo: pathlib.Path, session_id: str, *, live: bool) -> pathlib.Path:
    """Write another run of the repository asking one queued question."""
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id=session_id)
    layout.ensure()
    events = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {
            "type": "question.prompt",
            "id": "question-1",
            "questions": [{"question": "Keep the cache?", "options": ["yes", "no"]}],
            "wait": False,
        },
    ]
    layout.logs_path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    if live:
        process.write_worker_pid(layout.session_dir, os.getpid())
    return layout.session_dir


def test_answer_with_no_session_lists_every_open_set(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each run's open set is listed, numbered, the set its run waits on first."""
    first = _run_with_question(tmp_path, monkeypatch, questions=[{"question": "Which port?"}])
    second = _second_run(pathlib.Path.cwd(), "steady-owl-BBBB22", live=False)
    ipc_questions.write_question_draft(second, "question-1", ["no"])

    assert cli_answer_cmd._cmd_answer_open(None) == 0

    assert capsys.readouterr().out.splitlines() == [
        "1) curious-fox-AAAA11 question-1 (waiting): 1 question",
        "  1. Which port?",
        "  answer with: agent6 answer curious-fox-AAAA11 --question question-1 TEXT",
        "2) steady-owl-BBBB22 question-1 (ended; draft saved): 1 question",
        "  the session has ended; a resume reads the answer",
        "  1. Keep the cache?",
        "     options: yes, no",
        "     draft: no",
        "  answer with: agent6 answer steady-owl-BBBB22 --question question-1 TEXT",
    ]
    assert not ipc_questions.question_answers_written(first.session_dir, "question-1")


def test_a_childs_set_says_that_its_parent_can_answer_and_takes_the_first_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A question that went to the parent's model was on no list, so nobody else could answer it."""
    _run_with_events(tmp_path, monkeypatch, [{"type": "session.start", "mode": "run"}])
    child = _second_run(pathlib.Path.cwd(), "curious-fox-AAAA11-p1-l1", live=True)
    waiting = {"type": "question.prompt", "id": "question-2", "questions": [{"question": "Port?"}]}
    with (child / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(waiting) + "\n")
    launch_env.dispatched(child, parent="curious-fox-AAAA11", parent_answers=True)
    queued = [
        "  its parent can answer",
        "  1. Keep the cache?",
        "     options: yes, no",
        f"  answer with: agent6 answer {child.name} --question question-1 TEXT",
    ]
    port = [
        "  its parent can answer",
        "  1. Port?",
        f"  answer with: agent6 answer {child.name} --question question-2 TEXT",
    ]

    assert cli_answer_cmd._cmd_answer_open(None) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"1) {child.name} question-2 (waiting): 1 question",
        *port,
        f"2) {child.name} question-1 (queued): 1 question",
        *queued,
    ]
    assert cli_answer_cmd._cmd_answer(child.name, ()) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"{child.name} question-1 (queued): 1 question",
        *queued,
        f"{child.name} question-2 (waiting): 1 question",
        *port,
    ]

    assert cli_answer_cmd._cmd_answer(child.name, ("9090",), "question-2") == 0
    assert not ipc_questions.write_parent_answers(child, "question-2", ["8080"])
    assert ipc_questions.peek_question_answers(child, "question-2") == ("9090",)
    assert ipc_questions.write_parent_answers(child, "question-1", ["no"])
    capsys.readouterr()
    assert cli_answer_cmd._cmd_answer(child.name, ("yes",), "question-1") == 2
    refused = f"REFUSING: {child.name}: already answered from another surface.\n"
    assert capsys.readouterr().err == refused
    assert cli_answer_cmd._cmd_answer_open(None) == 0
    assert capsys.readouterr().out == "no open question or approval.\n"


def test_answer_with_no_session_and_no_open_set_says_so(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bare `agent6 answer` in a repository with no open set prints one line."""
    from agent6.ui.cli import entry

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)

    assert entry.main(["answer"]) == 0
    assert capsys.readouterr().out == "no open question or approval.\n"
    assert entry.main(["answer", "--question", "question-1"]) == 2
    assert "--question needs a session" in capsys.readouterr().err


def _typed(text: str) -> Callable[..., str]:
    """Return a terminal prompt stub that reads `text`."""

    def typed(*_args: object, **_kwargs: object) -> str:
        return text

    return typed


def _left_unanswered(*_args: object, **_kwargs: object) -> None:
    """Close a question dialog unanswered, as Ctrl-C does."""


def test_answer_with_no_session_on_a_terminal_asks_the_picked_set(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """On a terminal the list asks which set, then puts its questions with its draft."""
    _run_with_question(tmp_path, monkeypatch, questions=[{"question": "Which port?"}])
    second = _second_run(pathlib.Path.cwd(), "steady-owl-BBBB22", live=True)
    from agent6.ui.cli import interact, steer_tty

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setattr(steer_tty, "tty_prompt", _typed("2"))
    asked: list[tuple[str, pathlib.Path | None, str]] = []

    def questioner(
        questions: tuple[object, ...], *, session_dir: pathlib.Path | None, question_id: str
    ) -> tuple[str, ...] | None:
        asked.append((str(questions), session_dir, question_id))
        return ("yes",)

    monkeypatch.setattr(interact, "default_stdin_questioner", questioner)

    assert cli_answer_cmd._cmd_answer_open(None) == 0

    assert [(d, q) for _text, d, q in asked] == [(second, "question-1")]
    assert "Keep the cache?" in asked[0][0]
    assert ipc_questions.read_question_answers(second, "question-1", timeout_s=1.0) == ("yes",)
    out = capsys.readouterr().out.splitlines()
    assert not [line for line in out if "answer with:" in line], "the prompt below asks which"
    assert out[-2:] == [
        "answered steady-owl-BBBB22 question-1; the session reads it at its next turn",
        "  1. yes",
    ]

    monkeypatch.setattr(interact, "default_stdin_questioner", _left_unanswered)
    monkeypatch.setattr(steer_tty, "tty_prompt", _typed("1"))
    assert cli_answer_cmd._cmd_answer_open(None) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "question-1 left unanswered"


def test_answer_with_no_session_lists_the_approvals_that_wait(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The list said that no question is open while a run waited for an approval.

    A machine's agent state takes its answer in the machine's view: no session id names it.
    """
    layout = _run_with_approval(tmp_path, monkeypatch, host=False)
    machine = layout.state_dir / "machines" / "builder"
    agent_state = machine / "states" / "0001-work"
    agent_state.mkdir(parents=True)
    (machine / "machine.asm.toml").write_text("", encoding="utf-8")
    (agent_state / "logs.jsonl").write_text(layout.logs_path.read_text(encoding="utf-8"))
    for worker_dir in (machine, agent_state):
        process.write_worker_pid(worker_dir, os.getpid())
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)

    assert cli_answer_cmd._cmd_answer_open(None) == 0

    listed = capsys.readouterr().out
    assert listed.splitlines() == [
        "curious-fox-AAAA11 approval-1 (approval): Allow run_command: pwd",
        f"  options: {_COMMAND_OPTIONS}",
        "  answer with: agent6 answer curious-fox-AAAA11 --approval approval-1 OPTION",
        "machine builder · state work approval-1 (approval): Allow run_command: pwd",
        f"  options: {_COMMAND_OPTIONS}",
        "  answer with: agent6 attach --tui builder",
    ]
    assert cli_answer_cmd._cmd_answer("curious-fox", ()) == 0
    assert listed.startswith(capsys.readouterr().out)
