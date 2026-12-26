# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 sessions review`.

A finished session's journal folds into a digest the reviewer role reads, and the review prints and
is saved, with nothing written to the repo or the memory.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import types
from typing import Any
from unittest import mock

import pytest

from agent6 import kinds, paths
from agent6.app import role_providers
from agent6.app.review import recap as review_recap
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.context import memory
from agent6.providers import provider_types
from agent6.sessions import journal, journal_gates, process
from agent6.sessions import layout as sessions_layout
from agent6.ui.cli import entry
from agent6.viewmodel.session import log as session_log

_EVENTS: list[dict[str, Any]] = [
    {
        "type": "session.start",
        "session_id": "run-AAAA11",
        "mode": "run",
        "user_task": "fix the parser",
    },
    {"type": "model.result", "actor": "worker", "text": "Reading the parser."},
    {"type": "tool.call", "name": "read_file", "args_preview": {"path": "src/p.py"}, "call_id": 1},
    {"type": "tool.result", "name": "read_file", "ok": True, "summary": "40 bytes", "call_id": 1},
    {"type": "tool.call", "name": "run_command", "args_preview": {"cmd": "pytest"}, "call_id": 2},
    {
        "type": "tool.result",
        "name": "run_command",
        "ok": False,
        "summary": "exit 1: 2 failed",
        "call_id": 2,
    },
    {"type": "steer.injected", "chars": 20, "text": "do not touch the lexer"},
    {"type": "question.prompt", "id": "question-1", "questions": [{"question": "Keep the API?"}]},
    {"type": "question.answer", "id": "question-1", "answers": ["yes"], "source": "frontend"},
    {"type": "nudge.no_progress", "turn": 4},
    {
        "type": "verify.end",
        "command": ["pytest"],
        "exit_code": 1,
        "duration_s": 2.5,
        "stdout_tail": "",
        "stderr_tail": "E  assert 1 == 2",
    },
    {
        "type": "verify.end",
        "command": ["pytest"],
        "exit_code": 0,
        "duration_s": 2.0,
        "stdout_tail": "3 passed",
        "stderr_tail": "",
    },
    {"type": "model.result", "actor": "reviewer", "text": "a side reviewer's answer"},
    {"type": "model.result", "actor": "worker", "text": "Done: the lexer is untouched."},
    {"type": "budget.update", "usd_total": 0.25},
    {"type": "session.stop", "reason": "finish_session", "last_turn": 6, "verification": "passed"},
]


def _write_session(
    repo: pathlib.Path, session_id: str = "run-AAAA11", events: list[dict[str, Any]] | None = None
) -> sessions_layout.SessionLayout:
    layout = sessions_layout.SessionLayout(state_dir=paths.state_dir(repo), session_id=session_id)
    layout.ensure()
    layout.manifest_path.write_text(
        json.dumps(
            {"version": 0, "session_id": session_id, "mode": "run", "user_task": "fix the parser"}
        )
        + "\n",
        encoding="utf-8",
    )
    layout.logs_path.write_text(
        "\n".join(json.dumps(e) for e in (events if events is not None else _EVENTS)) + "\n",
        encoding="utf-8",
    )
    return layout


@pytest.fixture
def repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_the_digest_folds_what_the_reviewer_needs(repo: pathlib.Path) -> None:
    layout = _write_session(repo)
    memory.record_use(
        layout.state_dir, session="run-AAAA11", wrote=("lexer-rule",), read={"old": 1}
    )
    memory.record_use(layout.state_dir, session="run-other", wrote=("other",), read={})
    memory.add(layout.state_dir, "money-rounding", "Money rounds half-up on the cent.")

    d = review_recap.run_digest(layout)

    assert (d.session_id, d.mode, d.task) == ("run-AAAA11", "run", "fix the parser")
    assert (d.stop_reason, d.verify, d.turns) == ("finish_session", "passed", 6)
    assert (d.tool_calls, d.tool_errors, d.cost_usd) == (2, 1, 0.25)
    assert d.steers == ("do not touch the lexer", 'answer to "Keep the API?": yes')
    assert [(v.exit_code, v.tail) for v in d.verify_runs] == [
        (1, "E  assert 1 == 2"),
        (0, "3 passed"),
    ]
    assert d.errors_by_tool == (("run_command", 1),)
    assert d.first_errors == ("[run_command] exit 1: 2 failed",)
    assert d.notices == (("nudge.no_progress", 1),)
    assert d.memory_wrote == ("lexer-rule",)
    assert d.memory_index == "- money-rounding: Money rounds half-up on the cent."
    assert "assistant: Done: the lexer is untouched." in d.conversation
    assert 'user: answer to "Keep the API?": yes' in d.conversation
    assert "a side reviewer's answer" not in d.conversation
    text = d.render()
    assert text.startswith(
        "session run-AAAA11 (run): fix the parser\n"
        "ended: finish_session; verify passed; 6 turns, 2 tool calls (1 failed), $0.25"
    )
    for heading in (
        "operator steers and answers (2):",
        "verify runs (2):",
        "tool errors (1 of 2 calls):",
        "harness notices: nudge.no_progress x1",
        "memory facts this session wrote: lexer-rule",
        "current repo memory index:\n- money-rounding:",
        "conversation (tail):",
    ):
        assert heading in text


def test_digest_lists_operator_directives_in_journal_order(repo: pathlib.Path) -> None:
    """The reviewer sees queued work beside the steers that preceded and followed it."""
    layout = _write_session(
        repo,
        events=[
            {"type": "metric.set", "revision": 1, "spec": "min time -- measure"},
            _EVENTS[0],
            {"type": "steer.injected", "text": "Keep the API"},
            {"type": "task.queued", "task_id": "0002", "title": "Add perimeter_rectangle"},
            {"type": "task.retired", "task_id": "0002", "title": "Add perimeter_rectangle"},
            {"type": "standing.set", "task_id": "0003", "title": "Check more rectangles"},
            {"type": "pin.added", "text": "Use integers"},
            {"type": "metric.set", "revision": 2, "spec": "max score -- measure"},
            {"type": "metric.set", "revision": 3, "spec": None},
            {"type": "steer.injected", "text": "Stop after the tests"},
        ],
    )
    assert review_recap.run_digest(layout).steers == (
        "Keep the API",
        "/task Add perimeter_rectangle",
        "/retire 0002",
        "/standing Check more rectangles",
        "/pin Use integers",
        "/metric max score -- measure",
        "/metric off",
        "Stop after the tests",
    )


def test_digest_lists_questions_nobody_answered(repo: pathlib.Path) -> None:
    """The questions nobody could answer are listed by text, across executions."""
    from agent6.sessions import event_log
    from agent6.tools import operator_prompts, schema

    layout = _write_session(repo, events=[])
    sink = event_log.EventSink(layout.logs_path)
    sink.emit(journal.SessionStart(mode="run", user_task="fix the parser", execution_id="first"))
    prompts = operator_prompts.OperatorPrompts(journal=sink.emit, session_dir=layout.session_dir)
    answer = prompts.ask((schema.UserQuestion(question="keep the public API?"),))
    assert answer.status == "unanswered"
    sink.emit(
        journal.SessionResume(
            session_id=layout.session_id,
            mode="run",
            user_task="fix the parser",
            steer="",
            turn=2,
            messages=1,
            execution_id="second",
        )
    )
    prompts = operator_prompts.OperatorPrompts(journal=sink.emit, session_dir=layout.session_dir)
    later = prompts.ask((schema.UserQuestion(question="allow the migration?"),))
    assert later.status == "unanswered"

    def seen(request: operator_prompts.QuestionRequest, /) -> operator_prompts.QuestionAnswer:
        return operator_prompts.QuestionAnswer(("",), "frontend")

    prompts = operator_prompts.OperatorPrompts(questioner=seen, journal=sink.emit)
    prompts.ask((schema.UserQuestion(question="a question the operator saw"),))
    text = review_recap.run_digest(layout).render()
    assert "questions nobody answered (2):" in text
    assert "keep the public API?" in text and "allow the migration?" in text
    assert "a question the operator saw" not in text


@pytest.mark.parametrize("field", ["stdout_tail", "stderr_tail"])
def test_verify_tail_keeps_the_last_complete_lines(repo: pathlib.Path, field: str) -> None:
    """Clipping an existing verify tail preserves the final test summary and complete lines."""
    tail = "\n".join([*(f"line-{n}: context" for n in range(70)), "2 failed, 100 passed"])
    layout = _write_session(
        repo,
        events=[
            {
                "type": "verify.end",
                "exit_code": 1,
                "duration_s": 1,
                field: tail,
            }
        ],
    )
    (verify,) = review_recap.run_digest(layout).verify_runs
    assert len(verify.tail) <= 400
    assert verify.tail.startswith("…\n")
    assert verify.tail.endswith("2 failed, 100 passed")
    assert all(line.startswith("line-") for line in verify.tail.splitlines()[1:-1])


def test_every_writer_of_a_fact_is_credited_not_only_the_first_and_last(repo: pathlib.Path) -> None:
    """A creates a fact, B edits it, C edits it.

    Reviewing B credited B with no memory write, because the record kept only the first and the last
    writer.
    """
    layout = _write_session(repo)
    memory.record_use(layout.state_dir, session="run-A", wrote=("fact",), read={})
    memory.record_use(layout.state_dir, session="run-AAAA11", wrote=("fact",), read={})
    memory.record_use(layout.state_dir, session="run-C", wrote=("fact",), read={})
    assert review_recap.run_digest(layout).memory_wrote == ("fact",)


def test_a_red_gate_and_an_empty_journal_read_truthfully(repo: pathlib.Path) -> None:
    red = [
        e
        for e in _EVENTS
        if e["type"] != "session.stop" and not (e["type"] == "verify.end" and e["exit_code"] == 0)
    ]
    red.append(
        {"type": "session.stop", "reason": "no_progress", "last_turn": 9, "verification": "failed"}
    )
    layout = _write_session(repo, events=red)
    d = review_recap.run_digest(layout)
    assert (d.stop_reason, d.verify) == ("no_progress", "failed")

    empty = _write_session(repo, session_id="run-BBBB22", events=[])
    d = review_recap.run_digest(empty)
    # No stop event records a final verification.
    assert (d.stop_reason, d.verify, d.tool_calls, d.steers) == ("", "unverified", 0, ())
    assert "conversation (tail):" in d.render()


def test_a_plan_or_an_ask_has_no_gate_to_pass(repo: pathlib.Path) -> None:
    """A plan's or an ask's `verification: true` is not a verify pass.

    Nothing gated them; a digest reading it as "verify passed" reviews a plan that ran no verify as
    green.
    """
    plan = [
        {"type": "session.start", "session_id": "plan-1", "mode": "plan", "user_task": "plan it"},
        {
            "type": "session.stop",
            "reason": "finish_planning",
            "last_turn": 3,
            "verification": "not_applicable",
        },
    ]
    layout = _write_session(repo, session_id="plan-1", events=plan)
    layout.manifest_path.write_text(
        json.dumps({"version": 0, "session_id": "plan-1", "mode": "plan", "user_task": "plan it"})
        + "\n",
        encoding="utf-8",
    )
    d = review_recap.run_digest(layout)
    assert (d.mode, d.verify) == ("plan", "not gated")
    assert "verify not gated" in d.render()


def test_the_digest_clips_a_runaway_index_like_the_prompt_does(repo: pathlib.Path) -> None:
    """The digest clips a runaway index under the same cap and marker as the prompt.

    One runaway index cannot flood a review call.
    """
    layout = _write_session(repo)
    for i in range(120):
        memory.add(layout.state_dir, f"fact-{i:03d}", "x" * 60)
    d = review_recap.run_digest(layout)
    assert len(d.memory_index) <= memory.INDEX_INJECT_CAP
    assert d.memory_index.endswith(
        "... (index clipped; the rest are <name>.md files in the memory dir)"
    )


def test_the_gate_word_agrees_with_the_listing_scan(repo: pathlib.Path) -> None:
    """Three shapes the digest got wrong against `sessions show`.

    A resumed run whose red verify was in execution 1 and whose execution 2 ran none reads
    "unverified" (the scan resets at the resume); a gated run whose gate never ran (verification
    false, no verify.end) reads "unverified", not "not gated"; a killed run (a green verify, no
    session.stop) reads "unverified".
    """
    resumed = [
        {"type": "session.start", "session_id": "r", "mode": "run", "user_task": "t"},
        {
            "type": "verify.end",
            "command": ["pytest"],
            "exit_code": 1,
            "duration_s": 1.0,
            "stdout_tail": "",
            "stderr_tail": "E boom",
        },
        {
            "type": "session.stop",
            "reason": "budget_exhausted",
            "last_turn": 4,
            "verification": "unverified",
        },
        {"type": "session.resume", "session_id": "r", "mode": "run"},
        {
            "type": "session.stop",
            "reason": "finish_session",
            "last_turn": 6,
            "verification": "unverified",
        },
    ]
    layout = _write_session(repo, session_id="run-resumed", events=resumed)
    d = review_recap.run_digest(layout)
    assert d.verify == "unverified"
    assert session_log.scan_session_log(layout.logs_path).verification == "unverified"

    never_ran = [
        {"type": "session.start", "session_id": "n", "mode": "run", "user_task": "t"},
        {
            "type": "session.stop",
            "reason": "finish_session",
            "last_turn": 2,
            "verification": "unverified",
        },
    ]
    layout = _write_session(repo, session_id="run-never", events=never_ran)
    assert review_recap.run_digest(layout).verify == "unverified"

    killed = [
        {"type": "session.start", "session_id": "k", "mode": "run", "user_task": "t"},
        {
            "type": "verify.end",
            "command": ["pytest"],
            "exit_code": 0,
            "duration_s": 1.0,
            "stdout_tail": "ok",
            "stderr_tail": "",
        },
    ]
    layout = _write_session(repo, session_id="run-killed", events=killed)
    assert review_recap.run_digest(layout).verify == "unverified"

    gateless = [
        {"type": "session.start", "session_id": "g", "mode": "run", "user_task": "t"},
        {
            "type": "session.stop",
            "reason": "finish_session",
            "last_turn": 2,
            "verification": "not_applicable",
        },
    ]
    layout = _write_session(repo, session_id="run-gateless", events=gateless)
    assert review_recap.run_digest(layout).verify == "not gated"


def test_the_caps_are_named_not_silent(repo: pathlib.Path) -> None:
    many = [{"type": "steer.injected", "chars": 1, "text": f"steer {i}"} for i in range(25)]
    layout = _write_session(repo, events=many)
    d = review_recap.run_digest(layout)
    assert len(d.steers) == 20
    assert d.steers_total == 25
    assert "operator steers and answers (20, 5 more not shown):" in d.render()


def _asked(prompt_id: str, *questions: str) -> dict[str, Any]:
    rows = [{"question": question} for question in questions]
    return {"type": "question.prompt", "id": prompt_id, "questions": rows}


def _answered(prompt_id: str, *answers: str, **more: object) -> dict[str, Any]:
    return {"type": "question.answer", "id": prompt_id, "answers": list(answers), **more}


def test_the_digest_lists_the_operators_answers_beside_the_steers(repo: pathlib.Path) -> None:
    """An answer stood in the conversation alone, which is cut to its end."""
    events: list[dict[str, Any]] = [
        {"type": "steer.injected", "text": "Keep the API"},
        _asked("question-1", "Which port?", "Which host?"),
        _answered("question-1", "8080", " "),
        {"type": "pin.added", "text": "Use integers"},
        _answered("question-7", "blue"),
        # An answer that nobody gave makes no line.
        _asked("question-8", "Which colour?"),
        _answered("question-8", ""),
        _answered("question-8", "red", unseen=True),
    ]
    text = review_recap.run_digest(_write_session(repo, events=events)).render()
    listed = (
        "\noperator steers and answers (5):\n"
        "- Keep the API\n"
        '- answer to "Which port?": 8080\n'
        '- answer to "Which host?": (no answer)\n'
        "- /pin Use integers\n"
        "- answer to question-7: blue\n"
    )
    assert listed in text


def test_an_early_answer_reaches_the_reviewer_of_a_long_session(repo: pathlib.Path) -> None:
    """More than 40,000 characters of conversation after it cut the answer off."""
    said = [{"type": "model.result", "actor": "worker", "text": "x" * 9_000} for _ in range(6)]
    events = [_asked("question-1", "Which port?"), _answered("question-1", "8080"), *said]
    digest = review_recap.run_digest(_write_session(repo, events=events))
    assert "8080" not in digest.conversation
    provider = _FakeProvider()
    review_recap.review_digest(provider, digest=digest.render())  # pyrefly: ignore[bad-argument-type]
    assert '\n- answer to "Which port?": 8080\n' in provider.last_user


def test_each_question_of_a_set_counts_against_the_cap(repo: pathlib.Path) -> None:
    """The steers and the answers share the first 20 lines, each cut to 500 characters."""
    steers = [{"type": "steer.injected", "text": f"steer {i}"} for i in range(19)]
    events = [
        *steers,
        _asked("question-1", "One?", "Two?"),
        _answered("question-1", "1" * 900, "2"),
    ]
    digest = review_recap.run_digest(_write_session(repo, events=events))
    assert "operator steers and answers (20, 1 more not shown):" in digest.render()
    assert digest.steers[-1].startswith('answer to "One?": 111')
    assert len(digest.steers[-1]) < 520


def test_a_parents_answer_is_none_of_the_operators(repo: pathlib.Path) -> None:
    """A parent's model answers its child's question; its steers are not in the list either."""
    events = [
        _asked("question-1", "Which port?"),
        _answered("question-1", "80", answered_by="parent"),
    ]
    digest = review_recap.run_digest(_write_session(repo, events=events))
    assert (digest.steers, digest.steers_total) == ((), 0)
    assert "operator steers" not in digest.render()


@dataclasses.dataclass
class _FakeProvider:
    response_text: str = "## Outcome\nfinished green"
    stop_reason: str = "end_turn"
    raise_error: bool = False
    last_system: str = ""
    last_user: str = ""

    def call(
        self,
        *,
        system: str,
        messages: list[dict[str, object]],
        tools: list[provider_types.ToolDefinition] | None = None,
        max_tokens: int = 1024,
        temperature: float | None = None,
    ) -> provider_types.ProviderResponse:
        if self.raise_error:
            raise provider_types.ProviderError("boom")
        self.last_system = system
        self.last_user = str(messages[0]["content"])
        return provider_types.ProviderResponse(
            text=self.response_text,
            tool_uses=(),
            stop_reason=self.stop_reason,
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )


def test_run_review_hands_the_record_and_agents_md_to_the_reviewer() -> None:
    provider = _FakeProvider()
    out = review_recap.review_digest(provider, digest="session x: task", agents_md="# rules")  # pyrefly: ignore[bad-argument-type]
    assert out.startswith("## Outcome")
    assert provider.last_user == "AGENTS.md:\n# rules\n\nRUN RECORD:\nsession x: task"
    # A plan and an ask are reviewed too, and so is a session that was stopped.
    opening = "You review the record of one ended agent6 session: what the operator\nasked, "
    assert provider.last_system.startswith(opening)
    assert "Candidate memory facts" in provider.last_system
    assert "Memory entries the record contradicts" in provider.last_system
    # Not a fault: a finish the harness deferred once, a task's own
    # starting red verify. Not a fact: the code's state at the time, the
    # index's own entries.
    for line in (
        "not a fault, unless",
        "the task, not a fault",
        "Not the code's state at the time",
        "or the memory index already state",
    ):
        assert line in provider.last_system
    with pytest.raises(review_recap.RunReviewError, match="provider call failed"):
        review_recap.review_digest(_FakeProvider(raise_error=True), digest="x")  # pyrefly: ignore[bad-argument-type]
    with pytest.raises(review_recap.RunReviewError, match="empty"):
        review_recap.review_digest(_FakeProvider(response_text="  "), digest="x")  # pyrefly: ignore[bad-argument-type]


@pytest.mark.parametrize(
    ("stop_reason", "reason"),
    [
        ("length", "the reviewer's reply ended on the output cap"),
        (
            "model_context_window_exceeded",
            "the reviewer's reply ended at the end of the context window",
        ),
    ],
)
def test_a_cut_run_review_is_no_review(stop_reason: str, reason: str) -> None:
    """The half that arrived was saved as the review."""
    cut = _FakeProvider(stop_reason=stop_reason)
    with pytest.raises(review_recap.RunReviewError) as refused:
        review_recap.review_digest(cut, digest="x")  # pyrefly: ignore[bad-argument-type]
    assert str(refused.value) == reason


def _reviewer_config() -> config_model.Config:
    return config_model.Config.model_validate(
        {
            "providers": {"local": {"backend": "openai", "base_url": "https://example.test/v1"}},
            "models": {"default": {"model": "local/base"}, "reviewer": {"model": "local/reviewer"}},
        }
    )


def test_the_verb_prints_and_saves_the_review(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_session(repo)
    provider = _FakeProvider(
        response_text="## Outcome\nfinished green\n\n## Candidate memory facts\n- lexer-rule: ..."
    )
    cfg = _reviewer_config()

    def loaded(*_a: object, **_k: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(config=cfg)

    monkeypatch.setattr("agent6.config.layer.load_effective", loaded)
    monkeypatch.setattr(session_setup, "check_provider_keys", mock.MagicMock(return_value=None))
    monkeypatch.setattr(
        role_providers, "build_role_provider", mock.MagicMock(return_value=provider)
    )

    rc = entry.main(["sessions", "review", "run-AAAA11"])

    out = capsys.readouterr()
    assert rc == 0
    assert out.out == "## Outcome\nfinished green\n\n## Candidate memory facts\n- lexer-rule: ...\n"
    assert "reviewing session: run-AAAA11" in out.err
    assert provider.last_user.startswith("RUN RECORD:\nsession run-AAAA11 (run): fix the parser")
    saved = sorted((paths.state_dir(repo) / "reviews").glob("*-review.md"))
    assert len(saved) == 1
    assert saved[0].read_text(encoding="utf-8").startswith("# review: run run-AAAA11\n\n## Outcome")
    assert f"review saved: {saved[0]}" in out.err
    # Read-only: the memory store gained nothing.
    assert not (paths.state_dir(repo) / "memory").exists()


def test_the_verb_reviews_any_session_and_picks_the_newest_across_buckets(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The verb reviews any session by id, and the newest session across buckets without one.

    The review reads a journal, so it does not go through the git verbs' resolver, which refuses a
    model-git run, a group and a session with no manifest, and with no id picks the newest run
    while a plan that just ended is newer.
    """
    import time

    provider = _FakeProvider(response_text="## Outcome\nok")
    cfg = _reviewer_config()

    def loaded(*_a: object, **_k: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(config=cfg)

    monkeypatch.setattr("agent6.config.layer.load_effective", loaded)
    monkeypatch.setattr(session_setup, "check_provider_keys", mock.MagicMock(return_value=None))
    monkeypatch.setattr(
        role_providers, "build_role_provider", mock.MagicMock(return_value=provider)
    )

    modelgit = _write_session(repo, session_id="run-MODEL1")
    modelgit.manifest_path.write_text(
        json.dumps(
            {
                "version": 0,
                "session_id": "run-MODEL1",
                "mode": "run",
                "user_task": "t",
                "git_control": "model",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert entry.main(["sessions", "review", "run-MODEL1"]) == 0
    assert "reviewing session: run-MODEL1" in capsys.readouterr().err

    bare = _write_session(repo, session_id="run-BARE01")
    bare.manifest_path.unlink()
    assert entry.main(["sessions", "review", "run-BARE01"]) == 0
    capsys.readouterr()

    time.sleep(0.05)
    plan = sessions_layout.SessionLayout(
        state_dir=paths.state_dir(repo), session_id="plan-NEWEST", subdir="plans"
    )
    plan.ensure()
    plan.manifest_path.write_text(
        json.dumps({"version": 0, "session_id": "plan-NEWEST", "mode": "plan", "user_task": "p"})
        + "\n",
        encoding="utf-8",
    )
    plan.logs_path.write_text(
        json.dumps({"type": "session.start", "mode": "plan", "user_task": "p"}) + "\n",
        encoding="utf-8",
    )
    assert entry.main(["sessions", "review"]) == 0
    err = capsys.readouterr().err
    assert "reviewing the newest session: plan-NEWEST" in err


def test_the_model_flag_reaches_the_reviewer(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_session(repo)
    cfg = _reviewer_config()
    seen: list[str] = []

    def loaded(*_a: object, **_k: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(config=cfg)

    def build(
        cfg_used: config_model.Config, role: kinds.BuiltinRole, *, actor: str = "", **_k: object
    ) -> _FakeProvider:
        assert (role, actor) == ("reviewer", "reviewer:recap")
        route = cfg_used.models.resolve(role)
        seen.append(route.model if route is not None else "")
        return _FakeProvider()

    monkeypatch.setattr("agent6.config.layer.load_effective", loaded)
    monkeypatch.setattr(session_setup, "check_provider_keys", mock.MagicMock(return_value=None))
    monkeypatch.setattr(role_providers, "build_role_provider", build)
    assert entry.main(["sessions", "review", "run-AAAA11", "--model", "local/other"]) == 0
    capsys.readouterr()
    assert seen == ["other"]


def test_a_model_flag_the_config_refuses_exits_2(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `--model` that cannot take the inherited temperature raised a raw ValidationError."""
    _write_session(repo)
    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "local": {"backend": "openai", "base_url": "https://example.test/v1"},
                "plan": {"backend": "chatgpt"},
            },
            "models": {"default": {"model": "local/base", "temperature": 0.2}},
        }
    )

    def loaded(*_a: object, **_k: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(config=cfg)

    monkeypatch.setattr("agent6.config.layer.load_effective", loaded)
    assert entry.main(["sessions", "review", "run-AAAA11", "--model", "plan/gpt-x"]) == 2
    err = capsys.readouterr().err
    assert 'models.default.temperature = 0.2 reaches models.reviewer on backend "chatgpt"' in err


def test_the_verb_refuses_an_unknown_session_and_a_provider_it_cannot_build(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_session(repo)
    assert entry.main(["sessions", "review", "nope"]) == 2
    assert "nope" in capsys.readouterr().err

    cfg = _reviewer_config()

    def loaded(*_a: object, **_k: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(config=cfg)

    monkeypatch.setattr("agent6.config.layer.load_effective", loaded)
    monkeypatch.setattr(session_setup, "check_provider_keys", mock.MagicMock(return_value=None))
    monkeypatch.setattr(
        role_providers,
        "build_role_provider",
        mock.MagicMock(side_effect=provider_types.ProviderError("no key")),
    )
    assert entry.main(["sessions", "review", "run-AAAA11", "--model", "local/other"]) == 2
    assert "provider init failed: no key" in capsys.readouterr().err


def test_a_failed_reviewer_call_is_reported(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_session(repo)
    cfg = _reviewer_config()

    def loaded(*_a: object, **_k: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(config=cfg)

    monkeypatch.setattr("agent6.config.layer.load_effective", loaded)
    monkeypatch.setattr(session_setup, "check_provider_keys", mock.MagicMock(return_value=None))
    monkeypatch.setattr(
        role_providers,
        "build_role_provider",
        mock.MagicMock(return_value=_FakeProvider(raise_error=True)),
    )
    assert entry.main(["sessions", "review"]) == 2
    err = capsys.readouterr().err
    assert "reviewing the newest session: run-AAAA11" in err
    assert "REVIEW FAILED: provider call failed: boom" in err


def test_a_live_session_is_refused_before_any_call(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A live run's record is not complete; the review waits for its end."""
    import os

    layout = _write_session(repo, events=_EVENTS[:1])
    process.write_worker_pid(layout.session_dir, os.getpid())
    monkeypatch.setattr(
        "agent6.config.layer.load_effective",
        mock.MagicMock(side_effect=AssertionError("config loaded")),
    )
    assert entry.main(["sessions", "review", "run-AAAA11"]) == 2
    err = capsys.readouterr().err
    assert "run-AAAA11 is live" in err and "agent6 stop run-AAAA11" in err


def test_the_verb_refuses_a_session_that_never_started(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fork that was never started has no record, so no model call is spent on it."""
    _write_session(repo, events=[])
    monkeypatch.setattr(
        role_providers, "build_role_provider", mock.MagicMock(side_effect=AssertionError("called"))
    )

    assert entry.main(["sessions", "review", "run-AAAA11"]) == 2

    assert "never started" in capsys.readouterr().err


def test_verify_runs_keep_recorded_fields_and_historical_defaults(repo: pathlib.Path) -> None:
    """A numeric string supplies a display code but does not prove a verification outcome."""
    from agent6.sessions import event_log

    layout = _write_session(
        repo,
        events=[
            {"type": "verify.end"},
            {"type": "verify.end", "exit_code": "1", "duration_s": "2.5"},
        ],
    )
    event_log.EventSink(layout.logs_path).emit(
        journal_gates.VerifyEnd(
            verify_id="gate",
            execution_id="second",
            target_id="target",
            command=("pytest", "-k", "a or b", "-v", "-v"),
            tree_before="before",
            tree_after="after",
            scoped=True,
            selected_paths=("a.py",),
            outcome="timed_out",
            exit_code=124,
            duration_s=30.1,
            timeout_s=30,
            stdout_tail="progress",
            stderr_tail="timeout\n",
            stdout_truncated=True,
            stderr_truncated=False,
            baseline=False,
            reason="time limit",
        )
    )
    assert review_recap.run_digest(layout).verify_runs == (
        review_recap.VerifyRun(exit_code=None, duration_s=0.0, tail="", outcome="unavailable"),
        review_recap.VerifyRun(exit_code=1, duration_s=2.5, tail="", outcome="unavailable"),
        review_recap.VerifyRun(
            exit_code=124,
            duration_s=30.1,
            tail="timeout",
            verify_id="gate",
            tree_before="before",
            tree_after="after",
            stdout_truncated=True,
            stderr_truncated=False,
            command=("pytest", "-k", "a or b", "-v", "-v"),
            scoped=True,
            outcome="timed_out",
            reason="time limit",
        ),
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("verify_id", 42),
        ("tree_before", ["one"]),
        ("tree_after", {"id": "two"}),
        ("stdout_truncated", "false"),
        ("stderr_truncated", 1),
        ("duration_s", "unknown"),
        ("duration_s", [1]),
        ("command", None),
        ("command", "pytest"),
        ("command", ["pytest", 1]),
    ],
)
def test_bad_verify_field_leaves_the_other_evidence_intact(
    repo: pathlib.Path, field: str, value: object
) -> None:
    """A malformed field cannot supply evidence or hide the recorded failure."""
    event = {"type": "verify.end", "exit_code": 1, "stderr_tail": "failed", field: value}
    digest = review_recap.run_digest(_write_session(repo, events=[event]))
    assert digest.verify_runs == (
        review_recap.VerifyRun(exit_code=1, duration_s=0.0, tail="failed", outcome="failed"),
    )
    assert "exit 1 (0.0s): failed" in digest.render()


def test_digest_names_verification_identity_and_capture_limit(repo: pathlib.Path) -> None:
    """The review prompt receives recorded ids and capture facts rather than a naked pass."""
    layout = _write_session(
        repo,
        events=[
            {
                "type": "verify.end",
                "verify_id": "observed-gate",
                "command": ["pytest"],
                "tree_before": "tree-one",
                "tree_after": "tree-one",
                "exit_code": 0,
                "stdout_tail": "ok",
                "stdout_truncated": True,
            }
        ],
    )
    rendered = review_recap.run_digest(layout).render()
    assert "observed-gate" in rendered and "tree-one" in rendered
    assert "truncated" in rendered and "capture completeness unknown" in rendered


def test_verify_details_stay_with_their_own_run(tmp_path: pathlib.Path) -> None:
    """Each run's command and identity stay under its own bullet, with shell quoting."""
    saved = _write_session(
        tmp_path,
        events=[
            {
                "type": "verify.end",
                "verify_id": "first",
                "exit_code": 1,
                "command": ["python", "a b.py"],
            },
            {"type": "verify.end", "verify_id": "second", "exit_code": 0, "command": ["true"]},
        ],
    )
    text = review_recap.run_digest(saved).render()
    assert (
        text.index("- exit 1")
        < text.index("first:")
        < text.index("- exit 0")
        < text.index("second:")
    )
    assert "python 'a b.py'" in text
