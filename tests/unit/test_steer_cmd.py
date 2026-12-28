# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 steer`: the cron-friendly wrapper over the one steer channel."""

from __future__ import annotations

import json
import os
import pathlib
import time

import pytest

from agent6 import paths
from agent6.app import stop as app_stop
from agent6.models import cache
from agent6.sessions import ipc, ipc_approvals, ipc_steer, process
from agent6.ui import directive_actions
from agent6.ui.cli import entry
from agent6.viewmodel import listing
from tests import stop_env


def _run_session(tmp_path: pathlib.Path, session_id: str) -> pathlib.Path:
    d = paths.state_dir(tmp_path) / "sessions" / "runs" / session_id
    d.mkdir(parents=True)
    (d / "logs.jsonl").write_text("", encoding="utf-8")
    return d


def test_steer_queues_for_a_live_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A queued steer acknowledgement tells the operator when the model receives it."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    d = _run_session(tmp_path, "tiny-run-AAAA11")
    process.write_worker_pid(d, os.getpid())

    assert entry.main(["steer", "tiny-run", "merge your best patch now"]) == 0
    out = capsys.readouterr().out
    assert "tiny-run-AAAA11: steer queued, not yet delivered." in out
    assert entry.main(["sessions", "show", d.name]) == 0
    shown = capsys.readouterr().out
    assert "steer queued, not yet delivered: merge your best patch now" in shown
    assert entry.main(["steer", "tiny-run", "then run the gate"]) == 0
    assert "steer queued behind 1 other; not yet delivered" in (capsys.readouterr().out)
    assert entry.main(["sessions", "show", d.name]) == 0
    assert "merge your best patch now (+1 more queued)" in capsys.readouterr().out
    # The one shared channel: request marker + answer, exactly what the
    # composers write and the loop consumes. A plain steer never carries the
    # interrupt urgency; --now writes it into the marker.

    assert ipc_steer.steer_request_pending(d)
    assert not ipc_steer.steer_interrupt_pending(d)
    assert ipc_steer.take_steer_answer(d) == "merge your best patch now"

    assert entry.main(["steer", "tiny-run", "wrap up", "--now"]) == 0
    out = capsys.readouterr().out
    effect = "interrupt the model call or, if harness.command_checkin_s > 0, background run_command"
    assert effect in out
    assert ipc_steer.steer_interrupt_pending(d)
    assert ipc_steer.take_steer_answer(d) == "wrap up"
    with pytest.raises(SystemExit, match="0"):
        entry.main(["steer", "--help"])
    assert effect in " ".join(capsys.readouterr().out.lower().split())


def test_steer_reports_a_failed_marker_write(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A queued message is only true when the request marker landed."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    session = _run_session(tmp_path, "tiny-run-EEEE55")
    process.write_worker_pid(session, os.getpid())
    (session / "steer.request").mkdir()
    (session / ipc_steer.STEERS_DIR_NAME).write_text(
        "", encoding="utf-8"
    )  # no inbox to fall back to

    assert entry.main(["steer", "tiny-run-EEEE55", "hello"]) == 1
    captured = capsys.readouterr()
    assert "could not write the steer request" in captured.err
    assert "steer queued" not in captured.out
    assert ipc_steer.take_steer_answer(session) is None


def test_steer_refuses_a_session_that_is_not_running(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dead session's steer is refused with the `resume --steer` remedy, never parked silently."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    d = _run_session(tmp_path, "tiny-run-BBBB22")
    # a pid that is never alive
    process.write_worker_pid(d, 10**9)

    assert entry.main(["steer", "tiny-run-BBBB22", "hello"]) == 2
    err = capsys.readouterr().err
    assert "not running" in err
    assert "agent6 resume tiny-run-BBBB22 --steer" in err
    assert not ipc_steer.steer_request_pending(d)


def test_steer_refuses_a_finished_run_even_with_a_stale_live_pid(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A session end outranks a stale or reused worker pid."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    d = _run_session(tmp_path, "done-run-FFFF66")
    (d / "logs.jsonl").write_text(
        json.dumps({"type": "session.start", "user_task": "t"})
        + "\n"
        + json.dumps({"type": "session.stop", "reason": "finish_session", "verification": "passed"})
        + "\n",
        encoding="utf-8",
    )
    process.write_worker_pid(d, os.getpid())

    assert entry.main(["steer", "done-run-FFFF66", "more work"]) == 2
    err = capsys.readouterr().err
    assert "not running" in err
    assert "agent6 resume done-run-FFFF66 --steer" in err
    assert not ipc_steer.steer_request_pending(d)


def test_steer_clear_only_acts_on_a_live_parent(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    sid = "tiny-run-GGGG77"
    session = _run_session(tmp_path, sid)
    (session / "manifest.json").write_text("{}")
    process.write_worker_pid(session, os.getpid())
    assert entry.main(["steer", sid, "/clear focus"]) == 1
    assert "takes no argument" in capsys.readouterr().err
    assert not ipc.clear_requested(session)
    assert entry.main(["steer", sid, "/clear"]) == 0
    assert "clear requested; it applies before the next model call" in capsys.readouterr().out
    assert ipc.take_clear_request(session)
    child = _run_session(tmp_path, sid + "-p1-l1")
    (child / "manifest.json").write_text('{"parallel":{"parent":"tiny-run-GGGG77"}}')
    process.write_worker_pid(child, os.getpid())
    assert entry.main(["steer", child.name, "/clear"]) == 1
    assert "child" in capsys.readouterr().err
    assert not ipc.clear_requested(child)
    (session / "logs.jsonl").write_text('{"type":"session.stop","reason":"finish_session"}\n')
    assert entry.main(["steer", sid, "/clear"]) == 2
    assert "not running" in capsys.readouterr().err
    assert not ipc.clear_requested(session)
    assert not ipc_steer.steer_request_pending(session)


def test_steer_compact_writes_the_compaction_marker(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    d = _run_session(tmp_path, "tiny-run-GGGG77")
    (d / "manifest.json").write_text("{}")
    process.write_worker_pid(d, os.getpid())

    assert entry.main(["steer", "tiny-run-GGGG77", "/compact focus on test failures"]) == 0
    out = capsys.readouterr().out
    assert "compaction requested" in out
    assert ipc.read_compact_request(d) == "focus on test failures"
    assert not ipc_steer.steer_request_pending(d)
    assert ipc_steer.take_steer_answer(d) is None


def test_steer_btw_opens_a_side_ask_instead_of_queuing_the_directive(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    d = _run_session(tmp_path, "tiny-run-HHHH88")
    process.write_worker_pid(d, os.getpid())
    opened: list[tuple[pathlib.Path, str, tuple[pathlib.Path, ...]]] = []

    def _open_btw(
        session_dir: pathlib.Path, question: str, *, config_paths: tuple[pathlib.Path, ...] = ()
    ) -> tuple[bool, str]:
        opened.append((session_dir, question, config_paths))
        return True, "[agent6] btw side-ask-IIII99 opened"

    monkeypatch.setattr("agent6.ui.btw.open_btw", _open_btw, raising=False)

    cfg = tmp_path / "worker.toml"
    cfg.write_text("", encoding="utf-8")
    assert (
        entry.main(
            ["--config", str(cfg), "steer", "tiny-run-HHHH88", "/btw is the migration safe?"]
        )
        == 0
    )
    assert opened == [(d, "is the migration safe?", (cfg,))]
    assert "btw side-ask-IIII99 opened" in capsys.readouterr().out
    assert not ipc_steer.steer_request_pending(d)
    assert ipc_steer.take_steer_answer(d) is None


def test_steer_stop_is_the_one_stop(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 steer ID /stop` is `agent6 stop ID`, not a steer text for the model."""
    from agent6.app import stop

    calls: list[pathlib.Path] = []

    def _fake(session_dir: pathlib.Path, *, after_turn: bool = False) -> stop.StopOutcome:
        calls.append(session_dir)
        return stop.StopOutcome(session_dir.name, True, "stopped", f"{session_dir.name} stopped")

    monkeypatch.setattr(app_stop, "stop_session", _fake)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    d = _run_session(tmp_path, "tiny-run-BBBB22")
    process.write_worker_pid(d, os.getpid())
    assert entry.main(["steer", "tiny-run", "/stop"]) == 0
    assert calls == [d] and "tiny-run-BBBB22 stopped" in capsys.readouterr().out
    assert not ipc_steer.steer_request_pending(d)


def test_steer_reports_an_unknown_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    assert entry.main(["steer", "nonesuch", "hello"]) == 2
    assert "ERROR" in capsys.readouterr().err


def test_steer_notes_an_unanswered_prompt_park(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A steer to a run parked on an approval says so instead of implying delivery."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    d = _run_session(tmp_path, "tiny-run-CCCC33")
    process.write_worker_pid(d, os.getpid())
    events = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {
            "type": "approval.prompt",
            "id": "approval-1",
            "prompt": "Allow fetch: x",
            "ts": "2026-08-24T00:00:00+00:00",
        },
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")

    assert entry.main(["steer", "tiny-run-CCCC33", "hello"]) == 0
    out = capsys.readouterr().out
    assert "the session is waiting (approval" in out
    assert "agent6 attach tiny-run-CCCC33" in out


def test_steer_names_the_answer_verb_for_a_question(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 answer` answers a question from any front-end.

    Its terminal prompt reads the answer file too; naming it for an approval sent the operator
    straight to a refusal.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    d = _run_session(tmp_path, "tiny-run-DDDD44")
    process.write_worker_pid(d, os.getpid())
    events = [
        {"type": "session.start", "mode": "run", "user_task": "t"},
        {
            "type": "question.prompt",
            "id": "question-1",
            "questions": [{"question": "Which port?"}],
            "ts": "2026-08-24T00:00:00+00:00",
        },
    ]
    (d / "logs.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")

    # No away-mode and no front-end: the run's own terminal prompt reads the
    # answer file, so the verb delivers there too.
    assert entry.main(["steer", "tiny-run-DDDD44", "hello"]) == 0
    out = capsys.readouterr().out
    assert "the session is waiting (question" in out
    assert "agent6 answer tiny-run-DDDD44" in out

    # Detached on "wait": the same verb.
    ipc_approvals.set_away_mode(d, "wait")
    assert entry.main(["steer", "tiny-run-DDDD44", "hello"]) == 0
    assert "agent6 answer tiny-run-DDDD44" in capsys.readouterr().out


def test_steer_refuses_a_view_only_word(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`agent6 steer ID /shells` is refused: a view acts on it, and a script has no view."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    d = _run_session(tmp_path, "tiny-run-AAAA11")
    process.write_worker_pid(d, os.getpid())

    assert entry.main(["steer", "tiny-run", "/shells"]) == 2
    err = capsys.readouterr().err
    assert "acts on a view of the session" in err
    # The surfaces that own a composer or menu, not the transcript reader `agent6 attach`.
    assert "pause menu" in err
    assert "agent6 attach" not in err
    assert not ipc_steer.steer_request_pending(d)


@pytest.mark.parametrize(
    ("line", "why"),
    [
        ("/pin", "pin needs an instruction"),
        ("/now /pin ", "pin needs an instruction"),
        ("/parallel", "/parallel needs a task"),
        ("/parallel 0 -- X", "must be >= 1"),
        ("/parallel 2 fix it", 'starts 2 children on "fix it"'),
        ("/parallel badmodel -- X", "badmodel"),
        ("/parallel nosuch/m -- X", "nosuch"),
        ("/parallel local/typo -- X", "unknown model 'local/typo'"),
        ("/review --nosuch", "/review accepts one ref"),
    ],
)
def test_a_directive_the_run_would_refuse_is_refused_before_it_is_queued(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    line: str,
    why: str,
) -> None:
    """Each read `steer queued` with exit 0, and the run's own log held the refusal."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    d = _run_session(tmp_path, "tiny-run-AAAA11")
    process.write_worker_pid(d, os.getpid())
    config = paths.repo_config_path(tmp_path)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        '[providers.local]\nbackend = "openai"\nauth_style = "none"\n'
        'base_url = "http://127.0.0.1:9/v1"\n[models.default]\nmodel = "local/known"\n',
        encoding="utf-8",
    )

    def listed(*_args: object, **_kwargs: object) -> list[str]:
        return ["known"]

    monkeypatch.setattr(cache, "cached_models", listed)
    monkeypatch.setattr(cache, "fetch_models_live", listed)

    assert entry.main(["steer", "tiny-run", line]) == 2
    shown = capsys.readouterr()
    assert shown.err.startswith("REFUSING: ") and why in shown.err
    assert shown.out == ""
    # The terminal UI and the web submit through this one owner.
    did, said = directive_actions.submit_composer_line(d, line)
    assert not did and why in said
    assert not ipc_steer.steer_request_pending(d)

    assert entry.main(["steer", "tiny-run", "/parallel local/known -- X"]) == 0
    assert ipc_steer.take_steer_answer(d) == "/parallel local/known -- X"


OWN = {"type": "question.prompt", "id": "question-1", "questions": [{"question": "Which DB?"}]}
APPROVAL = {"type": "approval.prompt", "id": "approval-1", "prompt": "Allow run_command: ls"}
TURN = {"type": "model.call", "actor": "worker"}


@pytest.mark.parametrize(
    ("rows", "waits_on", "how"),
    [
        ([{**OWN, "call_id": 4, "wait": True}], "question", "answer"),
        # A child's question names no call of its parent, which takes turns beside it.
        ([{**OWN, "wait": True}, TURN], "", ""),
        ([{**APPROVAL, "answers": ["yes", "no"]}], "approval", "attach"),
    ],
    ids=["own-question", "childs-question", "approval"],
)
def test_steer_notes_only_the_wait_that_holds_the_steer(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    rows: list[dict[str, object]],
    waits_on: str,
    how: str,
) -> None:
    """A parent that takes turns beside its child's question had the note, and read the steer."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / ".state"))
    monkeypatch.chdir(tmp_path)
    session = _run_session(tmp_path, "tiny-run-CCCC33")
    start = {"type": "session.start", "mode": "run", "user_task": "t"}
    lines = [json.dumps({"ts": time.time(), **row}) + "\n" for row in (start, *rows)]
    (session / "logs.jsonl").write_text("".join(lines), encoding="utf-8")
    process.write_worker_pid(session, os.getpid())
    assert listing.summarize_session_dir(session).status == "waiting"

    assert entry.main(["steer", session.name, "use the staging host"]) == 0
    notes = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("note: ")]
    if not waits_on:
        assert notes == []
        return
    (note,) = notes
    assert note.startswith(f"note: the session is waiting ({waits_on}")
    assert note.endswith(
        "what you sent stays queued until that is answered: agent6 " + how + " " + session.name
    )


@pytest.mark.parametrize(
    ("line", "queued"),
    [
        ("/metric", False),
        ("/model", False),
        ("/btw why?", False),
        ("abort", False),
        ("/now abort", False),
        ("/stop root-p1-l1", False),
        ("/metric off", True),
        ("/task x", True),
        ("/standing g", True),
        ("/stop bg2", True),
        ("/stop root-p3-l1", True),
        ("use the staging host", True),
        ("/now use the staging host", True),
    ],
)
def test_steer_says_that_a_line_stays_queued_only_when_it_does(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    line: str,
    queued: bool,
) -> None:
    """`/metric` printed its value, and then that what was sent stays queued."""
    monkeypatch.chdir(tmp_path)
    root = stop_env.family(tmp_path)
    asked = {
        "type": "question.prompt",
        "id": "question-1",
        "call_id": 1,
        "questions": [{"question": "Which host?"}],
    }
    with (root / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"ts": time.time(), **asked}) + "\n")
    assert listing.summarize_session_dir(root).status == "waiting"

    def opened(*_args: object, **_kwargs: object) -> tuple[bool, str]:
        return True, "opened a side ask"

    monkeypatch.setattr(directive_actions.btw, "open_btw", opened)
    assert entry.main(["steer", root.name, line]) == 0, capsys.readouterr().err
    assert ("\nnote: the session is waiting (question" in capsys.readouterr().out) is queued


def test_steer_tells_a_running_child_from_a_queued_one_whose_id_goes_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The stop of `-l1` counted as queued, because the stop of the queued `-l10` still waited."""
    monkeypatch.chdir(tmp_path)
    root = stop_env.family(tmp_path)
    stop_env.queue(root, "root-p1-l10")
    questions = [{"question": "Which host?"}]
    asked = {"type": "question.prompt", "id": "q1", "call_id": 1, "questions": questions}
    with (root / "logs.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"ts": time.time(), **asked}) + "\n")

    def queued(typed: str) -> bool:
        assert entry.main(["steer", root.name, f"/stop {typed}"]) == 0, capsys.readouterr().err
        return "stays queued until that is answered" in capsys.readouterr().out

    assert queued("root-p1-l10")
    assert not queued("root-p1-l1")
    assert queued("root-p3")  # a prefix of the other queued child
