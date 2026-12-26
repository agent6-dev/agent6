# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A plan and an ask start no children, and every form of `/parallel` there is told so."""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any
from unittest import mock

import pytest

from agent6 import child_records, directive
from agent6.sessions import ipc_steer, process
from agent6.ui import directive_actions, parallel_preview, spawn
from agent6.ui.cli import session_prompt, steer_menu
from agent6.ui.web import actions
from tests import launch_env
from tests.unit import test_loop_parent as parents
from tests.unit import test_session_role as roles
from tests.unit.test_driver_change import Endpoint, endpoint  # noqa: F401  # fixture
from tests.unit.test_session_role import repo  # noqa: F401  # fixture

_SAID = {
    "plan": 'a plan session starts no children; agent6 run "/parallel TASK" starts them',
    "ask": 'an ask session starts no children; agent6 run "/parallel TASK" starts them',
}
_FORMS = ["/parallel 2 -- fix it", "/parallel 2 fix it", "/Parallel", "/parallel nosuch -- fix it"]
_CHILD = "[parallel] work dispatch is unavailable in a child; nothing dispatched."


def _finish(request: dict[str, Any]) -> launch_env.Reply:
    tools = {tool["function"]["name"] for tool in request.get("tools", ())}
    planned = {"summary": "Planned.", "plan_markdown": "1. Do it."}
    return ("finish_planning", planned) if "finish_planning" in tools else "Done."


def _start(endpoint: Endpoint, mode: str) -> pathlib.Path:  # noqa: F811
    """Run a plan or an ask to its end, and forget its calls."""
    endpoint.script.append(_finish)
    assert roles.cli(mode, "--session-id", "s-AAAAAA", "Inspect it") == 0
    endpoint.calls.clear()
    return roles.directory("s-AAAAAA", mode)


@pytest.mark.parametrize("text", _FORMS)
@pytest.mark.parametrize("mode", ["plan", "ask"])
def test_a_message_to_an_ended_session_starts_nothing(
    endpoint: Endpoint,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    text: str,
) -> None:
    """An execution started, and the operator read that the session is a child."""
    session_dir = _start(endpoint, mode)
    capsys.readouterr()
    sessions = sorted(session_dir.parent.iterdir())
    for command in ("resume", "fork"):
        assert roles.cli(command, "s-AAAAAA", "--steer", text) == 2
        assert _SAID[mode] in capsys.readouterr().err, command
    if mode == "plan":
        answers = iter([text, "/exit"])
        ended = session_prompt.end_of_session_prompt(
            rc=0, session_id="s-AAAAAA", session_dir=session_dir, ask=lambda _p: next(answers)
        )
        assert ended == 0, "the prompt asks again"
    else:
        endpoint.script.append(_finish)
        lines = iter(["One?", text, "/exit"])
        monkeypatch.setattr("builtins.input", lambda _prompt="": next(lines))
        session_prompt.ask_prompt((), None)
        assert len(endpoint.calls) == 1, "the first question alone"
        endpoint.calls.clear()
        sessions = sorted(session_dir.parent.iterdir())
    assert _SAID[mode] in capsys.readouterr().err
    # The terminal UI and the web resume through this one, whose worker refuses.
    assert spawn.spawn_detached_resume(pathlib.Path.cwd(), "s-AAAAAA", steer=text) == _SAID[mode]
    assert endpoint.calls == []
    assert sorted(session_dir.parent.iterdir()) == sessions, "no fork is left behind"
    shown = parallel_preview.describe(text, pathlib.Path.cwd(), session_dir=session_dir)
    assert shown is not None and (shown.text, shown.ready) == (_SAID[mode], False)


@pytest.mark.parametrize("text", _FORMS)
@pytest.mark.parametrize("mode", ["plan", "ask"])
def test_a_line_to_a_running_session_is_not_queued(
    endpoint: Endpoint,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
    mode: str,
    text: str,
) -> None:
    session_dir = _start(endpoint, mode)
    row = f'{{"type": "session.start", "mode": "{mode}"}}\n'
    (session_dir / "logs.jsonl").write_text(row)
    process.write_worker_pid(session_dir, os.getpid())
    refused = (False, _SAID[mode])
    assert directive_actions.submit_composer_line(session_dir, text) == refused
    assert directive_actions.submit_composer_line(session_dir, f"/now {text}") == refused
    assert actions.steer(pathlib.Path.cwd(), "s-AAAAAA", text) == refused
    capsys.readouterr()
    assert roles.cli("steer", "s-AAAAAA", text) == 2
    assert _SAID[mode] in capsys.readouterr().err
    lines = iter([text, "/continue"])
    assert steer_menu.pause_menu(session_dir, input_fn=lambda _prompt: next(lines)) == ""
    assert _SAID[mode] in capsys.readouterr().out
    assert not ipc_steer.steer_request_pending(session_dir)
    assert not ipc_steer.queued_steers(session_dir)


@pytest.mark.parametrize("text", _FORMS[:2])
@pytest.mark.parametrize("mode", ["plan", "ask"])
def test_the_loop_gives_the_same_reason(
    endpoint: Endpoint,  # noqa: F811
    mode: str,
    text: str,
) -> None:
    """A steer written past every front-end: the model read that the session is a child."""

    def steering(_request: dict[str, Any]) -> launch_env.Reply:
        assert ipc_steer.submit_steer(roles.directory("s-AAAAAA", mode), text)
        return ("read_file", {"path": "."})

    endpoint.script.extend([steering, _finish])
    assert roles.cli(mode, "--session-id", "s-AAAAAA", "Inspect it") == 0
    said = f"[parallel] nothing dispatched: {_SAID[mode]}"
    sent = json.dumps(endpoint.calls[-1]["messages"])
    # The model reads it as a notice of the topic, the operator behind `[parallel]`.
    assert json.dumps(said.removeprefix("[parallel] "))[1:-1] in sent and "in a child" not in sent
    logs = roles.directory("s-AAAAAA", mode) / "logs.jsonl"
    rows = [row for row in json.loads(f"[{','.join(logs.read_text().splitlines())}]")]
    assert [row["text"] for row in rows if row["type"] == "steer.feedback"] == [said]


@pytest.mark.parametrize("text", _FORMS[:2])
def test_a_child_keeps_its_own_reason_for_every_form(tmp_path: pathlib.Path, text: str) -> None:
    """The number form got advice on two lines that dispatch nothing there."""
    repo = tmp_path / "repo"  # noqa: F811
    parents._init_repo(repo)
    spawner = parents._FakeGroupSpawner(repo, "run-x", tmp_path / "wt")
    events = parents._FakeEvents(tmp_path / "run-x" / "logs.jsonl")
    provider = mock.MagicMock()
    provider.call.side_effect = parents._three_reads()
    wf = parents._build_wf(repo, provider, steer_text=text, child_spawner=spawner, events=events)
    wf.parallel.authority = child_records.DispatchAuthority(work=False)
    wf.run("start")
    assert spawner.calls == []
    texts = parents._user_texts(parents._final_messages(provider))
    assert any(_CHILD.removeprefix("[parallel] ") in t for t in texts) and not any(
        "needs `--`" in t for t in texts
    )
    assert [row["text"] for row in events.of("steer.feedback")] == [_CHILD]


def test_a_run_and_a_first_task_read_as_before() -> None:
    for form in _FORMS:
        assert directive.steer_problem(form, "next", "run") == directive.steer_problem(form, "next")
        assert directive.no_children(form, "run") == ""
    assert directive.steer_problem("/parallel 2 fix it", "plan/ask") is None
    assert directive.no_children("see /parallel 2 -- x", "plan") == ""
