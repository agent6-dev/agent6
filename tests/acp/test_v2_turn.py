# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The prompt turn as a v2 editor hears it: an answer at insertion, then the session's state."""

from __future__ import annotations

import io
import json
import pathlib
import threading
import time
from collections.abc import Callable
from typing import Any, override

import pytest

from agent6 import paths
from agent6.app import run, stop
from agent6.app.session import setup as session_setup
from agent6.sessions import event_log, ipc_requests, ipc_steer, journal, journal_operator
from agent6.sessions import layout as sessions_layout
from agent6.ui.acp import model, prompt, rpc, runner
from agent6.ui.acp import server as acp_server
from agent6.ui.acp import session as acp_session
from tests.acp import schema_check, test_runner, test_session_lifecycle

Frame = dict[str, Any]


class _Wire(test_runner._Wire):
    """A live v2 connection."""

    @override
    def new_session(self, cwd: pathlib.Path) -> str:
        info = {"name": "editor", "version": "0"}
        self.send(id=1, method="initialize", params={"protocolVersion": 2, "info": info})
        assert self.recv()["result"]["protocolVersion"] == 2
        self.send(id=2, method="session/new", params={"cwd": str(cwd)})
        return str(self.recv()["result"]["sessionId"])

    def collect(self, done: Callable[[Frame], bool]) -> list[Frame]:
        """Read frames until one satisfies `done`, each update checked against the schema."""
        got: list[Frame] = []
        while not got or not done(got[-1]):
            got.append(self.recv())
            if got[-1].get("method") == "session/update":
                found = schema_check.v2_errors("UpdateSessionNotification", got[-1]["params"])
                assert not found, f"{found}\n{got[-1]}"
        return got


def _states(frames: list[Frame], session_id: str) -> list[tuple[str, str | None]]:
    """Return the session's state updates as (state, stop reason)."""
    return [
        (update["state"], update.get("stopReason"))
        for frame in frames
        if frame.get("method") == "session/update"
        and frame["params"]["sessionId"] == session_id
        and (update := frame["params"]["update"])["sessionUpdate"] == "state_update"
    ]


def _idle(session_id: str) -> Callable[[Frame], bool]:
    def done(frame: Frame) -> bool:
        return _states([frame], session_id)[-1:] not in ([], [("running", None)])

    return done


@pytest.fixture(autouse=True)
def _stubbed(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(stop, "stop_session", test_runner._ignore)
    monkeypatch.setattr(session_setup, "load_session_config", test_runner._loaded)
    monkeypatch.chdir(tmp_path)


def test_a_prompt_that_cannot_start_answers_with_its_error_and_reports_idle(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure before the message is in answers the request; the state still closes the work."""

    def _refusing(*_a: object, **_k: object) -> int:
        raise RuntimeError("no provider")

    monkeypatch.setattr(run, "run_task", _refusing)
    wire = _Wire()
    try:
        session = wire.new_session(test_runner._repo(tmp_path))
        wire.prompt(session, "do the thing")
        frames = wire.collect(lambda f: f.get("id") == 3)
        assert frames[-1]["error"]["code"] == -32603
        assert "no provider" in frames[-1]["error"]["message"]
        assert not [f for f in frames if "user_message" in json.dumps(f)], "nothing was inserted"
        assert _states(frames, session) == [("running", None), ("idle", "error")]
        failure = next(
            f["params"]["update"]
            for f in frames
            if _states([f], session)[-1:] == [("idle", "error")]
        )
        assert failure["error"]["message"] == frames[-1]["error"]["message"]
    finally:
        wire.close()


@pytest.mark.parametrize("by_id", [False, True])
def test_a_prompt_cancelled_before_its_message_is_added_answers_request_cancelled(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, by_id: bool
) -> None:
    """A prompt held behind another session's run is dropped by its cancel with -32800."""
    started, release = threading.Event(), threading.Event()

    def _blocking(*_a: object, **_k: object) -> int:
        started.set()
        release.wait(timeout=10.0)
        return 0

    monkeypatch.setattr(run, "run_task", _blocking)
    wire = _Wire()
    try:
        first = wire.new_session(test_runner._repo(tmp_path))
        wire.send(id=9, method="session/new", params={"cwd": str(tmp_path)})
        second = str(wire.recv()["result"]["sessionId"])
        wire.prompt(first, "the long one", req_id=3)
        assert started.wait(timeout=5.0)
        wire.prompt(second, "the held one", req_id=4)
        if by_id:
            wire.send(method="$/cancel_request", params={"requestId": 4})
        else:
            wire.send(method="session/cancel", params={"sessionId": second})
        frames = wire.collect(lambda f: f.get("id") == 4)
        assert [f["id"] for f in frames if "id" in f] == [4]
        assert frames[-1]["error"]["code"] == -32800
        assert not schema_check.v2_errors("Error", frames[-1]["error"])
        assert _states(frames, second) == [("running", None), ("idle", "cancelled")]
    finally:
        release.set()
        wire.close()


def test_a_close_reports_the_cancelled_work_before_it_answers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v2 orders a close: the work's last state, then the close's reply, then silence."""
    started, release = threading.Event(), threading.Event()

    def _until_cancelled(*_a: object, **_k: object) -> int:
        started.set()
        release.wait(timeout=10.0)
        return 130

    monkeypatch.setattr(run, "run_task", _until_cancelled)
    wire = _Wire()
    try:
        session = wire.new_session(test_runner._repo(tmp_path))
        wire.prompt(session, "do the thing")
        assert started.wait(timeout=5.0)
        wire.send(id=5, method="session/close", params={"sessionId": session})
        time.sleep(0.3)  # the close holds its reply while the run is still stopping
        release.set()
        frames = wire.collect(lambda f: f.get("id") == 5)
        assert frames[-1]["result"] == {}
        assert _states(frames, session)[-1] == ("idle", "cancelled")
        assert [f.get("id") for f in frames if "id" in f] == [3, 5]
        wire.send(id=6, method="session/close", params={"sessionId": session})
        assert wire.collect(lambda f: f.get("id") == 6)[-1]["result"] == {}
    finally:
        release.set()
        wire.close()


def test_a_command_answered_at_once_is_a_turn_of_its_own(tmp_path: pathlib.Path) -> None:
    """Its message is in, the session runs while it is answered, and it ends `end_turn`."""
    cwd = test_session_lifecycle._repo(tmp_path)
    saved = test_session_lifecycle._record(cwd, "quiet-run-AAAAAA", "task", mtime=time.time())
    wire = _Wire()
    try:
        info = {"name": "editor", "version": "0"}
        wire.send(id=1, method="initialize", params={"protocolVersion": 2, "info": info})
        wire.recv()
        resume = {"sessionId": saved.name, "cwd": str(cwd)}
        wire.send(id=2, method="session/resume", params=resume)
        wire.collect(lambda f: f.get("id") == 2)
        command = {"sessionId": saved.name, "prompt": [{"type": "text", "text": "/findings"}]}
        wire.send(id=3, method="session/prompt", params=command | {"idempotencyKey": "k"})
        frames = wire.collect(_idle(saved.name))
        reply = next(f for f in frames if f.get("id") == 3)
        assert not schema_check.v2_errors("PromptResponse", reply["result"])
        bodies = [f["params"]["update"] for f in frames if f.get("method") == "session/update"]
        assert [body["sessionUpdate"] for body in bodies] == [
            "user_message",
            "state_update",
            "agent_message",
            "state_update",
        ]
        assert bodies[0]["messageId"] == reply["result"]["messageId"]
        assert bodies[0]["content"] == [{"type": "text", "text": "/findings"}]
        assert bodies[2]["content"][0]["text"] == "[agent6] No recorded findings.\n"
        assert _states(frames, saved.name) == [("running", None), ("idle", "end_turn")]
        wire.send(id=4, method="session/prompt", params=command | {"idempotencyKey": "k"})
        wire.send(id=5, method="session/list", params={})
        again = wire.collect(lambda f: f.get("id") == 5)
        assert [f.get("id") for f in again] == [4, 5], "the retried command answered twice"
        assert again[0]["result"] == reply["result"]
    finally:
        wire.close()


def test_a_command_answered_during_a_run_leaves_the_runs_state_alone() -> None:
    """An `idle` for the command would end work that is still running."""
    sent: list[model.Update] = []
    ended: list[acp_session.TurnEnd] = []
    current = acp_session.Session(acp_id="s", cwd=pathlib.Path("/x"), execution_live=True)
    from agent6.ui.acp import updates

    turn = prompt.Turn(ended.append, notify=sent.append, message_id="m1")
    prompt.answered(current, turn, "/answer q1 yes", [updates.notice("answered q1: yes")])
    assert not [update for update in sent if isinstance(update, model.StateUpdate)]
    assert ended == ["end_turn"]
    assert sent[0] == model.Message("user", "m1", "/answer q1 yes", prompt=True)


def test_a_prompt_cannot_steer_an_execution_that_has_not_chosen_its_run() -> None:
    """Queued before the run is chosen, the steer could land in a directory no run reads."""
    starting = acp_session.Session(acp_id="s", cwd=pathlib.Path("/x"), execution_live=True)
    with pytest.raises(rpc.RpcError, match="still starting") as refused:
        prompt.steer(starting, pathlib.Path("/state"), "hi", turn=prompt.Turn(lambda _end: None))
    assert refused.value.code == rpc.INTERNAL_ERROR


def test_a_permission_wait_reports_requires_action_then_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = io.BytesIO()
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=out, protocol_version=2)
    bridge = runner.RunBridge(server=server)

    def _answer(_method: str, _params: Frame, **_kw: object) -> Frame:
        server.notify_raw({"asked": True})
        return {"outcome": {"outcome": "selected", "optionId": "0"}}

    monkeypatch.setattr(server, "request", _answer)
    current = acp_session.Session(acp_id="s", cwd=pathlib.Path("/x"), session_id="run-x")
    chosen = bridge.ask(current, runner.Announced(), "Go on?", ("yes", "no"), None, None)
    assert chosen == "yes"
    frames = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [f.get("params", {}).get("update", f) for f in frames] == [
        {"sessionUpdate": "state_update", "state": "requires_action"},
        {"asked": True},
        {"sessionUpdate": "state_update", "state": "running"},
    ]


def _steerable_run(
    cwd: pathlib.Path, started: threading.Event, release: threading.Event
) -> Callable[..., int]:
    """Return a run that journals its start, waits, then takes its queued steers and ends."""

    def _run(*_a: object, **kw: Any) -> int:
        saved = sessions_layout.SessionLayout(paths.state_dir(cwd), kw["session_id"])
        saved.session_dir.mkdir(parents=True, exist_ok=True)
        sink = event_log.EventSink(saved.logs_path)
        sink.emit(journal.SessionStart(user_task=str(_a[1]), mode="run", execution_id="e1"))
        started.set()
        release.wait(timeout=10.0)
        while ipc_steer.promote_queued_steer(saved.session_dir) or ipc_steer.steer_request_pending(
            saved.session_dir
        ):
            text = ipc_steer.take_steer_answer(saved.session_dir) or ""
            named = ipc_steer.take_steer_message_id(saved.session_dir)
            ipc_steer.clear_steer_request(saved.session_dir)
            sink.emit(journal_operator.SteerInjected(chars=len(text), text=text, message_id=named))
        sink.emit(journal.SessionStop(reason="finish_session", last_turn=1, execution_id="e1"))
        return 0

    return _run


def test_a_prompt_during_a_run_joins_the_steer_queue_and_is_answered_at_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v2 takes the prompt v1 refused as busy: it is in the conversation once it is queued."""
    cwd = test_runner._repo(tmp_path)
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr(run, "run_task", _steerable_run(cwd, started, release))
    wire = _Wire()
    try:
        session = wire.new_session(cwd)
        wire.prompt(session, "the long one", req_id=3)
        wire.collect(lambda f: f.get("id") == 3)
        assert started.wait(timeout=5.0)
        wire.send(method="$/cancel_request", params={"requestId": 3})
        wire.prompt(session, "also this", req_id=4)
        during = wire.collect(lambda f: f.get("id") == 4)
        message_id = during[-1]["result"]["messageId"]
        session_dir = sessions_layout.SessionLayout(paths.state_dir(cwd), session).session_dir
        (queued,) = ipc_steer.queued_steers(session_dir)
        assert (queued.text, queued.message_id) == ("also this", message_id)
        wire.prompt(session, "/compact now", req_id=5)
        during += wire.collect(lambda f: f.get("id") == 5)
        refused = during[-1]["error"]
        assert refused["code"] == -32602 and "composer" in refused["message"]
        wire.prompt(session, "/statsu", req_id=7)
        during += wire.collect(lambda f: f.get("id") == 7)
        unknown = during[-1]["error"]
        assert unknown["code"] == -32602 and unknown["message"].startswith("/statsu is neither")
        wire.prompt(session, "abort", req_id=6)
        during += wire.collect(lambda f: f.get("id") == 6)
        assert [entry.text for entry in ipc_steer.queued_steers(session_dir)][1:] == ["Task: abort"]
        release.set()
        during += wire.collect(_idle(session))
        said = [
            (update["messageId"], update["content"][0]["text"])
            for frame in during
            if frame.get("method") == "session/update"
            and (update := frame["params"]["update"])["sessionUpdate"] == "user_message"
        ]
        texts = [text for _id, text in said]
        assert texts == ["the long one", "also this", "Task: abort"], "the journal's echo was sent"
        assert said[1][0] == message_id
        assert _states(during, session) == [("idle", "end_turn")]
    finally:
        release.set()
        wire.close()


def test_a_pick_typed_during_a_run_is_a_request_and_no_message(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/model small` during a run went to the model as an instruction, or was refused."""
    cwd = test_runner._repo(tmp_path)
    (tmp_path / "over.toml").write_text(
        '[providers.local]\nbackend = "openai"\nbase_url = "http://127.0.0.1:9"\n'
        'auth_style = "none"\n'
        '[models.default]\nmodel = "local/base"\n[models.small]\nmodel = "local/small"\n'
    )
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr(run, "run_task", _steerable_run(cwd, started, release))
    wire = _Wire(config_paths=(tmp_path / "over.toml",))
    try:
        session = wire.new_session(cwd)
        wire.prompt(session, "the long one", req_id=3)
        wire.collect(lambda f: f.get("id") == 3)
        assert started.wait(timeout=5.0)
        session_dir = sessions_layout.SessionLayout(paths.state_dir(cwd), session).session_dir
        (session_dir / "manifest.json").write_text('{"version": 0, "mode": "run"}')
        frames: list[Frame] = []
        for req_id, line in enumerate(("/model small", "/Effort high"), start=4):
            wire.prompt(session, line, req_id=req_id)
            frames += wire.collect(lambda f, wanted=req_id: f.get("id") == wanted)
            assert frames[-1]["result"]["messageId"]
        assert ipc_requests.take_driver_pick(session_dir) == ipc_requests.DriverPick(
            "small", "high", ("model small", "effort high")
        )
        for req_id, (line, why) in enumerate(
            (
                (
                    "/model high:small",
                    "'high:small': /model takes a role or provider/model;"
                    " set the effort with /effort",
                ),
                (
                    "/effort hi",
                    "'hi': /effort takes auto, off, low, medium, high, xhigh or max",
                ),
                (
                    "/preset quick",
                    "/preset is not available over ACP, which has no preset option: set"
                    " agent6.preset in the config, or run"
                    f" agent6 resume {session} --preset quick",
                ),
            ),
            start=6,
        ):
            wire.prompt(session, line, req_id=req_id)
            frames += wire.collect(lambda f, wanted=req_id: f.get("id") == wanted)
            assert frames[-1]["error"] == {"code": -32602, "message": why}
        assert ipc_requests.take_driver_pick(session_dir) is None
        assert not ipc_steer.queued_steers(session_dir)
        release.set()
        frames += wire.collect(_idle(session))
        said = [
            update["content"][0]["text"].strip()
            for frame in frames
            if frame.get("method") == "session/update"
            and (update := frame["params"]["update"])["sessionUpdate"] == "agent_message"
        ]
        assert said[:2] == [
            "[agent6] model small: applies before the next model call",
            "[agent6] effort high: applies before the next model call",
        ]
        assert _states(frames, session) == [("idle", "end_turn")]
    finally:
        release.set()
        wire.close()


def test_cancelling_one_retry_leaves_the_other_request_live(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd = test_runner._repo(tmp_path)
    started, release = threading.Event(), threading.Event()

    def held(*_a: object, **_kw: object) -> int:
        started.set()
        release.wait(timeout=10)
        return 0

    monkeypatch.setattr(run, "run_task", held)
    wire = _Wire()
    try:
        session = wire.new_session(cwd)
        params = {
            "sessionId": session,
            "prompt": [{"type": "text", "text": "go"}],
            "idempotencyKey": "k",
        }
        wire.send(id=3, method="session/prompt", params=params)
        assert started.wait(timeout=5)
        wire.send(id="retry", method="session/prompt", params=params)
        wire.send(method="$/cancel_request", params={"requestId": "retry"})
        wire.send(id=4, method="session/list", params={})
        frames = wire.collect(lambda f: f.get("id") == 4)
        assert [f["id"] for f in frames if "id" in f] == ["retry", 4]
        assert frames[-2]["error"]["code"] == -32800
        release.set()
        rest = wire.collect(lambda f: f.get("id") == 3)
        assert [f["id"] for f in rest if "id" in f] == [3]
        assert "messageId" in rest[-1]["result"]
    finally:
        release.set()
        wire.close()


def test_a_retry_shares_the_answer_of_the_prompt_it_repeats(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second request with the key of a prompt still held starts nothing of its own."""
    started, release = threading.Event(), threading.Event()
    runs: list[object] = []

    def _blocking(*_a: object, **_k: object) -> int:
        runs.append(_a)
        started.set()
        release.wait(timeout=10.0)
        return 0

    monkeypatch.setattr(run, "run_task", _blocking)
    wire = _Wire()
    try:
        first = wire.new_session(test_runner._repo(tmp_path))
        wire.send(id=9, method="session/new", params={"cwd": str(tmp_path)})
        second = str(wire.recv()["result"]["sessionId"])
        wire.prompt(first, "the long one", req_id=3)
        assert started.wait(timeout=5.0)
        held = {"sessionId": second, "prompt": [{"type": "text", "text": "held"}]}
        wire.send(id=4, method="session/prompt", params=held | {"idempotencyKey": "k"})
        wire.send(id=5, method="session/prompt", params=held | {"idempotencyKey": "k"})
        wire.send(method="session/cancel", params={"sessionId": second})
        frames = wire.collect(lambda f: f.get("id") == 5)
        answers = {f["id"]: f["error"]["code"] for f in frames if "id" in f}
        assert answers == {4: -32800, 5: -32800}
        assert len(runs) == 1, "the retry started a run of its own"
    finally:
        release.set()
        wire.close()


def test_a_refused_prompt_leaves_its_key_unused_and_a_malformed_key_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error means the message was not added, so the same key may be sent again."""
    attempts: list[object] = []

    def _refusing(*_a: object, **_k: object) -> int:
        attempts.append(_a)
        raise RuntimeError("no provider")

    monkeypatch.setattr(run, "run_task", _refusing)
    wire = _Wire()
    try:
        session = wire.new_session(test_runner._repo(tmp_path))
        prompt = {"sessionId": session, "prompt": [{"type": "text", "text": "go"}]}
        for req_id in (3, 4):
            wire.send(id=req_id, method="session/prompt", params=prompt | {"idempotencyKey": "k"})
            failed = wire.collect(lambda f, req_id=req_id: f.get("id") == req_id)[-1]
            assert failed["error"]["code"] == -32603
        assert len(attempts) == 2
        for req_id, key in ((5, ""), (6, "k" * 256), (7, 7)):
            wire.send(id=req_id, method="session/prompt", params=prompt | {"idempotencyKey": key})
            refused = wire.collect(lambda f, req_id=req_id: f.get("id") == req_id)[-1]
            assert refused["error"]["code"] == -32602
            assert "idempotencyKey" in refused["error"]["message"]
        assert len(attempts) == 2
    finally:
        wire.close()


def test_a_keyed_prompt_is_found_again_in_the_journal_and_in_the_steer_queue(
    tmp_path: pathlib.Path,
) -> None:
    """A restart leaves the journal and the queue: either names the message a retry repeats."""
    cwd = test_session_lifecycle._repo(tmp_path)
    saved = test_session_lifecycle._record(cwd, "kept-run-AAAAAA", "task", mtime=time.time())
    sink = event_log.EventSink(saved / "logs.jsonl")
    sink.emit(journal_operator.SteerInjected(chars=2, text="hi", message_id="a" * 32))
    ipc_steer.submit_steer(saved, "queued", message_id="b" * 32)
    opened = acp_session.Session(acp_id=saved.name, cwd=cwd, session_id=saved.name)
    assert prompt.holds(opened, paths.state_dir, "a" * 32)
    assert prompt.holds(opened, paths.state_dir, "b" * 32)
    assert not prompt.holds(opened, paths.state_dir, "c" * 32)
    ipc_steer.promote_queued_steer(saved)
    assert prompt.holds(opened, paths.state_dir, "b" * 32), (
        "promoted to the slot, it is still waiting"
    )


def test_a_retry_is_answered_after_the_first_request_faulted(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Left registered, the faulted prompt took its retry in and never answered either."""

    def _no_thread(*_a: object, **_k: object) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(acp_session.Sessions, "start_execution", _no_thread)
    wire = _Wire()
    try:
        session = wire.new_session(test_runner._repo(tmp_path))
        keyed = {"sessionId": session, "prompt": [{"type": "text", "text": "go"}]}
        for req_id in (3, 4):
            wire.send(id=req_id, method="session/prompt", params=keyed | {"idempotencyKey": "k"})
            answer = wire.collect(lambda f, req_id=req_id: f.get("id") == req_id)[-1]
            assert "can't start new thread" in answer["error"]["message"]
    finally:
        wire.close()
