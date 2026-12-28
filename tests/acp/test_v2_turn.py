# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The prompt turn as a v2 editor hears it: an answer at insertion, then the session's state."""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import os
import pathlib
import threading
import time
from collections.abc import Callable
from typing import Any, override

import pytest

from agent6 import paths
from agent6.app import resume, resume_record, run, stop
from agent6.app.session import setup as session_setup
from agent6.sessions import (
    attachments,
    event_log,
    ipc_requests,
    ipc_steer,
    journal,
    journal_operator,
)
from agent6.sessions import layout as sessions_layout
from agent6.ui.acp import model, prompt, rpc, runner
from agent6.ui.acp import server as acp_server
from agent6.ui.acp import session as acp_session
from tests.acp import schema_check, test_runner, test_session_lifecycle
from tests.unit import test_operator_images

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
        _take_steers(saved.session_dir, sink)
        sink.emit(journal.SessionStop(reason="finish_session", last_turn=1, execution_id="e1"))
        return 0

    return _run


def _take_steers(session_dir: pathlib.Path, sink: event_log.EventSink) -> None:
    """Read each queued steer as the loop does: into the slot, then into the conversation."""
    while ipc_steer.promote_queued_steer(session_dir) or ipc_steer.steer_request_pending(
        session_dir
    ):
        text = ipc_steer.take_steer_answer(session_dir) or ""
        named = ipc_steer.take_steer_message_id(session_dir)
        ipc_steer.clear_steer_request(session_dir)
        sink.emit(journal_operator.SteerInjected(chars=len(text), text=text, message_id=named))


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


@dataclasses.dataclass(frozen=True, slots=True)
class _Execution:
    """What a stubbed execution found as it began.

    Attributes:
        run_id: Its run.
        text: Its words: a new run's task, or the steer of a resume.
        resumed: Whether it resumed the run.
        waiting: The steers in the run's queue, oldest first.
    """

    run_id: str
    text: str
    resumed: bool
    waiting: tuple[ipc_steer.QueuedSteer, ...]


class _Executions:
    """Stand in for `run_task` and `resume_task`.

    A held one waits for `end`, and then ends as a cancelled one does: a run at work, a resume
    in its setup, with its own steer unread. The others read their steers and finish at once.

    Attributes:
        begun: The executions, in order.
        started: Released as each held one begins to wait.
        end: Lets one held execution go.
    """

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        cwd: pathlib.Path,
        *,
        held: tuple[int, ...] = (0,),
        snapshot: bool = False,
    ) -> None:
        self.begun: list[_Execution] = []
        self.started, self.end = threading.Semaphore(0), threading.Semaphore(0)
        self._cwd, self._held, self._snapshot = cwd, held, snapshot
        monkeypatch.setattr(run, "run_task", self._run)
        monkeypatch.setattr(resume, "resume_task", self._resume)

    def layout(self, run_id: str) -> sessions_layout.SessionLayout:
        return sessions_layout.SessionLayout(paths.state_dir(self._cwd), run_id)

    def queued(self, run_id: str) -> list[str]:
        """Return the text of each steer in a run's queue."""
        return [entry.text for entry in ipc_steer.queued_steers(self.layout(run_id).session_dir)]

    def _run(self, _config: object, text: str, **kw: Any) -> int:
        row = journal.SessionStart(user_task=text, mode="run", execution_id=kw["execution_id"])
        holds, sink = self._begin(kw["session_id"], text, kw["frontend"], resumed=False)
        sink.emit(row)
        if holds:
            self._hold()
            # The loop moves its oldest steer into the slot each time it looks for one.
            ipc_steer.promote_queued_steer(sink.path.parent)
        return 130 if holds else self._finish(sink, row.execution_id)

    def _resume(self, _layers: object, session_id: str, **kw: Any) -> int:
        steer: str = kw["steer"]
        row = journal.SessionResume(
            session_id=session_id,
            user_task="",
            steer=steer,
            mode="run",
            turn=1,
            messages=1,
            execution_id=kw["execution_id"],
        )
        holds, sink = self._begin(session_id, steer, kw["frontend"], resumed=True)
        resume_record.queue_resume_steer(
            self.layout(session_id), steer, allow_task=False, reporter=kw["reporter"]
        )
        if holds:
            self._hold()
        sink.emit(row)
        return 130 if holds else self._finish(sink, row.execution_id)

    def _begin(
        self, run_id: str, text: str, frontend: Any, *, resumed: bool
    ) -> tuple[bool, event_log.EventSink]:
        saved = self.layout(run_id)
        saved.ensure()
        waiting = ipc_steer.queued_steers(saved.session_dir)
        self.begun.append(_Execution(run_id, text, resumed, waiting))
        saved.manifest_path.write_text('{"version": 0, "mode": "run"}')
        if self._snapshot:
            (saved.session_dir / "loop_state.json").write_text("{}")
        frontend.worker_registered()
        return len(self.begun) - 1 in self._held, event_log.EventSink(saved.logs_path)

    def _hold(self) -> None:
        self.started.release()
        assert self.end.acquire(timeout=10.0)

    def _finish(self, sink: event_log.EventSink, execution_id: str) -> int:
        _take_steers(sink.path.parent, sink)
        stopped = journal.SessionStop(
            reason="finish_session", last_turn=1, execution_id=execution_id
        )
        sink.emit(stopped)
        return 0


def _send(
    wire: _Wire, session_id: str, text: str, req_id: int, *images: dict[str, str]
) -> list[Frame]:
    """Send a prompt and return the frames up to its reply, which names its message."""
    blocks = [{"type": "text", "text": text}, *images]
    params = {"sessionId": session_id, "prompt": blocks}
    wire.send(id=req_id, method="session/prompt", params=params)
    frames = wire.collect(lambda f: f.get("id") == req_id)
    assert frames[-1]["result"]["messageId"]
    return frames


def _cancel(wire: _Wire, session_id: str) -> list[Frame]:
    """Cancel, and return the frames up to the reply that shows the cancel was served."""
    wire.send(method="session/cancel", params={"sessionId": session_id})
    return _fence(wire)


def _fence(wire: _Wire) -> list[Frame]:
    """Return the frames up to the reply of a request, which is served after those before it."""
    wire.send(id="fence", method="session/list", params={})
    return wire.collect(lambda f: f.get("id") == "fence")


def _texts(frames: list[Frame], kind: str) -> list[str]:
    """Return the text of each message update of one kind."""
    return [
        update["content"][0]["text"].strip()
        for frame in frames
        if frame.get("method") == "session/update"
        and (update := frame["params"]["update"])["sessionUpdate"] == kind
    ]


def _message_ids(frames: list[Frame]) -> dict[int, str]:
    """Return the message id each prompt's reply named, by request; each is answered once."""
    replies = [f for f in frames if isinstance(f.get("id"), int)]
    ids = {f["id"]: str(f["result"]["messageId"]) for f in replies}
    assert len(ids) == len(replies), "a prompt was answered twice"
    return ids


def _settled(wire: _Wire, session_id: str) -> None:
    """Wait until the session's worker is gone, so nothing can start by itself after it."""
    assert wire.server.sessions is not None
    worker = wire.server.sessions.get({"sessionId": session_id}).thread
    assert worker is not None
    worker.join(timeout=5.0)
    assert not worker.is_alive()


_WENT_ON = [("running", None), ("idle", "cancelled"), ("running", None), ("idle", "end_turn")]


@pytest.mark.parametrize("snapshot", [False, True], ids=["no-resume-point", "resume-point"])
@pytest.mark.parametrize("after", [("then this",), ("then this", "and this")], ids=["one", "two"])
def test_a_prompt_that_waits_when_a_cancelled_run_ends_starts_the_next_run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    after: tuple[str, ...],
    snapshot: bool,
) -> None:
    """Sent after `session/cancel` and before `idle`, it got its `messageId` and never ran."""
    cwd = test_runner._repo(tmp_path)
    executions = _Executions(monkeypatch, cwd, snapshot=snapshot)
    wire = _Wire()
    try:
        session = wire.new_session(cwd)
        frames = _send(wire, session, "the long one", 3) + _cancel(wire, session)
        for req_id, text in enumerate(after, start=4):
            frames += _send(wire, session, text, req_id)
        executions.end.release()
        frames += wire.collect(_idle(session)) + wire.collect(_idle(session))
    finally:
        executions.end.release()
        wire.close()
    assert _states(frames, session) == _WENT_ON
    assert _texts(frames, "user_message") == ["the long one", *after], "each is shown once"
    ids = _message_ids(frames)
    _first, second = executions.begun
    waiting = [(entry.text, entry.message_id) for entry in second.waiting]
    sent = [(text, ids[req_id]) for req_id, text in enumerate(after, start=4)]
    told = f"[agent6] run {session} left no resume point; this prompt starts a new run"
    if snapshot:
        assert (second.run_id, second.text, second.resumed) == (session, after[-1], True)
        assert waiting == sent[:-1], "the resumed run reads the earlier one first"
        assert told not in _texts(frames, "agent_message")
    else:
        assert (second.run_id == session, second.text, second.resumed) == (False, after[0], False)
        assert waiting == sent[1:], "the later one follows the one that started the run"
        assert _texts(frames, "agent_message").count(told) == 1


def test_a_waiting_prompts_image_is_stored_in_the_run_that_takes_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A queue entry names an image by its digest, in the attachments of its own run."""
    cwd = test_runner._repo(tmp_path)
    executions = _Executions(monkeypatch, cwd)
    raw = test_operator_images.png(7)
    data = base64.b64encode(raw).decode("ascii")
    wire = _Wire()
    try:
        session = wire.new_session(cwd)
        _send(wire, session, "the long one", 3)
        _cancel(wire, session)
        _send(wire, session, "then this", 4)
        image = {"type": "image", "mimeType": "image/png", "data": data}
        _send(wire, session, "and match this", 5, image)
        executions.end.release()
        wire.collect(_idle(session))
        wire.collect(_idle(session))
    finally:
        executions.end.release()
        wire.close()
    second = executions.begun[1]
    (entry,) = second.waiting
    (ref,) = entry.images
    assert second.run_id != session and entry.text == f"and match this\n\n[{ref.label()}]"
    assert attachments.load(executions.layout(second.run_id).session_dir, ref).data == raw


@pytest.mark.parametrize("snapshot", [False, True], ids=["no-resume-point", "resume-point"])
def test_a_cancel_ends_what_was_sent_before_it_and_not_what_comes_after(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, snapshot: bool
) -> None:
    """The one `idle` with `cancelled` was false of a prompt that still waited in the queue."""
    cwd = test_runner._repo(tmp_path)
    executions = _Executions(monkeypatch, cwd, snapshot=snapshot)
    wire = _Wire()
    try:
        session = wire.new_session(cwd)
        frames = _send(wire, session, "the long one", 3)
        frames += _send(wire, session, "no longer this", 4)
        # Another surface's steer is no prompt of this editor.
        entry = ipc_steer.QueuedSteer(text="from the web")
        assert ipc_steer.queue_steer(executions.layout(session).session_dir, entry)
        frames += _cancel(wire, session) + _send(wire, session, "but this", 5)
        executions.end.release()
        frames += wire.collect(_idle(session)) + wire.collect(_idle(session))
    finally:
        executions.end.release()
        wire.close()
    assert _states(frames, session) == _WENT_ON
    assert len(_message_ids(frames)) == 3
    _first, second = executions.begun
    assert (second.text, second.resumed) == ("but this", snapshot)
    shown = ["the long one", "no longer this", "but this"]
    if snapshot:
        assert second.waiting == (entry,), "the web's steer stayed, and the resumed run reads it"
        assert _texts(frames, "user_message") == [*shown, entry.text]
    else:
        assert second.waiting == () and executions.queued(session) == [entry.text]
        assert _texts(frames, "user_message") == shown


def test_a_prompt_sent_before_a_cancel_never_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run that the next prompt resumed read it first, though the editor read `cancelled`."""
    cwd = test_runner._repo(tmp_path)
    executions = _Executions(monkeypatch, cwd, snapshot=True)
    wire = _Wire()
    try:
        session = wire.new_session(cwd)
        frames = _send(wire, session, "the long one", 3)
        # The run moves the first of them into its slot; the second stays in the inbox.
        frames += _send(wire, session, "no longer this", 4) + _send(wire, session, "nor this", 5)
        frames += _cancel(wire, session)
        executions.end.release()
        frames += wire.collect(_idle(session))
        _settled(wire, session)
        assert len(executions.begun) == 1, "nothing starts by itself"
        assert not executions.queued(session)
        assert not ipc_steer.steer_answer_written(executions.layout(session).session_dir)
        frames += _send(wire, session, "something else", 6) + wire.collect(_idle(session))
    finally:
        executions.end.release()
        wire.close()
    assert _states(frames, session) == _WENT_ON
    assert executions.begun[1] == _Execution(session, "something else", True, ())


@pytest.mark.parametrize("started", [False, True], ids=["before-its-run", "during-its-run"])
def test_a_second_cancel_stops_the_prompt_that_went_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, started: bool
) -> None:
    """It ends the prompt that went on, before or after its run starts, and those behind it."""
    cwd = test_runner._repo(tmp_path)
    executions = _Executions(monkeypatch, cwd, held=(0, 1))
    checked, go = threading.Event(), threading.Event()

    def _check(_session: acp_session.Session, text: str) -> None:
        if text == "then this" and not started:
            checked.set()
            assert go.wait(timeout=10.0)

    wire = _Wire()
    assert wire.server.sessions is not None
    monkeypatch.setattr(wire.server.sessions, "check", _check)
    try:
        session = wire.new_session(cwd)
        frames = _send(wire, session, "the long one", 3) + _cancel(wire, session)
        frames += _send(wire, session, "then this", 4) + _send(wire, session, "and this", 5)
        assert executions.started.acquire(timeout=5.0)
        executions.end.release()
        frames += wire.collect(_idle(session))
        assert executions.started.acquire(timeout=5.0) if started else checked.wait(timeout=5.0)
        frames += _cancel(wire, session)
        go.set()
        executions.end.release()
        frames += wire.collect(_idle(session))
        _settled(wire, session)
    finally:
        go.set()
        executions.end.release(2)
        wire.close()
    assert _states(frames, session) == [("running", None), ("idle", "cancelled")] * 2
    assert [execution.text for execution in executions.begun] == (
        ["the long one", "then this"] if started else ["the long one"]
    )
    assert len(_message_ids(frames)) == 3
    last = executions.begun[-1]
    assert [entry.text for entry in last.waiting] == (["and this"] if started else [])
    assert not executions.queued(session) + executions.queued(last.run_id), "it ended that too"


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("by", ["session/close", "end of input"])
def test_a_closed_conversation_starts_no_waiting_prompt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, by: str, cancelled: bool
) -> None:
    """An editor that left gets no new run; what no cancel has ended stays on disk."""
    cwd = test_runner._repo(tmp_path)
    executions = _Executions(monkeypatch, cwd)
    wire = _Wire()
    sessions = wire.server.sessions
    assert sessions is not None
    ending, cancel = threading.Event(), sessions.cancel

    def _cancelling(current: acp_session.Session, **kw: Any) -> None:
        cancel(current, **kw)
        ending.set()

    session = wire.new_session(cwd)
    current = sessions.get({"sessionId": session})
    try:
        _send(wire, session, "the long one", 3)
        _send(wire, session, "first this", 4)
        if cancelled:
            _cancel(wire, session)
        _send(wire, session, "then this", 5)
        monkeypatch.setattr(sessions, "cancel", _cancelling)
        if by == "session/close":
            wire.send(id=6, method="session/close", params={"sessionId": session})
        else:
            os.close(wire._in_w)
        assert ending.wait(timeout=5.0)
        executions.end.release()
        frames = wire.collect(_idle(session))
        assert current.thread is not None
        current.thread.join(timeout=5.0)
        assert not current.thread.is_alive()
    finally:
        executions.end.release()
        if by == "session/close":
            wire.close()
        else:
            wire._thread.join(timeout=5.0)
    assert _states(frames, session) == [("idle", "cancelled")]
    assert len(executions.begun) == 1
    waiting = ["then this"] if cancelled else ["first this", "then this"]
    assert executions.queued(session) == waiting


def test_a_waiting_prompt_that_no_execution_takes_reports_its_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It was answered long ago, so its `idle` says why; the prompt behind it does not follow."""
    cwd = test_runner._repo(tmp_path)
    executions = _Executions(monkeypatch, cwd)

    def _check(_session: acp_session.Session, text: str) -> None:
        if text == "not this":
            raise rpc.RpcError(rpc.INVALID_PARAMS, "no execution takes it")

    wire = _Wire()
    assert wire.server.sessions is not None
    monkeypatch.setattr(wire.server.sessions, "check", _check)
    try:
        session = wire.new_session(cwd)
        frames = _send(wire, session, "the long one", 3) + _cancel(wire, session)
        frames += _send(wire, session, "not this", 4) + _send(wire, session, "later this", 5)
        executions.end.release()
        frames += wire.collect(_idle(session)) + wire.collect(_idle(session))
        _settled(wire, session)
        assert len(executions.begun) == 1
        refused = frames[-1]["params"]["update"]
        assert _states(frames, session) == [*_WENT_ON[:3], ("idle", "error")]
        assert refused["error"] == {"code": -32602, "message": "no execution takes it"}
        frames += _send(wire, session, "go on", 6) + wire.collect(_idle(session))
    finally:
        executions.end.release()
        wire.close()
    assert len(_message_ids(frames)) == 4
    second = executions.begun[1]
    assert (second.text, [entry.text for entry in second.waiting]) == ("go on", ["later this"])


@pytest.mark.parametrize("by_id", [False, True])
def test_a_prompt_behind_a_cancelled_one_starts_the_run_that_was_never_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, by_id: bool
) -> None:
    """A prompt cancelled in the wait for another session's run left those behind it unrun.

    `$/cancel_request` withdraws one request, so what was sent before it goes on too.
    """
    cwd = test_runner._repo(tmp_path)
    executions = _Executions(monkeypatch, cwd)
    # The held prompt sees its cancel when the first run ends, after every message is served.
    monkeypatch.setattr(runner, "QUEUE_POLL_S", 10.0)
    wire = _Wire()
    try:
        first = wire.new_session(cwd)
        wire.send(id=9, method="session/new", params={"cwd": str(cwd)})
        second = str(wire.recv()["result"]["sessionId"])
        _send(wire, first, "the long one", 3)
        wire.prompt(second, "the held one", req_id=4)
        frames = wire.collect(lambda f: "waiting: session" in json.dumps(f))
        if not by_id:
            frames += _cancel(wire, second)
        frames += _send(wire, second, "then this", 5) + _send(wire, second, "and this", 6)
        if by_id:
            wire.send(method="$/cancel_request", params={"requestId": 4})
            frames += _fence(wire)
        executions.end.release()
        frames += wire.collect(_idle(second)) + wire.collect(_idle(second))
    finally:
        executions.end.release()
        wire.close()
    assert _states(frames, second) == _WENT_ON
    refused = next(f for f in frames if f.get("id") == 4)
    assert refused["error"]["code"] == -32800, "its message was never added"
    last = executions.begun[-1]
    assert (last.run_id, last.text, last.resumed) == (second, "then this", False)
    assert [entry.text for entry in last.waiting] == ["and this"]
    assert "left no resume point" not in json.dumps(frames)


@pytest.mark.parametrize(
    ("version", "by", "read"),
    [
        (1, "session/cancel", ["no longer this"]),
        (1, "$/cancel_request", ["no longer this"]),
        (1, "session/close", ["no longer this"]),
        (2, "session/cancel", []),
        (2, "$/cancel_request", []),
        (2, "session/close", ["no longer this"]),
    ],
)
def test_only_a_v2_cancel_ends_a_follow_up_that_its_run_has_not_read(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    version: int,
    by: str,
    read: list[str],
) -> None:
    """A resume queues its own prompt too, and reads it at its first turn, after its setup.

    A close ends nothing that waits, and v1 keeps what it did: the next run reads it first.
    """
    cwd = test_runner._repo(tmp_path)
    executions = _Executions(monkeypatch, cwd, held=(1,), snapshot=True)
    wire = _Wire() if version == 2 else test_runner._Wire()
    try:
        session = wire.new_session(cwd)

        def until(done: Callable[[Frame], bool]) -> None:
            while not done(wire.recv()):
                pass

        def ended(req_id: int) -> Callable[[Frame], bool]:
            return _idle(session) if version == 2 else lambda f: f.get("id") == req_id

        wire.prompt(session, "the first one", req_id=3)
        until(ended(3))
        wire.prompt(session, "no longer this", req_id=4)
        assert executions.started.acquire(timeout=5.0)
        named = {"requestId": 4} if by == "$/cancel_request" else {"sessionId": session}
        wire.send(method=by, params=named)
        wire.send(id="fence", method="session/list", params={})
        until(lambda f: f.get("id") == "fence")
        executions.end.release()
        until(ended(4))
        assert executions.queued(session) == read
        if by == "session/close":
            wire.send(id=5, method="session/resume", params={"sessionId": session, "cwd": str(cwd)})
            until(lambda f: f.get("id") == 5)
        wire.prompt(session, "something else", req_id=6)
        until(ended(6))
    finally:
        executions.end.release()
        wire.close()
    third = executions.begun[2]
    assert (third.text, [entry.text for entry in third.waiting]) == ("something else", read)


def test_a_withdrawn_follow_up_is_not_read_with_the_prompt_behind_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`$/cancel_request` ends its own prompt alone, which its resume had queued already."""
    cwd = test_runner._repo(tmp_path)
    executions = _Executions(monkeypatch, cwd, held=(1,), snapshot=True)
    wire = _Wire()
    try:
        session = wire.new_session(cwd)
        _send(wire, session, "the first one", 3)
        wire.collect(_idle(session))
        wire.prompt(session, "no longer this", req_id=4)
        assert executions.started.acquire(timeout=5.0)
        frames = _send(wire, session, "but this", 5)
        wire.send(method="$/cancel_request", params={"requestId": 4})
        frames += _fence(wire)
        executions.end.release()
        frames += wire.collect(_idle(session)) + wire.collect(_idle(session))
    finally:
        executions.end.release()
        wire.close()
    assert _states(frames, session) == _WENT_ON
    assert executions.begun[2] == _Execution(session, "but this", True, ())


def test_a_queue_that_cannot_be_written_still_ends_the_cancelled_prompt(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The worker would die before its answer, and the session would stay busy for good."""
    cwd = test_runner._repo(tmp_path)
    executions = _Executions(monkeypatch, cwd)
    withdraw = ipc_steer.withdraw_steer

    def _refusing(_directory: pathlib.Path, _message_id: str) -> bool:
        raise PermissionError("the queue is read-only")

    wire = _Wire()
    try:
        session = wire.new_session(cwd)
        frames = _send(wire, session, "the long one", 3) + _cancel(wire, session)
        frames += _send(wire, session, "then this", 4)
        monkeypatch.setattr(ipc_steer, "withdraw_steer", _refusing)
        executions.end.release()
        frames += wire.collect(_idle(session))
        _settled(wire, session)
        assert "no queued prompt started: the queue is read-only" in capsys.readouterr().err
        assert len(executions.begun) == 1 and executions.queued(session) == ["then this"]
        monkeypatch.setattr(ipc_steer, "withdraw_steer", withdraw)
        frames += _send(wire, session, "go on", 5) + wire.collect(_idle(session))
    finally:
        executions.end.release()
        wire.close()
    assert _states(frames, session) == _WENT_ON
    second = executions.begun[1]
    assert (second.text, [entry.text for entry in second.waiting]) == ("go on", ["then this"])


def test_a_prompt_that_arrives_as_the_run_ends_starts_the_next_execution(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run could end between the look for one and the write into its queue."""
    cwd = test_runner._repo(tmp_path)
    executions = _Executions(monkeypatch, cwd)
    pick = prompt.pick

    def _pick(current: acp_session.Session, state_dir: pathlib.Path, text: str, **kw: Any) -> bool:
        if text == "just then":
            executions.end.release()
            assert current.thread is not None
            current.thread.join(timeout=5.0)
        return pick(current, state_dir, text, **kw)

    monkeypatch.setattr(prompt, "pick", _pick)
    wire = _Wire()
    try:
        session = wire.new_session(cwd)
        _send(wire, session, "the long one", 3)
        _send(wire, session, "just then", 4)
    finally:
        executions.end.release()
        wire.close()
    assert [execution.text for execution in executions.begun] == ["the long one", "just then"]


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


def test_background_is_a_reply_not_a_second_run_or_steer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent6.sessions import ipc, process

    cwd = test_runner._repo(tmp_path)
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr(run, "run_task", _steerable_run(cwd, started, release))
    wire = _Wire()
    try:
        session = wire.new_session(cwd)
        wire.prompt(session, "/background", req_id=3)
        assert "error" in wire.collect(lambda f: f.get("id") == 3)[-1]
        assert not started.is_set()
        wire.prompt(session, "keep going", req_id=4)
        wire.collect(lambda f: f.get("id") == 4)
        assert started.wait(timeout=5.0)
        directory = sessions_layout.SessionLayout(paths.state_dir(cwd), session).session_dir
        process.write_worker_pid(directory, os.getpid(), "e1")
        command = ipc.ForegroundCommand(execution="e1", call_id=1)
        command.publish(directory)
        wire.prompt(session, "/background", req_id=5)
        frames = wire.collect(lambda f: f.get("id") == 5)
        assert "result" in frames[-1] and command.pending(directory)
        assert not ipc_steer.queued_steers(directory) and not ipc.read_stop_request(directory)
        release.set()
        frames += wire.collect(_idle(session))
        assert "Background requested for the running command." in json.dumps(frames)
        assert _states(frames, session) == [("idle", "end_turn")]
        wire.prompt(session, "/background", req_id=6)
        assert "error" in wire.collect(lambda f: f.get("id") == 6)[-1]
    finally:
        release.set()
        wire.close()
