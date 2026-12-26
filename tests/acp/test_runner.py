# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""One ACP prompt becoming one agent6 run, driven over a real connection."""

from __future__ import annotations

import io
import json
import os
import pathlib
import select
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from agent6 import kinds as agent6_kinds
from agent6 import paths
from agent6.app import execution, resume, run, stop
from agent6.app import reporter as app_reporter
from agent6.app.session import setup as session_setup
from agent6.config import layer_data, validation
from agent6.config import model as config_model
from agent6.sessions import id, journal, journal_model, journal_tools
from agent6.sessions import layout as sessions_layout
from agent6.tools import operator_prompts
from agent6.ui.acp import rpc, runner, stream, updates
from agent6.ui.acp import server as acp_server
from agent6.ui.acp import session as session_mod
from agent6.vcs.git import command as git_command
from agent6.viewmodel import tail as viewmodel_tail
from agent6.viewmodel.session import log as session_log
from tests import launch_env

_KEYLESS = (
    '[providers.local]\nbackend = "openai"\nauth_style = "none"\n'
    '[models.default]\nmodel = "local/x"\n'
)


class _Wire:
    """A live connection: messages in one pipe, replies out the other."""

    def __init__(self, *, config_paths: tuple[pathlib.Path, ...] = ()) -> None:
        self._in_r, self._in_w = os.pipe()
        self._out_r, self._out_w = os.pipe()
        self.server = acp_server.ACPServer(
            stdin=os.fdopen(self._in_r, "rb"),
            stdout=os.fdopen(self._out_w, "wb"),
        )
        self.server.sessions = runner.RunBridge(
            server=self.server, config_paths=config_paths
        ).sessions()
        # Unbuffered, so `select` telling us nothing is waiting is the truth.
        self._reader = os.fdopen(self._out_r, "rb", buffering=0)
        self._thread = threading.Thread(target=self.server.serve, daemon=True)
        self._thread.start()

    def send(self, **message: Any) -> None:
        os.write(self._in_w, json.dumps({"jsonrpc": "2.0", **message}).encode() + b"\n")

    def recv(self, timeout: float = 5.0) -> dict[str, Any]:
        if not select.select([self._out_r], [], [], timeout)[0]:
            raise AssertionError("the editor got nothing back")
        return json.loads(self._reader.readline())

    def until(self, method: str, timeout: float = 5.0) -> dict[str, Any]:
        for _ in range(50):
            message = self.recv(timeout=timeout)
            if message.get("method") == method or method == "":
                return message
        raise AssertionError(f"no {method} arrived")

    def close(self) -> None:
        os.close(self._in_w)
        self._thread.join(timeout=5.0)

    def new_session(self, cwd: pathlib.Path) -> str:
        self.send(
            id=1,
            method="initialize",
            params={"protocolVersion": 1, "clientCapabilities": {}},
        )
        self.recv()
        return self.open(cwd, req_id=2)

    def open(self, cwd: pathlib.Path, *, req_id: int) -> str:
        """Open a session and return its id, once its commands have followed the reply."""
        self.send(id=req_id, method="session/new", params={"cwd": str(cwd)})
        session_id = str(self.recv()["result"]["sessionId"])
        assert self.recv()["params"]["update"]["sessionUpdate"] == "available_commands_update"
        return session_id

    def prompt(self, session_id: str, text: str, *, req_id: int = 3) -> None:
        self.send(
            id=req_id,
            method="session/prompt",
            params={"sessionId": session_id, "prompt": [{"type": "text", "text": text}]},
        )


def _ignore(
    path: pathlib.Path,
    *,
    after_turn: bool = False,
    request_only: bool = False,
    execution: str | None = None,
) -> stop.StopOutcome:
    """A cancel whose requests landed (nothing here reads the session dir)."""
    return stop.StopOutcome(path.name, True, "requested", f"{path.name} stop requested")


def _repo(path: pathlib.Path, *, configured: bool = True) -> pathlib.Path:
    """Give session tests a git repository and, by default, a keyless model."""
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    if configured:
        cfg = paths.repo_config_path(path)
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(_KEYLESS)
    return path


def _loaded(*_a: object, **_k: object) -> layer_data.EffectiveConfig:
    """The loader's result for a test that stubs `run_task`: the real type, unconfigured."""
    return layer_data.EffectiveConfig(config=config_model.Config(), sources={}, layers=())


@pytest.mark.parametrize("resuming", [False, True])
def test_prompt_uses_session_cwd_without_moving_the_process(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, resuming: bool
) -> None:
    """Two sessions keep their own cwd while the connection's process stays put."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    seen: list[object] = []

    def execute(*_args: object, **kwargs: object) -> int:
        seen.append(kwargs.get("cwd"))
        assert pathlib.Path.cwd() == tmp_path
        return 0

    monkeypatch.setattr(run, "run_task", execute)
    monkeypatch.setattr(resume, "resume_task", execute)
    bridge = _bridge({})
    for name in ("one", "two"):
        cwd = _repo(tmp_path / name)
        session = session_mod.Session(acp_id=name, session_id=name, cwd=cwd)
        bridge._run(session, "task", resuming=resuming, started_at=time.time())
        assert pathlib.Path.cwd() == tmp_path
    assert seen == [tmp_path / "one", tmp_path / "two"]


def test_the_reporter_never_writes_to_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    """Stdout IS the protocol stream.

    One status line on it desynchronises the connection irrecoverably, and no editor recovers from
    that. The same line reaches the editor as agent6's own prose, marked once.
    """
    wire = io.BytesIO()
    said: list[str] = []
    reporter = runner.forwarding_reporter(
        acp_server.ACPServer(stdin=io.BytesIO(), stdout=wire), "s", said
    )
    reporter.out("a status line")
    reporter.note("a note")
    captured = capsys.readouterr()
    assert captured.out == "", "the wire must carry nothing but JSON-RPC"
    assert "a status line" in captured.err and "[agent6] a note" in captured.err
    texts = [
        json.loads(line)["params"]["update"]["content"]["text"]
        for line in wire.getvalue().decode().splitlines()
    ]
    assert texts == ["[agent6] a status line\n", "[agent6] a note\n"]  # each ends its line
    assert said == ["a status line", "[agent6] a note"]


def test_a_cancel_reaches_the_run_it_names(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancel addresses its run with an immediate request, without waiting or signalling."""
    stopped: list[pathlib.Path] = []
    how: list[tuple[bool, bool]] = []

    def _record(
        path: pathlib.Path,
        *,
        after_turn: bool = False,
        request_only: bool = False,
        execution: str | None = None,
    ) -> stop.StopOutcome:
        stopped.append(path)
        how.append((after_turn, request_only))
        return _ignore(path)

    monkeypatch.setattr(stop, "stop_session", _record)
    monkeypatch.chdir(tmp_path)

    started, release = threading.Event(), threading.Event()

    def _blocking_run(*_a: object, **kw: object) -> int:
        from agent6 import paths

        directory = (
            paths.state_dir(pathlib.Path(str(kw["cwd"])))
            / "sessions"
            / "runs"
            / str(kw["session_id"])
        )
        directory.mkdir(parents=True, exist_ok=True)
        started.set()
        release.wait(timeout=5.0)
        return 0

    monkeypatch.setattr(run, "run_task", _blocking_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)

    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        wire.prompt(session_id, "do the thing")
        assert started.wait(timeout=5.0), "the run never started"
        wire.send(method="session/cancel", params={"sessionId": session_id})
        for _ in range(100):
            if stopped:
                break
            threading.Event().wait(0.05)
        assert stopped, "the stop marker never reached a session directory"
        assert stopped[0].parent.name == "runs", stopped[0]
        assert stopped[0].name, "the run id was empty, so the cancel addressed nothing"
        assert how == [(False, True)]
    finally:
        release.set()
        wire.close()


def test_a_cancelled_execution_says_so(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stop, "stop_session", _ignore)
    monkeypatch.chdir(tmp_path)
    started, release = threading.Event(), threading.Event()

    def _blocking_run(*_a: object, **kw: object) -> int:
        started.set()
        release.wait(timeout=5.0)
        return 0

    monkeypatch.setattr(run, "run_task", _blocking_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        wire.prompt(session_id, "do the thing")
        assert started.wait(timeout=5.0)
        wire.send(method="session/cancel", params={"sessionId": session_id})
        release.set()
        answer = wire.until("")
        assert answer["result"]["stopReason"] == "cancelled"
    finally:
        release.set()
        wire.close()


def test_a_prompt_records_its_run_under_the_conversations_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`session/new` reserves the run id, so the id an editor keeps names the run it can resume."""
    monkeypatch.chdir(tmp_path)
    minted: list[str] = []

    def _recording_run(*_a: object, **kw: object) -> int:
        minted.append(str(kw["session_id"]))
        return 0

    monkeypatch.setattr(run, "run_task", _recording_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        wire.prompt(session_id, "do the thing")
        reply = wire.until("")
        while "result" not in reply and "error" not in reply:
            reply = wire.until("")
        assert reply.get("result") == {"stopReason": "end_turn"}
        assert minted == [session_id]
        assert sessions_layout.SessionLayout(paths.state_dir(tmp_path), session_id)
    finally:
        wire.close()


def test_the_runs_journal_streams_out_as_session_update(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tail is the whole live view; without it the editor sees nothing until the answer."""
    monkeypatch.chdir(tmp_path)
    recorded = pathlib.Path(__file__).parent.parent / "unit" / "data" / "golden_session_logs.jsonl"

    def _writing_run(*_a: object, **kw: object) -> int:
        session_id = kw["session_id"]
        assert isinstance(session_id, str)
        layout = sessions_layout.SessionLayout(
            state_dir=paths.state_dir(tmp_path), session_id=session_id
        )
        layout.session_dir.mkdir(parents=True, exist_ok=True)
        layout.logs_path.write_bytes(recorded.read_bytes())
        return 0

    monkeypatch.setattr(run, "run_task", _writing_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        wire.prompt(session_id, "do the thing")
        seen: list[str] = []
        for _ in range(40):
            message = wire.recv()
            if message.get("method") != "session/update":
                continue
            assert message["params"]["sessionId"] == session_id
            seen.append(json.dumps(message["params"]["update"]))
            if any("Session passed" in body for body in seen):
                break
        assert any("Let me read the file." in body for body in seen), "no thinking reached it"
        assert any('"tool_call"' in body for body in seen), "no tool call reached it"
        assert any("Session passed" in body for body in seen), "the ending never reached it"
    finally:
        wire.close()


def test_a_fault_after_the_journal_opened_still_reaches_the_editor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A fault between the journal's first line and its session.stop is reported in words."""
    from agent6 import paths

    monkeypatch.chdir(tmp_path)

    def _dies_mid_run(*_a: object, session_id: str = "", **_kw: object) -> int:
        layout = sessions_layout.SessionLayout(paths.state_dir(tmp_path), session_id)
        layout.ensure()
        layout.logs_path.write_text(
            json.dumps({"type": "session.start", "mode": "run", "user_task": "t"}) + "\n",
            encoding="utf-8",
        )
        raise RuntimeError("the provider client exploded")

    monkeypatch.setattr(run, "run_task", _dies_mid_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        wire.prompt(session_id, "do the thing")
        said = wire.until("session/update")
        while "content" not in said["params"]["update"]:  # the title and the commands, if first
            said = wire.until("session/update")
        text = said["params"]["update"]["content"]["text"]
        assert "the run failed" in text and "exploded" in text, text
        # ACP v1 reports a failed turn as the request's error; `refusal` is a model's.
        error = wire.until("")["error"]
        assert error["code"] == rpc.INTERNAL_ERROR and "exploded" in error["message"], error
    finally:
        wire.close()
    # A bug's traceback reaches stderr, the way the CLI's crash path saves one.
    assert "RuntimeError: the provider client exploded" in capsys.readouterr().err


def test_a_resumes_own_failure_does_not_borrow_a_stale_stop_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An execution's stop reason comes from its own `session.stop`, never an earlier one's.

    `session.start` and `session.resume` never clear `stop_reason`, so an execution that appended
    only a `session.resume` before dying inherited an earlier execution's reason.
    """
    from agent6 import paths

    monkeypatch.chdir(tmp_path)
    session_id = "brave-oak-AAAAAA"
    layout = sessions_layout.SessionLayout(
        paths.state_dir(tmp_path), session_id, subdir=agent6_kinds.session_bucket("run")
    )
    layout.ensure()
    layout.logs_path.write_text(
        "\n".join(
            json.dumps(e)
            for e in [
                {"type": "session.start", "mode": "run", "user_task": "t"},
                {"type": "session.stop", "reason": "max_turns", "verification": "unverified"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (layout.session_dir / "loop_state.json").write_text("{}", encoding="utf-8")

    def _crashes_after_resuming(*_a: object, **_kw: object) -> int:
        with layout.logs_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "session.resume"}) + "\n")
        return 1  # a provider crash this turn, unrelated to any turn cap

    monkeypatch.setattr(resume, "resume_task", _crashes_after_resuming)
    bridge = runner.RunBridge(server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO()))
    session = session_mod.Session(acp_id="s", cwd=tmp_path, session_id=session_id)

    # A stop reason here means the crash borrowed the old execution's max_turns ending.
    with pytest.raises(rpc.RpcError, match=r"the run stopped \(exit 1\)"):
        bridge.run(session, "keep going")


def test_a_fault_after_session_end_still_keeps_its_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finalizer fault after session.stop is reported, not hidden behind the journal's verdict."""
    from agent6.sessions import event_log

    monkeypatch.chdir(tmp_path)

    def _dies_after_end(*_a: object, **kw: Any) -> int:
        layout = sessions_layout.SessionLayout(paths.state_dir(tmp_path), str(kw["session_id"]))
        layout.ensure()
        events = event_log.EventSink(layout.logs_path)
        events.emit(journal.SessionStart(mode="run", user_task="t", execution_id="execution"))
        events.emit(
            journal.SessionStop(
                execution_id="execution",
                reason="finish_session",
                last_turn=1,
                verification="passed",
            )
        )
        raise RuntimeError("the finalizer exploded")

    monkeypatch.setattr(run, "run_task", _dies_after_end)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    out = io.BytesIO()
    bridge = runner.RunBridge(server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=out))
    session = session_mod.Session(acp_id="s", cwd=tmp_path)
    with pytest.raises(rpc.RpcError, match="the run failed: the finalizer exploded"):
        bridge.run(session, "task")
    text = out.getvalue().decode()
    assert "Session passed" in text
    assert "the run failed: the finalizer exploded" in text


def test_a_run_that_cannot_start_says_why(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken config is reported in words, not as a stop reason alone.

    It raises before the run has a journal to carry the reason.
    """
    monkeypatch.chdir(tmp_path)

    def _broken(*_a: object, **_kw: object) -> object:
        raise validation.ConfigError("Config file is not valid TOML (agent6.toml)")

    monkeypatch.setattr(session_setup, "load_session_config", _broken)
    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        wire.prompt(session_id, "do the thing")
        said = wire.until("session/update")
        text = said["params"]["update"]["content"]["text"]
        assert "could not start" in text and "agent6.toml" in text, text
        assert wire.until("")["error"]["code"] == rpc.INTERNAL_ERROR
    finally:
        wire.close()


def _acp_front(*, reply: str | None):
    """The real ACP frontend, with the ask seam captured."""
    from agent6.app import frontend
    from agent6.ui.acp import frontend as acp_frontend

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
        capabilities=frontend.FrontendCapabilities(),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _rid, _flags: "",
    )
    return front, asked


def _bridge(answer: dict[str, Any]) -> runner.RunBridge:
    bridge = runner.RunBridge(server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO()))

    def _answer(*_a: object, **_kw: object) -> dict[str, Any]:
        return answer

    bridge.server.request = _answer  # pyrefly: ignore[method-assign]
    return bridge


def test_an_approval_round_trips_through_the_editor() -> None:
    bridge = _bridge({"outcome": {"outcome": "selected", "optionId": "0"}})
    session = session_mod.Session(acp_id="s", cwd=pathlib.Path("/x"))
    assert (
        bridge.ask(
            session,
            runner.Announced(execution_id="1"),
            "Allow run_command: ls",
            ("allow", "deny"),
            True,
            None,
        )
        == "allow"
    )


@pytest.mark.parametrize(
    "answer",
    [
        {"outcome": {"outcome": "cancelled"}},
        {},
        {"outcome": {"outcome": "selected", "optionId": "99"}},
        {"outcome": {"outcome": "selected"}},
    ],
)
def test_only_an_option_we_offered_is_an_answer(answer: dict[str, Any]) -> None:
    """A timeout, a cancel and an echoed string are all "no answer".

    Treating an unknown string as one would let it become an allow by prefix, and the seam reads a
    None as the cautious answer.
    """
    bridge = _bridge(answer)
    session = session_mod.Session(acp_id="s", cwd=pathlib.Path("/x"))
    assert (
        bridge.ask(
            session,
            runner.Announced(execution_id="1"),
            "Allow run_command: rm -rf /",
            ("allow", "deny"),
            True,
            None,
        )
        is None
    )


def test_an_option_id_has_to_match_the_offered_id_exactly() -> None:
    """`00` is not option `0`: an id the server never issued grants nothing."""
    bridge = _bridge({"outcome": {"outcome": "selected", "optionId": "00"}})
    session = session_mod.Session(acp_id="s", cwd=pathlib.Path("/x"))
    assert (
        bridge.ask(
            session,
            runner.Announced(execution_id="1"),
            "Allow run_command: rm -rf /",
            ("allow", "deny"),
            True,
            None,
        )
        is None
    )


@pytest.mark.parametrize(
    ("standing", "options", "expected"),
    [
        (
            True,
            ("allow", "allow all", "deny", "deny all"),
            [
                ("allow", "allow_once"),
                ("allow all for this session", "allow_always"),
                ("deny", "reject_once"),
                ("deny all for this session", "reject_always"),
            ],
        ),
        (
            True,
            ("allow host", "deny", "deny host", "deny unlisted"),
            [
                ("allow host for this session", "allow_always"),
                ("deny", "reject_once"),
                ("deny host for this session", "reject_always"),
                ("deny unlisted for this session", "reject_always"),
            ],
        ),
        (True, ("unknown",), [("unknown", "allow_once")]),
        (False, ("allow once", "deny"), [("allow once", "allow_once"), ("deny", "reject_once")]),
        (
            None,
            ("allow all", "deny host"),
            [("allow all", "allow_once"), ("deny host", "allow_once")],
        ),
    ],
)
def test_permission_names_show_duration_only_for_standing_answers(
    standing: bool | None,
    options: tuple[str, ...],
    expected: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The editor omitted the duration. The selected index must still return the original text."""
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    bridge = runner.RunBridge(server=server)
    session = session_mod.Session(acp_id="s", cwd=pathlib.Path("/x"))

    def select(method: str, params: dict[str, Any], **_kw: object) -> dict[str, Any]:
        assert method == "session/request_permission"
        assert params["options"] == [
            {"optionId": str(index), "name": name, "kind": kind}
            for index, (name, kind) in enumerate(expected)
        ]
        return {"outcome": {"outcome": "selected", "optionId": str(len(options) - 1)}}

    monkeypatch.setattr(server, "request", select)
    announced = runner.Announced(execution_id="1")
    assert bridge.ask(session, announced, "Choose", options, standing, None) == options[-1]


def test_the_option_kinds_carry_what_the_editor_may_remember() -> None:
    """`allow once` is offered for the fetch tool's off-list host.

    A remembered answer would silently cover a different host.
    """
    assert runner.option_kind("allow once", False) == "allow_once"
    assert runner.option_kind("deny", False) == "reject_once"
    assert runner.option_kind("dark", None) == "allow_once"
    # The model writes the options; keyed on text, one named "allow" read as a remembered grant.
    assert runner.option_kind("allow", None) == "allow_once"
    assert runner.option_kind("allow all", None) == "allow_once"


def test_only_the_standing_answers_are_advertised_as_always() -> None:
    """Each of a scoped approval's four answers carries the kind of what it grants.

    "allow" was advertised as `allow_always` while it granted one call.
    """
    four = ("allow", "allow all", "deny", "deny all")
    kinds = {text: runner.option_kind(text, True) for text in four}
    assert kinds == {
        "allow": "allow_once",
        "allow all": "allow_always",
        "deny": "reject_once",
        "deny all": "reject_always",
    }
    # A prompt with no scope has no standing answer to advertise.
    assert runner.option_kind("allow all", False) == "allow_once"
    # A host's ask names the host on its standing answers, and adds one for every unlisted host.
    host = ("allow host", "deny host", "deny unlisted")
    assert [runner.option_kind(text, True) for text in host] == [
        "allow_always",
        "reject_always",
        "reject_always",
    ]


def test_the_stop_reason_is_one_acp_defines() -> None:
    assert runner.stop_reason(0) == "end_turn"
    assert runner.stop_reason(130) == "cancelled"


@pytest.mark.parametrize("reason", ["max_tokens", "refusal"])
@pytest.mark.parametrize("version", [1, 2])
def test_an_explicit_session_stop_reaches_the_editor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reason: str, version: int
) -> None:
    """Only a final stop names a token limit or a model refusal."""
    from agent6.sessions import event_log

    monkeypatch.chdir(tmp_path)
    cwd = _repo(tmp_path)

    def ended(*_args: object, **kw: Any) -> int:
        layout = sessions_layout.SessionLayout(paths.state_dir(cwd), kw["session_id"])
        layout.ensure()
        sink = event_log.EventSink(layout.logs_path)
        execution_id = kw["execution_id"]
        sink.emit(journal.SessionStart(mode="run", user_task="go", execution_id=execution_id))
        sink.emit(journal.SessionStop(execution_id=execution_id, reason=reason, last_turn=1))
        return 1

    monkeypatch.setattr(run, "run_task", ended)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        wire.send(id=1, method="initialize", params={"protocolVersion": version})
        assert wire.recv()["result"]["protocolVersion"] == version
        wire.send(id=2, method="session/new", params={"cwd": str(cwd)})
        wire.prompt(wire.recv()["result"]["sessionId"], "go")
        while True:
            frame = wire.recv()
            if frame.get("id") == 3:
                if version == 1:
                    assert frame["result"] == {"stopReason": reason}
                    break
                assert "messageId" in frame["result"]
            elif (body := frame["params"]["update"]).get("state") == "idle":
                assert version == 2
                assert body == {
                    "sessionUpdate": "state_update",
                    "state": "idle",
                    "stopReason": reason,
                }
                break
    finally:
        wire.close()
    assert runner.stop_reason(0, stop_reason=reason) == reason
    assert runner.stop_reason(130, stop_reason=reason) == "cancelled"


@pytest.mark.parametrize(
    ("code", "ended", "message"),
    [
        (1, "", "the run stopped (exit 1)"),
        (1, "provider_error", "the run stopped: provider_error (exit 1)"),
        (3, "budget_exhausted", "the run stopped: budget_exhausted (exit 3)"),
        (2, "", "the run stopped (exit 2)"),
    ],
)
def test_a_failed_run_is_an_error_not_a_refusal(code: int, ended: str, message: str) -> None:
    """A failed run answered `refusal`, which ACP v1 keeps for a model that declines the prompt.

    An editor drops a refused prompt from the next one; the failed run's prompt is in its journal.
    """
    with pytest.raises(rpc.RpcError) as failed:
        runner.stop_reason(code, stop_reason=ended)
    assert (failed.value.code, failed.value.message) == (rpc.INTERNAL_ERROR, message)


def test_an_operator_stop_is_cancelled_not_a_refusal() -> None:
    """`agent6 stop` on an editor's execution exited 1, which ACP was told as a refusal."""
    from agent6.app import finalize
    from agent6.harness import loop_snapshot

    stopped = loop_snapshot.SessionResult(
        completed=False, reason="steer_abort", summary="", turns=1, tool_calls=1
    )
    assert runner.stop_reason(finalize.session_exit_code(stopped, harness_gate=True)) == "cancelled"


def test_the_turn_cap_uses_acps_specific_stop_reason() -> None:
    """The turn cap is ACP's `max_turn_requests`, not a refusal."""
    assert runner.stop_reason(1, stop_reason="max_turns") == "max_turn_requests"


def test_a_deliberate_finish_over_a_red_gate_is_end_turn() -> None:
    """Exit 4 is a deliberate finish with the gate not green, not a refusal."""
    assert runner.stop_reason(4) == "end_turn"


def test_an_editor_driven_run_is_not_refused_for_lack_of_a_terminal() -> None:
    """`agent6 acp`'s stdin is the protocol pipe, never a tty.

    The refusal reads the surface's own declaration, not the tty: tested on the tty, the stock
    `run_commands = "ask"` refused every editor-driven run before it started.
    """
    from agent6.app import preflight
    from agent6.config import model as config_model

    cfg = config_model.Config.model_validate({"sandbox": {"run_commands": "ask"}})
    caps = acp_server.capabilities_from({})  # a client that declared nothing
    assert caps.can_ask is True, "every ACP client must answer session/request_permission"
    assert (
        preflight.headless_approval_refusal(
            cfg, isolation="partial", tui_enabled=False, away="", can_ask=caps.can_ask
        )
        is None
    )


def test_a_prompt_cancelled_while_queued_never_starts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs are serialised, so a second prompt can wait minutes for the lock.

    Minting the run id inside the lock left that whole window addressing
    nothing: the cancel wrote no stop marker, the queued prompt then ran to
    completion spending budget and making commits, and the editor was told
    "cancelled" the entire time.
    """
    monkeypatch.setattr(stop, "stop_session", _ignore)
    monkeypatch.chdir(tmp_path)
    ran: list[str] = []
    first_started, release = threading.Event(), threading.Event()

    def _blocking_run(*_a: object, **kw: object) -> int:
        ran.append(str(kw["session_id"]))
        first_started.set()
        release.wait(timeout=5.0)
        return 0

    monkeypatch.setattr(run, "run_task", _blocking_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        first = wire.new_session(_repo(tmp_path))
        second = wire.open(tmp_path, req_id=9)
        wire.prompt(first, "the long one", req_id=3)
        assert first_started.wait(timeout=5.0)
        wire.prompt(second, "the queued one", req_id=4)
        wire.send(method="session/cancel", params={"sessionId": second})
        release.set()
        answers: dict[int, str] = {}
        while len(answers) < 2:
            reply = wire.until("")  # replies, past the queued prompt's own notice
            if "result" in reply:
                answers[reply["id"]] = reply["result"]["stopReason"]
        assert len(ran) == 1, f"the cancelled prompt started anyway: {ran}"
        assert answers[4] == "cancelled", answers
        assert answers[3] == "end_turn", answers
    finally:
        release.set()
        wire.close()


def test_a_session_whose_queued_first_prompt_was_cancelled_takes_a_title(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cancelled prompt recorded no run; the open conversation keeps the title pending."""
    monkeypatch.setattr(stop, "stop_session", _ignore)
    monkeypatch.chdir(tmp_path)
    first_started, release = threading.Event(), threading.Event()

    def _blocking_run(*_a: object, **_kw: object) -> int:
        first_started.set()
        release.wait(timeout=5.0)
        return 0

    monkeypatch.setattr(run, "run_task", _blocking_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        first = wire.new_session(_repo(tmp_path))
        second = wire.open(tmp_path, req_id=9)
        wire.prompt(first, "the long one", req_id=3)
        assert first_started.wait(timeout=5.0)
        wire.prompt(second, "the queued one", req_id=4)
        wire.send(method="session/cancel", params={"sessionId": second})
        release.set()
        answered: set[int] = set()
        while answered != {3, 4}:
            reply = wire.until("")
            if "result" in reply:
                answered.add(reply["id"])
        title = {"sessionId": second, "title": "Renamed"}
        wire.send(id=5, method="session/set_title", params=title)
        assert wire.until("") == {"jsonrpc": "2.0", "id": 5, "result": {"title": "Renamed"}}
        sessions = wire.server.sessions
        assert isinstance(sessions, session_mod.Sessions)
        assert sessions.get({"sessionId": second}).pending_title == "Renamed"
    finally:
        release.set()
        wire.close()


def test_a_session_outside_a_git_repo_is_refused(tmp_path: pathlib.Path) -> None:
    """`cwd` arrives over the wire and becomes what the jail mounts WRITABLE.

    `agent6 run` walls this with the same check; the ACP path was the one
    caller that never ran it, so a client could point a run at any absolute
    path, and `$HOME` on a machine with dotfiles under git would hand the
    model the whole home directory as its workspace.
    """
    wire = _Wire()
    try:
        wire.send(id=1, method="initialize", params={"clientCapabilities": {}})
        wire.recv()
        wire.send(id=2, method="session/new", params={"cwd": str(tmp_path)})
        reply = wire.recv()
        assert "result" not in reply, "a non-repo directory became a workspace"
        assert "not a git repository" in reply["error"]["message"]
    finally:
        wire.close()


def test_each_request_runs_its_git_under_its_own_directorys_git_keys(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a prompt in a repository trusting its hooks, another repository's git ran them too."""
    calls: list[tuple[pathlib.Path, tuple[str, ...]]] = []
    invocation = git_command.invocation

    def recorded(
        cwd: pathlib.Path, args: tuple[str, ...], *rest: Any, **kwargs: Any
    ) -> tuple[tuple[str, ...], dict[str, str]]:
        argv, env = invocation(cwd, args, *rest, **kwargs)
        calls.append((pathlib.Path(cwd).resolve(), argv))
        return argv, env

    with launch_env.scripted_provider() as (url, _requests):
        trusting, other = _repo(tmp_path / "trusting"), _repo(tmp_path / "other")
        for root in (trusting, other):
            seed = ["git", "-C", str(root), "commit", "--allow-empty", "-qm", "seed"]
            subprocess.run(seed, check=True)
        config = paths.repo_config_path(trusting)
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(
            f'[providers.local]\nbackend="openai"\nauth_style="none"\nbase_url="{url}"\n'
            '[models.default]\nmodel="local/m"\n[sandbox]\nisolation="none"\n'
            '[harness.verify]\ncommand=[]\n[review]\nwhen="never"\n'
            "[git]\nrun_repo_hooks=true\nrun_repo_drivers=true\n"
            f'[git.worktree]\nbase_dir="{tmp_path / "clones"}"\n',
            encoding="utf-8",
        )
        wire = _Wire()
        try:
            wire.prompt(wire.new_session(trusting), "task")
            while (message := wire.recv(timeout=60)).get("id") != 3:
                pass
            assert message["result"]["stopReason"] == "end_turn"
            monkeypatch.setattr(git_command, "invocation", recorded)
            wire.open(other, req_id=4)
            wire.send(id=5, method="session/options", params={"cwd": str(trusting)})
            assert "result" in wire.recv()
        finally:
            wire.close()
    hooks_off = {(cwd, "core.hooksPath=/dev/null" in argv) for cwd, argv in calls}
    assert hooks_off == {(trusting.resolve(), False), (other.resolve(), True)}


def test_a_directory_whose_config_does_not_load_is_refused_with_its_error(
    tmp_path: pathlib.Path,
) -> None:
    """`session/new` opened a session in a directory whose `[git]` keys could not be read."""
    root = _repo(tmp_path / "r")
    config = paths.repo_config_path(root)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("[git]\nrun_repo_drivers = 3\n", encoding="utf-8")
    wire = _Wire()
    try:
        wire.send(id=1, method="initialize", params={"clientCapabilities": {}})
        wire.recv()
        wire.send(id=2, method="session/new", params={"cwd": str(root)})
        error = wire.recv()["error"]
        assert error["code"] == rpc.INTERNAL_ERROR
        assert "git.run_repo_drivers: Input should be a valid boolean" in error["message"]
    finally:
        wire.close()


def test_a_relative_or_missing_cwd_is_refused(tmp_path: pathlib.Path) -> None:
    wire = _Wire()
    try:
        wire.send(id=1, method="initialize", params={"clientCapabilities": {}})
        wire.recv()
        for cwd in ("relative/path", None):
            wire.send(id=2, method="session/new", params={"cwd": cwd})
            assert "absolute" in wire.recv()["error"]["message"]
    finally:
        wire.close()


def test_a_refusal_that_never_reached_a_journal_still_says_why(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lifecycle path that returns 2 with its reason on the reporter reaches the editor in words.

    With no session.stop the fold produces no ending.
    """
    monkeypatch.chdir(tmp_path)

    def _refusing_run(*_a: object, **kw: object) -> int:
        reporter = kw["reporter"]
        assert isinstance(reporter, app_reporter.Reporter)
        reporter.err("REFUSING: another writer holds this repository")
        return 2

    monkeypatch.setattr(run, "run_task", _refusing_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        wire.prompt(session_id, "do the thing")
        said = wire.until("session/update")["params"]["update"]["content"]["text"]
        assert "another writer holds this repository" in said
        error = wire.until("")["error"]
        assert error == {"code": rpc.INTERNAL_ERROR, "message": "the run stopped (exit 2)"}
    finally:
        wire.close()


def test_a_closed_editor_stops_waiting_for_answers_it_will_never_get() -> None:
    """A worker parked on an approval after the read loop is gone is released within the grace.

    The read loop is the only thing that delivers a client's answer.
    """
    wire = _Wire()
    answered: list[dict[str, Any]] = []
    asking = threading.Thread(
        target=lambda: answered.append(
            wire.server.request("session/request_permission", {}, timeout_s=30.0)
        ),
        daemon=True,
    )
    asking.start()
    try:
        assert wire.recv()["method"] == "session/request_permission"
    finally:
        wire.close()
    asking.join(timeout=5.0)
    assert answered == [{}], "the worker was left waiting"


def test_a_request_started_after_the_editor_left_returns_at_once() -> None:
    """A permission request registered after the editor is gone is woken, not parked."""
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    server._gone = True
    answered: list[dict[str, Any]] = []
    asking = threading.Thread(
        target=lambda: answered.append(
            server.request("session/request_permission", {}, timeout_s=30.0)
        ),
        daemon=True,
    )
    asking.start()
    asking.join(timeout=1.0)
    assert answered == [{}], "the request waited for an editor already known to be gone"


def test_cancelling_while_permission_is_open_releases_the_execution() -> None:
    """A cancel marker releases the ACP permission wait."""
    bridge = runner.RunBridge(server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO()))
    waiting = threading.Event()

    def _wait(_method: str, _params: dict[str, Any], **kw: Any) -> dict[str, Any]:
        until = kw["until"]
        waiting.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not until():
            time.sleep(0.01)
        return {}

    bridge.server.request = _wait  # pyrefly: ignore[bad-assignment, method-assign]
    session = session_mod.Session(acp_id="s", cwd=pathlib.Path("/x"), execution_live=True)
    answered: list[str | None] = []
    asker = threading.Thread(
        target=lambda: answered.append(
            bridge.ask(
                session, runner.Announced(execution_id="1"), "Theme?", ("dark", "light"), None, None
            )
        ),
        daemon=True,
    )
    asker.start()
    assert waiting.wait(timeout=1.0)
    session.cancelled = True
    asker.join(timeout=1.0)
    assert answered == [None]


def test_a_cancel_ends_an_open_permission_once_its_stop_is_written(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wait ended before the run could read the stop, so 1 cancel in 20 read as a denial."""
    from agent6.sessions import event_log, process

    monkeypatch.chdir(tmp_path)
    answers: list[operator_prompts.ApprovalAnswer] = []
    write_stop = stop.stop_session

    def _late(session_dir: pathlib.Path, **kw: Any) -> stop.StopOutcome:
        time.sleep(0.5)  # past the 0.2 s poll of an open permission
        return write_stop(session_dir, **kw)

    def _gated_run(*_a: object, **kw: Any) -> int:
        layout = sessions_layout.SessionLayout(
            state_dir=paths.state_dir(tmp_path), session_id=str(kw["session_id"])
        )
        process.write_worker_pid(layout.session_dir, os.getpid(), kw["execution_id"], shared=True)
        prompts = operator_prompts.OperatorPrompts(
            approver=kw["frontend"].build_approver(layout.session_dir),
            journal=event_log.EventSink(layout.logs_path).emit,
            session_dir=layout.session_dir,
        )
        answers.append(prompts.approve("Allow run_verify_command: true", scope="command"))
        return 130

    monkeypatch.setattr(stop, "stop_session", _late)
    monkeypatch.setattr(run, "run_task", _gated_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        wire.prompt(session_id, "ask permission")
        wire.until("session/request_permission")
        wire.send(method="session/cancel", params={"sessionId": session_id})
        while (message := wire.recv()).get("id") != 3:
            pass
        assert message["result"]["stopReason"] == "cancelled"
    finally:
        wire.close()
    (answer,) = answers
    assert (answer.approved, answer.stopped) == (False, True)


def test_cancelled_permission_replies_are_ignored_over_stdio(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel answers the prompt before permission, and a stale allow cannot answer the next one."""
    from agent6.sessions import event_log, ipc_approvals

    monkeypatch.chdir(tmp_path)
    answers: list[bool] = []
    session_dirs: list[pathlib.Path] = []

    def _gated_run(*_a: object, **kw: Any) -> int:
        layout = sessions_layout.SessionLayout(
            state_dir=paths.state_dir(tmp_path), session_id=str(kw["session_id"])
        )
        session_dirs.append(layout.session_dir)
        events = event_log.EventSink(layout.logs_path)
        prompts = operator_prompts.OperatorPrompts(
            approver=kw["frontend"].build_approver(layout.session_dir),
            journal=events.emit,
            session_dir=layout.session_dir,
        )
        events.emit(
            journal.SessionStart(
                session_id=layout.session_id,
                mode="run",
                user_task="t",
                execution_id="execution",
            )
        )
        events.emit(
            journal_tools.ToolCall(name="run_command", args_preview={"argv": ["true"]}, call_id=1)
        )
        answers.append(prompts.approve("Allow true?", scope="command", call_id=1).approved)
        events.emit(
            journal_tools.ToolResult(name="run_command", ok=False, summary="denied", call_id=1)
        )
        events.emit(
            journal.SessionStop(
                execution_id="execution",
                reason="operator_stop",
                last_turn=1,
                verification="unverified",
            )
        )
        return 0

    monkeypatch.setattr(run, "run_task", _gated_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        wire.prompt(session_id, "ask permission")
        pending = wire.until("session/request_permission")
        wire.send(method="session/cancel", params={"sessionId": session_id})
        deadline = time.monotonic() + 3.0
        while (message := wire.recv(timeout=max(0.0, deadline - time.monotonic()))).get("id") != 3:
            assert "error" not in message
        assert message["result"]["stopReason"] == "cancelled"
        assert answers == [False]

        wire.prompt(session_id, "ask again", req_id=4)
        current = wire.until("session/request_permission")
        assert current["id"] != pending["id"]
        allow_all = next(o for o in pending["params"]["options"] if o["kind"] == "allow_always")
        wire.send(
            id=pending["id"],
            result={"outcome": {"outcome": "selected", "optionId": allow_all["optionId"]}},
        )
        # A round trip bounds the observation without sleeping for an absent response.
        wire.send(id=5, method="session/new", params={"cwd": str(tmp_path)})
        while (message := wire.recv()).get("id") != 5:
            assert "error" not in message, message
            assert message.get("id") != 4, "the stale answer released the next prompt"
        assert answers == [False]
        assert not any(
            ipc_approvals.session_allow_set(directory, "command") for directory in session_dirs
        )
        wire.send(id=current["id"], result={"outcome": {"outcome": "cancelled"}})
        while (message := wire.recv()).get("id") != 4:
            assert "error" not in message
        assert message["result"]["stopReason"] == "end_turn"
        assert answers == [False, False]
    finally:
        wire.close()


def test_a_permission_reply_cannot_win_over_an_observed_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply waking the waiter after cancellation must not become a standing grant."""
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    cancelled = threading.Event()

    def _reply_after_cancel(message: dict[str, Any]) -> None:
        cancelled.set()
        server._handle(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "result": {"outcome": {"outcome": "selected", "optionId": "1"}},
                }
            ).encode()
        )

    monkeypatch.setattr(server, "notify_raw", _reply_after_cancel)
    assert (
        server.request("session/request_permission", {}, timeout_s=1.0, until=cancelled.is_set)
        == {}
    )


def test_a_question_with_no_buttons_is_not_put_to_the_editor() -> None:
    """ACP v1 carries a question as a permission request, whose options ARE the buttons.

    A free-form `ask_user` has none, so there was nothing to press: it stalled the full 300s timeout
    and then answered "said nothing" anyway, up to eight times in one call, sequentially.
    """
    sent: list[tuple[str, dict[str, Any]]] = []
    bridge = _bridge({"outcome": {"outcome": "cancelled"}})

    def _record(method: str, params: dict[str, Any], **_kw: object) -> dict[str, Any]:
        sent.append((method, params))
        return {}

    bridge.server.request = _record  # pyrefly: ignore[method-assign]
    session = session_mod.Session(acp_id="s", cwd=pathlib.Path("/x"))
    assert (
        bridge.ask(
            session, runner.Announced(execution_id="1"), "What should the theme be?", (), None, None
        )
        is None
    )
    assert sent == [], "an unanswerable prompt was still shown"
    assert (
        bridge.ask(
            session, runner.Announced(execution_id="1"), "Theme?", ("dark", "light"), None, None
        )
        is None
    )
    assert len(sent) == 1, "a question WITH options still goes out"


def test_an_approval_closes_the_tool_call_it_announced() -> None:
    """`toolCall` is required on a permission request, so an ask announces one.

    ACP models a tool call as an entity with a lifecycle, so an editor kept one PENDING entry per
    approval for the life of the session.
    """
    sent: list[dict[str, Any]] = []
    bridge = _bridge({"outcome": {"outcome": "selected", "optionId": "0"}})
    bridge.server.notify_raw = sent.append  # pyrefly: ignore[bad-assignment, method-assign]
    session = session_mod.Session(acp_id="s", cwd=pathlib.Path("/x"))
    assert (
        bridge.ask(
            session,
            runner.Announced(execution_id="1"),
            "Allow run_command: ls",
            ("allow", "deny"),
            True,
            None,
        )
        == "allow"
    )
    closes = [m for m in sent if m["params"]["update"]["sessionUpdate"] == "tool_call_update"]
    assert len(closes) == 1 and closes[0]["params"]["update"]["status"] == "completed"


def test_a_malformed_frame_cannot_answer_an_outstanding_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a frame answering an outstanding request under its own id is that request's answer.

    Any junk carrying the id became the answer, and an unreadable answer denies the command.
    """
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())

    def reply(request: dict[str, Any]) -> None:
        req_id = request["id"]
        assert not server._deliver(req_id, {"id": req_id})
        assert req_id in server._pending, "the slot was consumed by a non-response"
        server.abandon_pending()

    monkeypatch.setattr(server, "notify_raw", reply)
    assert server.request("session/request_permission", {}, timeout_s=3) == {}


def test_the_approval_dialog_is_scrubbed_too() -> None:
    """The permission prompt is scrubbed: it embeds the model's argv and option strings."""
    sent: list[dict[str, Any]] = []
    bridge = _bridge({"outcome": {"outcome": "cancelled"}})

    def _record(_method: str, params: dict[str, Any], **_kw: object) -> dict[str, Any]:
        sent.append(params)
        return {}

    bridge.server.request = _record  # pyrefly: ignore[bad-assignment, method-assign]
    session = session_mod.Session(acp_id="s", cwd=pathlib.Path("/x"))
    bridge.ask(
        session,
        runner.Announced(execution_id="1"),
        "Allow run_command: \x1b]0;PWNED\x07ls",
        ("allow\x1b[2J", "deny"),
        True,
        None,
    )
    wire = json.dumps(sent[0])
    assert "\\u001b" not in wire and "\\u0007" not in wire, wire


def test_the_unsandboxed_gate_is_never_offered_as_remember_me() -> None:
    """docs/security.md documents it as a ONE-TIME gate.

    ACP's `allow_always` is exactly the button that would let one click silence it forever.
    """
    from agent6.config import model as config_model

    front, asked = _acp_front(reply="allow once")
    dangerous = config_model.Config.model_validate(
        {"sandbox": {"isolation": "none", "run_commands": "allow"}}
    )
    assert front.confirm_unconfined_autorun("none", dangerous) is True
    assert asked[-1][2] is False, "the sandbox-off gate must not be a standing approval"


def test_a_cwd_that_does_not_exist_is_refused_by_name(tmp_path: pathlib.Path) -> None:
    """A stale workspace path is the ordinary editor mistake.

    Asking git first meant `subprocess` could not chdir into it, and the FileNotFoundError surfaced
    as `{"code": -32603, "message": "FileNotFoundError"}`, an internal error where a named refusal
    belongs.
    """
    wire = _Wire()
    try:
        wire.send(id=1, method="initialize", params={"clientCapabilities": {}})
        wire.recv()
        wire.send(id=2, method="session/new", params={"cwd": str(tmp_path / "gone")})
        error = wire.recv()["error"]
        assert error["code"] != -32603, error
        assert "not a directory" in error["message"]
    finally:
        wire.close()


def test_a_second_prompt_resumes_the_same_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ACP session is one conversation: the next prompt resumes the run as its steer seed.

    Only a session with no snapshot starts fresh.
    """
    calls: list[tuple[str, str, str]] = []
    monkeypatch.chdir(tmp_path)

    def _state_dir(_cwd: pathlib.Path, **_k: object) -> pathlib.Path:
        return tmp_path / "state"

    def _minted(*_a: object, **_k: object) -> str:
        return "run-AAAA11"

    monkeypatch.setattr(paths, "state_dir", _state_dir)
    monkeypatch.setattr(id, "unused_session_id", _minted)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)

    def _run_task(_config: object, text: str, **kw: Any) -> int:
        calls.append(("run", str(kw["session_id"]), text))
        return 0

    def _resume_task(_config_path: object, session_id: str, **kw: Any) -> int:
        calls.append(("resume", session_id, str(kw["steer"])))
        return 0

    monkeypatch.setattr(run, "run_task", _run_task)
    monkeypatch.setattr(resume, "resume_task", _resume_task)
    bridge = runner.RunBridge(server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO()))
    session = session_mod.Session(acp_id="s", cwd=tmp_path)

    assert bridge.run(session, "first task") == "end_turn"
    assert calls == [("run", "s", "first task")]  # the conversation id is the run id

    # The run left a snapshot: the next prompt continues it, same id.
    layout = session.layout(tmp_path / "state")
    layout.session_dir.mkdir(parents=True, exist_ok=True)
    (layout.session_dir / "loop_state.json").write_text("{}", encoding="utf-8")
    assert bridge.run(session, "and now this") == "end_turn"
    assert calls[1] == ("resume", "s", "and now this")


def test_a_refused_second_prompt_does_not_inherit_the_first_executions_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resume refused before its own session.stop does not report the first execution's end.

    A first execution that hit max_turns made a refused resume report max_turn_requests.
    """
    from agent6.sessions import event_log

    monkeypatch.chdir(tmp_path)

    def _state_dir(_cwd: pathlib.Path, **_k: object) -> pathlib.Path:
        return tmp_path / "state"

    def _minted(*_a: object, **_k: object) -> str:
        return "run-AAAA11"

    monkeypatch.setattr(paths, "state_dir", _state_dir)
    monkeypatch.setattr(id, "unused_session_id", _minted)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)

    def _capped_run(*_a: object, **kw: Any) -> int:
        layout = sessions_layout.SessionLayout(paths.state_dir(tmp_path), str(kw["session_id"]))
        layout.ensure()
        events = event_log.EventSink(layout.logs_path)
        events.emit(journal.SessionStart(mode="run", user_task="t", execution_id="execution"))
        events.emit(
            journal.SessionStop(
                execution_id="execution",
                reason="max_turns",
                last_turn=1,
                verification="unverified",
            )
        )
        (layout.session_dir / "loop_state.json").write_text("{}", encoding="utf-8")
        return 1

    def _refused_resume(*_a: object, **_k: object) -> int:
        return 2

    monkeypatch.setattr(run, "run_task", _capped_run)
    monkeypatch.setattr(resume, "resume_task", _refused_resume)
    bridge = runner.RunBridge(server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO()))
    session = session_mod.Session(acp_id="s", cwd=tmp_path)

    assert bridge.run(session, "first task") == "max_turn_requests"
    with pytest.raises(rpc.RpcError, match=r"the run stopped \(exit 2\)"):
        bridge.run(session, "and now this")


def test_a_fault_on_a_resume_still_reaches_the_editor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The previous execution's session.stop must not hide a fault in the resume's preflight."""
    monkeypatch.chdir(tmp_path)

    def _state_dir(_cwd: pathlib.Path, **_k: object) -> pathlib.Path:
        return tmp_path / "state"

    def _minted(*_a: object, **_k: object) -> str:
        return "run-AAAA11"

    def _ended_run(_config: object, text: str, **kw: Any) -> int:
        layout = sessions_layout.SessionLayout(tmp_path / "state", str(kw["session_id"]))
        layout.ensure()
        layout.logs_path.write_text(
            json.dumps({"type": "session.start", "mode": "run", "user_task": text})
            + "\n"
            + json.dumps(
                {"type": "session.stop", "reason": "finish_session", "verification": "passed"}
            )
            + "\n",
            encoding="utf-8",
        )
        (layout.session_dir / "loop_state.json").write_text("{}", encoding="utf-8")
        return 0

    def _dies_in_preflight(_config_path: object, session_id: str, **kw: Any) -> int:
        raise RuntimeError("the resume preflight exploded")

    monkeypatch.setattr(paths, "state_dir", _state_dir)
    monkeypatch.setattr(id, "unused_session_id", _minted)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    monkeypatch.setattr(run, "run_task", _ended_run)
    monkeypatch.setattr(resume, "resume_task", _dies_in_preflight)
    out = io.BytesIO()
    bridge = runner.RunBridge(server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=out))
    session = session_mod.Session(acp_id="s", cwd=tmp_path)
    assert bridge.run(session, "first task") == "end_turn"
    with pytest.raises(rpc.RpcError, match="the resume preflight exploded"):
        bridge.run(session, "and now this")
    said = out.getvalue().decode()
    assert "the run failed: the resume preflight exploded" in said, said


def _journal_types(layout: sessions_layout.SessionLayout) -> list[str]:
    return [
        json.loads(line)["type"]
        for line in layout.logs_path.read_text(encoding="utf-8").splitlines()
    ]


def test_a_gated_call_reads_pending_on_the_wire(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call blocked on an approval reads pending under its own id until the answer lands.

    The journaled prompt and answer pair is what lets the fold say so on every surface.
    """
    from agent6.sessions import event_log

    monkeypatch.chdir(tmp_path)
    layouts: list[sessions_layout.SessionLayout] = []

    def _gated_run(*_a: object, **kw: Any) -> int:
        layout = sessions_layout.SessionLayout(
            state_dir=paths.state_dir(tmp_path), session_id=str(kw["session_id"])
        )
        layouts.append(layout)
        layout.session_dir.mkdir(parents=True, exist_ok=True)
        events = event_log.EventSink(layout.logs_path)
        prompts = operator_prompts.OperatorPrompts(  # built before the loop, as the execution does
            approver=kw["frontend"].build_approver(layout.session_dir),
            journal=events.emit,
            session_dir=layout.session_dir,
        )
        events.emit(
            journal.SessionStart(
                session_id=layout.session_id,
                mode="run",
                user_task="t",
                execution_id="execution",
            )
        )
        events.emit(
            journal_tools.ToolCall(name="run_command", args_preview={"argv": ["ls"]}, call_id=1)
        )
        approved = prompts.approve("Allow run_command: ls", scope="command", call_id=1).approved
        events.emit(
            journal_tools.ToolResult(name="run_command", ok=approved, summary="ok", call_id=1)
        )
        events.emit(
            journal.SessionStop(
                execution_id="execution",
                reason="finish_session",
                last_turn=1,
                verification="passed",
            )
        )
        return 0

    monkeypatch.setattr(run, "run_task", _gated_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        wire.prompt(session_id, "do the thing")
        seen: list[tuple[str, str]] = []  # (toolCallId, status), in wire order
        announced: list[str] = []  # the `tool_call` announcements' ids
        asked: dict[str, Any] | None = None
        announced_before_ask: list[str] = []
        for _ in range(60):
            message = wire.recv()
            if message.get("method") == "session/request_permission":
                asked = message["params"]["toolCall"]
                announced_before_ask = list(announced)
                wire.send(
                    id=message["id"],
                    result={"outcome": {"outcome": "selected", "optionId": "0"}},
                )
            elif message.get("method") == "session/update":
                update = message["params"]["update"]
                if update["sessionUpdate"] == "tool_call":
                    announced.append(update["toolCallId"])
                if "toolCallId" in update:
                    seen.append((update["toolCallId"], update["status"]))
            elif "result" in message:
                assert message["result"]["stopReason"] == "end_turn"
                break
        assert asked is not None, "the editor was never asked"
        assert announced == [asked["toolCallId"]], (
            f"the request must name the one call it gates: {announced} vs {asked['toolCallId']}"
        )
        assert announced_before_ask, "the request reached the editor before the call it gates"
        assert [s for _, s in seen] == ["in_progress", "pending", "in_progress", "completed"]
        assert {i for i, _ in seen} == {announced[0]}, "an update addressed another call"
        types = _journal_types(layouts[0])
        assert "approval.prompt" in types and "approval.answer" in types
    finally:
        wire.close()


def test_a_request_waits_for_the_announcement_only_while_the_tail_reads() -> None:
    """The wait ends on the announcement, the tail's close or a cancel, never on a clock."""
    import time

    announced = runner.Announced(execution_id="1")
    abandoned = threading.Event()
    returned: list[float] = []

    def _wait() -> None:
        started = time.monotonic()
        announced.wait_for("run-x:1:1", abandoned=abandoned.is_set)
        returned.append(time.monotonic() - started)

    waiter = threading.Thread(target=_wait, daemon=True)
    waiter.start()
    waiter.join(timeout=2.5)
    assert waiter.is_alive(), f"the wait ended on its own after {returned}"
    announced.add("run-x:1:1")
    waiter.join(timeout=5.0)
    assert returned, "the announcement did not release the wait"

    closing = runner.Announced(execution_id="1")
    closer = threading.Thread(
        target=lambda: closing.wait_for("run-x:1:2", abandoned=lambda: False), daemon=True
    )
    closer.start()
    closing.close()
    closer.join(timeout=5.0)
    assert not closer.is_alive(), "a closed register must release every wait"

    cancelled = runner.Announced(execution_id="1")
    quitter = threading.Thread(
        target=lambda: cancelled.wait_for("run-x:1:3", abandoned=abandoned.is_set), daemon=True
    )
    quitter.start()
    abandoned.set()
    quitter.join(timeout=5.0)
    assert not quitter.is_alive(), "a cancelled execution must release the wait"


def test_an_answer_from_another_route_ends_the_wait_for_the_announcement() -> None:
    """The wait for the gated call's announcement ignored an answer filed by another surface."""
    bridge = _bridge({})
    session = session_mod.Session(acp_id="s", cwd=pathlib.Path("/x"))
    asked: list[str | None] = []
    asking = threading.Thread(
        target=lambda: asked.append(
            bridge.ask(
                session,
                runner.Announced(execution_id="1"),
                "Allow run_command: ls",
                ("allow", "deny"),
                True,
                7,
                lambda: True,
            )
        ),
        daemon=True,
    )
    asking.start()
    asking.join(timeout=5.0)
    assert asked == [None]


def test_a_request_nobody_answered_hands_the_session_back_to_the_run() -> None:
    """The editor's state stays `running` after a timeout, not `requires_action`."""
    bridge = runner.RunBridge(server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO()))
    states: list[str] = []

    def _silent(*_a: object, **_kw: object) -> dict[str, Any]:
        raise TimeoutError

    def _update(acp_session_id: str, update: object) -> None:
        assert acp_session_id == "s"
        states.append(getattr(update, "state", ""))

    bridge.server.request = _silent  # pyrefly: ignore[method-assign]
    bridge.server.update = _update  # pyrefly: ignore[method-assign]
    session = session_mod.Session(acp_id="s", cwd=pathlib.Path("/x"))
    with pytest.raises(TimeoutError):
        bridge.ask(session, runner.Announced(execution_id="1"), "Go?", ("yes", "no"), None, None)
    assert [s for s in states if s] == ["requires_action", "running"]


def test_a_tool_call_id_is_unique_across_a_runs_executions(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tool call id carries the execution, since a resumed dispatcher restarts its ids at 1."""
    from agent6.sessions import event_log

    monkeypatch.chdir(tmp_path)

    def _layout(session_id: str) -> sessions_layout.SessionLayout:
        return sessions_layout.SessionLayout(
            state_dir=paths.state_dir(tmp_path), session_id=session_id
        )

    def _run_task(*_a: object, **kw: Any) -> int:
        layout = _layout(str(kw["session_id"]))
        layout.session_dir.mkdir(parents=True, exist_ok=True)
        events = event_log.EventSink(layout.logs_path)
        events.emit(
            journal.SessionStart(
                session_id=layout.session_id,
                mode="run",
                user_task="t",
                execution_id="execution",
            )
        )
        events.emit(
            journal_tools.ToolCall(name="run_command", args_preview={"argv": ["ls"]}, call_id=1)
        )
        events.emit(journal_tools.ToolResult(name="run_command", ok=False, summary="no", call_id=1))
        events.emit(
            journal.SessionStop(
                execution_id="execution",
                reason="finish_session",
                last_turn=1,
                verification="passed",
            )
        )
        (layout.session_dir / "loop_state.json").write_text("{}", encoding="utf-8")
        return 0

    def _resume_task(_config_path: object, session_id: str, **_kw: Any) -> int:
        events = event_log.EventSink(_layout(session_id).logs_path)
        events.emit(
            journal.SessionResume(
                session_id=session_id,
                mode="run",
                turn=2,
                user_task="t",
                steer="",
                messages=1,
                execution_id="resumed",
            )
        )
        events.emit(
            journal_tools.ToolCall(name="run_command", args_preview={"argv": ["ls"]}, call_id=1)
        )
        events.emit(journal_tools.ToolResult(name="run_command", ok=True, summary="ok", call_id=1))
        events.emit(
            journal.SessionStop(
                execution_id="execution",
                reason="finish_session",
                last_turn=2,
                verification="passed",
            )
        )
        return 0

    monkeypatch.setattr(run, "run_task", _run_task)
    monkeypatch.setattr(resume, "resume_task", _resume_task)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        announced: list[str] = []
        for req_id in (3, 4):
            wire.prompt(session_id, "do the thing", req_id=req_id)
            for _ in range(60):
                message = wire.recv()
                if message.get("method") == "session/update":
                    update = message["params"]["update"]
                    if update["sessionUpdate"] == "tool_call":
                        announced.append(update["toolCallId"])
                elif message.get("id") == req_id:
                    break
        assert len(announced) == 2, announced
        assert announced[0] != announced[1], f"execution 2's first call reused {announced[0]}"
    finally:
        wire.close()


def test_a_late_tail_keeps_its_own_execution(tmp_path: pathlib.Path) -> None:
    """A tail outliving its execution's join keeps its number; the next one does not restamp it."""
    import time

    from agent6.sessions import event_log

    sent: list[dict[str, Any]] = []
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    server.notify_raw = sent.append  # pyrefly: ignore[bad-assignment, method-assign]
    bridge = runner.RunBridge(server=server)
    session = session_mod.Session(acp_id="s", cwd=tmp_path, session_id="run-x")
    log = tmp_path / "logs.jsonl"
    log.write_text("", encoding="utf-8")
    done = threading.Event()
    tail = threading.Thread(
        target=stream.project,
        args=(bridge.server, session, log, done.is_set, False, runner.Announced(execution_id="1")),
        daemon=True,
    )
    tail.start()
    event_log.EventSink(log).emit(
        journal_tools.ToolCall(name="run_command", args_preview={"argv": ["ls"]}, call_id=1)
    )
    for _ in range(100):
        if sent:
            break
        time.sleep(0.05)
    done.set()
    tail.join(timeout=5.0)
    assert sent and sent[0]["params"]["update"]["toolCallId"] == "run-x:1:1", sent


def test_model_deltas_stream_once_in_journal_order_and_side_calls_stay_hidden(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deltas stream live, and side-call deltas are not messages to the operator."""
    events = [
        {"type": "model.call", "actor": "reviewer"},
        {"type": "model.text_delta", "actor": "reviewer", "text": "private"},
        {"type": "model.result", "actor": "reviewer", "text": "private"},
        {"type": "model.call", "actor": "worker"},
        {"type": "model.thinking_delta", "actor": "worker", "text": "think "},
        {"type": "model.text_delta", "actor": "worker", "text": "answer "},
        {"type": "model.thinking_delta", "actor": "worker", "text": "two"},
        {"type": "model.text_delta", "actor": "worker", "text": "one"},
        {"type": "model.result", "actor": "worker", "text": "ignored fallback"},
    ]
    at = [-1]

    def _events(*_args: object, **_kwargs: object) -> Iterator[dict[str, Any]]:
        for index, event in enumerate(events):
            at[0] = index
            yield event

    sent: list[tuple[int, dict[str, Any]]] = []
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    server.notify_raw = lambda body: sent.append(  # pyrefly: ignore[method-assign]
        (at[0], body)
    )
    monkeypatch.setattr(viewmodel_tail, "tail_events", _events)
    bridge = runner.RunBridge(server=server)
    session = session_mod.Session(acp_id="s", cwd=tmp_path, session_id="run-x")

    stream.project(
        bridge.server,
        session,
        tmp_path / "logs.jsonl",
        lambda: True,
        0,
        runner.Announced(execution_id="1"),
    )

    chunks = [
        (position, update["sessionUpdate"], update["content"]["text"])
        for position, message in sent
        if (update := message["params"]["update"])["sessionUpdate"]
        in {"agent_thought_chunk", "agent_message_chunk"}
    ]
    assert chunks == [
        (4, "agent_thought_chunk", "think "),
        (5, "agent_message_chunk", "answer "),
        (6, "agent_thought_chunk", "two"),
        (7, "agent_message_chunk", "one"),
    ]


def test_a_dead_workers_open_tool_call_is_settled(tmp_path: pathlib.Path) -> None:
    """A worker that died between tool.call and tool.result leaves no call in progress."""
    from agent6.sessions import event_log

    sent: list[dict[str, Any]] = []
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    server.notify_raw = sent.append  # pyrefly: ignore[bad-assignment, method-assign]
    bridge = runner.RunBridge(server=server)
    session = session_mod.Session(acp_id="s", cwd=tmp_path, session_id="run-x")
    log = tmp_path / "logs.jsonl"
    event_log.EventSink(log).emit(
        journal_tools.ToolCall(name="run_command", args_preview={"argv": ["false"]}, call_id=1)
    )

    stream.project(
        bridge.server, session, log, lambda: True, False, runner.Announced(execution_id="1")
    )

    statuses = [message["params"]["update"]["status"] for message in sent]
    assert statuses == ["in_progress", "failed"]
    assert "no result (the execution died)" in json.dumps(sent[-1])


def test_a_relative_config_path_keeps_the_launch_directory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative --config resolves where agent6 was launched, not in the editor's workspace."""
    launch = tmp_path / "launch"
    workspace = tmp_path / "workspace"
    launch.mkdir()
    workspace.mkdir()
    config = launch / "overlay.toml"
    config.write_text("", encoding="utf-8")
    monkeypatch.chdir(launch)
    bridge = runner.RunBridge(
        server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO()),
        config_paths=(pathlib.Path("overlay.toml"),),
    )
    assert bridge.config_paths == (config,)


def test_an_already_answered_permission_is_not_sent_to_the_editor() -> None:
    """An answer the run already used opens no dialog."""
    out = io.BytesIO()
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=out)
    assert server.request("session/request_permission", {}, timeout_s=1.0, until=lambda: True) == {}
    assert out.getvalue() == b""


def test_the_runs_notices_reach_the_editor(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stash notice and the where-are-my-changes footer reach the editor on every run.

    The shared footer supplies the receipt command without a second ACP pointer.
    """
    from agent6 import budget
    from agent6.app import finalize
    from agent6.harness import loop_snapshot
    from agent6.sessions import event_log

    monkeypatch.chdir(tmp_path)

    def _noticing_run(*_a: object, **kw: Any) -> int:
        layout = sessions_layout.SessionLayout(
            state_dir=paths.state_dir(tmp_path), session_id=str(kw["session_id"])
        )
        layout.session_dir.mkdir(parents=True, exist_ok=True)
        events = event_log.EventSink(layout.logs_path)
        events.emit(
            journal.SessionStart(
                session_id=layout.session_id,
                mode="run",
                user_task="t",
                execution_id="execution",
            )
        )
        events.emit(
            journal.SessionStop(
                execution_id="execution",
                reason="finish_session",
                last_turn=1,
                verification="passed",
            )
        )
        reporter = kw["reporter"]
        assert isinstance(reporter, app_reporter.Reporter)
        finalize.print_session_end(
            loop_snapshot.SessionResult(
                completed=True, reason="finish_session", summary="done", turns=1, tool_calls=0
            ),
            layout=layout,
            cwd=tmp_path,
            budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
            console_stream=True,
            reporter=reporter,
        )
        reporter.out("\nchanges are on agent6/run-x")
        reporter.out("  merge with:  agent6 sessions merge run-x")
        reporter.note("pre-run changes left stashed; restore with: git stash apply abc123")
        return 0

    monkeypatch.setattr(run, "run_task", _noticing_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        wire.prompt(session_id, "do the thing")
        said: list[str] = []
        for _ in range(60):
            message = wire.recv()
            if message.get("method") == "session/update":
                update = message["params"]["update"]
                if update["sessionUpdate"] == "agent_message_chunk":
                    said.append(update["content"]["text"])
            elif "result" in message:
                assert message["result"]["stopReason"] == "end_turn"
                break
        text = "\n".join(said)
        assert "git stash apply abc123" in text, text
        assert "merge with:  agent6 sessions merge run-x" in text, text
        assert "receipt" not in text, text
    finally:
        wire.close()


def test_the_editor_gets_each_ending_fact_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The fold's done item carries the summary and the cost.

    The lifecycle's cost receipt and the ending go to stderr (the editor's agent log), so the editor
    reads each fact once and the log keeps its headline.
    """
    from agent6.sessions import event_log

    monkeypatch.chdir(tmp_path)

    def _ending_run(*_a: object, **kw: Any) -> int:
        layout = sessions_layout.SessionLayout(
            state_dir=paths.state_dir(tmp_path), session_id=str(kw["session_id"])
        )
        layout.session_dir.mkdir(parents=True, exist_ok=True)
        events = event_log.EventSink(layout.logs_path)
        events.emit(
            journal.SessionStart(
                session_id=layout.session_id,
                mode="run",
                user_task="t",
                execution_id="execution",
            )
        )
        events.emit(journal_model.BudgetUpdate(usd_total=0.0028))
        events.emit(
            journal.SessionStop(
                execution_id="execution",
                reason="finish_session",
                last_turn=1,
                verification="passed",
            )
        )
        reporter = kw["reporter"]
        assert isinstance(reporter, app_reporter.Reporter)
        reporter.cost("Token + cost summary:\n  Total: in=839 out=253 cost=$0.0028 of $0.0500")
        reporter.out("\nchanges are on agent6/run-x")
        return 0

    monkeypatch.setattr(run, "run_task", _ending_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        wire.prompt(session_id, "do the thing")
        said: list[str] = []
        for _ in range(60):
            message = wire.recv()
            if message.get("method") == "session/update":
                update = message["params"]["update"]
                if update["sessionUpdate"] == "agent_message_chunk":
                    said.append(update["content"]["text"])
            elif "result" in message:
                break
    finally:
        wire.close()
    assert sum("$0.0028" in text for text in said) == 1, said
    assert not any("Token + cost summary" in text for text in said), said
    assert any("changes are on agent6/run-x" in text for text in said), said
    err = capsys.readouterr().err
    assert "Token + cost summary" in err and "Session passed" in err, err


def _two_sessions_one_blocked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[_Wire, str, str, threading.Event]:
    """Two sessions on one connection, the first's execution holding the run lock."""
    monkeypatch.setattr(stop, "stop_session", _ignore)
    monkeypatch.chdir(tmp_path)
    first_started, release = threading.Event(), threading.Event()

    def _blocking_run(*_a: object, **_kw: object) -> int:
        first_started.set()
        release.wait(timeout=10.0)
        return 0

    monkeypatch.setattr(run, "run_task", _blocking_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    first = wire.new_session(_repo(tmp_path))
    second = wire.open(tmp_path, req_id=9)
    wire.prompt(first, "the long one", req_id=3)
    assert first_started.wait(timeout=5.0)
    wire.prompt(second, "the queued one", req_id=4)
    return wire, first, second, release


def test_a_queued_prompt_says_what_it_waits_for(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs are serialised on the connection, so a second session's prompt can wait for minutes.

    It waited in silence: the editor saw a prompt that had started and said nothing.
    """
    wire, first, second, release = _two_sessions_one_blocked(tmp_path, monkeypatch)
    try:
        said = wire.until("session/update", timeout=3.0)
        assert said["params"]["sessionId"] == second
        text = said["params"]["update"]["content"]["text"]
        assert "waiting" in text and first in text, text
    finally:
        release.set()
        wire.close()


def test_a_cancel_of_a_queued_prompt_answers_at_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A queued prompt blocked on the run lock notices its cancel at once."""
    wire, _first, _second, release = _two_sessions_one_blocked(tmp_path, monkeypatch)
    try:
        wire.send(method="session/cancel", params={"sessionId": _second})
        reply = wire.until("", timeout=3.0)
        while reply.get("id") != 4:
            reply = wire.until("", timeout=3.0)
        assert reply["result"]["stopReason"] == "cancelled"
    finally:
        release.set()
        wire.close()


def test_a_request_names_the_call_it_gates_not_the_newest(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With two calls in flight, only the gated call reads pending on the wire."""
    from agent6.sessions import event_log

    monkeypatch.chdir(tmp_path)

    def _gated_run(*_a: object, **kw: Any) -> int:
        layout = sessions_layout.SessionLayout(
            state_dir=paths.state_dir(tmp_path), session_id=str(kw["session_id"])
        )
        layout.session_dir.mkdir(parents=True, exist_ok=True)
        events = event_log.EventSink(layout.logs_path)
        prompts = operator_prompts.OperatorPrompts(
            approver=kw["frontend"].build_approver(layout.session_dir),
            journal=events.emit,
            session_dir=layout.session_dir,
        )
        events.emit(
            journal.SessionStart(
                session_id=layout.session_id,
                mode="run",
                user_task="t",
                execution_id="execution",
            )
        )
        events.emit(
            journal_tools.ToolCall(name="run_command", args_preview={"argv": ["ls"]}, call_id=1)
        )
        events.emit(journal_tools.ToolCall(name="read_file", args_preview={"path": "x"}, call_id=2))
        approved = prompts.approve("Allow run_command: ls", scope="command", call_id=1).approved
        events.emit(journal_tools.ToolResult(name="read_file", ok=True, summary="ok", call_id=2))
        events.emit(
            journal_tools.ToolResult(name="run_command", ok=approved, summary="ok", call_id=1)
        )
        events.emit(
            journal.SessionStop(
                execution_id="execution",
                reason="finish_session",
                last_turn=1,
                verification="passed",
            )
        )
        return 0

    monkeypatch.setattr(run, "run_task", _gated_run)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        wire.prompt(session_id, "do the thing")
        announced: list[str] = []
        pending: list[str] = []
        asked: str | None = None
        for _ in range(80):
            message = wire.recv()
            if message.get("method") == "session/request_permission":
                asked = message["params"]["toolCall"]["toolCallId"]
                wire.send(
                    id=message["id"],
                    result={"outcome": {"outcome": "selected", "optionId": "0"}},
                )
            elif message.get("method") == "session/update":
                update = message["params"]["update"]
                if update["sessionUpdate"] == "tool_call":
                    announced.append(update["toolCallId"])
                elif update.get("status") == "pending":
                    pending.append(update["toolCallId"])
            elif "result" in message:
                break
        assert len(announced) == 2, announced
        assert asked == announced[0], "the request names the gated call, not the newest in flight"
        assert pending == [announced[0]], "only the gated call waits"
    finally:
        wire.close()


def test_an_answer_file_ends_the_editors_pending_request(tmp_path: pathlib.Path) -> None:
    """The session's answer file answers an ACP permission wait too.

    `agent6 answer` and the web write that file, and the blocking request never read it.
    """
    from agent6.app import frontend
    from agent6.sessions import ipc_approvals, ipc_questions
    from agent6.tools import schema
    from agent6.ui.acp import frontend as acp_frontend

    def _editor_never_replies(
        prompt: str,
        options: tuple[str, ...],
        standing: bool | None,
        call_id: int | None,
        until: Callable[[], bool] | None = None,
    ) -> str | None:
        assert until is not None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if until():
                return None
            time.sleep(0.05)
        pytest.fail("the wait never looked at the answer file")

    front = acp_frontend.acp_frontend(
        say=lambda _line: None,
        ask=_editor_never_replies,
        capabilities=frontend.FrontendCapabilities(can_ask=True),
        agent6_exe=lambda: "agent6",
        spawn_detached_resume=lambda _cwd, _rid, _flags: "",
    )
    ipc_approvals.write_answer(tmp_path, "approval-1", "yes")
    approver = front.build_approver(tmp_path)
    verdict = approver(
        operator_prompts.ApprovalRequest(
            id="approval-1",
            prompt="Allow run_command: ls",
            scope="command",
            answers=ipc_approvals.SCOPE_ANSWERS,
            call_id=1,
        )
    )
    assert verdict == operator_prompts.ApprovalAnswer("yes", "frontend")

    ipc_questions.write_question_answers(tmp_path, "question-1", ["9090"])
    questioner = front.build_questioner(tmp_path)
    answer = questioner(
        operator_prompts.QuestionRequest(
            id="question-1", questions=(schema.UserQuestion(question="port?"),), call_id=2
        )
    )
    assert (answer.answers, answer.source) == (("9090",), "frontend")


def test_the_lifecycles_lines_take_their_place_in_journal_order(tmp_path: pathlib.Path) -> None:
    """The execution's ending reaches the editor after the tail's last items.

    The lifecycle speaks from the run thread while the tail projects the journal a poll behind.
    """
    import time

    from agent6.sessions import event_log

    sent: list[dict[str, Any]] = []
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    server.notify_raw = sent.append  # pyrefly: ignore[bad-assignment, method-assign]
    bridge = runner.RunBridge(server=server)
    session = session_mod.Session(acp_id="s", cwd=tmp_path, session_id="run-x")
    log = tmp_path / "logs.jsonl"
    events = event_log.EventSink(log)
    events.emit(
        journal_tools.ToolCall(name="run_command", args_preview={"argv": ["ls"]}, call_id=1)
    )
    events.emit(
        journal_tools.ToolCall(name="run_command", args_preview={"argv": ["true"]}, call_id=2)
    )
    order = stream.ProseOrder(server, "s", log)
    said: list[str] = []
    reporter = runner.forwarding_reporter(server, "s", said, order=order)
    reporter.out("no changes were committed")  # said after both calls, before the tail read them
    assert sent == []
    done = threading.Event()
    tail = threading.Thread(
        target=stream.project,
        args=(
            bridge.server,
            session,
            log,
            done.is_set,
            False,
            runner.Announced(execution_id="1"),
            order,
        ),
        daemon=True,
    )
    tail.start()
    for _ in range(100):
        if len(sent) >= 3:
            break
        time.sleep(0.05)
    done.set()
    tail.join(timeout=5.0)
    kinds = [s["params"]["update"].get("sessionUpdate") for s in sent]
    assert kinds[2] == "agent_message_chunk" and "no changes were committed" in json.dumps(sent[2])
    assert kinds[:2] == ["tool_call", "tool_call"], kinds
    assert all(s["params"]["update"].get("status") == "failed" for s in sent[3:])


def test_a_prompt_that_cannot_choose_its_run_says_why(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A global config that cannot be read is reported, not a bare refusal.

    The id is chosen before the run's try, so the failure raised outside the reporting path.
    """
    monkeypatch.chdir(tmp_path)

    def _broken(*_a: object, **_kw: object) -> object:
        raise validation.ConfigError("Config file cannot be read (config.toml)")

    wire = _Wire()
    try:
        session_id = wire.new_session(_repo(tmp_path))
        monkeypatch.setattr(paths, "state_dir", _broken)
        wire.prompt(session_id, "do the thing")
        said = wire.until("session/update")
        text = said["params"]["update"]["content"]["text"]
        assert "could not start" in text and "config.toml" in text, text
        assert wire.until("")["error"]["code"] == rpc.INTERNAL_ERROR
    finally:
        wire.close()


def test_an_internal_error_keeps_its_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    """A handler bug reaches the editor with its message and stderr, not the class name alone."""

    def _boom(self: object, params: object) -> object:
        raise KeyError("no such row")

    monkeypatch.setattr(session_mod.Sessions, "get", _boom)
    wire = _Wire()
    try:
        wire.send(id=1, method="initialize", params={"clientCapabilities": {}})
        wire.recv()
        wire.send(id=2, method="session/cancel", params={"sessionId": "s"})
        error = wire.recv()["error"]
        assert error["code"] == -32603
        assert "KeyError" in error["message"] and "no such row" in error["message"]
    finally:
        wire.close()


def test_a_cancel_before_the_execution_starts_leaves_no_marker_for_the_next(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A queued cancel must not clear a different execution's request."""
    from agent6.sessions import ipc, ipc_steer

    monkeypatch.chdir(tmp_path)

    def _state_dir(_cwd: pathlib.Path) -> pathlib.Path:
        return tmp_path / "state"

    monkeypatch.setattr(paths, "state_dir", _state_dir)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    bridge = runner.RunBridge(server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO()))
    session = session_mod.Session(acp_id="s", cwd=tmp_path, session_id="run-AAAA11")
    session_dir = sessions_layout.SessionLayout(tmp_path / "state", "run-AAAA11").session_dir
    session_dir.mkdir(parents=True)
    assert ipc.request_stop(session_dir, "first", now=True)
    session.cancelled = True

    assert bridge.run(session, "never starts") == "cancelled"
    assert ipc.StopReader(session_dir, "first")()
    assert not ipc_steer.steer_request_pending(session_dir)
    assert not ipc_steer.steer_answer_written(session_dir)


def test_a_second_prompt_after_a_recorded_execution_with_no_snapshot_starts_a_new_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first execution that died before its first checkpoint goes on under a new run.

    The lifecycle refuses to start that run again and cannot resume it, and the editor is told;
    an execution that recorded nothing starts under the same id.
    """
    minted = iter(("run-AAAA11", "run-BBBB22"))
    calls: list[str] = []
    monkeypatch.chdir(tmp_path)

    def _state_dir(_cwd: pathlib.Path) -> pathlib.Path:
        return tmp_path / "state"

    def _minted(*_a: object, **_k: object) -> str:
        return next(minted)

    def _run_task(*_a: object, **kw: Any) -> int:
        calls.append(str(kw["session_id"]))
        return 1

    monkeypatch.setattr(paths, "state_dir", _state_dir)
    monkeypatch.setattr(id, "unused_session_id", _minted)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    monkeypatch.setattr(run, "run_task", _run_task)
    sent: list[dict[str, Any]] = []
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    server.notify_raw = sent.append  # pyrefly: ignore[bad-assignment, method-assign]
    bridge = runner.RunBridge(server=server)
    session = session_mod.Session(acp_id="s", cwd=tmp_path)

    for task in ("first task", "try again"):  # nothing recorded: the same id
        with pytest.raises(rpc.RpcError):
            bridge.run(session, task)
    assert calls == ["s", "s"]  # the conversation id is the run id

    layout = sessions_layout.SessionLayout(tmp_path / "state", "s")
    layout.ensure()
    layout.manifest_path.write_text("{}", encoding="utf-8")  # recorded, no snapshot
    with pytest.raises(rpc.RpcError):
        bridge.run(session, "once more")
    assert calls[-1] == "run-AAAA11" and session.session_id == "run-AAAA11"  # a fresh id
    told = [
        m["params"]["update"]["content"]["text"]
        for m in sent
        if m["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
    ]
    assert any("run s left no resume point" in t for t in told)
    # message_update adds the one marker.
    assert not any(t.startswith("[agent6] [agent6]") for t in told)


def test_a_run_is_replaced_only_once_the_next_one_is_recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A start refused before its record, or cancelled in the queue, would leave a dead pointer."""
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state"
    records = True

    def _state_dir(_cwd: pathlib.Path, **_k: object) -> pathlib.Path:
        return state

    def _run_task(*_a: object, session_id: str, frontend: Any, **_kw: object) -> int:
        if not records:
            return 2
        layout = sessions_layout.SessionLayout(state, session_id)
        layout.ensure()
        layout.manifest_path.write_text("{}", encoding="utf-8")
        frontend.worker_registered()
        return 0

    monkeypatch.setattr(paths, "state_dir", _state_dir)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    monkeypatch.setattr(run, "run_task", _run_task)
    bridge = runner.RunBridge(server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO()))
    session = session_mod.Session(acp_id="s", cwd=tmp_path)

    def replaced_by(run_id: str) -> str:
        logs = sessions_layout.SessionLayout(state, run_id).logs_path
        return session_log.scan_session_log(logs).replaced_by

    assert bridge.run(session, "first") == "end_turn" and session.session_id == "s"
    records = False
    with pytest.raises(rpc.RpcError):
        bridge.run(session, "refused")
    second = session.session_id
    assert second != "s" and replaced_by("s") == ""
    session.cancelled = True
    assert bridge.run(session, "cancelled") == "cancelled" and replaced_by("s") == ""
    session.cancelled, records = False, True
    assert bridge.run(session, "second") == "end_turn" and session.session_id == second
    assert replaced_by("s") == second and replaced_by(second) == ""
    assert bridge.run(session, "third") == "end_turn"
    assert replaced_by(second) == session.session_id != second and replaced_by("s") == second


def test_prompts_that_wait_for_a_failed_run_go_to_the_one_in_its_place(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """They stayed in the queue of a run that nothing resumes, though the editor shows them."""
    from agent6.sessions import ipc_steer
    from agent6.ui.acp import prompt

    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state"
    found: list[list[str]] = []
    written = True
    submit = ipc_steer.submit_steer

    def _state_dir(_cwd: pathlib.Path, **_k: object) -> pathlib.Path:
        return state

    def _submit(session_dir: pathlib.Path, text: str, **kw: Any) -> bool:
        return (written or text != "and this") and submit(session_dir, text, **kw)

    def queued(run_id: str) -> list[str]:
        saved = sessions_layout.SessionLayout(state, run_id)
        return [entry.text for entry in ipc_steer.queued_steers(saved.session_dir)]

    def _run_task(*_a: object, session_id: str, **_kw: object) -> int:
        found.append(queued(session_id))
        layout = sessions_layout.SessionLayout(state, session_id)
        layout.ensure()
        layout.manifest_path.write_text("{}", encoding="utf-8")
        if len(found) == 1:
            for text in ("also this", "and this"):
                turn = prompt.Turn(lambda _end: None, message_id=f"id of {text}")
                prompt.steer(session, state, text, turn=turn)
            web = ipc_steer.QueuedSteer(text="from the web")
            assert ipc_steer.queue_steer(layout.session_dir, web)
            # The run had the first of them in its slot as it failed.
            assert ipc_steer.promote_queued_steer(layout.session_dir)
        return 1

    monkeypatch.setattr(paths, "state_dir", _state_dir)
    monkeypatch.setattr(ipc_steer, "submit_steer", _submit)
    monkeypatch.setattr(session_setup, "load_session_config", _loaded)
    monkeypatch.setattr(run, "run_task", _run_task)
    bridge = runner.RunBridge(server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO()))
    session = session_mod.Session(acp_id="s", cwd=tmp_path)

    with pytest.raises(rpc.RpcError, match="the run stopped"):
        bridge.run(session, "first")
    written = False
    with pytest.raises(rpc.RpcError, match="could not write the steer request"):
        bridge.run(session, "second")
    assert len(found) == 1 and queued("s") == ["and this", "from the web"]
    written = True
    with pytest.raises(rpc.RpcError, match="the run stopped"):
        bridge.run(session, "third")
    assert session.session_id != "s"
    assert found == [[], ["also this", "and this"]], "in order, one refused write or not"
    assert queued("s") == ["from the web"], "another surface's steer stays there"


def test_an_edits_journaled_paths_reach_the_editor_as_locations(tmp_path: pathlib.Path) -> None:
    """An edit's tool_call_update carries each journaled path, absolute, so the editor follows."""
    from agent6.sessions import event_log

    sent: list[dict[str, Any]] = []
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    server.notify_raw = sent.append  # pyrefly: ignore[bad-assignment, method-assign]
    bridge = runner.RunBridge(server=server)
    session = session_mod.Session(acp_id="s", cwd=tmp_path, session_id="run-x")
    log = tmp_path / "logs.jsonl"
    sink = event_log.EventSink(log)
    sink.emit(
        journal_tools.ToolCall(name="apply_edit", args_preview={"path": "src/x.py"}, call_id=1)
    )
    sink.emit(
        journal_tools.ToolResult(
            name="apply_edit",
            call_id=1,
            ok=True,
            summary="edited",
            paths=["src/x.py", "src/x.py"],
        )
    )
    sink.emit(
        journal.SessionStop(
            execution_id="execution",
            reason="finish_session",
            last_turn=1,
            verification="passed",
        )
    )

    stream.project(bridge.server, session, log, lambda: True, 0, runner.Announced(execution_id="1"))

    updates = [m["params"]["update"] for m in sent]
    located = [
        u for u in updates if u.get("sessionUpdate") == "tool_call_update" and "locations" in u
    ]
    assert located and located[0]["locations"] == [{"path": str((tmp_path / "src/x.py").resolve())}]


def test_a_cancel_during_the_lifecycles_startup_stops_the_execution(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Startup keeps only the execution-bound cancel."""
    from agent6 import paths
    from agent6.app import execution
    from agent6.sessions import ipc, ipc_steer

    def _no_keys(_cfg: config_model.Config) -> None:
        return None

    monkeypatch.setattr(session_setup, "check_provider_keys", _no_keys)  # no key here
    repo = _repo(tmp_path / "repo", configured=False)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "seed"], check=True
    )
    config_dir = pathlib.Path(os.environ["XDG_CONFIG_HOME"]) / "agent6"
    config_dir.mkdir(parents=True)
    (config_dir / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        '[models.default]\nmodel = "anthropic/claude-x"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    session = session_mod.Session(acp_id="s", cwd=repo, execution_live=True)
    seen: list[tuple[bool, bool, bool]] = []
    real_run_task = run.run_task

    def _cancelled_while_starting(cfg: config_model.Config, text: str, **kw: Any) -> int:
        bridge.sessions().cancel(session)
        assert not session.layout(paths.state_dir(repo)).session_dir.exists()
        return real_run_task(cfg, text, **kw)

    def _execution(*_a: object, **_k: object) -> execution.ExecutionEnd:
        assert _k["cwd"] == repo
        assert pathlib.Path.cwd() == tmp_path
        session_dir = session.layout(paths.state_dir(repo)).session_dir
        seen.append(
            (
                bool((request := ipc.read_stop_request(session_dir)) and request.now),
                ipc_steer.steer_answer_written(session_dir),
                ipc_steer.steer_interrupt_pending(session_dir),
            )
        )
        return execution.ExecutionEnd(rc=0)

    monkeypatch.setattr(execution, "run_execution", _execution)
    monkeypatch.setattr(run, "run_task", _cancelled_while_starting)
    bridge = runner.RunBridge(server=acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO()))

    assert bridge.run(session, "do the thing") == "end_turn"
    assert seen == [(True, False, False)]


@pytest.mark.parametrize("version", [1, 2])
def test_new_checks_the_request_default_before_registering_a_session(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    """A ready launch directory cannot vouch for another repository's default."""
    monkeypatch.chdir(tmp_path)
    launch = paths.global_config_path()
    launch.parent.mkdir(parents=True)
    launch.write_text(_KEYLESS)
    repo = _repo(tmp_path / "repo", configured=False)
    cfg = paths.repo_config_path(repo)
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text('[models.default]\nmodel = "work/y"\n')
    overlay = pathlib.Path("editor.toml")
    overlay.write_text('[providers.work]\nbackend = "anthropic"\napi_key_env = "WORK_KEY"\n')
    monkeypatch.delenv("WORK_KEY", raising=False)
    wire = _Wire(config_paths=(overlay,))
    try:
        wire.send(id=1, method="initialize", params={"protocolVersion": version})
        wire.recv()
        wire.send(id=2, method="auth/status", params={})
        assert wire.recv()["result"] == {"state": "not_required"}
        wire.send(id=3, method="session/new", params={"cwd": str(repo)})
        error = wire.recv()["error"]
        assert error["code"] == -32000 and "work" in error["message"]
        assert wire.server.sessions is not None and not wire.server.sessions._by_id
        assert not (cfg.parent / "sessions").exists()
        monkeypatch.setenv("WORK_KEY", "available")
        wire.send(id=4, method="session/new", params={"cwd": str(repo)})
        assert wire.recv()["result"]["sessionId"]
    finally:
        wire.close()


def test_a_missing_provider_key_refuses_the_prompt_before_any_state(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt whose provider has no key is refused before any state exists.

    The key preflight was the CLI's alone, so the run's state was built and died at its first
    call; the refusal names `agent6 connect`.
    """
    from agent6 import paths

    repo = _repo(tmp_path / "repo", configured=False)
    config_dir = pathlib.Path(os.environ["XDG_CONFIG_HOME"]) / "agent6"
    config_dir.mkdir(parents=True)
    (config_dir / "config.toml").write_text(
        '[providers.anthropic]\nbackend = "anthropic"\n'
        '[models.default]\nmodel = "anthropic/claude-x"\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(repo)
    sent: list[dict[str, Any]] = []
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    server.notify_raw = sent.append  # pyrefly: ignore[bad-assignment, method-assign]
    bridge = runner.RunBridge(server=server)
    session = session_mod.Session(acp_id="s", cwd=repo)

    with pytest.raises(rpc.RpcError):
        bridge.run(session, "do the thing")

    told = [
        m["params"]["update"]["content"]["text"]
        for m in sent
        if m["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
    ]
    assert any("agent6 connect" in t for t in told), told
    assert not session.layout(paths.state_dir(repo)).session_dir.exists()


def test_the_tail_sends_the_title_the_commands_and_the_usage(tmp_path: pathlib.Path) -> None:
    """The session's title, slash commands and context use ride the same tail as the fold."""
    import time

    from agent6.sessions import event_log

    sent: list[dict[str, Any]] = []
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    server.notify_raw = sent.append  # pyrefly: ignore[bad-assignment, method-assign]
    bridge = runner.RunBridge(server=server)
    session = session_mod.Session(acp_id="s", cwd=tmp_path, session_id="run-x")
    log = tmp_path / "logs.jsonl"
    log.write_text("", encoding="utf-8")
    done = threading.Event()
    info = updates.RunInfo(window=lambda _p, _m: 1000)
    tail = threading.Thread(
        target=stream.project,
        args=(bridge.server, session, log, done.is_set, False, runner.Announced(execution_id="1")),
        kwargs={"info": info},
        daemon=True,
    )
    tail.start()
    sink = event_log.EventSink(log)
    sink.emit(
        journal.SessionStart(
            session_id="run-x",
            user_task="Fix it",
            mode="run",
            execution_id="execution",
        )
    )
    sink.emit(
        journal_model.ModelCall(actor="worker", model="m", provider="p", model_call_id="call")
    )
    sink.emit(
        journal_model.ModelResult(
            actor="worker",
            model="m",
            provider="p",
            model_call_id="call",
            ok=True,
            input_tokens=10,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )
    )
    sink.emit(journal_model.BudgetUpdate(usd_total=0.0, usd_partial=True))
    for _ in range(100):
        if len(sent) >= 3:
            break
        time.sleep(0.05)
    done.set()
    tail.join(timeout=5.0)
    kinds = [u["params"]["update"]["sessionUpdate"] for u in sent]
    assert kinds == ["session_info_update", "available_commands_update", "usage_update"], sent


def test_a_streamed_final_answer_is_not_sent_again_as_the_end_summary(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A text-only ending streams its answer, and the end's summary repeats it: once on the wire.

    Zed showed the final message twice, the deltas and then the `done` item's body.
    """
    events = [
        {"type": "model.call", "actor": "worker"},
        {"type": "model.text_delta", "actor": "worker", "text": "Appended the line.\n\n"},
        {"type": "model.text_delta", "actor": "worker", "text": "DONE"},
        {"type": "model.result", "actor": "worker", "text": "Appended the line.\n\nDONE"},
        # The finish comes a call later, with no text of its own; the summary is the last text.
        {"type": "model.call", "actor": "worker"},
        {"type": "model.result", "actor": "worker", "text": ""},
        {
            "type": "tool.call",
            "name": "finish_session",
            "args_preview": {"summary": "ok"},
            "call_id": 1,
        },
        {"type": "tool.result", "name": "finish_session", "ok": True, "call_id": 1},
        {
            "type": "session.stop",
            "reason": "finish_session",
            "summary": "Appended the line.\n\nDONE",
            "last_turn": 1,
            "verification": "passed",
        },
    ]
    sent: list[dict[str, Any]] = []
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    server.notify_raw = sent.append  # pyrefly: ignore[bad-assignment, method-assign]

    def _events(*_args: object, **_kwargs: object) -> Iterator[dict[str, Any]]:
        yield from events

    monkeypatch.setattr(viewmodel_tail, "tail_events", _events)
    bridge = runner.RunBridge(server=server)
    session = session_mod.Session(acp_id="s", cwd=tmp_path, session_id="run-x")

    stream.project(
        bridge.server,
        session,
        tmp_path / "logs.jsonl",
        lambda: True,
        0,
        runner.Announced(execution_id="1"),
    )

    texts = [
        update["content"]["text"]
        for message in sent
        if (update := message["params"]["update"])["sessionUpdate"] == "agent_message_chunk"
    ]
    joined = "".join(texts)
    assert joined.count("Appended the line.") == 1, texts
    assert "DONE\n\n[agent6] Session" in joined, texts  # the status line keeps its own paragraph
    # Nothing on standard error showed the answer before the ending.
    assert "Appended the line.\n\nDONE\n\nSession passed" in capsys.readouterr().err


def test_the_editors_own_prompt_is_not_echoed_back_as_a_user_message(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The editor's task and follow-up prompts are not echoed as extra user messages.

    A steer from another front-end still arrives.
    """
    events = [
        {"type": "session.start", "user_task": "Now reply PING.\n\nKeep this line too."},
        {"type": "steer.injected", "text": "Now reply PING.", "chars": 15},
        {"type": "steer.injected", "text": "keep the API", "chars": 12},
    ]
    sent: list[dict[str, Any]] = []
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    server.notify_raw = sent.append  # pyrefly: ignore[bad-assignment, method-assign]

    def _events(*_args: object, **_kwargs: object) -> Iterator[dict[str, Any]]:
        yield from events

    monkeypatch.setattr(viewmodel_tail, "tail_events", _events)
    bridge = runner.RunBridge(server=server)
    session = session_mod.Session(acp_id="s", cwd=tmp_path, session_id="run-x")

    stream.project(
        bridge.server,
        session,
        tmp_path / "logs.jsonl",
        lambda: True,
        0,
        runner.Announced(execution_id="1"),
        prompt="Now reply PING.",
    )

    said = [
        update["content"]["text"]
        for message in sent
        if (update := message["params"]["update"])["sessionUpdate"] == "user_message_chunk"
    ]
    assert said == ["keep the API"], sent


def test_the_tail_stamps_calls_with_the_execution_id_it_reads(tmp_path: pathlib.Path) -> None:
    """A call's wire id carries the execution id from the start row the tail read before it."""
    import time

    from agent6.sessions import event_log

    sent: list[dict[str, Any]] = []
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())
    server.notify_raw = sent.append  # pyrefly: ignore[bad-assignment, method-assign]
    bridge = runner.RunBridge(server=server)
    session = session_mod.Session(acp_id="s", cwd=tmp_path, session_id="run-x")
    log = tmp_path / "logs.jsonl"
    log.write_text("", encoding="utf-8")
    done = threading.Event()
    tail = threading.Thread(
        target=stream.project,
        args=(bridge.server, session, log, done.is_set, False, runner.Announced()),
        daemon=True,
    )
    tail.start()
    sink = event_log.EventSink(log)
    sink.emit(journal.SessionStart(user_task="t", mode="run", execution_id="exec-a"))
    sink.emit(journal_tools.ToolCall(name="run_command", args_preview={"argv": ["ls"]}, call_id=1))
    for _ in range(100):
        if any("toolCallId" in body["params"]["update"] for body in sent):
            break
        time.sleep(0.05)
    done.set()
    tail.join(timeout=5.0)
    ids = [body["params"]["update"].get("toolCallId") for body in sent]
    assert "run-x:exec-a:1" in ids, sent
