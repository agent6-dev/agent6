"""A stop's count survives a signal, a retry and failed delivery."""

from __future__ import annotations

import os
import pathlib
import signal
import threading
from collections.abc import Callable
from typing import Any

import pytest

from agent6 import portable
from agent6.app import stop
from agent6.app.parallel import results
from agent6.sessions import event_log, ipc, ipc_steer, journal, process
from agent6.tools import dispatch
from agent6.ui.cli import session_prompt
from tests import launch_env
from tests.unit import test_children_cli as children_cli
from tests.unit import test_parent_stop as parent_stop
from tests.unit import test_stop_reply as runs


def _stop_at_wait(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    ask: Callable[[], None],
    requested: threading.Event,
    ended: threading.Event,
) -> None:
    """Land a real stop at the command, prompt or park instead of in the provider."""
    tool = dispatch.ToolDispatcher.dispatch
    read = ipc_steer.read_steer_answer
    emit = event_log.EventSink.emit

    def prompt(directory: pathlib.Path) -> str | None:
        ask()
        return read(directory)

    def parked(sink: event_log.EventSink, event: journal.Event) -> None:
        emit(sink, event)
        if isinstance(event, journal.LoopParked):
            ask()

    def interrupt(dispatcher: dispatch.ToolDispatcher, name: str, *args: Any, **kwargs: Any) -> Any:
        result = tool(dispatcher, name, *args, **kwargs)
        if name == "read_file":
            ask()
            assert ended.wait(45)
            signal.raise_signal(signal.SIGTERM)
        return result

    if case == "signal":
        monkeypatch.setattr(dispatch.ToolDispatcher, "dispatch", interrupt)
    if case == "parked":
        monkeypatch.setattr(session_prompt, "prompting_is_possible", lambda: not requested.is_set())
        monkeypatch.setattr(event_log.EventSink, "emit", parked)
    if case == "prompt":
        monkeypatch.setattr(ipc_steer, "read_steer_answer", prompt)


@pytest.mark.parametrize("case", ["signal", "retry", "failed", "discard", "prompt", "parked"])
def test_live_list(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    """The live list could vanish and a failed child request read as successful."""
    parent = parent_stop.prepare(tmp_path, monkeypatch)
    child = parent.with_name(f"{parent.name}-p1-l1")
    calling, requested, ended = (threading.Event() for _ in range(3))
    outcomes: list[stop.StopOutcome] = []
    atomic_write = portable.atomic_write
    import_child = results.import_child

    def fail_child(path: pathlib.Path, *args: Any, **kwargs: Any) -> None:
        if path == child / ipc.STOP_REQUEST_FILE:
            raise OSError("marker unavailable")
        atomic_write(path, *args, **kwargs)

    def collect(*args: Any, **kwargs: Any) -> Any:
        ended.set()
        return import_child(*args, **kwargs)

    def ask() -> None:
        assert calling.wait(45)
        outcomes.append(stop.stop_session(parent, request_only=True))
        requested.set()

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        if "PARENT:" not in children_cli._first_task(body):
            calling.set()
            assert requested.wait(45)
            return launch_env.FINISH
        if not children_cli._turn(body):
            return "parallel", {"task": "LIVE"}
        if case == "signal":
            return "read_file", {"path": "."}
        if case == "prompt":
            process.register_frontend(parent, os.getpid())
            assert ipc_steer.request_steer(parent)
            return "read_file", {"path": "."}
        if case == "parked":
            return ""
        ask()
        if case == "retry":
            assert ended.wait(45)
            ask()
        return "waiting"

    if case == "failed":
        monkeypatch.setattr(portable, "atomic_write", fail_child)
    _stop_at_wait(monkeypatch, case, ask, requested, ended)
    monkeypatch.setattr(results, "import_child", collect)
    flags = ["--interactive"] if case == "parked" else []
    assert runs.run(parent, reply, *flags) == 130
    assert requested.is_set()
    assert ipc.read_stop_request(parent)
    if case == "signal":
        assert f"live at stop: {child.name}" in capsys.readouterr().err
    if case == "failed":
        assert not outcomes[0].ok and child.name in outcomes[0].message
    if case == "discard":
        assert "reply discarded" in parent_stop._end(child)["summary"]
    assert f"live at stop: {child.name}" in parent_stop._end(parent).get("summary", "")
    if case == "retry":
        assert outcomes[0].message == outcomes[1].message
