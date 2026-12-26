"""Close a parent before its child's provider answers."""

from __future__ import annotations

import pathlib
import threading
from typing import Any

import pytest

from agent6.app import stop
from agent6.app.parallel import wait as child_wait
from agent6.harness.parallel import dispatch
from agent6.sessions import ipc
from tests import launch_env
from tests.unit import test_children_cli as children_cli
from tests.unit import test_parent_stop as parent_stop
from tests.unit import test_stop_reply as runs


def test_after_turn_survives_parent_close(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing a parent upgraded the child's after-turn request to immediate."""
    parent = parent_stop.prepare(tmp_path, monkeypatch)
    child = parent.with_name(f"{parent.name}-p1-l1")
    calling, closing, sent = (threading.Event() for _ in range(3))
    wait = dispatch.ParallelDispatcher.result_of
    request_stop = ipc.request_stop
    await_child = child_wait.await_child

    def watch(*args: Any, **kwargs: Any) -> bool:
        assert closing.wait(45)
        return await_child(*args, **kwargs)

    def collect(*args: Any, **kwargs: Any) -> Any:
        closing.set()
        return wait(*args, **kwargs)

    def send(session_dir: pathlib.Path, execution: str, **kwargs: Any) -> ipc.StopRequest | None:
        result = request_stop(session_dir, execution, **kwargs)
        if session_dir == child and closing.is_set():
            sent.set()
        return result

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        if "PARENT:" not in children_cli._first_task(body):
            calling.set()
            assert sent.wait(45)
            immediate.append(bool((request := ipc.read_stop_request(child)) and request.now))
            return launch_env.FINISH
        if not children_cli._turn(body):
            return "parallel", {"task": "LIVE"}
        assert calling.wait(45)
        assert stop.stop_session(parent, after_turn=True).ok
        return "waiting"

    immediate: list[bool] = []
    monkeypatch.setattr(dispatch.ParallelDispatcher, "result_of", collect)
    monkeypatch.setattr(child_wait, "await_child", watch)
    monkeypatch.setattr(ipc, "request_stop", send)
    assert runs.run(parent, reply) == 130
    assert immediate == [False]
    assert parent_stop._end(child)["reason"] == "finish_session"
