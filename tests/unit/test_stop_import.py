"""A failed import and a forced drain do not determine a child's end."""

from __future__ import annotations

import pathlib
import threading
from typing import Any

import pytest

from agent6.app import stop
from agent6.app.parallel import results, wait
from agent6.harness.parallel import repo
from agent6.sessions import child_dispatch
from tests import launch_env
from tests.unit import test_children_cli as children_cli
from tests.unit import test_parent_stop as parent_stop
from tests.unit import test_stop_reply as runs


@pytest.mark.parametrize("timeout", [False, True])
def test_end_survives_missing_import(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, timeout: bool
) -> None:
    """An import error or elapsed grace replaced a real end with a failure."""
    parent = runs.prepare(tmp_path, monkeypatch)
    child = parent.with_name(f"{parent.name}-p1-l1")
    ready, release = threading.Event(), threading.Event()

    def fail_import(*args: Any, **kwargs: Any) -> None:
        ready.set()
        assert release.wait(45)
        raise repo.ChildRepoError("cannot import")

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        if "PARENT:" not in children_cli._first_task(body):
            if timeout:
                ready.set()
                release.wait(45)
            return launch_env.FINISH
        if not children_cli._turn(body):
            return "parallel", {"task": "LIVE"}
        assert ready.wait(45)
        assert stop.stop_session(parent, request_only=True).ok
        if not timeout:
            release.set()
        return "waiting"

    if timeout:
        monkeypatch.setattr(wait, "STOP_GRACE_S", 0)
    else:
        monkeypatch.setattr(results, "import_child", fail_import)
    try:
        assert runs.run(parent, reply) == 130
    finally:
        release.set()
    own = parent_stop._end(child)
    saved = child_dispatch.read_records(parent)[0].children[0]
    assert own["reason"] == ("interrupted" if timeout else "finish_session")
    assert saved.end and saved.end.status == ("stopped" if timeout else "finished")
    assert ("not imported" if timeout else "cannot import") in saved.import_error
