"""A failed import and a forced drain do not determine a child's end."""

from __future__ import annotations

import json
import pathlib
import re
import threading
from typing import Any

import pytest

from agent6 import child_records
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
    parent = parent_stop.prepare(tmp_path, monkeypatch)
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


def test_rank_skips_a_finished_child_that_failed_to_import(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A judge could crown work that never reached the parent, so nothing merged."""
    parent = parent_stop.prepare(tmp_path, monkeypatch)
    import_child = results.import_child
    judged: list[str] = []

    def import_second(
        res: child_records.Launched, *args: Any, **kwargs: Any
    ) -> child_records.Imported:
        if res.session_dir.name == f"{parent.name}-p1-l1":
            raise repo.ChildRepoError("cannot import")
        return import_child(res, *args, **kwargs)

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        task = children_cli._first_task(body)
        if ids := re.findall(r"^ATTEMPT (\S+)$", task, re.MULTILINE):
            judged.extend(ids)
            return json.dumps({"order": ids, "summary": "the first reads best"})
        if not children_cli._turn(body):
            return "apply_edit", {"path": "work", "new_string": "done"}
        return launch_env.FINISH

    monkeypatch.setattr(results, "import_child", import_second)
    code = runs.run(parent, reply, "--parallel", "2", judges=("default",))
    (record,) = [r for r in child_dispatch.read_records(parent) if r.ranking]
    failed, good = record.children
    assert failed.end and failed.end.status == "finished"
    assert "cannot import" in failed.import_error
    assert failed.merge and failed.merge.status == "failed"
    assert record.ranking
    assert not judged, (judged, record.ranking, good.merge)
    assert record.ranking.order == (good.session_id,)
    assert record.ranking.winner == good.session_id
    assert good.merge and good.merge.status == "merged"
    assert pathlib.Path("work").read_text() == "done"
    assert code == 0
