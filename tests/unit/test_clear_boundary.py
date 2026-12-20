"""Check a clear against an actual opening and the turn that consumes it."""

from __future__ import annotations

import concurrent.futures
import pathlib
import threading
from typing import Any
from unittest import mock

from agent6 import child_records, directive
from agent6.config import model as config_model
from agent6.harness import operator_bridge
from agent6.harness.compaction import window
from agent6.providers import provider_types
from agent6.sessions import event_log, ipc
from agent6.tools import results
from tests.unit import test_clear as clear
from tests.unit import test_fork_checkpoint as checkpoints
from tests.unit import test_harness


def test_endpoint_clear_keeps_opening_files_and_running_child(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "repo"
    checkpoints._git_repo(root)
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text("{}")
    entered = threading.Event()
    stop = threading.Event()

    def child(identity: str) -> child_records.ChildResult:
        entered.set()
        stop.wait()
        return child_records.ChildResult(
            spec=child_records.ChildSpec(1, identity, tmp_path, None),
            session_dir=tmp_path,
            branch="b",
            end=child_records.ChildEnd("stopped", stopped_by="parent"),
        )

    def spawn(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        identity = f"run-{group}-l1"
        job = pool.submit(child, identity)
        entered.wait()
        return [child_records.StartedChild(identity, job, stop.set)]

    calls: list[list[dict[str, Any]]] = []

    def worker(**kwargs: Any) -> provider_types.ProviderResponse:
        calls.append(kwargs["messages"])
        if len(calls) < 3:
            key = "old" if len(calls) == 1 else "new"
            return test_harness._tool_resp("read_file", {"path": key}, tool_id=key)
        assert clear._NOTICE in str(calls[-1])
        assert not stop.is_set() and wf.parallel.running() == 1
        assert "running children=1" in str(calls[-1])
        assert (root / "seed.txt").read_bytes() == b"edited\n"
        assert (root / "new.txt").read_bytes() == b"new\n"
        return test_harness._resp("Done")

    def dispatch(name: str, args: dict[str, Any], **kwargs: Any) -> results.RawResult:
        if args["path"] == "old":
            return results.RawResult({"content": "Old evidence"})
        assert wf.tool_turn is not None
        conversation, state, turn = wf.tool_turn
        wf.parallel.dispatch(
            conversation, turn, state, [directive.Segment(spec="", task="inspect")]
        )
        assert wf.parallel.running() == 1
        (root / "seed.txt").write_bytes(b"edited\n")
        (root / "new.txt").write_bytes(b"new\n")
        assert ipc.request_clear(run)
        return results.RawResult({"content": "Unread evidence"})

    wf = test_harness._wf(
        root=root,
        dispatcher=mock.MagicMock(
            dispatch=dispatch, last_verification=None, execution_id="run", verify_withheld=False
        ),
        config=config_model.Config(),
        provider=mock.Mock(call=worker),
        max_turns=3,
        events=event_log.EventSink(run / "logs.jsonl"),
        resume_state_path=run / "loop_state.json",
        compaction=window.CompactionSettings(
            endpoint=provider_types.EndpointCompaction(writes_summary=True),
            keep_operator_messages=0,
            keep_recent_chars=0,
        ),
        bridge=operator_bridge.OperatorBridge(
            child_spawner=spawn,
            clear_requested=lambda: ipc.clear_requested(run),
            take_clear=lambda: ipc.take_clear_request(run),
        ),
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        try:
            wf.run(clear._TASK)
            assert stop.is_set()
        finally:
            stop.set()
    initial, before, after = calls
    assert "Old evidence" in str(before) and "Old evidence" not in str(after)
    assert "Unread evidence" in str(after)
    opening = initial[0]["content"][0]["text"]
    assert opening.startswith(f"TASK:\n{clear._TASK}\n")
    assert after[0]["content"][0]["text"] == opening
