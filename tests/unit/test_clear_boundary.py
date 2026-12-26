"""Check a clear against an actual opening and the turn that consumes it."""

from __future__ import annotations

import concurrent.futures
import json
import pathlib
import threading
from typing import Any
from unittest import mock

import pytest

from agent6 import child_records, directive, kinds, media
from agent6.config import model as config_model
from agent6.harness import loop_opening, operator_bridge
from agent6.harness.compaction import window
from agent6.providers import provider_types
from agent6.sessions import event_log, ipc
from agent6.tools import results
from tests import harness_env
from tests.unit import test_clear as clear
from tests.unit import test_cold_start as cold
from tests.unit import test_cold_start_rule as rules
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


def _ready(tmp_path: pathlib.Path) -> pathlib.Path:
    (tmp_path / "manifest.json").write_text("{}")
    snapshot = tmp_path / "loop_state.json"
    snapshot.write_text(
        test_harness._resume_snapshot(
            messages=cold._history().to_wire(snapshot=True), original_task="Original goal."
        ).model_dump_json()
    )
    return snapshot


@pytest.mark.parametrize("due", ["size", "cold"])
def test_clear_takes_precedence_over_automatic_summary(tmp_path: pathlib.Path, due: str) -> None:
    path = tmp_path / "logs.jsonl"
    previous = rules.request(model="other" if due == "cold" else "m")
    path.write_text(json.dumps(previous) + "\n")
    worker = mock.Mock()
    helper = mock.Mock()
    worker.call.return_value = test_harness._resp("Done")
    helper.call.return_value = test_harness._resp("Automatic summary")
    wf = test_harness._wf(
        config=config_model.Config(),
        provider=worker,
        media_input=media.InputCapabilities(kinds.ModelRoute("p", "m")),
        max_turns=1,
        events=event_log.EventSink(path),
        resume_state_path=_ready(tmp_path),
        compaction=window.CompactionSettings(
            cold_start="summarize",
            summarize_at_chars=1 if due == "size" else 10**9,
            keep_recent_turns=0,
            summarizer="helper",
            helper=helper,
            helper_context_tokens=100000,
        ),
        bridge=operator_bridge.OperatorBridge(
            clear_requested=lambda: ipc.clear_requested(tmp_path),
            take_clear=lambda: ipc.take_clear_request(tmp_path),
        ),
    )
    assert ipc.request_clear(tmp_path)
    wf.resume(steer="Continue")
    helper.call.assert_not_called()
    worker.call.assert_called_once()
    assert clear._NOTICE in str(worker.call.call_args.kwargs["messages"])
    assert [
        e["type"]
        for e in clear._events(tmp_path)
        if e["type"] in ("compact.cleared", "compact.summarize.call", "compact.cold_start")
    ] == ["compact.cleared"]


@pytest.mark.parametrize("endpoint", [False, True])
@mock.patch.object(loop_opening, "prepare_prompt", harness_env.fixed_prompt)
def test_consecutive_clears_preempt_idle_summaries(tmp_path: pathlib.Path, endpoint: bool) -> None:
    requests: list[str] = []

    def worker(**kwargs: Any) -> provider_types.ProviderResponse:
        requests.append(str(kwargs["messages"]))
        if len(requests) == 3:
            return test_harness._resp("Done")
        key = f"turn_{len(requests)}"
        return test_harness._tool_resp("read_file", {"path": key}, tool_id=key)

    def dispatch(name: str, args: dict[str, Any], **kwargs: Any) -> results.RawResult:
        assert wf.tool_turn is not None
        deadline = wf.tool_turn[1].idle_deadline
        assert deadline is not None
        assert ipc.request_clear(tmp_path)
        assert not deadline.callback()
        return results.RawResult({"content": f"result for {args['path']}"})

    wf = test_harness._wf(
        config=config_model.Config(),
        provider=mock.Mock(call=worker),
        dispatcher=mock.MagicMock(
            dispatch=dispatch, last_verification=None, execution_id="run", verify_withheld=False
        ),
        max_turns=3,
        resume_state_path=_ready(tmp_path),
        events=event_log.EventSink(tmp_path / "logs.jsonl"),
        compaction=window.CompactionSettings(
            endpoint=provider_types.EndpointCompaction(writes_summary=endpoint),
            idle=window.IdleCompaction("p", 1, 0),
        ),
        bridge=operator_bridge.OperatorBridge(
            clear_requested=lambda: ipc.clear_requested(tmp_path),
            take_clear=lambda: ipc.take_clear_request(tmp_path),
        ),
    )
    wf.resume(steer="Continue")
    first, second, third = requests
    assert "Old evidence" in first and "Old evidence" not in second
    assert "result for turn_1" in second and "turn_1" not in third
    assert "result for turn_2" in third
    assert second.count(clear._NOTICE) == third.count(clear._NOTICE) == 1
    assert [
        e["type"]
        for e in clear._events(tmp_path)
        if e["type"] in ("compact.cleared", "compact.summarize.call")
    ] == ["compact.cleared", "compact.cleared"]
    assert not ipc.clear_requested(tmp_path)
