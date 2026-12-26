from __future__ import annotations

import concurrent.futures
import dataclasses
import pathlib

import pytest

from agent6 import child_records, directive, kinds
from agent6.harness import loop_conversation, loop_state
from agent6.harness.parallel import continuation as child_continuation
from agent6.harness.parallel import merge_request as child_merge
from agent6.harness.parallel import work as child_work
from agent6.sessions import child_dispatch
from agent6.tools import tool_errors
from tests.unit import test_children_background as background


@pytest.mark.parametrize("control", ["agent6", "model"])
def test_a_parent_continues_its_stopped_child(tmp_path: pathlib.Path, control: str) -> None:
    """The same child runs again, holds finish, and settles only its new usage."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = background._Children(repo, "parent")
    harness = background._harness(repo, tmp_path / "parent", None, children, max_turns=10)
    dispatcher = harness.parallel
    if control == "model":
        dispatcher.chain = dataclasses.replace(dispatcher.chain, ref=None)
    conversation = loop_conversation.Conversation()
    state = loop_state.LoopState(original_task="work", tool_calls=0)
    (sid,) = dispatcher.dispatch(
        conversation, 1, state, [directive.Segment(task="work", spec="")]
    ).children
    children.stop(sid, path="child.txt")
    dispatcher.settle(conversation, 2)
    previous = children.results[sid].result()
    continued: list[child_records.ChildTask] = []
    future: concurrent.futures.Future[child_records.ChildResult] = concurrent.futures.Future()

    def start(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        continued.extend(children)
        (running,) = child_dispatch.read_records(tmp_path / "parent")
        continuation = running.child(sid).continuation
        assert continuation is not None
        assert continuation.owner == "continuing-parent"
        assert group == "p1"
        assert at is None
        return [child_records.StartedChild(sid, future)]

    dispatcher.child_spawner = start
    dispatcher.execution_id = "continuing-parent"
    answer = child_work.steer(dispatcher, sid, "finish the test")
    assert "is starting in its kept clone" in answer
    assert continued[0].task == "work"
    assert child_work.unmerged(dispatcher) == ((sid, "starting"),)
    record = child_dispatch.read_records(tmp_path / "parent")[0]
    continuation = record.child(sid).continuation
    assert continuation is not None
    assert continuation.instruction == "finish the test"
    assert continuation.sequence == 1
    child_task = continued[0].continuation
    assert child_task is not None
    assert child_task.number == 1
    assert child_task.instruction == "finish the test"
    finished = dataclasses.replace(previous.end, status="finished", stopped_by="")
    future.set_result(dataclasses.replace(previous, end=finished, report="test complete"))
    dispatcher.settle(conversation, 3)
    assert not child_work.unmerged(dispatcher)
    assert not (repo / "child.txt").exists()
    if control == "agent6":
        child_merge.request(dispatcher, sid)
        dispatcher.settle(conversation, 4)
        assert (repo / "child.txt").exists()
    assert "test complete" in str(conversation.to_wire())
    assert not dispatcher.settle(conversation, 4)


@pytest.mark.parametrize("missing", ["permission", "spawner"])
def test_a_session_that_starts_no_child_says_that_it_continues_none(
    tmp_path: pathlib.Path, missing: str
) -> None:
    """It said that a continuation was unavailable, not which session refused it."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = background._Children(repo, "parent")
    dispatcher = background._harness(
        repo, tmp_path / "parent", None, children, max_turns=10
    ).parallel
    if missing == "permission":
        dispatcher.authority = dataclasses.replace(dispatcher.authority, work=False)
    else:
        dispatcher.child_spawner = None
    with pytest.raises(tool_errors.ToolError) as refused:
        child_continuation.start(dispatcher, "root-p1-l1", "go on")
    assert str(refused.value) == "this session cannot continue a child"


@pytest.mark.parametrize("control", ["agent6", "model"])
@pytest.mark.parametrize("blocked", ["pending merge", "sibling running", "usage"])
def test_continuation_refuses_before_start(
    tmp_path: pathlib.Path, control: str, blocked: str
) -> None:
    """A continuation cannot race a merge, replace a winner or bypass resource limits."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = background._Children(repo, "parent")
    harness = background._harness(repo, tmp_path / "parent", None, children, max_turns=10)
    dispatcher = harness.parallel
    if control == "model":
        dispatcher.chain = dataclasses.replace(dispatcher.chain, ref=None)
    conversation = loop_conversation.Conversation()
    state = loop_state.LoopState(original_task="work", tool_calls=0)
    (sid,) = dispatcher.dispatch(
        conversation, 1, state, [directive.Segment(task="work", spec="")]
    ).children
    children.stop(sid)
    dispatcher.settle(conversation, 2)
    record = child_dispatch.read_records(tmp_path / "parent")[0]
    child = record.child(sid)
    match = ""
    if blocked == "pending merge":
        child = child.model_copy(update={"merge_request": child_dispatch.MergeRequest()})
        match = "pending merge"
    elif blocked == "sibling running":
        record = record.model_copy(update={"state": "running"})
        match = "other attempts have not ended"
    elif blocked == "usage":
        child = child.model_copy(update={"usage": None})
        match = "usage is unknown"
    dispatcher.write(record.with_child(child))
    with pytest.raises(tool_errors.ToolError, match=match):
        child_work.steer(dispatcher, sid, "continue")
    assert children.results[sid].done()
    assert not child_work.unmerged(dispatcher) or blocked == "pending merge"


@pytest.mark.parametrize("control", ["agent6", "model"])
def test_a_second_attempt_keeps_its_number_on_continuation(
    tmp_path: pathlib.Path, control: str
) -> None:
    """Continuing attempt two does not start attempt one or forget its stopped sibling."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = background._Children(repo, "parent")
    harness = background._harness(repo, tmp_path / "parent", None, children, max_turns=10)
    dispatcher = harness.parallel
    if control == "model":
        dispatcher.chain = dataclasses.replace(dispatcher.chain, ref=None)
    conversation = loop_conversation.Conversation()
    state = loop_state.LoopState(original_task="work", tool_calls=0)
    first, second = dispatcher.dispatch(
        conversation, 1, state, [directive.Segment(task="work", spec="low:worker,medium:p/other")]
    ).children
    children.stop(first)
    children.stop(second)
    dispatcher.settle(conversation, 2)
    before = child_dispatch.read_records(tmp_path / "parent")[0].child(first)
    future: concurrent.futures.Future[child_records.ChildResult] = concurrent.futures.Future()

    def start(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        assert children[0].continuation == child_records.ChildContinuation(2, "continue", commits=1)
        assert background._config().child_settings(children[0].model) == kinds.ModelSettings(
            kinds.ModelRoute("p", "other"), "medium", None
        )
        return [child_records.StartedChild(second, future)]

    dispatcher.child_spawner = start
    child_work.steer(dispatcher, second, "continue")
    assert child_work.unmerged(dispatcher) == ((second, "starting"),)
    record = child_dispatch.read_records(tmp_path / "parent")[0]
    assert record.child(first) == before
    ended = children.results[second].result()
    finished = dataclasses.replace(ended.end, status="finished", stopped_by="")
    future.set_result(dataclasses.replace(ended, end=finished))
    dispatcher.settle(conversation, 3)
    assert not child_work.unmerged(dispatcher)
    assert not (repo / f"{second}.txt").exists()
    if control == "agent6":
        child_merge.request(dispatcher, second)
        dispatcher.settle(conversation, 4)
        assert (repo / f"{second}.txt").exists()
    assert not (repo / f"{first}.txt").exists()


def test_a_refused_restart_preserves_the_stopped_record(tmp_path: pathlib.Path) -> None:
    """A missing clone or other synchronous launch refusal keeps the stopped work available."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = background._Children(repo, "parent")
    harness = background._harness(repo, tmp_path / "parent", None, children, max_turns=10)
    dispatcher = harness.parallel
    conversation = loop_conversation.Conversation()
    state = loop_state.LoopState(original_task="work", tool_calls=0)
    (sid,) = dispatcher.dispatch(
        conversation, 1, state, [directive.Segment(task="work", spec="")]
    ).children
    children.stop(sid)
    dispatcher.settle(conversation, 2)
    before = child_dispatch.read_records(tmp_path / "parent")[0]

    def start(
        children: list[child_records.ChildTask], group: str, *, at: str | None = None
    ) -> list[child_records.StartedChild]:
        raise RuntimeError("child clone is missing")

    dispatcher.child_spawner = start
    with pytest.raises(tool_errors.ToolError, match="clone is missing"):
        child_work.steer(dispatcher, sid, "continue")
    after = child_dispatch.read_records(tmp_path / "parent")[0]
    assert after.children == before.children
    assert after.state == "complete"
    assert child_work.roster(dispatcher)[0].mergeable


@pytest.mark.parametrize("boundary", ["turn", "end"])
def test_a_continuation_that_never_starts_leaves_the_completed_record(
    tmp_path: pathlib.Path, boundary: str
) -> None:
    """A continuation stopped before its start replaced the child's merge and usage.

    The answer said the child "continues" while its process could still refuse to start.
    """
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = background._Children(repo, "parent")
    harness = background._harness(repo, tmp_path / "parent", None, children, max_turns=10)
    dispatcher = harness.parallel
    conversation = loop_conversation.Conversation()
    state = loop_state.LoopState(original_task="work", tool_calls=0)
    (sid,) = dispatcher.dispatch(
        conversation, 1, state, [directive.Segment(task="work", spec="")]
    ).children
    children.stop(sid)
    dispatcher.settle(conversation, 2)
    before = child_dispatch.read_records(tmp_path / "parent")[0]
    ended = children.results[sid].result()
    left = "$9.75"
    # The second round continues the restored record: its usage is known and its number free.
    for turn in (3, 4):
        assert child_work.steer(dispatcher, sid, "continue") == (
            f"[parallel] child {sid} is starting in its kept clone. Its budget is what this"
            f" session had left: max_usd {left}. A notice arrives if the child cannot start."
            " read_background shows the child's state."
        )
        continuation = child_dispatch.read_records(tmp_path / "parent")[0].child(sid).continuation
        assert continuation is not None and continuation.sequence == 1
        children.results[sid].set_result(
            child_records.ChildResult(
                spec=ended.spec,
                session_dir=ended.session_dir,
                branch=ended.branch,
                end=child_records.ChildEnd(
                    "never_started",
                    stopped_by="parent",
                    error="stopped by its parent before reporting its start; its process stopped",
                ),
                pid=4242,
            )
        )
        if boundary == "turn":
            assert dispatcher.settle(conversation, turn)
            assert f"child {sid} could not continue: stopped by its parent" in str(
                conversation.to_wire()
            )
        else:
            dispatcher.close(turn)
            dispatcher = background._harness(
                repo, tmp_path / "parent", None, children, max_turns=10
            ).parallel
            left = "$10.00"  # the next execution's own meter
        assert not dispatcher.open
        after = child_dispatch.read_records(tmp_path / "parent")[0]
        assert after.children == before.children
        assert (after.state, after.message, after.delivered) == ("complete", before.message, True)
    assert child_work.roster(dispatcher)[0].mergeable
