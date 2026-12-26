from __future__ import annotations

import dataclasses
import pathlib

import pytest

from agent6 import child_records, directive
from agent6.harness import loop_conversation, loop_state, toolset
from agent6.harness.parallel import recovery as parallel_recovery
from agent6.harness.parallel import work as child_work
from agent6.sessions import child_dispatch
from agent6.tools import tool_errors
from agent6.viewmodel import receipt
from tests.unit import test_children_background as background


def test_a_stopped_child_merges_only_after_the_requested_boundary(tmp_path: pathlib.Path) -> None:
    """A requested merge holds finish until the boundary and is delivered once."""
    harness, children, graph = background._listed_task(tmp_path)
    repo = children.repo
    dispatcher = harness.parallel
    assert harness.tool_turn
    conversation, _, _ = harness.tool_turn
    (sid,) = child_work.ChildWork(harness).start("", "", task_id="0002").children
    children.stop(sid, path="child.txt")
    dispatcher.settle(conversation, 2)
    assert {node.status for node in graph.nodes().values()} == {"pending"}
    note = graph.get("0002").notes
    assert "stopped by its parent" in note
    before = dispatcher.chain.tip()

    def names() -> list[str]:
        return [t.name for t in toolset.tool_definitions(harness.dispatcher)]

    assert "merge_child" in names()
    answer = harness.dispatcher.dispatch("merge_child", {"id": sid})
    assert sid in str(answer.to_wire())
    assert dispatcher.chain.tip() == before
    assert child_work.unmerged(dispatcher) == ((sid, "merge requested"),)
    dispatcher.settle(conversation, 3)
    assert (repo / "child.txt").is_file()
    assert {node.status for node in graph.nodes().values()} == {"pending"}
    node = graph.nodes()["0002"]
    assert node.notes.splitlines() == [
        note,
        f"Requested merge of {sid}: merged into parent chain at {node.commit_sha[:12]}",
    ]
    assert node.awaiting_mark
    assert "merge_child" not in names()
    assert not child_work.unmerged(dispatcher)
    assert not dispatcher.settle(conversation, 4)
    assert len(background._events(graph.layout.session_dir, "parallel.child_merged")) == 1


def test_a_receipts_source_tip_is_the_chain_tip_after_each_merge(tmp_path: pathlib.Path) -> None:
    """The rows of a finished child's merge and of a requested one each name the chain's tip."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = background._Children(repo, "parent")
    harness = background._harness(repo, tmp_path / "parent", None, children, max_turns=10)
    dispatcher = harness.parallel
    conversation = loop_conversation.Conversation()
    state = loop_state.LoopState(original_task="work", tool_calls=0)
    one, two = (
        dispatcher.dispatch(
            conversation, 1, state, [directive.Segment(task=task, spec="")]
        ).children[0]
        for task in ("one", "two")
    )
    children.stop(two, path="two.txt")
    children.end(one, path="one.txt")
    dispatcher.settle(conversation, 2)
    finished = receipt.read_receipt(tmp_path / "parent", repo).source_tip
    assert finished == dispatcher.chain.tip()
    harness.dispatcher.dispatch("merge_child", {"id": two})
    dispatcher.settle(conversation, 3)
    requested = receipt.read_receipt(tmp_path / "parent", repo).source_tip
    assert requested == dispatcher.chain.tip() != finished


@pytest.mark.parametrize("conflict", [False, True])
def test_a_requested_merge_survives_resume(tmp_path: pathlib.Path, conflict: bool) -> None:
    """Recovery merges a pending request, or reports conflicting files without changing the tree."""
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
    children.end(sid, path="README.md", text="child\n", stopped_by="")
    dispatcher.settle(conversation, 2)
    harness.dispatcher.dispatch("merge_child", {"id": sid})
    if conflict:
        (repo / "README.md").write_text("parent\n")
        dispatcher.chain.commit("parent edit")
    before = dispatcher.chain.tip()
    resumed = background._harness(repo, tmp_path / "parent", None, children, max_turns=10)
    parallel_recovery.reconcile(resumed.parallel, state, conversation, turn=3)
    record = child_dispatch.read_records(tmp_path / "parent")[0]
    end, merge = record.child(sid).end, record.child(sid).merge
    assert end is not None and merge is not None
    # A stopped child reads stopped whether or not its merge on request went through.
    assert end.status == "stopped"
    if conflict:
        assert resumed.parallel.chain.tip() == before
        assert (repo / "README.md").read_text() == "parent\n"
        assert "README.md" in str(conversation.to_wire())
        assert f"agent6/{sid}" in str(conversation.to_wire())
        assert merge.status == "retained"
        request = record.child(sid).merge_request
        assert request is not None and request.result == child_records.ChildMerge(
            "conflict", conflicts=("README.md",)
        )
    else:
        assert (repo / "README.md").read_text() == "child\n"
        assert merge.status == "merged"


def test_merge_child_is_refused_without_stopped_work(tmp_path: pathlib.Path) -> None:
    """A hidden merge tool cannot merge an arbitrary ref or another run's child."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = background._Children(repo, "parent")
    harness = background._harness(repo, tmp_path / "parent", None, children, max_turns=10)
    assert "merge_child" not in [t.name for t in toolset.tool_definitions(harness.dispatcher)]
    with pytest.raises(tool_errors.ToolError):
        harness.dispatcher.dispatch("merge_child", {"id": "other-p1-l1"})


@pytest.mark.parametrize("control", ["agent6", "model"])
def test_merge_child_respects_git_ownership(tmp_path: pathlib.Path, control: str) -> None:
    """Model-owned git never exposes or accepts merge_child, even with stopped work."""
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
    cfg = harness.dispatcher.config.model_copy(
        update={"git": harness.dispatcher.config.git.model_copy(update={"control": control})}
    )
    harness.dispatcher._config = cfg
    if control == "model":
        dispatcher.chain = dataclasses.replace(dispatcher.chain, ref=None)
        assert "merge_child" not in [t.name for t in toolset.tool_definitions(harness.dispatcher)]
        with pytest.raises(tool_errors.ToolError, match=r"git\.control"):
            harness.dispatcher.dispatch("merge_child", {"id": sid})
    else:
        assert "merge_child" in [t.name for t in toolset.tool_definitions(harness.dispatcher)]


@pytest.mark.parametrize("reason", ["running", "winner", "dirty", "pending"])
def test_an_explicit_merge_preserves_one_merge_per_task(
    tmp_path: pathlib.Path, reason: str
) -> None:
    """An explicit merge cannot race another attempt or overwrite uncommitted work."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    children = background._Children(repo, "parent")
    harness = background._harness(repo, tmp_path / "parent", None, children, max_turns=10)
    dispatcher = harness.parallel
    conversation = loop_conversation.Conversation()
    state = loop_state.LoopState(original_task="work", tool_calls=0)
    one, two = dispatcher.dispatch(
        conversation, 1, state, [directive.Segment(task="work", spec="2")]
    ).children
    children.stop(one)
    if reason == "winner":
        children.end(two, path="winner.txt")
    elif reason != "running":
        children.stop(two)
    dispatcher.settle(conversation, 2)
    if reason == "dirty":
        dispatcher.chain = dataclasses.replace(dispatcher.chain, per_turn=False)
        (repo / "README.md").write_text("uncommitted\n")
    elif reason == "pending":
        harness.dispatcher.dispatch("merge_child", {"id": two})
    with pytest.raises(
        tool_errors.ToolError, match="another attempt returned" if reason == "winner" else None
    ):
        harness.dispatcher.dispatch("merge_child", {"id": one})
    assert not (repo / f"{one}.txt").exists()
