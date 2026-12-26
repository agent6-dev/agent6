# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A read without an id names the children that run and the ten that ended last."""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from agent6 import budget_usage, child_records
from agent6.harness import loop, loop_conversation, loop_state
from agent6.harness.parallel import work as child_work
from agent6.tools import schema
from tests.unit import test_children_background as background


def _parent(
    tmp_path: pathlib.Path, *, children: int
) -> tuple[loop.Harness, background._Children, list[str]]:
    """Start the children, one task each, and return their ids in dispatch order."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    spawned = background._Children(repo, "run")
    wf = background._harness(repo, tmp_path / "run", background._Script(), spawned, max_turns=2)
    wf.parallel.concurrency = 40
    wf.tool_turn = (
        loop_conversation.Conversation(),
        loop_state.LoopState(original_task="t", tool_calls=0),
        1,
    )
    work = child_work.ChildWork(wf)
    return wf, spawned, [work.start(f"task {n}", "").children[0] for n in range(1, children + 1)]


def _end(spawned: background._Children, sid: str, at: float | None) -> None:
    """End a child at a time its journal recorded, or at none."""
    spawned.results[sid].set_result(
        child_records.ChildResult(
            child_records.ChildSpec(1, sid, pathlib.Path("/nowhere"), None),
            pathlib.Path("/nowhere"),
            "",
            child_records.ChildEnd("finished", context=child_records.ChildContext(last_run_at=at)),
            usage=budget_usage.UsageSettlement(usd=0.0, usd_partial=False, tokens=0),
        )
    )


def _settle(wf: loop.Harness) -> None:
    assert wf.tool_turn is not None
    wf.parallel.settle(wf.tool_turn[0], 2)


def _read(wf: loop.Harness, **args: Any) -> dict[str, Any]:
    return wf.dispatcher.dispatch("read_background", args).to_wire()


def _ids(lines: list[str]) -> list[str]:
    """Return the id each roster line opens with."""
    return [line[1:].partition("]")[0] for line in lines if line.startswith("[")]


@pytest.mark.parametrize("wait", [{"wait_s": 0}, {"wait_s": 0.01}], ids=["read", "wait"])
def test_the_roster_lists_ten_ended_children_and_counts_the_rest(
    tmp_path: pathlib.Path, wait: dict[str, float]
) -> None:
    """Without an id the tool listed every child that ever ended, whatever became of its work.

    The time of the end decides, not the dispatch; the lines keep the order of the dispatch.
    """
    wf, spawned, ids = _parent(tmp_path, children=13)
    running = ids[5]
    ended = [sid for sid in ids if sid != running]
    # The first child ended last, and the second and third ended first.
    times = [2000.0, *(1000.0 + n for n in range(1, 12))]
    for sid, at in zip(ended, times, strict=True):
        _end(spawned, sid, at)
    _settle(wf)

    result = wf.dispatcher.dispatch("read_background", dict(wait))
    lines = result.to_wire()["children"]

    assert len(lines) == 12 and lines[-1] == "2 ended earlier"
    assert _ids(lines) == [sid for sid in ids if sid not in (ids[1], ids[2])]
    # The operator's one-line summary counts every child, as before.
    assert result.summary() == "13 background"
    # A child the roster leaves out is still read by its id, and no tool shows the time.
    read = _read(wf, id=ids[1], wait_s=0)
    assert (read["id"], read["state"], read["task"]) == (ids[1], "no changes to merge", "task 2")
    assert "ended_at" not in read
    spawned.end(running)
    wf.parallel.close(3)


def test_ten_ended_children_need_no_count(tmp_path: pathlib.Path) -> None:
    wf, spawned, ids = _parent(tmp_path, children=11)
    for n, sid in enumerate(ids[:10]):
        _end(spawned, sid, 1000.0 + n)
    _settle(wf)
    assert _ids(_read(wf, wait_s=0)["children"]) == ids
    assert len(_read(wf, wait_s=0)["children"]) == 11
    spawned.end(ids[10])
    wf.parallel.close(3)


def test_a_child_without_a_time_is_the_oldest_and_a_new_end_the_newest(
    tmp_path: pathlib.Path,
) -> None:
    """The end of a child whose task is pending is in its watch alone until the next boundary."""
    wf, spawned, ids = _parent(tmp_path, children=12)
    for n, sid in enumerate(ids[:11]):
        # The last two of these left no time: they count as older than any that has one.
        _end(spawned, sid, None if n >= 9 else 1000.0 + n)
    _settle(wf)
    assert _ids(_read(wf, wait_s=0)["children"]) == [s for s in ids if s != ids[9]]
    # It ended after the last boundary: no record holds the end yet.
    _end(spawned, ids[11], 3000.0)
    lines = _read(wf, wait_s=0)["children"]
    assert _ids(lines) == [s for s in ids if s not in (ids[9], ids[10])]
    assert lines[-1] == "2 ended earlier" and "ended, task pending" in lines[-2]
    _settle(wf)


def test_the_description_says_which_children_a_read_lists() -> None:
    assert (
        "With no `id`, `children` lists one line per child that has not ended and per child of the"
        " ten that ended last, then `N ended earlier` when more ended."
    ) in schema.ReadBackgroundInput.CHILDREN_NOTE
