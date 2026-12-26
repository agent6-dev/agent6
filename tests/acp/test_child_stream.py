"""The notices an editor receives about a child of its session."""

from __future__ import annotations

import pathlib
from typing import Any
from unittest import mock

import pytest

from agent6 import child_records
from agent6.app.parallel import child_runtime
from agent6.ui.acp import child_stream


def test_a_childs_execution_total_counts_its_settled_reviewers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The token total covers the settled reviewers the spend beside it already counts."""
    runtimes: list[child_runtime.ChildRuntime] = []

    def build(*_: object, runtime: child_runtime.ChildRuntime, **parent: object) -> None:
        assert (parent["session_id"], parent["execution_id"]) == ("parent", "e")
        runtimes.append(runtime)

    monkeypatch.setattr(child_stream.children, "build_parent_spawner", build)
    said: list[str] = []
    child_stream.parent_spawner(
        mock.Mock(),
        frozenset(),
        tmp_path,
        tmp_path,
        "run",
        "parent",
        "e",
        None,
        False,
        mock.Mock(),
        mock.Mock(),
        say=said.append,
    )
    spec = child_records.ChildSpec(1, "child", tmp_path, None)
    row: dict[str, Any] = {
        "type": "budget.update",
        "usd_total": 0.5,
        "input_total": 10,
        "output_total": 2,
        "input_settled_children": 30,
        "output_settled_children": 5,
    }
    observe = runtimes[0].observe
    assert observe is not None
    observe(spec)(row)
    assert any("attempt 1 child: execution total: tokens in=40 out=7 · " in s for s in said), said
