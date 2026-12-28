# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""DAG dependency edges at the LLM-facing layer: `depends_on` rides `add_task` and `update_task`.

Curator semantics (cycles, the journal op, focus gating) are covered by test_graph_curator.py and
test_harness.py.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import pytest

from agent6.config import model as config_model
from agent6.graph import curator as graph_curator
from agent6.graph import models
from agent6.harness import toolset
from agent6.harness.tasks import operator_tasks
from agent6.sessions import layout
from agent6.tools import dispatch, schema, tool_errors

_VALID_TOML = """
[agent6]
config_version = 1
[providers.anthropic]
backend = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
[models.worker]
model = "anthropic/x"
[models.reviewer]
model = "anthropic/x"
[harness]
verify.command = ["true"]
"""

_B = "01" + "B" * 24


def _config(tmp_path: pathlib.Path) -> config_model.Config:
    p = tmp_path / "agent6.toml"
    p.write_text(_VALID_TOML, encoding="utf-8")
    return config_model.load_config(p)


def _curator(tmp_path: pathlib.Path) -> graph_curator.GraphCurator:
    return graph_curator.GraphCurator(
        layout.SessionLayout(state_dir=tmp_path / ".agent6", session_id="run1")
    )


def test_no_separate_dependency_tool_and_both_carriers_expose_depends_on(
    tmp_path: pathlib.Path,
) -> None:
    """No mode lists an `add_dependency` tool; both carriers' schemas expose `depends_on`."""
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path))
    for mode in ("run", "plan", "ask", "machine", "read_only"):
        names = {t.name for t in toolset.tool_definitions(d, mode=mode)}
        assert "add_dependency" not in names, mode
    assert "depends_on" in schema.DagAddTaskInput.model_json_schema()["properties"]
    assert "depends_on" in schema.DagUpdateTaskInput.model_json_schema()["properties"]


def test_add_task_carries_depends_on_to_the_node(tmp_path: pathlib.Path) -> None:
    cur = _curator(tmp_path)
    root = cur.add_subtask(
        models.AddSubtaskIntent(
            parent_id=None, draft=models.TaskNodeDraft(title="root", created_by="planner")
        )
    )
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path), curator=cur)
    d.set_run_root_node_id(root.id)
    a = d.dispatch("add_task", {"title": "first"}).to_wire()
    b = d.dispatch("add_task", {"title": "second", "depends_on": [a["id"]]}).to_wire()
    assert list(cur.nodes()[b["id"]].depends_on) == [a["id"]]


def test_update_task_appends_edges_without_a_status(tmp_path: pathlib.Path) -> None:
    cur = _curator(tmp_path)
    root = cur.add_subtask(
        models.AddSubtaskIntent(
            parent_id=None, draft=models.TaskNodeDraft(title="root", created_by="planner")
        )
    )
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path), curator=cur)
    d.set_run_root_node_id(root.id)
    a = d.dispatch("add_task", {"title": "first"}).to_wire()
    b = d.dispatch("add_task", {"title": "second"}).to_wire()
    out = d.dispatch("update_task", {"id": b["id"], "depends_on": [a["id"]]}).to_wire()
    # Status untouched, the edge landed, and the result names it.
    assert out == {
        "id": b["id"],
        "status": "pending",
        "title": "second",
        "depends_on": [a["id"]],
    }
    json.dumps(out)  # the loop JSONs the result for the model; must not raise


def test_update_task_with_neither_status_nor_edges_refuses(tmp_path: pathlib.Path) -> None:
    cur = _curator(tmp_path)
    root = cur.add_subtask(
        models.AddSubtaskIntent(
            parent_id=None, draft=models.TaskNodeDraft(title="root", created_by="planner")
        )
    )
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path), curator=cur)
    d.set_run_root_node_id(root.id)
    a = d.dispatch("add_task", {"title": "first"}).to_wire()
    with pytest.raises(tool_errors.ToolError, match="status and/or depends_on"):
        d.dispatch("update_task", {"id": a["id"]})


def test_update_task_surfaces_cycle_rejection(tmp_path: pathlib.Path) -> None:
    cur = _curator(tmp_path)
    root = cur.add_subtask(
        models.AddSubtaskIntent(
            parent_id=None, draft=models.TaskNodeDraft(title="root", created_by="planner")
        )
    )
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path), curator=cur)
    d.set_run_root_node_id(root.id)
    a = d.dispatch("add_task", {"title": "first"}).to_wire()
    b = d.dispatch("add_task", {"title": "second", "depends_on": [a["id"]]}).to_wire()
    with pytest.raises(tool_errors.ToolError, match="cycle"):
        d.dispatch("update_task", {"id": a["id"], "depends_on": [b["id"]]})


def test_depends_on_ids_validate_at_the_schema(tmp_path: pathlib.Path) -> None:
    cur = _curator(tmp_path)
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path), curator=cur)
    with pytest.raises(tool_errors.ToolError):
        d.dispatch("update_task", {"id": _B, "depends_on": ["short"]})
    assert not cur.nodes()  # rejected at the schema, never reached the curator


def test_status_and_edges_apply_together(tmp_path: pathlib.Path) -> None:
    cur = _curator(tmp_path)
    root = cur.add_subtask(
        models.AddSubtaskIntent(
            parent_id=None, draft=models.TaskNodeDraft(title="root", created_by="planner")
        )
    )
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path), curator=cur)
    d.set_run_root_node_id(root.id)
    a = d.dispatch("add_task", {"title": "first"}).to_wire()
    b = d.dispatch("add_task", {"title": "second"}).to_wire()
    out = d.dispatch(
        "update_task", {"id": b["id"], "status": "in_progress", "depends_on": [a["id"]]}
    ).to_wire()
    assert out["status"] == "in_progress" and out["depends_on"] == [a["id"]]


def _drop(*_args: object) -> None:
    """Journal nothing."""


def test_list_tasks_wire_shape_is_stable(tmp_path: pathlib.Path) -> None:
    """The list_tasks result is a frozen wire surface, JSON'd verbatim to the model.

    A row names its rationale right after the title, whole, unless it is empty or the title
    again: the model that saved it read no reason for its tasks after a compaction. A real
    curator and dispatcher drive it, over a root the harness seeded.
    """
    cur = _curator(tmp_path)
    harness_side = operator_tasks.OperatorTasks(
        curator=cur, log=lambda _: None, emit=_drop, emit_graph_snapshot=lambda: None
    )
    root = harness_side.seed_root("root")
    assert root is not None
    d = dispatch.ToolDispatcher(root=tmp_path, config=_config(tmp_path), curator=cur)
    d.set_run_root_node_id(root)
    why = "The parser and the linter both need it.\nThe lexer does not."
    a = d.dispatch(
        "add_task",
        {
            "title": "review providers",
            "rationale": why,
            "acceptance": "no bugs left",
            "relevant_paths": ["a.py"],
        },
    ).to_wire()["id"]
    b = d.dispatch(
        "add_task", {"title": "review sandbox", "rationale": "review sandbox", "depends_on": [a]}
    ).to_wire()["id"]
    c = d.dispatch("add_task", {"title": "review tests"}).to_wire()["id"]
    d.dispatch("update_task", {"id": a, "status": "in_progress"})

    out = d.dispatch("list_tasks", {}).to_wire()

    def row(node_id: str, parent: str | None, title: str, **over: object) -> dict[str, object]:
        nothing: list[str] = []
        fields: dict[str, object] = {
            "status": "pending",
            "acceptance": "",
            "relevant_paths": nothing,
            "depends_on": nothing,
        }
        rationale = {"rationale": over.pop("rationale")} if "rationale" in over else {}
        named = {"id": node_id, "parent_id": parent, "title": title, **rationale}
        return {**named, **fields, **over, "standing": False}

    # The bytes: they pin the order of a row's keys too, and that nothing is a tuple.
    assert json.dumps(out) == json.dumps(
        {
            "tasks": [
                row(root, None, "root"),
                row(
                    a,
                    root,
                    "review providers",
                    rationale=why,
                    status="in_progress",
                    acceptance="no bugs left",
                    relevant_paths=["a.py"],
                ),
                row(b, root, "review sandbox", depends_on=[a]),
                row(c, root, "review tests"),
            ],
            "count": 4,
        }
    )

    # The status filter narrows tasks and count together.
    filtered = d.dispatch("list_tasks", {"status": "in_progress"}).to_wire()
    assert filtered["count"] == 1
    assert [t["id"] for t in filtered["tasks"]] == [a]


def test_default_dag_prompt_records_completion_without_a_verify_verdict() -> None:
    from agent6.prompts import loop

    expected = """<dag-rules>
add_task / update_task / list_tasks keep a persistent task breakdown.
A task is not ready until its dependencies are settled (passed, skipped
or obsolete). The harness marks the focus task in_progress.
passed records completion.
</dag-rules>"""
    assert loop.dag_rules_block(decompose=False, task_finish_retries=3) == expected


@pytest.mark.parametrize(
    ("retries", "returns"),
    [
        (0, ""),
        (1, "once"),
        (5, "5 times"),
    ],
)
def test_the_decompose_prompt_counts_what_the_role_sets(retries: int, returns: str) -> None:
    """The block said `three times` whatever the role's `task_finish_retries` was.

    Then it gave the role's count for a task that the operator queued, which has its own.
    """
    from agent6.harness import finish_gates
    from agent6.prompts import loop

    if returns:
        returns = (
            " `finish_session` returns while a\n"
            f"  task is open: at most {returns} for subtasks you added, at most"
            f" {finish_gates.OPERATOR_TASK_RETRIES} times for\n"
            "  tasks the operator queued, one count for both."
        )

    expected = f"""<decompose-first>
This run plans in the task DAG before it edits, then works it one
task at a time.

- The plan: 2-5 top-level phases (`add_task(title, acceptance=...)`, e.g.
  "investigate", "implement X", "wire up Y", "verify"), each multi-step
  phase holding its steps as children (`add_task(title, parent_id=<phase
  id>, acceptance=...)`; `add_task` returns the id). `title` is a short
  imperative, `acceptance` the verifiable condition the task is done;
  what must be understood before coding is an investigate phase, ordered
  first. `depends_on` declares a task that cannot start before another
  lands; the harness surfaces a task only once its dependencies are settled
  (passed, skipped or obsolete).
- The work: the harness surfaces the current task as a
  `<harness topic="focus">` banner when it changes. An investigate task ends
  with its finding carried forward; a coding task with the edit and a check
  of its acceptance.
  `update_task(id, status="passed")` when its acceptance holds moves the
  focus to the next task; a phase with children takes the same call once
  they are settled.
- A task that turns out larger than its line gets child subtasks
  (`parent_id=<its id>`) at the point of most context, then those run.
- New work found along the way is an `add_task`; a subtask no longer
  needed is `obsolete` or `skipped`.{returns}
</decompose-first>"""
    assert loop.dag_rules_block(decompose=True, task_finish_retries=retries) == expected


def test_update_task_refuses_a_note_without_a_status(
    tmp_path: pathlib.Path, tool_context: dispatch.ToolContext
) -> None:
    """update_task refuses a note without a status.

    The graph records a note on a status change only.
    """
    from agent6.tools import dag_tools

    curator = graph_curator.GraphCurator(
        layout.SessionLayout(state_dir=tmp_path / ".agent6", session_id="run1")
    )
    root = curator.add_subtask(
        models.AddSubtaskIntent(
            parent_id=None,
            draft=models.TaskNodeDraft(title="root", depends_on=(), created_by="planner"),
        )
    )
    ctx = dataclasses.replace(tool_context, curator=curator)
    with pytest.raises(tool_errors.ToolError, match="a note rides along with a status"):
        dag_tools.update_task(ctx, {"id": root.id, "note": "worth remembering"})
