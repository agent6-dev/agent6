# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Structural pin for the LLM-facing tool schemas.

``wire_schema()`` emits the input schemas the model sees for every tool in
``ALL_TOOLS``. Their STRUCTURE -- tool names, required
fields, property names and types (incl. nested ``$defs`` like ``EditPair``) --
is frozen LLM I/O: a silent drift changes what every model can call. This pins
that structure against a golden digest so a schema change is deliberate.

Description prose is EXCLUDED on purpose: it is tuned deliberately (small-model
phrasing) and would make the pin fight every wording tweak.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from agent6 import directive, kinds
from agent6.config import model as config_model
from agent6.graph import order
from agent6.harness import toolset
from agent6.tools import dispatch, fs_tools, mcp_search, text_pages
from agent6.tools import schema as tools_schema

_GOLDEN = pathlib.Path(__file__).parent / "data" / "golden_tool_schemas.json"
# The loop-only control tools (finish_session, run_metric_command, the task
# tools, ask_user, use_skill), plan's finish_planning, ask's agent6_docs -- the
# LLM-facing surface OUTSIDE ALL_TOOLS that _GOLDEN does not cover.
# Pinned as a deduped, name-sorted digest.
_GOLDEN_EXTRA = pathlib.Path(__file__).parent / "data" / "golden_extra_tool_schemas.json"


def _prop_type(sub: dict[str, Any]) -> str:
    """A property subschema -> a compact type descriptor (no description prose)."""
    if "type" in sub:
        t = sub["type"]
        if t == "array" and isinstance(sub.get("items"), dict):
            return f"array[{_prop_type(sub['items'])}]"
        return str(t)
    if "$ref" in sub:
        return sub["$ref"].rsplit("/", 1)[-1]
    if "anyOf" in sub:
        return "anyOf[" + ",".join(sorted(_prop_type(s) for s in sub["anyOf"])) + "]"
    if "allOf" in sub:
        return "allOf[" + ",".join(_prop_type(s) for s in sub["allOf"]) + "]"
    return "enum" if "enum" in sub else "?"


def _props(schema: dict[str, Any]) -> dict[str, str]:
    return {k: _prop_type(v) for k, v in sorted(schema.get("properties", {}).items())}


def _entry(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": name,
        "required": sorted(schema.get("required", [])),
        "properties": _props(schema),
    }
    if schema.get("$defs"):
        entry["defs"] = {name: _props(d) for name, d in sorted(schema["$defs"].items())}
    return entry


def _digest() -> list[dict[str, Any]]:
    return [_entry(cls.TOOL_NAME, tools_schema.wire_schema(cls)) for cls in tools_schema.ALL_TOOLS]


def _extra_digest() -> list[dict[str, Any]]:
    """A structural digest of every tool outside ALL_TOOLS, deduped by name and sorted.

    dag_* appear in both LOOP and PLAN, finish_session in both LOOP and MACHINE.
    """
    by_name: dict[str, dict[str, Any]] = {}
    for cls in (
        *tools_schema.LOOP_EXTRA_TOOLS,
        *tools_schema.PLAN_EXTRA_TOOLS,
        *tools_schema.ASK_EXTRA_TOOLS,
        *tools_schema.MACHINE_EXTRA_TOOLS,
    ):
        schema = cls.model_json_schema()
        schema.setdefault("type", "object")
        by_name[cls.TOOL_NAME] = _entry(cls.TOOL_NAME, schema)
    return [by_name[name] for name in sorted(by_name)]


def test_tool_schemas_structure_matches_golden() -> None:
    generated = json.dumps(_digest(), indent=2) + "\n"
    committed = _GOLDEN.read_text(encoding="utf-8")
    assert generated == committed, (
        "LLM-facing tool schema structure drifted; if intended, regenerate the "
        'golden: python -c "import json,tests.unit.test_tool_schema_wire as t; '
        "open(t._GOLDEN,'w').write(json.dumps(t._digest(),indent=2)+chr(10))\""
    )


@pytest.mark.parametrize("mode", ["run", "ask", "plan"])
def test_search_accepts_one_required_string(mode: str) -> None:
    """The search tool takes a query, not a server name or call arguments."""
    classes = {cls.TOOL_NAME: cls for cls in tools_schema.mode_tools(mode).extras}
    assert tools_schema.wire_schema(classes["mcp_tool_search"]) == {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    }


def test_extra_tool_schemas_structure_matches_golden() -> None:
    generated = json.dumps(_extra_digest(), indent=2) + "\n"
    committed = _GOLDEN_EXTRA.read_text(encoding="utf-8")
    assert generated == committed, (
        "loop/plan/ask/machine extra tool schema structure drifted; if intended, "
        'regenerate: python -c "import json,tests.unit.test_tool_schema_wire as t; '
        "open(t._GOLDEN_EXTRA,'w').write(json.dumps(t._extra_digest(),indent=2)+chr(10))\""
    )


@pytest.mark.parametrize("mode", ["run", "machine", "read_only"])
def test_finish_session_describes_the_end_request_and_gate_proposal(
    tmp_path: pathlib.Path, mode: kinds.SessionMode
) -> None:
    dispatcher = dispatch.ToolDispatcher(
        root=tmp_path, config=config_model.Config(), mode="machine" if mode == "read_only" else mode
    )
    tools = toolset.tool_definitions(dispatcher, mode=mode)
    (finish,) = [tool for tool in tools if tool.name == "finish_session"]
    assert finish.description == (
        "Request the end of the run. summary tells the operator what was done and what remains."
        " Later tool calls in the same response are not executed."
    )
    assert finish.input_schema["properties"]["stale_gate"]["description"] == (
        "A proposed replacement for a verify command that no longer matches the task because"
        " it cannot run or tests behaviour this run deliberately changed. The proposal neither"
        " changes the gate nor passes the run."
    )


def test_read_background_does_not_claim_the_default_configured_interval() -> None:
    """The description never claims the 900-second default once an operator configures another.

    The tool resolves an omitted wait_s from harness.command_checkin_s.
    """
    assert "900 s by default" not in tools_schema.ReadBackgroundInput.TOOL_DESCRIPTION
    assert "configured check-in interval" in tools_schema.ReadBackgroundInput.TOOL_DESCRIPTION


def test_run_command_does_not_claim_full_isolation_gives_the_run_its_own_network() -> None:
    """The description never says `sandbox.isolation = "full"` gives the run its own network.

    With `sandbox.network = "host"` its commands get the host's network.
    """
    assert "run's own" not in tools_schema.RunCommandInput.TOOL_DESCRIPTION


def test_read_file_names_the_text_cutoff_before_line_selection(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model saw fixed numbers and no clear distinction between files and saved outputs."""
    monkeypatch.setattr(fs_tools, "MAX_READ_CHARS", 123_456)
    monkeypatch.setattr(tools_schema, "DOCS_PAGE_BYTES", 12_345)
    monkeypatch.setattr(text_pages, "_OUTPUT_LINE_CHARS", 1_234)
    dispatcher = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config())
    (read,) = [t for t in toolset.tool_definitions(dispatcher) if t.name == "read_file"]
    assert (
        "For workspace and granted text files, `read_file` selects lines from the first"
        " 123,456 characters. `truncated: true` marks a longer file or folder." in read.description
    )
    assert "12,345 bytes of JSON-escaped text per call" in read.description
    assert "every 1,234 characters" in read.description


def test_read_file_says_that_it_lists_a_folder() -> None:
    """No other tool lists a folder, so this text is where the model learns that one does."""
    description = tools_schema.ReadFileInput.TOOL_DESCRIPTION
    assert description.startswith(
        "Read UTF-8 text, a static PNG/JPEG/GIF/WebP image or a PDF attachment, or list a folder's"
        " entries, one level deep. Use a workspace-relative path or an absolute path inside the"
        " workspace or a granted directory. For text,"
    )
    assert (
        "`truncated: true` marks a longer file or folder. For a folder, `start_line` and `limit`"
        " select entries from the first 1,000, and `hidden` counts the entries the workspace"
        " boundary withholds. For saved output," in description
    )


def test_add_task_describes_title_and_acceptance_without_prescribing_a_format() -> None:
    description = tools_schema.DagAddTaskInput.TOOL_DESCRIPTION
    assert "title names the task; acceptance states when it is done." in description


def test_add_task_names_every_status_that_settles_a_dependency() -> None:
    description = tools_schema.DagAddTaskInput.TOOL_DESCRIPTION
    statuses = description.split("settled first (")[-1].split(")")[0]
    assert set(statuses.replace(" or ", ", ").split(", ")) == order.DONE_STATUSES


def test_update_task_records_completion_without_a_verify_verdict() -> None:
    description = tools_schema.DagUpdateTaskInput.TOOL_DESCRIPTION
    assert "The harness sets in_progress on the focus task." in description
    assert "passed records completion." in description
    assert "verify" not in description
    assert description.endswith("A returned child's task can await the parent's mark.")


def test_the_metric_description_leaves_the_automatic_readings_to_the_prompt(
    tmp_path: pathlib.Path,
) -> None:
    """The `<metric-command>` block of the same request says when the harness runs it."""
    dispatcher = dispatch.ToolDispatcher(root=tmp_path, config=config_model.Config())
    dispatcher.metric = directive.parse_metric_spec("minimize -- echo 3")
    (metric,) = (
        tool
        for tool in toolset.tool_definitions(dispatcher, mode="run")
        if tool.name == tools_schema.RunMetricInput.TOOL_NAME
    )
    assert metric.description == "Run the configured metric command. Returns the parsed score."


def test_status_pattern_bytes_are_pinned() -> None:
    # The update_task/list_tasks status pattern is DERIVED from the NodeStatus
    # Literal (one owner); this pins the emitted LLM-facing bytes, so growing
    # the vocabulary is a deliberate schema change, not a silent one.

    expected = "^(pending|in_progress|passed|failed|skipped|obsolete)$"
    # Both statuses are optional (update_task may carry only depends_on), so
    # the pattern sits on the string arm of an anyOf in each.
    for cls in (tools_schema.DagUpdateTaskInput, tools_schema.DagListTasksInput):
        anyof = cls.model_json_schema()["properties"]["status"]["anyOf"]
        assert [s.get("pattern") for s in anyof if s.get("type") == "string"] == [expected], cls


def test_an_ask_user_question_is_bounded_like_every_other_model_string() -> None:
    """The question and its options are bounded like every sibling string in the schema.

    They reach the journal, an ACP permission title, the TUI modal and the web composer verbatim.
    """
    import pydantic

    ok = tools_schema.AskUserInput.model_validate(
        {"questions": [{"question": "which port?", "options": ["80"]}]}
    )
    assert ok.questions[0].question == "which port?"

    with pytest.raises(pydantic.ValidationError, match="at most 2000 characters"):
        tools_schema.AskUserInput.model_validate({"questions": [{"question": "x" * 2_001}]})
    with pytest.raises(pydantic.ValidationError, match="at most 200 characters"):
        tools_schema.AskUserInput.model_validate(
            {"questions": [{"question": "q", "options": ["y" * 201]}]}
        )


def test_add_task_parent_id_is_bounded_like_its_siblings() -> None:
    """parent_id carries the bound its sibling task-id params enforce.

    "" passed the schema and silently attached the task to the run root; None still means root.
    """
    import pydantic

    tools_schema.DagAddTaskInput(title="t")  # omitted -> root, unchanged
    tools_schema.DagAddTaskInput(title="t", parent_id="0003")
    tools_schema.DagAddTaskInput(
        title="t", parent_id="01ARZ3NDEKTSV4RRFFQ69G5FAV"
    )  # a graph from before
    with pytest.raises(pydantic.ValidationError):
        tools_schema.DagAddTaskInput(title="t", parent_id="")
    with pytest.raises(pydantic.ValidationError):
        tools_schema.DagAddTaskInput(title="t", parent_id="x" * 27)


def test_wire_schema_strips_schema_titles_but_keeps_a_field_named_title() -> None:
    """The one schema builder drops pydantic's schema-level "title" noise and nothing else.

    The old stripper dropped every "title" key, add_task's `title` field included, so tests
    pinned a schema the model never saw.
    """
    add_task = tools_schema.wire_schema(tools_schema.DagAddTaskInput)
    assert "title" in add_task["properties"] and add_task["required"] == ["title"]
    assert "title" not in add_task and "title" not in add_task["properties"]["title"]
    read_file = tools_schema.wire_schema(tools_schema.ReadFileInput)
    assert "title" not in read_file["properties"]["path"]

    class _Dispatcher:
        config = config_model.Config()
        dag_available = True
        session_id = ""

        def available_tool_names(
            self, _policy: str | None = None, *, mcp: mcp_search.Offer | None = None
        ) -> tuple[str, ...]:
            return ("read_file",)

        def metric_configured(self) -> bool:
            return True

        def tool_is_withheld(self, _name: str, _policy: str | None = None) -> bool:
            return False

        def skills_available(self) -> bool:
            return False

        allowed_tools: None = None
        parent_may_answer = False

        def parallel_available(self) -> bool:
            return False

        def merge_child_available(self) -> bool:
            return False

        def answer_child_available(self) -> bool:
            return False

        mcp = mcp_search.State()

        def mcp_descriptors(self, mode: kinds.SessionMode | None = None) -> mcp_search.Catalog:
            return {}

    definitions = toolset.tool_definitions(_Dispatcher(), mode="run")  # pyrefly: ignore[bad-argument-type]
    by_name = {d.name: d for d in definitions}
    assert by_name["read_file"].input_schema == read_file
    assert by_name["add_task"].input_schema == add_task


def test_a_class_docstring_never_reaches_the_wire() -> None:
    """The model-level description pydantic derives from a class docstring stays off the wire.

    The input classes' docstrings are for the reader; the model reads TOOL_DESCRIPTION and the
    field descriptions, and every extra sentence on the wire costs tokens on every call.
    """
    for cls in tools_schema.ALL_TOOLS:
        schema = tools_schema.wire_schema(cls)
        assert "description" not in schema, cls.TOOL_NAME
        for name, model in schema.get("$defs", {}).items():
            assert "description" not in model, f"{cls.TOOL_NAME} $defs {name}"
