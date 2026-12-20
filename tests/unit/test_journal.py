# SPDX-License-Identifier: Apache-2.0
"""The journal's vocabulary: every record has a writer, every writer passes a record."""

from __future__ import annotations

import ast
import dataclasses
import json
import pathlib
from typing import Any

import pydantic
import pytest

from agent6 import evidence, kinds, review_records
from agent6.config import model as config_model
from agent6.sessions import (
    event_log,
    journal,
    journal_context,
    journal_gates,
    journal_model,
    journal_operator,
    journal_tools,
    journal_types,
)
from agent6.tools import target_policy

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_RECORD_MODULES = {
    "journal": journal,
    "journal_context": journal_context,
    "journal_gates": journal_gates,
    "journal_model": journal_model,
    "journal_operator": journal_operator,
    "journal_tools": journal_tools,
}


def _record_references(source: str) -> set[type[journal.Event]]:
    """Resolve record references through the writer's session imports, including aliases."""
    if "agent6.sessions" not in source:
        return set()
    tree = ast.parse(source)
    imports = {
        alias.asname or alias.name: _RECORD_MODULES[alias.name]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "agent6.sessions"
        for alias in node.names
        if alias.name in _RECORD_MODULES
    }
    found: set[type[journal.Event]] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in imports
            and isinstance(cls := getattr(imports[node.value.id], node.attr, None), type)
            and issubclass(cls, journal.Event)
            and cls is not journal.Event
        ):
            found.add(cls)
    return found


def test_every_record_has_a_writer_and_the_map_is_in_type_order() -> None:
    """A record nothing writes, or a writer with no record, needs an explicit vocabulary edit."""
    src = _ROOT / "src" / "agent6"
    definitions = {src / "sessions" / f"{name}.py" for name in (*_RECORD_MODULES, "journal_types")}
    written: set[type[journal.Event]] = set()
    for path in src.rglob("*.py"):
        if path not in definitions:
            written |= _record_references(path.read_text(encoding="utf-8"))
    records = set(journal_types.EVENT_TYPES.values())
    assert not (written - records), f"unregistered records: {written - records}"
    assert not (records - written), f"records nothing writes: {records - written}"
    assert list(journal_types.EVENT_TYPES) == sorted(journal_types.EVENT_TYPES)
    for event_type, cls in journal_types.EVENT_TYPES.items():
        assert event_type == cls.TYPE
        assert (cls.__doc__ or "").strip(), event_type
        for name, info in cls.model_fields.items():
            assert info.description, f"{event_type}.{name} has no meaning"


def test_a_record_refuses_an_unknown_field_and_a_wrong_type() -> None:
    """The record is the schema: a writer cannot invent a field or mistype one."""
    with pytest.raises(pydantic.ValidationError, match="typo"):
        journal.LoopNote(text="ok", typo=1)  # pyrefly: ignore[unexpected-keyword]
    with pytest.raises(pydantic.ValidationError, match="text"):
        journal.LoopNote(text=3)  # pyrefly: ignore[bad-argument-type]
    with pytest.raises(pydantic.ValidationError, match="text"):
        journal.LoopNote()  # pyrefly: ignore[missing-argument]
    with pytest.raises(pydantic.ValidationError, match="nodes"):
        journal_operator.GraphUpdate(nodes=[], cursor=None)  # pyrefly: ignore[bad-argument-type]


def test_the_sink_writes_the_envelope_and_leaves_unset_fields_out(tmp_path: pathlib.Path) -> None:
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    sink.emit(journal.LoopNote(text="ready"))
    sink.emit(journal_operator.GraphUpdate(nodes={}, cursor=None))
    sink.emit(journal_context.PinRestored(pins=("keep tests",), count=1))
    sink.emit(journal_model.BudgetUpdate(usd_total=0))
    rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
    assert [row["type"] for row in rows] == [
        "loop.note",
        "graph.update",
        "pin.restored",
        "budget.update",
    ]
    assert all(row["event_id"] and row["ts"] for row in rows)
    assert rows[0]["text"] == "ready"
    assert rows[1]["cursor"] is None  # set to None: written as null
    assert rows[2]["pins"] == ["keep tests"]
    assert rows[3] == {
        "ts": rows[3]["ts"],
        "type": "budget.update",
        "event_id": rows[3]["event_id"],
        "usd_total": 0,
    }


def test_provider_request_documents_call_and_reviewer_identity() -> None:
    """The request record includes its parent call and optional reviewer identity."""
    fields = journal_model.ProviderRequest.model_fields
    assert {"model_call_id", "panel_id", "reviewer_index"} <= fields.keys()
    assert fields["model_call_id"].is_required()
    assert not fields["panel_id"].is_required() and not fields["reviewer_index"].is_required()


def test_session_lifecycle_names_keep_creation_resume_and_end_distinct() -> None:
    """The vocabulary names session creation, resumed executions and execution ends apart."""
    for name in ("session.start", "session.resume", "session.stop"):
        assert name in journal_types.EVENT_TYPES, name
    assert "loop.resume.start" not in journal_types.EVENT_TYPES
    assert frozenset({"session.resume", "session.start"}) == journal_types.SESSION_START_EVENTS


def test_a_saved_review_panel_row_round_trips_through_the_typed_record(
    tmp_path: pathlib.Path,
) -> None:
    """The panel event is the typed review record: a saved row writes back unchanged."""
    golden = _ROOT / "tests" / "unit" / "data" / "golden_review_panel.jsonl"
    saved = [json.loads(line) for line in golden.read_text(encoding="utf-8").splitlines()]
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    for row in saved:
        sink.emit(journal_gates.ReviewPanel.model_validate(event_log.payload(row)))
    rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
    assert [event_log.payload(row) for row in rows] == [event_log.payload(row) for row in saved]
    malformed = {**event_log.payload(saved[0]), "findings": [{"finding_id": "f1"}]}
    with pytest.raises(pydantic.ValidationError, match="findings"):
        journal_gates.ReviewPanel.model_validate(malformed)


def _writer_payloads() -> list[Any]:
    """Return each typed record's payload as its writer builds it."""
    target = review_records.ReviewTarget("base", "bt", None, "ht", "snap", ("a.py",), "worktree")
    target_json = pydantic.TypeAdapter(review_records.ReviewTarget).dump_python(target, mode="json")
    finding = review_records.Finding(
        category="bug",
        severity="warn",
        title="Off by one",
        location=review_records.ReviewLocation(path="a.py", side="head"),
    )
    verdict = review_records.ReviewVerdict(0, "correctness", "p/m", (finding,))
    reviewer = review_records.ReviewerAssignment(reviewer_index=0, model_route="p/m", focus="x")
    stamp = evidence.target_record(
        "target-1",
        "exec-1",
        kinds.ExecutionTarget(
            transport="local",
            host_root=pathlib.Path("/work"),
            command_root=pathlib.Path("/work"),
            user="1000",
            home=None,
            environment=kinds.ExecutionEnvironment((("TOKEN", "value"),)),
            controls=target_policy.effective_controls(config_model.Config(), "full"),
        ),
    )
    gate = evidence.VerificationEvidence(
        verify_id="v1",
        execution_id="exec-1",
        command=("make", "test"),
        tree_before="t1",
        tree_after="t1",
        scoped=True,
        selected_paths=("tests/a.py",),
        outcome="passed",
        exit_code=0,
        duration_s=1.5,
        timeout_s=60.0,
        stdout_tail="ok",
        stderr_tail="",
        stdout_truncated=False,
        stderr_truncated=None,
    )
    setup = kinds.CommandResult(("make", "setup"), 0, "ok", "", 1.5)
    image = kinds.MediaAttachment(b"pixels", "image/png", "page.png")
    resolution = review_records.FindingResolution(disposition="fixed", reason="done")
    panel = {"panel_id": "p1", "execution_id": "exec-1", "turn": 2, "trigger": "finish_session"}
    action = {"finding_id": "f1", "request_id": "r1", "source": "cli", "version": 2}
    cases: list[tuple[type[journal.Event], dict[str, Any]]] = [
        (journal.ExecutionTarget, evidence.TARGET.dump_python(stamp, mode="json")),
        (
            journal_gates.ReviewFindingResolved,
            {**action, "resolution": resolution.model_dump(mode="json")},
        ),
        (
            journal_gates.ReviewFixRequested,
            {**action, "target": dataclasses.asdict(target), "action": "resume"},
        ),
        (
            journal_gates.ReviewReused,
            {**panel, "reused_panel_id": "p0", "target": target_json, "findings": 1},
        ),
        (
            journal_gates.ReviewStart,
            {
                **panel,
                "target": target_json,
                "rule_sources": [dataclasses.asdict(review_records.RuleSource("A.md", "b1", 9))],
                "rules_complete": True,
                "rules_reason": None,
                "reviewers": [reviewer.model_dump()],
            },
        ),
        (
            journal_gates.ReviewVerdict,
            {
                **panel,
                **pydantic.TypeAdapter(review_records.ReviewVerdict).dump_python(
                    verdict, mode="json"
                ),
            },
        ),
        (
            journal_tools.MediaRefused,
            {"provider_tool_call_id": "t1", "reason": "too large", "attachment": image.metadata()},
        ),
        (
            journal_tools.ToolResult,
            {"name": "read_file", "ok": True, "summary": "image", "attachment": image.metadata()},
        ),
        (journal_gates.VerifyEnd, dataclasses.asdict(gate)),
        (
            journal.WorktreeSetup,
            {"execution_id": "exec-1", "target_id": "t1", **kinds.worktree_setup_fields(setup)},
        ),
    ]
    return [pytest.param(record, payload, id=record.TYPE) for record, payload in cases]


@pytest.mark.parametrize(("record", "payload"), _writer_payloads())
def test_a_typed_field_writes_back_the_value_its_writer_passed(
    record: type[journal.Event], payload: dict[str, Any], tmp_path: pathlib.Path
) -> None:
    """A nested record or tuple keeps every key and value its writer's dump carries.

    A model the writer passed whole would lose its unset defaults, and a float field would
    turn an int into a float; either changes the bytes a reader sees.
    """
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    sink.emit(record.model_validate(payload))
    (row,) = [json.loads(line) for line in sink.path.read_text().splitlines()]
    written = {key: json.dumps(value) for key, value in event_log.payload(row).items()}
    assert written == {key: json.dumps(value) for key, value in payload.items()}
