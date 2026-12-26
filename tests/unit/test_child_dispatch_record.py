# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The dispatch record: written before a launch, advanced at each boundary, read by a resume."""

from __future__ import annotations

import json
import pathlib

import pytest

from agent6 import child_records
from agent6.sessions import child_dispatch


def _record(identity: str = "run-p1") -> child_dispatch.DispatchRecord:
    return child_dispatch.DispatchRecord(
        identity=identity,
        source="model",
        owner="exec-1",
        turn=3,
        base="a" * 40,
        spec="2",
        node_id="N1",
        children=(
            child_dispatch.ChildRecord(
                session_id=f"{identity}-l1",
                number=1,
                task="audit",
                limits=child_records.ChildLimits(max_turns=200, deadline_at=1.0e9),
            ),
            child_dispatch.ChildRecord(
                session_id=f"{identity}-l2",
                number=2,
                task="audit",
                end=child_records.ChildEnd(
                    "stopped",
                    stopped_by="parent",
                    ref=f"agent6/run/{identity}-l2",
                    commits=2,
                    context=child_records.ChildContext(tokens=5, last_run_at=1.0),
                ),
                merge=child_records.ChildMerge("conflict", conflicts=("a.py", "b.py")),
                merge_request=child_dispatch.MergeRequest(
                    result=child_records.ChildMerge("failed", error="the work ref is missing")
                ),
            ),
        ),
    )


def test_a_record_round_trips_with_every_nested_shape(tmp_path: pathlib.Path) -> None:
    record = _record()
    child_dispatch.write_record(tmp_path, record, now=123.5)
    (read,) = child_dispatch.read_records(tmp_path)
    assert read == record.model_copy(update={"written_at": 123.5})
    assert read.child("run-p1-l1").limits == child_records.ChildLimits(200, 1.0e9)
    assert child_dispatch.record_path(tmp_path, "run-p1").is_file()
    assert not list(child_dispatch.records_dir(tmp_path).glob("*.tmp*"))


def test_a_session_without_records_reads_as_none(tmp_path: pathlib.Path) -> None:
    """An older session never wrote a records dir; a resume sees nothing to reconcile."""
    assert child_dispatch.read_records(tmp_path) == ()


def test_a_recorded_ref_keeps_its_recorded_commit_count(tmp_path: pathlib.Path) -> None:
    """A child whose end names a ref reports its recorded count without a live count file."""
    end = child_records.ChildEnd("finished", ref="agent6/run/x", commits=3)
    child = _record().child("run-p1-l1").model_copy(update={"end": end})
    assert child_dispatch.read_commit_count(tmp_path, child) == 3


@pytest.mark.parametrize(
    "end",
    [
        child_records.ChildEnd("failed", error="no result"),
        child_records.ChildEnd("finished", ref="agent6/run-p1-l1", commits=None),
    ],
    ids=["no-ref", "uncounted-ref"],
)
def test_an_end_that_holds_no_count_reads_the_live_count(
    tmp_path: pathlib.Path, end: child_records.ChildEnd
) -> None:
    """An end with no ref, or a ref it could not count, reads the parent's live observation."""
    child = _record().child("run-p1-l1").model_copy(update={"end": end})
    child_dispatch.write_commit_count(tmp_path, 4)
    assert child_dispatch.read_commit_count(tmp_path, child) == 4


def test_an_end_with_no_count_and_no_observation_is_unknown(tmp_path: pathlib.Path) -> None:
    """An unmeasured child is unknown, not zero, unless its merge found nothing to merge."""
    end = child_records.ChildEnd("failed", error="no result")
    child = _record().child("run-p1-l1").model_copy(update={"end": end})
    assert child_dispatch.read_commit_count(tmp_path, child) is None
    unchanged = child.model_copy(update={"merge": child_records.ChildMerge("no_changes")})
    assert child_dispatch.read_commit_count(tmp_path, unchanged) == 0


def test_records_read_in_dispatch_order(tmp_path: pathlib.Path) -> None:
    """A panel's id is random, and the judges `rp1` read before the attempts `p1` they ranked."""
    order = [
        ("run-p2", 1),
        ("run-rp2", 1),
        ("run-p10", 1),
        ("run-rp10", 1),
        ("run-rf", 2),
        ("run-ra", 3),
        ("run-p11", 3),
        ("run-r0", 10),
    ]
    for identity, turn in sorted(order):
        record = _record(identity).model_copy(update={"turn": turn})
        child_dispatch.write_record(tmp_path, record, now=1.0)
    assert [(r.identity, r.turn) for r in child_dispatch.read_records(tmp_path)] == order


def test_a_newer_or_malformed_record_refuses(tmp_path: pathlib.Path) -> None:
    child_dispatch.write_record(tmp_path, _record(), now=1.0)
    path = child_dispatch.record_path(tmp_path, "run-p1")
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["version"] = child_dispatch.RECORD_VERSION + 1
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(child_dispatch.DispatchRecordError, match="newer"):
        child_dispatch.read_records(tmp_path)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(child_dispatch.DispatchRecordError, match="invalid dispatch record"):
        child_dispatch.read_records(tmp_path)


def test_a_record_of_the_older_shape_refuses(tmp_path: pathlib.Path) -> None:
    """A version 5 row held several tasks as `segments`; no reader guesses which one a row is."""
    child_dispatch.write_record(tmp_path, _record(), now=1.0)
    path = child_dispatch.record_path(tmp_path, "run-p1")
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["version"] = 5
    del raw["spec"], raw["node_id"]
    raw["segments"] = [{"task": "audit", "spec": "2", "children": 2, "node_id": None}]
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(child_dispatch.DispatchRecordError, match="invalid dispatch record"):
        child_dispatch.read_records(tmp_path)


def test_a_record_of_another_shape_names_its_first_field_on_one_line(
    tmp_path: pathlib.Path,
) -> None:
    """A child saved as a merge with `detail` and a `ranked` status failed with pydantic's lines."""
    child_dispatch.write_record(tmp_path, _record(), now=1.0)
    path = child_dispatch.record_path(tmp_path, "run-p1")
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["children"][0]["merge"] = {"branch": "agent6/run/x", "status": "ranked", "detail": "2 of 3"}
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(child_dispatch.DispatchRecordError) as caught:
        child_dispatch.read_records(tmp_path)
    message = str(caught.value)
    assert "\n" not in message
    assert message.startswith(f"invalid dispatch record {path}: children.0.merge.status: ")
    assert message.endswith(" (and 2 more)")
    assert caught.value.field == "children.0.merge.status"


def test_a_closed_value_outside_its_set_refuses(tmp_path: pathlib.Path) -> None:
    """The end's state and stop are closed sets in the saved record."""
    end = child_records.ChildEnd("stopped", stopped_by="deadline", ref="r", commits=1)
    record = _record().with_child(_record().child("run-p1-l1").model_copy(update={"end": end}))
    child_dispatch.write_record(tmp_path, record, now=1.0)
    assert child_dispatch.read_records(tmp_path)[0].child("run-p1-l1").end == end
    path = child_dispatch.record_path(tmp_path, "run-p1")
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["children"][0]["end"]["stopped_by"] = "operator"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(child_dispatch.DispatchRecordError, match=r"children\.0\.end\.stopped_by"):
        child_dispatch.read_records(tmp_path)


def test_advancing_returns_new_records_and_keeps_the_rest(tmp_path: pathlib.Path) -> None:
    record = _record()
    merged = record.with_child(
        record.child("run-p1-l1").model_copy(
            update={
                "end": child_records.ChildEnd("finished", ref="agent6/run/run-p1-l1", commits=1),
                "merge": child_records.ChildMerge("merged", sha="b" * 40),
                "usage": child_dispatch.UsageRecord(usd=1.25),
                "settled": True,
            }
        )
    )
    assert record.child("run-p1-l1").merge is None
    assert merged.child("run-p1-l1").merge is not None
    assert merged.child("run-p1-l2") == record.child("run-p1-l2")
    done = merged.advanced("complete", message="[parallel] group run-p1 complete")
    assert (done.state, done.message) == ("complete", "[parallel] group run-p1 complete")
    assert merged.state == "prepared"
    with pytest.raises(KeyError):
        record.child("nope")
