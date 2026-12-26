from __future__ import annotations

import dataclasses
import json
import pathlib
from collections.abc import Sequence
from typing import Any

import pydantic
import pytest

from agent6 import review_records
from agent6.sessions import event_log, journal, journal_gates, journal_tools, journal_types
from agent6.viewmodel import log_line, review, telemetry, transcript
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import state
from agent6.viewmodel.session import view as state_view
from tests import review_helpers


def _target(**changes: Any) -> review_records.ReviewTarget:
    return dataclasses.replace(
        review_records.ReviewTarget("base", "bt", "head", "ht", "head", (), "revisions"),
        **changes,
    )


def _panel(
    panel_id: str = "p1", *, findings: bool = True, completion: str = "complete"
) -> dict[str, Any]:
    finding = review_records.Finding(
        severity="block",
        title="leak",
        detail="a secret",
        location=review_records.ReviewLocation(path="a.py", side="head", start_line=1, end_line=1),
    )
    record = review_records.ReviewPanel.model_validate(
        dict(
            panel_id=panel_id,
            execution_id="exec",
            turn=1,
            trigger="finish",
            target=_target(),
            findings=[review_records.FindingObservation("f1", panel_id, finding, (0, 1))]
            if findings
            else [],
            injected_finding_ids=["f1"] if findings else [],
            block_on="none",
            raw_blocked=False,
            blocked=False,
            disarmed=False,
            blocking_model_count=2 if findings else 0,
            abstaining_reviewer_count=2 if completion == "inconclusive" else 0,
            completion=completion,
        )
    )
    return {"type": "review.panel", "event_id": panel_id, **record.model_dump(mode="json")}


def _reused(panel_id: str = "p2", reused: str = "p1") -> dict[str, Any]:
    return {
        "type": "review.reused",
        "event_id": panel_id,
        "panel_id": panel_id,
        "execution_id": "exec",
        "turn": 2,
        "trigger": "finish",
        "reused_panel_id": reused,
        "target": dataclasses.asdict(_target()),
        "findings": 1,
    }


def _action(
    kind: str,
    *,
    finding_id: str = "f1",
    request_id: str = "request",
    version: int = 2,
    **fields: Any,
) -> dict[str, Any]:
    return dict(
        type=f"review.{kind}",
        event_id=kind + request_id,
        finding_id=finding_id,
        request_id=request_id,
        version=version,
        source="cli",
        **fields,
    )


@pytest.mark.parametrize(
    "later",
    [
        {"type": "session.resume", "execution_id": "next"},
        {
            "type": "review.skipped",
            "panel_id": "p2",
            "execution_id": "exec",
            "reason": "budget",
        },
        {"type": "review.rejection_cap_reached", "rejections": 4},
        _reused(),
        _panel("p2", findings=False),
        _panel("p2", findings=False, completion="inconclusive"),
    ],
)
def test_open_findings_survive_later_events(later: dict[str, Any]) -> None:
    """Keep an open block after a pass, budget skip, resume, abstention or rejection cap."""
    result = state.fold_session([_panel(), later])
    assert result.review.open_counts.block == 1
    assert result.review.findings[0].status == "open"
    assert result.review.merge_guard.open_block_ids == ("f1",)


@pytest.mark.parametrize(
    "rule,blocked,disarmed,words",
    [
        ("none", False, False, "nothing"),
        ("any", True, False, "any blocking reviewer"),
        ("all", True, False, "every reviewer blocking"),
        ("model_quorum", False, True, "a quorum of distinct models"),
    ],
)
def test_panel_notices_use_words_and_short_ids(
    rule: str, blocked: bool, disarmed: bool, words: str
) -> None:
    """Panel notices expose each fact without Python flag syntax or full-length ids."""
    panel = _panel("60caa1e5c123456789abcdef0123456789", findings=False)
    panel.update(block_on=rule, blocked=blocked, disarmed=disarmed)
    notice = review.notices(panel)[0].text
    expected = ["Panel 60caa1e5c123: complete"]
    if blocked or disarmed:
        expected.append(f"Blocks on {words}.")
    if blocked:
        expected.append("Worker finish: rejected.")
    if disarmed:
        expected.append("Rejection cap: reached.")
    assert notice.splitlines() == expected


def test_repeated_observation_preserves_resolution_and_history(tmp_path: pathlib.Path) -> None:
    """Fold append order identically for a live viewer and a journal scan."""
    resolution = dict(disposition="fixed", reason="reproduced and corrected")
    rows = [
        _panel(),
        _action("finding.resolved", resolution=resolution, ts="2030-01-01T00:00:00Z"),
        _panel("p2"),
        _action(
            "finding.reopened",
            request_id="again",
            version=4,
            reason="still reproducible",
            ts="2020-01-01T00:00:00Z",
        ),
    ]
    live = state.fold_session(rows).review
    log = tmp_path / "logs.jsonl"
    log.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    assert session_log.scan_session_log(log).review == live
    assert live.version == 4
    finding = live.findings[0]
    assert len(finding.observations) == 2
    assert finding.status == "open"
    assert [a.reason for a in finding.actions] == [resolution["reason"], "still reproducible"]
    resolved = state.fold_session(rows[:3]).review.findings[0]
    assert resolved.status == "resolved"
    assert resolved.resolution is not None and resolved.resolution.verify_id is None
    assert state.fold_session([*rows, rows[-1]]).review == live


def test_line_origin_follows_the_latest_observation_without_changing_merge_policy() -> None:
    first = _panel()
    first["findings"][0]["line_origin"] = dict(
        kind="pre_existing",
        reason="The cited lines exist at the base.",
        base_location=dict(path="old.py", side="base", start_line=7, end_line=7),
        commits=["a" * 40],
    )
    result = state.fold_session([first])
    assert result.review.findings[0].line_origin.kind == "pre_existing"
    assert result.review.merge_guard.open_block_ids == ("f1",)
    wire = state_view.session_state_as_dict(result)["review"]
    assert wire["findings"][0]["line_origin"] == first["findings"][0]["line_origin"]
    later = _panel("p2")
    later["findings"][0]["line_origin"] = dict(kind="changed", reason="Changed lines.")
    finding = state.fold_session([first, later]).review.findings[0]
    assert finding.line_origin.kind == "changed"
    assert finding.observations[0].line_origin.kind == "pre_existing"
    legacy = _panel()
    legacy["findings"][0].pop("line_origin", None)
    finding = state.fold_session([legacy]).review.findings[0]
    assert finding.line_origin.kind == "unknown"
    assert "historical" in finding.line_origin.reason.lower()


def test_fix_delivery_is_unknown_until_submission_and_never_resolves() -> None:
    """Keep a requested Fix open and show an unconfirmed delivery as unknown."""
    requested = _action("fix.requested", target=dataclasses.asdict(_target()), action="live-steer")
    result = state.fold_session([_panel(), requested]).review
    assert result.findings[0].fix_state == "delivery_unknown"
    submitted = _action("fix.submitted", execution_id="next-exec")
    result = state.fold_session([_panel(), requested, submitted]).review
    assert result.findings[0].fix_state == "submitted"
    assert result.findings[0].status == "open"
    failed = _action("fix.failed", error="worker exited")
    assert (
        state.fold_session([_panel(), requested, failed]).review.findings[0].fix_state == "failed"
    )


def test_submitted_fixes_survive_completed_resume(tmp_path: pathlib.Path) -> None:
    """Run-level verification, a commit and completion cannot dispose of submitted findings."""
    saved = review_helpers.reviewed_session(tmp_path)
    panel = json.loads(saved.logs_path.read_text())
    saved.logs_path.unlink()
    live = state.initial_state()
    sink = event_log.EventSink(saved.logs_path)

    def consume(row: dict[str, Any]) -> None:
        nonlocal live
        live = state.apply_event(live, row)

    sink.subscribe(consume)
    sink.emit(
        journal.SessionStart(
            session_id=saved.session_id,
            user_task="Repair parser",
            mode="run",
            execution_id="execution",
        )
    )
    sink.emit(journal_types.EVENT_TYPES[panel["type"]](**event_log.payload(panel)))
    original_panels = live.review.panels
    sink.emit(journal.SessionStop(execution_id="execution", reason="finish_session", last_turn=1))
    delivery: list[dict[str, Any]] = [
        _action(
            "fix.requested",
            request_id="resume-f1",
            target=dataclasses.asdict(_target()),
            action="resume",
        ),
        dict(
            type="session.resume",
            session_id=saved.session_id,
            user_task="Repair parser",
            steer="Fix Defect f1",
            mode="run",
            turn=2,
            messages=4,
            execution_id="resumed",
        ),
        _action("fix.submitted", request_id="resume-f1", version=3, execution_id="resumed"),
        _action(
            "fix.requested",
            finding_id="f2",
            request_id="live-f2",
            version=4,
            target=dataclasses.asdict(_target()),
            action="live-steer",
        ),
        _action(
            "fix.submitted",
            finding_id="f2",
            request_id="live-f2",
            version=5,
            execution_id="resumed",
        ),
    ]
    for row in delivery:
        sink.emit(journal_types.EVENT_TYPES[row["type"]](**event_log.payload(row)))
    submitted = live.review
    assert submitted.version == 5 and submitted.read_failure is None
    verify: dict[str, Any] = dict(
        verify_id="verify-fix",
        execution_id="resumed",
        command=["pytest", "-q"],
        tree_before="fixed-tree",
        scoped=False,
        selected_paths=[],
        timeout_s=60.0,
    )
    sink.emit(journal_gates.VerifyStart(**verify))
    sink.emit(
        journal_gates.VerifyEnd(
            **verify,
            tree_after="fixed-tree",
            outcome="passed",
            exit_code=0,
            duration_s=1.0,
            stdout_tail="2 passed",
            stderr_tail="",
            baseline=False,
            reason="",
        )
    )
    sink.emit(
        journal_tools.CheckpointCommitted(turn=2, sha="a" * 40, subject="fix: handle empty input")
    )
    sink.emit(
        journal.SessionStop(
            execution_id="resumed",
            reason="finish_session",
            last_turn=2,
            verification="passed",
            final_verify_id="verify-fix",
            tree="fixed-tree",
        )
    )

    persisted = session_log.scan_session_log(saved.logs_path)
    assert live.finished and persisted.finished
    assert live.verification == persisted.verification == "passed"
    assert (
        live.last_verify is not None and live.last_verify.exit_code == persisted.last_verify_rc == 0
    )
    assert len(live.commits) == 1 and live.commits[0].sha == "a" * 40
    assert persisted.execution_id == "resumed" and persisted.executions == 2
    assert len(persisted.verifications) == 1 and persisted.final_verify_id == "verify-fix"
    assert [(f.finding_id, f.status, f.fix_state, f.resolution) for f in live.review.findings] == [
        ("f1", "open", "submitted", None),
        ("f2", "open", "submitted", None),
    ]
    assert live.review == persisted.review == submitted
    assert live.review.panels == original_panels
    assert [(p.panel_id, p.execution_id) for p in live.review.panels] == [("panel", "execution")]
    assert live.review.open_counts.block == 2
    assert live.review.merge_guard.open_block_ids == ("f1", "f2")
    assert all(a.resolution is None for f in live.review.findings for a in f.actions)

    resolved = _action(
        "finding.resolved",
        request_id="resolve-f1",
        version=6,
        resolution=dict(disposition="fixed", reason="Corrected empty-input handling"),
    )
    invalid = {**resolved, "resolution": dict(disposition="fixed", reason=" ")}
    refused = state.apply_event(live, invalid).review
    assert refused.read_failure and refused.findings == submitted.findings
    sink.emit(journal_types.EVENT_TYPES[resolved["type"]](**event_log.payload(resolved)))
    assert live.review == session_log.scan_session_log(saved.logs_path).review
    first, second = live.review.findings
    assert first.status == "resolved" and first.fix_state == "submitted"
    assert first.resolution is not None
    assert first.resolution == review_records.FindingResolution(
        disposition="fixed", reason="Corrected empty-input handling"
    )
    assert first.resolution.commit is None and first.resolution.verify_id is None
    assert first.actions[:-1] == submitted.findings[0].actions
    assert second == submitted.findings[1]
    assert live.review.panels == original_panels
    assert live.review.merge_guard.open_block_ids == ("f2",)


def test_freshness_compares_both_trees_and_coverage() -> None:
    """Do not certify a different base or a whole run from a filtered review."""
    view = state.fold_session([_panel()]).review
    assert view.freshness == "unknown"
    assert view.for_comparison(_target()).freshness == "current"
    assert view.for_comparison(_target(base_tree="other")).freshness == "stale"
    changed = view.for_comparison(_target(head_tree="other"))
    assert changed.freshness == "stale"
    assert changed.findings[0].anchor_state == "outdated"
    assert changed.findings[0].status == "open"
    filtered = _panel()
    filtered["target"]["paths"] = ["a.py"]
    view = state.fold_session([filtered]).review
    assert view.for_comparison(_target()).freshness == "stale"
    assert view.for_comparison(_target(paths=("a.py",))).freshness == "current"


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"type": "review.panel", "blocked": False}],
        [{"type": "review.verdict", "findings": 0, "verdict": "pass"}],
    ],
)
def test_legacy_and_missing_evidence_are_not_clean(rows: list[dict[str, Any]]) -> None:
    view = state.fold_session(rows).review
    assert view.completion == "unknown"
    assert view.freshness == "unknown"
    assert view.findings == ()
    assert bool(view.legacy_notice) == bool(rows)


@pytest.mark.parametrize(
    "journal,expected",
    [
        ("", "no panel ran"),
        ('{"type":"review.panel","blocked":false}\n', "unknown · freshness: unknown"),
        ('{"type":"review.panel",', "unknown · freshness: unknown"),
        (None, "unknown · freshness: unknown"),
    ],
)
def test_review_summary_distinguishes_no_panel_from_unreadable_evidence(
    tmp_path: pathlib.Path, journal: str | None, expected: str
) -> None:
    """Only a readable journal without panel evidence can say no panel ran."""
    log = tmp_path / "logs.jsonl"
    if journal is None:
        log.mkdir()
    else:
        log.write_text(journal, encoding="utf-8")
    view = session_log.scan_session_log(log).review
    assert review.as_dict(view)["summary"] == expected


def test_corrupt_new_evidence_keeps_its_reason(tmp_path: pathlib.Path) -> None:
    row = _panel()
    row["findings"][0]["finding"]["location"]["path"] = "../escape"
    log = tmp_path / "logs.jsonl"
    log.write_text(json.dumps(row) + "\n")
    result = state.fold_session([row]).review
    assert result.merge_guard.read_failure
    assert "repository" in result.merge_guard.read_failure
    assert session_log.scan_session_log(log).review == result
    assert state.fold_session(
        [row, _panel("clean", findings=False)]
    ).review.merge_guard.read_failure


def test_unreadable_journal_tail_cannot_certify_a_review(tmp_path: pathlib.Path) -> None:
    """Keep a torn finding record from making an earlier clean panel look authoritative."""
    log = tmp_path / "logs.jsonl"
    log.write_text(json.dumps(_panel(findings=False)) + '\n{"type":"review.panel",')
    view = session_log.scan_session_log(log).review
    assert view.read_failure
    assert view.for_comparison(_target()).freshness == "unknown"


def test_a_panel_row_with_an_unknown_field_is_unreadable_evidence(tmp_path: pathlib.Path) -> None:
    """Unknown fields on a panel row were ignored; the row is refused and both readers say so."""
    from agent6.harness.review import history as review_history

    enveloped = {**_panel(), "ts": "2026-10-25T00:00:00+00:00"}
    assert not state.fold_session([enveloped]).review.read_failure
    unknown = {**enveloped, "unexpected": 1}
    failure = state.fold_session([unknown]).review.read_failure
    assert failure and "unexpected" in failure
    log = tmp_path / "logs.jsonl"
    log.write_text(json.dumps(enveloped) + "\n")
    assert len(review_history.load_panels(log)) == 1
    log.write_text(json.dumps(unknown) + "\n")
    with pytest.raises(review_history.ReviewHistoryError, match="unexpected"):
        review_history.load_panels(log)


def test_wire_contains_structured_findings_and_counts() -> None:
    result = state.fold_session([_panel()])
    wire = json.loads(json.dumps(state_view.session_state_as_dict(result)))
    review = wire.get("review")
    assert review is not None
    assert review["open_counts"]["block"] == 1
    assert review["findings"][0]["observations"][0]["finding"]["location"]["path"] == "a.py"


def test_replayed_resolution_request_does_not_change_history() -> None:
    resolved = _action(
        "finding.resolved", resolution=dict(disposition="intentional", reason="needed")
    )
    view = state.fold_session([_panel(), resolved]).review
    replay = {**resolved, "event_id": "replayed"}
    assert state.fold_session([_panel(), resolved, replay]).review == view


def test_legacy_tail_cannot_certify_an_earlier_review() -> None:
    view = state.fold_session([_panel(), {"type": "review.panel", "blocked": False}]).review
    assert view.for_comparison(_target()).freshness == "unknown"


@pytest.mark.parametrize(
    "change",
    [
        {"resolution": {"disposition": "fixed", "reason": " "}},
        {"resolution": {"disposition": "duplicate", "reason": "same", "duplicate_of": "elsewhere"}},
        {"version": 99},
        {"finding_id": "missing"},
    ],
)
def test_bad_disposition_preserves_the_open_finding(change: dict[str, Any]) -> None:
    action = _action("finding.resolved", resolution=dict(disposition="fixed", reason="corrected"))
    view = state.fold_session([_panel(), {**action, **change}]).review
    assert view.read_failure
    assert view.open_counts.block == 1
    assert view.findings[0].actions == ()


def test_start_and_reviewer_keep_the_roster_and_full_verdict() -> None:
    panel = _panel()
    start = {
        "type": "review.start",
        "panel_id": "p1",
        "execution_id": "exec",
        "target": panel["target"],
        "reviewers": [{"reviewer_index": 0, "model_route": "p/m", "focus": "security"}],
    }
    reviewer = {
        "type": "review.verdict",
        "panel_id": "p1",
        "execution_id": "exec",
        "reviewer_index": 0,
        "model_route": "p/m",
        "focus": "security",
        "summary": "leak",
        "error": None,
        "findings": [panel["findings"][0]["finding"]],
    }
    running = state.fold_session([start, reviewer]).review
    assert running.completion == "running"
    assert running.panels[0].roster[0].model_route == "p/m"
    finished = state.fold_session([start, reviewer, panel]).review
    assert finished.panels[0].reviewers[0].summary == "leak"
    assert finished.panels[0].reviewers[0].findings[0].title == "leak"
    del reviewer["findings"]
    guard = state.fold_session([start, reviewer, panel]).review.merge_guard
    assert guard.read_failure and "findings" in guard.read_failure


# The `review.start` record with its seats untyped.
_LooseReviewStart = pydantic.create_model(
    "ReviewStart", __base__=journal_gates.ReviewStart, reviewers=(Sequence[Any], ...)
)


def test_a_start_whose_seats_carry_scope_reads_the_same_on_every_surface(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A seat with a `scope` key reads the same whether the journal record types seats or not.

    The typed record refuses the row; no surface reads `review.start` through that record, so
    each shows what it showed with the untyped one, the refusal reason included.
    """
    seat = {"reviewer_index": 0, "model_route": "p/m", "focus": "security", "scope": "diff"}
    start: dict[str, Any] = {
        "ts": "2026-11-01T00:00:01+00:00",
        "type": "review.start",
        "panel_id": "p1",
        "execution_id": "exec",
        "turn": 1,
        "trigger": "finish_session",
        "target": _panel()["target"],
        "rule_sources": [],
        "rules_complete": True,
        "rules_reason": None,
        "reviewers": [seat],
    }
    rows = [{"ts": "2026-11-01T00:00:00+00:00", "type": "session.start", "user_task": "t"}, start]
    log = tmp_path / "logs.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def surfaces() -> list[object]:
        fold = telemetry.TelemetryFold("run-AAAAAA", capture="metadata")
        return [
            state_view.session_state_as_dict(state.fold_session(rows)),
            review.as_dict(session_log.scan_session_log(log).review),
            [dataclasses.asdict(item) for item in transcript.fold_transcript(rows)],
            [log_line.format_log_line(row) for row in rows],
            [fold.feed(row) for row in rows],
        ]

    with pytest.raises(pydantic.ValidationError, match="scope"):
        journal_gates.ReviewStart.model_validate(event_log.payload(start))
    typed = surfaces()
    monkeypatch.setattr(journal_gates, "ReviewStart", _LooseReviewStart)
    assert surfaces() == typed
    failure = state.fold_session(rows).review.read_failure
    assert failure and "scope" in failure
    (marker,) = [item.body for item in transcript.fold_transcript(rows) if item.kind == "marker"]
    assert marker.startswith("Review rules unavailable:") and "scope" in marker


def test_a_reused_panel_covers_the_trees_of_the_panel_it_names() -> None:
    """A reuse is current over the named panel's trees and keeps its rules; a stranger fails."""
    view = state.fold_session([_panel(), _reused()]).review
    assert view.completion == "reused" and view.panels[-1].panel_id == "p2"
    assert view.panels[-1].target == _target() and view.panels[-1].result is None
    assert view.panels[-1].reason == "panel p1 reviewed the same trees"
    compared = view.for_comparison(_target())
    assert compared.freshness == "current"
    assert compared.summary == "reused · freshness: current"
    assert compared.findings[0].anchor_state == "current"
    assert review.notices(_reused()) == (
        review.Notice("Review p2 reused panel p1: the reviewed trees are unchanged"),
    )
    stranger = state.fold_session([_panel(), _reused(reused="p9")]).review
    assert stranger.read_failure and "unknown" in stranger.read_failure


def test_a_skipped_panel_says_why_in_words() -> None:
    """The receipt and the findings card read the skip's reason, not "reviewed head unknown"."""
    skipped = {
        "type": "review.skipped",
        "panel_id": "p1",
        "execution_id": "exec",
        "reason": "no_diff",
    }
    assert state.fold_session([skipped]).review.summary == "skipped: nothing changed since the base"
    unlisted = {**skipped, "reason": "review rules incomplete"}
    assert state.fold_session([unlisted]).review.summary == "skipped: review rules incomplete"
