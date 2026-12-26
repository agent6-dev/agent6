# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The journal's tolerant reader: parse_event maps raw rows to the records.

Pins the parse boundary itself (the fold's end-to-end behaviour is pinned by
test_viewmodel_state and the golden compat test). The contract: every family the
SessionState fold consumes parses to its record with the fold's historical
coercion, and everything else, telemetry, unknown and future types, a typeless line,
degrades to RawEvent so the fold drops it instead of crashing.
"""

from __future__ import annotations

from agent6.sessions import journal, journal_model, journal_operator, journal_tools
from agent6.viewmodel import events as ev


def test_known_families_parse_to_their_records() -> None:
    assert ev.parse_event({"type": "session.start", "user_task": "t"}) == journal.SessionStart(
        user_task="t", mode="", execution_id=""
    )
    assert ev.parse_event(
        {"type": "session.stop", "reason": "finish_session", "verification": "passed"}
    ) == journal.SessionStop(
        execution_id="",
        reason="finish_session",
        last_turn=0,
        verification="passed",
        summary="",
        scoped=False,
    )
    scoped = ev.parse_event(
        {
            "type": "session.stop",
            "reason": "finish_session",
            "verification": "passed",
            "scoped": True,
        }
    )
    assert isinstance(scoped, journal.SessionStop) and scoped.scoped is True
    assert ev.parse_event({"type": "session.resume"}) == journal.SessionResume(
        session_id="", user_task="", steer="", mode="", turn=0, messages=0, execution_id=""
    )
    assert ev.parse_event({"type": "steer.signalled"}) == journal_operator.SteerSignalled(source="")


def test_unknown_and_telemetry_and_typeless_become_rawevent() -> None:
    # A telemetry type the fold never consumes, an unknown/future type, and a line
    # with no `type` all fall to RawEvent (the fold's old `case _`).
    samples = ({"type": "checkpoint.failed", "sha": "x"}, {"type": "totally.new"}, {"foo": 1})
    for raw in samples:
        parsed = ev.parse_event(raw)
        assert isinstance(parsed, ev.RawEvent)
        assert parsed.raw is raw  # carries the dict for the log-line renderer


def test_coercion_matches_the_folds_historical_defaults() -> None:
    # Missing fields default, not raise (the fold never validated).
    assert ev.parse_event({"type": "model.call"}) == journal_model.ModelCall(
        actor="", model="", provider="", model_call_id="", reviewer_index=None
    )
    # The pairing fields read with defaults, so a journal written without them folds as before;
    # a reviewer index is an int, never a bool.
    paired = ev.parse_event(
        {"type": "model.call", "actor": "reviewer:x", "model_call_id": "abc", "reviewer_index": 1}
    )
    assert paired == journal_model.ModelCall(
        actor="reviewer:x", model="", provider="", model_call_id="abc", reviewer_index=1
    )
    result = ev.parse_event(
        {"type": "model.result", "ok": False, "model_call_id": "abc", "reviewer_index": True}
    )
    assert isinstance(result, journal_model.ModelResult)
    assert result.ok is False and result.reviewer_index is None and result.input_tokens == 0
    # An unknown verification word reads as none; a garbled numeric degrades the row.
    stop = ev.parse_event({"type": "session.stop", "verification": "maybe"})
    assert isinstance(stop, journal.SessionStop) and ev.verification_word(stop.verification) is None
    assert isinstance(ev.parse_event({"type": "verify.end", "exit_code": "x"}), ev.RawEvent)
    # A tool call without an id reads None, so the fold matches its result by name.
    call = ev.parse_event({"type": "tool.call", "name": "read_file", "args_preview": {}})
    assert isinstance(call, journal_tools.ToolCall) and call.call_id is None
    # A journal written before the rename keys the preview `args`.
    old = ev.parse_event({"type": "tool.call", "name": "read_file", "args": {"path": "a"}})
    assert isinstance(old, journal_tools.ToolCall) and old.args_preview == {"path": "a"}
    # A command's outcome rides along; a row without one leaves the fields unset.
    done = ev.parse_event(
        {
            "type": "tool.result",
            "name": "run_command",
            "ok": True,
            "summary": "exit=1",
            "exit_code": 1,
        }
    )
    assert (
        isinstance(done, journal_tools.ToolResult)
        and done.exit_code == 1
        and done.duration_s is None
    )


def test_tool_rows_and_deltas_read_their_call_identity() -> None:
    """The execution, the model call, the reviewer and the provider's block id reach the records."""
    call = ev.parse_event(
        {
            "type": "tool.call",
            "name": "read_file",
            "args_preview": {},
            "call_id": 3,
            "execution_id": "e1",
            "model_call_id": "c1",
            "panel_id": "p",
            "reviewer_index": 1,
            "provider_tool_call_id": "toolu_1",
        }
    )
    assert isinstance(call, journal_tools.ToolCall)
    assert (call.execution_id, call.model_call_id, call.panel_id, call.reviewer_index) == (
        "e1",
        "c1",
        "p",
        1,
    )
    assert call.provider_tool_call_id == "toolu_1"
    delta = ev.parse_event(
        {"type": "model.text_delta", "actor": "worker", "text": "hi", "model_call_id": "c1"}
    )
    assert isinstance(delta, journal_model.ModelTextDelta)
    assert (delta.actor, delta.model_call_id) == ("worker", "c1")
    assert delta.execution_id is None  # a row without the field leaves it unset


def test_an_attempt_row_reads_into_its_record_with_defaults() -> None:
    """A model.attempt row parses; a row without the attempt number reads as the first."""
    row = ev.parse_event(
        {
            "type": "model.attempt",
            "actor": "worker",
            "model_call_id": "c1",
            "ok": False,
            "error": "x",
        }
    )
    assert isinstance(row, journal_model.ModelAttempt)
    assert row.actor == "worker"
    assert (row.attempt, row.ok, row.model_call_id, row.request_id) == (1, False, "c1", None)


def test_a_budget_row_reads_its_caps_and_account_as_recorded() -> None:
    """A missing cap is unknown, a recorded zero stays; a flat reading becomes the account."""
    bare = ev.parse_event({"type": "budget.update", "usd_total": 0.1})
    assert isinstance(bare, journal_model.BudgetUpdate)
    assert bare.usd_cap is None and bare.plan_cap is None and bare.account is None
    refused = ev.parse_event(
        {"type": "budget.update", "usd_total": 0.0, "usd_cap": 0, "plan_cap": -1}
    )
    assert isinstance(refused, journal_model.BudgetUpdate)
    assert refused.usd_cap == 0.0 and refused.plan_cap == -1.0
    # A journal written before the account record keys the reading flat, without a provider.
    flat = ev.parse_event(
        {
            "type": "budget.update",
            "usd_total": 0.0,
            "plan_used_percent": 42.0,
            "plan_resets_at": 1.0,
            "plan_windows": [
                {"name": "primary", "used_percent": 42.0, "window_minutes": 300, "resets_at": 1.0}
            ],
        }
    )
    assert isinstance(flat, journal_model.BudgetUpdate) and flat.account is not None
    assert flat.account.provider == "" and flat.account.used_percent == 42.0
    assert [w.name for w in flat.account.windows] == ["primary"]
    nested = ev.parse_event(
        {
            "type": "budget.update",
            "usd_total": 0.0,
            "account": {
                "provider": "chatgpt",
                "used_percent": 7.0,
                "resets_at": 2.0,
                "windows": [],
                "credits_has": False,
                "credits_unlimited": False,
                "credits_balance": "",
            },
        }
    )
    assert isinstance(nested, journal_model.BudgetUpdate) and nested.account is not None
    assert nested.account.provider == "chatgpt"
