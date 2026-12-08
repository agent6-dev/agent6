# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The in-loop review gate: how the loop schedules and honours panel verdicts.

The panel itself (grounding, block_on modes, dedup) is pinned in
test_review_panel.py; here the LOOP's plumbing is the unit, a NEEDS-WORK
verdict revokes finish_session and injects the findings, the rejection cap
disarms the gate, trigger "off" never runs a panel, and the periodic /
`verify_fail` panels fire only on their schedule. The panel is stubbed at
the `ReviewGate.critique` seam.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import subprocess
import types
from typing import Any
from unittest import mock

import pytest

from agent6 import review_records
from agent6.harness import (
    loop,
    loop_conversation,
    loop_state,
    provider_call,
    quiet_turns,
    run_chain,
)
from agent6.harness.review import gate as review_gate
from agent6.providers import provider_types
from agent6.sessions import event_log, journal
from agent6.tools import results
from tests import review_env

# The `[git]` surface the loop reads: the checkpoint message and the commit
# identity (`commit_identity`), empty as a real Config carries it unset.
_GIT_STUB = types.SimpleNamespace(
    commit=types.SimpleNamespace(checkpoint_message="agent6", name="", email="", trailer="")
)


def _silent(_msg: str) -> None:
    return None


def _wf(
    root: pathlib.Path | None = None,
    *,
    ref: str | None = None,
    fallback_parent: str | None = None,
    branch: str | None = None,
    per_turn: bool = True,
    base_sha: str = "",
    **kw: Any,
) -> loop.Harness:
    defaults: dict[str, Any] = {
        "chain": run_chain.RunChain(
            root or pathlib.Path("/tmp"),
            ref=ref,
            branch=branch,
            fallback_parent=fallback_parent,
            per_turn=per_turn,
            base_sha=base_sha,
        ),
        "config": mock.MagicMock(
            git=_GIT_STUB,
            harness=mock.MagicMock(
                standing_patience=-1,
                went_quiet_max_nudges=4,
                loop_guard_kill_threshold=10,
                settled_stop_after=12,
                stagnation_notice_after_s=300.0,
                verify=mock.MagicMock(command=(), when="never", at_start=True, retries=2),
                prompt=mock.MagicMock(system_prompt_file=""),
            ),
        ),
        "provider": mock.MagicMock(),
        "dispatcher": mock.MagicMock(
            last_verification=None,
            execution_id="execution",
            verify_withheld=False,
        ),
        "logger": _silent,
        "call": provider_call.CallSettings(retry_delay_s=0.01),
        "review": review_gate.ReviewSettings(reviewers=[mock.MagicMock()]),
    }
    defaults.update(kw)
    return loop.Harness(**defaults)


def _resp(text: str) -> provider_types.ProviderResponse:
    return provider_types.ProviderResponse(
        text=text,
        tool_uses=(),
        stop_reason="end_turn",
        input_tokens=10,
        output_tokens=20,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )


def _finish_tool_use(tool_id: str, summary: str) -> dict[str, Any]:
    return {
        "type": "tool_use",
        "id": tool_id,
        "name": "finish_session",
        "input": {"summary": summary},
    }


def _resp_with_tool_use(text: str, tool_use: dict[str, Any]) -> provider_types.ProviderResponse:
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    blocks.append({"type": "tool_use", **tool_use})
    return provider_types.ProviderResponse(
        text=text,
        tool_uses=(tool_use,),
        stop_reason="tool_use",
        input_tokens=10,
        output_tokens=20,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": blocks},
    )


class _PanelScript:
    """A scripted `ReviewGate.critique` stand-in.

    Pops verdicts in order and counts how often the loop consulted the panel.
    """

    def __init__(self, verdicts: list[review_gate.CritiqueResult | None]) -> None:
        self.verdicts = list(verdicts)
        self.calls = 0

    def __call__(self, _state: Any, *, trigger: str, turn: int) -> Any:
        self.calls += 1
        return self.verdicts.pop(0) if self.verdicts else None


_MSGS: list[dict[str, Any]] = [
    {"role": "user", "content": [{"type": "text", "text": "TASK:\nfix it\n\nBegin."}]}
]


def test_before_finish_panel_revokes_finish_and_injects_findings() -> None:
    """A NEEDS-WORK panel verdict on finish_session revokes the finish and injects the findings.

    The tool_result still returns so the call is not half-applied; the findings ride into the next
    user message under [review].
    """
    worker = mock.MagicMock()
    worker.call.side_effect = [
        _resp_with_tool_use("attempting to finish", _finish_tool_use("tu1", "wrap up")),
        _resp("ok, looks good"),
        _resp("ok, looks good"),
        _resp("ok, looks good"),
    ]
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.return_value = results.RawResult({"ok": True})
    panel = _PanelScript(
        [
            review_gate.CritiqueResult(text="* still TODOs left", satisfied=False),
            review_gate.CritiqueResult(text="* now fine", satisfied=True),
        ]
    )
    wf = _wf(
        provider=worker,
        dispatcher=dispatcher,
        review=review_gate.ReviewSettings(when="finish", reviewers=[mock.MagicMock()]),
    )
    with mock.patch.object(review_gate.ReviewGate, "critique", panel):
        conversation = loop_conversation.Conversation.from_wire(_MSGS)
        result = wf._drive_loop(
            system="S",
            conversation=conversation,
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.turns == 4
    assert result.reason == "silent_finish"
    assert panel.calls == 2
    iter1_user_msg = conversation.to_wire()[2]
    assert iter1_user_msg["role"] == "user"
    blocks = [b for b in iter1_user_msg["content"] if b.get("type") == "text"]
    assert any("[review]" in b["text"] for b in blocks)
    assert any("TODOs" in b["text"] for b in blocks)


def test_before_finish_panel_satisfied_accepts_finish() -> None:
    worker = mock.MagicMock()
    worker.call.return_value = _resp_with_tool_use(
        "wrapping up", _finish_tool_use("tu1", "all done")
    )
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.return_value = results.RawResult({"ok": True})
    panel = _PanelScript([review_gate.CritiqueResult(text="* clean", satisfied=True)])
    wf = _wf(
        provider=worker,
        dispatcher=dispatcher,
        review=review_gate.ReviewSettings(when="finish", reviewers=[mock.MagicMock()]),
    )
    with mock.patch.object(review_gate.ReviewGate, "critique", panel):
        result = wf._drive_loop(
            system="S",
            conversation=loop_conversation.Conversation.from_wire(_MSGS),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.completed is True
    assert result.reason == "finish_session"
    assert result.turns == 1
    assert panel.calls == 1


def test_before_finish_rejection_cap_lets_finish_through() -> None:
    """After `max_rejections` rejected finishes the next one goes through.

    The findings are still injected; the worker cannot bounce forever. The panel past the cap
    reports its block as `capped`, which the gate reads as the end standing.
    """
    worker = mock.MagicMock()
    worker.call.return_value = _resp_with_tool_use("finishing", _finish_tool_use("tu1", "done"))
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.return_value = results.RawResult({"ok": True})
    rejected = review_gate.CritiqueResult(text="* nope", satisfied=False)
    capped = review_gate.CritiqueResult(text="* nope", satisfied=True, capped=True)
    panel = _PanelScript([rejected, rejected, capped])
    wf = _wf(
        provider=worker,
        dispatcher=dispatcher,
        review=review_gate.ReviewSettings(
            when="finish", max_rejections=2, reviewers=[mock.MagicMock()]
        ),
    )
    with mock.patch.object(review_gate.ReviewGate, "critique", panel):
        result = wf._drive_loop(
            system="S",
            conversation=loop_conversation.Conversation.from_wire(_MSGS),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.completed is True
    assert result.reason == "finish_session"
    assert panel.calls == 3  # two rejections, then the cap admits the third


def test_trigger_off_never_runs_a_panel() -> None:
    worker = mock.MagicMock()
    worker.call.return_value = _resp_with_tool_use("done", _finish_tool_use("tu1", "d"))
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.return_value = results.RawResult({"ok": True})
    panel = _PanelScript([])
    wf = _wf(
        provider=worker,
        dispatcher=dispatcher,
        review=review_gate.ReviewSettings(when="never", reviewers=[mock.MagicMock()]),
    )
    with mock.patch.object(review_gate.ReviewGate, "critique", panel):
        result = wf._drive_loop(
            system="S",
            conversation=loop_conversation.Conversation.from_wire(_MSGS),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.reason == "finish_session"
    assert panel.calls == 0


def test_silent_finish_panel_revokes_and_continues() -> None:
    """A prose-only finish is also gated.

    Rejected once, the run continues with the findings visible; a later pass exits.
    """
    worker = mock.MagicMock()
    worker.call.side_effect = [
        _resp_with_tool_use(
            "edit",
            {
                "type": "tool_use",
                "id": "t1",
                "name": "apply_edit",
                "input": {"path": "a", "edits": []},
            },
        ),
        _resp("i think we are done"),
        _resp("still done"),
    ]
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.return_value = results.RawResult({"ok": True})
    panel = _PanelScript(
        [
            review_gate.CritiqueResult(text="* not yet", satisfied=False),
            review_gate.CritiqueResult(text="* fine now", satisfied=True),
        ]
    )
    wf = _wf(
        provider=worker,
        dispatcher=dispatcher,
        review=review_gate.ReviewSettings(when="finish", reviewers=[mock.MagicMock()]),
    )
    with mock.patch.object(review_gate.ReviewGate, "critique", panel):
        conversation = loop_conversation.Conversation.from_wire(_MSGS)
        result = wf._drive_loop(
            system="S",
            conversation=conversation,
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.reason == "silent_finish"
    assert panel.calls == 2
    wire = conversation.to_wire()
    joined = " ".join(b.get("text", "") for m in wire for b in m["content"] if isinstance(b, dict))
    assert "[review]" in joined and "not yet" in joined


def _verify_pass_tool_use(tu_id: str) -> dict[str, Any]:
    return {
        "type": "tool_use",
        "id": tu_id,
        "name": "run_verify_command",
        "input": {},
    }


def _exec(returncode: int, stderr: str = "") -> results.ExecResult:
    return results.ExecResult(
        returncode=returncode, stdout="", stderr=stderr, duration_s=0.0, exec_failed=False
    )


def test_periodic_panel_fires_every_n_turns() -> None:
    """`review_when=periodic` with `review_period=2` runs the panel on turns 2 and 4 only.

    The turn-5 finish_session is not gated under periodic.
    """
    worker = mock.MagicMock()
    worker.call.side_effect = [
        _resp_with_tool_use("t1", _verify_pass_tool_use("v1")),
        _resp_with_tool_use("t2", _verify_pass_tool_use("v2")),
        _resp_with_tool_use("t3", _verify_pass_tool_use("v3")),
        _resp_with_tool_use("t4", _verify_pass_tool_use("v4")),
        _resp_with_tool_use("done", _finish_tool_use("f", "summary")),
    ]
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.return_value = _exec(0)
    panel = _PanelScript([review_gate.CritiqueResult(text="* fine", satisfied=True)] * 2)
    wf = _wf(
        provider=worker,
        dispatcher=dispatcher,
        review=review_gate.ReviewSettings(
            when="periodic", interval_turns=2, reviewers=[mock.MagicMock()]
        ),
    )
    # Each verify pass commits real progress (the normal success path), so the
    # verify-settled detector stays dormant and all 5 turns run.
    with (
        mock.patch.object(review_gate.ReviewGate, "critique", panel),
        mock.patch("agent6.vcs.git.ops.chain_commit", return_value="sha"),
    ):
        result = wf._drive_loop(
            system="S",
            conversation=loop_conversation.Conversation.from_wire(_MSGS),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.turns == 5
    assert result.reason == "finish_session"
    assert panel.calls == 2


def test_periodic_panel_injects_text_into_next_user_msg() -> None:
    """Periodic findings are advisory: injected under [review] even on a satisfied verdict."""
    worker = mock.MagicMock()
    worker.call.side_effect = [
        _resp_with_tool_use("t1", _verify_pass_tool_use("v1")),
        _resp_with_tool_use("done", _finish_tool_use("f", "ok")),
    ]
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.return_value = _exec(0)
    panel = _PanelScript([review_gate.CritiqueResult(text="* CONSIDER X", satisfied=True)])
    wf = _wf(
        provider=worker,
        dispatcher=dispatcher,
        review=review_gate.ReviewSettings(
            when="periodic", interval_turns=1, reviewers=[mock.MagicMock()]
        ),
    )
    conversation = loop_conversation.Conversation.from_wire(_MSGS)
    with mock.patch.object(review_gate.ReviewGate, "critique", panel):
        wf._drive_loop(
            system="S",
            conversation=conversation,
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    iter1_user_msg = conversation.to_wire()[2]
    text_blocks = [b for b in iter1_user_msg["content"] if b.get("type") == "text"]
    assert any("[review]" in b["text"] for b in text_blocks)
    assert any("CONSIDER X" in b["text"] for b in text_blocks)


def test_on_verify_fail_panel_fires_only_on_nonzero_exit() -> None:
    """`review.when = "verify_fail"` runs the panel only where run_verify_command exited non-zero.

    Passing verifies never fire it.
    """
    worker = mock.MagicMock()
    worker.call.side_effect = [
        _resp_with_tool_use("t1", _verify_pass_tool_use("v1")),  # passes
        _resp_with_tool_use("t2", _verify_pass_tool_use("v2")),  # FAILS
        _resp_with_tool_use("t3", _verify_pass_tool_use("v3")),  # passes
        _resp_with_tool_use("done", _finish_tool_use("f", "ok")),
    ]
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.side_effect = [
        _exec(0),
        _exec(1, stderr="test x failed"),
        _exec(0),
        results.RawResult({"ok": True}),
    ]
    panel = _PanelScript([review_gate.CritiqueResult(text="* hmm", satisfied=False)])
    wf = _wf(
        provider=worker,
        dispatcher=dispatcher,
        review=review_gate.ReviewSettings(when="verify_fail", reviewers=[mock.MagicMock()]),
    )
    conversation = loop_conversation.Conversation.from_wire(_MSGS)
    with mock.patch.object(review_gate.ReviewGate, "critique", panel):
        result = wf._drive_loop(
            system="S",
            conversation=conversation,
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.turns == 4
    assert result.reason == "finish_session"
    assert panel.calls == 1
    iter2_user_msg = conversation.to_wire()[4]
    text_blocks = [b for b in iter2_user_msg["content"] if b.get("type") == "text"]
    assert any("[review]" in b["text"] for b in text_blocks)


def test_on_verify_fail_panel_skipped_when_no_verify_call() -> None:
    """A turn with no run_verify_command call never consults the panel under `verify_fail`.

    There is no failure signal.
    """
    edit_tool = {"type": "tool_use", "id": "e1", "name": "list_dir", "input": {"path": "."}}
    worker = mock.MagicMock()
    worker.call.side_effect = [
        _resp_with_tool_use("editing", edit_tool),
        _resp_with_tool_use("done", _finish_tool_use("f", "ok")),
    ]
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.return_value = results.RawResult({"entries": []})
    panel = _PanelScript([])
    wf = _wf(
        provider=worker,
        dispatcher=dispatcher,
        review=review_gate.ReviewSettings(when="verify_fail", reviewers=[mock.MagicMock()]),
    )
    with mock.patch.object(review_gate.ReviewGate, "critique", panel):
        wf._drive_loop(
            system="S",
            conversation=loop_conversation.Conversation.from_wire(_MSGS),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert panel.calls == 0


# ---- the settled end passes the same gates a finish_session does ------------


def _settled_state() -> Any:
    from agent6.harness import loop_state

    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.settled.gateless_ever_edited = True
    state.settled.idle = 12
    return state


def _idle_turn() -> Any:
    from agent6.harness import loop_state

    return loop_state.TurnState(number=9, resp=mock.MagicMock(), assistant=mock.MagicMock())


def _settle(wf: loop.Harness, state: Any, turn: Any) -> Any:
    """The settled advisor's answer, applied through the loop (a stop runs the end gates)."""
    from agent6.harness import guards

    ctx = wf._turn_context(state, turn=turn.number, execution_start=1)
    return wf._take(state, turn, ctx, guards.verify_settled(turn, state, ctx))


def test_a_settled_end_is_reviewed_like_a_finish() -> None:
    """A settled end is reviewed like a finish.

    A gateless run that commits and goes idle ends "settled" without calling finish_session; the
    before-finish panel judges that end too: a rejection hands the findings to the model and
    restarts the idle count, an approval lets the end stand.
    """
    wf = _wf(review=review_gate.ReviewSettings(when="finish", reviewers=[mock.MagicMock()]))
    wf.mode = "run"
    panel = _PanelScript(
        [
            review_gate.CritiqueResult(text="* a test is missing", satisfied=False),
            review_gate.CritiqueResult(text="* fine", satisfied=True),
        ]
    )
    with mock.patch.object(review_gate.ReviewGate, "critique", panel):
        state = _settled_state()
        turn = _idle_turn()
        assert _settle(wf, state, turn) is None
        assert turn.stops == []
        assert state.settled.idle == 0
        # The turn's notices went out before the settled check, so the panel's
        # findings ride the settled path's own notice.
        assert turn.review_text is None
        assert any(
            isinstance(item, loop_conversation.Notice) and "a test is missing" in item.text
            for item in turn.tool_results
        )
        state = _settled_state()
        turn = _idle_turn()
        _settle(wf, state, turn)
        assert [stop.soft for stop in turn.stops] == ["verify_settled"]
    assert panel.calls == 2


def test_a_periodic_finding_on_a_settling_turn_is_delivered_once() -> None:
    """A periodic finding on a settling turn is delivered once.

    The turn's notices deliver a periodic panel's text, and the settled gate delivers whatever the
    turn still holds; the same finding must not go out twice.
    """
    wf = _wf(
        review=review_gate.ReviewSettings(
            when="periodic", interval_turns=1, reviewers=[mock.MagicMock()]
        )
    )
    wf.mode = "run"
    panel = _PanelScript(
        [review_gate.CritiqueResult(text="* one periodic finding", satisfied=True)]
    )
    state = _settled_state()
    turn = _idle_turn()
    with mock.patch.object(review_gate.ReviewGate, "critique", panel):
        wf.review_gate.triggers(state, turn)
        wf._turn_notices(state, turn)
        _settle(wf, state, turn)
    delivered = [
        item
        for item in turn.tool_results
        if isinstance(item, loop_conversation.Notice) and "one periodic finding" in item.text
    ]
    assert len(delivered) == 1 and panel.calls == 1


def test_a_rejected_plateau_end_is_named_as_one() -> None:
    """The panel's rejection tells the worker which ending it rejected.

    The metric plateau's wording names the plateau, not a settled end.
    """
    wf = _wf(review=review_gate.ReviewSettings(when="finish", reviewers=[mock.MagicMock()]))
    wf.mode = "run"
    panel = _PanelScript(
        [review_gate.CritiqueResult(text="* the gain is unmeasured", satisfied=False)]
    )
    turn = _idle_turn()
    with mock.patch.object(review_gate.ReviewGate, "critique", panel):
        assert wf.review_gate.end_rejected(_settled_state(), turn, ending="metric_plateau")
    assert turn.review_text is not None
    assert turn.review_text.startswith("The review panel rejected the end at the metric plateau")
    assert "the gain is unmeasured" in turn.review_text


def test_an_advising_panel_that_returns_block_is_not_logged_as_approval() -> None:
    """Pin the log: a panel that returned block, or reviewed nothing, read "review approved"."""
    lines: list[str] = []
    wf = _wf(review=review_gate.ReviewSettings(when="finish", reviewers=[mock.MagicMock()]))
    wf.mode = "run"
    unread = "review inconclusive: all 1 reviewers abstained; nothing was reviewed"
    cases = (
        (review_gate.CritiqueResult("* a fault", True, blocking=1), "routes with a new block: 1"),
        (review_gate.CritiqueResult("* none", True), "review approved"),
        (review_gate.CritiqueResult(unread, True, inconclusive=True), "nothing was reviewed"),
    )
    for result, said in cases:
        panel = _PanelScript([result])
        gate = dataclasses.replace(wf.review_gate, log=lines.append)
        with mock.patch.object(review_gate.ReviewGate, "critique", panel):
            assert not gate.end_rejected(_settled_state(), _idle_turn(), ending="finish_session")
        assert said in lines[-1], lines
    assert 'review.block_on = "none", the end stands' in lines[0] and "approved" not in lines[0]
    assert lines[2].endswith("finish_session stands") and "approved" not in lines[2]


def test_a_settled_end_is_certified_by_the_harness_gate() -> None:
    """A settled end is certified by the harness gate.

    Under `harness.verify.when = "finish"` a settled end over an unverified tree runs the gate as a
    finish: red returns to the model with the output (bounded by verify_retries), green lets the end
    stand.
    """
    from agent6.config import model as config_model

    cfg = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": ["true"], "when": "finish", "retries": 1},
            }
        }
    )
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.command_policy.return_value = "allow"
    dispatcher.run_verify.return_value = results.ExecResult(
        returncode=1, stdout="1 failed", stderr="", duration_s=1.0, exec_failed=False
    )
    wf = _wf(config=cfg, dispatcher=dispatcher, review=review_gate.ReviewSettings(reviewers=[]))
    wf.mode = "run"
    state = _settled_state()
    turn = _idle_turn()
    assert _settle(wf, state, turn) is None
    dispatcher.run_verify.assert_called_once_with(extra_argv=())
    assert turn.stops == [] and state.settled.idle == 0
    assert state.gates.settled_returns_used == 1
    notices = [r.text for r in turn.tool_results if hasattr(r, "text")]
    assert any("[harness verify] finish" in n for n in notices)
    assert any("the next settled stop ends the run" in n for n in notices)
    # The return is spent: the next settled end stands, red and all.
    state.settled.idle = 12
    turn = _idle_turn()
    _settle(wf, state, turn)
    assert [stop.soft for stop in turn.stops] == ["verify_settled"]
    # A green gate certifies the end at once.
    dispatcher.run_verify.return_value = results.ExecResult(
        returncode=0, stdout="", stderr="", duration_s=1.0, exec_failed=False
    )
    state = _settled_state()
    turn = _idle_turn()
    _settle(wf, state, turn)
    assert turn.stops and state.verify.green_and_untouched


class _Events:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def emit(self, event: journal.Event) -> None:
        self.events.append(
            {"type": event.TYPE, **event.model_dump(mode="json", exclude_unset=True)}
        )


def test_a_red_settled_stop_names_itself_and_spends_no_finish_return() -> None:
    """The settled stop over a red gate told the model "finish_session not honoured".

    The model had called no finish, and the return came out of its own `harness.verify.retries`.
    """
    from agent6.config import model as config_model
    from agent6.harness import finish_gates

    cfg = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": ["true"], "when": "finish", "retries": 2},
            }
        }
    )
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.command_policy.return_value = "allow"
    dispatcher.run_verify.return_value = results.ExecResult(
        returncode=1, stdout="1 failed", stderr="", duration_s=1.0, exec_failed=False
    )
    events = _Events()
    wf = _wf(
        config=cfg,
        dispatcher=dispatcher,
        review=review_gate.ReviewSettings(reviewers=[]),
        events=events,
    )
    wf.mode = "run"
    state = _settled_state()
    turn = _idle_turn()
    assert _settle(wf, state, turn) is None
    assert turn.stops == [] and turn.end_returned
    assert state.gates.verify_retries_used == 0 and state.gates.settled_returns_used == 1
    notices = [r.text for r in turn.tool_results if hasattr(r, "text")]
    assert not any("finish_session" in n for n in notices)
    assert notices[-1] == (
        "[harness settled] The tree stopped changing, but the verify gate is red, so the run"
        " goes on (return 1 of 2); 1 more settled stop returns before the run ends red."
    )
    gated = [e for e in events.events if e["type"] == "finish.refused.verify"]
    assert gated == [
        {"type": "finish.refused.verify", "turn": 9, "nudges_used": 1, "trigger": "settled"}
    ]
    # The model's own red finish still has both of its returns.
    ctx = wf._turn_context(state, turn=10, execution_start=1)
    finishing = _idle_turn()
    finishing.finish = finish_gates.FinishCall("finish_session", "done")
    finishing.ending = "finish_session"
    refusal = finish_gates.verify_finish(finishing, state, ctx)
    assert refusal is not None and "finish_session not honoured" in refusal.text
    assert "(return 1 of 2)" in refusal.text
    assert isinstance(refusal.event, journal.FinishRefusedVerify)
    assert refusal.event.trigger == "finish_session"


def test_a_silent_finish_is_certified_and_reviewed_like_a_finish() -> None:
    """A prose turn with no tool call is an end too.

    Under `harness.verify.when = "finish"` the harness runs the gate first (red returns the worker
    to work with the output, in the conversation since there are no tool results), then the
    before-finish panel judges it.
    """
    from agent6.config import model as config_model
    from agent6.harness import loop_state

    cfg = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": ["true"], "when": "finish", "retries": 1},
            }
        }
    )
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.command_policy.return_value = "allow"
    dispatcher.run_verify.return_value = results.ExecResult(
        returncode=1, stdout="2 failed", stderr="", duration_s=1.0, exec_failed=False
    )
    panel = _PanelScript([review_gate.CritiqueResult(text="* fine", satisfied=True)])
    wf = _wf(
        config=cfg,
        dispatcher=dispatcher,
        review=review_gate.ReviewSettings(when="finish", reviewers=[mock.MagicMock()]),
    )
    wf.mode = "run"
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.ever_edited = True
    state.verify.note_pass()
    state.verify.note_edit()  # green once, edited since: stale
    conv = loop_conversation.Conversation()
    with mock.patch.object(review_gate.ReviewGate, "critique", panel):
        turn = loop_state.TurnState(number=5, resp=_resp("Done."), assistant=mock.MagicMock())
        ctx = wf._turn_context(state, turn=5, execution_start=1)
        assert quiet_turns.handle_silent_finish(wf, "Done.", conv, state, turn, ctx) is None
        texts = [b["text"] for m in conv.to_wire() for b in m["content"] if b.get("type") == "text"]
        assert any("[harness verify] finish: verify_command exit 1" in t for t in texts)
        assert any("the next red finish ends the run" in t for t in texts)
        assert panel.calls == 0  # a red gate returns the end before the panel sits
        # The return is spent: the next silent finish stands, the panel sits and approves.
        turn = loop_state.TurnState(number=6, resp=_resp("Done."), assistant=mock.MagicMock())
        ended = quiet_turns.handle_silent_finish(wf, "Done.", conv, state, turn, ctx)
    assert ended is not None and ended.reason == "silent_finish"
    assert ended.verification == "failed"
    assert panel.calls == 1


def test_before_finish_panel_reviews_a_model_controlled_run(tmp_path: pathlib.Path) -> None:
    """A model-controlled run gets its panel: the checkout, not a missing chain, is the target.

    The panel skipped with `no_target`, and the receipt read "reviewed head unknown".
    """
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (
        ("init", "-q", "-b", "main"),
        ("config", "user.email", "t@t"),
        ("config", "user.name", "t"),
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "seed"], check=True)
    base = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    (repo / "seed.txt").write_text("the model's edit\n", encoding="utf-8")
    worker = mock.MagicMock()
    worker.call.side_effect = [
        _resp_with_tool_use("done", _finish_tool_use("tu1", "wrap up")),
        _resp("ok"),
    ]
    dispatcher = mock.MagicMock(
        last_verification=None, verify_withheld=False, execution_id="e" * 32
    )
    dispatcher.dispatch.return_value = results.RawResult({"ok": True})
    panel = _PanelScript([review_gate.CritiqueResult(text="* fine", satisfied=True)])
    log = tmp_path / "events.jsonl"
    wf = _wf(
        repo,
        ref=None,
        fallback_parent=base,
        base_sha=base,
        provider=worker,
        dispatcher=dispatcher,
        review=review_gate.ReviewSettings(when="finish", reviewers=[mock.MagicMock()]),
        events=event_log.EventSink(log),
    )
    with mock.patch.object(review_gate.ReviewGate, "critique", panel):
        wf._drive_loop(
            system="S",
            conversation=loop_conversation.Conversation.from_wire(_MSGS),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert panel.calls == 1
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [row["reason"] for row in rows if row["type"] == "review.skipped"] == []


_TARGET_DIFF = (
    "diff --git a/a.py b/a.py\n"
    "index 0000000..1111111 100644\n"
    "--- a/a.py\n"
    "+++ b/a.py\n"
    "@@ -1 +1 @@\n"
    "-x = 1\n"
    "+x = 2\n"
)
_REVIEWER_REPLY = json.dumps(
    {
        "verdict": "block",
        "summary": "one defect",
        "findings": [
            {
                "category": "correctness",
                "severity": "block",
                "title": "x = 2 breaks the invariant",
                "detail": "the caller expects 1",
                "location": {"path": "a.py", "side": "head", "start_line": 1, "end_line": 1},
            }
        ],
    }
)


def _target_reviewer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, events: list[Any]
) -> review_gate.ReviewGate:
    """Return a reviewer with one scripted reviewer and no git behind its grounding."""
    provider = mock.MagicMock()
    provider.call.return_value = _resp(_REVIEWER_REPLY)
    reviewer = review_env.reviewer(focus="correctness", model="p/m", provider=provider)

    def rules(*_args: Any, **_kwargs: Any) -> review_records.ReviewRules:
        return review_records.ReviewRules()

    def matching(*_args: Any) -> tuple[dict[str, str], tuple[review_records.Finding, ...]]:
        return {}, ()

    monkeypatch.setattr(review_gate.repo_context, "review_rules", rules)
    monkeypatch.setattr(review_gate.review_history, "matching_findings", matching)

    def observations(
        panel_id: str, verdicts: Any, known: Any, **_kw: Any
    ) -> tuple[review_records.FindingObservation, ...]:
        return tuple(
            review_records.FindingObservation("f-1", panel_id, f, (v.reviewer_index,))
            for v in verdicts
            for f in v.findings
        )

    monkeypatch.setattr(review_gate.review_history, "observations", observations)
    return review_gate.ReviewGate(
        settings=review_gate.ReviewSettings(when="finish", reviewers=[reviewer]),
        chain=mock.MagicMock(root=tmp_path),
        hide=(),
        executor=mock.MagicMock,
        tools=lambda: review_env.READING_TOOLS,
        budget_remaining=lambda: None,
        log=_silent,
        emit=events.append,
    )


def _state() -> loop_state.LoopState:
    return loop_state.LoopState(
        original_task="/review feature-x",
        execution_id="e1",
        review_panels=(),
        operator_task="",
        tool_calls=0,
        root_task_id=None,
        system="",
    )


def test_a_review_session_panel_sits_on_its_target_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The panel records the reviewed range as its target; the same range is reused, not re-sat."""
    events: list[Any] = []
    reviewer = _target_reviewer(tmp_path, monkeypatch, events)
    target = review_records.ReviewTarget("b", "bt", "h", "ht", "h", (), "revisions")
    state = _state()
    critique = reviewer.review_target(state, target, _TARGET_DIFF)
    assert critique is not None and critique.satisfied
    assert "x = 2 breaks the invariant" in critique.text
    kinds = [type(e).__name__ for e in events]
    assert kinds == ["ReviewStart", "ReviewVerdict", "ReviewPanel"]
    start, _reviewer, panel = events
    assert start.trigger == "review_target" and start.turn == 0
    assert start.target["head_tree"] == "ht" and start.target["base_tree"] == "bt"
    assert panel.trigger == "review_target" and panel.block_on == "none" and not panel.blocked
    assert [o.finding.title for o in panel.findings] == ["x = 2 breaks the invariant"]
    assert len(state.review_panels) == 1
    # The sink writes the set fields: every nested default lands in the row.
    assert panel.model_dump(mode="json", exclude_unset=True) == state.review_panels[-1].model_dump(
        mode="json", exclude={"repeat_merge"}
    )
    # A resume of the session reads the recorded panel; the trees did not change.
    again = reviewer.review_target(state, target, _TARGET_DIFF)
    assert again is not None and "reused" in again.text
    assert type(events[-1]).__name__ == "ReviewReused"


@pytest.mark.parametrize("setting", ["effort", "max_turns"])
def test_changing_a_review_request_sits_a_new_panel(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    """Panel reuse must not hide a changed reasoning effort or reply cap."""
    gate = _target_reviewer(tmp_path, monkeypatch, [])
    target = review_records.ReviewTarget("b", "bt", "h", "ht", "h", (), "revisions")
    state = _state()
    gate.review_target(state, target, _TARGET_DIFF)
    provider = mock.MagicMock()
    provider.call.return_value = _resp(_REVIEWER_REPLY)
    settings = (
        dataclasses.replace(
            gate.settings,
            reviewers=[review_env.reviewer("correctness", "p/m", provider, effort="high")],
        )
        if setting == "effort"
        else dataclasses.replace(gate.settings, max_turns=1)
    )
    dataclasses.replace(gate, settings=settings).review_target(state, target, _TARGET_DIFF)
    assert len(state.review_panels) == 2


@pytest.mark.parametrize("missing", ["effort", "max_turns"])
def test_an_incomplete_saved_assignment_is_not_reused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    """A missing effort is distinct from an explicitly recorded provider default."""
    gate = _target_reviewer(tmp_path, monkeypatch, [])
    target = review_records.ReviewTarget("b", "bt", "h", "ht", "h", (), "revisions")
    state = _state()
    gate.review_target(state, target, _TARGET_DIFF)
    (panel,) = state.review_panels
    saved = panel.model_dump(mode="json")
    saved["roster"][0].pop(missing, None)
    legacy = review_records.ReviewPanel.model_validate(saved)
    assert review_gate.reusable_panel((legacy,), target, panel.roster) is None


def test_a_grouping_panel_reuses_the_review_of_unchanged_trees(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `review.merge_repeats` on, unchanged trees reuse the last panel and its groups."""
    events: list[Any] = []
    gate = _target_reviewer(tmp_path, monkeypatch, events)
    grouper = mock.MagicMock()
    grouper.call.return_value = _resp("[]")
    gate = dataclasses.replace(
        gate, settings=dataclasses.replace(gate.settings, repeat_provider=grouper)
    )
    target = review_records.ReviewTarget("b", "bt", "h", "ht", "h", (), "revisions")
    state = _state()
    gate.review_target(state, target, _TARGET_DIFF)
    (sat,) = state.review_panels
    assert sat.repeat_merge is not None and grouper.call.call_count == 1
    sat_events = len(events)
    again = gate.review_target(state, target, _TARGET_DIFF)
    assert again is not None and "reused" in again.text
    (reused,) = events[sat_events:]
    assert type(reused).__name__ == "ReviewReused" and reused.reused_panel_id == sat.panel_id
    assert grouper.call.call_count == 1 and state.review_panels == (sat,)


def test_a_review_target_without_a_diff_is_skipped(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[Any] = []
    reviewer = _target_reviewer(tmp_path, monkeypatch, events)
    target = review_records.ReviewTarget("b", "bt", "h", "bt", "h", (), "revisions")
    assert reviewer.review_target(_state(), target, "  \n") is None
    (skipped,) = events
    assert type(skipped).__name__ == "ReviewSkipped" and skipped.reason == "no_diff"


def test_a_run_diff_git_cannot_read_is_skipped_with_the_reason(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The range git could not read read as an empty diff: the skip said nothing changed."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    events: list[Any] = []
    reviewer = _target_reviewer(tmp_path, monkeypatch, events)
    missing = "0" * 40
    target = review_records.ReviewTarget("b", missing, "h", missing, "h", (), "revisions")
    monkeypatch.setattr(reviewer.chain, "review_target", lambda: target)
    assert reviewer.critique(_state(), trigger="finish", turn=1) is None
    (skipped,) = events
    assert skipped.reason == "target_unreadable" and missing in skipped.error


@pytest.fixture(autouse=True)
def panel_children(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review_gate, "run_panel", review_env.run_panel)


def test_a_group_shows_its_block_before_reuse_and_a_folded_warning_can_return(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker sees the block before reuse, even when the grouper picks the warning."""
    from agent6.app.session import runtime
    from agent6.config import model as config_model
    from agent6.providers import provider_types
    from agent6.viewmodel import review
    from tests import launch_env

    titles = ("the retry loop never stops", "the retry sleeps while it holds the lock")
    reports = [json.loads(_REVIEWER_REPLY)["findings"][0] | {"title": t} for t in titles]
    reports[0]["severity"] = "warn"
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    panel = _target_reviewer(tmp_path, monkeypatch, [])
    roster = []
    for i, report in enumerate(reports):
        provider = mock.MagicMock()
        provider.call.side_effect = [
            _resp(json.dumps({"summary": "retry", "findings": rows}))
            for rows in ([report], [report] if i == 0 else [])
        ]
        roster.append(review_env.reviewer("retry", "p/r", provider))

    def observations(
        panel_id: str, verdicts: Any, known: Any, **_kwargs: Any
    ) -> tuple[review_records.FindingObservation, ...]:
        return tuple(
            review_records.FindingObservation(
                f"f{v.reviewer_index}", panel_id, f, (v.reviewer_index,)
            )
            for v in verdicts
            for f in v.findings
        )

    monkeypatch.setattr(review_gate.review_history, "observations", observations)
    target = review_records.ReviewTarget("b", "bt", "h", "ht", "h", (), "revisions")
    state = _state()
    with launch_env.scripted_provider(['[{"id":"f1","repeat_of":"f0"}]', "[]"]) as (url, calls):
        cfg = config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "openai", "base_url": url, "auth_style": "none"}},
                "models": {"default": {"model": "p/worker"}, "reviewer": {"model": "p/group"}},
                "review": {"when": "finish", "merge_repeats": True},
            }
        )
        session = runtime.build_session_providers(
            cfg,
            role="worker",
            events=sink,
            transcript_sink=provider_types.TranscriptSink(
                tmp_path / "transcripts", objects_dir=tmp_path / "objects"
            ),
            stream_text=False,
        )
        try:
            panel = dataclasses.replace(
                panel,
                settings=dataclasses.replace(
                    panel.settings,
                    reviewers=roster,
                    block_on="any",
                    repeat_provider=session.repeat_provider,
                ),
                emit=sink.emit,
            )
            view = review.ReviewView()
            for i, head_tree in enumerate(("ht0", "ht0", "ht1")):
                result = panel._sit(
                    state,
                    {"panel_id": f"p{i}", "turn": i, "execution_id": "e1", "trigger": "finish"},
                    dataclasses.replace(target, head_tree=head_tree),
                    _TARGET_DIFF,
                    block_on="any",
                    turn=i,
                    trigger="finish",
                )
                assert result and result.satisfied == (i != 0)
                if i == 1:
                    assert "reused" in result.text
                    continue
                label = titles[1] + " (2 reviewers)" if i == 0 else titles[0] + " (1 reviewer)"
                assert label in result.text
                if i == 0:
                    assert titles[0] not in result.text
                    assert state.review_panels[-1].injected_finding_ids == ("f1",)
                row = {"type": "review.panel", **state.review_panels[-1].model_dump(mode="json")}
                view = review.apply_event(view, row)
                assert label in [f.title for f in view.listed_findings]
                notices = "\n".join(review.notice_texts(row))
                assert label in notices
                if i == 0:
                    assert "Also reported: f0" in notices and titles[0] in notices
                assert len(view.listed_findings) == (1 if i == 0 else 2)
                assert not view.read_failure and view.merge_guard.open_block_ids == ("f1",)
        finally:
            session.close()
    assert [body["model"] for body in calls] == ["group", "group"]
    assert all("tools" not in body for body in calls)
    rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
    assert (
        len(
            [
                row
                for row in rows
                if row.get("actor") == "reviewer:repeats" and row["type"] == "model.result"
            ]
        )
        == 2
    )
    assert len([row for row in rows if row["type"] == "budget.update"]) >= 2


def test_review_without_grouping_keeps_the_request_bytes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Freeze the request a panel sends and the feedback returned for the worker."""
    import hashlib

    from agent6.app.session import runtime
    from agent6.config import model as config_model
    from agent6.providers import provider_types, transport
    from tests import launch_env

    wire: list[bytes] = []
    post = transport.http_post

    def record(url: str, *, content: bytes, **kwargs: Any) -> Any:
        wire.append(content)
        return post(url, content=content, **kwargs)

    monkeypatch.setattr(transport, "http_post", record)
    events: list[Any] = []
    gate = _target_reviewer(tmp_path, monkeypatch, events)
    with launch_env.scripted_provider([_REVIEWER_REPLY]) as (url, calls):
        cfg = config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "openai", "base_url": url, "auth_style": "none"}},
                "models": {"default": {"model": "p/review"}},
                "review": {"when": "finish"},
            }
        )
        session = runtime.build_session_providers(
            cfg,
            role="reviewer",
            events=event_log.EventSink(tmp_path / "logs.jsonl"),
            transcript_sink=provider_types.TranscriptSink(
                tmp_path / "transcripts", objects_dir=tmp_path / "objects"
            ),
            stream_text=False,
        )
        try:
            reviewer = review_env.reviewer("correctness", "p/review", session.provider)
            gate = dataclasses.replace(
                gate, settings=dataclasses.replace(gate.settings, reviewers=[reviewer])
            )
            result = gate.review_target(
                _state(),
                review_records.ReviewTarget("b", "bt", "h", "ht", "h", (), "revisions"),
                _TARGET_DIFF,
            )
        finally:
            session.close()
    assert len(calls) == len(wire) == 1
    assert (
        result
        and result.text
        == "- [block:correctness] (a.py:1) x = 2 breaks the invariant\n    the caller expects 1"
    )
    assert "repeat_merge" not in events[-1].model_dump(exclude_unset=True)
    assert (
        hashlib.sha256(wire[0]).hexdigest()
        == "52b0a165f403805d7e444ef994313a6ccd6b2a9a0ef18252f3d9534dc0bdb32c"
    )
