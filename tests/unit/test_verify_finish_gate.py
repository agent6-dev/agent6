# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The verify finish gate: no 'passed' over a red or stale verify; the role's `verify` runs it.

A red finish returns `harness.verify.retries` times; both ground on VerifyGate.tree_green.
"""

from __future__ import annotations

import functools
import pathlib
from collections.abc import Callable
from typing import Any, Literal
from unittest import mock

import pytest

from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    finish_gates,
    loop,
    loop_advice,
    loop_finish,
    loop_resume,
    loop_snapshot,
    loop_state,
    run_chain,
    tool_effects,
)
from agent6.harness.verify import verdict as verify_verdict
from agent6.prompts import loop as prompts_loop
from agent6.sessions import journal
from agent6.tools import command_tools, dispatch, operator_prompts
from agent6.viewmodel.session import status as session_status


def _wf(
    *,
    verify: bool,
    mode: Literal["run", "plan", "ask", "read_only"] = "run",
    root: pathlib.Path = pathlib.Path("/tmp"),
) -> loop.Harness:
    data: dict[str, Any] = (
        {
            "harness": {
                "verify": {"command": ["true"]},
            }
        }
        if verify
        else {}
    )
    return loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(root),
            config=config_model.Config.model_validate(data),
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=lambda _m: None,
        mode=mode,
    )


def _green(wf: loop.Harness, **verdict_kw: Any) -> bool | None:
    state = loop_state.LoopState(
        original_task="t", tool_calls=0, verify=verify_verdict.VerifyVerdict(**verdict_kw)
    )
    return wf.parts.gate.tree_green(state.verify)


def test_no_verify_command_is_not_gated() -> None:
    # Nothing to gate on -> None -> finish is always an honest pass.
    assert _green(_wf(verify=False), last_ok=None) is None
    assert _green(_wf(verify=False), last_ok=False) is None


def test_green_only_when_last_verify_passed_and_tree_unedited() -> None:
    wf = _wf(verify=True)
    assert _green(wf, last_ok=True, edited_since=False) is True
    # Never verified, or last verify failed -> not green.
    assert _green(wf, last_ok=None) is False
    assert _green(wf, last_ok=False) is False
    # A green verify that has since been edited over is stale -> not green.
    assert _green(wf, last_ok=True, edited_since=True) is False


def test_the_harness_gate_defaults_to_never_with_two_returns_when_on() -> None:
    """The harness runs no gate of its own by default; `finish` and `turn` are opt-in."""
    cfg = config_model.Config()
    verify = cfg.harness.verify
    assert (verify.at_start, verify.retries) == (False, 2)
    assert {cfg.models.effective(role).verify for role in cfg.models.roles} == {"never"}


def test_a_red_gate_at_the_untouched_base_is_not_returned_to_the_worker() -> None:
    wf = _wf(verify=True)
    state = loop_state.LoopState(
        original_task="t",
        tool_calls=0,
        verify=verify_verdict.VerifyVerdict(last_ok=False, baseline_ok=False),
    )
    assert not finish_gates.red_gate_returns(
        wf.parts.gate.when,
        wf.parts.config.harness.verify.retries,
        state.verify,
        state.gates.verify_retries_used,
        gate_present=wf.parts.gate.present(state.verify),
    )
    assert "untouched base" in prompts_loop.V2_VERIFY_RUNS["finish"]


def _verified(wf: loop.Harness, **verdict_kw: Any) -> str:
    state = loop_state.LoopState(
        original_task="t", tool_calls=0, verify=verify_verdict.VerifyVerdict(**verdict_kw)
    )
    return wf.parts.gate.verification(state.verify)


def test_verification_carries_the_same_verdict_the_event_does() -> None:
    """SessionResult.verified copies session.stop.verification; "failed" means an observed red.

    Exit code, auto-merge and the notify hook read it instead of `completed`; folding "no
    verify ran" into failed sent the operator to bisect a failure that never happened.
    """
    assert _verified(_wf(verify=True), last_ok=True, edited_since=False) == "passed"
    assert _verified(_wf(verify=True), last_ok=False) == "failed"
    # Red, then edited without re-verifying: the red observation stands.
    assert _verified(_wf(verify=True), last_ok=False, edited_since=True) == "failed"
    # Green but edited since: no observation covers the final tree.
    assert _verified(_wf(verify=True), last_ok=True, edited_since=True) == "unverified"
    # Never observed this execution: not red, not green.
    assert _verified(_wf(verify=True), last_ok=None) == "unverified"
    # Gateless: nothing ever gated this run, so there is no verdict to claim.
    assert _verified(_wf(verify=False), last_ok=None) == "not_applicable"


def test_a_gateless_end_and_its_verdict_agree() -> None:
    """A stop event carries the same verification word as the loop result."""
    emitted: list[dict[str, Any]] = []

    def _capture(event: journal.Event) -> None:
        emitted.append(event.model_dump(exclude_unset=True))

    cases: tuple[tuple[bool, verify_verdict.VerifyVerdict, str], ...] = (
        (False, verify_verdict.VerifyVerdict(last_ok=None), "not_applicable"),
        (True, verify_verdict.VerifyVerdict(last_ok=True, edited_since=False), "passed"),
        (True, verify_verdict.VerifyVerdict(last_ok=False), "failed"),
        (True, verify_verdict.VerifyVerdict(last_ok=None), "unverified"),
    )
    for verify, gate_verdict, verification in cases:
        wf = _wf(verify=verify)
        wf.events = mock.MagicMock(emit=_capture)
        wf.events.emit = _capture
        state = loop_state.LoopState(original_task="t", tool_calls=0, verify=gate_verdict)
        emitted.clear()
        loop_finish.finish(
            wf,
            state,
            loop_snapshot.End(
                "finish_session", "", completed=True, verdict="grounded", checkpoint=False
            ),
            turn=1,
        )
        assert emitted and emitted[-1]["verification"] == verification
        assert wf.parts.gate.verification(state.verify) == verification
        # The invariant the docstring promises: the event and the result agree.
        assert (emitted[-1]["verification"] == "passed") == (
            wf.parts.gate.verification(state.verify) == "passed"
        )


def test_the_end_event_carries_whether_the_certifying_gate_ran_scoped() -> None:
    """A scoped green is a pass with a qualifier, worded "passed · scoped gate" through status_word.

    A run that ended over a red or a stale scoped gate is "finished"; the qualifier belongs to a
    pass only.
    """
    emitted: list[dict[str, Any]] = []

    def _capture(event: journal.Event) -> None:
        emitted.append(event.model_dump(exclude_unset=True))

    wf = _wf(verify=True)
    wf.events = mock.MagicMock(emit=_capture)
    wf.events.emit = _capture
    for scoped in (True, False):
        state = loop_state.LoopState(
            original_task="t",
            tool_calls=0,
            verify=verify_verdict.VerifyVerdict(last_ok=True, scoped=scoped),
        )
        loop_finish.finish(
            wf,
            state,
            loop_snapshot.End(
                "finish_session", "", completed=True, verdict="grounded", checkpoint=False
            ),
            turn=1,
        )
        assert (emitted[-1]["verification"], emitted[-1]["scoped"]) == ("passed", scoped)
    assert session_status.status_word(
        finished=True, verification="passed", stop_reason="finish_session", scoped=True
    ) == ("passed", "scoped gate")
    assert session_status.status_word(
        finished=True,
        verification="failed",
        stop_reason="finish_session",
        scoped=True,
        gate_red=True,
    ) == ("finished", "gate red")
    assert session_status.status_word(
        finished=True, verification="unverified", stop_reason="finish_session"
    ) == (
        "finished",
        "unverified",
    )


def test_plan_and_ask_are_never_gated_on_verify() -> None:
    """Plan and ask end clean whatever the tree looks like and report no verify verdict.

    Reporting one made `agent6 plan` exit 4: preflight infers a verify command for plan, which
    never runs it, so the tree read as red while every listing said passed.
    """
    for mode in ("plan", "ask"):
        assert _verified(_wf(verify=True, mode=mode), last_ok=None) == "not_applicable"
        assert _verified(_wf(verify=True, mode=mode), last_ok=False) == "not_applicable"


def test_a_command_that_dirties_the_tree_invalidates_the_verify_pass(
    tmp_path: pathlib.Path,
) -> None:
    """A green verify does not survive a run_command that changed the tree.

    edited_since_verify was set only by the edit tools, so a model could verify green, mutate
    through run_command or an MCP tool, and finish "passed". Grounded on git, a read-only command
    keeps the pass.
    """
    import subprocess

    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "seed"], cwd=tmp_path, check=True)

    wf = _wf(verify=True, root=tmp_path)

    def dirty(tree_before: str) -> bool:
        return tool_effects._left_the_tree_dirty(wf, tree_before)

    def before(name: str) -> str:
        return tool_effects.tree_before_command(wf, name)

    sha = before("run_command")
    assert sha and before("mcp__srv__write") == sha
    assert dirty(sha) is False  # a read-only probe costs nothing
    assert before("read_file") == ""  # never asked of in-process read tools
    (tmp_path / "a.txt").write_text("mutated\n", encoding="utf-8")
    assert dirty(sha) is True
    # verify/metric are the operator's own gates; their caches must not
    # invalidate the pass they just produced.
    assert before("run_verify_command") == ""
    assert before("run_metric_command") == ""
    assert dirty("") is False


def test_a_read_only_command_over_uncommitted_work_keeps_the_verify_pass(
    tmp_path: pathlib.Path,
) -> None:
    """The edited check asks whether the command changed the tree, not whether it is uncommitted.

    Over work the chain had not recorded, every `rg` through run_command re-marked the tree
    edited, so `turn` mode re-ran the gate on identical bytes.
    """
    _git_seed(tmp_path)
    (tmp_path / "a.txt").write_text("uncommitted\n", encoding="utf-8")
    wf = _wf(verify=True, root=tmp_path)
    assert wf.parts.chain.is_dirty() is True
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.verify.note_edit()
    state.verify.note_pass()
    turn = _turn()
    before = tool_effects.tree_before_command(wf, "run_command")
    tool_effects.note(
        wf, state, turn, "run_command", _exec(0), {"argv": ["git", "diff"]}, tree_before=before
    )
    assert state.verify.green_and_untouched is True
    assert turn.edit_since_verify_pass is False
    (tmp_path / "a.txt").write_text("the command wrote this\n", encoding="utf-8")
    tool_effects.note(
        wf, state, turn, "run_command", _exec(0), {"argv": ["sed", "-i"]}, tree_before=before
    )
    assert not state.verify.green_and_untouched
    assert turn.edit_since_verify_pass


def _git_seed(tmp_path: pathlib.Path) -> str:
    import subprocess

    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "seed"], cwd=tmp_path, check=True)
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


def _snap(**kw: Any) -> Any:
    base: dict[str, Any] = {
        "observed": None,
        "messages": [],
        "tool_calls": 0,
        "next_turn": 1,
        "root_task_id": None,
        "original_task": "t",
        "verify_command": ("true",),
    }
    return loop_snapshot.SessionSnapshot(**{**base, **kw})


def _resumed_state(wf: loop.Harness, snap: Any) -> loop_state.LoopState:
    from agent6.harness import loop_conversation

    state = loop_state.LoopState(original_task="t", tool_calls=0)
    loop_resume.seed_carryover(wf, state, loop_conversation.Conversation.from_wire([]), snap)
    return state


def test_a_resumed_execution_carries_the_verify_verdict_over_an_unmoved_tree(
    tmp_path: pathlib.Path,
) -> None:
    """The verdict carries across executions when HEAD is the snapshot's and the worktree is clean.

    Execution-scoped, resuming a green-finished run and finishing without edits read "unverified";
    baseline_ok is about the base commit, which resume never moves, so it always carries.
    """
    head = _git_seed(tmp_path)
    wf = _wf(verify=True, root=tmp_path)
    snap = _snap(head_sha=head, last_verify_ok=True, edited_since_verify=False, baseline_ok=False)
    state = _resumed_state(wf, snap)
    assert state.verify.last_ok is True
    assert state.verify.edited_since is False
    assert state.verify.baseline_ok is False
    assert wf.parts.gate.verification(state.verify) == "passed"
    # A red observation carries the same way: the resumed execution stays answerable.
    red = _resumed_state(wf, _snap(head_sha=head, last_verify_ok=False))
    assert red.verify.last_ok is False


def test_the_carried_verdict_is_dropped_when_the_tree_moved(tmp_path: pathlib.Path) -> None:
    """An operator commit or edit between executions starts the execution unobserved.

    No observation covers this tree, so it fails closed like the baseline probe.
    """
    import subprocess

    head = _git_seed(tmp_path)
    wf = _wf(verify=True, root=tmp_path)
    green = {"last_verify_ok": True, "edited_since_verify": False, "baseline_ok": True}

    # Worktree dirtied between executions.
    (tmp_path / "a.txt").write_text("edited\n", encoding="utf-8")
    state = _resumed_state(wf, _snap(head_sha=head, **green))
    assert state.verify.last_ok is None
    assert state.verify.baseline_ok is True  # the base commit did not move

    # HEAD moved forward between executions.
    subprocess.run(["git", "commit", "-qam", "operator work"], cwd=tmp_path, check=True)
    assert _resumed_state(wf, _snap(head_sha=head, **green)).verify.last_ok is None

    # No head recorded at write time: nothing to compare against.
    assert _resumed_state(wf, _snap(head_sha="", **green)).verify.last_ok is None


def test_a_resumed_execution_carries_the_scoped_gate(tmp_path: pathlib.Path) -> None:
    """After the full gate overran once, a resumed execution goes straight to the scoped form.

    The fact is about the suite, so it carries whatever the tree did; the verdict still drops
    when the tree moved.
    """
    _git_seed(tmp_path)
    wf = _wf(verify=True, root=tmp_path)
    (tmp_path / "a.txt").write_text("edited\n", encoding="utf-8")
    state = _resumed_state(wf, _snap(verify_scoped=True, last_verify_ok=True))
    assert state.verify.scoped is True
    assert state.verify.last_ok is None


# ---- the harness-run gate (`models.worker.verify`) ----------------------------


def _exec(rc: int, out: str = "", *, timed_out: bool = False) -> Any:
    from agent6.tools import results

    return results.ExecResult(
        returncode=rc, stdout=out, stderr="", duration_s=1.0, exec_failed=False, timed_out=timed_out
    )


def _harness_wf(
    when: str, retries: int = 2, *, policy: str = "allow"
) -> tuple[loop.Harness, mock.MagicMock]:
    """A run-mode loop over a gate, and the mock dispatcher that owns `run_verify`."""
    data: dict[str, Any] = {
        "models": {"default": {"verify": when}},
        "harness": {
            "verify": {"command": ["true"], "retries": retries},
        },
    }
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.command_policy.return_value = policy
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(pathlib.Path("/tmp")),
            config=config_model.Config.model_validate(data),
            provider=mock.MagicMock(),
        ),
        dispatcher=dispatcher,
        logger=lambda _m: None,
        mode="run",
    )
    return wf, dispatcher


def _turn(*, finishing: bool = False, edited: bool = False) -> Any:
    turn = loop_state.TurnState(number=3, resp=mock.MagicMock(), assistant=mock.MagicMock())
    if finishing:
        turn.finish = finish_gates.FinishCall("finish_session", "done")
    if edited:
        turn.edited = True
        turn.edit_since_verify_pass = True
    return turn


def _verify_gate(wf: loop.Harness, state: loop_state.LoopState, turn: Any) -> None:
    """The verify gate's answer over *turn*, applied through the loop."""
    ctx = loop_advice.turn_context(wf, state, turn=turn.number, execution_start=1)
    loop_advice.refuse(wf, state, turn, finish_gates.verify_finish(turn, state, ctx))


def _notices(turn: Any) -> list[str]:
    from agent6.harness import loop_conversation

    return [r.text for r in turn.tool_results if isinstance(r, loop_conversation.Notice)]


def test_finish_mode_runs_the_gate_when_a_finish_arrives_over_an_unverified_tree() -> None:
    """`models.worker.verify = "finish"` runs the gate on finish_session; green certifies the tree.

    The verdict's own bookkeeping, so the finish gate sees green and auto-commit sees a pass.
    """
    wf, dispatcher = _harness_wf("finish")
    dispatcher.run_verify.return_value = _exec(0, "3 passed")
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _turn(finishing=True, edited=True)

    assert wf.parts.gate.harness_verify(state, turn) is None

    dispatcher.run_verify.assert_called_once_with(extra_argv=())
    assert state.verify.green_and_untouched and turn.verify_just_passed
    assert _notices(turn) == [
        '<harness topic="verify">finish: verify_command passed (1s).\n3 passed</harness>'
    ]
    _verify_gate(wf, state, turn)
    assert turn.finish == finish_gates.FinishCall("finish_session", "done")


def test_a_red_finish_certification_returns_to_the_model_verify_retries_times() -> None:
    """A red gate at finish returns it `harness.verify.retries` times; the next red stands."""
    wf, dispatcher = _harness_wf("finish", retries=2)
    dispatcher.run_verify.return_value = _exec(1, "1 failed")
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    seen: list[str | None] = []
    notices: list[str] = []
    for _ in range(3):
        turn = _turn(finishing=True, edited=True)
        wf.parts.gate.harness_verify(state, turn)
        _verify_gate(wf, state, turn)
        seen.append(turn.finish.summary if turn.finish is not None else None)
        notices.extend(_notices(turn))
    assert seen == [None, None, "done"]
    assert state.gates.verify_retries_used == 2
    assert wf.parts.gate.tree_green(state.verify) is False
    assert any("(return 1 of 2); 1 more red finish returns" in n for n in notices)
    assert any("(return 2 of 2); the next red finish ends the run" in n for n in notices)


def test_zero_retries_lets_the_first_red_finish_stand() -> None:
    wf, dispatcher = _harness_wf("finish", retries=0)
    dispatcher.run_verify.return_value = _exec(1)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _turn(finishing=True, edited=True)
    wf.parts.gate.harness_verify(state, turn)
    _verify_gate(wf, state, turn)
    assert turn.finish == finish_gates.FinishCall("finish_session", "done")
    assert wf.parts.gate.verification(state.verify) == "failed"


def test_a_tree_the_model_already_certified_is_not_judged_twice() -> None:
    """Green and untouched since: the finish needs no second run.

    And a turn whose own run_verify_command judged the tree is never judged on top.
    """
    wf, dispatcher = _harness_wf("finish")
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.verify.note_pass()
    turn = _turn(finishing=True)
    wf.parts.gate.harness_verify(state, turn)
    dispatcher.run_verify.assert_not_called()

    # And a RED verdict the run already holds for this tree is not re-run
    # (the finish reports the red it knows), where a green-only skip re-judged
    # it and fed the no-progress streak the one red a second time.
    wf2, dispatcher2 = _harness_wf("finish")
    state2 = loop_state.LoopState(original_task="t", tool_calls=0)
    state2.verify.note_edit()
    state2.verify.note_fail("sig")  # the model's own red verify, tree untouched since
    wf2.parts.gate.harness_verify(state2, _turn(finishing=True))
    dispatcher2.run_verify.assert_not_called()


def test_turn_mode_judges_every_editing_turn_and_finish_mode_does_not() -> None:
    for when, calls in (("turn", 1), ("finish", 0), ("never", 0)):
        wf, dispatcher = _harness_wf(when)
        dispatcher.run_verify.return_value = _exec(0)
        state = loop_state.LoopState(original_task="t", tool_calls=0)
        wf.parts.gate.harness_verify(state, _turn(edited=True))
        assert dispatcher.run_verify.call_count == calls, when


def test_never_mode_leaves_a_finish_over_an_unverified_tree_alone() -> None:
    """`never`: the measured model-driven shape.

    The harness neither runs the gate nor returns the finish; the end is reported finished, not
    passed.
    """
    wf, dispatcher = _harness_wf("never")
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _turn(finishing=True, edited=True)
    wf.parts.gate.harness_verify(state, turn)
    _verify_gate(wf, state, turn)
    dispatcher.run_verify.assert_not_called()
    assert turn.finish == finish_gates.FinishCall("finish_session", "done")
    assert wf.parts.gate.verification(state.verify) == "unverified"


def test_run_commands_deny_withholds_the_gate_from_the_harness_too() -> None:
    wf, dispatcher = _harness_wf("finish", policy="deny")
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _turn(finishing=True, edited=True)
    wf.parts.gate.harness_verify(state, turn)
    _verify_gate(wf, state, turn)
    dispatcher.run_verify.assert_not_called()
    assert turn.finish == finish_gates.FinishCall("finish_session", "done")


@pytest.mark.parametrize("caller", ["baseline", "finish", "model", "scoped"])
def test_denied_verify_is_withheld_from_harness_and_model(
    tmp_path: pathlib.Path, caller: str
) -> None:
    """One denied verification removes the tool and prevents another approval prompt."""
    from agent6.harness import toolset
    from agent6.tools import dispatch, tool_errors

    cfg = config_model.Config.model_validate(
        {
            "models": {"default": {"verify": "finish"}},
            "sandbox": {"run_commands": "ask"},
            "harness": {
                "verify": {"command": ["pytest"], "at_start": True},
            },
        }
    )
    prompts = mock.MagicMock()
    prompts.approve.return_value = operator_prompts.ApprovalAnswer("no", "stdin")
    dispatcher = dispatch.ToolDispatcher(root=tmp_path, config=cfg, prompts=prompts)
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=cfg,
            provider=mock.MagicMock(),
        ),
        dispatcher=dispatcher,
        logger=lambda _m: None,
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    assert "run_verify_command" in {
        t.name for t in toolset.tool_definitions(dispatcher, mode="run")
    }
    if caller == "baseline":
        wf.parts.gate.start_baseline(state)
    elif caller == "finish":
        wf.parts.gate.harness_verify(state, _turn(finishing=True))
    elif caller == "scoped":
        with mock.patch.object(
            type(wf.parts.gate), "scope_paths", return_value=("tests/test_demo.py",)
        ):
            wf.parts.gate.scoped_followup(state, _turn())
    else:
        with pytest.raises(tool_errors.ToolDeniedError):
            dispatcher.dispatch("run_verify_command", {})
    assert dispatcher.tool_is_withheld("run_verify_command")
    assert "run_verify_command" not in {
        t.name for t in toolset.tool_definitions(dispatcher, mode="run")
    }
    assert not wf.parts.gate.present(state.verify)
    assert wf.parts.gate.verification(state.verify) == "unverified"
    prompts.approve.return_value = operator_prompts.ApprovalAnswer("yes", "stdin", approved=True)
    with pytest.raises(tool_errors.ToolDeniedError, match="withheld"):
        dispatcher.dispatch("run_verify_command", {})
    wf.parts.gate.harness_verify(state, _turn(finishing=True))
    assert prompts.approve.call_count == 1


def test_a_denied_gate_is_withheld_for_the_run_and_the_finish_stands() -> None:
    """A gate not approved under `ask` is withheld for the rest of the run, and the finish stands.

    The model is told so; bouncing the finish against a denial burned every retry on a wall
    nobody could open.
    """
    from agent6.tools import tool_errors

    wf, dispatcher = _harness_wf("finish", retries=2)
    dispatcher.run_verify.side_effect = tool_errors.ToolDeniedError(
        "run_verify_command not approved"
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _turn(finishing=True, edited=True)
    wf.parts.gate.harness_verify(state, turn)
    assert _notices(turn) == [
        '<harness topic="verify">finish: not run: run_verify_command not approved.'
        " The gate is withheld for the rest of the run; the run ends unverified.</harness>"
    ]
    _verify_gate(wf, state, turn)
    assert turn.finish == finish_gates.FinishCall("finish_session", "done")  # no bounce
    assert state.gates.verify_retries_used == 0
    assert wf.parts.gate.verification(state.verify) == "unverified"

    # A later end never re-asks: the withheld gate stays withheld.
    turn2 = _turn(finishing=True, edited=True)
    wf.parts.gate.harness_verify(state, turn2)
    assert dispatcher.run_verify.call_count == 1
    assert _notices(turn2) == []


def test_the_prompt_states_when_the_harness_runs_the_gate() -> None:
    from agent6 import kinds
    from agent6.harness.prompt import blocks as prompt_blocks

    repo = kinds.RepoSummary(
        root=pathlib.Path("/tmp"),
        branch="main",
        head_sha="0" * 40,
        file_count=0,
        top_level=(),
        agents_md="",
        recent_log="",
    )

    def block(when: str, mode: Literal["run", "plan", "ask"] = "run", *, retries: int = 1) -> str:
        cfg = config_model.Config.model_validate(
            {
                "models": {"default": {"verify": when}},
                "harness": {
                    "verify": {"command": ["true"], "retries": retries},
                },
            }
        )
        return prompt_blocks.build_system_prompt(config=cfg, repo=repo, mode=mode, skills=None)

    assert (
        "The harness runs it when finish_session is called over a tree no verify verdict covers."
        " While the gate"
    ) in block("finish")
    assert (
        "The harness runs it over a tree no verdict covers: after a turn that edits the tree,"
        " and when finish_session is called. While the gate"
    ) in block("turn")
    never = "The harness does not run it after a turn or when the run ends."
    assert never in block("never")
    for when in ("finish", "turn"):
        assert "finish_session returns to you, at most 0 times;" in block(when, retries=0)
        assert "finish_session returns to you, at most 2 times;" in block(when, retries=2)
        # A tree without a pass returns the finish, with or without output from the gate.
        # Another finish check can still return the finish that this gate lets through.
        assert (
            " While the gate has not passed on the current tree, finish_session returns to you,"
            " at most 1 time; after that the finish stands and the run ends without a pass, unless"
            " finish_session returns for another reason. A gate the harness saw red on the"
            " untouched base returns no finish until it has passed once.\n" in block(when)
        )
        assert never in block(when, mode="plan")
        assert never in block(when, mode="ask")
    # the commit fact is the same whatever the policy: every editing turn is checkpointed
    for when in ("finish", "never"):
        assert "commits each editing turn to the run's own ref" in block(when)
    assert "after each passing" not in block("never")


def test_a_verify_followed_by_an_edit_in_one_turn_is_judged_again() -> None:
    """Under `turn` an edit after a green gate in the same turn makes the harness run it again."""
    wf, dispatcher = _harness_wf("turn")
    dispatcher.run_verify.return_value = _exec(0)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _turn(edited=True)
    turn.verify_just_passed = True  # the model's own green, then the edit
    turn.edit_since_verify_pass = True
    wf.parts.gate.harness_verify(state, turn)
    dispatcher.run_verify.assert_called_once_with(extra_argv=())


def _scoped_wf(
    root: pathlib.Path, command: list[str], *, when: str = "finish"
) -> tuple[loop.Harness, mock.MagicMock]:
    """A harness-gated loop whose root holds pkg/mod.py + tests/test_mod.py."""
    for rel in ("pkg/mod.py", "tests/test_mod.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("")
    data: dict[str, Any] = {
        "models": {"default": {"verify": when}},
        "harness": {
            "verify": {"command": command},
        },
    }
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.command_policy.return_value = "allow"
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(root),
            config=config_model.Config.model_validate(data),
            provider=mock.MagicMock(),
        ),
        dispatcher=dispatcher,
        logger=lambda _m: None,
        mode="run",
    )
    return wf, dispatcher


def _fake_diff(_self: loop.Harness) -> str:
    return "diff --git a/pkg/mod.py b/pkg/mod.py\n"


def test_a_timed_out_gate_reruns_scoped_to_the_nearest_tests(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """A full gate that overran verify_timeout_s is re-run scoped to the tests nearest the diff.

    The verdict comes from the scoped run and the notice names the scope; later gates go straight
    to the scoped form. Big-repo executions had finished over a gate that certified nothing.
    """
    monkeypatch.setattr(run_chain.RunChain, "diff_since_base", _fake_diff)
    wf, dispatcher = _scoped_wf(tmp_path, ["python", "-m", "pytest", "-q"])
    emitted: list[tuple[str, dict[str, Any]]] = []

    def _capture(event: journal.Event) -> None:
        emitted.append((event.TYPE, event.model_dump(exclude_unset=True)))

    wf.events = mock.MagicMock(emit=_capture)
    dispatcher.run_verify.side_effect = [_exec(124, timed_out=True), _exec(0)]
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _turn(finishing=True)
    wf.parts.gate.harness_verify(state, turn)
    assert [c.kwargs["extra_argv"] for c in dispatcher.run_verify.call_args_list] == [
        (),
        ("tests/test_mod.py",),
    ]
    assert state.verify.scoped is True
    assert turn.verify_just_passed is True
    notice = turn.tool_results[-1].text
    assert "the gate ran scoped to the tests nearest the run's change (tests/test_mod.py)" in notice
    assert "not a full-suite pass" in notice
    assert ("verify.scoped", {"paths": ("tests/test_mod.py",), "turn": 3}) in emitted
    # The next gate skips the doomed full run.
    dispatcher.run_verify.reset_mock(side_effect=True)
    dispatcher.run_verify.return_value = _exec(0)
    state.verify.note_edit()
    turn2 = _turn(finishing=True, edited=True)
    wf.parts.gate.harness_verify(state, turn2)
    dispatcher.run_verify.assert_called_once_with(extra_argv=("tests/test_mod.py",))


def test_exit_124_does_not_trigger_a_scoped_retry(tmp_path: pathlib.Path, monkeypatch: Any) -> None:
    """A gate's own exit 124 is a failure, not a reason to run a smaller gate."""
    monkeypatch.setattr(run_chain.RunChain, "diff_since_base", _fake_diff)
    wf, dispatcher = _scoped_wf(tmp_path, ["python", "-m", "pytest", "-q"])
    dispatcher.run_verify.return_value = _exec(124)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    wf.parts.gate.harness_verify(state, _turn(finishing=True))
    assert not state.verify.scoped
    assert state.verify.last_ok is False


def test_a_timed_out_non_pytest_gate_stays_a_plain_timeout(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """Only pytest takes file-path selection; another gate that times out is reported as is."""
    monkeypatch.setattr(run_chain.RunChain, "diff_since_base", _fake_diff)
    wf, dispatcher = _scoped_wf(tmp_path, ["make", "test"])
    dispatcher.run_verify.return_value = _exec(124, timed_out=True)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _turn(finishing=True)
    wf.parts.gate.harness_verify(state, turn)
    dispatcher.run_verify.assert_called_once_with(extra_argv=())
    assert state.verify.scoped is False
    assert "scoped" not in turn.tool_results[-1].text


@pytest.mark.parametrize(
    "command",
    [
        ["sh", "-c", "uv run ruff check && uv run pytest"],
        ["python", "-m", "pytest", "-q", "tests"],
    ],
    ids=["sh-c-pipeline", "pytest-naming-a-path"],
)
def test_a_gate_that_cannot_take_appended_paths_stays_a_plain_timeout(
    tmp_path: pathlib.Path, monkeypatch: Any, command: list[str]
) -> None:
    """Neither a `sh -c` script nor `pytest tests` scopes.

    The script binds appended paths as $0 and $1, and the dir unions with the files: an identical
    full command, a second timeout, and a false "ran scoped" notice.
    """
    monkeypatch.setattr(run_chain.RunChain, "diff_since_base", _fake_diff)
    wf, dispatcher = _scoped_wf(tmp_path, command)
    dispatcher.run_verify.return_value = _exec(124, timed_out=True)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _turn(finishing=True)
    wf.parts.gate.harness_verify(state, turn)
    dispatcher.run_verify.assert_called_once_with(extra_argv=())
    assert state.verify.scoped is False
    assert _notices(turn) == [
        '<harness topic="verify">finish: verify_command exit 124 (1s).</harness>'
    ]


def test_a_timeout_with_no_nearby_tests_stands(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """With nothing near the change to run, a timeout leaves no verdict and scoping stays off."""
    head = _git_seed(tmp_path)
    (tmp_path / "a.txt").write_text("changed\n", encoding="utf-8")
    cfg = config_model.Config.model_validate(
        {
            "models": {"default": {"verify": "finish"}},
            "harness": {"verify": {"command": ["pytest"]}},
            "sandbox": {"run_commands": "allow"},
        }
    )
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path, base_sha=head),
            config=cfg,
            provider=mock.MagicMock(),
        ),
        dispatcher=build_dispatcher(root=tmp_path, config=cfg),
        logger=lambda _: None,
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _turn(finishing=True)
    with mock.patch.object(
        command_tools, "run_argv_in_jail", return_value=_exec(124, timed_out=True)
    ) as run:
        wf.parts.gate.harness_verify(state, turn)
    run.assert_called_once()
    assert run.call_args.args[0] == ("pytest",)
    assert state.verify.scoped is False
    assert turn.verify_just_failed is False
    assert wf.parts.gate.verification(state.verify) == "unverified"


def test_a_models_own_timed_out_gate_gets_the_scoped_followup(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """run_verify_command exit 124 from the model's OWN call gets the scoped follow-up too.

    The harness-gate fallback alone never reached this flow (a self-judged turn is not re-judged),
    so pilot executions timed out at the full budget with no scoped re-run ever firing.
    """
    monkeypatch.setattr(run_chain.RunChain, "diff_since_base", _fake_diff)
    wf, dispatcher = _scoped_wf(tmp_path, ["python", "-m", "pytest", "-q"])
    dispatcher.run_verify.return_value = _exec(0)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _turn()
    tool_effects.note(wf, state, turn, "run_verify_command", _exec(124, timed_out=True), {})
    dispatcher.run_verify.assert_called_once_with(extra_argv=("tests/test_mod.py",))
    assert state.verify.scoped is True
    assert turn.verify_just_passed is True  # the scoped green stands
    assert "not a full-suite pass" in turn.tool_results[-1].text
    # The timeout must not trigger a verify_fail panel beside the scoped green.
    assert turn.verify_just_failed is False
    assert state.verify.fail_streak == 0


def test_never_mode_gives_the_models_timed_out_gate_the_same_scoped_followup(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """The scoped re-run belongs to the model's own verify call, whatever `models.worker.verify` is.

    Under `never` a timeout in the model's run_verify_command got no re-run, so the only gate
    policy without a harness run also lost the fallback for a slow pytest gate.
    """
    monkeypatch.setattr(run_chain.RunChain, "diff_since_base", _fake_diff)
    wf, dispatcher = _scoped_wf(tmp_path, ["python", "-m", "pytest", "-q"], when="never")
    dispatcher.run_verify.return_value = _exec(0)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _turn()
    tool_effects.note(wf, state, turn, "run_verify_command", _exec(124, timed_out=True), {})
    dispatcher.run_verify.assert_called_once_with(extra_argv=("tests/test_mod.py",))
    assert state.verify.scoped is True
    assert turn.verify_just_passed is True


def test_a_full_green_from_the_models_own_gate_unarms_scoping(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """A green from the model's own full run_verify_command ends scoping and reads "passed"."""
    monkeypatch.setattr(run_chain.RunChain, "diff_since_base", _fake_diff)
    wf, dispatcher = _scoped_wf(tmp_path, ["python", "-m", "pytest", "-q"])
    dispatcher.run_verify.return_value = _exec(0)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    tool_effects.note(wf, state, _turn(), "run_verify_command", _exec(124, timed_out=True), {})
    assert state.verify.scoped is True
    turn = _turn()
    tool_effects.note(wf, state, turn, "run_verify_command", _exec(0), {})
    assert not state.verify.scoped
    assert turn.verify_just_passed is True
    dispatcher.run_verify.assert_called_once_with(extra_argv=("tests/test_mod.py",))


def test_a_denied_scoped_rerun_withholds_the_gate_for_the_run(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """One denial means the same on both call sites, and a later finish never asks again."""
    from agent6.tools import tool_errors

    monkeypatch.setattr(run_chain.RunChain, "diff_since_base", _fake_diff)
    wf, dispatcher = _scoped_wf(tmp_path, ["python", "-m", "pytest", "-q"])
    dispatcher.run_verify.side_effect = [
        _exec(124, timed_out=True),
        tool_errors.ToolDeniedError("run_verify_command not approved"),
    ]
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _turn(finishing=True)
    wf.parts.gate.harness_verify(state, turn)
    assert dispatcher.verify_withheld is True
    assert (
        '<harness topic="verify">scoped re-run: not run: run_verify_command not approved.'
        " The gate is withheld for the rest of the run; the run ends unverified.</harness>"
    ) in _notices(turn)
    turn2 = _turn(finishing=True, edited=True)
    wf.parts.gate.harness_verify(state, turn2)
    assert dispatcher.run_verify.call_count == 2
    _verify_gate(wf, state, turn2)
    assert turn2.finish == finish_gates.FinishCall("finish_session", "done")


def test_a_silent_finish_over_a_standing_red_is_handed_back() -> None:
    """The model ran the gate itself and it was red; its next turn is prose with no tool call.

    The harness gate is skipped (that red already covers the untouched tree), so no verify fails on
    THIS turn, and the end was accepted as if the gate had never been red. The standing verdict
    decides.
    """
    from agent6.tools import results

    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.command_policy.return_value = "allow"
    dispatcher.run_verify.return_value = results.ExecResult(
        returncode=1, stdout="1 failed", stderr="", duration_s=1.0, exec_failed=False
    )
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(pathlib.Path("/tmp")),
            config=config_model.Config.model_validate(
                {
                    "models": {"default": {"verify": "finish"}},
                    "harness": {
                        "verify": {"command": ["true"], "retries": 2},
                    },
                }
            ),
            provider=mock.MagicMock(),
        ),
        dispatcher=dispatcher,
        logger=lambda _m: None,
        mode="run",
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.verify.note_edit()
    state.verify.note_fail("sig")
    turn = loop_state.TurnState(number=4, resp=mock.MagicMock(), assistant=mock.MagicMock())

    loop_advice.end_gates(
        wf,
        state,
        turn,
        loop_advice.turn_context(wf, state, turn=turn.number, execution_start=1),
        ending="silent_finish",
        gates=finish_gates.SILENT_END_GATES,
    )

    assert dispatcher.run_verify.call_count == 0, "the standing red covers the tree"
    assert turn.end_returned is True
    assert state.gates.verify_retries_used == 1


@pytest.mark.parametrize(("policy", "withheld"), [("deny", False), ("ask", True)])
def test_a_silent_end_is_not_handed_back_over_a_gate_the_model_cannot_run(
    policy: str, withheld: bool
) -> None:
    """The standing red decides the hand-back, with finish_session's own guards.

    A withheld or denied gate is not the model's to fix, and bouncing the end told it to.
    """
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.command_policy.return_value = policy
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(pathlib.Path("/tmp")),
            config=config_model.Config.model_validate(
                {
                    "models": {"default": {"verify": "turn"}},
                    "harness": {
                        "verify": {"command": ["true"], "retries": 2},
                    },
                }
            ),
            provider=mock.MagicMock(),
        ),
        dispatcher=dispatcher,
        logger=lambda _m: None,
        mode="run",
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.verify.note_edit()
    state.verify.note_fail("sig")
    dispatcher.verify_withheld = withheld
    state.verify.note_edit()
    turn = loop_state.TurnState(number=7, resp=mock.MagicMock(), assistant=mock.MagicMock())

    loop_advice.end_gates(
        wf,
        state,
        turn,
        loop_advice.turn_context(wf, state, turn=turn.number, execution_start=1),
        ending="silent_finish",
        gates=finish_gates.SILENT_END_GATES,
    )

    assert turn.end_returned is False
    assert dispatcher.run_verify.call_count == 0


def test_scope_paths_passes_hide_set(tmp_path: pathlib.Path) -> None:
    """The scoped gate picked tests under the gate's hidden paths."""
    wf, _ = _scoped_wf(tmp_path, ["pytest"])
    wf.parts.gate.hide = (str(tmp_path / "tests"),)
    with mock.patch.object(
        run_chain.RunChain, "diff_since_base", return_value="diff --git a/pkg/mod.py b/pkg/mod.py\n"
    ):
        assert wf.parts.gate.scope_paths(verify_verdict.VerifyVerdict()) == ()


def test_edits_made_and_undone_leave_the_verified_tree_green(tmp_path: pathlib.Path) -> None:
    """The gate's word follows the tree: a restored tree is the one the gate passed.

    An execution whose mutation check edited and restored a file ended "finished · unverified"
    with its final tree equal to the verified one.
    """
    _git_seed(tmp_path)
    wf = _wf(verify=True, root=tmp_path)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.verify.verify_tree = wf.parts.chain.tree_sha()
    state.verify.note_pass()
    assert wf.parts.gate.tree_green(state.verify) is True
    probe = tmp_path / "probe.txt"
    probe.write_text("probe\n", encoding="utf-8")
    state.verify.note_edit()
    assert wf.parts.gate.tree_green(state.verify) is False
    probe.unlink()
    assert wf.parts.gate.tree_green(state.verify) is True
    assert wf.parts.gate.verification(state.verify) == "passed"
