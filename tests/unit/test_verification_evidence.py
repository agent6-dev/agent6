from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
from collections.abc import Callable, Iterable
from typing import Any, Literal
from unittest import mock

import pytest

from agent6 import budget, kinds
from agent6.app import finalize, reporter
from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    loop,
    loop_finish,
    loop_resume,
    loop_snapshot,
    loop_state,
    run_chain,
)
from agent6.sandbox import jail_session
from agent6.sessions import event_log
from agent6.sessions import layout as sessions_layout
from agent6.tools import (
    command_tools,
    dispatch,
    operator_prompts,
    result_format,
    results,
    tool_errors,
)
from agent6.vcs.git import ref_read, tree_read
from agent6.viewmodel import format, listing, transcript
from agent6.viewmodel.session import log as session_log
from agent6.viewmodel.session import state as session_state
from agent6.viewmodel.session import status as session_status
from agent6.viewmodel.session import view as session_view
from tests.unit import test_loop_parent
from tests.unit import test_verify_finish_gate as gate_tests


def _dispatcher(
    build: Callable[..., dispatch.ToolDispatcher],
    root: pathlib.Path,
    journal: pathlib.Path,
    policy: str = "allow",
    answers: Iterable[str] = (),
) -> dispatch.ToolDispatcher:
    """Build a dispatcher whose operator gives `answers` to its approvals, in order."""
    config = config_model.Config.model_validate(
        {
            "harness": {
                "verify": {"command": ["true"]},
            },
            "sandbox": {"run_commands": policy, "network": "host"},
        }
    )
    replies = iter(answers)
    prompts = operator_prompts.OperatorPrompts(
        approver=lambda _: operator_prompts.ApprovalAnswer(next(replies), "stdin")
    )
    return build(root=root, config=config, events=event_log.EventSink(journal), prompts=prompts)


def _events(journal: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in journal.read_text().splitlines()]


def _gate_harness(
    tmp_path: pathlib.Path,
    build: Callable[..., dispatch.ToolDispatcher],
    provider: mock.MagicMock,
    gate: dict[str, object],
    *,
    when: str = "never",
) -> tuple[loop.Harness, sessions_layout.SessionLayout]:
    """Give both the baseline and the run's own gates a known base commit."""
    repo = tmp_path / "repo"
    repo.mkdir()
    head = gate_tests._git_seed(repo)
    layout = sessions_layout.SessionLayout(tmp_path / "state", "run-check")
    layout.session_dir.mkdir(parents=True)
    events = event_log.EventSink(layout.logs_path)
    cfg = config_model.Config.model_validate(
        {
            "models": {"default": {"verify": when}},
            "harness": {"verify": gate},
            "sandbox": {"run_commands": "allow"},
        }
    )
    chain = run_chain.RunChain(
        repo, ref=ref_read.chain_ref_for(layout.session_id), fallback_parent=head, base_sha=head
    )
    harness = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=chain,
            config=cfg,
            provider=provider,
        ),
        dispatcher=build(root=repo, config=cfg, events=events),
        events=events,
        logger=lambda _: None,
    )
    return harness, layout


@pytest.mark.parametrize(
    ("when", "outcome", "exit_code"),
    [
        ("finish", "timed_out", 4),
        ("turn", "timed_out", 4),
        ("never", "timed_out", 0),
        ("finish", "failed", 4),
        ("never", "failed", 4),
    ],
)
def test_finish_distinguishes_a_gate_timeout_from_a_red_gate(
    tmp_path: pathlib.Path,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
    when: str,
    outcome: str,
    exit_code: int,
) -> None:
    """A timeout leaves no verdict, but the end still names the limit the gate hit."""
    timeout = outcome == "timed_out"
    gate: dict[str, object] = {"retries": 0}
    provider = mock.MagicMock()
    replies = []
    if timeout:
        gate.update(command=["sleep", "3"], timeout_s=0.05)
    else:
        gate["command"] = ["grep", "-qx", "x", "a.txt"]
        edit = {"path": "a.txt", "old_string": "x", "new_string": "changed"}
        replies.append(test_loop_parent._resp_tool("apply_edit", edit, "edit"))
    if when == "never":
        replies.append(test_loop_parent._resp_tool("run_verify_command", {}, "verify"))
    replies.append(test_loop_parent._resp_tool("finish_session", {"summary": "done"}, "finish"))
    provider.call.side_effect = replies
    harness, layout = _gate_harness(tmp_path, build_dispatcher, provider, gate, when=when)
    result = harness.run("Check the tree.")
    rows = _events(layout.logs_path)
    assert [r["outcome"] for r in rows if r["type"] == "verify.end"] == [outcome]
    assert [r["verification"] for r in rows if r["type"] == "session.stop"] == [
        "unverified" if timeout else "failed"
    ]
    assert result.reason == "finish_session"
    assert finalize.session_exit_code(result, harness_gate=when != "never") == exit_code

    label = "finished · gate timed out" if timeout else "finished · gate red"
    _assert_gate_end(harness.parts.chain.root, layout, result, label, outcome)


@pytest.mark.parametrize(
    ("stale_gate", "reason", "label"),
    [
        ("", "gate_red_at_base", "finished · gate timed out"),
        ("run the new suite", "gate_stale", "finished · gate stale"),
    ],
)
def test_a_timeout_after_a_red_base_keeps_the_reason_and_names_the_last_gate(
    tmp_path: pathlib.Path,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
    stale_gate: str,
    reason: str,
    label: str,
) -> None:
    """A red baseline cannot hide a timeout, but a stale gate keeps its headline."""
    provider = mock.MagicMock()
    finish = {"summary": "done", "stale_gate": stale_gate}
    provider.call.side_effect = [
        test_loop_parent._resp_tool("run_verify_command", {}, "base"),
        test_loop_parent._resp_tool("run_verify_command", {}, "retry"),
        test_loop_parent._resp_tool("finish_session", finish, "finish"),
    ]
    harness, layout = _gate_harness(
        tmp_path,
        build_dispatcher,
        provider,
        {"command": ["pytest"], "timeout_s": 1},
        when="never",
    )
    attempts = [gate_tests._exec(1), gate_tests._exec(124, timed_out=True)]
    with mock.patch.object(command_tools, "run_argv_in_jail", side_effect=attempts):
        result = harness.run("Check the tree.")
    rows = _events(layout.logs_path)
    assert [r["ok"] for r in rows if r["type"] == "verify.baseline"] == [False]
    assert [r["outcome"] for r in rows if r["type"] == "verify.end"] == ["failed", "timed_out"]
    assert [(r["reason"], r["verification"]) for r in rows if r["type"] == "session.stop"] == [
        (reason, "unverified")
    ]
    assert finalize.session_exit_code(result, harness_gate=False) == 0
    _assert_gate_end(harness.parts.chain.root, layout, result, label, "timed_out", limit="1")


def _assert_gate_end(
    repo: pathlib.Path,
    layout: sessions_layout.SessionLayout,
    result: loop_snapshot.SessionResult,
    label: str,
    outcome: str,
    limit: str = "0.05",
) -> None:
    rows = _events(layout.logs_path)
    summary = listing.summarize_session_dir(layout.session_dir)
    assert format.status_label(summary.status, summary.detail) == label
    facts = session_view.status_facts(session_state.fold_session(rows))
    status = session_status.status_for_session_dir(layout.session_dir, facts)
    assert format.status_label(*status) == label
    assert [i.name for i in transcript.fold_transcript(rows) if i.kind == "done"] == [label]
    assert session_log.scan_session_log(layout.logs_path).gate_word() == outcome

    lines: list[str] = []
    finalize.print_session_end(
        result,
        layout=layout,
        cwd=repo,
        budget=budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1),
        console_stream=False,
        reporter=reporter.Reporter(out=lines.append, err=lines.append),
    )
    assert f"\n{label}" in lines
    if outcome == "timed_out":
        assert (
            f"\nthe verify gate ran out its {limit}s limit (harness.verify.timeout_s),"
            " so it gave no verdict on the final tree."
        ) in lines
        assert (
            "  raise the limit:  agent6 config set --repo harness.verify.timeout_s <seconds>"
        ) in lines
        assert "nothing verified" not in "\n".join(lines)


@pytest.mark.parametrize(
    "rc,outcome", [(0, "passed"), (1, "failed"), (124, "timed_out"), (-2, "interrupted")]
)
@pytest.mark.parametrize("scoped", [False, True])
def test_attempt_records_tree_id_scope_and_output_caps(
    tmp_path: pathlib.Path,
    rc: int,
    outcome: str,
    scoped: bool,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
) -> None:
    """Harness calls carry evidence without a model tool call id."""
    repo = tmp_path / "repo"
    repo.mkdir()
    head = gate_tests._git_seed(repo)
    journal = tmp_path / "logs.jsonl"
    dispatcher = _dispatcher(build_dispatcher, repo, journal)
    raw = kinds.CommandResult(
        argv=("true",),
        returncode=rc,
        timed_out=outcome == "timed_out",
        stdout="x" * 21000,
        stderr="error",
        duration_s=1.0,
        exec_failed=False,
    )
    with mock.patch.object(jail_session.JailSession, "run", return_value=raw):
        result = dispatcher.run_verify(extra_argv=("tests/test_x.py",) if scoped else ())
    by_type = {event["type"]: event for event in _events(journal)}
    target, start, end = by_type["execution.target"], by_type["verify.start"], by_type["verify.end"]
    assert start["target_id"] == end["target_id"] == target["target_id"]
    assert end.get("verify_id"), end
    assert start["verify_id"] == end["verify_id"]
    assert end["tree_before"] == end["tree_after"] == tree_read.tree_sha(repo, head)
    assert end["outcome"] == outcome
    assert end["scoped"] is scoped
    assert end["selected_paths"] == (["tests/test_x.py"] if scoped else [])
    assert len(end["stdout_tail"]) == 2000
    assert end["stdout_truncated"] is True and end["stderr_truncated"] is False
    assert result.to_wire()["verification"]["verify_id"] == end["verify_id"]
    assert result.to_wire()["stdout_truncated"] is False


@pytest.mark.parametrize("model", [False, True])
@pytest.mark.parametrize("policy", ["allow", "ask"])
def test_verify_start_states_its_approval_wait_and_tool_identity(
    tmp_path: pathlib.Path,
    model: bool,
    policy: str,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
) -> None:
    """The start marker knows whether approval is required before the prompt is emitted."""
    journal = tmp_path / "logs.jsonl"
    dispatcher = _dispatcher(build_dispatcher, tmp_path, journal, policy, answers=["yes"])
    with mock.patch.object(
        command_tools,
        "run_argv_in_jail",
        return_value=results.ExecResult(
            returncode=0, stdout="", stderr="", duration_s=0.2, exec_failed=False
        ),
    ):
        if model:
            dispatcher.dispatch("run_verify_command", {})
        else:
            dispatcher.run_verify()
    rows = _events(journal)
    start = next(row for row in rows if row["type"] == "verify.start")
    assert start["approval_required"] is (policy == "ask")
    calls = [row for row in rows if row["type"] == "tool.call"]
    assert start.get("call_id") == (calls[0]["call_id"] if model else None)


@pytest.mark.parametrize("policy", ["deny", "ask"])
def test_denial_is_an_attempt_without_a_verdict(
    tmp_path: pathlib.Path, policy: str, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """Both denial paths record missing verification rather than empty success."""
    journal = tmp_path / "logs.jsonl"
    dispatcher = _dispatcher(build_dispatcher, tmp_path, journal, policy, answers=["no"])
    with pytest.raises(tool_errors.ToolDeniedError):
        dispatcher.run_verify()
    end = _events(journal)[-1]
    assert end["outcome"] == "denied" and end["exit_code"] is None


def test_interrupted_approval_prints_no_command_result(
    tmp_path: pathlib.Path,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ctrl-C at the prompt timed the wait as a failed verification."""
    from agent6.ui.cli import console_render

    def interrupt() -> str:
        raise KeyboardInterrupt

    journal = tmp_path / "logs.jsonl"
    dispatcher = _dispatcher(build_dispatcher, tmp_path, journal, "ask", iter(interrupt, ""))
    with pytest.raises(KeyboardInterrupt):
        dispatcher.run_verify()
    stream = console_render.ConsoleView(color=False)
    for event in _events(journal):
        stream(event)
    assert capsys.readouterr().err.splitlines()[-1].strip() == (
        "verify: approval interrupted, command did not run"
    )


@pytest.mark.parametrize(
    "exception,outcome",
    [
        (tool_errors.ToolError("jail unavailable"), "unavailable"),
        (KeyboardInterrupt(), "interrupted"),
    ],
)
def test_exception_keeps_an_attempt(
    tmp_path: pathlib.Path,
    exception: BaseException,
    outcome: str,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
) -> None:
    """An interrupted or unavailable command leaves an evidence record."""
    journal = tmp_path / "logs.jsonl"
    dispatcher = _dispatcher(build_dispatcher, tmp_path, journal)
    with (
        mock.patch.object(command_tools, "run_argv_in_jail", side_effect=exception),
        pytest.raises(type(exception)),
    ):
        dispatcher.run_verify()
    end = _events(journal)[-1]
    assert end["outcome"] == outcome
    assert end["stdout_truncated"] is None and end["stderr_truncated"] is None


def test_refusal_truncation_marks_the_reason_not_the_streams(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """A refusal text past 2000 characters marked stderr truncated; no stream was captured."""
    journal = tmp_path / "logs.jsonl"
    dispatcher = _dispatcher(build_dispatcher, tmp_path, journal)
    with (
        mock.patch.object(
            dispatcher, "_approve_command", side_effect=tool_errors.ToolDeniedError("x" * 2001)
        ),
        pytest.raises(tool_errors.ToolDeniedError),
    ):
        dispatcher.run_verify()
    end = _events(journal)[-1]
    assert end["outcome"] == "denied"
    assert end["reason"] == "x" * 2000 + " (truncated)"
    assert end["stdout_truncated"] is False and end["stderr_truncated"] is False


@pytest.mark.parametrize("reason_length", [2001, 20001])
def test_an_execution_refusal_has_no_truncated_stderr(
    tmp_path: pathlib.Path,
    reason_length: int,
    build_dispatcher: Callable[..., dispatch.ToolDispatcher],
) -> None:
    """A long execution refusal is a reason, not a truncated stderr stream."""
    journal = tmp_path / "logs.jsonl"
    dispatcher = _dispatcher(build_dispatcher, tmp_path, journal)
    raw = kinds.CommandResult(
        argv=("true",),
        returncode=127,
        stdout="",
        stderr="x" * reason_length,
        duration_s=0.0,
        exec_failed=True,
    )
    with (
        mock.patch.object(jail_session.JailSession, "run", return_value=raw),
        pytest.raises(tool_errors.OperatorCommandUnexecutableError),
    ):
        dispatcher.run_verify()
    end = _events(journal)[-1]
    assert end["outcome"] == "unavailable"
    assert end["reason"] and end["stderr_tail"] == ""
    assert end["stderr_truncated"] is False
    assert dispatcher.last_verification is not None
    assert dispatcher.last_verification.stderr_truncated is False


def test_a_verifying_command_cannot_certify_its_own_edit(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """Exit zero after writing the tree leaves the final tree unverified."""
    repo = tmp_path / "repo"
    repo.mkdir()
    gate_tests._git_seed(repo)
    dispatcher = _dispatcher(build_dispatcher, repo, tmp_path / "logs.jsonl")
    harness = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(repo),
            config=config_model.Config.model_validate(
                {
                    "harness": {
                        "verify": {"command": ["true"]},
                    }
                }
            ),
            provider=mock.MagicMock(),
        ),
        dispatcher=dispatcher,
        logger=lambda _: None,
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)

    def edit(*args: Any, **kwargs: Any) -> results.ExecResult:
        (repo / "changed.txt").write_text("changed")
        return results.ExecResult(
            returncode=0, stdout="pass", stderr="", duration_s=1.0, exec_failed=False
        )

    with mock.patch.object(command_tools, "run_argv_in_jail", side_effect=edit):
        result = dispatcher.run_verify()
    turn = gate_tests._turn()
    harness.parts.gate.note_result(state, turn, result)
    notices = str(turn.tool_results)
    assert "changed the tree" in notices and "does not certify" in notices
    assert harness.parts.gate.verification(state.verify) == "unverified"
    assert not state.verify.judged_and_untouched


def test_result_format_marks_only_launcher_cuts() -> None:
    """Only the launcher can have cut a stream before the result enters the conversation."""
    raw = kinds.CommandResult(
        argv=("true",),
        returncode=0,
        stdout="x" * 20001,
        stderr="y" * 20000,
        duration_s=0.1,
        exec_failed=False,
    )
    wire = result_format.exec_result(raw).to_wire()
    assert wire.get("stdout_truncated") is False
    assert wire.get("stderr_truncated") is False


def test_launcher_early_capture_is_not_reported_complete() -> None:
    """An early-ended pipe capture cannot establish completeness for either stream."""
    raw = kinds.CommandResult(
        argv=("true",),
        returncode=0,
        stdout="partial",
        stderr="[agent6-jail] output capture ended early: an open pipe",
        duration_s=0.1,
        exec_failed=False,
    )
    wire = result_format.exec_result(raw).to_wire()
    assert wire.get("stdout_truncated") is None and wire.get("stderr_truncated") is None


def test_resume_uses_content_identity_and_keeps_final_id(tmp_path: pathlib.Path) -> None:
    """A different commit with identical content preserves the observed tree and verify id."""
    head = gate_tests._git_seed(tmp_path)
    harness = gate_tests._wf(verify=True, root=tmp_path)
    tree = tree_read.tree_sha(tmp_path, head)
    snap = gate_tests._snap(
        head_sha="different commit",
        last_verify_ok=True,
        verify_tree=tree,
        final_verify_id="verify-1",
    )
    state = gate_tests._resumed_state(harness, snap)
    assert state.verify.last_ok is True
    assert state.verify.final_verify_id == "verify-1"
    (tmp_path / "changed").write_text("different")
    changed = gate_tests._resumed_state(harness, snap)
    assert changed.verify.last_ok is None


def test_snapshot_and_end_carry_evidence_id(tmp_path: pathlib.Path) -> None:
    """The final verification id survives the journal and resume snapshot."""
    gate_tests._git_seed(tmp_path)
    harness = gate_tests._wf(verify=True, root=tmp_path)
    harness.resume_state_path = tmp_path / "snapshot.json"
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.verify.final_verify_id = "verify-1"
    state.verify.verify_tree = harness.parts.chain.tree_sha()
    state.verify.note_pass()
    loop_resume.save_resume_snapshot(harness, state, [], next_turn=1)
    snap = loop_snapshot.load_session_snapshot(harness.resume_state_path)
    assert snap.final_verify_id == "verify-1"
    with mock.patch.object(loop.Harness, "emit") as emit:
        result = loop_finish.finish(
            harness, state, loop_snapshot.End("finish_session", "done", checkpoint=False), turn=1
        )
    end = next(
        c.args[0].model_dump(exclude_unset=True)
        for c in emit.call_args_list
        if c.args[0].TYPE == "session.stop"
    )
    assert end["final_verify_id"] == "verify-1"
    assert dataclasses.asdict(result)["final_verify_id"] == "verify-1"


@pytest.mark.parametrize("denied", [True, False])
def test_unsuccessful_retry_replaces_an_earlier_final_pass(
    tmp_path: pathlib.Path, denied: bool, build_dispatcher: Callable[..., dispatch.ToolDispatcher]
) -> None:
    """A raised attempt replaces the final id and cannot leave an earlier pass current."""
    repo = tmp_path / "repo"
    repo.mkdir()
    gate_tests._git_seed(repo)
    journal = tmp_path / "logs.jsonl"
    answers = ["yes", "no" if denied else "yes"]
    dispatcher = _dispatcher(build_dispatcher, repo, journal, "ask", answers=answers)
    harness = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(repo),
            config=config_model.Config.model_validate(
                {
                    "harness": {
                        "verify": {"command": ["true"]},
                    }
                }
            ),
            provider=mock.MagicMock(),
        ),
        dispatcher=dispatcher,
        logger=lambda _: None,
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    result = results.ExecResult(
        returncode=0, stdout="pass", stderr="", duration_s=1, exec_failed=False
    )
    with mock.patch.object(command_tools, "run_argv_in_jail", return_value=result):
        result = dispatcher.run_verify()
    harness.parts.gate.note_result(state, gate_tests._turn(), result)
    error = tool_errors.ToolDeniedError if denied else tool_errors.ToolError
    with (
        mock.patch.object(
            command_tools, "run_argv_in_jail", side_effect=tool_errors.ToolError("jail unavailable")
        ),
        pytest.raises(error),
    ):
        dispatcher.run_verify()
    harness.resume_state_path = tmp_path / "snapshot.json"
    loop_resume.save_resume_snapshot(harness, state, [], next_turn=1)
    snap = loop_snapshot.load_session_snapshot(harness.resume_state_path)
    end = loop_finish.finish(
        harness, state, loop_snapshot.End("finish_session", "done", checkpoint=False), turn=1
    )
    assert end.verification == "unverified"
    latest = _events(journal)[-1]
    assert end.final_verify_id == snap.final_verify_id == latest["verify_id"]


def denied_rows(tmp_path: pathlib.Path) -> list[dict[str, Any]]:
    """Record a denied verification through the real dispatcher."""
    journal = tmp_path / "logs.jsonl"
    with pytest.raises(tool_errors.ToolDeniedError):
        # A denied command never reaches the session, so a bare dispatcher serves.
        _dispatcher(dispatch.ToolDispatcher, tmp_path, journal, "deny").dispatch(
            "run_verify_command", {}
        )
    return _events(journal)


def test_denied_attempt_uses_cmd_and_keeps_reason_out_of_stderr(tmp_path: pathlib.Path) -> None:
    """A refusal has one command field and a reason, not fabricated command output."""
    rows = denied_rows(tmp_path)
    for row in rows:
        if row["type"] in ("verify.start", "verify.end"):
            assert row["command"] == ["true"] and "cmd" not in row
    end = next(row for row in rows if row["type"] == "verify.end")
    assert "run_commands" in end["reason"]
    assert end["stderr_tail"] == ""


def test_denied_attempt_is_finished_in_state_and_wire(tmp_path: pathlib.Path) -> None:
    """A null exit code on a denial denotes a finished attempt, not an in-flight gate."""
    from agent6.viewmodel import wire
    from agent6.viewmodel.session import state

    folded = state.fold_session(denied_rows(tmp_path))
    assert folded.last_verify is not None
    assert getattr(folded.last_verify, "outcome", None) == "denied"
    payload = wire.session_snapshot(tmp_path)
    assert payload["last_verify"]["outcome"] == "denied"
    assert "run_commands" in payload["last_verify"]["reason"]


def test_denied_attempt_transcript_names_outcome(tmp_path: pathlib.Path) -> None:
    """A denied tool's badge names denial rather than exit None."""
    from agent6.viewmodel import transcript

    items = transcript.fold_transcript(denied_rows(tmp_path))
    item = next(item for item in items if item.name == "run_verify_command")
    assert "denied" in item.detail and "None" not in item.detail


@pytest.mark.parametrize("mode", ["ask", "plan", "read_only"])
def test_non_run_end_omits_empty_tree(mode: Literal["ask", "plan", "read_only"]) -> None:
    """Only run-mode ends carry an observed tree field."""
    harness = gate_tests._wf(verify=False, mode=mode)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    with mock.patch.object(loop.Harness, "emit") as emit:
        loop_finish.finish(
            harness, state, loop_snapshot.End("finish_session", "done", checkpoint=False), turn=1
        )
    end = next(
        c.args[0].model_dump(exclude_unset=True)
        for c in emit.call_args_list
        if c.args[0].TYPE == "session.stop"
    )
    assert "tree" not in end


def test_dispatcher_evidence_is_a_required_field() -> None:
    """An incomplete dispatcher fake cannot silently drop verification evidence."""
    harness = gate_tests._wf(verify=False)
    harness.parts.gate.dispatcher = mock.MagicMock(spec=[])
    with pytest.raises(AttributeError, match="last_verification"):
        harness.parts.gate.sync_evidence(
            loop_state.LoopState(original_task="t", tool_calls=0).verify
        )
