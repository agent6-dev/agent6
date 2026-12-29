# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Unit tests for the Harness loop.

Provider retry, operator steering, the tool-error ladder, finish gates and the other drive-loop
mechanics, driven with scripted providers and dispatchers. Termination reasons are exercised
end-to-end in the integration suite.
"""

from __future__ import annotations

import dataclasses
import datetime
import functools
import json
import os
import pathlib
import shutil
import subprocess
import types
from collections.abc import Callable
from typing import Any, Literal, override
from unittest import mock

import pytest

from agent6 import child_records, directive, kinds, path_safety
from agent6.config import model as config_model
from agent6.harness import (
    advice,
    driver_parts,
    finish_gates,
    guards,
    loop,
    loop_advice,
    loop_conversation,
    loop_drive,
    loop_finish,
    loop_opening,
    loop_prepare,
    loop_resume,
    loop_snapshot,
    loop_state,
    loop_steer,
    loop_tools,
    metric_rules,
    operator_bridge,
    provider_call,
    quiet_turns,
    run_chain,
    tool_effects,
)
from agent6.harness.compaction import driver as compaction_driver
from agent6.harness.compaction import window as compaction_window
from agent6.harness.parallel import merge as parallel_merge
from agent6.harness.review import gate as review_gate
from agent6.harness.verify import verdict as verify_verdict
from agent6.providers import provider_types
from agent6.sandbox import tool_paths
from agent6.sessions import (
    event_log,
    ipc,
    ipc_questions,
    ipc_steer,
    journal,
    journal_model,
    process,
)
from agent6.tools import background, command_tools, mcp_search, operator_prompts
from agent6.tools import dispatch as tools_dispatch
from agent6.tools import policy as tools_policy
from agent6.tools import results as tools_results
from agent6.tools import schema as tools_schema
from agent6.viewmodel.session import status as session_status
from tests import child_env, harness_env
from tests.unit import test_instrumented_provider, test_verification_evidence, turn_context

# The `[git]` surface the loop reads, empty as a real Config carries it unset.
_GIT_STUB = types.SimpleNamespace(
    control="agent6",
    commit_per_turn=True,
    commit=types.SimpleNamespace(checkpoint_message="agent6", name="", email="", trailer=""),
)


def _noop(*_args: object, **_kwargs: object) -> None:
    """Accept any call and do nothing."""


class _StubDispatcher:
    """The dispatcher surface the loop reads besides `dispatch`.

    The loop rebuilds its tool list every turn, so a stub must answer more than `dispatch`; the
    defaults filter no tools and withhold nothing.
    """

    allowed_tools: None = None
    config = config_model.Config()

    def parallel_available(self) -> bool:
        """A stub offers the model no `parallel` tool."""
        return False

    def merge_child_available(self) -> bool:
        """A stub has no stopped child to merge."""
        return False

    def answer_child_available(self) -> bool:
        """A stub's model answers no child."""
        return False

    def background_children_available(self) -> bool:
        return False

    session_id = ""  # the tool set reads the run's id; a bare double has none

    operator_wait_s: float = 0.0  # the time waited on the operator, which the guards subtract

    dag_available = True
    last_verification: None = None
    verify_withheld = False
    output_copier: None = None  # a stub runs no command, so it copies none

    def executable_available(self, executable: str) -> bool:
        search = tool_paths.jail_search_path()
        return "/" in executable or shutil.which(executable, path=search) is not None

    def available_tool_names(self, policy: str | None = None) -> tuple[str, ...]:
        return ()

    def mcp_descriptors(self, mode: kinds.SessionMode | None = None) -> mcp_search.Catalog:
        """No MCP servers, so nothing to add to the per-turn tool list."""
        return {}

    def metric_configured(self) -> bool:
        return True

    def skills_available(self) -> bool:
        return False

    def command_policy(self) -> str:
        return "ask"

    def tool_is_withheld(self, name: str, policy: str | None = None) -> bool:
        """The "ask" policy withholds nothing: the operator is asked at call time."""
        return False

    def running_commands(self) -> int:
        return 0

    def take_command_ends(self) -> tuple[()]:
        return ()

    def stop_requested_commands(self) -> tuple[background.ShellView, ...]:
        return ()

    def settle_background(self) -> None:
        """The turn boundary observes background commands; these tests start none."""

    workspace: path_safety.Workspace | None = None  # `_wf` roots it where the run starts

    def tool_context(self) -> Any:
        """Return the file tools' boundary, which nested AGENTS.md reads go through."""
        return types.SimpleNamespace(workspace=self.workspace)


def _silent(_msg: str) -> None:
    return None


def _knobs(cfg: Any, **knobs: Any) -> Any:
    """The mocked config with `[harness]` guard knobs set."""
    for key, value in knobs.items():
        setattr(cfg.harness, key, value)
    return cfg


class _NoRepoChain(run_chain.RunChain):
    """A chain with no repository: its commits are patched out and no tree holds a delta."""

    @override
    def name_status(self) -> tuple[tuple[str, str], ...]:
        return ()

    @override
    def head_sha(self) -> str:
        return "b" * 40  # the commit a dispatch starts its children from

    @override
    def is_dirty(self) -> bool:
        return False


def _wf(
    root: pathlib.Path | None = None,
    *,
    ref: str | None = "refs/agent6/test",
    fallback_parent: str | None = None,
    branch: str | None = None,
    per_turn: bool = True,
    base_sha: str = "",
    **kw: Any,
) -> loop.Harness:
    """Construct a Harness with mocks for everything not under test; caller kwargs win."""
    if root is not None and fallback_parent is None:
        # Mirror run.py's wiring: the chain's first parent is HEAD at start.
        fallback_parent = (
            subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            or None
        )
    # A live chain by default, so the auto-commit paths run; tests patch
    # `agent6_git_ops.chain_commit`.
    defaults: dict[str, Any] = {
        "chain": (
            run_chain.RunChain if root is not None and (root / ".git").exists() else _NoRepoChain
        )(
            root or pathlib.Path("/tmp"),
            ref=ref,
            branch=branch,
            fallback_parent=fallback_parent,
            per_turn=per_turn,
            base_sha=base_sha,
        ),
        "config": mock.MagicMock(
            git=_GIT_STUB,
            budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
            models=turn_context.role_models(task_stuck_notice_after_turns=20),
            providers={},
            harness=mock.MagicMock(
                standing_patience=-1,
                **turn_context.GUARD_DEFAULTS,
                verify=mock.MagicMock(command=(), at_start=True, retries=2),
                prompt=mock.MagicMock(system_prompt_file=""),
                parallel=config_model.Config().harness.parallel,
            ),
        ),
        "provider": mock.MagicMock(),
        "dispatcher": mock.MagicMock(
            last_verification=None,
            execution_id="execution",
            verify_withheld=False,
            output_copier=None,
        ),
        "logger": _silent,
        "call": provider_call.CallSettings(retry_delay_s=0.01),  # keep tests fast
    }
    defaults.update(kw)
    stub = defaults["dispatcher"]
    if isinstance(stub, mock.Mock) and isinstance(stub.running_commands.return_value, mock.Mock):
        stub.running_commands.return_value = 0  # A truthy mock would send a queue notice.
        stub.stop_requested_commands.return_value = ()
    if isinstance(stub, _StubDispatcher) and stub.workspace is None:
        start = (root or pathlib.Path("/tmp")).resolve()  # the chain's folder, as above
        stub.workspace = tools_policy.workspace_for(config_model.Config(), start)
    if not isinstance(getattr(defaults["dispatcher"], "execution_id", None), str):
        defaults["dispatcher"].execution_id = "test-execution"
    metric = defaults.pop("metric", None)
    wf = harness_env.build(**defaults)
    wf.dispatcher.metric = metric if wf.mode == "run" else None
    return wf


def _state(**kw: Any) -> Any:
    """Minimal LoopState for save_resume_snapshot call sites."""
    defaults: dict[str, Any] = {"original_task": "t", "tool_calls": 0}
    defaults.update(kw)
    return loop_state.LoopState(**defaults)


_T0 = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)


def _tn(node_id: str, **fields: Any) -> Any:
    """A TaskNode fixture from a partial dict of node fields.

    model_construct keeps short readable ids ("a", "b"), whose sort order first_ready_subtask relies
    on.
    """
    from agent6.graph import models

    base: dict[str, Any] = {
        "id": node_id,
        "parent_id": None,
        "title": "t",
        "rationale": "",
        "acceptance": "",
        "relevant_paths": (),
        "depends_on": (),
        "children": (),
        "status": "pending",
        "created_at": _T0,
        "updated_at": _T0,
        "created_by": "planner",
        "commit_sha": "",
        "notes": "",
    }
    base.update(fields)
    return models.TaskNode.model_construct(**base)


def _typed(nodes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Convert the tests' dict-of-dicts node literals into the curator's typed nodes."""
    return {nid: _tn(nid, **d) for nid, d in nodes.items()}


def test_ask_silent_finish_ends_as_answered_not_silent_finish() -> None:
    # In ask mode a prose answer ends as "answered", not "silent_finish".
    wf = _wf(mode="ask")
    result = quiet_turns.handle_silent_finish(
        wf,
        "The answer is 42.",
        loop_conversation.Conversation(),
        _state(),
        _turn(number=2),
        _ctx(wf, _state()),
    )
    assert result is not None
    assert result.reason == "answered"
    assert result.completed is True
    assert result.summary == "The answer is 42."  # ask keeps the whole answer


def test_run_silent_finish_stays_silent_finish() -> None:
    # In run mode (edited + verified) a no-tool prose turn is still an implicit silent_finish.
    wf = _wf(mode="run")
    result = quiet_turns.handle_silent_finish(
        wf,
        "Done.",
        loop_conversation.Conversation(),
        _state(ever_edited=True, verify=verify_verdict.VerifyVerdict(ever_passed=True)),
        _turn(number=5),
        _ctx(wf, _state()),
    )
    assert result is not None
    assert result.reason == "silent_finish"


def test_a_long_silent_finish_marks_where_its_summary_was_cut() -> None:
    """A run's closing prose past 1000 characters is cut at a word and the cut is marked."""
    wf = _wf(mode="run")
    result = quiet_turns.handle_silent_finish(
        wf,
        "word " * 300,
        loop_conversation.Conversation(),
        _state(ever_edited=True, verify=verify_verdict.VerifyVerdict(ever_passed=True)),
        _turn(number=5),
        _ctx(wf, _state()),
    )
    assert result is not None
    assert result.summary == "word " * 199 + "word…"


class _EventCapture:
    def __init__(self, path: pathlib.Path = pathlib.Path("logs.jsonl")) -> None:
        self.events: list[dict[str, Any]] = []
        self.path = path

    def emit(self, event: journal.Event) -> None:
        self.events.append(
            {"type": event.TYPE, **event.model_dump(mode="json", exclude_unset=True)}
        )


def _cfg_with_verify() -> Any:
    return mock.MagicMock(
        models=turn_context.role_models(),
        harness=mock.MagicMock(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=mock.MagicMock(command=("true",), at_start=True, retries=2),
            prompt=mock.MagicMock(system_prompt_file=""),
        ),
    )


def test_run_silent_finish_over_red_verify_is_not_passed() -> None:
    """A silent finish preserves the final verification word."""
    ev = _EventCapture()
    wf = _wf(mode="run", config=_cfg_with_verify(), events=ev)
    result = quiet_turns.handle_silent_finish(
        wf,
        "I tried, but the tests still fail.",
        loop_conversation.Conversation(),
        _state(
            ever_edited=True, verify=verify_verdict.VerifyVerdict(ever_passed=True, last_ok=False)
        ),
        _turn(number=5),
        _ctx(wf, _state()),
    )
    assert result is not None and result.reason == "silent_finish"
    ends = [e for e in ev.events if e["type"] == "session.stop"]
    assert ends and ends[-1]["verification"] == "failed"


def test_run_silent_finish_over_green_verify_stays_passed() -> None:
    """The mirror: a clean green tree still ends passed (no false negative)."""
    ev = _EventCapture()
    wf = _wf(mode="run", config=_cfg_with_verify(), events=ev)
    quiet_turns.handle_silent_finish(
        wf,
        "Done, all green.",
        loop_conversation.Conversation(),
        _state(
            ever_edited=True,
            verify=verify_verdict.VerifyVerdict(ever_passed=True, last_ok=True, edited_since=False),
        ),
        _turn(number=5),
        _ctx(wf, _state()),
    )
    ends = [e for e in ev.events if e["type"] == "session.stop"]
    assert ends and ends[-1]["verification"] == "passed"


def test_run_silent_finish_gateless_is_ungated_not_passed() -> None:
    """A gateless run's silent finish ends with verification=None and reads "finished"."""
    ev = _EventCapture()
    wf = _wf(mode="run", events=ev)  # _wf's default config has no verify_command
    result = quiet_turns.handle_silent_finish(
        wf,
        "READY",
        loop_conversation.Conversation(),
        _state(ever_edited=True),
        _turn(number=5),
        _ctx(wf, _state()),
    )
    assert result is not None and result.reason == "silent_finish"
    ends = [e for e in ev.events if e["type"] == "session.stop"]
    assert ends and ends[-1]["verification"] == "not_applicable"
    assert session_status.status_word(
        finished=True, verification=None, stop_reason="silent_finish"
    ) == (
        "finished",
        "no finish call",
    )


def _turn(**kw: Any) -> Any:
    """A bare TurnState for direct turn-phase method tests."""
    defaults: dict[str, Any] = {
        "number": 1,
        "resp": _resp(""),
        "assistant": loop_conversation.AssistantMessage((), ()),
    }
    defaults.update(kw)
    return loop_state.TurnState(**defaults)


def _ctx(wf: loop.Harness, state: Any, turn: int = 1) -> Any:
    return loop_advice.turn_context(wf, state, turn=turn, execution_start=1)


def _plateau_stop() -> advice.Stop:
    """The metric plateau's stop as the advisor decides it: a grounded end."""
    end = loop_snapshot.End(
        "metric_plateau", "score plateaued at 10", completed=True, verdict="grounded"
    )
    return advice.Stop(lambda: end, soft="metric_plateau", declared="metric_plateau")


def _plan(
    path: pathlib.Path, markdown: str, *, summary: str = "s", task: str = "t", stop: bool = False
) -> list[dict[str, Any]]:
    provider = mock.MagicMock()
    provider.call.return_value = _tool_resp(
        "finish_planning", {"summary": summary, "plan_markdown": markdown}
    )
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.return_value = tools_results.FinishPlanningResult(
        summary_text=summary, plan_bytes=len(markdown.encode())
    )
    events = _EventCapture(path.parent / "logs.jsonl")
    request = ipc.StopRequest(execution="execution", now=True) if stop else None
    wf = _wf(
        root=path.parent,
        mode="plan",
        plan_output_path=path,
        provider=provider,
        dispatcher=dispatcher,
        events=events,
        bridge=operator_bridge.OperatorBridge(
            stop=lambda: request if dispatcher.dispatch.called else None
        ),
    )
    result = wf.run(task)
    dispatcher.dispatch.assert_called_once()
    assert result.reason == ("steer_abort" if stop else "finish_planning")
    assert result.completed is not stop
    return [e for e in events.events if e["type"] in {"plan.written", "plan.write_failed"}]


@pytest.mark.parametrize("existing", [False, True])
def test_stop_after_finish_planning_dispatch_leaves_the_plan_alone(
    tmp_path: pathlib.Path, existing: bool
) -> None:
    """A stop before acceptance neither publishes a plan nor replaces the operator's edits."""
    path = tmp_path / "plan.md"
    if existing:
        path.write_text("operator edit", encoding="utf-8")
    writes = _plan(path, "# Plan\nnew plan", stop=True)
    if existing:
        assert path.read_text(encoding="utf-8") == "operator edit"
    else:
        assert not path.exists()
    assert writes == []


def test_finish_planning_salvages_a_title_only_plan(tmp_path: pathlib.Path) -> None:
    # Weak models put the plan in `summary`; the fold must produce a plan.md with real content.
    plan_path = tmp_path / "plan.md"
    _plan(
        plan_path,
        "# Plan: Add --count flag",
        summary="1. Add the --count flag. 2. Update the parser help. 3. Add a test.",
    )
    text = plan_path.read_text(encoding="utf-8")
    assert "# Plan: Add --count flag" in text  # the title is kept
    assert "Add the --count flag" in text  # the summary was folded in as the body


def test_the_plans_original_task_is_the_operators_text(tmp_path: pathlib.Path) -> None:
    """The model quoted its whole first message, harness lines included, under Original task.

    `run --from` then fed `finish_planning ends the pass` to the worker beside the run's own
    end instruction. The section holds the operator's task, whatever the model wrote there.
    """
    plan_path = tmp_path / "plan.md"
    quoted = (
        "# Plan: X\n\n## Original task\n> TASK:\n> Add a --count flag.\n>\n"
        "> The task is above; `finish_planning` ends the pass with the plan markdown.\n\n"
        "## Tasks\n1. real step\n"
    )
    _plan(plan_path, quoted, task="Add a --count flag.\nKeep the help short.")
    text = plan_path.read_text(encoding="utf-8")
    section = "## Original task\nAdd a --count flag.\nKeep the help short.\n\n## Tasks\n1. real"
    assert section in text
    assert "finish_planning" not in text and "TASK:" not in text
    # A plan without the section is written as it came.
    _plan(plan_path, "# Plan: Y\n\n1. a")
    assert plan_path.read_text(encoding="utf-8") == "# Plan: Y\n\n1. a"


def test_finish_planning_keeps_a_real_plan_markdown(tmp_path: pathlib.Path) -> None:
    """An accepted plan is published once, without the summary."""
    plan_path = tmp_path / "plan.md"
    markdown = "# Plan: X\n\n1. real step\n2. café"
    writes = _plan(plan_path, markdown, summary="short blurb")
    assert plan_path.read_text(encoding="utf-8") == markdown
    assert writes == [
        {"type": "plan.written", "path": str(plan_path), "bytes": len(markdown.encode())}
    ]


def _resp(text: str = "ok") -> provider_types.ProviderResponse:
    return provider_types.ProviderResponse(
        text=text,
        tool_uses=(),
        stop_reason="end_turn",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )


def _tool_resp(
    name: str,
    tool_input: dict[str, Any] | None = None,
    *,
    tool_id: str = "tool-1",
) -> provider_types.ProviderResponse:
    payload = tool_input or {}
    block = {"type": "tool_use", "id": tool_id, "name": name, "input": payload}
    return provider_types.ProviderResponse(
        text="",
        tool_uses=({"id": tool_id, "name": name, "input": payload},),
        stop_reason="tool_use",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [block]},
    )


def _turn_input(messages: list[dict[str, Any]]) -> str:
    """Render what a call's messages add after the model's last reply: results, then notices."""
    replies = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    return str(messages[replies[-1] + 1 :] if replies else messages)


# --- ProviderCaller -------------------------------------------------------


def _never() -> bool:
    return False


def _no_log(_msg: str) -> None:
    pass


def _no_emit(_event: str, **_fields: Any) -> None:
    pass


def _caller(
    provider: Any, *, retry_count: int = 0, retry_delay_s: float = 0.01
) -> provider_call.ProviderCaller:
    return provider_call.ProviderCaller(
        provider=provider,
        retry_count=retry_count,
        retry_delay_s=retry_delay_s,
        retry_max_delay_s=0.01,
        temperature=0.0,
        should_abort=_never,
        should_interrupt=_never,
        log=_no_log,
        emit=_no_emit,
    )


def _call(caller: provider_call.ProviderCaller) -> provider_types.ProviderResponse:
    return caller.call(system="s", messages=[], tools=[], max_tokens=16384)


@pytest.fixture
def one_sleep_per_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make each retry wait one sleep, so a test reads the schedule off the sleeps."""
    monkeypatch.setattr(provider_call, "RETRY_WAIT_TICK_S", float("inf"))


_CUT = "HTTP error streaming: peer closed connection"
_TWICE = (
    "two attempts failed without an HTTP status after 900 s and 905 s;"
    f" a failure that repeats at the same length is not retried: {_CUT}"
)


def _cut_provider(
    monkeypatch: pytest.MonkeyPatch,
    errors: list[tuple[float, int | provider_types.ProviderError | None]],
) -> mock.MagicMock:
    clock = mock.Mock()
    clock.monotonic.return_value = 0.0
    monkeypatch.setattr(provider_call, "time", clock)
    attempts = iter(errors)

    def send(**_kwargs: Any) -> provider_types.ProviderResponse:
        failure = next(attempts, None)
        if failure is None:
            return _resp("ok")
        seconds, error = failure
        clock.monotonic.return_value += seconds
        if isinstance(error, provider_types.ProviderError):
            raise error
        raise provider_types.ProviderError("busy" if error else _CUT, status_code=error)

    provider = mock.MagicMock()
    provider.call.side_effect = send
    return provider


@pytest.mark.parametrize("between", [[], [(900, 503)], [(1200, None)]])
def test_repeated_cut_ends_one_call(
    monkeypatch: pytest.MonkeyPatch, between: list[tuple[float, int | None]]
) -> None:
    """A different failure between two matching cuts must not hide the repeat."""
    provider = _cut_provider(monkeypatch, [(900, None), *between, (905, None)])
    caller = _caller(provider, retry_count=5)
    with pytest.raises(provider_types.ProviderError) as caught:
        _call(caller)
    assert str(caught.value) == _TWICE
    assert caught.value.attempts == provider.call.call_count == 2 + len(between)
    assert _call(caller).text == "ok"


@pytest.mark.parametrize(
    ("first", "second", "status"),
    [(900, 1200, None), (1, 1, None), (900, 900, 503), (60, 90.1, None), (59.9, 61, None)],
)
def test_different_or_short_cuts_and_http_errors_retry_with_elapsed_time(
    monkeypatch: pytest.MonkeyPatch, first: float, second: float, status: int | None
) -> None:
    """A retry must name the failed attempt's duration, excluding prior attempts."""
    provider = _cut_provider(monkeypatch, [(first, status), (second, status)])
    logs: list[str] = []
    events: list[journal_model.ProviderRetry] = []
    caller = dataclasses.replace(
        _caller(provider, retry_count=4), log=logs.append, emit=events.append
    )
    assert _call(caller).text == "ok" and provider.call.call_count == 3
    expected = [f"after {s:.0f} s: {'busy' if status else _CUT}" for s in (first, second)]
    assert [event.error for event in events] == expected
    for attempt, (line, error) in enumerate(zip(logs, expected, strict=True), 1):
        assert line.startswith(f"LOOP: provider error attempt {attempt}/5 {error}")


@pytest.mark.parametrize("retries", [1, 4])
def test_repeated_cut_closes_the_journal_once(
    monkeypatch: pytest.MonkeyPatch, retries: int
) -> None:
    """An early end needs a result; the final allowed attempt already records one."""
    provider = _cut_provider(monkeypatch, [(60, None), (90, None)])
    worker = test_instrumented_provider._wrap(provider)
    with pytest.raises(provider_types.ProviderError, match="after 60 s and 90 s"):
        _call(_caller(worker, retry_count=retries))
    (result,) = test_instrumented_provider._emitted(worker.events, "model.result")
    assert not result["ok"] and _CUT in result["error"]
    assert len(test_instrumented_provider._emitted(worker.events, "model.attempt")) == 2


def test_idle_kills_never_end_a_call_as_a_repeated_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    """Matching idle kills still retry under their own reason while attempts remain."""
    durations = (49, 600, 671, 631, 605)
    provider = _cut_provider(
        monkeypatch, [(s, provider_types.ProviderIdleError("stream idle")) for s in durations]
    )
    events: list[journal_model.ProviderRetry] = []
    caller = dataclasses.replace(_caller(provider, retry_count=5), emit=events.append)
    assert _call(caller).text == "ok"
    assert provider.call.call_count == 6
    assert [event.error for event in events] == [f"after {s} s: stream idle" for s in durations]


def _run_with_cuts(tmp_path: pathlib.Path, provider: mock.MagicMock) -> loop_snapshot.SessionResult:
    wf = _wf(root=tmp_path, provider=provider, config=_loop_config(), max_turns=1)
    return loop_drive.drive_loop(
        wf,
        system="system",
        conversation=loop_conversation.Conversation.from_wire(_TASK_WIRE),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )


def test_repeated_cut_ends_the_run(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The end summary must explain why a transient worker error stopped the run."""
    provider = _cut_provider(monkeypatch, [(900, None), (905, None)])
    result = _run_with_cuts(tmp_path, provider)
    assert result.reason == "provider_error"
    assert result.summary == f"provider error after 2 attempts at turn 1: {_TWICE}"


def test_two_statusless_failures_at_the_same_length_end_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repeated failure without a status must name both durations without guessing a cause."""
    provider = _cut_provider(
        monkeypatch, [(s, provider_types.ProviderError("malformed frame")) for s in (600, 605)]
    )
    result = _run_with_cuts(tmp_path, provider)
    assert result.reason == "provider_error"
    assert result.summary == (
        "provider error after 2 attempts at turn 1: "
        "two attempts failed without an HTTP status after 600 s and 605 s; "
        "a failure that repeats at the same length is not retried: malformed frame"
    )


def test_caller_first_try_returns() -> None:
    """No ProviderError: one call, returned as is."""
    provider = mock.MagicMock()
    provider.call.return_value = _resp("first")
    assert _call(_caller(provider)).text == "first"
    assert provider.call.call_count == 1


def test_caller_succeeds_on_retry() -> None:
    """ProviderError on the first call, success on the retry: the retry is returned."""
    provider = mock.MagicMock()
    provider.call.side_effect = [provider_types.ProviderError("transient 529"), _resp("retried")]
    assert _call(_caller(provider, retry_count=1)).text == "retried"
    assert provider.call.call_count == 2


def test_caller_reraises_after_retries_exhausted() -> None:
    """Two ProviderErrors with retry_count=1: the last error bubbles."""
    provider = mock.MagicMock()
    provider.call.side_effect = [
        provider_types.ProviderError("flake 1"),
        provider_types.ProviderError("flake 2"),
    ]
    with pytest.raises(provider_types.ProviderError, match="flake 2"):
        _call(_caller(provider, retry_count=1))
    assert provider.call.call_count == 2


def test_caller_never_retries_an_abort() -> None:
    """ProviderAborted (operator stop) bubbles immediately, never retried."""
    from agent6.providers import provider_types

    provider = mock.MagicMock()
    provider.call.side_effect = [provider_types.ProviderAborted("stopped"), _resp("late")]
    with pytest.raises(provider_types.ProviderAborted):
        _call(_caller(provider, retry_count=3))
    assert provider.call.call_count == 1
    assert provider.call.call_args.kwargs["should_abort"] is _never


def test_caller_never_retries_a_steer_interrupt() -> None:
    """ProviderInterrupted (a steer mid-stream) bubbles immediately; a retry would re-hit it."""
    from agent6.providers import provider_types

    provider = mock.MagicMock()
    provider.call.side_effect = [provider_types.ProviderInterrupted("steer"), _resp("late")]
    with pytest.raises(provider_types.ProviderInterrupted):
        _call(_caller(provider, retry_count=3))
    assert provider.call.call_count == 1
    assert provider.call.call_args.kwargs["should_interrupt"] is _never


@pytest.mark.usefixtures("one_sleep_per_wait")
def test_caller_honors_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 429 carrying retry_after_s waits at least that long, not the shorter computed backoff."""
    slept: list[float] = []
    monkeypatch.setattr("agent6.harness.provider_call.time.sleep", slept.append)
    provider = mock.MagicMock()
    provider.call.side_effect = [
        provider_types.ProviderError("429 rate limited", status_code=429, retry_after_s=50.0),
        _resp("ok"),
    ]
    assert _call(_caller(provider, retry_count=1)).text == "ok"
    assert slept and slept[0] >= 50.0


@pytest.mark.usefixtures("one_sleep_per_wait")
def test_caller_clamps_retry_after_to_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hostile or buggy Retry-After cannot hang the run: clamped to the ceiling."""
    slept: list[float] = []
    monkeypatch.setattr("agent6.harness.provider_call.time.sleep", slept.append)
    provider = mock.MagicMock()
    provider.call.side_effect = [
        provider_types.ProviderError("429", status_code=429, retry_after_s=9999.0),
        _resp("ok"),
    ]
    _call(_caller(provider, retry_count=1))
    assert slept and slept[0] <= 120.0


@pytest.mark.parametrize(
    "raised", [provider_types.ProviderAborted, provider_types.ProviderInterrupted]
)
def test_caller_ends_a_retry_wait_on_a_stop_or_a_steer(
    monkeypatch: pytest.MonkeyPatch, raised: type[provider_types.ProviderError]
) -> None:
    """A stop or a steer ends a retry wait at its next poll, with no further attempt."""
    slept: list[float] = []
    monkeypatch.setattr("agent6.harness.provider_call.time.sleep", slept.append)
    provider = mock.MagicMock()
    provider.call.side_effect = [
        provider_types.ProviderError("429 rate limited", status_code=429, retry_after_s=120.0),
        _resp("late"),
    ]
    # The signal arrives once the wait has begun.
    caller = dataclasses.replace(
        _caller(provider, retry_count=1),
        should_abort=lambda: raised is provider_types.ProviderAborted and bool(slept),
        should_interrupt=lambda: raised is provider_types.ProviderInterrupted and bool(slept),
    )
    with pytest.raises(raised):
        _call(caller)
    assert slept == [provider_call.RETRY_WAIT_TICK_S]
    assert provider.call.call_count == 1


def _empty_tool_call_resp() -> provider_types.ProviderResponse:
    """A self-contradictory response: stop_reason=tool_calls with no tool_use and no text."""
    return provider_types.ProviderResponse(
        text="",
        tool_uses=(),
        stop_reason="tool_calls",
        input_tokens=1,
        output_tokens=20,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )


def test_caller_retries_empty_tool_call_response() -> None:
    """An empty finish=tool_calls response is retried and the recovered response returned."""
    provider = mock.MagicMock()
    provider.call.side_effect = [_empty_tool_call_resp(), _tool_resp("read_file", {"path": "x"})]
    out = _call(_caller(provider, retry_count=4, retry_delay_s=0.001))
    assert out.tool_uses
    assert provider.call.call_count == 2


def test_caller_returns_last_empty_after_exhausting() -> None:
    """When every attempt is empty the last empty response is returned; went_quiet takes over."""
    provider = mock.MagicMock()
    provider.call.return_value = _empty_tool_call_resp()
    out = _call(_caller(provider, retry_count=2, retry_delay_s=0.001))
    assert out.stop_reason == "tool_calls" and not out.tool_uses
    assert provider.call.call_count == 3


def test_reasoning_starvation_counts_only_a_cap_cut_turn() -> None:
    """The count is the thinking a cap-cut, billed turn spent; any other turn has none."""
    starved = provider_types.ProviderResponse(
        text="",
        tool_uses=(),
        stop_reason="length",
        input_tokens=1,
        output_tokens=100,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [{"type": "thinking", "thinking": "x" * 40}]},
    )
    assert provider_call.reasoning_starvation(starved) == 40
    others: list[dict[str, Any]] = [
        {"stop_reason": "end_turn"},
        {"output_tokens": 0},
        {"raw": {"content": list[Any]()}},
        {"text": "So"},
        {"cut_call": True},
    ]
    for other in others:
        assert provider_call.reasoning_starvation(dataclasses.replace(starved, **other)) is None


def test_is_empty_tool_call_response_discriminates() -> None:
    assert provider_call.is_empty_tool_call_response(_empty_tool_call_resp())
    assert not provider_call.is_empty_tool_call_response(_resp("hi"))  # has text -> a silent finish
    assert not provider_call.is_empty_tool_call_response(_tool_resp("read_file"))  # has a tool_use
    # length-truncated reasoning starvation is handled separately, not retried here.
    starved = provider_types.ProviderResponse(
        text="",
        tool_uses=(),
        stop_reason="length",
        input_tokens=1,
        output_tokens=20,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )
    assert not provider_call.is_empty_tool_call_response(starved)


def test_call_with_retry_default_rides_out_multiple_flaps() -> None:
    """The default retry budget survives more than one consecutive transient disconnect."""
    provider = mock.MagicMock()
    disconnect = provider_types.ProviderError("Server disconnected without sending a response")
    provider.call.side_effect = [disconnect, disconnect, disconnect, _resp("recovered")]
    wf = _wf(provider=provider)  # uses the default retry_count
    out = wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert out.text == "recovered"
    assert provider.call.call_count == 4


def test_call_with_retry_zero_retries_no_retry() -> None:
    """retry_count=0 -> single attempt, no retry on error."""
    provider = mock.MagicMock()
    provider.call.side_effect = [provider_types.ProviderError("nope")]
    wf = _wf(provider=provider, call=provider_call.CallSettings(retry_count=0, retry_delay_s=0.01))
    with pytest.raises(provider_types.ProviderError, match="nope"):
        wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert provider.call.call_count == 1


def test_call_with_retry_does_not_swallow_non_provider_errors() -> None:
    """RuntimeError (etc.) must propagate without retry."""
    provider = mock.MagicMock()
    provider.call.side_effect = [RuntimeError("not a provider error")]
    wf = _wf(provider=provider, call=provider_call.CallSettings(retry_count=3, retry_delay_s=0.01))
    with pytest.raises(RuntimeError, match="not a provider error"):
        wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert provider.call.call_count == 1


def test_call_with_retry_skips_retry_on_permanent_status() -> None:
    """A permanent client error (402) re-raises on the first failure without consuming a retry."""
    provider = mock.MagicMock()
    provider.call.side_effect = [
        provider_types.ProviderError("OpenAI API error 402: Insufficient credits", status_code=402),
        _resp("should-never-be-reached"),
    ]
    wf = _wf(provider=provider, call=provider_call.CallSettings(retry_count=3, retry_delay_s=0.01))
    with pytest.raises(provider_types.ProviderError, match="402"):
        wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert provider.call.call_count == 1


def test_call_with_retry_never_retries_a_fatal_error() -> None:
    """A fatal ProviderError re-raises at once; without the flag a status-less error retries."""
    provider = mock.MagicMock()
    provider.call.side_effect = [
        provider_types.ProviderError("claude not signed in", fatal=True),
        _resp("should-never-be-reached"),
    ]
    wf = _wf(provider=provider, call=provider_call.CallSettings(retry_count=3, retry_delay_s=0.01))
    with pytest.raises(provider_types.ProviderError, match="not signed in"):
        wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert provider.call.call_count == 1


@pytest.mark.parametrize(
    "status",
    [307, 400, 401, 402, 403, 404, 405, 413, 415, 422, 426, 431, 451],
)
def test_call_with_retry_skips_retry_on_all_permanent_statuses(status: int) -> None:
    """Every status in _NON_RETRYABLE_HTTP_STATUSES re-raises on the first failure."""
    provider = mock.MagicMock()
    provider.call.side_effect = [
        provider_types.ProviderError(f"provider error {status}", status_code=status),
        _resp("should-never-be-reached"),
    ]
    wf = _wf(provider=provider, call=provider_call.CallSettings(retry_count=3, retry_delay_s=0.01))
    with pytest.raises(provider_types.ProviderError, match=str(status)):
        wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert provider.call.call_count == 1


@pytest.mark.parametrize("status", [408, 409, 425, 429])
def test_call_with_retry_keeps_anthropic_transient_client_statuses(status: int) -> None:
    """A timeout, a conflict, too-early and a rate limit are the 4xx a blind retry can outlive."""
    provider = mock.MagicMock()
    provider.call.side_effect = [
        provider_types.ProviderError(f"provider error {status}", status_code=status),
        _resp("recovered"),
    ]
    wf = _wf(provider=provider, call=provider_call.CallSettings(retry_count=1, retry_delay_s=0.01))
    assert (
        wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384).text
        == "recovered"
    )
    assert provider.call.call_count == 2


def test_call_with_retry_still_retries_transient_5xx() -> None:
    """A 503 carries a status but is not in the permanent set, so the retry path applies."""
    provider = mock.MagicMock()
    provider.call.side_effect = [
        provider_types.ProviderError("OpenAI API error 503: upstream", status_code=503),
        _resp("recovered"),
    ]
    wf = _wf(provider=provider, call=provider_call.CallSettings(retry_count=1, retry_delay_s=0.01))
    out = wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert out.text == "recovered"
    assert provider.call.call_count == 2


# --- exponential backoff with jitter -------------------------------------


@pytest.mark.usefixtures("one_sleep_per_wait")
def test_call_with_retry_exponential_backoff() -> None:
    """Attempt N sleeps retry_delay_s * 2 ** (attempt - 1), scaled by the jitter factor."""
    provider = mock.MagicMock()
    provider.call.side_effect = [
        provider_types.ProviderError("flake 1"),
        provider_types.ProviderError("flake 2"),
        provider_types.ProviderError("flake 3"),
        _resp("success"),
    ]
    wf = _wf(
        provider=provider,
        call=provider_call.CallSettings(retry_count=3, retry_delay_s=2.0, retry_max_delay_s=30.0),
    )
    sleep_calls: list[float] = []
    with (
        mock.patch("time.sleep", side_effect=sleep_calls.append),
        mock.patch("random.uniform", return_value=0.75),
    ):
        out = wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert out.text == "success"
    assert provider.call.call_count == 4
    assert sleep_calls[0] == pytest.approx(1.5)  # 2.0 * 2**0 * 0.75
    assert sleep_calls[1] == pytest.approx(3.0)  # 2.0 * 2**1 * 0.75
    assert sleep_calls[2] == pytest.approx(6.0)  # 2.0 * 2**2 * 0.75


@pytest.mark.usefixtures("one_sleep_per_wait")
def test_call_with_retry_backoff_capped_at_max_delay() -> None:
    """Exponential backoff is capped at retry_max_delay_s."""
    provider = mock.MagicMock()
    provider.call.side_effect = [
        provider_types.ProviderError("flake 1"),
        provider_types.ProviderError("flake 2"),
        provider_types.ProviderError("flake 3"),
        provider_types.ProviderError("flake 4"),
        _resp("success"),
    ]
    wf = _wf(
        provider=provider,
        call=provider_call.CallSettings(retry_count=4, retry_delay_s=2.0, retry_max_delay_s=5.0),
    )
    sleep_calls: list[float] = []
    with (
        mock.patch("time.sleep", side_effect=sleep_calls.append),
        mock.patch("random.uniform", return_value=1.0),
    ):
        out = wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert out.text == "success"
    assert provider.call.call_count == 5
    assert sleep_calls[0] == pytest.approx(2.0)  # min(2.0 * 2**0, 5.0)
    assert sleep_calls[1] == pytest.approx(4.0)  # min(2.0 * 2**1, 5.0)
    assert sleep_calls[2] == pytest.approx(5.0)  # min(2.0 * 2**2, 5.0) capped
    assert sleep_calls[3] == pytest.approx(5.0)  # min(2.0 * 2**3, 5.0) capped


@pytest.mark.usefixtures("one_sleep_per_wait")
@pytest.mark.parametrize("status", [429, 503])
def test_default_retry_waits_about_ten_minutes_on_a_transient_status(status: int) -> None:
    """The default schedule retries a 429 or a 503 for ten minutes on average: 31 attempts."""
    provider = mock.MagicMock()
    provider.call.side_effect = provider_types.ProviderError(
        f"API error {status}", status_code=status
    )
    wf = _wf(provider=provider, call=provider_call.CallSettings())
    sleep_calls: list[float] = []
    with (
        mock.patch("time.sleep", side_effect=sleep_calls.append),
        mock.patch("random.uniform", return_value=0.75),
        pytest.raises(provider_types.ProviderError, match=str(status)) as raised,
    ):
        wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert raised.value.attempts == provider.call.call_count == 31
    assert sleep_calls[:5] == [1.5, 3.0, 6.0, 12.0, 22.5]  # 2, 4, 8, 16, 30 at the mean jitter
    assert sum(sleep_calls) == pytest.approx(607.5)


def test_default_retry_re_asks_an_empty_tool_call_response_within_five_attempts() -> None:
    """An empty tool-call response is re-asked within five attempts, not the error retry's 31."""
    provider = mock.MagicMock()
    provider.call.return_value = _empty_tool_call_resp()
    out = _wf(provider=provider).parts.caller.call(
        system="s", messages=[], tools=[], max_tokens=16384
    )
    assert out.stop_reason == "tool_calls" and not out.tool_uses
    assert provider.call.call_count == 5


def test_call_with_retry_backoff_skips_sleep_on_permanent_status() -> None:
    """A permanent status re-raises at once with no sleep, whatever retry_count allows."""
    provider = mock.MagicMock()
    provider.call.side_effect = [
        provider_types.ProviderError("Insufficient credits", status_code=402),
    ]
    wf = _wf(provider=provider, call=provider_call.CallSettings(retry_count=3, retry_delay_s=10.0))
    sleep_calls: list[float] = []
    with (
        mock.patch("time.sleep", side_effect=sleep_calls.append),
        pytest.raises(provider_types.ProviderError, match="Insufficient credits"),
    ):
        wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert provider.call.call_count == 1
    assert sleep_calls == []


# --- temperature wiring (Amp 2) -----------------------------------


def test_call_with_retry_leaves_temperature_unset_by_default() -> None:
    provider = mock.MagicMock()
    provider.call.return_value = _resp("ok")
    wf = _wf(provider=provider)
    wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert provider.call.call_args.kwargs["temperature"] is None


def test_call_with_retry_honours_overridden_temperature() -> None:
    """Operators who set `[models.worker].temperature = 0.7` get it threaded through verbatim."""
    provider = mock.MagicMock()
    provider.call.return_value = _resp("ok")
    wf = _wf(
        provider=provider, call=provider_call.CallSettings(temperature=0.7, retry_delay_s=0.01)
    )
    wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert provider.call.call_args.kwargs["temperature"] == 0.7


def test_call_with_retry_passes_through_none_temperature() -> None:
    """An explicit `temperature = None` lets the provider pick."""
    provider = mock.MagicMock()
    provider.call.return_value = _resp("ok")
    wf = _wf(
        provider=provider, call=provider_call.CallSettings(temperature=None, retry_delay_s=0.01)
    )
    wf.parts.caller.call(system="s", messages=[], tools=[], max_tokens=16384)
    assert provider.call.call_args.kwargs["temperature"] is None


# --- automatic metric feedback ------------------------------------------


def test_the_metric_is_sampled_once_per_state_of_the_tree(tmp_path: pathlib.Path) -> None:
    """The metric is not sampled on dirt alone: an uncommitting run stays dirty throughout.

    A benchmark re-run every turn, read-only ones included, is not free.
    """
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "seed"],
        cwd=repo,
        check=True,
    )

    calls: list[str] = []

    class _Dispatcher(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            calls.append(name)
            return tools_results.MetricResult(
                returncode=0,
                stdout="CYCLES: 42\n",
                stderr="",
                duration_s=0.1,
                exec_failed=False,
                score=42.0,
            )

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=repo,
        config=config,
        dispatcher=_Dispatcher(),
        per_turn=False,
    )
    state = _state()

    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")  # the run's edit
    loop_tools.sample_metric(wf, state, _turn(number=1), sha="")
    loop_tools.sample_metric(wf, state, _turn(number=2), sha="")

    assert calls == ["run_metric_command"], "a read-only turn re-ran the benchmark"

    (repo / "a.py").write_text("x = 3\n", encoding="utf-8")  # a new state of the tree
    loop_tools.sample_metric(wf, state, _turn(number=3), sha="")

    assert calls == ["run_metric_command", "run_metric_command"]


@pytest.mark.parametrize("commit_per_turn", [True, False])
def test_drive_loop_auto_runs_metric_after_verify_pass(
    tmp_path: pathlib.Path, commit_per_turn: bool
) -> None:
    """After a green verify the harness runs the metric itself and injects a history block."""

    class ProviderStub:
        def __init__(self) -> None:
            self.calls: list[list[dict[str, Any]]] = []
            self.saw_metric_feedback = False

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            messages = kwargs["messages"]
            self.calls.append(messages)
            if len(self.calls) == 1:
                return _tool_resp("run_verify_command")
            rendered = _turn_input(messages)
            self.saw_metric_feedback = self.saw_metric_feedback or (
                '<harness topic="metric">' in rendered
                and "score=42" in rendered
                and "first parsed metric sample" in rendered
            )
            if len(self.calls) == 2:
                # A read-only turn after the verify: the tree is unchanged, so no second sample.
                return _tool_resp("read_file", {"path": "x"}, tool_id="tool-read")
            return _tool_resp("finish_session", {"summary": "done"}, tool_id="tool-2")

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.calls: list[str] = []

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            self.calls.append(name)
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=0, stdout="", stderr="", duration_s=0.1, exec_failed=False
                )
            if name == "run_metric_command":
                return tools_results.MetricResult(
                    returncode=0,
                    stdout="CYCLES: 42\n",
                    stderr="",
                    duration_s=0.1,
                    exec_failed=False,
                    score=42.0,
                )
            if name == "read_file":
                return tools_results.RawResult({"content": "x = 1\n"})
            if name == "finish_session":
                return tools_results.RawResult(
                    {"acknowledged": True, "summary": raw_input["summary"]}
                )
            raise AssertionError(f"unexpected tool: {name}")

    provider = ProviderStub()
    dispatcher = DispatcherStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=dispatcher,
        max_turns=4,
        # `[git].commit_per_turn` governs the commit, not the measurement the prompt promises.
        per_turn=commit_per_turn,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]

    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="abc1234567890"):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )

    assert result.completed is True
    assert result.reason == "finish_session"
    assert provider.saw_metric_feedback is True
    # Exactly one reading: sampling on dirt alone re-ran the benchmark every turn.
    assert dispatcher.calls == [
        "run_verify_command",
        "run_metric_command",
        "read_file",
        "finish_session",
    ]


def test_drive_loop_tracks_turns_reached(tmp_path: pathlib.Path) -> None:
    """The loop records the absolute turn it is driving on the Harness.

    The app-level KeyboardInterrupt fallbacks then emit a session.stop with a truthful count; a
    resumed start_turn proves it is not a zero-based counter.
    """

    class ProviderStub:
        def __init__(self) -> None:
            self.n = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.n += 1
            if self.n == 1:
                return _tool_resp("run_verify_command")
            return _tool_resp("finish_session", {"summary": "done"}, tool_id="tool-2")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=0, stdout="", stderr="", duration_s=0.1, exec_failed=False
                )
            if name == "finish_session":
                return tools_results.RawResult(
                    {"acknowledged": True, "summary": raw_input["summary"]}
                )
            raise AssertionError(f"unexpected tool: {name}")

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        max_turns=20,
    )
    assert wf.turns_reached == 0  # untouched before the loop runs
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\ngo"}]}]

    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="abc1234567890"):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=7,  # a resumed run picks up mid-way
            root_task_id=None,
            original_task="t",
        )

    assert result.completed is True
    # verify ran at turn 7, finish_session at turn 8 -> the loop reached turn 8.
    assert wf.turns_reached == 8


@pytest.mark.parametrize(
    ("ending", "expected_reason"),
    [
        ("budget", "budget_exhausted"),
        ("provider", "provider_error"),
        ("quiet", "went_quiet"),
        ("turns", "max_turns"),
    ],
)
def test_abnormal_end_keeps_an_observed_red_verdict(
    tmp_path: pathlib.Path, ending: str, expected_reason: str
) -> None:
    """A terminal fault after an observed red does not revert verification to not_applicable."""
    from agent6 import budget as agent6_budget

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.calls += 1
            if self.calls == 1:
                return _tool_resp("run_verify_command", tool_id="v1")
            if ending == "budget":
                raise agent6_budget.BudgetExceededError("token cap")
            if ending == "provider":
                raise provider_types.ProviderError("provider unavailable", fatal=True)
            if ending == "quiet":
                return _resp("")
            raise AssertionError("max_turns should stop before another call")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            del name, raw_input
            return tools_results.ExecResult(
                returncode=1, stdout="red", stderr="", duration_s=5.0, exec_failed=False
            )

    wf = _wf(
        root=tmp_path,
        config=_cfg_with_verify(),
        mode="run",
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        max_turns=1 if ending == "turns" else 3,
    )
    harness_env.rebuild(wf, config=_knobs(wf.parts.config, went_quiet_max_nudges=0))
    result = loop_drive.drive_loop(
        wf,
        system="s",
        conversation=loop_conversation.Conversation.from_wire(
            [{"role": "user", "content": [{"type": "text", "text": "TASK:\nfix"}]}]
        ),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )

    assert result.reason == expected_reason
    assert result.verification == "failed"


@pytest.mark.parametrize("fatal", [False, True])
def test_a_provider_hint_follows_the_failure_sentence(tmp_path: pathlib.Path, fatal: bool) -> None:
    """A fatal error followed the credential hint's full stop with a colon."""
    provider = mock.MagicMock()
    provider.call.side_effect = provider_types.ProviderError(
        "Bad key", status_code=401, provider="openrouter", fatal=fatal
    )
    result = _run_with_cuts(tmp_path, provider)
    detail = ": Bad key" if fatal else ""
    assert result.summary == (
        f"provider error at turn 1 (HTTP 401){detail}. Authentication failed: check "
        "[providers.openrouter]'s credential (its key, token command or sign-in) "
        "with `agent6 connect`."
    )


def test_provider_error_summary_is_concise_not_the_raw_body(tmp_path: pathlib.Path) -> None:
    """A permanent provider error's raw body lands in one diagnostic log line, not the end block.

    The body can carry a noisy account user_id; the summary keeps the failure and HTTP status.
    """
    raw_body = 'OpenRouter API error 400: {"error":"bad model","user_id":"user_SECRET"}'

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            raise provider_types.ProviderError(raw_body, status_code=400)

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    logs: list[str] = []
    wf = _wf(
        root=tmp_path,
        config=config,
        provider=ProviderStub(),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=logs.append,
        max_turns=3,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nx"}]}]
    result = loop_drive.drive_loop(
        wf,
        system="system",
        conversation=loop_conversation.Conversation.from_wire(messages),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )
    assert result.reason == "provider_error"
    assert "provider error" in result.summary and "HTTP 400" in result.summary
    assert "user_SECRET" not in result.summary  # the raw blob is NOT re-echoed here
    assert any("user_SECRET" in line for line in logs)  # kept once, in the log line


def test_fatal_provider_error_ends_the_run_with_its_text(tmp_path: pathlib.Path) -> None:
    """A fatal ProviderError (agent6's own remedy text, no status) ends the run after one call.

    The summary carries that text: with no status there is no hint.
    """

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.calls += 1
            raise provider_types.ProviderError(
                "Claude Code is not signed in; run `claude auth login`", fatal=True
            )

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    provider = ProviderStub()
    wf = _wf(
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        max_turns=3,
        call=provider_call.CallSettings(retry_count=3, retry_delay_s=0.01),
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nx"}]}]
    result = loop_drive.drive_loop(
        wf,
        system="system",
        conversation=loop_conversation.Conversation.from_wire(messages),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )
    assert result.reason == "provider_error"
    assert provider.calls == 1
    assert "claude auth login" in result.summary
    assert "HTTP" not in result.summary and "agent6 connect" not in result.summary


def test_exhausted_provider_retries_keep_the_attempt_count_and_reason(
    tmp_path: pathlib.Path,
) -> None:
    """The terminal retry is counted and its statusless reason reaches the run summary."""
    reason = "Server disconnected without sending a response"
    provider = mock.MagicMock()
    provider.call.side_effect = provider_types.ProviderError(reason)
    logs: list[str] = []
    wf = _wf(
        root=tmp_path,
        provider=provider,
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=logs.append,
        call=provider_call.CallSettings(retry_count=2, retry_delay_s=0),
    )

    result = loop_drive.drive_loop(
        wf,
        system="system",
        conversation=loop_conversation.Conversation.from_wire(
            [{"role": "user", "content": [{"type": "text", "text": "TASK:\nx"}]}]
        ),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )

    assert provider.call.call_count == 3
    assert any("3 attempts" in line for line in logs)
    assert "3 attempts" in result.summary
    assert reason in result.summary


def test_the_first_model_call_carries_the_red_start_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh run's first request holds the start gate's red verdict and the base-red notice."""
    base = "b" * 40
    monkeypatch.setattr(
        "agent6.vcs.git.status_read.status",
        lambda _root, **_kw: types.SimpleNamespace(is_clean=True, head_sha=base),  # pyrefly: ignore[implicit-any-lambda]
    )
    provider = mock.MagicMock()
    provider.call.side_effect = provider_types.ProviderError("down")
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.command_policy.return_value = "allow"
    dispatcher.run_verify.return_value = tools_results.ExecResult(
        returncode=1, stdout="FAILED test_x", stderr="", duration_s=5.0, exec_failed=False
    )
    wf = _wf(
        base_sha=base,
        provider=provider,
        dispatcher=dispatcher,
        call=provider_call.CallSettings(retry_count=0, retry_delay_s=0),
    )
    wf.parts.config.harness.verify.command = ("pytest",)
    wf.parts.config.models = turn_context.role_models(verify="finish")
    harness_env.rebuild(wf)

    result = loop_drive.drive_loop(
        wf,
        system="system",
        conversation=loop_conversation.Conversation.from_wire(
            [{"role": "user", "content": [{"type": "text", "text": "TASK:\nx"}]}]
        ),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )

    dispatcher.run_verify.assert_called_once_with()
    sent = repr(provider.call.call_args)
    assert "start: verify_command exit 1" in sent and "FAILED test_x" in sent
    assert "already failing before your changes" in sent
    assert result.turns == 1  # the gate run counted no turn


def test_a_call_the_providers_front_end_refused_is_an_error_result_not_a_dispatch(
    tmp_path: pathlib.Path,
) -> None:
    """A call the claude_code CLI rejected is not run; the refusal is the call's error result."""
    provider = mock.MagicMock()
    refused = dataclasses.replace(
        _tool_resp("read_file", {"path": "a"}, tool_id="t1"),
        refused={"t1": "InputValidationError: bad input"},
    )
    provider.call.side_effect = [refused, _resp("done")]
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    logs: list[str] = []
    wf = _wf(
        root=tmp_path,
        provider=provider,
        dispatcher=dispatcher,
        logger=logs.append,
        max_turns=2,
    )
    conversation = loop_conversation.Conversation.from_wire(
        [{"role": "user", "content": [{"type": "text", "text": "TASK:\nx"}]}]
    )

    loop_drive.drive_loop(
        wf,
        system="system",
        conversation=conversation,
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )

    dispatcher.dispatch.assert_not_called()
    results = [
        it
        for message in conversation.messages
        for it in getattr(message, "items", ())
        if isinstance(it, loop_conversation.ToolResultItem)
    ]
    assert results and "InputValidationError: bad input" in results[0].content
    assert any("tool_error" in line and "InputValidationError" in line for line in logs)


class _OneShotSteer:
    """A file-bridge steer stand-in that fires once, returning *text*."""

    def __init__(self, text: str) -> None:
        self.text = text
        self._fired = False

    def requested(self) -> bool:
        return not self._fired

    def prompt(self) -> str:
        return self.text

    def clear(self) -> None:
        self._fired = True


def _resume_snapshot(**kw: Any) -> Any:
    defaults: dict[str, Any] = {
        "observed": None,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "TASK:\nmean"}]}],
        "tool_calls": 4,
        "next_turn": 5,
        "root_task_id": None,
        "original_task": "add a mean() function",
        "verify_command": (),
    }
    defaults.update(kw)
    return loop_snapshot.SessionSnapshot(**defaults)


def test_resume_seeded_steer_drives_a_finished_run(tmp_path: pathlib.Path) -> None:
    """`resume --steer` on a finished run injects the follow-up before the first provider call.

    Otherwise the resumed conversation silent-finishes on turn 1, before the steer poll.
    """

    class ProviderStub:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            rendered = str(kwargs["messages"])
            self.calls.append(rendered)
            if "median" not in rendered:
                # The buggy path: the follow-up never reached the model, which re-confirmed.
                return _resp("The mean() function is already done.")
            # The follow-up is present: act on it, then finish.
            if len(self.calls) == 1:
                return _tool_resp("run_command", {"command": "add median"}, tool_id="m1")
            return _tool_resp("finish_session", {"summary": "added median()"}, tool_id="m2")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "finish_session":
                return tools_results.RawResult(
                    {"acknowledged": True, "summary": raw_input["summary"]}
                )
            return tools_results.RawResult({"content": "ok"})

    steer = _OneShotSteer("add a median() function too")
    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=10,
        bridge=operator_bridge.OperatorBridge(
            steer_requested=steer.requested, steer_prompt=steer.prompt, steer_clear=steer.clear
        ),
    )
    snapshot = _resume_snapshot()

    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="abc1234567890"):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(snapshot.messages),
            tool_calls=snapshot.tool_calls,
            start_turn=snapshot.next_turn,
            root_task_id=snapshot.root_task_id,
            original_task=snapshot.original_task,
            resume_from=snapshot,
        )

    # The seeded steer entered the conversation BEFORE the first provider call.
    assert "median" in provider.calls[0]
    assert (
        "This execution continues the run even if it previously finished,"
        " and the steer below is its task."
    ) in provider.calls[0]
    # It drove the run to a real finish, not a dropped-steer silent finish.
    assert result.reason == "finish_session"
    assert result.completed is True
    assert len(provider.calls) >= 2  # at least one more turn than the silent finish


def test_resume_without_steer_does_not_poll_up_front(tmp_path: pathlib.Path) -> None:
    """A resume with no `--steer` puts no phantom OPERATOR STEERING block on the wire."""
    captured: list[str] = []

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            captured.append(str(kwargs["messages"]))
            return _resp("done")

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
        ),
    )
    # No steer callables: steer_requested() is False, so the up-front check is a no-op.
    wf = _wf(
        root=tmp_path,
        config=config,
        provider=ProviderStub(),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        max_turns=5,
    )
    snapshot = _resume_snapshot(
        messages=[{"role": "user", "content": [{"type": "text", "text": "TASK:\nengaged"}]}],
        verify_ever_passed=True,
    )

    result = loop_drive.drive_loop(
        wf,
        system="system",
        conversation=loop_conversation.Conversation.from_wire(snapshot.messages),
        tool_calls=snapshot.tool_calls,
        start_turn=snapshot.next_turn,
        root_task_id=snapshot.root_task_id,
        original_task=snapshot.original_task,
        resume_from=snapshot,
    )

    assert result.reason == "silent_finish"  # unchanged behaviour without a seeded steer
    # The named property: nothing was injected ahead of the first resumed call.
    assert captured and "OPERATOR STEERING" not in captured[0]


def test_drive_loop_auto_metric_unexecutable_aborts_gracefully(tmp_path: pathlib.Path) -> None:
    """An unexecutable metric command aborts the run the same way on both paths.

    OperatorCommandUnexecutableError is a sibling of ToolError, not a subclass, so the auto path's
    `except ToolError` did not catch it.
    """
    from agent6.tools import tool_errors

    class ProviderStub:
        # Always pass verify and never call run_metric_command, so the auto path triggers it.
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            return _tool_resp("run_verify_command")

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.calls: list[str] = []

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            del raw_input
            self.calls.append(name)
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=0, stdout="", stderr="", duration_s=0.1, exec_failed=False
                )
            if name == "run_metric_command":
                raise tool_errors.OperatorCommandUnexecutableError(
                    "metric command '/x/uv' not in jail"
                )
            raise AssertionError(f"unexpected tool: {name}")

    provider = ProviderStub()
    dispatcher = DispatcherStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=dispatcher,
        max_turns=5,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]

    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="abc1234567890"):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )

    assert result.completed is False
    assert result.reason == "verify_command_unexecutable"
    # The auto path triggered it: verify ran, then the auto metric raised.
    assert dispatcher.calls == ["run_verify_command", "run_metric_command"]


def test_a_denied_auto_metric_is_withheld_for_the_rest_of_the_run(tmp_path: pathlib.Path) -> None:
    """The operator's no to the automatic metric holds for the run, like a denied verify."""
    from agent6.tools import tool_errors

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            return _tool_resp("run_verify_command")

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.calls: list[str] = []

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            del raw_input
            self.calls.append(name)
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=0, stdout="", stderr="", duration_s=0.1, exec_failed=False
                )
            if name == "run_metric_command":
                raise tool_errors.ToolDeniedError("denied by the operator")
            raise AssertionError(f"unexpected tool: {name}")

    dispatcher = DispatcherStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    ev = _EventCapture(tmp_path / "logs.jsonl")
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=tmp_path,
        config=config,
        provider=ProviderStub(),
        dispatcher=dispatcher,
        max_turns=3,
        events=ev,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]
    trees = iter(["t1", "t2", "t3"])
    with (
        mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="abc1234567890"),
        mock.patch.object(run_chain.RunChain, "tree_sha", side_effect=lambda: next(trees)),
    ):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )

    assert result.reason == "max_turns"
    assert dispatcher.calls.count("run_verify_command") == 3
    assert dispatcher.calls.count("run_metric_command") == 1
    failed = [e for e in ev.events if e["type"] == "metric.auto_failed"]
    assert len(failed) == 1 and "withheld for the rest of the run" in str(failed[0]["error"])


def test_drive_loop_no_verified_commit_when_edit_follows_verify_in_turn(
    tmp_path: pathlib.Path,
) -> None:
    """A turn that edits after a green verify does not auto-commit as verified.

    The edit changed the tree the verify validated; edit-then-verify still commits.
    """

    def _multi(*names: str) -> provider_types.ProviderResponse:
        tus: tuple[dict[str, Any], ...] = tuple(
            {"id": f"t{i}", "name": n, "input": {}} for i, n in enumerate(names)
        )
        return provider_types.ProviderResponse(
            text="",
            tool_uses=tus,
            stop_reason="tool_use",
            input_tokens=1,
            output_tokens=1,
            cache_read_tokens=0,
            cache_write_tokens=0,
            raw={"content": [{"type": "tool_use", **tu} for tu in tus]},
        )

    class ProviderStub:
        def __init__(self) -> None:
            self.n = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.n += 1
            if self.n == 1:
                # verify (green) THEN edit, in that order, in ONE turn.
                return _multi("run_verify_command", "apply_edit")
            return _tool_resp("finish_session", {"summary": "done"}, tool_id="fin")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=0, stdout="", stderr="", duration_s=0.1, exec_failed=False
                )
            if name == "apply_edit":
                return tools_results.RawResult({"ok": True})
            if name == "finish_session":
                return tools_results.RawResult(
                    {"acknowledged": True, "summary": raw_input["summary"]}
                )
            raise AssertionError(f"unexpected tool: {name}")

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
            prompt=types.SimpleNamespace(decompose=False),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=3,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nx"}]}]

    commits: list[str] = []

    def _fake_commit(root: Any, subject: str, **kw: Any) -> str:
        del root, kw
        commits.append(subject)
        return f"sha{len(commits)}"

    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", side_effect=_fake_commit):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )

    # The verify->edit turn makes no 'verify passed' commit: the edit after the green leaves the
    # tree unjudged, so it is checkpointed like any other editing turn.
    assert commits == ["agent6 turn 1: checkpoint"]
    assert result.reason == "finish_session"


def test_an_editing_turn_checkpoints_whatever_the_gate_policy(tmp_path: pathlib.Path) -> None:
    """Per-turn checkpoints do not depend on `models.worker.verify`.

    With a gate and `models.worker.verify = "never"`, an editing turn the model did not verify
    committed nothing until the final checkpoint, so `/undo` and `fork --at-turn` had no turn to
    cut at and the settled nudge never armed.
    """

    class ProviderStub:
        def __init__(self) -> None:
            self.n = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.n += 1
            if self.n == 1:
                return _tool_resp("apply_edit", {}, tool_id="e1")
            return _tool_resp("finish_session", {"summary": "done"}, tool_id="fin")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "apply_edit":
                return tools_results.RawResult({"ok": True})
            if name == "finish_session":
                return tools_results.RawResult(
                    {"acknowledged": True, "summary": raw_input["summary"]}
                )
            raise AssertionError(f"unexpected tool: {name}")

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=False,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
            prompt=types.SimpleNamespace(decompose=False),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        max_turns=3,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nx"}]}]
    commits: list[str] = []

    def _fake_commit(root: Any, subject: str, **kw: Any) -> str:
        del root, kw
        commits.append(subject)
        return f"sha{len(commits)}"

    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", side_effect=_fake_commit):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )

    assert commits == ["agent6 turn 1: checkpoint"]
    assert result.reason == "finish_session"


def test_worker_max_tokens_starvation_backoff() -> None:
    """A metric run backs off the lifted ceiling after two consecutive quiet turns.

    A one-off quiet keeps the full recovery room; non-metric runs are unaffected.
    """
    metric_cfg = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(metric=directive.parse_metric_spec(r"minimize -- score"), config=metric_cfg)
    full = max(wf.parts.call.per_call_max_tokens, wf.parts.call.metric_task_max_tokens)
    assert (
        loop_drive.worker_max_tokens(
            wf, _state(quiet=quiet_turns.QuietGuard(went_quiet_nudges_used=0))
        )
        == full
    )
    assert (
        loop_drive.worker_max_tokens(
            wf, _state(quiet=quiet_turns.QuietGuard(went_quiet_nudges_used=1))
        )
        == full
    )  # one-off quiet: full room
    assert (
        loop_drive.worker_max_tokens(
            wf, _state(quiet=quiet_turns.QuietGuard(went_quiet_nudges_used=2))
        )
        == wf.parts.call.per_call_max_tokens
    )  # spiral: back off
    assert (
        loop_drive.worker_max_tokens(
            wf, _state(quiet=quiet_turns.QuietGuard(went_quiet_nudges_used=3))
        )
        == wf.parts.call.per_call_max_tokens
    )

    # Non-metric run: always per_call, regardless of the quiet streak.
    plain = _wf(
        config=types.SimpleNamespace(
            sandbox=types.SimpleNamespace(hide_paths=()),
            git=_GIT_STUB,
            budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
            models=turn_context.role_models(),
            harness=types.SimpleNamespace(
                standing_patience=-1,
                **turn_context.GUARD_DEFAULTS,
                verify=types.SimpleNamespace(
                    at_start=True,
                    retries=2,
                    command=("true",),
                    timeout_s=60.0,
                ),
            ),
        ),
    )
    assert (
        loop_drive.worker_max_tokens(
            plain, _state(quiet=quiet_turns.QuietGuard(went_quiet_nudges_used=0))
        )
        == plain.parts.call.per_call_max_tokens
    )
    assert (
        loop_drive.worker_max_tokens(
            plain, _state(quiet=quiet_turns.QuietGuard(went_quiet_nudges_used=2))
        )
        == plain.parts.call.per_call_max_tokens
    )


def test_drive_loop_starvation_backoff_breaks_the_spiral(tmp_path: pathlib.Path) -> None:
    """A model quiet at the full ceiling but active under a tighter cap recovers via the backoff.

    The stub's behaviour is keyed on the cap it receives, so the backoff changes the run's outcome,
    not just a number.
    """

    class ProviderStub:
        def __init__(self) -> None:
            self.caps_seen: list[int] = []

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            cap = kwargs["max_tokens"]
            self.caps_seen.append(cap)
            if cap >= 65536:
                # Full ceiling: a reasoning binge that emits nothing actionable.
                return provider_types.ProviderResponse(
                    text="",
                    tool_uses=(),
                    stop_reason="end_turn",
                    input_tokens=1,
                    output_tokens=1,
                    cache_read_tokens=0,
                    cache_write_tokens=0,
                    raw={"content": []},
                )
            # Tightened cap: the model is forced to act.
            return _tool_resp("finish_session", {"summary": "done"}, tool_id="fin")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "finish_session":
                return tools_results.RawResult(
                    {"acknowledged": True, "summary": raw_input["summary"]}
                )
            raise AssertionError(f"unexpected tool: {name}")

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=10,
        call=provider_call.CallSettings(
            per_call_max_tokens=16384, metric_task_max_tokens=65536, retry_delay_s=0.01
        ),
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]
    result = loop_drive.drive_loop(
        wf,
        system="s",
        conversation=loop_conversation.Conversation.from_wire(messages),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )
    # Recovered (finished) rather than dying on went_quiet.
    assert result.reason == "finish_session"
    # Two quiet turns at the lifted ceiling, then the backoff to per_call.
    assert provider.caps_seen[:3] == [65536, 65536, 16384]


def test_drive_loop_finishes_on_metric_plateau(tmp_path: pathlib.Path) -> None:
    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.calls += 1
            return _tool_resp("run_verify_command", tool_id=f"verify-{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.calls: list[str] = []
            # Improves to 50, then ties: three plateaus draw a pivot nudge, the fourth stops.
            self.scores = iter([100.0, 80.0, 60.0, 50.0, 50.0, 50.0, 50.0, 50.0])

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            del raw_input
            self.calls.append(name)
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=0, stdout="", stderr="", duration_s=0.1, exec_failed=False
                )
            if name == "run_metric_command":
                score = next(self.scores)
                return tools_results.MetricResult(
                    returncode=0,
                    stdout=f"CYCLES: {score:g}\n",
                    stderr="",
                    duration_s=0.1,
                    exec_failed=False,
                    score=score,
                )
            raise AssertionError(f"unexpected tool: {name}")

    provider = ProviderStub()
    dispatcher = DispatcherStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=dispatcher,
        max_turns=10,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]

    with mock.patch(
        "agent6.vcs.git.merge_ops.chain_commit",
        side_effect=["sha1", "sha2", "sha3", "sha4", "sha5", "sha6", "sha7", "sha8"],
    ):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )

    assert result.completed is True
    assert result.reason == "metric_plateau"
    assert "performance per dollar" in result.summary
    # 8 verify+metric pairs: samples 5-7 each draw a pivot nudge, sample 8 stops.
    assert dispatcher.calls == ["run_verify_command", "run_metric_command"] * 8


def test_drive_loop_plateau_nudges_before_stopping(tmp_path: pathlib.Path) -> None:
    """The first plateau injects a pivot nudge and keeps the run going."""

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.saw_plateau_nudge = False

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            rendered = _turn_input(kwargs["messages"])
            if '<harness topic="plateau">' in rendered:
                self.saw_plateau_nudge = True
                return _tool_resp("finish_session", {"summary": "pivoted"}, tool_id="fin")
            return _tool_resp("run_verify_command", tool_id=f"verify-{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.calls: list[str] = []
            self.scores = iter([100.0, 80.0, 60.0, 50.0, 50.0])

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            self.calls.append(name)
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=0, stdout="", stderr="", duration_s=0.1, exec_failed=False
                )
            if name == "run_metric_command":
                score = next(self.scores)
                return tools_results.MetricResult(
                    returncode=0,
                    stdout=f"CYCLES: {score:g}\n",
                    stderr="",
                    duration_s=0.1,
                    exec_failed=False,
                    score=score,
                )
            if name == "finish_session":
                return tools_results.RawResult(
                    {"acknowledged": True, "summary": raw_input["summary"]}
                )
            raise AssertionError(f"unexpected tool: {name}")

    provider = ProviderStub()
    dispatcher = DispatcherStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=dispatcher,
        max_turns=10,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]

    with mock.patch(
        "agent6.vcs.git.merge_ops.chain_commit",
        side_effect=["sha1", "sha2", "sha3", "sha4", "sha5"],
    ):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )

    # The plateau at the 5th sample injected a pivot nudge; the worker finished on its own terms.
    assert provider.saw_plateau_nudge is True
    assert result.reason == "finish_session"


def test_drive_loop_plateau_final_nudge_fires_in_final_budget_slice(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ties while budget is high do not exhaust the plateau patience.

    The final-slice nudge still fires once the budget crosses the threshold.
    """

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.saw_final_nudge = False

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if '<harness topic="plateau">' in _turn_input(kwargs["messages"]):
                self.saw_final_nudge = True
            # Vary the call each turn so the repeat guard (10 identical calls) stays out of the way.
            return _tool_resp(
                "run_verify_command", {"n": self.calls}, tool_id=f"verify-{self.calls}"
            )

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.calls: list[str] = []
            self.metric_count = 0
            # Ties 5-8 land in runway and consume no patience; 9-11 draw the final nudge, 12 stops.
            self.scores = iter([100.0, 80.0, 60.0, 50.0] + [50.0] * 8)

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            del raw_input
            self.calls.append(name)
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=0, stdout="", stderr="", duration_s=0.1, exec_failed=False
                )
            if name == "run_metric_command":
                self.metric_count += 1
                score = next(self.scores)
                return tools_results.MetricResult(
                    returncode=0,
                    stdout=f"CYCLES: {score:g}\n",
                    stderr="",
                    duration_s=0.1,
                    exec_failed=False,
                    score=score,
                )
            raise AssertionError(f"unexpected tool: {name}")

    provider = ProviderStub()
    dispatcher = DispatcherStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=dispatcher,
        max_turns=20,
    )

    def _remaining(_harness: loop.Harness) -> float:
        # The budget fraction follows the measurement count: samples 5-8 see 80% left, 9+ see 10%.
        return 0.8 if dispatcher.metric_count <= 8 else 0.1

    monkeypatch.setattr(loop_opening, "budget_fraction_remaining", _remaining)
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]

    with mock.patch(
        "agent6.vcs.git.merge_ops.chain_commit",
        side_effect=[f"sha{i}" for i in range(20)],
    ):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )

    # The FINAL nudge must have fired in the final slice before the run stopped.
    assert provider.saw_final_nudge is True
    assert result.reason == "metric_plateau"
    # Runway ties did not consume patience, so the run went well past sample 9.
    assert dispatcher.metric_count >= 12


def test_drive_loop_plan_finish_nudge_fires_once_at_the_turn_threshold(
    tmp_path: pathlib.Path,
) -> None:
    """The planner sees one finish nudge before making the threshold turn's call."""
    from agent6.harness import nudges

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.nudged_on: list[int] = []

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if '<harness topic="finish">finish_planning' in _turn_input(kwargs["messages"]):
                self.nudged_on.append(self.calls)
            # never finish on our own -> the loop must force the issue
            return _tool_resp("read_file", {"path": f"f{self.calls}.py"}, tool_id=f"r-{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            assert name == "read_file"
            return tools_results.RawResult({"content": "..."})

    provider = ProviderStub()
    wf = _wf(
        root=tmp_path,
        mode="plan",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=nudges.PLAN_NUDGE_AFTER_TURNS + 3,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nplan a feature"}]}]
    loop_drive.drive_loop(
        wf,
        system="s",
        conversation=loop_conversation.Conversation.from_wire(messages),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )
    assert provider.nudged_on == [nudges.PLAN_NUDGE_AFTER_TURNS]


def test_drive_loop_plan_finish_nudge_fires_on_low_budget(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The finish nudge also fires early when a budget cap is close."""

    def _low_budget(_harness: object) -> float:
        return 0.2

    monkeypatch.setattr(loop_opening, "budget_fraction_remaining", _low_budget)

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.nudged_on: list[int] = []

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if '<harness topic="finish">finish_planning' in _turn_input(kwargs["messages"]):
                self.nudged_on.append(self.calls)
            return _tool_resp("read_file", {"path": f"f{self.calls}.py"}, tool_id=f"r-{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            return tools_results.RawResult({"content": "..."})

    provider = ProviderStub()
    wf = _wf(
        root=tmp_path,
        mode="plan",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=5,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nplan"}]}]
    loop_drive.drive_loop(
        wf,
        system="s",
        conversation=loop_conversation.Conversation.from_wire(messages),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )
    # Budget already below the threshold -> nudge on the very first turn, once.
    assert provider.nudged_on == [1]


def test_drive_loop_verify_settled_nudges_once_and_runs_on(tmp_path: pathlib.Path) -> None:
    """A worker spinning after a green verify is nudged once; only a limit ends the run."""

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.nudges = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if '<harness topic="settled">' in _turn_input(kwargs["messages"]):
                self.nudges += 1
            if self.calls == 1:
                return _tool_resp("run_verify_command", tool_id="v1")  # -> verify passes
            # then spin on reads forever (no edit, no commit, no command)
            return _tool_resp("read_file", {"path": f"f{self.calls}.txt"}, tool_id=f"c{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            return tools_results.ExecResult(
                returncode=0, stdout="ok", stderr="", duration_s=0.1, exec_failed=False
            )

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(settled_notice_after_turns=3),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=30,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\ndo it"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert provider.nudges == 1
    assert result.reason == "max_turns"
    assert result.completed is False


def test_session_stop_journals_its_summary_and_execution_id() -> None:
    """A stop identifies the execution and keeps its reason and summary."""
    for end in (
        loop_snapshot.End("steer_abort", "operator stopped the run after turn 4", checkpoint=False),
        loop_snapshot.End(
            "finish_session", "implemented addition", verdict="grounded", checkpoint=False
        ),
    ):
        ev = _EventCapture()
        wf = _wf(mode="run", events=ev)
        result = loop_finish.finish(wf, _state(), end, turn=4)
        (recorded,) = [e for e in ev.events if e["type"] == "session.stop"]
        assert recorded["execution_id"] == wf.execution_id
        assert recorded["reason"] == end.reason
        assert recorded.get("summary") == result.summary == end.summary


@pytest.mark.parametrize(
    "stopped, ended, stopped_count, ended_count",
    [
        (("a",), ("b", "c", "d"), "1 child", "3 children"),
        (("a", "b", "c"), ("d",), "3 children", "1 child"),
    ],
)
def test_session_end_counts_stopped_and_already_ended_children_separately(
    stopped: tuple[str, ...], ended: tuple[str, ...], stopped_count: str, ended_count: str
) -> None:
    """Each log line and the summary use the noun for their own count."""
    logs: list[str] = []
    wf = _wf(mode="run", logger=logs.append)
    end = loop_snapshot.End("steer_abort", "operator stopped the run", checkpoint=False)
    with mock.patch.object(type(wf.parallel), "close", return_value=(stopped, ended)):
        result = loop_finish.finish(wf, _state(), end, turn=4)
    notice = f"stopped with the run: {', '.join(stopped)}"
    assert [*logs, result.summary] == [
        f"[agent6] LOOP: {stopped_count} {notice}",
        f"[agent6] LOOP: {ended_count} ended with pending tasks: {', '.join(ended)}",
        f"operator stopped the run; {notice}; {ended_count} ended, their dispatches complete"
        " when the run resumes",
    ]


def test_session_end_carries_the_gates_word_for_the_final_tree() -> None:
    """`session.stop` carried `verification` alone, which an operator stop always writes false.

    A later command could not tell a stop on a green tree from one on a tree nothing verified.
    """
    stop = loop_snapshot.End("steer_abort", "operator stopped the run", checkpoint=False)
    verdicts = {
        "passed": verify_verdict.VerifyVerdict(ever_passed=True, last_ok=True),
        "failed": verify_verdict.VerifyVerdict(last_ok=False),
        "unverified": verify_verdict.VerifyVerdict(
            ever_passed=True, last_ok=True, edited_since=True
        ),
    }
    for word, verdict in verdicts.items():
        ev = _EventCapture()
        wf = _wf(mode="run", config=_cfg_with_verify(), events=ev)
        result = loop_finish.finish(wf, _state(verify=verdict), stop, turn=4)
        (end,) = [e for e in ev.events if e["type"] == "session.stop"]
        assert end["verification"] == result.verification == word
    ev = _EventCapture()
    gateless = _wf(mode="run", events=ev)
    done = loop_snapshot.End("finish_session", "done", completed=True, verdict="grounded")
    loop_finish.finish(gateless, _state(), done, turn=2)
    (end,) = [e for e in ev.events if e["type"] == "session.stop"]
    assert end["verification"] == "not_applicable"


def test_drive_loop_verify_settled_does_not_fire_before_first_verify(
    tmp_path: pathlib.Path,
) -> None:
    """The settled detector stays dormant until verify has passed once."""

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.saw_nudge = False

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if '<harness topic="settled">' in _turn_input(kwargs["messages"]):
                self.saw_nudge = True
            if self.calls >= 6:
                return _tool_resp("finish_session", {"summary": "done"}, tool_id="fin")
            return _tool_resp("read_file", {"path": f"f{self.calls}.py"}, tool_id=f"r{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "finish_session":
                return tools_results.RawResult(
                    {"acknowledged": True, "summary": raw_input["summary"]}
                )
            return tools_results.RawResult({"content": "..."})

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(settled_notice_after_turns=3),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path, config=config, mode="run", provider=provider, dispatcher=DispatcherStub()
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\ndo it"}]}]
    result = loop_drive.drive_loop(
        wf,
        system="s",
        conversation=loop_conversation.Conversation.from_wire(messages),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )
    # never verified -> never nudged
    assert provider.saw_nudge is False
    assert result.reason == "finish_session"


def test_drive_loop_verify_settled_neutral_on_reverify(tmp_path: pathlib.Path) -> None:
    """Re-running verify on a green tree is active work; it draws no settled nudge."""

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.saw_nudge = False

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if '<harness topic="settled">' in _turn_input(kwargs["messages"]):
                self.saw_nudge = True
            return _tool_resp("run_verify_command", tool_id=f"v{self.calls}")  # always re-verify

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            return tools_results.ExecResult(
                returncode=0, stdout="ok", stderr="", duration_s=0.1, exec_failed=False
            )

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(settled_notice_after_turns=3),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=10,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\ndo it"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value=""):
        loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert provider.calls == 10 and provider.saw_nudge is False


def test_drive_loop_verify_settled_dormant_on_metric_runs(tmp_path: pathlib.Path) -> None:
    """On a metric run, post-verify measure and read turns draw no settled nudge.

    Completion is owned by the metric early-finish and plateau logic.
    """

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.saw_nudge = False

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if '<harness topic="settled">' in _turn_input(kwargs["messages"]):
                self.saw_nudge = True
            if self.calls == 1:
                return _tool_resp("run_verify_command", tool_id="v1")  # verify passes
            return _tool_resp("read_file", {"path": f"f{self.calls}.txt"}, tool_id=f"c{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "run_metric_command":
                return tools_results.MetricResult(
                    returncode=0,
                    stdout="ok",
                    stderr="",
                    duration_s=0.1,
                    exec_failed=False,
                    score=None,
                )
            return tools_results.ExecResult(
                returncode=0, stdout="ok", stderr="", duration_s=0.1, exec_failed=False
            )

    provider = ProviderStub()
    # goal set -> this is a metric run (still mode=="run")
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(settled_notice_after_turns=3),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=8,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value=""):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    # nudged at idle 3 without the metric gate
    assert provider.calls == 8 and provider.saw_nudge is False
    assert result.reason == "max_turns"


def test_metric_plateau_nudge_states_the_remaining_budget() -> None:
    """The plateau notice is one fact with the run's remaining budget."""
    assert "the remaining budget is unknown" in metric_rules.metric_plateau_nudge(None)
    assert "80% of the budget remains" in metric_rules.metric_plateau_nudge(0.80)
    assert metric_rules.metric_plateau_nudge(0.20).startswith('<harness topic="plateau">')


def test_a_batch_count_on_the_score_line_cannot_end_a_plateau_with_budget_left(
    tmp_path: pathlib.Path,
) -> None:
    """A tie at throughput=8 with batches=8/8 spends no plateau patience with budget left."""
    from agent6 import budget as agent6_budget

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.plateau_nudges_seen = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            rendered = _turn_input(kwargs["messages"])
            if '<harness topic="plateau">' in rendered:
                self.plateau_nudges_seen += 1
            return _tool_resp("run_verify_command", tool_id=f"verify-{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.calls: list[str] = []
            # Plateaus at the 5th sample and stays flat thereafter.
            self.scores = iter([2.0, 4.0, 6.0, 8.0] + [8.0] * 20)

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            del raw_input
            self.calls.append(name)
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=0, stdout="", stderr="", duration_s=0.1, exec_failed=False
                )
            if name == "run_metric_command":
                score = next(self.scores)
                return tools_results.MetricResult(
                    returncode=0,
                    stdout=f"throughput={score:g} batches=8/8\n",
                    stderr="",
                    duration_s=0.1,
                    exec_failed=False,
                    score=score,
                )
            raise AssertionError(f"unexpected tool: {name}")

    provider = ProviderStub()
    dispatcher = DispatcherStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    # Huge ceilings keep fraction_remaining ~1.0, so the plateau never becomes terminal.
    budget = agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    max_turns = 12
    wf = _wf(
        metric=directive.parse_metric_spec(r"maximize 'throughput=(\d+)' -- score"),
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=dispatcher,
        budget=budget,
        max_turns=max_turns,
    )
    harness_env.rebuild(wf, config=_knobs(wf.parts.config, loop_guard_kill_threshold=-1))
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]

    with mock.patch(
        "agent6.vcs.git.merge_ops.chain_commit",
        side_effect=[f"sha{i}" for i in range(1, max_turns + 2)],
    ):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )

    # Ran out the turn cap instead of stopping, nudging past the patience of 3.
    assert result.reason == "max_turns"
    assert provider.plateau_nudges_seen > 3


def test_drive_loop_rejects_early_finish_while_budget_high(tmp_path: pathlib.Path) -> None:
    """An early finish_session on a metric run is rejected a few times before it is honoured."""
    from agent6 import budget as agent6_budget

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.finish_nudges_seen = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            rendered = _turn_input(kwargs["messages"])
            if metric_rules.METRIC_FINISH_NUDGE in rendered:
                self.finish_nudges_seen += 1
            # Vary the summary so the loop-guard repeat detector stays quiet.
            return _tool_resp(
                "finish_session",
                {"summary": f"done-{self.calls}"},
                tool_id=f"finish-{self.calls}",
            )

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            del name, raw_input
            return tools_results.RawResult({"ok": True})

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    # Huge ceilings keep fraction_remaining ~1.0, well above the final slice.
    budget = agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=DispatcherStub(),
        budget=budget,
        max_turns=20,
    )
    harness_env.rebuild(wf, config=_knobs(wf.parts.config, loop_guard_kill_threshold=-1))
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]

    result = loop_drive.drive_loop(
        wf,
        system="system",
        conversation=loop_conversation.Conversation.from_wire(messages),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )

    # Rejected for the fixed patience of 3, then honoured on the 4th call.
    assert result.reason == "finish_session"
    assert provider.finish_nudges_seen == 3
    assert provider.calls == 4


def test_drive_loop_honors_finish_without_budget_signal(tmp_path: pathlib.Path) -> None:
    """With no budget tracker an early finish_session is honoured at once; no deadlock."""

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.finish_nudges_seen = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            rendered = _turn_input(kwargs["messages"])
            if metric_rules.METRIC_FINISH_NUDGE in rendered:
                self.finish_nudges_seen += 1
            return _tool_resp("finish_session", {"summary": "done"}, tool_id=f"finish-{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            del name, raw_input
            return tools_results.RawResult({"ok": True})

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=DispatcherStub(),
        budget=None,
        max_turns=20,
    )
    harness_env.rebuild(wf, config=_knobs(wf.parts.config, loop_guard_kill_threshold=-1))
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]

    result = loop_drive.drive_loop(
        wf,
        system="system",
        conversation=loop_conversation.Conversation.from_wire(messages),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )

    assert result.reason == "finish_session"
    assert provider.finish_nudges_seen == 0
    assert provider.calls == 1


def test_tool_calls_after_finish_session_are_not_executed(tmp_path: pathlib.Path) -> None:
    """A tool call after finish_session in the same message gets an error, never a dispatch."""

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.calls += 1
            uses = (
                {"id": "f1", "name": "finish_session", "input": {"summary": "done"}},
                {"id": "c1", "name": "run_command", "input": {"command": "rm -rf build"}},
            )
            return provider_types.ProviderResponse(
                text="",
                tool_uses=uses,
                stop_reason="tool_use",
                input_tokens=1,
                output_tokens=1,
                cache_read_tokens=0,
                cache_write_tokens=0,
                raw={"content": [{"type": "tool_use", **u} for u in uses]},
            )

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.calls: list[str] = []

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            del raw_input
            self.calls.append(name)
            return tools_results.RawResult({"ok": True})

    provider = ProviderStub()
    dispatcher = DispatcherStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=dispatcher,
        budget=None,
        max_turns=20,
    )
    harness_env.rebuild(wf, config=_knobs(wf.parts.config, loop_guard_kill_threshold=-1))
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]
    result = loop_drive.drive_loop(
        wf,
        system="system",
        conversation=loop_conversation.Conversation.from_wire(messages),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )
    assert result.reason == "finish_session"
    assert dispatcher.calls == ["finish_session"]
    assert result.tool_calls == 1


@pytest.mark.parametrize(("clause", "refusals"), [("", 3), (" target 9", 3), (" target 8", 0)])
def test_only_a_typed_target_allows_an_early_finish(
    tmp_path: pathlib.Path, clause: str, refusals: int
) -> None:
    """The batch count beside throughput is not an operator target."""
    from agent6 import budget as agent6_budget

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.finish_nudges_seen = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            rendered = _turn_input(kwargs["messages"])
            if metric_rules.METRIC_FINISH_NUDGE in rendered:
                self.finish_nudges_seen += 1
            if self.calls == 1:
                return _tool_resp("run_verify_command", tool_id=f"verify-{self.calls}")
            return _tool_resp(
                "finish_session",
                {"summary": f"done-{self.calls}"},
                tool_id=f"finish-{self.calls}",
            )

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            del raw_input
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=0, stdout="", stderr="", duration_s=0.1, exec_failed=False
                )
            if name == "run_metric_command":
                return tools_results.MetricResult(
                    returncode=0,
                    stdout="throughput=8 batches=8/8\n",
                    stderr="",
                    duration_s=0.1,
                    exec_failed=False,
                    score=8.0,
                )
            return tools_results.RawResult({"ok": True})

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    budget = agent6_budget.BudgetTracker(max_usd=-1, max_tokens_fallback=-1, max_plan_points=-1)
    wf = _wf(
        metric=directive.parse_metric_spec(rf"maximize 'throughput=(\d+)'{clause} -- score"),
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=DispatcherStub(),
        budget=budget,
        max_turns=20,
    )
    harness_env.rebuild(wf, config=_knobs(wf.parts.config, loop_guard_kill_threshold=-1))
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]

    with mock.patch(
        "agent6.vcs.git.merge_ops.chain_commit",
        side_effect=[f"sha{i}" for i in range(1, 22)],
    ):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )

    assert result.reason == "finish_session"
    assert provider.finish_nudges_seen == refusals
    assert provider.calls == 2 + refusals


# --- tier-aware metric targets --------------------------------------------


def test_extract_metric_targets_ignores_arrow_output() -> None:
    """Grader progress arrows ('epoch 2 -> 27.0') are not thresholds."""
    text = "epoch 1 -> 12.0\nepoch 2 -> 27.0\nbest => 30\nSCORE: 27\n"
    assert metric_rules.extract_metric_targets(text, goal="maximize") == ()
    # Real assert-style thresholds still extract.
    assert metric_rules.extract_metric_targets("assert score > 25", goal="maximize") == (25.0,)


def test_extract_metric_targets_minimize_picks_upper_bounds() -> None:
    text = (
        "assert cycles() < 18532\n"
        "assert cycles() < 1_487\n"
        "assert cycles() < 1579\n"
        "some unrelated > 99 noise\n"
    )
    targets = metric_rules.extract_metric_targets(text, goal="minimize")
    # Only `<`/`<=` bounds, de-duplicated, order preserved.
    assert targets == (18532.0, 1487.0, 1579.0)


def test_extract_metric_targets_maximize_picks_lower_bounds() -> None:
    text = "assert score > 0.80\nassert score >= 0.95\nassert other < 5\n"
    targets = metric_rules.extract_metric_targets(text, goal="maximize")
    assert targets == (0.80, 0.95)


def test_next_metric_target_minimize_returns_nearest_unmet() -> None:
    targets = (147734.0, 18532.0, 1579.0, 1487.0)
    # At 8256 the nearest unmet threshold is the largest one still below the score.
    assert metric_rules.next_metric_target(targets, 8256.0, "minimize") == 1579.0
    # Once under everything, no target remains.
    assert metric_rules.next_metric_target(targets, 1000.0, "minimize") is None


def test_next_metric_target_maximize_returns_nearest_unmet() -> None:
    targets = (0.50, 0.80, 0.95)
    assert metric_rules.next_metric_target(targets, 0.83, "maximize") == 0.95
    assert metric_rules.next_metric_target(targets, 0.99, "maximize") is None


def test_next_metric_target_equality_is_unmet() -> None:
    # Thresholds come from strict comparisons, so a score exactly on one has not met it.

    assert metric_rules.next_metric_target((1487.0,), 1487.0, "minimize") == 1487.0
    assert metric_rules.next_metric_target((0.95,), 0.95, "maximize") == 0.95
    # Strictly beyond the threshold in the improving direction -> met.
    assert metric_rules.next_metric_target((1487.0,), 1486.0, "minimize") is None
    assert metric_rules.next_metric_target((0.95,), 0.96, "maximize") is None


def test_format_metric_feedback_shows_next_target() -> None:
    history = [
        metric_rules.MetricSample(label="a", score=20000.0, returncode=0),
        metric_rules.MetricSample(
            label="b",
            score=8256.0,
            returncode=0,
            targets=(18532.0, 1579.0, 1487.0),
        ),
    ]
    text = metric_rules.format_metric_feedback(history, goal="minimize")
    assert "output threshold: below 1579" in text
    assert "current 8256" in text


@pytest.mark.parametrize(
    ("tokens", "listed", "plain", "metric", "backed_off"),
    [
        (128_000, True, 128_000, 128_000, 128_000),
        (64_000, True, 64_000, 64_000, 64_000),
        (32_000, False, 32_000, 65_536, 32_000),
    ],
)
def test_worker_max_tokens_is_the_providers_maximum(
    tokens: int, listed: bool, plain: int, metric: int, backed_off: int
) -> None:
    """A metric run asked for 65,536 tokens of a model that takes 64,000."""
    provider = mock.Mock(max_output_tokens=provider_types.MaxOutputTokens(tokens, listed=listed))
    quiet = quiet_turns.QuietGuard(
        went_quiet_nudges_used=loop_drive.STARVATION_BACKOFF_AFTER_QUIETS
    )
    wf = _wf(provider=provider)
    assert loop_drive.worker_max_tokens(wf, _state()) == plain
    assert loop_drive.worker_max_tokens(wf, _state(quiet=quiet)) == plain
    wf = _wf(provider=provider, metric=directive.parse_metric_spec("minimize -- score"))
    assert loop_drive.worker_max_tokens(wf, _state()) == metric
    assert loop_drive.worker_max_tokens(wf, _state(quiet=quiet)) == backed_off


def test_worker_max_tokens_lifts_cap_on_metric_runs() -> None:
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        config=config,
        mode="run",
        call=provider_call.CallSettings(
            per_call_max_tokens=16384, metric_task_max_tokens=32768, retry_delay_s=0.01
        ),
    )
    assert loop_drive.worker_max_tokens(wf, _state()) == 32768


def test_worker_max_tokens_keeps_default_without_metric() -> None:
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        config=config,
        mode="run",
        call=provider_call.CallSettings(
            per_call_max_tokens=16384, metric_task_max_tokens=32768, retry_delay_s=0.01
        ),
    )
    assert loop_drive.worker_max_tokens(wf, _state()) == 16384


def test_worker_max_tokens_keeps_default_in_plan_mode() -> None:
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        config=config,
        mode="plan",
        call=provider_call.CallSettings(
            per_call_max_tokens=16384, metric_task_max_tokens=32768, retry_delay_s=0.01
        ),
    )
    assert loop_drive.worker_max_tokens(wf, _state()) == 16384


# --- tier-2 summarize-and-restart compaction ------------------------------


def _long_history(n_pairs: int) -> list[dict[str, Any]]:
    """Return a task message followed by bulky tool_use and tool_result pairs."""
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize the kernel"}]}
    ]
    for i in range(n_pairs):
        msgs.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": f"t{i}", "name": "read_file", "input": {"i": i}}
                ],
            }
        )
        msgs.append(
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": "X" * 5000}],
            }
        )
    return msgs


def _restart_via_wire(
    wf: loop.Harness, messages: list[dict[str, Any]], *, state: Any = None
) -> None:
    conversation = loop_conversation.Conversation.from_wire(messages)
    compaction_driver.Tiered().summarize_and_restart(
        loop_prepare.compaction_context(
            wf, conversation, state if state is not None else _state(), []
        )
    )
    messages[:] = conversation.to_wire()


def _compact_via_wire(
    wf: loop.Harness, messages: list[dict[str, Any]], *, state: Any = None
) -> bool:
    conversation = loop_conversation.Conversation.from_wire(messages)
    assert wf.parts.compactor is not None
    out = wf.parts.compactor.compact(
        loop_prepare.compaction_context(
            wf, conversation, state if state is not None else _state(), []
        )
    )
    messages[:] = conversation.to_wire()
    return out


def _read_history(*reads: tuple[str, str]) -> list[dict[str, Any]]:
    """An original task message plus one read_file exchange per (path, content)."""
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": "TASK:\nt"}]}
    ]
    for i, (path, content) in enumerate(reads):
        msgs.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"t{i}",
                        "name": "read_file",
                        "input": {"path": path},
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": content}],
            }
        )
    return msgs


def test_tier1_compact_event_names_what_was_elided(tmp_path: pathlib.Path) -> None:
    """compact.dropped carries the elided call identities, not just a count."""
    ev = _EventCapture(tmp_path / "logs.jsonl")
    wf = _wf(
        events=ev,
        compaction=compaction_window.CompactionSettings(
            drop_at_chars=1500, summarize_at_chars=10**9, elision_gists=False
        ),
    )
    msgs = _read_history(("a.py", "X" * 1000), ("b.py", "X" * 1000), ("c.py", "X" * 1000))
    _compact_via_wire(wf, msgs)
    dropped = [e for e in ev.events if e["type"] == "compact.dropped"]
    assert dropped and dropped[-1]["calls"] == ["read_file a.py"]
    (saved,) = (tmp_path / "outputs").iterdir()
    assert saved.read_text() == "X" * 1000


def test_tier1_gist_event_carries_paths(tmp_path: pathlib.Path) -> None:
    import json

    ev = _EventCapture(tmp_path / "logs.jsonl")
    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp("docs/spec.md: spec facts distilled")
    wf = _wf(
        events=ev,
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=summarizer,
            drop_at_chars=1800,
            summarize_at_chars=10**9,
            elision_gists=True,
        ),
    )
    doc = json.dumps({"content": "authoritative spec. " * 300})
    msgs = _read_history(("docs/spec.md", doc), ("b.py", "x" * 500), ("c.py", "y" * 500))
    _compact_via_wire(wf, msgs)
    gists = [e for e in ev.events if e["type"] == "compact.gist.done"]
    assert gists
    assert gists[-1]["paths"] == ["docs/spec.md"]
    assert gists[-1]["demoted_paths"] == []
    (saved,) = (tmp_path / "outputs").iterdir()
    assert saved.read_text() == doc


def test_summarize_done_event_carries_summary_text() -> None:
    """The full summary rides the event so surfaces can show what the model works from."""
    ev = _EventCapture()
    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp("done: tried A; best=42 at sha9")
    wf = _wf(
        events=ev,
        compaction=compaction_window.CompactionSettings(
            summarizer="helper", helper_context_tokens=200000, helper=summarizer
        ),
    )
    _restart_via_wire(wf, _long_history(6))
    done = [e for e in ev.events if e["type"] == "compact.summarize.done"]
    assert done and done[-1]["summary"] == "done: tried A; best=42 at sha9"


def test_forced_compact_threads_focus_to_summarizer() -> None:
    """`/compact <focus>` reaches the summarizer prompt and the compact.requested event."""
    ev = _EventCapture()
    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp("s")
    cleared: list[bool] = []
    wf = _wf(
        events=ev,
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=summarizer,
            drop_at_chars=10**9,
            summarize_at_chars=10**9,
        ),
        bridge=operator_bridge.OperatorBridge(
            compact_requested=lambda: "weigh the auth decisions",
            compact_clear=lambda: cleared.append(True),
        ),
    )
    assert _compact_via_wire(wf, _long_history(3)) is True
    assert cleared == [True]
    sent = str(summarizer.call.call_args)
    assert "Operator focus for this summary" in sent
    assert "weigh the auth decisions" in sent
    req = [e for e in ev.events if e["type"] == "compact.requested"]
    assert req and req[-1]["focus"] == "weigh the auth decisions"


def test_forced_compact_below_the_floor_says_it_was_refused() -> None:
    """A `/compact` refused by the history floor emits its own event, so surfaces can say so."""
    ev = _EventCapture()
    summarizer = mock.MagicMock()
    cleared: list[bool] = []
    wf = _wf(
        events=ev,
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=summarizer,
            drop_at_chars=10**9,
            summarize_at_chars=10**9,
        ),
        bridge=operator_bridge.OperatorBridge(
            compact_requested=lambda: "keep the auth work",
            compact_clear=lambda: cleared.append(True),
        ),
    )
    assert _compact_via_wire(wf, _long_history(1)) is False
    assert cleared == [True]
    summarizer.call.assert_not_called()
    refused = [e for e in ev.events if e["type"] == "compact.refused"]
    assert refused, "the consumed request must say why nothing happened"
    assert "history" in str(refused[-1].get("reason", ""))


def test_forced_compact_plain_keeps_prompt_unfocused() -> None:
    """A plain `/compact` forces tier-2 with the automatic tier-2 prompt, byte-identical."""
    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp("s")
    wf = _wf(
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=summarizer,
            drop_at_chars=10**9,
            summarize_at_chars=10**9,
        ),
        bridge=operator_bridge.OperatorBridge(compact_requested=lambda: ""),
    )
    assert _compact_via_wire(wf, _long_history(3)) is True
    assert "Operator focus" not in str(summarizer.call.call_args)


def test_summarize_and_restart_reinjects_pins_verbatim() -> None:
    """Pins are re-shown verbatim in the restart message; the summarizer does not restate them."""
    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp("progress summary text")
    wf = _wf(
        compaction=compaction_window.CompactionSettings(
            summarizer="helper", helper_context_tokens=200000, helper=summarizer
        )
    )
    st = _state(pins=["never touch schema files", "goal:\nship X"])
    messages = _long_history(6)
    _restart_via_wire(wf, messages, state=st)
    text = messages[0]["content"][0]["text"]
    assert "PINNED operator instructions (verbatim):" in text
    assert "1. never touch schema files" in text
    assert "2. goal:\nship X" in text
    assert text.index("PINNED operator") < text.index("PROGRESS SUMMARY:")
    assert "does not restate" in str(summarizer.call.call_args)


def test_summarize_and_restart_replaces_history() -> None:
    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp("done: tried A (kept), B (reverted); best=42 at sha9")
    wf = _wf(
        compaction=compaction_window.CompactionSettings(
            summarizer="helper", helper_context_tokens=200000, helper=summarizer
        )
    )
    messages = _long_history(6)
    original = messages.copy()

    _restart_via_wire(wf, messages)

    # Every turn fits the default caps.
    assert messages[1:] == original
    text = messages[0]["content"][0]["text"]
    assert '<harness topic="restart">' in text
    assert "best=42 at sha9" in text
    # The summarizer saw the worker provider's content, not the worker itself.
    summarizer.call.assert_called_once()


def test_summarize_and_restart_applies_dag_checkoff() -> None:
    """Tier-2 compaction applies the summarizer's task bookkeeping to the curator.

    Completed tasks pass, discovered ones queue, the block is stripped from the restart, and
    hallucinated ids are ignored.
    """

    class _FakeClient:
        def __init__(self) -> None:
            self._nodes = {
                "01ROOT": {"parent_id": None, "status": "in_progress", "title": "review repo"},
                "01DONE": {"parent_id": "01ROOT", "status": "pending", "title": "audit providers"},
                "01OPEN": {
                    "parent_id": "01ROOT",
                    "status": "pending",
                    "title": "audit sandbox",
                    "awaiting_mark": True,
                },
            }
            self.passed: list[str] = []
            self.added: list[tuple[str | None, str]] = []

        def nodes(self) -> dict[str, Any]:
            return _typed(self._nodes)

        def cursor(self) -> str | None:
            return None

        def update_status(self, intent: Any) -> None:
            self.passed.append(intent.id)
            self._nodes[intent.id]["status"] = intent.new_status

        def add_subtask(self, intent: Any) -> Any:
            self.added.append((intent.parent_id, intent.draft.title))
            return mock.MagicMock()

    fake = _FakeClient()
    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp(
        "Progress: finished the providers audit.\n\n"
        '```checkoff\n{"completed_ids": ["01DONE", "01OPEN", "01HALLUCINATED"], '
        '"new_tasks": ["fix the budget rounding bug"]}\n```'
    )
    logged: list[str] = []
    wf = _wf(
        compaction=compaction_window.CompactionSettings(
            summarizer="helper", helper_context_tokens=200000, helper=summarizer
        ),
        curator=fake,
        logger=logged.append,
    )
    messages = _long_history(6)
    _restart_via_wire(wf, messages, state=_state(root_task_id="01ROOT"))

    assert fake.passed == ["01DONE"]  # valid completed id passed; hallucinated id ignored
    assert fake.added == [("01ROOT", "fix the budget rounding bug")]  # queued under the root
    # The log reports what landed: the cap and a refused status both shrink the request.
    assert any("check-off -- passed 1, queued 1" in line for line in logged), logged
    restart_text = messages[0]["content"][0]["text"]
    assert "providers audit" in restart_text
    assert "checkoff" not in restart_text  # bookkeeping block stripped from the restart


class _FakeGraph:
    def __init__(self, nodes: dict[str, dict[str, Any]]) -> None:
        self._nodes = nodes

    def nodes(self) -> dict[str, Any]:
        return _typed(self._nodes)

    def cursor(self) -> str | None:
        return None

    def update_status(self, intent: Any) -> None:
        self._nodes[intent.id]["status"] = intent.new_status


def test_task_finish_gate_nudges_open_subtasks_then_caps() -> None:
    """The gate refuses while a subtask is open, naming the blockers, then yields after patience."""
    nodes = {
        "root": {"parent_id": None, "status": "in_progress", "title": "review repo"},
        "sub1": {"parent_id": "root", "status": "pending", "title": "audit providers"},
        "sub2": {"parent_id": "root", "status": "passed", "title": "audit sandbox"},  # done
    }
    wf = _wf(curator=_FakeGraph(nodes))
    st = _state()
    for i in range(1, wf.parts.driver.task_finish_retries + 1):
        nudge = finish_gates.task_finish_nudge(
            wf.operator_tasks.at_finish(None).blocking, st.gates, 3
        )
        assert nudge is not None and "sub1: audit providers" in nudge
        assert "finish_session deferred: 1 task is pending or in_progress:" in nudge
        assert "audit sandbox" not in nudge  # passed subtask not listed
        assert st.gates.task_nudges_used == i
    assert (
        finish_gates.task_finish_nudge(wf.operator_tasks.at_finish(None).blocking, st.gates, 3)
        is None
    )
    assert "1 open task: audit providers" in advice.with_open_tasks(
        "done", loop_opening.open_subtasks(wf)
    )


def test_the_finish_notice_and_receipt_count_both_open_tasks() -> None:
    tasks = [("sub1", "audit providers"), ("sub2", "audit sandbox")]
    nudge = finish_gates.task_finish_nudge(
        [advice.OpenTask(tid, title, False) for tid, title in tasks], _state().gates, 3
    )
    assert (
        nudge is not None
        and "finish_session deferred: 2 tasks are pending or in_progress:" in nudge
    )
    summary = advice.with_open_tasks("done", tasks)
    assert advice.open_tasks_note(summary) == "(2 open tasks: audit providers, audit sandbox)"


def test_a_plans_tasks_neither_gate_nor_decorate_its_finish() -> None:
    """A plan's task DAG is its deliverable, open by design: no gate, no decorated receipt."""
    nodes = {
        "root": {"parent_id": None, "status": "in_progress", "title": "plan"},
        "sub1": {"parent_id": "root", "status": "pending", "title": "step one"},
    }
    wf = _wf(curator=_FakeGraph(nodes))
    wf.mode = "plan"
    assert not loop_opening.open_subtasks(wf)
    assert advice.with_open_tasks("planned", loop_opening.open_subtasks(wf)) == "planned"
    turn = _turn()
    state = _state()
    assert (
        loop_advice.end_gates(
            wf,
            state,
            turn,
            _ctx(wf, state),
            ending="silent_finish",
            gates=finish_gates.SILENT_END_GATES,
        )
        is None
    )
    assert turn.end_returned is False and turn.tool_results == []


def test_task_finish_gate_allows_finish_without_open_subtasks() -> None:
    """Only subtasks gate: the root never blocks a finish; no curator, no gate."""
    root_only = _FakeGraph({"root": {"parent_id": None, "status": "pending", "title": "t"}})
    for curator in (root_only, None):
        tasks = _wf(curator=curator).operator_tasks.at_finish(None)
        assert finish_gates.task_finish_nudge(tasks.blocking, _state().gates, 3) is None


def test_metric_plateau_end_is_refused_while_a_subtask_is_open() -> None:
    """A metric ceiling cannot end passed while a task is open; the refusal reaches the model."""
    nodes = {
        "root": {"parent_id": None, "status": "in_progress", "title": "optimize"},
        "sub1": {"parent_id": "root", "status": "pending", "title": "measure variant"},
    }
    wf = _wf(
        curator=_FakeGraph(nodes), metric=directive.parse_metric_spec("maximize target 10 -- score")
    )
    state = _state(
        verify=verify_verdict.VerifyVerdict(ever_passed=True, last_ok=True),
        metric=metric_rules.MetricGuard(
            history=[metric_rules.MetricSample(label="best", score=10, returncode=0)]
        ),
    )
    turn = _turn(metric_plateau_finish="score reached its ceiling")

    ctx = _ctx(wf, state)
    result = loop_advice.take(wf, state, turn, ctx, metric_rules.metric_plateau(turn, state, ctx))

    assert result is None
    assert turn.stops == []
    assert turn.end_returned is True
    assert any(
        isinstance(item, loop_conversation.Notice) and "sub1: measure variant" in item.text
        for item in turn.tool_results
    )


# --- surface-current-task -------------------------------------------------


def test_current_task_id_prefers_open_cursor() -> None:
    """The cursor wins when it still points at an open subtask, even if an earlier one is open."""
    from agent6.harness.tasks import focus as dag_focus

    nodes = {
        "root": {"parent_id": None, "status": "in_progress", "title": "r"},
        "a": {"parent_id": "root", "status": "pending", "title": "a"},
        "b": {"parent_id": "root", "status": "in_progress", "title": "b"},
    }
    assert dag_focus.current_task_id(_typed(nodes), "b") == "b"  # cursor respected
    assert dag_focus.current_task_id(_typed(nodes), None) == "a"  # no cursor -> first open subtask
    # Stale cursor (points at a closed task) -> recompute the frontier.
    nodes["b"]["status"] = "passed"
    assert dag_focus.current_task_id(_typed(nodes), "b") == "a"
    # Cursor on the auto-root is not a focus target -> first open subtask.
    assert dag_focus.current_task_id(_typed(nodes), "root") == "a"


def test_first_ready_subtask_respects_deps_and_order() -> None:
    """The frontier skips a subtask whose dependency is open; roots and done tasks never show."""
    from agent6.harness.tasks import focus as dag_focus

    nodes = {
        "root": {"parent_id": None, "status": "in_progress", "title": "r"},
        "a": {"parent_id": "root", "status": "passed", "title": "a"},  # done
        "b": {"parent_id": "root", "status": "pending", "title": "b", "depends_on": ["c"]},
        "c": {"parent_id": "root", "status": "pending", "title": "c"},
    }
    # b is blocked on c (pending) -> c is the first ready subtask.
    assert dag_focus.first_ready_subtask(_typed(nodes)) == "c"
    # Once c is done, b unblocks.
    nodes["c"]["status"] = "obsolete"
    assert dag_focus.first_ready_subtask(_typed(nodes)) == "b"
    # Everything done -> nothing ready (the finish-gate, not this, ends the run).
    nodes["b"]["status"] = "passed"
    assert dag_focus.first_ready_subtask(_typed(nodes)) is None


def test_first_ready_subtask_prefers_leaf_over_decomposed_parent() -> None:
    """A subtask with open children is a container: the frontier surfaces its first ready leaf."""
    from agent6.harness.tasks import focus as dag_focus

    nodes = {
        "root": {"parent_id": None, "status": "in_progress", "title": "r", "children": ["a", "b"]},
        "a": {"parent_id": "root", "status": "in_progress", "title": "a", "children": ["a1", "a2"]},
        "a1": {"parent_id": "a", "status": "pending", "title": "a1"},
        "a2": {"parent_id": "a", "status": "pending", "title": "a2"},
        "b": {"parent_id": "root", "status": "pending", "title": "b"},
    }
    assert (
        dag_focus.first_ready_subtask(_typed(nodes)) == "a1"
    )  # the parent 'a' is skipped as a container
    assert (
        dag_focus.current_task_id(_typed(nodes), "a") == "a1"
    )  # stale cursor on the parent falls through
    # Once the children are done, the parent becomes a focusable leaf again.
    nodes["a1"]["status"] = "passed"
    nodes["a2"]["status"] = "passed"
    assert dag_focus.first_ready_subtask(_typed(nodes)) == "a"


def test_first_ready_subtask_surfaces_a_parent_over_a_failed_child() -> None:
    """A failed child is not open, so the frontier surfaces the parent again."""
    from agent6.harness.tasks import focus as dag_focus

    nodes = {
        "root": {"parent_id": None, "status": "in_progress", "title": "r", "children": ["a"]},
        "a": {"parent_id": "root", "status": "in_progress", "title": "a", "children": ["a1"]},
        "a1": {"parent_id": "a", "status": "failed", "title": "a1"},
    }
    assert dag_focus.first_ready_subtask(_typed(nodes)) == "a"


def test_current_task_banner_awaits_the_parent_instead_of_decomposing() -> None:
    """A returned child leaves the task open for its parent, even with decomposition on."""
    from agent6.harness.tasks import focus as dag_focus

    node = _tn("0002", parent_id="0001", title="Count pears", awaiting_mark=True)
    assert dag_focus.current_task_banner(node.id, node, decompose=True) == (
        '<harness topic="focus">Current task (0002): Count pears\n'
        "A child returned. This task awaits a status from its parent.</harness>"
    )


def test_current_task_banner_only_decomposes_a_childless_task() -> None:
    from agent6.harness.tasks import focus as dag_focus

    rec = dag_focus.current_task_banner("01X", _tn("01X", title="t"), decompose=True)
    assert rec == (
        '<harness topic="focus">Current task (01X): t\n'
        "If this task is itself large or multi-step, add child subtasks under it "
        "(parent_id=01X) breaking it into finer steps, then do those.</harness>"
    )
    has_kids = dag_focus.current_task_banner(
        "01X", _tn("01X", title="t", children=("01Y",)), decompose=True
    )
    assert has_kids == '<harness topic="focus">Current task (01X): t</harness>'


def test_graph_update_snapshot_payload_is_wire_stable(tmp_path: pathlib.Path) -> None:
    """The `graph.update` event's node projection is a frozen wire surface.

    The snapshot carries a rationale only for nodes that have one.
    """
    from agent6.graph import curator as graph_curator
    from agent6.graph import models
    from agent6.sessions import layout

    cur = graph_curator.GraphCurator(
        layout.SessionLayout(state_dir=tmp_path / ".agent6", session_id="run1")
    )
    root = cur.add_subtask(
        models.AddSubtaskIntent(
            parent_id=None, draft=models.TaskNodeDraft(title="root", created_by="planner")
        )
    )
    child = cur.add_subtask(
        models.AddSubtaskIntent(
            parent_id=root.id,
            draft=models.TaskNodeDraft(title="child", rationale="why", created_by="worker"),
        )
    )
    cur.update_status(models.UpdateStatusIntent(id=child.id, new_status="in_progress"))
    cur.set_cursor(models.SetCursorIntent(id=child.id))

    captured: list[tuple[str, dict[str, Any]]] = []

    class _Events:
        path = tmp_path / "logs.jsonl"

        def emit(self, event: journal.Event) -> None:
            captured.append((event.TYPE, event.model_dump(mode="json", exclude_unset=True)))

    wf = _wf(curator=cur, events=_Events())
    loop_opening.emit_graph_snapshot(wf)

    assert len(captured) == 1
    etype, fields = captured[0]
    assert etype == "graph.update"
    assert fields == {
        "nodes": {
            root.id: {
                "title": "root",
                "status": "pending",
                "parent_id": None,
                "children": [child.id],
                "created_by": "planner",
                "standing": False,
            },
            child.id: {
                "title": "child",
                "rationale": "why",
                "status": "in_progress",
                "parent_id": root.id,
                "children": [],
                "created_by": "worker",
                "standing": False,
            },
        },
        "cursor": child.id,
    }
    # children serialize as a JSON list, the on-disk contract old session dirs hold.
    assert isinstance(fields["nodes"][root.id]["children"], list)


class _FakeCurator:
    """In-memory GraphCurator stand-in: nodes / cursor / set_cursor / update_status."""

    def __init__(self, nodes: dict[str, dict[str, Any]], cursor: str | None = None) -> None:
        self._nodes = nodes
        self._cursor = cursor
        self.cursor_sets: list[str | None] = []
        self.status_sets: list[tuple[str, str]] = []

    def nodes(self) -> dict[str, Any]:
        return _typed(self._nodes)

    def cursor(self) -> str | None:
        return self._cursor

    def set_cursor(self, intent: Any) -> None:
        self._cursor = intent.id
        self.cursor_sets.append(intent.id)

    def update_status(self, intent: Any) -> None:
        self.status_sets.append((intent.id, intent.new_status))
        self._nodes[intent.id]["status"] = intent.new_status


def _surface(wf: loop.Harness, st: Any, messages: list[dict[str, Any]]) -> None:
    """Wire-in/wire-out driver so the tests keep asserting on message dicts."""
    conversation = loop_conversation.Conversation.from_wire(messages)
    loop_prepare.maybe_surface_current_task(wf, conversation, st)
    messages[:] = conversation.to_wire()


def test_surface_current_task_surfaces_advances_then_quiets() -> None:
    """The first call surfaces the focus banner and marks the task in_progress; a repeat is mute."""
    nodes = {
        "root": {"parent_id": None, "status": "in_progress", "title": "review repo"},
        "a": {
            "parent_id": "root",
            "status": "pending",
            "title": "audit providers",
            "acceptance": "both providers pass",
            "relevant_paths": ("a.py", "b.py"),
        },
        "b": {"parent_id": "root", "status": "pending", "title": "audit sandbox"},
    }
    cur = _FakeCurator(nodes)
    wf = _wf(curator=cur)
    st = _state()
    messages: list[dict[str, Any]] = []

    _surface(wf, st, messages)
    assert len(messages) == 1
    assert messages[0]["content"][0]["text"] == (
        '<harness topic="focus">Current task (a): audit providers\n'
        "Acceptance: both providers pass\nRelevant paths: a.py, b.py</harness>"
    )
    assert cur.cursor_sets == ["a"]  # cursor advanced onto the focus task
    assert cur.status_sets == [("a", "in_progress")]  # reflected as being worked
    assert st.focus.surfaced_task_id == "a"

    # Same focus -> no new banner, no redundant cursor/status writes.
    _surface(wf, st, messages)
    assert len(messages) == 1
    assert cur.cursor_sets == ["a"]
    assert cur.status_sets == [("a", "in_progress")]  # no second write for the same task

    # Worker finishes task a -> next turn focus advances to b.
    nodes["a"]["status"] = "passed"
    _surface(wf, st, messages)
    assert len(messages) == 2
    assert messages[1]["content"][0]["text"] == (
        '<harness topic="focus">Current task (b): audit sandbox</harness>'
    )
    assert cur.cursor_sets == ["a", "b"]
    assert cur.status_sets == [("a", "in_progress"), ("b", "in_progress")]
    assert st.focus.surfaced_task_id == "b"


def test_surface_current_task_skips_status_write_when_already_in_progress() -> None:
    """A task already in_progress is surfaced without a redundant update_status write."""
    cur = _FakeCurator(
        {
            "root": {"parent_id": None, "status": "in_progress", "title": "r"},
            "a": {"parent_id": "root", "status": "in_progress", "title": "audit providers"},
        },
        cursor="a",
    )
    wf = _wf(curator=cur)
    messages: list[dict[str, Any]] = []
    _surface(wf, _state(), messages)
    assert len(messages) == 1  # banner still surfaced
    assert cur.status_sets == []  # already in_progress -> no redundant status write
    assert cur.cursor_sets == []  # cursor already on it -> no redundant set_cursor


def test_surface_current_task_resurfaces_after_compaction_reset() -> None:
    """A tier-2 restart resets surfaced_task_id, so the next call re-injects the focus banner."""
    nodes = {
        "root": {"parent_id": None, "status": "in_progress", "title": "r"},
        "a": {"parent_id": "root", "status": "pending", "title": "audit providers"},
    }
    wf = _wf(curator=_FakeCurator(nodes))
    st = _state()
    messages: list[dict[str, Any]] = []
    _surface(wf, st, messages)
    assert len(messages) == 1
    st.focus.surfaced_task_id = None  # what the loop does on a tier-2 restart
    _surface(wf, st, messages)
    assert len(messages) == 2  # re-surfaced after the restart wiped the banner


def test_surface_current_task_noop_cases() -> None:
    """The stuck-task nudge is a no-op without open subtasks, a curator, or run mode."""
    root_only = _FakeCurator({"root": {"parent_id": None, "status": "pending", "title": "t"}})
    msgs: list[dict[str, Any]] = []
    _surface(_wf(curator=root_only), _state(), msgs)
    assert msgs == [] and root_only.cursor_sets == []

    _surface(_wf(curator=None), _state(), msgs)
    assert msgs == []

    open_sub = _FakeCurator(
        {
            "root": {"parent_id": None, "status": "pending", "title": "t"},
            "a": {"parent_id": "root", "status": "pending", "title": "a"},
        }
    )
    _surface(_wf(curator=open_sub, mode="plan"), _state(), msgs)
    assert msgs == [] and open_sub.cursor_sets == []  # plan mode does not surface


def _stuck_count(messages: list[dict[str, Any]]) -> int:
    return sum(1 for m in messages if "without concluding it" in m["content"][0]["text"])


def test_surface_current_task_stuck_nudge_fires_periodically_then_caps() -> None:
    """A stuck task gets at most `STUCK_NUDGE_MAX` nudges at regular intervals."""
    from agent6.harness.tasks import focus as dag_focus

    cur = _FakeCurator(
        {
            "root": {"parent_id": None, "status": "in_progress", "title": "r"},
            "a": {"parent_id": "root", "status": "pending", "title": "audit providers"},
        }
    )
    wf = _wf(curator=cur)
    interval = wf.parts.driver.task_stuck_notice_after_turns
    st = _state()
    messages: list[dict[str, Any]] = []
    # One nudge after the first period, but not before it.
    for _ in range(interval):
        _surface(wf, st, messages)
    assert _stuck_count(messages) == 0
    _surface(wf, st, messages)
    assert _stuck_count(messages) == 1  # crossed the first period
    # Keep grinding well past the cap; it re-fires periodically then stops.
    for _ in range((dag_focus.STUCK_NUDGE_MAX + 2) * interval):
        _surface(wf, st, messages)
    assert _stuck_count(messages) == dag_focus.STUCK_NUDGE_MAX
    assert st.focus.stuck_nudges_fired == dag_focus.STUCK_NUDGE_MAX


def test_surface_current_task_stuck_nudge_resets_on_progress() -> None:
    """Forward motion (a task marked passed, focus advances) resets the grind counter."""
    nodes = {
        "root": {"parent_id": None, "status": "in_progress", "title": "r"},
        "a": {"parent_id": "root", "status": "pending", "title": "a"},
        "b": {"parent_id": "root", "status": "pending", "title": "b"},
    }
    wf = _wf(curator=_FakeCurator(nodes))
    interval = wf.parts.driver.task_stuck_notice_after_turns
    st = _state()
    messages: list[dict[str, Any]] = []
    for _ in range(interval - 1):  # grind almost to the threshold on a
        _surface(wf, st, messages)
    assert _stuck_count(messages) == 0
    nodes["a"]["status"] = "passed"  # progress -> focus advances to b
    for _ in range(3):
        _surface(wf, st, messages)
    assert _stuck_count(messages) == 0
    assert st.focus.last_focus_id == "b" and st.focus.turns_on_task < interval


def test_surface_current_task_stuck_counter_survives_compaction() -> None:
    """A tier-2 restart resets the banner but not the grind counter: compaction is not progress."""
    wf = _wf(
        curator=_FakeCurator(
            {
                "root": {"parent_id": None, "status": "in_progress", "title": "r"},
                "a": {"parent_id": "root", "status": "pending", "title": "a"},
            }
        )
    )
    st = _state()
    messages: list[dict[str, Any]] = []
    for _ in range(5):
        _surface(wf, st, messages)
    assert st.focus.turns_on_task == 4
    st.focus.surfaced_task_id = None  # what the loop does on a tier-2 restart
    _surface(wf, st, messages)
    assert st.focus.turns_on_task == 5  # kept climbing across the restart
    assert st.focus.last_focus_id == "a"


def test_surface_decompose_resets_grind_counter() -> None:
    """Decomposing the focus task moves focus to the first new leaf and resets the grind counter."""
    nodes: dict[str, dict[str, Any]] = {
        "root": {"parent_id": None, "status": "in_progress", "title": "r", "children": ["a"]},
        "a": {"parent_id": "root", "status": "pending", "title": "a", "children": []},
    }
    wf = _wf(curator=_FakeCurator(nodes))
    st = _state()
    messages: list[dict[str, Any]] = []
    for _ in range(5):
        _surface(wf, st, messages)
    assert st.focus.last_focus_id == "a" and st.focus.turns_on_task == 4
    # Worker splits 'a' into a child -> 'a' becomes a container, focus moves to a1.
    nodes["a"]["status"] = "in_progress"
    nodes["a"]["children"] = ["a1"]
    nodes["a1"] = {"parent_id": "a", "status": "pending", "title": "a1"}
    _surface(wf, st, messages)
    assert st.focus.last_focus_id == "a1"  # focus advanced to the new leaf
    assert st.focus.turns_on_task == 0  # grind counter reset by the decompose


def test_maybe_compact_returns_restart_signal() -> None:
    """Compact returns True only when a tier-2 restart replaced the history."""
    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp("progress summary")
    wf = _wf(
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=summarizer,
            summarize_at_chars=500_000,
        )
    )
    # Below the tier-2 threshold -> no restart, returns False.
    short = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert _compact_via_wire(wf, short) is False
    # Over the threshold -> restart, returns True.
    big = _big_text_history("TASK: x", blocks=8, block_chars=100_000)
    assert _compact_via_wire(wf, big) is True
    # The newest whole turn exceeds the cap. Its input and the pending notice survive.
    assert [m["role"] for m in big] == ["user", "user", "assistant", "user"]


def test_tier2_summarizer_is_told_the_task() -> None:
    """The summary's goal line comes from the task, never from a transcript that starts mid-work."""
    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp("progress summary")
    wf = _wf(
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=summarizer,
            summarize_at_chars=500_000,
        )
    )
    big = _big_text_history("TASK: x", blocks=8, block_chars=100_000)
    st = _state()
    st.original_task = "make the tests pass"
    assert _compact_via_wire(wf, big, state=st) is True
    user_msg = summarizer.call.call_args.kwargs["messages"][0]["content"]
    assert "TASK (the goal, verbatim):\nmake the tests pass" in user_msg


def test_a_restart_does_not_re_fire_on_the_next_turn() -> None:
    """The growth floor counts the request prefix, as the trigger does.

    Measured on the conversation alone, the floor sat below the total the moment a restart landed
    near the threshold, so tier 2 re-fired with no new turns.
    """
    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp("progress summary")
    # The prefix alone clears the threshold, so the floor is all that spaces the summarizer calls.
    wf = _wf(
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=summarizer,
            summarize_at_chars=60_000,
        )
    )
    msgs = _big_text_history("TASK: x", blocks=8, block_chars=20_000)
    st = _state()
    prefix = 100_000

    conversation = loop_conversation.Conversation.from_wire(msgs)
    assert wf.parts.compactor is not None
    assert (
        wf.parts.compactor.compact(
            dataclasses.replace(
                loop_prepare.compaction_context(wf, conversation, st, []), prefix_chars=prefix
            )
        )
        is True
    )
    assert summarizer.call.call_count == 1

    # Same conversation, one turn later, nothing added.
    assert (
        wf.parts.compactor.compact(
            dataclasses.replace(
                loop_prepare.compaction_context(wf, conversation, st, []), prefix_chars=prefix
            )
        )
        is False
    )
    assert summarizer.call.call_count == 1


def test_compact_request_forces_a_tier2_restart() -> None:
    """An operator compact.request forces one tier-2 restart at the next boundary, then clears."""
    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp("progress summary")
    pending = {"req": True}
    wf = _wf(
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=summarizer,
            summarize_at_chars=500_000,
        ),
        bridge=operator_bridge.OperatorBridge(
            compact_requested=lambda: "" if pending["req"] else None,
            compact_clear=lambda: pending.__setitem__("req", False),
        ),
    )
    small = _big_text_history("TASK: x", blocks=2, block_chars=100)  # nowhere near tier 2
    assert _compact_via_wire(wf, small) is True
    assert pending["req"] is False  # the marker was consumed
    assert len(small) == 6  # the restart notice and all five messages fit
    # No re-trigger without a fresh request (and still below the threshold).
    assert _compact_via_wire(wf, small) is False


def test_stop_request_ends_the_run_at_the_step_boundary(tmp_path: pathlib.Path) -> None:
    """A stop.request ends the run at the turn boundary in the resumable steer_abort shape."""
    from agent6.sessions import event_log

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.calls += 1
            tid = f"t{self.calls}"
            return provider_types.ProviderResponse(
                text="working",
                tool_uses=({"id": tid, "name": "noop", "input": {}},),
                stop_reason="tool_use",
                input_tokens=1,
                output_tokens=1,
                cache_read_tokens=0,
                cache_write_tokens=0,
                raw={
                    "content": [
                        {"type": "text", "text": "working"},
                        {"type": "tool_use", "id": tid, "name": "noop", "input": {}},
                    ]
                },
            )

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            del name, raw_input
            return tools_results.RawResult({"ok": True})

    provider = ProviderStub()
    pending = {"stop": True}
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
            prompt=types.SimpleNamespace(decompose=False),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=DispatcherStub(),
        events=event_log.EventSink(tmp_path / "logs.jsonl"),
        bridge=operator_bridge.OperatorBridge(
            stop=lambda: ipc.StopRequest(execution="turn") if pending["stop"] else None,
        ),
        max_turns=30,
    )
    harness_env.rebuild(wf, config=_knobs(wf.parts.config, loop_guard_kill_threshold=-1))
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK: x"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="abc1234567890"):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.reason == "steer_abort"  # the resumable stopped shape
    assert "stopped the run after turn 1" in result.summary
    assert provider.calls == 1  # the step completed; no second turn started
    assert pending["stop"] is True


def test_drive_loop_resurfaces_current_task_after_compaction(tmp_path: pathlib.Path) -> None:
    """A tier-2 restart mid-run wipes the focus banner, so the next nudge pass re-surfaces it."""
    import json

    from agent6.sessions import event_log

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.calls += 1
            if self.calls >= 6:
                return _tool_resp("finish_session", {"summary": "done"}, tool_id=f"f{self.calls}")
            big = "y" * 3000  # accumulates each turn so tier-2 fires mid-run
            tid = f"t{self.calls}"
            return provider_types.ProviderResponse(
                text=big,
                tool_uses=({"id": tid, "name": "noop", "input": {}},),
                stop_reason="tool_use",
                input_tokens=1,
                output_tokens=1,
                cache_read_tokens=0,
                cache_write_tokens=0,
                raw={
                    "content": [
                        {"type": "text", "text": big},
                        {"type": "tool_use", "id": tid, "name": "noop", "input": {}},
                    ]
                },
            )

    class SummarizerStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            return _resp("SUMMARY of progress so far")  # no checkoff block

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "finish_session":
                return tools_results.RawResult(
                    {"acknowledged": True, "summary": raw_input.get("summary", "")}
                )
            return tools_results.RawResult({"ok": True})

    events = event_log.EventSink(tmp_path / "logs.jsonl")
    cur = _FakeCurator(
        {
            "root": {"parent_id": None, "status": "in_progress", "title": "review"},
            "a": {"parent_id": "root", "status": "pending", "title": "audit providers"},
        }
    )
    config = types.SimpleNamespace(
        compaction=config_model.Config().compaction,
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(task_stuck_notice_after_turns=20),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
            prompt=types.SimpleNamespace(decompose=False),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=SummarizerStub(),
            drop_at_chars=256_000,
            summarize_at_chars=5_000,
        ),
        events=events,
        curator=cur,  # low so tier-2 fires mid-run
        budget=None,
        max_turns=30,
    )
    harness_env.rebuild(wf, config=_knobs(wf.parts.config, loop_guard_kill_threshold=-1))
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK: review"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="abc1234567890"):
        loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id="root",
            original_task="t",
        )
    event_types = [
        json.loads(line)["type"]
        for line in (tmp_path / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert "compact.summarize.done" in event_types  # tier-2 restart happened
    assert "task.surfaced" in event_types
    # The focus banner re-surfaces AFTER the restart wiped it.
    restart_at = event_types.index("compact.summarize.done")
    assert "task.surfaced" in event_types[restart_at + 1 :]


@pytest.mark.parametrize("replace", [True, False], ids=["replaced", "retired"])
def test_compaction_repeats_the_applied_metric(replace: bool) -> None:
    worker = mock.MagicMock()
    worker.call.return_value = _resp("Finished reading the benchmark.")
    wf = _wf(provider=worker, compaction=compaction_window.CompactionSettings(keep_recent_chars=0))
    wf.metrics.change(directive.parse_metric_spec("minimize -- old"))
    wf.metrics.change(directive.parse_metric_spec("maximize -- new") if replace else None)
    state = _state(system="Original metric: minimize -- old")
    messages = _long_history(4)
    _restart_via_wire(wf, messages, state=state)
    notice = wf.metrics.notice()
    assert notice in messages[0]["content"][0]["text"]
    context = loop_prepare.compaction_context(
        wf, loop_conversation.Conversation.from_wire(messages), state, []
    )
    assert notice in context.endpoint_notice()


def test_summarize_and_restart_falls_back_to_worker_provider() -> None:
    worker = mock.MagicMock()
    worker.call.return_value = _resp("summary text")
    wf = _wf(provider=worker, compaction=compaction_window.CompactionSettings())
    messages = _long_history(4)

    _restart_via_wire(wf, messages)

    assert messages[1:] == _long_history(4)
    assert "summary text" in str(messages[0])
    worker.call.assert_called_once()


def test_summarize_and_restart_keeps_history_on_empty_summary() -> None:
    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp("   ")
    wf = _wf(
        compaction=compaction_window.CompactionSettings(
            summarizer="helper", helper_context_tokens=200000, helper=summarizer
        )
    )
    messages = _long_history(5)
    before = list(messages)

    _restart_via_wire(wf, messages)

    # Empty summary -> message list untouched (fail-safe).
    assert messages == before


def test_summarize_and_restart_rejects_checkoff_without_a_summary() -> None:
    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp(
        '```checkoff\n{"completed_ids": ["01DONE"], "new_tasks": []}\n```'
    )
    curator = mock.MagicMock()
    curator.nodes.return_value = _typed(
        {
            "01ROOT": {"parent_id": None, "status": "in_progress", "title": "review repo"},
            "01DONE": {
                "parent_id": "01ROOT",
                "status": "pending",
                "title": "audit providers",
            },
        }
    )
    wf = _wf(
        compaction=compaction_window.CompactionSettings(
            summarizer="helper", helper_context_tokens=200000, helper=summarizer
        ),
        curator=curator,
    )
    conversation = loop_conversation.Conversation.from_wire(_long_history(5))
    before = conversation.to_wire()

    restarted = compaction_driver.Tiered().summarize_and_restart(
        loop_prepare.compaction_context(wf, conversation, _state(), [])
    )

    assert restarted is False
    assert conversation.to_wire() == before
    curator.update_status.assert_not_called()


def test_summarize_and_restart_keeps_history_on_provider_error() -> None:
    summarizer = mock.MagicMock()
    summarizer.call.side_effect = provider_types.ProviderError("boom")
    wf = _wf(
        compaction=compaction_window.CompactionSettings(
            summarizer="helper", helper_context_tokens=200000, helper=summarizer
        )
    )
    messages = _long_history(5)
    before = list(messages)

    _restart_via_wire(wf, messages)

    assert messages == before


# --- _maybe_handle_steer --------------------------------------------------


def _steer_via_wire(
    wf: loop.Harness, messages: list[dict[str, Any]], *, turn: int, state: Any
) -> str | ipc.StopRequest | None:
    conversation = loop_conversation.Conversation.from_wire(messages)
    try:
        return wf.steering.handle(conversation, turn, state)
    finally:
        messages[:] = conversation.to_wire()


def test_steer_noop_when_not_requested() -> None:
    """steer_requested() returns False -> _maybe_handle_steer is a no-op."""
    wf = _wf()  # default steer_requested = lambda: False
    messages: list[dict[str, Any]] = []
    result = _steer_via_wire(wf, messages, turn=1, state=_state())
    assert result is None
    assert messages == []


def test_steer_injects_instruction() -> None:
    """Requested + non-empty prompt text -> instruction appended to messages."""
    cleared: list[bool] = []
    wf = _wf(
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: True,
            steer_clear=lambda: cleared.append(True),
            steer_prompt=lambda: "focus on perf_takehome.py first",
        ),
    )
    messages: list[dict[str, Any]] = []
    result = _steer_via_wire(wf, messages, turn=3, state=_state())
    assert result is None
    assert cleared == [True], "steer_clear must be called even on success"
    assert len(messages) == 1
    msg = messages[0]
    assert msg["role"] == "user"
    block = msg["content"][0]
    assert block["type"] == "text"
    assert "OPERATOR STEERING" in block["text"]
    assert "focus on perf_takehome.py first" in block["text"]


def test_steer_empty_text_continues_without_inject() -> None:
    """Operator answered blank/whitespace -> continue with no message."""
    cleared: list[bool] = []
    wf = _wf(
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: True,
            steer_clear=lambda: cleared.append(True),
            steer_prompt=lambda: "   ",
        ),
    )
    messages: list[dict[str, Any]] = []
    result = _steer_via_wire(wf, messages, turn=2, state=_state())
    assert result is None
    assert cleared == [True]
    assert messages == []


def test_steer_none_text_continues_without_inject() -> None:
    """Operator EOF'd (None) -> continue with no message."""
    cleared: list[bool] = []
    wf = _wf(
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: True,
            steer_clear=lambda: cleared.append(True),
            steer_prompt=lambda: None,
        ),
    )
    messages: list[dict[str, Any]] = []
    result = _steer_via_wire(wf, messages, turn=2, state=_state())
    assert result is None
    assert cleared == [True]
    assert messages == []


def test_steer_pin_records_and_injects_marked_notice() -> None:
    ev = _EventCapture()
    st = _state()
    wf = _wf(
        events=ev,
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: True,
            steer_clear=lambda: None,
            steer_prompt=lambda: "/pin never touch the schema files",
        ),
    )
    messages: list[dict[str, Any]] = []
    assert _steer_via_wire(wf, messages, turn=3, state=st) is None
    assert st.pins == ["never touch the schema files"]
    block = messages[0]["content"][0]["text"]
    assert "pinned:" in block and "survives context compaction" in block
    assert "never touch the schema files" in block
    added = [e for e in ev.events if e["type"] == "pin.added"]
    assert added and added[-1]["text"] == "never touch the schema files"
    assert added[-1]["count"] == 1


def test_steer_pin_over_cap_delivers_as_ordinary_steer() -> None:
    """A pin past the total cap still reaches the model now as a plain steer.

    Only the survives-compaction durability is refused, loudly.
    """
    ev = _EventCapture()
    st = _state(pins=["x" * (operator_bridge.PINS_MAX_CHARS - 10)])
    wf = _wf(
        events=ev,
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: True,
            steer_clear=lambda: None,
            steer_prompt=lambda: "/pin " + "y" * 100,
        ),
    )
    messages: list[dict[str, Any]] = []
    assert _steer_via_wire(wf, messages, turn=3, state=st) is None
    assert len(st.pins) == 1  # the oversized pin was NOT recorded
    text = messages[0]["content"][0]["text"]
    assert "OPERATOR STEERING" in text and "y" * 100 in text
    assert f"not pinned: it would pass the {operator_bridge.PINS_MAX_CHARS}-char pin cap" in text
    assert "PINNED" not in text
    refused = [e for e in ev.events if e["type"] == "directive.refused"]
    assert refused and (refused[-1]["kind"], refused[-1]["error"]) == (
        "pin",
        f"over the {operator_bridge.PINS_MAX_CHARS}-char pin cap; sent as an ordinary instruction",
    )


def test_steer_bare_pin_answers_with_feedback() -> None:
    st = _state()
    wf = _wf(
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: True, steer_clear=lambda: None, steer_prompt=lambda: "/pin   "
        ),
    )
    messages: list[dict[str, Any]] = []
    assert _steer_via_wire(wf, messages, turn=1, state=st) is None
    assert st.pins == []
    assert messages and "nothing pinned" in messages[0]["content"][0]["text"]


@pytest.mark.parametrize("typed", ["abort", "ABORT", "Abort"])
def test_abort_requests_a_stop(tmp_path: pathlib.Path, typed: str) -> None:
    """The operator's abort is case insensitive and cannot become an instruction."""
    process.write_worker_pid(tmp_path, os.getpid(), "turn")
    assert ipc_steer.submit_steer(tmp_path, typed)
    assert ipc.worker_stop(tmp_path)() == ipc.StopRequest(execution="turn", now=True)
    assert not ipc_steer.steer_answer_written(tmp_path)


def test_steer_detach_signal() -> None:
    """Operator chose 'detach' -> returns 'detach' (the caller backgrounds the run)."""
    cleared: list[bool] = []
    wf = _wf(
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: True,
            steer_clear=lambda: cleared.append(True),
            steer_prompt=lambda: "detach",
        ),
    )
    messages: list[dict[str, Any]] = []
    result = _steer_via_wire(wf, messages, turn=4, state=_state())
    assert result == "detach"
    assert cleared == [True]
    assert messages == [], "detach must not inject a message"


def test_steer_clear_called_even_when_prompt_raises() -> None:
    """A misbehaving steer_prompt must not leave the flag set."""
    cleared: list[bool] = []

    def boom() -> str | None:
        raise RuntimeError("input EOF")

    wf = _wf(
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: True,
            steer_clear=lambda: cleared.append(True),
            steer_prompt=boom,
        ),
    )
    messages: list[dict[str, Any]] = []
    with pytest.raises(RuntimeError, match="input EOF"):
        _steer_via_wire(wf, messages, turn=1, state=_state())
    assert cleared == [True], "finally must run steer_clear even on prompt failure"


# --- resume: snapshot save/load and resume() behaviour ------------


def test_save_resume_snapshot_noop_when_path_unset(tmp_path: pathlib.Path) -> None:
    """resume_state_path=None -> no file written, no exception."""
    wf = _wf()
    loop_resume.save_resume_snapshot(
        wf,
        _state(system="s", tool_calls=0, root_task_id=None),
        [],
        next_turn=1,
    )
    # tmp_path should still be empty.
    assert list(tmp_path.iterdir()) == []


def test_save_and_load_run_snapshot_round_trip(tmp_path: pathlib.Path) -> None:
    """Snapshot written by save_resume_snapshot loads back identically."""
    snap_path = tmp_path / "loop_state.json"
    wf = _wf(resume_state_path=snap_path)
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "hi back"}]},
    ]
    loop_resume.save_resume_snapshot(
        wf,
        _state(tool_calls=3, observed=harness_env.OBSERVED, root_task_id="task-abc"),
        msgs,
        next_turn=7,
    )
    assert snap_path.is_file()
    loaded = loop_snapshot.load_session_snapshot(snap_path)
    assert loaded.observed == harness_env.OBSERVED
    assert loaded.messages == msgs
    assert loaded.tool_calls == 3
    assert loaded.next_turn == 7
    assert loaded.root_task_id == "task-abc"


def test_save_resume_snapshot_atomic_no_partial_tmp(tmp_path: pathlib.Path) -> None:
    """After save, no .tmp file remains: snapshot, checkpoint and objects are written atomically."""
    snap_path = tmp_path / "loop_state.json"
    wf = _wf(resume_state_path=snap_path)
    loop_resume.save_resume_snapshot(
        wf,
        _state(system="s", tool_calls=0, root_task_id=None),
        [],
        next_turn=1,
        write_checkpoint=True,
    )
    assert snap_path.is_file()
    # The per-turn checkpoint lands under checkpoints/ and its values under objects/; no .tmp.
    assert (tmp_path / "checkpoints" / "0001.json").is_file()
    leftovers = sorted(p.name for p in tmp_path.iterdir() if p.name != snap_path.name)
    assert leftovers == ["checkpoints", "objects"], f"unexpected leftover files: {leftovers}"
    cp_leftovers = [p.name for p in (tmp_path / "checkpoints").iterdir()]
    assert cp_leftovers == ["0001.json"], f"unexpected checkpoint leftovers: {cp_leftovers}"
    assert all(p.suffix == ".json" for p in (tmp_path / "objects").iterdir())


def test_save_resume_snapshot_uses_durable_atomic_writer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume state must go through the durable writer, not plain write_text."""
    writes: list[pathlib.Path] = []

    def _fake_atomic_write(path: pathlib.Path, data: str | bytes) -> None:
        writes.append(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            path.write_text(data, encoding="utf-8")

    monkeypatch.setattr("agent6.portable.atomic_write", _fake_atomic_write)
    snap_path = tmp_path / "loop_state.json"
    wf = _wf(resume_state_path=snap_path)

    loop_resume.save_resume_snapshot(
        wf,
        _state(system="s", tool_calls=0, root_task_id=None),
        [],
        next_turn=9,
        write_checkpoint=True,
    )

    # The checkpoint's objects first, then the checkpoint, then the latest pointer.
    assert writes[-2:] == [tmp_path / "checkpoints" / "0009.json", snap_path]
    assert writes[:-2] and all(p.parent == tmp_path / "objects" for p in writes[:-2])


def test_load_run_snapshot_rejects_version_mismatch(tmp_path: pathlib.Path) -> None:
    """A snapshot with a wrong version must raise ValueError."""
    import json

    snap_path = tmp_path / "loop_state.json"
    snap_path.write_text(
        json.dumps(
            {
                "version": 999,
                "system": "s",
                "messages": [],
                "tool_calls": 0,
                "next_turn": 1,
                "root_task_id": None,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=f"is version 999, not {loop_snapshot.SNAPSHOT_VERSION}"):
        loop_snapshot.load_session_snapshot(snap_path)


def test_resume_raises_when_path_unset() -> None:
    """resume() with resume_state_path=None must raise ResumeError."""
    wf = _wf()
    with pytest.raises(loop_snapshot.ResumeError, match="resume_state_path"):
        wf.resume()


def test_resume_raises_on_missing_snapshot(tmp_path: pathlib.Path) -> None:
    """resume() with a nonexistent snapshot file must raise ResumeError."""
    wf = _wf(resume_state_path=tmp_path / "nope.json")
    with pytest.raises(loop_snapshot.ResumeError, match="failed to load"):
        wf.resume()


def test_a_commands_disabled_resume_keeps_the_withheld_gate_correction_pending(
    tmp_path: pathlib.Path,
) -> None:
    """Resumed under run_commands = "deny", the notice could not go out and the flag was saved off.

    A later resume with commands back never told the model the gate was available again.
    """
    import json

    snap_path = tmp_path / "loop_state.json"
    snap_path.write_text(
        f'{{"version": {loop_snapshot.SNAPSHOT_VERSION}, "observed": null, '
        '"messages": [{"role": "user", '
        '"content": [{"type": "text", "text": "go"}]}], "tool_calls": 2, '
        '"next_turn": 5, "root_task_id": null, "original_task": "go", '
        '"verify_command": ["true"], "verify_withheld": true}',
        encoding="utf-8",
    )
    provider = mock.MagicMock()
    provider.call.return_value = _resp("all done")
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", operator_wait_s=0.0
    )
    dispatcher.set_run_root_node_id = mock.MagicMock()
    dispatcher.command_policy.return_value = "deny"
    wf = _wf(provider=provider, dispatcher=dispatcher, resume_state_path=snap_path)
    wf.parts.config.harness.verify.command = ("true",)
    harness_env.rebuild(wf)
    wf.resume()
    assert json.loads(snap_path.read_text(encoding="utf-8"))["verify_withheld"] is True


@pytest.mark.parametrize("steer", ["", "write docs", "x" * 240], ids=["empty", "short", "long"])
def test_resume_drives_loop_from_snapshot(tmp_path: pathlib.Path, steer: str) -> None:
    """resume() loads snapshot, calls provider once, finishes via silent_finish."""
    import json

    from agent6.sessions import event_log

    snap_path = tmp_path / "loop_state.json"
    # The snapshot as a prior run left it: turn 4 done, turn 5 about to start.
    snap_path.write_text(
        f'{{"version": {loop_snapshot.SNAPSHOT_VERSION}, "observed": null, '
        '"messages": [{"role": "user", '
        '"content": [{"type": "text", "text": "go"}]}], "tool_calls": 2, '
        '"next_turn": 5, "root_task_id": null, "original_task": "go", '
        '"verify_command": []}',
        encoding="utf-8",
    )
    seeded_mtime_ns = snap_path.stat().st_mtime_ns

    provider = mock.MagicMock()
    provider.call.return_value = _resp("all done")  # no tool_uses -> silent_finish

    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.set_run_root_node_id = mock.MagicMock()

    wf = _wf(
        provider=provider,
        dispatcher=dispatcher,
        resume_state_path=snap_path,
        events=event_log.EventSink(tmp_path / "logs.jsonl"),
    )
    result = wf.resume(steer=steer)
    start = json.loads((tmp_path / "logs.jsonl").read_text().splitlines()[0])
    assert start["type"] == "session.resume"
    assert start["steer"] == steer
    assert start["user_task"] == "go"

    assert result.completed is True
    assert result.reason == "silent_finish"
    assert result.turns == 5, "must resume at snapshot's next_turn"
    assert result.tool_calls == 2, "must carry forward snapshot's tool_calls"
    # The pre-call save REWROTE the seeded snapshot (not merely left it there).
    assert snap_path.stat().st_mtime_ns > seeded_mtime_ns


def test_resume_restores_root_task_id_on_dispatcher(tmp_path: pathlib.Path) -> None:
    """A non-null root_task_id in the snapshot must be re-set on dispatcher."""
    snap_path = tmp_path / "loop_state.json"
    snap_path.write_text(
        f'{{"version": {loop_snapshot.SNAPSHOT_VERSION}, "observed": null, '
        '"messages": [{"role": "user", '
        '"content": [{"type": "text", "text": "go"}]}], "tool_calls": 0, '
        '"next_turn": 1, "root_task_id": "task-xyz", "original_task": "go", '
        '"verify_command": []}',
        encoding="utf-8",
    )
    provider = mock.MagicMock()
    provider.call.return_value = _resp("done")
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    wf = _wf(provider=provider, dispatcher=dispatcher, resume_state_path=snap_path)
    wf.resume()
    dispatcher.set_run_root_node_id.assert_called_once_with("task-xyz")


# --- crash-and-resume: snapshot survives a provider crash mid-run ---


def test_crash_mid_run_then_resume_continues_from_snapshot(tmp_path: pathlib.Path) -> None:
    """A snapshot is written before each LLM call, so a crash mid-loop resumes at that turn.

    A fake provider raises on the first call; a fresh one on resume drives the loop to a clean
    finish.
    """
    import subprocess

    # Real git repo so load_repo_summary() succeeds.
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "x.txt").write_text("hi\n")
    subprocess.run(["git", "add", "x.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    snap_path = repo / "loop_state.json"

    # First "process": crash on the first LLM call.
    crashing_provider = mock.MagicMock()
    crashing_provider.call.side_effect = provider_types.ProviderError(
        "simulated network drop / SIGKILL window"
    )
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.set_run_root_node_id = mock.MagicMock()
    wf1 = _wf(
        root=repo,
        provider=crashing_provider,
        dispatcher=dispatcher,
        resume_state_path=snap_path,
        call=provider_call.CallSettings(
            retry_count=0, retry_delay_s=0.01
        ),  # don't mask the crash with a retry
    )
    # The first run ends with provider_error; the pre-call snapshot makes that turn resumable.
    result1 = wf1.run("do a thing")
    assert result1.completed is False
    assert result1.reason == "provider_error"

    # Snapshot must exist after the crash and be loadable.
    assert snap_path.is_file(), "snapshot must be written before every LLM call"

    snap = loop_snapshot.load_session_snapshot(snap_path)
    # The user's task message survived in the snapshot.
    user_text = "".join(
        block.get("text", "")
        for msg in snap.messages
        if msg["role"] == "user"
        for block in msg["content"]
        if isinstance(block, dict) and block.get("type") == "text"
    )
    assert "do a thing" in user_text, "user task message must be preserved in the snapshot"

    # Second "process": new provider, drives to silent_finish.
    fresh_provider = mock.MagicMock()
    fresh_provider.call.return_value = _resp("done now")
    wf2 = _wf(
        root=repo,
        provider=fresh_provider,
        dispatcher=dispatcher,
        resume_state_path=snap_path,
    )
    result = wf2.resume()
    assert result.completed is True
    assert result.reason == "silent_finish"


# Tier-2 summarize-and-restart, driven past compact_summarize_at_chars.


def _ctx_chars(messages: list[dict[str, Any]]) -> int:
    return compaction_window.context_chars(loop_conversation.Conversation.from_wire(messages))


def _big_text_history(task: str, *, blocks: int, block_chars: int) -> list[dict[str, Any]]:
    # Assistant text accumulates and tier-1 never elides it, so it is what tier-2 must catch.
    big = "x" * block_chars
    msgs: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": task}]}]
    for _ in range(blocks):
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": big}]})
        msgs.append({"role": "user", "content": [{"type": "text", "text": "keep going"}]})
    return msgs


def test_tier2_summarize_fires_and_restarts_past_threshold(tmp_path: pathlib.Path) -> None:
    class SummarizerStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.calls += 1
            return _resp("PROGRESS SUMMARY: explored modules, applied 3 patches.")

    summ = SummarizerStub()
    wf = _wf(
        root=tmp_path,
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=summ,
            drop_at_chars=256_000,
            summarize_at_chars=500_000,
        ),
    )
    messages = _big_text_history("TASK: optimize the kernel", blocks=8, block_chars=100_000)
    assert _ctx_chars(messages) > 500_000  # over the tier-2 threshold

    _compact_via_wire(wf, messages)

    assert summ.calls == 1  # tier-2 summarizer ran
    assert len(messages) == 4
    assert "PROGRESS SUMMARY" in messages[0]["content"][0]["text"]
    assert messages[1]["content"][0]["text"] == "keep going"
    assert messages[2]["content"][0]["text"] == "x" * 100_000
    assert messages[3]["content"][0]["text"] == "keep going"
    assert _ctx_chars(messages) < 500_000  # context actually shrank


def test_tier2_summarize_failsafe_keeps_context_on_empty_summary(tmp_path: pathlib.Path) -> None:
    class EmptySummarizer:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            return _resp("")  # empty -> fail-safe: keep the (tier-1-elided) context

    wf = _wf(
        root=tmp_path,
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=EmptySummarizer(),
            summarize_at_chars=500_000,
        ),
    )
    messages = _big_text_history("TASK", blocks=8, block_chars=100_000)
    n_before = len(messages)

    _compact_via_wire(wf, messages)

    assert len(messages) == n_before  # unchanged; the run continues on tier-1 elision


def test_drive_loop_summarizes_midrun_then_completes(tmp_path: pathlib.Path) -> None:
    import json

    from agent6.sessions import event_log

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.calls += 1
            if self.calls >= 6:
                return _tool_resp("finish_session", {"summary": "done"}, tool_id=f"f{self.calls}")
            # Large assistant text accumulates each turn; tier-1 can't elide it.
            big = "y" * 3000
            tid = f"t{self.calls}"
            return provider_types.ProviderResponse(
                text=big,
                tool_uses=({"id": tid, "name": "noop", "input": {}},),
                stop_reason="tool_use",
                input_tokens=1,
                output_tokens=1,
                cache_read_tokens=0,
                cache_write_tokens=0,
                raw={
                    "content": [
                        {"type": "text", "text": big},
                        {"type": "tool_use", "id": tid, "name": "noop", "input": {}},
                    ]
                },
            )

    class SummarizerStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.calls += 1
            return _resp("SUMMARY of progress so far")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "finish_session":
                return tools_results.RawResult(
                    {"acknowledged": True, "summary": raw_input.get("summary", "")}
                )
            return tools_results.RawResult({"ok": True})

    events = event_log.EventSink(tmp_path / "logs.jsonl")
    summ = SummarizerStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
            prompt=types.SimpleNamespace(decompose=False),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=summ,
            drop_at_chars=256_000,
            summarize_at_chars=5_000,
        ),
        events=events,  # low so it fires mid-run
        budget=None,
        max_turns=30,
    )
    harness_env.rebuild(wf, config=_knobs(wf.parts.config, loop_guard_kill_threshold=-1))
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK: optimize"}]}]

    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="abc1234567890"):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )

    assert result.completed is True
    assert result.reason == "finish_session"
    assert summ.calls >= 1  # tier-2 fired mid-run
    event_types = [
        json.loads(line)["type"]
        for line in (tmp_path / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert "compact.summarize.done" in event_types  # summarize-and-restart happened cleanly


def test_pass_pending_root_tasks_passes_only_pending_roots() -> None:
    """`loop_finish.pass_pending_root_tasks` passes only pending and in-progress roots.

    A finish_session-only ask or run then reads N/N, not 0/1.
    """

    class _FakeClient:
        def __init__(self, nodes: dict[str, dict[str, Any]]) -> None:
            self._nodes = nodes
            self.passed: list[str] = []

        def nodes(self) -> dict[str, Any]:
            return _typed(self._nodes)

        def cursor(self) -> str | None:
            return None

        def update_status(self, intent: Any) -> None:
            self.passed.append(intent.id)
            self._nodes[intent.id]["status"] = intent.new_status

    nodes: dict[str, dict[str, Any]] = {
        "root1": {"parent_id": None, "status": "pending"},
        "root2": {"parent_id": None, "status": "passed"},  # already done -> skip
        "child": {"parent_id": "root1", "status": "pending"},  # not a root -> skip
        "root3": {"parent_id": None, "status": "in_progress"},
        "root4": {"parent_id": None, "status": "failed"},  # failed -> leave honest
    }
    fake = _FakeClient(nodes)
    wf = _wf(curator=fake)
    loop_finish.pass_pending_root_tasks(wf)
    assert set(fake.passed) == {"root1", "root3"}


def test_pass_pending_root_tasks_noop_without_curator() -> None:
    """No curator wired (e.g. ask without a DAG) -> the auto-pass is a no-op."""
    wf = _wf(curator=None)
    loop_finish.pass_pending_root_tasks(wf)  # must not raise


def test_drive_loop_gateless_run_is_nudged_after_commit(tmp_path: pathlib.Path) -> None:
    """A gateless run is nudged once an edit is committed and the worker goes idle."""

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.nudges = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if '<harness topic="settled">' in _turn_input(kwargs["messages"]):
                self.nudges += 1
            if self.calls == 1:
                # an edit -> gateless auto-commit -> seeds gateless_ever_edited
                return _tool_resp("apply_edit", {"path": "x", "edits": []}, tool_id="e1")
            # then spin on reads (no edit, no commit, no command)
            return _tool_resp("read_file", {"path": f"f{self.calls}.txt"}, tool_id=f"c{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            return tools_results.ExecResult(
                returncode=0, stdout="ok", stderr="", duration_s=0.1, exec_failed=False
            )

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(settled_notice_after_turns=3),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=30,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\ndo it"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert provider.nudges == 1
    assert result.reason == "max_turns"


def test_resume_snapshot_carries_verify_command(tmp_path: pathlib.Path) -> None:
    """The snapshot stores the gate the execution ran, so a resume can announce another one.

    A gateless run stores [] and loads back as ().
    """
    snap = tmp_path / "loop_state.json"
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("pytest", "-q"),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(resume_state_path=snap, config=config)
    loop_resume.save_resume_snapshot(
        wf,
        _state(system="s", tool_calls=0, root_task_id=None),
        [],
        next_turn=1,
    )
    assert loop_snapshot.load_session_snapshot(snap).verify_command == ("pytest", "-q")

    config.harness.verify.command = ()  # gateless run -> stored as [] -> loads as ()
    wf = _wf(resume_state_path=snap, config=config)
    loop_resume.save_resume_snapshot(
        wf,
        _state(system="s", tool_calls=0, root_task_id=None),
        [],
        next_turn=1,
    )
    assert loop_snapshot.load_session_snapshot(snap).verify_command == ()


def test_provider_error_hint_for_auth_and_quota() -> None:
    assert "agent6 connect" in provider_call.provider_error_hint(401)
    assert "agent6 connect" in provider_call.provider_error_hint(403)
    # The failing provider's own config key, when the wrapper stamped it.
    assert "[providers.openrouter]'s credential" in provider_call.provider_error_hint(
        401, "openrouter"
    )
    assert "[providers.<name>]'s credential" in provider_call.provider_error_hint(401)
    assert "credits" in provider_call.provider_error_hint(402).lower()
    # Transient / unknown statuses get no hint (don't mislead).
    assert provider_call.provider_error_hint(429) == ""
    assert provider_call.provider_error_hint(500) == ""
    assert provider_call.provider_error_hint(None) == ""


def test_save_resume_snapshot_degrades_on_unwritable_state_dir(tmp_path: pathlib.Path) -> None:
    # A read-only state dir disables resume but must not abort the run: mkdir raises OSError.
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    snap = blocker / "loop_state.json"  # parent "blocker" is a file -> mkdir fails
    logs: list[str] = []
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
        ),
    )
    wf = _wf(resume_state_path=snap, config=config, logger=logs.append)
    # Must not raise, twice (the second call must not re-warn).
    for _ in range(2):
        loop_resume.save_resume_snapshot(
            wf,
            _state(system="s", tool_calls=0, root_task_id=None),
            [],
            next_turn=1,
        )
    warnings = [m for m in logs if "could not persist resume snapshot" in m]
    assert len(warnings) == 1, "warn exactly once, then stay quiet"
    assert not snap.exists()


def test_run_result_docstring_enumerates_every_loop_reason() -> None:
    # The reason glossary drifted to omit five reasons; pinned to the literals the loop constructs.
    import ast
    import inspect

    reasons: set[str] = set()
    modules = (guards, loop_drive, loop_finish, loop_prepare, loop_tools)
    source = "\n".join(inspect.getsource(module) for module in modules)
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if called not in ("SessionResult", "End"):
            continue
        literal = [*node.args[:1], *(kw.value for kw in node.keywords if kw.arg == "reason")]
        for value in literal:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                reasons.add(value.value)
    # The two finish kinds reach End through finish_gates.finish_reason, not as literals.
    reasons |= {"finish_session", "finish_planning"}
    assert reasons >= {
        "loop_guard_killed",
        "verify_command_unexecutable",
        "interactive_stop",
        "finish_planning",
    }  # four the docstring omitted
    doc = loop_snapshot.SessionResult.__doc__ or ""
    undocumented = {r for r in reasons if r not in doc}
    assert not undocumented, f"SessionResult docstring omits reasons: {sorted(undocumented)}"


def test_question_nudge_then_accept(tmp_path: pathlib.Path) -> None:
    """A later prose question can end the run after the one notice."""
    from agent6.harness import nudges

    class ProviderStub:
        def __init__(self) -> None:
            self.turns = 0
            self.saw_nudge = False

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.turns += 1
            # After the nudge, the turn's input carries _QUESTION_NUDGE.
            if nudges.QUESTION_NUDGE in _turn_input(kwargs["messages"]):
                self.saw_nudge = True
                return _tool_resp("ask_user", {"questions": [{"question": "A?"}]}, tool_id="q1")
            if self.turns == 1:
                return _resp("Which theme should I add?")  # prose question, no tool
            return _resp("Anything else you want?")  # would-be second question

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "ask_user":
                return tools_results.RawResult({"answers": ["dracula"]})
            raise AssertionError(f"unexpected tool: {name}")

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=10,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nadd a theme"}]}]
    result = loop_drive.drive_loop(
        wf,
        system="s",
        conversation=loop_conversation.Conversation.from_wire(messages),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )
    # Turn 3 asked again, but the one-shot nudge is spent, so it silently finished.
    assert provider.saw_nudge
    assert result.reason == "silent_finish"


def test_ends_with_question_detection() -> None:
    from agent6.harness import nudges

    assert nudges.ends_with_question("I found two options.\nWhich do you prefer?")
    assert not nudges.ends_with_question("Done. All tests pass.")
    assert not nudges.ends_with_question("")
    # Decoration after the '?' closes a question, and so do at most four option lines.
    assert nudges.ends_with_question("Should I proceed? (y/n)")
    assert nudges.ends_with_question("**Which one?**")
    assert nudges.ends_with_question("Which shape do you want?\n1. the modal\n2) the inline row")
    assert nudges.ends_with_question("Keep or drop?\n- keep\n- drop")
    assert nudges.ends_with_question("Which?" + "\n- one" * 4)
    assert not nudges.ends_with_question("Which?" + "\n- one" * 5)
    assert not nudges.ends_with_question("Which one?\nI went with the modal. Done.")
    assert not nudges.ends_with_question("Options considered?\nA long explanation follows here.")
    assert nudges.ends_with_question("Should I proceed?  ")  # trailing space tolerated


def test_drive_loop_no_progress_rearms_after_a_pass_or_a_different_failure(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., tools_dispatch.ToolDispatcher]
) -> None:
    """A new line number preserves the streak. A pass or a new assertion starts it over."""
    first = "AssertionError: want 3 got 2"
    second = "AssertionError: want 5 got 1"
    attempts: list[tools_results.ExecResult] = []
    replies: list[provider_types.ProviderResponse] = []
    # The second edit splits a streak without breaking it or reaching the identical-call stop.
    for old, new, errors in (
        ("x", "y", [first] * 4 + [""] + [first] * 3),
        ("y", "z", [first] + [second] * 8),
    ):
        edit = {"path": "a.txt", "old_string": old, "new_string": new}
        replies.append(_tool_resp("apply_edit", edit, tool_id=f"edit-{new}"))
        for error in errors:
            number = len(attempts) + 1
            replies.append(_tool_resp("run_verify_command", tool_id=f"v{number}"))
            attempts.append(
                tools_results.ExecResult(
                    returncode=1 if error else 0,
                    stdout="",
                    stderr=f'File "t.py", line {number}\n{error}' if error else "",
                    duration_s=0.1,
                    exec_failed=False,
                )
            )
    replies.append(_tool_resp("finish_session", {"summary": "stuck"}, tool_id="finish"))
    provider = mock.MagicMock()
    provider.call.side_effect = replies
    wf, _ = test_verification_evidence._gate_harness(
        tmp_path, build_dispatcher, provider, {"command": ["pytest"]}
    )
    with mock.patch.object(command_tools, "run_argv_in_jail", side_effect=attempts):
        result = wf.run("Edit a.txt and check the tree.")
    assert result.completed
    received: list[tuple[str, str]] = []
    for call in provider.call.call_args_list[1:]:
        check, *texts = call.kwargs["messages"][-2]["content"]  # before the budget line
        for block in texts:
            if block["text"].startswith('<harness topic="verify">'):
                received.append((check["tool_use_id"], block["text"]))
    fourth = (
        '<harness topic="verify">Four consecutive verify failures have the same error signature.'
        "</harness>"
    )
    seventh = (
        '<harness topic="verify">Seven consecutive verify failures have the same error signature. '
        "The no_progress stop applies at ten consecutive failures with that signature.</harness>"
    )
    assert received == [("v4", fourth), ("v9", fourth), ("v13", fourth), ("v16", seventh)]


def test_drive_loop_no_progress_silent_when_failures_differ(tmp_path: pathlib.Path) -> None:
    """Distinct failure signatures draw no verify notices."""

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.nudges = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if '<harness topic="verify">' in _turn_input(kwargs["messages"]):
                self.nudges += 1
            if self.calls >= 20:
                return _tool_resp("finish_session", {"summary": "done"}, tool_id="f")
            return _tool_resp("run_verify_command", tool_id=f"v{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.verifies = 0

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "run_verify_command":
                self.verifies += 1
                return tools_results.ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=f"AssertionError: case {self.verifies} failed",
                    duration_s=0.1,
                    exec_failed=False,
                )
            return tools_results.RawResult({"ok": True})

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=30,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nfix"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert provider.nudges == 0


def test_verify_failure_signature_normalizes_cosmetics() -> None:
    from agent6.harness import nudges

    a = nudges.verify_failure_signature("", 'File "t.py", line 41\nAssertionError: want 3 got 2')
    b = nudges.verify_failure_signature("", 'File "t.py", line 97\nAssertionError: want 3 got 2')
    c = nudges.verify_failure_signature("", 'File "t.py", line 41\nAssertionError: want 5 got 1')
    assert a == b
    assert a != c
    d = nudges.verify_failure_signature("ran in 3.21s at 0x7f01ab", "")
    e = nudges.verify_failure_signature("ran in 0.07s at 0x9921cd", "")
    assert d == e


def test_drive_loop_no_progress_stops_after_unheeded_interventions(tmp_path: pathlib.Path) -> None:
    """Ten identical failures with both nudges delivered end the run as no_progress."""

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if self.calls % 2 == 1:
                return _tool_resp(
                    "apply_edit",
                    {"path": "f.py", "edits": [{"old_string": "a", "new_string": "b"}]},
                    tool_id=f"e{self.calls}",
                )
            return _tool_resp("run_verify_command", tool_id=f"v{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=1,
                    stdout="",
                    stderr="AssertionError: want 3 got 2",
                    duration_s=0.1,
                    exec_failed=False,
                )
            if name == "apply_edit":
                return tools_results.RawResult({"applied": True, "path": "f.py"})
            return tools_results.RawResult({"ok": True})

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=60,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nfix"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.completed is False
    assert result.reason == "no_progress"
    assert result.turns == 20  # Ten edit and verify pairs.


def test_drive_loop_silent_finish_on_untouched_tree_is_nudged(tmp_path: pathlib.Path) -> None:
    """A prose-only turn before any edit or green verify is a stall, not an implicit finish.

    Two nudges steer back to the tools; a third prose turn is honoured as silent_finish.
    """
    from agent6.harness import nudges

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.nudges = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if nudges.SILENT_NO_WORK_NUDGE[:22] in _turn_input(kwargs["messages"]):
                self.nudges += 1
            return _resp("Here is my analysis of the problem.")

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        max_turns=10,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nfix"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert provider.nudges == 2
    assert result.reason == "silent_finish"
    assert result.completed is True


def test_drive_loop_silent_finish_after_real_work_is_honored(tmp_path: pathlib.Path) -> None:
    """A prose wrap-up after an edit is the normal implicit finish; the no-work gate lets it by."""
    from agent6.harness import nudges

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.nudges = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if nudges.SILENT_NO_WORK_NUDGE[:22] in _turn_input(kwargs["messages"]):
                self.nudges += 1
            if self.calls == 1:
                return _tool_resp(
                    "apply_edit",
                    {"path": "f.py", "edits": [{"old_string": "a", "new_string": "b"}]},
                    tool_id="e1",
                )
            return _resp("Done: applied the fix.")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            return tools_results.RawResult({"applied": True, "path": "f.py"})

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=10,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nfix"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert provider.nudges == 0
    assert result.reason == "silent_finish"


def test_drive_loop_no_progress_defers_to_metric_runs(tmp_path: pathlib.Path) -> None:
    """On a metric run repeated identical verify failures are search; no no-progress stop."""

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.nudges = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if '<harness topic="verify">' in _turn_input(kwargs["messages"]):
                self.nudges += 1
            if self.calls >= 18:
                return _tool_resp("finish_session", {"summary": "done"}, tool_id="f")
            if self.calls % 2 == 1:
                return _tool_resp(
                    "apply_edit",
                    {"path": "f.py", "edits": [{"old_string": "a", "new_string": "b"}]},
                    tool_id=f"e{self.calls}",
                )
            return _tool_resp("run_verify_command", tool_id=f"v{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=1,
                    stdout="",
                    stderr="AssertionError: want 3 got 2",
                    duration_s=0.1,
                    exec_failed=False,
                )
            if name == "apply_edit":
                return tools_results.RawResult({"applied": True, "path": "f.py"})
            if name == "run_metric_command":
                # Each editing turn is checkpointed, and a checkpoint samples the metric.
                return tools_results.MetricResult(
                    returncode=0,
                    stdout="3",
                    stderr="",
                    duration_s=0.1,
                    exec_failed=False,
                    score=3.0,
                )
            return tools_results.RawResult({"ok": True})

    provider = ProviderStub()
    # metric configured -> this is an optimization run
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=40,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert provider.nudges == 0
    assert result.reason != "no_progress"


@pytest.mark.parametrize("endpoint", [False, True])
def test_drive_loop_leaves_result_deduplication_to_its_compactor(
    tmp_path: pathlib.Path, endpoint: bool
) -> None:
    """Only local clearing stubs unchanged reads, never changed results or polls."""
    from agent6.providers import provider_types

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if self.calls <= 4:
                return _tool_resp("read_file", {"path": "big.py"}, tool_id=f"r{self.calls}")
            if self.calls <= 6:
                return _tool_resp("read_background", {"id": "bg-1"}, tool_id=f"p{self.calls}")
            return _tool_resp("finish_session", {"summary": "done"}, tool_id="f")

    big = "界" * 4000
    original = {"content": big, "size": len(big)}
    changed = {"content": "文" * 4000, "size": len(big)}
    reads = iter((original, original, original, changed))
    poll = {"output": big}

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "read_file":
                return tools_results.RawResult(next(reads))
            if name == "read_background":
                return tools_results.RawResult(poll)
            return tools_results.RawResult({"ok": True})

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        compaction=compaction_window.CompactionSettings(
            endpoint=provider_types.EndpointCompaction(endpoint, endpoint)
        ),
        max_turns=10,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nread"}]}]
    conversation = loop_conversation.Conversation.from_wire(messages)
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        loop_drive.drive_loop(
            wf,
            system="s",
            conversation=conversation,
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    served = {
        block["tool_use_id"]: block["content"]
        for message in conversation.to_wire()
        if message["role"] == "user"
        for block in message["content"]
        if block["type"] == "tool_result"
    }
    assert json.loads(served["r1"]) == original
    assert json.loads(served["r4"]) == changed
    assert json.loads(served["p5"]) == json.loads(served["p6"]) == poll
    stub = {
        "repeated": (
            "The previous identical read_file call returned the same result "
            f"({len(served['r1'].encode())} bytes elided)."
            " Full text not saved: no session folder."
        )
    }
    assert json.loads(served["r2"]) == json.loads(served["r3"]) == (original if endpoint else stub)


def test_drive_loop_tool_error_ladder_nudges_then_stops(tmp_path: pathlib.Path) -> None:
    """A call failing with the same error is nudged, escalated, then stopped as tool_error_stuck."""
    from agent6.harness import nudges

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.nudges = 0
            self.escs = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            last = _turn_input(kwargs["messages"])
            if nudges.TOOL_ERROR_NUDGE[:26] in last:
                assert self.calls - 1 == nudges.TOOL_ERROR_NUDGE_AFTER == 3
                assert "The last three tool calls failed with the same error" in last
                assert nudges.TOOL_ERROR_STOP_AFTER == 8 and "ends at the eighth in a row" in last
                self.nudges += 1
            if nudges.TOOL_ERROR_ESCALATION[:26] in last:
                self.escs += 1
            # The same tool with a runaway arg each time: same error signature, different args.
            return _tool_resp("read_file", {"path": "x/" * self.calls}, tool_id=f"g{self.calls}")

    from agent6.tools import tool_errors

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            raise tool_errors.ToolError(
                "read_file: the arguments were not valid JSON. Resend the call."
            )

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=40,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nsearch"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert provider.nudges == 1
    assert provider.escs == 1
    assert result.reason == "tool_error_stuck"
    assert result.completed is False
    assert result.turns < 20


def test_drive_loop_denial_streak_gets_policy_nudge_not_malformed(tmp_path: pathlib.Path) -> None:
    """A streak of policy refusals is nudged as refused, never as malformed.

    A stale binary a real exec failure recorded first is not resurfaced by what is pure policy.
    """
    from agent6.harness import nudges
    from agent6.tools import tool_errors

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.denial_nudges = 0
            self.malformed_nudges = 0
            self.reach_notes = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            last = _turn_input(kwargs["messages"])
            if nudges.TOOL_DENIED_NUDGE[:30] in last:
                self.denial_nudges += 1
            if nudges.TOOL_ERROR_NUDGE[:26] in last:
                self.malformed_nudges += 1
            if "is an executable file on this machine" in last:
                self.reach_notes += 1
            return _tool_resp(
                "run_command",
                {"argv": ["git", "status", f"-{self.calls}"]},
                tool_id=f"c{self.calls}",
            )

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.calls = 0

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            self.calls += 1
            if self.calls == 1:
                # A real exec failure records argv[0]="git"; a ToolError never entered the jail.
                return tools_results.ExecResult(
                    returncode=127,
                    stdout="",
                    stderr="git: execution failed: No such file or directory (os error 2)",
                    duration_s=0.0,
                    exec_failed=True,
                )
            raise tool_errors.ToolDeniedError("run_command not approved: it was answered no")

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=40,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nship"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert provider.denial_nudges >= 1  # the policy wording reached the model
    assert provider.malformed_nudges == 0  # never told its call shape is wrong
    assert provider.reach_notes == 0  # no stale-binary jail misdiagnosis
    assert result.reason == "tool_error_stuck"


def test_drive_loop_tool_error_streak_resets_on_success(tmp_path: pathlib.Path) -> None:
    """A successful tool call between errors clears the streak; intermittent errors never trip."""
    from agent6.harness import nudges
    from agent6.tools import tool_errors

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.nudges = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if nudges.TOOL_ERROR_NUDGE[:26] in _turn_input(kwargs["messages"]):
                self.nudges += 1
            if self.calls >= 12:
                return _tool_resp("finish_session", {"summary": "ok"}, tool_id="f")
            return _tool_resp("read_file", {"path": "p"}, tool_id=f"g{self.calls}")

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.n = 0

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            self.n += 1
            if self.n % 2 == 0:  # alternate error / success
                return tools_results.RawResult({"content": "ok"})
            raise tool_errors.ToolError("read_file: bad path")

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=20,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\ngo"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert provider.nudges == 0
    assert result.reason != "tool_error_stuck"


def test_verify_that_changes_the_tree_reports_no_verdict(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., tools_dispatch.ToolDispatcher]
) -> None:
    """A zero exit still leaves a changed tree unverified, without a request to retry."""
    provider = mock.MagicMock()
    provider.call.side_effect = [
        _tool_resp("run_verify_command", tool_id="verify"),
        _tool_resp("finish_session", {"summary": "checked"}, tool_id="finish"),
    ]
    wf, _ = test_verification_evidence._gate_harness(
        tmp_path, build_dispatcher, provider, {"command": ["sh", "-c", "echo changed > a.txt"]}
    )
    result = wf.run("Check the tree.")
    assert result.verification == "unverified"
    check, notice = provider.call.call_args.kwargs["messages"][-2]["content"]
    assert (check["type"], check["tool_use_id"]) == ("tool_result", "verify")
    assert json.loads(check["content"])["returncode"] == 0
    assert notice["text"] == (
        '<harness topic="verify">The verification command changed the tree. '
        "Its result does not certify the resulting tree.</harness>"
    )


_VERIFY_STARTUP_MATCH = (
    '<harness topic="verify">Verify failed within 3 seconds. '
    "Its output matched a pattern agent6 checks for a runner startup failure.</harness>"
)


def test_verify_reports_only_the_first_fast_startup_match(
    tmp_path: pathlib.Path, build_dispatcher: Callable[..., tools_dispatch.ToolDispatcher]
) -> None:
    """A test failure can match a startup pattern. The notice follows the actual result."""
    failure = tools_results.ExecResult(
        returncode=1,
        stdout="5 failed, 200 passed",
        stderr="FileNotFoundError: No such file or directory: 'fixture.json'",
        duration_s=3.0,
        exec_failed=False,
    )
    attempts = {
        "nonmatch": dataclasses.replace(failure, stderr="AssertionError: x != y", duration_s=0.02),
        "slow": dataclasses.replace(failure, duration_s=3.01),
        "match": failure,
        "repeat": failure,
    }
    provider = mock.MagicMock()
    edit = {"path": "a.txt", "old_string": "x", "new_string": "changed"}
    provider.call.side_effect = [
        _tool_resp("apply_edit", edit, tool_id="edit"),
        *(_tool_resp("run_verify_command", tool_id=key) for key in attempts),
        _tool_resp("finish_session", {"summary": "checked"}, tool_id="finish"),
    ]
    wf, _ = test_verification_evidence._gate_harness(
        tmp_path, build_dispatcher, provider, {"command": ["pytest"]}
    )
    with mock.patch.object(command_tools, "run_argv_in_jail", side_effect=attempts.values()):
        result = wf.run("Edit a.txt and check the tree.")
    assert result.verification == "failed"
    requests = provider.call.call_args_list[2:]
    for (tool_id, attempt), call in zip(attempts.items(), requests, strict=True):
        check, *texts = call.kwargs["messages"][-2]["content"]  # before the budget line
        assert (check["type"], check["tool_use_id"]) == ("tool_result", tool_id)
        payload = json.loads(check["content"])
        assert payload["returncode"] == 1
        assert payload["duration_s"] == attempt.duration_s
        assert payload["stdout"] == attempt.stdout
        assert payload["stderr"] == attempt.stderr
        notices = [b["text"] for b in texts if b["text"].startswith('<harness topic="verify">')]
        assert notices == ([_VERIFY_STARTUP_MATCH] if tool_id == "match" else [])


@pytest.mark.parametrize("adopted", [True, False])
def test_missing_runner_withdraws_only_an_adopted_command(
    tmp_path: pathlib.Path,
    build_dispatcher: Callable[..., tools_dispatch.ToolDispatcher],
    adopted: bool,
) -> None:
    """A missing module withdraws an adopted command instead of warning about a pattern."""
    provider = mock.MagicMock()
    edit = {"path": "pyproject.toml", "kind": "create", "new_string": '[project]\nname = "x"\n'}
    provider.call.side_effect = [
        _tool_resp("apply_edit", edit, tool_id="edit"),
        _tool_resp("run_verify_command", tool_id="verify"),
        _tool_resp("finish_session", {"summary": "checked"}, tool_id="finish"),
    ]
    command = ["python3", "-m", "pytest", "-q"]
    wf, _ = test_verification_evidence._gate_harness(
        tmp_path, build_dispatcher, provider, {"command": "auto" if adopted else command}
    )
    failure = tools_results.ExecResult(
        returncode=1, stdout="", stderr="No module named pytest", duration_s=0.02, exec_failed=False
    )
    with mock.patch.object(command_tools, "run_argv_in_jail", return_value=failure):
        result = wf.run("Create the project and check the tree.")
    check, notice = provider.call.call_args.kwargs["messages"][-2]["content"]
    assert (check["type"], check["tool_use_id"]) == ("tool_result", "verify")
    if adopted:
        assert result.verification == "not_applicable"
        assert notice["text"].startswith('<harness topic="verify">The adopted verify command')
    else:
        assert result.verification == "failed"
        assert notice["text"] == _VERIFY_STARTUP_MATCH


@pytest.mark.parametrize(
    ("stdout", "broken"),
    [
        (
            "tests/test_fmt.py:1: in <module>\n    import humanize\n"
            "E   ModuleNotFoundError: No module named 'humanize'",
            False,
        ),
        ("ModuleNotFoundError: No module named 'pytest'", True),
    ],
)
def test_a_test_module_import_error_is_not_a_dead_verify(
    stdout: str, broken: bool, tmp_path: pathlib.Path
) -> None:
    """The missing-module pattern matches quoted 'pytest' but not 'humanize'."""
    wf = _wf(
        root=tmp_path,
        config=mock.MagicMock(),
        provider=mock.MagicMock(),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
    )
    st = _state()
    turn = _turn(number=1)
    wf.parts.gate.note_result(
        st,
        turn,
        tools_results.ExecResult(
            returncode=2, stdout=stdout, stderr="", duration_s=1.0, exec_failed=False
        ),
    )
    assert st.verify.broken_warned is broken
    texts = [it.text for it in turn.tool_results if isinstance(it, loop_conversation.Notice)]
    assert texts == ([_VERIFY_STARTUP_MATCH] if broken else [])


def test_tool_error_spiral_stops_without_blaming_the_sandbox(tmp_path: pathlib.Path) -> None:
    """A run_command ToolError spiral climbs the ladder and stops, with no reachability note.

    A ToolError never entered the jail, so it says nothing about reachability.
    """

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.reach_hits = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if "is an executable file on this machine" in _turn_input(kwargs["messages"]):
                self.reach_hits += 1
            return _tool_resp(
                "run_command", {"argv": ["python3", "-c", "x"]}, tool_id=f"c{self.calls}"
            )

    from agent6.tools import tool_errors

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            raise tool_errors.ToolError("python3: boom in the sandbox")

    provider = ProviderStub()
    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=20,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\ngo"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert provider.reach_hits == 0  # no sandbox blame for a non-jail failure
    assert result.reason == "tool_error_stuck"


def test_drive_loop_interactive_stop_never_ends_passed(tmp_path: pathlib.Path) -> None:
    """The REPL hook's "stop" ends the run `interactive_stop` with verification="unverified"."""

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            return _tool_resp(
                "apply_edit",
                {"path": "a.py", "edits": [{"kind": "create", "new_string": "x = 1\n"}]},
                tool_id="e1",
            )

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            return tools_results.ExecResult(
                returncode=0, stdout="ok", stderr="", duration_s=0.1, exec_failed=False
            )

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
        ),
    )
    events: list[dict[str, Any]] = []

    class _Events:
        path = tmp_path / "logs.jsonl"

        def emit(self, event: journal.Event) -> None:
            events.append({"type": event.TYPE, **event.model_dump(mode="json", exclude_unset=True)})

    def _stop_hook(_i: int, _sha: str) -> Literal["continue", "stop"]:
        return "stop"

    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        max_turns=10,
        events=_Events(),
        bridge=operator_bridge.OperatorBridge(after_auto_commit=_stop_hook),
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nt"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.completed is True
    assert result.reason == "interactive_stop"
    ends = [e for e in events if e["type"] == "session.stop"]
    assert ends and ends[-1]["reason"] == "interactive_stop"
    assert ends[-1]["verification"] == "not_applicable"  # a stop is deliberate, never "passed"


def test_drive_loop_interactive_exit_ends_steer_exit(tmp_path: pathlib.Path) -> None:
    """`/exit` ends the REPL as stopped, without a next command."""

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            return _tool_resp(
                "apply_edit",
                {"path": "a.py", "edits": [{"kind": "create", "new_string": "x = 1\n"}]},
                tool_id="e1",
            )

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            return tools_results.ExecResult(
                returncode=0, stdout="ok", stderr="", duration_s=0.1, exec_failed=False
            )

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
        ),
    )
    events: list[dict[str, Any]] = []

    class _Events:
        path = tmp_path / "logs.jsonl"

        def emit(self, event: journal.Event) -> None:
            events.append({"type": event.TYPE, **event.model_dump(mode="json", exclude_unset=True)})

    def _exit_hook(_i: int, _sha: str) -> Literal["continue", "exit"]:
        return "exit"

    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        max_turns=10,
        events=_Events(),
        bridge=operator_bridge.OperatorBridge(after_auto_commit=_exit_hook),
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nt"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.completed is False  # an operator exit is a stop, not a completion
    assert result.reason == "steer_exit"
    ends = [e for e in events if e["type"] == "session.stop"]
    assert ends and ends[-1]["reason"] == "steer_exit"
    assert ends[-1]["verification"] == "not_applicable"  # a stop is deliberate, never "passed"


def test_drive_loop_repl_undo_takes_the_steer_undo_path(tmp_path: pathlib.Path) -> None:
    """The REPL hook's "undo" is the loop's own /undo: the run ends `undone` naming the fork."""

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            return _tool_resp(
                "apply_edit",
                {"path": "a.py", "edits": [{"kind": "create", "new_string": "x = 1\n"}]},
                tool_id="e1",
            )

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            return tools_results.ExecResult(
                returncode=0, stdout="ok", stderr="", duration_s=0.1, exec_failed=False
            )

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
        ),
    )
    events: list[dict[str, Any]] = []

    class _Events:
        path = tmp_path / "logs.jsonl"

        def emit(self, event: journal.Event) -> None:
            events.append({"type": event.TYPE, **event.model_dump(mode="json", exclude_unset=True)})

    def _undo_hook(_i: int, _sha: str) -> Literal["continue", "stop", "undo"]:
        return "undo"

    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        max_turns=10,
        events=_Events(),
        bridge=operator_bridge.OperatorBridge(
            after_auto_commit=_undo_hook, undo_forker=lambda: ("forked-child-ID", "t")
        ),
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nt"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.reason == "undone"
    assert "forked-child-ID" in result.summary
    undone = [e for e in events if e["type"] == "session.undone"]
    assert undone and undone[-1]["new_session_id"] == "forked-child-ID"
    # An undo journals a session.stop (undone -> "stopped"), so the run never reads "dead".
    ends = [e for e in events if e["type"] == "session.stop"]
    assert ends and ends[-1]["reason"] == "undone" and ends[-1]["verification"] == "not_applicable"


@pytest.mark.parametrize(
    ("role", "when", "runs", "verification"),
    [
        ("worker", "never", 0, "unverified"),
        ("worker", "finish", 1, "passed"),
        ("worker", "turn", 1, "passed"),
        ("small", "finish", 1, "passed"),
    ],
)
def test_drive_loop_gateless_run_adopts_verify_when_the_repo_materializes(
    tmp_path: pathlib.Path, role: str, when: str, runs: int, verification: str
) -> None:
    """Adopting a command reports the run's verify setting even when no gate runs.

    The key it names is that of the role the session runs as.
    """
    manifest = '[project]\nname = "x"\n'
    provider = mock.MagicMock()
    provider.call.side_effect = [
        _tool_resp(
            "apply_edit",
            {"path": "pyproject.toml", "edits": [{"kind": "create", "new_string": manifest}]},
            tool_id="e1",
        ),
        _tool_resp("finish_session", {"summary": "built"}, tool_id="fin"),
    ]

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.adopted: tuple[str, ...] | None = None
            self.gate_runs = 0

        def adopt_verify_command(self, argv: tuple[str, ...]) -> bool:
            self.adopted = argv
            return True

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "apply_edit":
                (tmp_path / "pyproject.toml").write_text(manifest, encoding="utf-8")
                return tools_results.RawResult({"path": "pyproject.toml"})
            return tools_results.RawResult({"acknowledged": True})

        def run_verify(self, extra_argv: tuple[str, ...] = ()) -> tools_results.ExecResult:
            self.gate_runs += 1
            return tools_results.ExecResult(
                returncode=0, stdout="ok", stderr="", duration_s=0.1, exec_failed=False
            )

    dispatcher = DispatcherStub()
    wf = _wf(
        root=tmp_path,
        config=config_model.Config.model_validate(
            {"models": {"default": {"model": "p/m"}, role: {"verify": when}}}
        ).with_session_driver("worker", kinds.SessionDriver(role)),
        mode="run",
        provider=provider,
        dispatcher=dispatcher,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nbuild"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert dispatcher.adopted == ("python3", "-m", "pytest", "-q")
    edit, notice = provider.call.call_args.kwargs["messages"][-2]["content"]
    assert (edit["type"], edit["tool_use_id"]) == ("tool_result", "e1")
    assert notice["text"] == (
        '<harness topic="verify">A verify command was adopted: `python3 -m pytest -q`. '
        f'`models.{role}.verify` is `"{when}"`.</harness>'
    )
    assert result.completed is True
    assert dispatcher.gate_runs == runs
    assert result.reason == "finish_session"
    assert result.verification == verification


def test_drive_loop_gateless_adoption_declines_an_unexecutable_verify(
    tmp_path: pathlib.Path,
) -> None:
    """An inferred command the dispatcher refuses leaves the run gateless.

    Adopting a gate the sandbox cannot execute would turn an honest finish into an abort.
    """
    from agent6.config import model as config_model

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\n', encoding="utf-8")

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.adoption_notices = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if "verify command was adopted" in _turn_input(kwargs["messages"]):
                self.adoption_notices += 1
            if self.calls == 1:
                return _tool_resp(
                    "apply_edit",
                    {"path": "pyproject.toml", "edits": [{"kind": "create", "new_string": "x"}]},
                    tool_id="e1",
                )
            if self.calls == 5:
                return _tool_resp("finish_session", {"summary": "built"}, tool_id="fin")
            return _tool_resp(
                "read_file", {"path": f"f{self.calls}.toml"}, tool_id=f"r{self.calls}"
            )

    class DispatcherStub(_StubDispatcher):
        def adopt_verify_command(self, argv: tuple[str, ...]) -> bool:
            return False  # the jail cannot execute the inferred runner

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            return tools_results.ExecResult(
                returncode=0, stdout="ok", stderr="", duration_s=0.1, exec_failed=False
            )

    provider = ProviderStub()
    wf = _wf(
        root=tmp_path,
        config=config_model.Config(),
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=40,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nbuild"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1"):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert wf.parts.config.harness.verify.argv == ()  # still gateless
    assert provider.adoption_notices == 0  # no false gate-flip message
    assert (result.reason, result.verification) == ("finish_session", "not_applicable")


def _run_command_provider(calls_before_idle: int) -> Any:
    """Return a provider that runs commands then goes read-only, counting reachability notes."""

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0
            self.reachability_notes = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if "is an executable file on this machine" in _turn_input(kwargs["messages"]):
                self.reachability_notes += 1
            if self.calls <= calls_before_idle:
                return _tool_resp(
                    "run_command", {"argv": ["sh", "-c", "true"]}, tool_id=f"c{self.calls}"
                )
            return _tool_resp("read_file", {"path": "a"}, tool_id=f"r{self.calls}")

    return ProviderStub()


def test_reachability_note_fires_on_repeated_jail_exec_failure(tmp_path: pathlib.Path) -> None:
    """Two exec failures of a host-present binary emit the unreachable event once."""

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "run_command":
                return tools_results.ExecResult(
                    returncode=127,
                    stdout="",
                    stderr="sh: execution failed: No such file or directory (os error 2)",
                    duration_s=0.0,
                    exec_failed=True,
                )
            return tools_results.ExecResult(
                returncode=0, stdout="ok", stderr="", duration_s=0.0, exec_failed=False
            )

    provider = _run_command_provider(calls_before_idle=4)
    events: list[dict[str, Any]] = []

    class _Events:
        path = tmp_path / "logs.jsonl"

        def emit(self, event: journal.Event) -> None:
            events.append({"type": event.TYPE, **event.model_dump(mode="json", exclude_unset=True)})

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=8,
        events=_Events(),
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nt"}]}]
    loop_drive.drive_loop(
        wf,
        system="s",
        conversation=loop_conversation.Conversation.from_wire(messages),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )
    unreachable = [e for e in events if e["type"] == "jail.tool_unreachable"]
    assert [e["binary"] for e in unreachable] == ["sh"]  # once, at the 2nd failure
    assert provider.reachability_notes >= 1  # the model was told


def test_reachability_note_never_fires_on_a_validation_error(tmp_path: pathlib.Path) -> None:
    """A run_command rejected at input validation never entered the jail and seeds no diagnosis."""
    from agent6.tools import tool_errors

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "run_command":
                raise tool_errors.ToolError(
                    "1 validation error for RunCommandInput: env extra_forbidden"
                )
            return tools_results.ExecResult(
                returncode=0, stdout="ok", stderr="", duration_s=0.0, exec_failed=False
            )

    provider = _run_command_provider(calls_before_idle=4)
    events: list[dict[str, Any]] = []

    class _Events:
        path = tmp_path / "logs.jsonl"

        def emit(self, event: journal.Event) -> None:
            events.append({"type": event.TYPE, **event.model_dump(mode="json", exclude_unset=True)})

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(at_start=True, retries=2, command="auto", timeout_s=60.0),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=provider,
        dispatcher=DispatcherStub(),
        max_turns=8,
        events=_Events(),
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nt"}]}]
    loop_drive.drive_loop(
        wf,
        system="s",
        conversation=loop_conversation.Conversation.from_wire(messages),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )
    assert not any(e["type"] == "jail.tool_unreachable" for e in events)
    assert provider.reachability_notes == 0


def test_load_repo_summary_tolerates_a_broken_agents_md(tmp_path: pathlib.Path) -> None:
    """A non-UTF-8 or unreadable AGENTS.md degrades instead of raising after session.start."""
    from agent6.harness.prompt import repo_context

    (tmp_path / "AGENTS.md").write_bytes(b"Style: use \x93smart quotes\x94\n")
    summary = repo_context.load_repo_summary(tmp_path)
    assert "smart quotes" in summary.agents_md  # lossy, present, no crash


def test_refused_finish_tool_is_not_captured_as_a_finish() -> None:
    """A finish tool the dispatcher refused is not captured as a finish signal."""
    from agent6.tools import tool_errors

    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.side_effect = tool_errors.ToolError(
        "finish_planning is not available in run mode"
    )
    wf = _wf(mode="run", dispatcher=dispatcher)
    turn = loop_state.TurnState(
        number=1,
        resp=_resp(""),
        assistant=loop_conversation.AssistantMessage(
            raw_content=(),
            tool_uses=(
                loop_conversation.ToolUse(
                    id="tu1",
                    name="finish_planning",
                    input={"summary": "all done", "plan_markdown": "# x"},
                ),
            ),
        ),
    )
    out = loop_tools.turn_dispatch_tools(wf, _state(), turn, turn_context.turn_context())
    assert out is None  # the refusal is served as an error result, not an abort
    assert turn.finish is None  # and never captured as a finish


def test_finish_dispatch_is_not_work_for_the_standing_streak() -> None:
    """A dispatched finish_session does not advance ok_tool_calls, so standing_patience engages."""
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.return_value = tools_results.FinishSessionResult(
        summary_text="done", result=None
    )
    wf = _wf(mode="run", dispatcher=dispatcher)
    state = _state()
    turn = loop_state.TurnState(
        number=1,
        resp=_resp(""),
        assistant=loop_conversation.AssistantMessage(
            raw_content=(),
            tool_uses=(
                loop_conversation.ToolUse(
                    id="tu1", name="finish_session", input={"summary": "done"}
                ),
            ),
        ),
    )
    loop_tools.turn_dispatch_tools(wf, state, turn, turn_context.turn_context())
    assert state.ok_tool_calls == 0  # a control verb is not work

    worked = loop_state.TurnState(
        number=2,
        resp=_resp(""),
        assistant=loop_conversation.AssistantMessage(
            raw_content=(),
            tool_uses=(loop_conversation.ToolUse(id="tu2", name="read_file", input={"path": "x"}),),
        ),
    )
    loop_tools.turn_dispatch_tools(wf, state, worked, turn_context.turn_context())
    assert state.ok_tool_calls == 1


def test_stop_request_honored_after_a_prose_turn(tmp_path: pathlib.Path) -> None:
    """A stop after this turn is honoured at the end of every completed turn, prose too."""
    calls = {"n": 0}

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            calls["n"] += 1
            return provider_types.ProviderResponse(
                text="still thinking about the approach",
                tool_uses=(),
                stop_reason="end_turn",
                input_tokens=1,
                output_tokens=1,
                cache_read_tokens=0,
                cache_write_tokens=0,
                raw={"content": [{"type": "text", "text": "still thinking about the approach"}]},
            )

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        provider=ProviderStub(),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        max_turns=5,
        bridge=operator_bridge.OperatorBridge(
            stop=lambda: ipc.StopRequest(execution="turn"),
        ),
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\ngo"}]}]
    result = loop_drive.drive_loop(
        wf,
        system="system",
        conversation=loop_conversation.Conversation.from_wire(messages),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )
    assert result.reason == "steer_abort"
    assert result.completed is False
    assert calls["n"] == 1  # stopped at the FIRST boundary; no further provider calls


def test_metric_plateau_over_a_stale_verify_is_not_passed() -> None:
    """The plateau stop grounds verification on the final tree, like its sibling clean ends."""
    ev = _EventCapture()
    wf = _wf(mode="run", config=_cfg_with_verify(), events=ev, root=pathlib.Path("/tmp"))
    turn = loop_state.TurnState(
        number=7,
        resp=_resp(""),
        assistant=loop_conversation.AssistantMessage(
            raw_content=(),
            tool_uses=(loop_conversation.ToolUse(id="tu1", name="apply_edit", input={}),),
        ),
    )
    turn.stops.append(_plateau_stop())
    state = _state(
        ever_edited=True,
        # The green verify predates the last edit.
        verify=verify_verdict.VerifyVerdict(ever_passed=True, last_ok=True, edited_since=True),
    )
    with mock.patch.object(run_chain.RunChain, "is_dirty", return_value=False):
        result = loop_finish.turn_stop_checks(wf, state, turn, loop_conversation.Conversation())
    assert result is not None and result.reason == "metric_plateau"
    ends = [e for e in ev.events if e["type"] == "session.stop"]
    assert ends and ends[-1]["verification"] == "unverified"


def test_metric_plateau_over_a_green_tree_stays_passed() -> None:
    """The mirror: a verified-green tree at the plateau still ends passed."""
    ev = _EventCapture()
    wf = _wf(mode="run", config=_cfg_with_verify(), events=ev, root=pathlib.Path("/tmp"))
    turn = loop_state.TurnState(
        number=7,
        resp=_resp(""),
        assistant=loop_conversation.AssistantMessage(
            raw_content=(),
            tool_uses=(loop_conversation.ToolUse(id="tu1", name="run_verify_command", input={}),),
        ),
    )
    turn.stops.append(_plateau_stop())
    state = _state(
        ever_edited=True,
        verify=verify_verdict.VerifyVerdict(ever_passed=True, last_ok=True, edited_since=False),
    )
    with mock.patch.object(run_chain.RunChain, "is_dirty", return_value=False):
        result = loop_finish.turn_stop_checks(wf, state, turn, loop_conversation.Conversation())
    assert result is not None and result.reason == "metric_plateau"
    ends = [e for e in ev.events if e["type"] == "session.stop"]
    assert ends and ends[-1]["verification"] == "passed"


def test_a_red_verify_finish_still_passes_its_root_tasks() -> None:
    """Every deliberate end passes its root tasks the same way, whatever the verify truth."""

    class _FakeClient:
        def __init__(self) -> None:
            self._nodes: dict[str, dict[str, Any]] = {
                "root1": {"parent_id": None, "status": "pending"}
            }
            self.passed: list[str] = []

        def nodes(self) -> dict[str, Any]:
            return _typed(self._nodes)

        def cursor(self) -> str | None:
            return None

        def update_status(self, intent: Any) -> None:
            self.passed.append(intent.id)
            self._nodes[intent.id]["status"] = intent.new_status

    fake = _FakeClient()
    wf = _wf(
        curator=fake,
        config=mock.MagicMock(
            git=_GIT_STUB,
            budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
            models=turn_context.role_models(),
            harness=mock.MagicMock(
                standing_patience=-1,
                **turn_context.GUARD_DEFAULTS,
                verify=mock.MagicMock(command=("false",), at_start=True, retries=2),
                prompt=mock.MagicMock(system_prompt_file=""),
            ),
        ),
    )
    state = _state()
    state.verify.last_ok = False  # red tree: verification must stay False
    state.verify.edited_since = True
    events: list[dict[str, Any]] = []
    wf.emit = lambda event: events.append(  # pyrefly: ignore[method-assign]
        {"type": event.TYPE, **event.model_dump(mode="json", exclude_unset=True)}
    )

    loop_finish.finish(
        wf,
        state,
        loop_snapshot.End(
            "finish_session", "", completed=True, verdict="grounded", checkpoint=False
        ),
        turn=3,
    )

    (end,) = [e for e in events if e["type"] == "session.stop"]
    assert end["verification"] == "failed"  # the verify truth is unchanged...
    assert fake.passed == ["root1"]  # ...and the work item is no longer pending


def test_an_operator_stop_names_the_worktree_it_leaves_dirty(tmp_path: pathlib.Path) -> None:
    """An operator stop names the uncommitted work it leaves; a clean tree adds nothing."""
    import subprocess

    subprocess.run(["git", "init", "-q", "-b", "main", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "t"], check=True)
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "init"], check=True)

    wf = _wf(root=tmp_path, mode="run")
    assert loop_finish.dirty_tree_note(wf) == ""

    (tmp_path / "a.txt").write_text("edited\n", encoding="utf-8")
    (tmp_path / "new.txt").write_text("untracked\n", encoding="utf-8")
    note = loop_finish.dirty_tree_note(wf)
    assert "worktree left dirty" in note
    assert "2 file" in note  # the real count, not a capped one


def test_parallel_group_counter_reaches_disk_before_the_group_runs(tmp_path: pathlib.Path) -> None:
    """The parallel group counter is bumped before the snapshot; a crash never reuses p1."""
    import json

    from agent6 import directive

    snap = tmp_path / "loop_state.json"
    at_spawn: dict[str, Any] = {}

    @child_env.blocking
    def spawner(children: Any, group: str, *, at: str | None = None) -> list[Any]:
        at_spawn["group"] = group
        at_spawn["persisted"] = json.loads(snap.read_text(encoding="utf-8"))[
            "parallel_groups_dispatched"
        ]
        return [
            child_records.ChildResult(
                spec=child_records.ChildSpec(
                    number=i,
                    session_id=f"{wf.session_id}-{group}-l{i}",
                    worktree=tmp_path,
                    settings=None,
                ),
                session_dir=tmp_path,
                branch="b",
                end=child_records.ChildEnd("failed", error="child failed"),
            )
            for i in range(1, len(children) + 1)
        ]

    wf = _wf(
        root=tmp_path,
        mode="run",
        bridge=operator_bridge.OperatorBridge(child_spawner=spawner),
        resume_state_path=snap,
    )
    conversation = loop_conversation.Conversation.from_wire(
        [{"role": "user", "content": [{"type": "text", "text": "go"}]}]
    )
    parallel = wf.parallel
    with mock.patch.object(
        loop_resume, "save_resume_snapshot", wraps=loop_resume.save_resume_snapshot
    ) as save_snapshot:
        parallel.dispatch(
            conversation, 3, _state(), [directive.Segment(spec="", task="do the thing")]
        )
    save_snapshot.assert_called_once()
    assert at_spawn["group"] == "p1"
    assert at_spawn["persisted"] == 1, "the bump must be on disk before the group blocks"


def test_dispatch_returns_what_started_and_settle_tells_the_rest(tmp_path: pathlib.Path) -> None:
    """`dispatch` returns the children it started and leaves delivery to its caller.

    The conversation gains nothing until `settle` runs at a turn boundary: then the child's end
    and its task's merge outcome. The journal row names the source the caller gave.
    """
    from agent6 import directive

    @child_env.blocking
    def spawner(children: Any, group: str, *, at: str | None = None) -> list[Any]:
        return [
            child_records.ChildResult(
                spec=child_records.ChildSpec(
                    number=1, session_id=f"run-{group}-l1", worktree=tmp_path, settings=None
                ),
                session_dir=tmp_path,
                branch="b",
                end=child_records.ChildEnd("failed", error="child failed"),
            )
        ]

    ev = _EventCapture(tmp_path / "run" / "logs.jsonl")
    (tmp_path / "run").mkdir()
    wf = _wf(
        root=tmp_path,
        mode="run",
        bridge=operator_bridge.OperatorBridge(child_spawner=spawner),
        resume_state_path=tmp_path / "run" / "loop_state.json",
        events=ev,
    )
    conversation = loop_conversation.Conversation.from_wire(
        [{"role": "user", "content": [{"type": "text", "text": "go"}]}]
    )
    before = len(conversation.messages)
    started = wf.parallel.dispatch(
        conversation, 3, _state(), [directive.Segment(spec="", task="consult")], source="model"
    )
    assert started == child_records.Started(
        ("run-p1-l1",),
        (parallel_merge.started_text(["run-p1-l1"], states=["failed"]),),
        ("run-p1",),
    )
    assert len(conversation.messages) == before
    dispatched = [e for e in ev.events if e["type"] == "parallel.dispatched"]
    assert dispatched and dispatched[0]["source"] == "model"
    assert wf.parallel.settle(conversation, 3)
    said = json.dumps(conversation.to_wire())
    assert (
        '<harness topic=\\"parallel\\">child run-p1-l1 ended without a result (child failed)'
        in said
    )
    assert '<harness topic=\\"parallel\\">group run-p1 complete (1 child)' in said
    assert "FAILED -- no result (child failed); nothing merged." in said
    (child,) = wf.parallel.record("run-p1").children
    assert child.end is not None and child.merge is not None
    assert (child.end.status, child.merge.status) == ("failed", "no_changes")
    assert not wf.parallel.settle(conversation, 4), "a completed task is told once"
    before = len(conversation.messages)
    # A refusal before any child names itself and dispatches nothing.
    refused = wf.parallel.dispatch(
        conversation,
        4,
        _state(),
        [directive.Segment(spec="512", task="a"), directive.Segment(spec="513", task="b")],
    )
    assert refused.children == () and refused.groups == ()
    assert "1025 children" in refused.message
    assert len(conversation.messages) == before


def test_steer_abort_names_the_dirty_worktree_like_its_siblings(tmp_path: pathlib.Path) -> None:
    """A boundary Stop names the uncommitted worktree, as a mid-stream Stop does."""
    import subprocess

    subprocess.run(["git", "init", "-q", "-b", "main", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "t"], check=True)
    (tmp_path / "a.txt").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "init"], check=True)
    (tmp_path / "a.txt").write_text("edited after the last checkpoint\n", encoding="utf-8")

    wf = _wf(root=tmp_path, mode="run")
    wf.bridge = operator_bridge.OperatorBridge(
        stop=lambda: ipc.StopRequest(execution="turn", now=True)
    )
    harness_env.rebuild(wf)
    res = loop_steer.operator_stop(wf, 4, _state())
    assert res is not None
    assert res.reason == "steer_abort"
    assert "worktree left dirty" in res.summary


def test_a_second_restart_carries_the_first_summary_forward() -> None:
    """The prior restart's summary reaches the summarizer out-of-band, surviving the tail clip."""
    from agent6.prompts import compaction

    summarizer = mock.MagicMock()
    summarizer.call.return_value = _resp("second summary")
    wf = _wf(
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=summarizer,
            drop_at_chars=10**9,
            summarize_at_chars=10**9,
        ),
        bridge=operator_bridge.OperatorBridge(compact_requested=lambda: ""),
    )
    # One restart already, then enough new work for the tail clip to prefer over the notice.
    restart = compaction.context_restart_notice(
        "run", summary="SUMMARY-1: found the parser bug in a.md"
    )
    history: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]},
        {"role": "user", "content": [{"type": "text", "text": restart}]},
    ]
    # Enough work to overflow the summarizer's 60k tail clip, which drops the notice at the head.
    history += _long_history(120)[1:]

    assert _compact_via_wire(wf, history) is True
    sent = str(summarizer.call.call_args)
    assert "SUMMARY-1" in sent, "the first restart's summary never reached the summarizer"


def test_the_frontier_executes_the_order_the_children_list_shows() -> None:
    """`list_tasks` and every task tree render a parent's children in its `children` order."""
    from agent6.harness.tasks import focus as dag_focus

    nodes = _typed(
        {
            "root": {"parent_id": None, "status": "in_progress", "children": ("b", "a")},
            "a": {"parent_id": "root", "status": "pending"},
            "b": {"parent_id": "root", "status": "pending"},
        }
    )
    assert dag_focus.first_ready_subtask(nodes) == "b", "the frontier ignored the children order"


def test_the_frontier_walks_depth_first_through_children() -> None:
    """A decomposed child's own leaves come before its later siblings, as the tree shows them."""
    from agent6.harness.tasks import focus as dag_focus

    nodes = _typed(
        {
            "root": {"parent_id": None, "status": "in_progress", "children": ("p", "z")},
            "p": {"parent_id": "root", "status": "in_progress", "children": ("p2", "p1")},
            "p1": {"parent_id": "p", "status": "pending"},
            "p2": {"parent_id": "p", "status": "pending"},
            "z": {"parent_id": "root", "status": "pending"},
        }
    )
    assert dag_focus.first_ready_subtask(nodes) == "p2"


def test_steer_undo_signal() -> None:
    """`/undo` typed as a steer -> the "undo" sentinel, no injected message."""
    cleared: list[bool] = []
    wf = _wf(
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: True,
            steer_clear=lambda: cleared.append(True),
            steer_prompt=lambda: "/undo",
        ),
    )
    messages: list[dict[str, Any]] = []
    result = _steer_via_wire(wf, messages, turn=4, state=_state())
    assert result == "undo"
    assert cleared == [True]
    assert messages == [], "/undo must not inject a message"


def _standing_nodes() -> Any:
    """Root -> one standing child, ready (the queue is empty)."""
    return _typed(
        {
            "a": {"children": ("b",)},
            "b": {"parent_id": "a", "title": "keep hunting bugs", "standing": True},
        }
    )


def test_standing_default_continues_and_counts_consecutive_fruitless_rounds() -> None:
    """A refused call leaves the streak intact. A completed tool call resets it."""
    curator = mock.MagicMock()
    curator.nodes.return_value = _standing_nodes()
    curator.cursor.return_value = None
    wf = _wf(mode="run", curator=curator, budget=None)
    conv = loop_conversation.Conversation()
    state = _state(ever_edited=True, verify=verify_verdict.VerifyVerdict(ever_passed=True))

    def quiet(number: int) -> None:
        result = quiet_turns.handle_silent_finish(
            wf, "Done.", conv, state, _turn(number=number), _ctx(wf, state, number)
        )
        assert result is None

    quiet(3)
    quiet(4)
    state.tool_calls += 1  # Refused, so only the attempt count moves.
    quiet(6)
    state.tool_calls += 1
    state.ok_tool_calls += 1
    quiet(8)

    goal = (
        '<harness topic="standing">The standing task (b: keep hunting bugs) '
        "continues instead of ending the run (silent_finish)."
    )
    limits = "The budget, turn cap and operator stop still apply.</harness>"
    ordinary = f"{goal} Ready ordinary tasks take priority. {limits}"
    fruitless = (
        f"{goal} Consecutive rounds without a completed tool call: {{streak}}. "
        f"Finish calls and tool errors do not count. {limits}"
    )
    assert [m["content"][0]["text"] for m in conv.to_wire()] == [
        ordinary,
        fruitless.format(streak=1),
        fruitless.format(streak=2),
        ordinary,
    ]
    assert state.standing.fruitless == 0


def test_standing_patience_bounds_fruitless_reentries() -> None:
    """standing_patience = N absorbs N fruitless rounds then honours the end; 0 gives up first."""
    curator = mock.MagicMock()
    curator.nodes.return_value = _standing_nodes()
    curator.cursor.return_value = None
    wf = _wf(mode="run", curator=curator, budget=None)
    wf.parts.config.harness.standing_patience = 1
    conv = loop_conversation.Conversation()
    state = _state(ever_edited=True, verify=verify_verdict.VerifyVerdict(ever_passed=True))
    ctx = _ctx(wf, state)
    assert quiet_turns.handle_silent_finish(wf, "Done.", conv, state, _turn(number=3), ctx) is None
    assert quiet_turns.handle_silent_finish(wf, "Done.", conv, state, _turn(number=4), ctx) is None
    ended = quiet_turns.handle_silent_finish(wf, "Done.", conv, state, _turn(number=5), ctx)
    assert ended is not None and ended.reason == "silent_finish"

    wf0 = _wf(mode="run", curator=curator, budget=None)
    wf0.parts.config.harness.standing_patience = 0
    state0 = _state(ever_edited=True, verify=verify_verdict.VerifyVerdict(ever_passed=True))
    ctx0 = _ctx(wf0, state0)
    quiet = _turn(number=3)
    assert (
        quiet_turns.handle_silent_finish(
            wf0, "Done.", loop_conversation.Conversation(), state0, quiet, ctx0
        )
        is None
    )
    quiet = _turn(number=4)
    ended0 = quiet_turns.handle_silent_finish(
        wf0, "Done.", loop_conversation.Conversation(), state0, quiet, ctx0
    )
    assert ended0 is not None and ended0.reason == "silent_finish"


def test_standing_task_gates_finish_session_and_soft_stops() -> None:
    curator = mock.MagicMock()
    curator.nodes.return_value = _standing_nodes()
    curator.cursor.return_value = None
    wf = _wf(mode="run", curator=curator, budget=None)
    state = _state()
    turn = _turn(number=2)
    turn.finish = finish_gates.FinishCall("finish_session", "all done")
    loop_advice.turn_finish_gates(wf, state, turn, _ctx(wf, state, 2))
    assert turn.finish is None  # revoked: the goal continues
    assert any("standing task" in getattr(n, "text", "") for n in turn.tool_results)
    # Soft stop: the plateau absorbs and the settled streak clears.
    state.ok_tool_calls += 1
    turn2 = _turn(number=3)
    turn2.stops.append(_plateau_stop())
    state.settled.idle = 9
    conv = loop_conversation.Conversation()
    wf.standing.absorb_soft_stop(state, turn2, conv)
    assert turn2.stops == []
    assert state.settled.idle == 0
    assert conv.to_wire()[-1]["content"][0]["text"] == (
        '<harness topic="standing">The standing task (b: keep hunting bugs) '
        "continues instead of ending the run (metric_plateau). Ready ordinary tasks take priority. "
        "The budget, turn cap and operator stop still apply.</harness>"
    )


def test_standing_absorb_refuses_without_a_ready_standing_task() -> None:
    curator = mock.MagicMock()
    curator.nodes.return_value = _typed({"a": {}})  # no standing node
    wf = _wf(mode="run", curator=curator, budget=None)
    assert wf.standing.absorb(_state(), reason="silent_finish", turn=1) is None


def test_standing_goal_seeds_a_standing_child_under_the_root() -> None:
    """`run --standing` reaches the graph as one standing child under the root, as steering."""
    curator = mock.MagicMock()
    curator.cursor.return_value = None
    root = _tn("a")
    curator.add_subtask.side_effect = [root, _tn("b", parent_id="a", standing=True)]
    curator.nodes.return_value = _typed({"a": {}})
    provider = mock.MagicMock()
    provider.call.return_value = _resp("done")
    wf = _wf(
        mode="run",
        curator=curator,
        standing_goal="keep hunting bugs",
        budget=None,
        provider=provider,
    )
    wf.run("t")
    drafts = [c.args[0].draft for c in curator.add_subtask.call_args_list]
    assert len(drafts) == 2  # the root, then the standing goal
    assert drafts[1].standing is True
    assert drafts[1].title == "keep hunting bugs"
    assert drafts[1].created_by == "steering"


def test_session_start_carries_the_operators_words_under_a_seed() -> None:
    """`run --from` composes a `<prior-run>` digest ahead of the operator's task.

    The session.start event carries the operator's words, not the digest's opening tag.
    """
    events: list[dict[str, Any]] = []

    class _Events:
        path = pathlib.Path("/tmp/x/logs.jsonl")

        def emit(self, event: journal.Event) -> None:
            events.append({"type": event.TYPE, **event.model_dump(mode="json", exclude_unset=True)})

    provider = mock.MagicMock()
    provider.call.return_value = _resp("done")
    wf = _wf(mode="run", budget=None, provider=provider, events=_Events())
    composed = (
        '<prior-run id="agile-echo-H2EWX5">\nThis digest describes an earlier agent6 session.\n'
        "## Task\nhow many functions?\n</prior-run>\n\n"
        "add a module docstring to calc.py"
    )
    wf.run(composed, operator_task="add a module docstring to calc.py")
    start = next(e for e in events if e["type"] == "session.start")
    assert start["user_task"] == "add a module docstring to calc.py"


def test_interactive_quiet_turn_parks_and_a_steer_continues_the_conversation() -> None:
    """Interactively, going quiet is a turn boundary: the run parks and a steer continues it.

    An immediate stop ends it as steer_abort.
    """
    steers = iter(["keep going: also cover sub()"])
    wf = _wf(
        mode="run",
        interactive=True,
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: True, steer_prompt=lambda: next(steers)
        ),
    )
    conv = loop_conversation.Conversation()
    state = _state(ever_edited=True, verify=verify_verdict.VerifyVerdict(ever_passed=True))
    parked = quiet_turns.handle_silent_finish(
        wf, "Done.", conv, state, _turn(number=4), _ctx(wf, _state())
    )
    assert parked is None  # steered onward, same conversation
    wire = conv.to_wire()
    assert "keep going: also cover sub()" in wire[-1]["content"][0]["text"]

    wf2 = _wf(
        mode="run",
        interactive=True,
        bridge=operator_bridge.OperatorBridge(
            stop=lambda: ipc.StopRequest(execution="turn", now=True)
        ),
    )
    ended = quiet_turns.handle_silent_finish(
        wf2,
        "Done.",
        loop_conversation.Conversation(),
        _state(ever_edited=True, verify=verify_verdict.VerifyVerdict(ever_passed=True)),
        _turn(number=4),
        _ctx(wf2, _state()),
    )
    assert ended is not None and ended.reason == "steer_abort"


def test_non_interactive_quiet_turn_still_ends_and_standing_outranks_the_park() -> None:
    # Non-interactive: unchanged silent_finish end.
    wf = _wf(mode="run", interactive=False)
    ended = quiet_turns.handle_silent_finish(
        wf,
        "Done.",
        loop_conversation.Conversation(),
        _state(ever_edited=True, verify=verify_verdict.VerifyVerdict(ever_passed=True)),
        _turn(number=4),
        _ctx(wf, _state()),
    )
    assert ended is not None and ended.reason == "silent_finish"
    # A standing goal outranks the park: the absorb nudge continues the run.
    curator = mock.MagicMock()
    curator.nodes.return_value = _standing_nodes()
    curator.cursor.return_value = None
    wf2 = _wf(mode="run", interactive=True, curator=curator, budget=None)
    conv = loop_conversation.Conversation()
    out = quiet_turns.handle_silent_finish(
        wf2,
        "Done.",
        conv,
        _state(ever_edited=True, verify=verify_verdict.VerifyVerdict(ever_passed=True)),
        _turn(number=4),
        _ctx(wf2, _state()),
    )
    assert out is None
    assert "standing task" in conv.to_wire()[-1]["content"][0]["text"]


def test_tier2_growth_floor_prevents_zero_growth_refire(tmp_path: pathlib.Path) -> None:
    """A restart that lands above the threshold does not re-summarize every turn.

    Tier-2 re-fires only after the context grew 25% past the last restart's size.
    """

    class SummarizerStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.calls += 1
            return _resp("PROGRESS SUMMARY: " + "s" * 4_000)  # bigger than the threshold

    summ = SummarizerStub()
    wf = _wf(
        root=tmp_path,
        compaction=compaction_window.CompactionSettings(
            summarizer="helper",
            helper_context_tokens=200000,
            helper=summ,
            drop_at_chars=2_000,
            summarize_at_chars=3_000,
        ),
    )
    state = _state()
    messages = _big_text_history("TASK: t", blocks=4, block_chars=1_000)
    assert _compact_via_wire(wf, messages, state=state) is True
    assert summ.calls == 1
    # The context exceeds the threshold, but with zero growth the next pass must not re-summarize.
    assert _compact_via_wire(wf, messages, state=state) is False
    assert summ.calls == 1
    # Real growth past the floor re-arms tier-2.
    for _ in range(6):
        messages.append({"role": "assistant", "content": [{"type": "text", "text": "y" * 1_000}]})
        messages.append({"role": "user", "content": [{"type": "text", "text": "go on"}]})
    assert _compact_via_wire(wf, messages, state=state) is True
    assert summ.calls == 2


def test_auto_commit_with_nothing_changed_emits_no_event(tmp_path: pathlib.Path) -> None:
    """A green verify with no new edits emits no commit event: chain_commit returns ""."""
    events: list[dict[str, Any]] = []
    wf = _wf(root=tmp_path, mode="run", per_turn=True)

    def _capture(event: journal.Event) -> None:
        events.append({"type": event.TYPE, **event.model_dump(exclude_unset=True)})

    wf.events = mock.MagicMock()
    wf.events.emit = _capture
    turn = _turn(number=3)
    turn.verify_just_passed = True
    turn.edit_since_verify_pass = False
    with mock.patch.object(run_chain.RunChain, "commit", return_value=""):
        loop_tools.turn_auto_commit_and_metric(wf, _state(), turn)
    assert [e for e in events if e["type"] == "checkpoint.committed"] == []
    assert turn.committed is False


def test_auto_commit_failure_surface_tells_the_truth(tmp_path: pathlib.Path) -> None:
    """The failure reporter is silent on the benign nothing-changed case and reports a GitError."""
    events: list[dict[str, Any]] = []
    wf = _wf(root=tmp_path, mode="run", per_turn=True)

    def _capture(event: journal.Event) -> None:
        events.append({"type": event.TYPE, **event.model_dump(exclude_unset=True)})

    wf.events = mock.MagicMock()
    wf.events.emit = _capture

    from agent6 import errors

    for benign in ("nothing to commit, working tree clean", "no changes added to commit"):
        wf.parts.checkpoints.report_failure(errors.GitError(benign), "s", turn=1)
    assert events == []  # a non-failure never claims to be one

    wf.parts.checkpoints.report_failure(
        errors.GitError("fatal: unable to write new index file"),
        "agent6 turn 2: fix",
        turn=2,
    )
    (evt,) = [e for e in events if e["type"] == "checkpoint.failed"]
    assert evt["turn"] == 2
    assert "unable to write" in evt["error"]
    assert evt["commit_subject"] == "agent6 turn 2: fix"


def _loop_config() -> Any:
    """The `[harness]` surface a driven loop reads, with no gate run by the harness."""
    return types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )


_TASK_WIRE = [{"role": "user", "content": [{"type": "text", "text": "TASK:\nt"}]}]


def _two_call_resp() -> provider_types.ProviderResponse:
    """One assistant message holding two tool calls, `call-a` then `call-b`."""
    blocks = [
        {"type": "tool_use", "id": "call-a", "name": "read_file", "input": {"path": "a"}},
        {"type": "tool_use", "id": "call-b", "name": "run_command", "input": {"argv": ["x"]}},
    ]
    return provider_types.ProviderResponse(
        text="",
        tool_uses=tuple({"id": b["id"], "name": b["name"], "input": b["input"]} for b in blocks),
        stop_reason="tool_use",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": blocks},
    )


def test_turn_marker_covers_dispatch_and_clears_after_the_snapshot(tmp_path: pathlib.Path) -> None:
    """The in-flight record is on disk while tools dispatch and gone after the snapshot."""
    marker = tmp_path / loop_snapshot.TURN_IN_FLIGHT_NAME
    seen: list[loop_snapshot.TurnInFlight | None] = []

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            self.calls += 1
            if self.calls == 1:
                return _tool_resp("run_verify_command")
            return _tool_resp("finish_session", {"summary": "done"}, tool_id="tool-2")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            seen.append(loop_snapshot.read_turn_marker(marker))
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=0, stdout="", stderr="", duration_s=0.1, exec_failed=False
                )
            return tools_results.RawResult(
                {"acknowledged": True, "summary": raw_input.get("summary", "")}
            )

    wf = _wf(
        root=tmp_path,
        config=_loop_config(),
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        max_turns=3,
        resume_state_path=tmp_path / "loop_state.json",
    )
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="abc1234567890"):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(_TASK_WIRE),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.completed is True
    first, last = seen[0], seen[-1]
    assert first is not None and (first.turn, first.results) == (1, ())  # live during dispatch
    assert [b["name"] for b in first.assistant] == ["run_verify_command"]
    assert last is not None and last.turn == 2  # the second turn's own record
    assert not marker.exists()  # a clean end leaves nothing


def test_an_end_declared_mid_turn_clears_the_turn_marker(tmp_path: pathlib.Path) -> None:
    """An execution that ends itself while a turn's tools dispatch leaves no in-flight record.

    A run that stopped at "verify command unexecutable" kept the record, so its resume treated a
    clean end as a death mid-turn.
    """
    from agent6.tools import tool_errors

    marker = tmp_path / loop_snapshot.TURN_IN_FLIGHT_NAME

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            return _tool_resp("run_verify_command")

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            assert marker.exists()
            raise tool_errors.OperatorCommandUnexecutableError("verify command 'npm' not in jail")

    wf = _wf(
        root=tmp_path,
        config=_loop_config(),
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        max_turns=3,
        resume_state_path=tmp_path / "loop_state.json",
    )
    result = loop_drive.drive_loop(
        wf,
        system="system",
        conversation=loop_conversation.Conversation.from_wire(_TASK_WIRE),
        tool_calls=0,
        start_turn=1,
        root_task_id=None,
        original_task="t",
    )
    assert result.reason == "verify_command_unexecutable"
    assert not marker.exists()


class _Died(BaseException):
    """Stands in for the process dying: no handler in the loop catches it."""


def _die_in_the_second_call(tmp_path: pathlib.Path) -> pathlib.Path:
    """Drive one turn of two calls whose second never returns; return the snapshot path."""
    snapshot_path = tmp_path / "loop_state.json"

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            return _two_call_resp()

    class DispatcherStub(_StubDispatcher):
        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "run_command":
                raise _Died
            return tools_results.RawResult({"content": "the file"})

    wf = _wf(
        root=tmp_path,
        config=_loop_config(),
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        max_turns=3,
        resume_state_path=snapshot_path,
    )
    with pytest.raises(_Died):
        loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(_TASK_WIRE),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    return snapshot_path


@mock.patch.object(loop_opening, "prepare_prompt", harness_env.fixed_prompt)
def test_a_resume_after_a_death_mid_turn_does_not_run_the_cut_off_call_again(
    tmp_path: pathlib.Path,
) -> None:
    """A resume after a death mid-turn hands the model the turn, its cut-off call unrun.

    The resume re-entered at the model call before the turn, so the model issued the same calls
    and a command that had half run ran again.
    """
    import json

    snapshot_path = _die_in_the_second_call(tmp_path)
    marker = tmp_path / loop_snapshot.TURN_IN_FLIGHT_NAME
    assert marker.exists()
    sent: list[list[dict[str, Any]]] = []
    dispatched: list[str] = []

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            sent.append(kwargs["messages"])
            return _tool_resp("finish_session", {"summary": "done"}, tool_id="tool-9")

    class DispatcherStub(_StubDispatcher):
        def set_run_root_node_id(self, _node_id: str) -> None:
            return None

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            dispatched.append(name)
            return tools_results.RawResult({"acknowledged": True, "summary": "done"})

    wf = _wf(
        root=tmp_path,
        config=_loop_config(),
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        max_turns=3,
        resume_state_path=snapshot_path,
    )
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="abc1234567890"):
        result = wf.resume()

    assert result.completed is True
    assert dispatched == ["finish_session"]  # neither call of the dead turn ran again
    # The dead turn's calls and answers; the verify fact notice follows them.
    position = next(i for i, m in enumerate(sent[0]) if m["role"] == "assistant")
    assistant, answers = sent[0][position], sent[0][position + 1]
    assert [b["id"] for b in assistant["content"]] == ["call-a", "call-b"]
    returned, cut_off = answers["content"][0], answers["content"][1]
    assert (returned["tool_use_id"], cut_off["tool_use_id"]) == ("call-a", "call-b")
    assert "the file" in returned["content"]  # the call that returned keeps its result
    assert cut_off["content"] == json.dumps(
        {"error": "run_command was interrupted before it returned and was not re-run"}
    )
    assert result.turns == 2  # the dead turn is turn 1; the resume opens turn 2
    assert not marker.exists()


@mock.patch.object(loop_opening, "prepare_prompt", harness_env.fixed_prompt)
def test_a_death_before_the_resumed_call_keeps_the_interrupted_turn(tmp_path: pathlib.Path) -> None:
    """The interrupted turn is in the snapshot before the resumed execution does anything else.

    A resume that died or ended before its first model call would otherwise leave a snapshot from
    before the turn and no record of it, and the next resume would run the turn's calls again.
    """
    snapshot_path = _die_in_the_second_call(tmp_path)

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            raise _Died

    wf = _wf(
        root=tmp_path,
        config=_loop_config(),
        provider=ProviderStub(),
        dispatcher=_StubDispatcher(),
        max_turns=3,
        resume_state_path=snapshot_path,
    )
    with pytest.raises(_Died):
        wf.resume()
    snap = loop_snapshot.load_session_snapshot(snapshot_path)
    assert snap.next_turn == 2
    answers = next(
        m for m in reversed(snap.messages) if m["content"][0].get("type") == "tool_result"
    )
    assert [b["tool_use_id"] for b in answers["content"]] == ["call-a", "call-b"]


def test_a_resume_clears_a_marker_whose_turn_completed(tmp_path: pathlib.Path) -> None:
    """A record of a turn the snapshot already holds is dropped, the conversation untouched."""
    snapshot_path = tmp_path / "loop_state.json"
    snapshot_path.write_text(
        loop_snapshot.SessionSnapshot(
            observed=None,
            messages=_TASK_WIRE,
            tool_calls=0,
            next_turn=5,
            root_task_id=None,
            original_task="t",
            verify_command=(),
        ).model_dump_json(),
        encoding="utf-8",
    )
    marker = tmp_path / loop_snapshot.TURN_IN_FLIGHT_NAME
    loop_snapshot.write_turn_marker(
        marker,
        loop_snapshot.TurnInFlight(turn=3, assistant=tuple(_two_call_resp().raw["content"])),
    )
    sent: list[list[dict[str, Any]]] = []

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            sent.append(kwargs["messages"])
            return _resp("done")

    wf = _wf(root=tmp_path, provider=ProviderStub(), resume_state_path=snapshot_path)
    result = wf.resume()
    assert result.turns == 5
    assert len(sent[0]) == 2  # the task and the budget line: nothing folded in
    assert not marker.exists()


def test_a_resume_names_an_in_flight_record_that_does_not_parse(tmp_path: pathlib.Path) -> None:
    """A record another agent6 version wrote was dropped without a word; the log names the drop."""
    snapshot_path = tmp_path / "loop_state.json"
    snapshot_path.write_text(
        loop_snapshot.SessionSnapshot(
            observed=None,
            messages=_TASK_WIRE,
            tool_calls=0,
            next_turn=5,
            root_task_id=None,
            original_task="t",
            verify_command=(),
        ).model_dump_json(),
        encoding="utf-8",
    )
    marker = tmp_path / loop_snapshot.TURN_IN_FLIGHT_NAME
    marker.write_text('{"turn": "five"}', encoding="utf-8")
    logged: list[str] = []

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            return _resp("done")

    wf = _wf(
        root=tmp_path,
        provider=ProviderStub(),
        resume_state_path=snapshot_path,
        logger=logged.append,
    )
    assert wf.resume().turns == 5
    assert [line for line in logged if "in-flight" in line] == [
        "[agent6] LOOP: dropped an in-flight turn record that does not parse: turn: Input should be"
        " a valid integer, unable to parse string as an integer; assistant: Field required"
    ]
    assert not marker.exists()


def test_steer_exit_ends_steer_exit_and_suppresses_the_follow_up() -> None:
    """The pause menu's /exit stops the run with its own end reason, skipping the "next:" prompt."""
    import json

    from agent6.ui.cli import session_prompt

    ev = _EventCapture()
    wf = _wf(
        mode="run",
        events=ev,
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: True, steer_prompt=lambda: "exit"
        ),
    )
    result = wf.steering.handle(loop_conversation.Conversation(), 3, _state())
    assert result == "exit"
    out = loop_steer.steer_outcome(wf, "exit", 3, _state())
    assert out is not None and out.reason == "steer_exit" and out.completed is False
    ends = [e for e in ev.events if e["type"] == "session.stop"]
    assert ends and ends[-1]["reason"] == "steer_exit"
    assert session_status.status_word(
        finished=True, verification="unverified", stop_reason="steer_exit"
    ) == (
        "stopped",
        "",
    )

    # The log-derived follow-up gate: steer_exit never re-opens the prompt.
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        (d / "loop_state.json").write_text("{}", encoding="utf-8")
        (d / "logs.jsonl").write_text(
            json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
            + "\n"
            + json.dumps(
                {"type": "session.stop", "reason": "steer_exit", "verification": "unverified"}
            )
            + "\n",
            encoding="utf-8",
        )
        assert session_prompt.follow_up_on_offer(d) is False
        (d / "logs.jsonl").write_text(
            json.dumps({"type": "session.start", "mode": "run", "user_task": "t"})
            + "\n"
            + json.dumps(
                {"type": "session.stop", "reason": "steer_abort", "verification": "unverified"}
            )
            + "\n",
            encoding="utf-8",
        )
        assert session_prompt.follow_up_on_offer(d) is True


@pytest.mark.parametrize("typed", ["/exit", "/stop"])
@pytest.mark.parametrize("last", [False, True], ids=["a-call-follows", "last-call"])
def test_exit_at_the_pause_of_a_command_ends_steer_exit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, typed: str, last: bool
) -> None:
    """`/exit` typed while a command ran waited for the command and the turn's other calls.

    A stop filed beside it ended the run `steer_abort`, and the next prompt opened.
    """
    import signal

    from agent6.ui.cli import menu_input, session_prompt, steer_tty

    def line(_text: str, **_kw: object) -> str:
        return typed

    monkeypatch.setattr(steer_tty, "tty_message", _noop)
    monkeypatch.setattr(steer_tty, "tty_prompt", line)
    monkeypatch.setattr(menu_input, "menu_capable", lambda: False)
    start = {"type": "session.start", "mode": "run", "user_task": "t"}
    (tmp_path / "logs.jsonl").write_text(json.dumps(start) + "\n", encoding="utf-8")
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    process.write_worker_pid(tmp_path, os.getpid(), "turn")
    stop = ipc.StopReader(tmp_path, "turn")
    pause = steer_tty.install_steer_sigint(events, tmp_path)
    ran: list[str] = []
    calls = [
        {"type": "tool_use", "id": "call-a", "name": "run_command", "input": {"argv": ["sleep"]}},
        {"type": "tool_use", "id": "call-b", "name": "read_file", "input": {"path": "a"}},
    ][: 1 if last else 2]

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            return provider_types.ProviderResponse(
                text="",
                tool_uses=tuple({k: c[k] for k in ("id", "name", "input")} for c in calls),
                stop_reason="tool_use",
                input_tokens=1,
                output_tokens=1,
                cache_read_tokens=0,
                cache_write_tokens=0,
                raw={"content": calls},
            )

    class DispatcherStub(_StubDispatcher):
        execution_id = "turn"

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            del raw_input, origin
            ran.append(name)
            # The command's wait: Ctrl-C, the line typed at its pause, then the stop it reads.
            ctrl_c = signal.getsignal(signal.SIGINT)
            assert callable(ctrl_c)
            ctrl_c(signal.SIGINT, None)
            pause.command_pause()
            cut = bool((request := stop()) and request.now)
            return tools_results.ExecResult(
                returncode=-15 if cut else 0,
                stdout="",
                stderr="",
                duration_s=8.0,
                exec_failed=False,
                stopped_by_operator=cut,
            )

    try:
        wf = _wf(
            root=tmp_path,
            config=_loop_config(),
            provider=ProviderStub(),
            dispatcher=DispatcherStub(),
            events=events,
            bridge=operator_bridge.OperatorBridge(
                steer_requested=pause.requested,
                steer_clear=pause.clear,
                steer_prompt=pause.prompt,
                stop=stop,
            ),
            max_turns=3,
            resume_state_path=tmp_path / "loop_state.json",
        )
        with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="abc1234567890"):
            result = loop_drive.drive_loop(
                wf,
                system="system",
                conversation=loop_conversation.Conversation.from_wire(_TASK_WIRE),
                tool_calls=0,
                start_turn=1,
                root_task_id=None,
                original_task="t",
            )
    finally:
        pause.restore()
    assert ran == ["run_command"]  # the turn's later call did not run
    leaving = typed == "/exit"
    assert result.reason == ("steer_exit" if leaving else "steer_abort")
    assert "; running command was cut short" in result.summary
    assert session_prompt.follow_up_on_offer(tmp_path) is not leaving
    rows = [json.loads(row) for row in (tmp_path / "logs.jsonl").read_text().splitlines()]
    assert [row["reason"] for row in rows if row["type"] == "session.stop"] == [result.reason]
    assert any(row["type"] == "steer.exited" for row in rows) is leaving
    # The exit is taken with the stop: no verb waits in the slot for another execution.
    assert not ipc_steer.steer_answer_written(tmp_path)
    assert not ipc_steer.steer_request_pending(tmp_path)


@pytest.mark.parametrize("case", ["parent", "unrequested"])
def test_a_stop_is_an_exit_only_for_the_operators_own_waiting_exit(
    tmp_path: pathlib.Path, case: str
) -> None:
    """A parent's stop keeps its `stopped_by`, and an `exit` no request names is not waiting."""
    ipc_steer.write_steer_answer(tmp_path, "exit")
    if case == "parent":
        assert ipc_steer.request_steer(tmp_path)
    by: child_records.StoppedBy = "parent" if case == "parent" else ""
    wf = _wf(
        events=event_log.EventSink(tmp_path / "logs.jsonl"),
        bridge=operator_bridge.OperatorBridge(
            stop=lambda: ipc.StopRequest(execution="turn", now=True, by=by)
        ),
    )
    ended = loop_steer.operator_stop(wf, 4, _state())
    assert ended is not None and ended.reason == "steer_abort"
    assert ipc_steer.peek_steer_answer(tmp_path) == "exit"


def test_an_adopted_gate_that_cannot_run_is_un_adopted(tmp_path: pathlib.Path) -> None:
    """An adopted verify whose first failure is an unrunnable signature is dropped again.

    Exit 127, or the adopted `-m` module missing: the model is told, the manifest re-pins gateless,
    and that argv is never re-adopted; a configured gate stays red.
    """
    from agent6.config import model as config_model

    argv = ("python3", "-m", "pytest", "-q")
    events = event_log.EventSink(tmp_path / "logs.jsonl")
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    wf = _wf(
        root=tmp_path,
        config=config_model.Config(),  # The run adopts the argv below.
        provider=mock.MagicMock(),
        dispatcher=dispatcher,
        events=events,
    )
    st = _state()
    st.verify.adopted = argv
    turn = _turn(number=4)
    wf.parts.gate.note_result(
        st,
        turn,
        tools_results.ExecResult(
            returncode=1,
            stdout="",
            stderr="/usr/bin/python3: No module named pytest",
            duration_s=0.03,
            exec_failed=False,
        ),
    )
    assert wf.parts.gate.command(st.verify) == ()
    dispatcher.drop_verify_command.assert_called_once()
    assert st.verify.adopted == () and argv in st.verify.unadoptable
    texts = [it.text for it in turn.tool_results if isinstance(it, loop_conversation.Notice)]
    assert any(t.startswith('<harness topic="verify">The adopted verify command') for t in texts)
    assert not st.verify.broken_warned
    # No verdict: the turn is not "verify failed" (the panel and checkpoint logic key on the flag).
    assert turn.verify_just_failed is False
    # The row keeps what was dropped and why, for the line the conversation shows.
    dropped = json.loads(events.path.read_text(encoding="utf-8"))
    assert dropped["type"] == "verify.resolved"
    assert event_log.payload(dropped) == {
        "command": [],
        "source": "unadopted",
        "turn": 4,
        "dropped": list(argv),
        "why": "no module named pytest",
    }
    assert dropped["why"] in next(t for t in texts if "The adopted verify command" in t)

    # A configured gate with the same failure stays a red verify; nothing is un-adopted.
    wf2 = _wf(
        root=tmp_path,
        config=config_model.Config().with_verify_command(argv),
        provider=mock.MagicMock(),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
    )
    st2 = _state()
    turn2 = _turn(number=2)
    wf2.parts.gate.note_result(
        st2,
        turn2,
        tools_results.ExecResult(
            returncode=1,
            stdout="",
            stderr="No module named pytest",
            duration_s=0.03,
            exec_failed=False,
        ),
    )
    assert wf2.parts.config.harness.verify.command == argv and st2.verify.broken_warned


def test_a_skill_command_steer_expands_in_the_loop(tmp_path: pathlib.Path) -> None:
    """`/<skill> [args]` from any composer injects the skill's full text as the instruction.

    A slash word that is no skill stays an ordinary steer.
    """
    from agent6.context import skills

    skill = skills.Skill(
        name="caveman", description="Use when grunting.", dir=tmp_path, text="GRUNT"
    )
    prompts = iter(["/caveman lite", "/nosuch thing"])
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.resolved_skills.return_value = skills.ResolvedSkills(
        enabled=(skill,), always=(), warnings=("one skill dir is unreadable",)
    )
    events = mock.MagicMock()
    wf = _wf(
        root=tmp_path,
        provider=mock.MagicMock(),
        dispatcher=dispatcher,
        events=events,
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: True,
            steer_prompt=lambda: next(prompts),
            steer_clear=lambda: None,
        ),
    )
    wf.mode = "run"
    st = _state()
    conv = mock.MagicMock()
    assert wf.steering.handle(conv, 1, st) is None
    # The steer reads the cached resolution: the assembly warnings are not re-emitted per steer.
    assert not [c for c in events.emit.call_args_list if c.args[:1] == ("skills.warning",)]
    injected = conv.notice.call_args.args[0]
    assert "Apply the operator-installed skill 'caveman'" in injected
    assert (
        "Skill arguments: lite" in injected
        and '<skill name="caveman">\nGRUNT\n</skill>' in injected
    )
    assert wf.steering.handle(conv, 2, st) is None
    assert "/nosuch thing" in conv.notice.call_args.args[0]


def _metric_repo(repo: pathlib.Path) -> str:
    """A one-commit git repo; returns HEAD's sha (a run's chain_fallback_parent)."""
    repo.mkdir(parents=True)
    for argv in (
        ["git", "init", "-q", "-b", "main"],
        ["git", "config", "user.email", "t@example.com"],
        ["git", "config", "user.name", "t"],
    ):
        subprocess.run(argv, cwd=repo, check=True)
    (repo / "x.txt").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "x.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def _metric_wf(
    repo: pathlib.Path, base: str, dispatcher: mock.MagicMock, *, commit_per_turn: bool = True
) -> loop.Harness:
    """A gateless run with an operator metric on a chain."""
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(
                repo,
                ref="refs/agent6/metric-run/head",
                fallback_parent=base,
                per_turn=commit_per_turn,
            ),
            config=config_model.Config(),
            provider=mock.MagicMock(),
        ),
        dispatcher=dispatcher,
        logger=_silent,
        mode="run",
    )
    wf.dispatcher.metric = directive.parse_metric_spec("maximize 'SCORE: ([0-9.]+)' -- score.sh")
    return wf


def _metric_result(score: float) -> tools_results.MetricResult:
    return tools_results.MetricResult(
        returncode=0,
        stdout=f"SCORE: {score}\n",
        stderr="",
        duration_s=0.1,
        exec_failed=False,
        score=score,
    )


def _edited_turn(turn: int) -> loop_state.TurnState:
    turn_state = loop_state.TurnState(
        number=turn,
        resp=_resp(""),
        assistant=loop_conversation.AssistantMessage(raw_content=(), tool_uses=()),
    )
    turn_state.edited = True
    return turn_state


def test_the_workers_own_metric_call_is_not_re_run_by_the_harness(tmp_path: pathlib.Path) -> None:
    """The worker's manual metric reading stamps the tree it covers, so the auto path skips it.

    Otherwise the operator's benchmark ran twice per turn over one tree, and the duplicate read as
    "not a new best".
    """
    repo = tmp_path / "repo"
    base = _metric_repo(repo)
    dispatched: list[str] = []
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", operator_wait_s=0.0
    )

    def dispatch(name: str, _args: dict[str, Any]) -> tools_results.MetricResult:
        dispatched.append(name)
        return _metric_result(42.0)

    dispatcher.dispatch.side_effect = dispatch
    wf = _metric_wf(repo, base, dispatcher, commit_per_turn=False)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    turn = _edited_turn(1)
    (repo / "x.txt").write_text("an improvement\n", encoding="utf-8")

    tool_effects.note(wf, state, turn, "run_metric_command", _metric_result(42.0), {})
    loop_tools.turn_auto_commit_and_metric(wf, state, turn)

    assert dispatched == [], "the harness re-ran the operator's metric over an unchanged tree"
    assert [s.score for s in state.metric.history] == [42.0]
    assert "not a new best" not in (turn.metric_feedback or "")
    # The next turn reads the same tree: still one reading per state of it.
    later = loop_state.TurnState(
        number=2,
        resp=_resp(""),
        assistant=loop_conversation.AssistantMessage(raw_content=(), tool_uses=()),
    )
    loop_tools.turn_auto_commit_and_metric(wf, state, later)
    assert dispatched == []
    assert [s.score for s in state.metric.history] == [42.0]


def test_three_real_improvements_do_not_read_as_a_plateau(tmp_path: pathlib.Path) -> None:
    """Three strictly better readings are not a plateau: a sample never ties with itself."""
    repo = tmp_path / "repo"
    base = _metric_repo(repo)
    score = {"v": 41.0}
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", operator_wait_s=0.0
    )

    def dispatch(_name: str, _args: dict[str, Any]) -> tools_results.MetricResult:
        return _metric_result(score["v"])

    dispatcher.dispatch.side_effect = dispatch
    wf = _metric_wf(repo, base, dispatcher)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    plateaus: list[str] = []
    for i in (1, 2, 3):
        score["v"] = 41.0 + i
        (repo / "x.txt").write_text(f"improvement {i}\n", encoding="utf-8")
        turn = _edited_turn(i)
        tool_effects.note(wf, state, turn, "run_metric_command", _metric_result(score["v"]), {})
        loop_tools.turn_auto_commit_and_metric(wf, state, turn)
        if turn.metric_plateau_finish is not None:
            plateaus.append(turn.metric_plateau_finish)

    assert [s.score for s in state.metric.history] == [42.0, 43.0, 44.0]
    assert plateaus == []


def _nudged_at(
    wf: loop.Harness, repo: pathlib.Path, state: loop_state.LoopState, *, gated: bool
) -> int | None:
    """The turn the settled nudge goes out at, or None within a generous window."""
    (repo / "x.txt").write_text("the worker's finished work\n", encoding="utf-8")
    first = _edited_turn(1)
    if gated:
        state.verify.note_pass()
        first.verify_just_passed = True
    loop_tools.turn_auto_commit_and_metric(wf, state, first)
    guards.verify_settled(first, state, _ctx(wf, state, 1))
    for i in range(2, 36):
        turn = loop_state.TurnState(
            number=i,
            resp=_resp(""),
            assistant=loop_conversation.AssistantMessage(raw_content=(), tool_uses=()),
        )
        loop_tools.turn_auto_commit_and_metric(wf, state, turn)
        if isinstance(guards.verify_settled(turn, state, _ctx(wf, state, i)), advice.Nudge):
            return i
    return None


@pytest.mark.parametrize("gated", [True, False])
def test_the_settled_nudge_still_comes_without_per_turn_commits(
    tmp_path: pathlib.Path, gated: bool
) -> None:
    """With `[git].commit_per_turn = false` progress is a changed tree; an editing turn seeds.

    The chain never advances, so a dirty worktree is not progress and a gateless run is still
    nudged.
    """

    def wf_for(repo: pathlib.Path, base: str, *, commit_per_turn: bool) -> loop.Harness:
        return loop.Harness(
            build_parts=functools.partial(
                driver_parts.assemble,
                chain=run_chain.RunChain(
                    repo,
                    ref="refs/agent6/settled-run/head",
                    fallback_parent=base,
                    per_turn=commit_per_turn,
                ),
                config=config_model.Config.model_validate(
                    {
                        "models": {"default": {"settled_notice_after_turns": 3}},
                        "harness": {
                            "verify": {"command": ["true"] if gated else []},
                        },
                    }
                ),
                provider=mock.MagicMock(),
            ),
            dispatcher=mock.MagicMock(
                last_verification=None, execution_id="execution", verify_withheld=False
            ),
            logger=_silent,
            mode="run",
        )

    repo = tmp_path / "repo"
    on = wf_for(repo, _metric_repo(repo), commit_per_turn=True)
    baseline = _nudged_at(
        on, repo, loop_state.LoopState(original_task="t", tool_calls=0), gated=gated
    )
    assert baseline is not None

    repo2 = tmp_path / "repo2"
    off = wf_for(repo2, _metric_repo(repo2), commit_per_turn=False)
    state = loop_state.LoopState(original_task="t", tool_calls=0)

    assert _nudged_at(off, repo2, state, gated=gated) == baseline


@pytest.mark.parametrize(
    ("label", "standing", "created_by"),
    [("standing run", True, "steering"), ("patience finish", False, "planner")],
)
def test_the_root_passes_with_an_open_child(
    tmp_path: pathlib.Path, label: str, standing: bool, created_by: str
) -> None:
    """A completed run marks its root passed; the container rule exempts the root.

    A `--standing` goal never passes by design, and a finish can leave a subtask open.
    """
    from agent6.graph import curator as graph_curator
    from agent6.graph import models
    from agent6.sessions import layout

    actor: models.NodeActor = "steering" if created_by == "steering" else "planner"
    curator = graph_curator.GraphCurator(
        layout.SessionLayout(state_dir=tmp_path / ".agent6", session_id="run1")
    )
    root = curator.add_subtask(
        models.AddSubtaskIntent(
            parent_id=None,
            draft=models.TaskNodeDraft(title="run root", depends_on=(), created_by="planner"),
        )
    )
    curator.add_subtask(
        models.AddSubtaskIntent(
            parent_id=root.id,
            draft=models.TaskNodeDraft(
                title=label, depends_on=(), created_by=actor, standing=standing
            ),
        )
    )
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=config_model.Config(),
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=_silent,
        mode="run",
        curator=curator,
    )

    loop_finish.pass_pending_root_tasks(wf)

    assert curator.nodes()[root.id].status == "passed"


def test_the_focus_surface_fits_a_standing_task(tmp_path: pathlib.Path) -> None:
    """With nothing ordinary ready the focus falls back to the standing goal, unpassable."""
    from agent6.graph import curator as graph_curator
    from agent6.graph import models
    from agent6.sessions import layout

    curator = graph_curator.GraphCurator(
        layout.SessionLayout(state_dir=tmp_path / ".agent6", session_id="run1")
    )
    root = curator.add_subtask(
        models.AddSubtaskIntent(
            parent_id=None,
            draft=models.TaskNodeDraft(title="run root", depends_on=(), created_by="planner"),
        )
    )
    standing = curator.add_subtask(
        models.AddSubtaskIntent(
            parent_id=root.id,
            draft=models.TaskNodeDraft(
                title="keep the fleet green", depends_on=(), created_by="steering", standing=True
            ),
        )
    )
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=config_model.Config.model_validate(
                {"models": {"default": {"task_stuck_notice_after_turns": 20}}}
            ),
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(
            last_verification=None, execution_id="execution", verify_withheld=False
        ),
        logger=_silent,
        mode="run",
        curator=curator,
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    conversation = loop_conversation.Conversation()
    conversation.notice("TASK: keep the fleet green")

    for _ in range(wf.parts.driver.task_stuck_notice_after_turns + 2):
        loop_prepare.maybe_surface_current_task(wf, conversation, state)

    texts = [
        item.text
        for message in conversation.messages
        if isinstance(message, loop_conversation.UserMessage)
        for item in message.items
        if isinstance(item, loop_conversation.Notice)
    ]
    banner = next(t for t in texts if t.startswith('<harness topic="focus">'))
    assert banner == (
        f'<harness topic="focus">Current task ({standing.id}): keep the fleet green\n'
        "This is a standing task. It never passes; only the operator retires it. "
        f"A {tools_schema.FinishSessionInput.TOOL_NAME} while it is ready can return the run to it."
        "</harness>"
    )
    assert not any(t.startswith('<harness topic="task">You have spent') for t in texts)


def test_a_turn_declaring_two_ends_reviewers_the_panel_once(tmp_path: pathlib.Path) -> None:
    """One turn's end is reviewed once: a surviving finish skips the plateau's end gates."""

    def _tool_use(name: str, call_id: str, args: dict[str, Any]) -> provider_types.ProviderResponse:
        block = {"type": "tool_use", "id": call_id, "name": name, "input": args}
        return provider_types.ProviderResponse(
            text="",
            tool_uses=({"id": call_id, "name": name, "input": args},),
            stop_reason="tool_use",
            input_tokens=1,
            output_tokens=1,
            cache_read_tokens=0,
            cache_write_tokens=0,
            raw={"content": [block]},
        )

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.calls += 1
            if self.calls == 8:
                blocks: list[dict[str, Any]] = [
                    {"type": "tool_use", "id": "v8", "name": "run_verify_command", "input": {}},
                    {
                        "type": "tool_use",
                        "id": "f8",
                        "name": "finish_session",
                        "input": {"summary": "done"},
                    },
                ]
                return provider_types.ProviderResponse(
                    text="",
                    tool_uses=tuple(
                        {"id": b["id"], "name": b["name"], "input": b["input"]} for b in blocks
                    ),
                    stop_reason="tool_use",
                    input_tokens=1,
                    output_tokens=1,
                    cache_read_tokens=0,
                    cache_write_tokens=0,
                    raw={"content": blocks},
                )
            return _tool_use("run_verify_command", f"v{self.calls}", {})

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.scores = iter([100.0, 80.0, 60.0, 50.0, 50.0, 50.0, 50.0, 50.0])

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "run_verify_command":
                return tools_results.ExecResult(
                    returncode=0, stdout="", stderr="", duration_s=0.1, exec_failed=False
                )
            if name == "run_metric_command":
                score = next(self.scores)
                return tools_results.MetricResult(
                    returncode=0,
                    stdout=f"CYCLES: {score:g}\n",
                    stderr="",
                    duration_s=0.1,
                    exec_failed=False,
                    score=score,
                )
            if name == "finish_session":
                return tools_results.FinishSessionResult(
                    summary_text=str(raw_input.get("summary", "")), result=None
                )
            raise AssertionError(f"unexpected tool: {name}")

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        metric=directive.parse_metric_spec(r"minimize -- score"),
        root=tmp_path,
        config=config,
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        max_turns=10,
        review=review_gate.ReviewSettings(
            when="finish",
            reviewers=[object()],  # pyrefly: ignore[bad-argument-type]
        ),
    )
    panels: list[str] = []

    def fake_panel(
        self: review_gate.ReviewGate, state: Any, *, trigger: str, turn: int
    ) -> review_gate.CritiqueResult:
        del self, state, turn
        panels.append(trigger)
        return review_gate.CritiqueResult(text="No blocking findings.", satisfied=True)

    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\noptimize"}]}]
    with (
        mock.patch(
            "agent6.vcs.git.merge_ops.chain_commit", side_effect=[f"sha{i}" for i in range(1, 20)]
        ),
        mock.patch.object(review_gate.ReviewGate, "critique", fake_panel),
    ):
        result = loop_drive.drive_loop(
            wf,
            system="system",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.reason == "metric_plateau"
    assert panels == ["finish"]


def test_a_gate_nobody_may_run_leaves_the_run_gateless_for_commits(tmp_path: pathlib.Path) -> None:
    """`run_commands = "deny"` withholds the verify gate from the harness and the model alike.

    Gate presence has one owner, so under `verify = "turn"` editing turns still commit.
    """

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.calls += 1
            if self.calls == 1:
                return _tool_resp("apply_edit", {"path": "x", "edits": []}, tool_id="e1")
            return _tool_resp("finish_session", {"summary": "done"}, tool_id="f1")

    class DispatcherStub(_StubDispatcher):
        @override
        def command_policy(self) -> str:
            return "deny"

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "finish_session":
                return tools_results.FinishSessionResult(
                    summary_text=str(raw_input.get("summary", "")), result=None
                )
            return tools_results.ExecResult(
                returncode=0, stdout="ok", stderr="", duration_s=0.1, exec_failed=False
            )

    config = types.SimpleNamespace(
        sandbox=types.SimpleNamespace(hide_paths=()),
        git=_GIT_STUB,
        budget=types.SimpleNamespace(max_usd=10.0, max_tokens_fallback=2_000_000),
        models=turn_context.role_models(verify="turn"),
        harness=types.SimpleNamespace(
            standing_patience=-1,
            **turn_context.GUARD_DEFAULTS,
            verify=types.SimpleNamespace(
                at_start=True,
                retries=2,
                command=("true",),
                timeout_s=60.0,
            ),
        ),
    )
    wf = _wf(
        root=tmp_path,
        config=config,
        mode="run",
        provider=ProviderStub(),
        dispatcher=DispatcherStub(),
        max_turns=5,
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\ndo it"}]}]
    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", return_value="sha1") as commit:
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.reason == "finish_session"
    assert commit.call_count >= 1  # the edit was committed as a checkpoint


def test_a_denied_gate_is_never_replaced_by_an_adopted_one(tmp_path: pathlib.Path) -> None:
    """A configured gate the operator denied makes the run gateless for its commits, unadopted."""
    from agent6.sessions import event_log
    from agent6.tools import tool_errors

    (tmp_path / "AGENTS.md").write_text(
        "# AGENTS.md\n\n## Verify command\n\n```bash\necho ok\n```\n", encoding="utf-8"
    )

    class ProviderStub:
        def __init__(self) -> None:
            self.calls = 0

        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            del kwargs
            self.calls += 1
            if self.calls <= 3:
                return _tool_resp(
                    "apply_edit", {"path": "x", "edits": []}, tool_id=f"e{self.calls}"
                )
            return _tool_resp("finish_session", {"summary": "done"}, tool_id="f1")

    class DispatcherStub(_StubDispatcher):
        def __init__(self) -> None:
            self.adopted: list[tuple[str, ...]] = []

        def run_verify(self, *, extra_argv: tuple[str, ...] = ()) -> tools_results.ExecResult:
            del extra_argv
            raise tool_errors.ToolDeniedError("operator denied the verify gate")

        def adopt_verify_command(self, argv: tuple[str, ...]) -> bool:
            self.adopted.append(tuple(argv))
            return True

        def dispatch(
            self, name: str, raw_input: dict[str, Any], *, origin: object = None
        ) -> tools_results.ToolResult:
            if name == "finish_session":
                return tools_results.FinishSessionResult(
                    summary_text=str(raw_input.get("summary", "")), result=None
                )
            return tools_results.ExecResult(
                returncode=0, stdout="ok", stderr="", duration_s=0.1, exec_failed=False
            )

    cfg = config_model.Config.model_validate(
        {
            "models": {"default": {"verify": "turn"}},
            "harness": {
                "verify": {"command": ["configured-gate"]},
            },
        }
    )
    dispatcher = DispatcherStub()
    events_path = tmp_path / "logs.jsonl"
    wf = _wf(
        root=tmp_path,
        config=cfg,
        provider=ProviderStub(),
        dispatcher=dispatcher,
        events=event_log.EventSink(events_path),
        max_turns=8,
        mode="run",
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "TASK:\ndo it"}]}]
    shas = iter(f"sha{i}" for i in range(1, 20))

    def _next_sha(*_args: object, **_kwargs: object) -> str:
        return next(shas)

    with mock.patch("agent6.vcs.git.merge_ops.chain_commit", side_effect=_next_sha):
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(messages),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    assert result.reason == "finish_session"
    assert dispatcher.adopted == []
    assert wf.parts.config.harness.verify.command == ("configured-gate",)
    assert "verify.resolved" not in events_path.read_text(encoding="utf-8")


def test_the_original_task_section_ends_at_the_skeletons_next_heading(
    tmp_path: pathlib.Path,
) -> None:
    """A `## ` line inside the model's quote of the task does not end the section early."""
    plan_path = tmp_path / "plan.md"
    quoted = (
        "# Plan: X\n\n## Original task\n> Add a --count flag.\n>\n> ## Background\n"
        "> The CLI counts words.\n\n## Tasks\n1. real step\n"
    )
    _plan(plan_path, quoted, task="Add a --count flag.\n\n## Background\nThe CLI counts words.")
    text = plan_path.read_text(encoding="utf-8")
    section = (
        "## Original task\nAdd a --count flag.\n\n## Background\nThe CLI counts words.\n\n"
        "## Tasks\n1. real step\n"
    )
    assert section in text and "> ## Background" not in text


# --- queued questions: delivery at the operator boundary, on resume and in a park ---------


def _gate(tmp_path: pathlib.Path) -> tuple[operator_prompts.OperatorPrompts, pathlib.Path]:
    log = tmp_path / "logs.jsonl"
    sink = event_log.EventSink(log)
    return operator_prompts.OperatorPrompts(journal=sink.emit, session_dir=tmp_path), log


def _texts(conversation: loop_conversation.Conversation) -> list[str]:
    return [m["content"][0]["text"] for m in conversation.to_wire()]


def test_a_late_answer_enters_at_the_operator_boundary(tmp_path: pathlib.Path) -> None:
    """A queued question's answer reaches the model as a notice after the next completed turn."""
    prompts, log = _gate(tmp_path)
    wf = _wf(prompts=prompts)
    state = _state()
    conversation = loop_conversation.Conversation.from_wire([])
    question = (tools_schema.UserQuestion(question="Which DB?", options=("pg", "sqlite")),)
    assert prompts.ask(question, wait=False).status == "pending"
    assert loop_steer.operator_boundary(wf, conversation, 1, state) is None
    assert _texts(conversation) == [
        f'<harness topic="presence">OPERATOR PRESENCE: {prompts.presence()}.</harness>'
    ]
    assert ipc_questions.write_question_answers(tmp_path, "question-1", ["pg"])
    assert loop_steer.operator_boundary(wf, conversation, 2, state) is None
    answers = _texts(conversation)[-1]
    assert answers.startswith("OPERATOR ANSWERS") and "question-1" in answers
    assert "Which DB?" in answers and "pg" in answers
    assert state.delivered_questions == ["question-1"]
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r["source"] for r in rows if r["type"] == "question.answer"] == ["late"]
    assert loop_steer.operator_boundary(wf, conversation, 3, state) is None
    assert len(_texts(conversation)) == 2


@pytest.mark.parametrize("land_answer", [True, False])
def test_finish_delivers_an_answer_that_lands_during_its_turn(
    tmp_path: pathlib.Path, land_answer: bool
) -> None:
    """A finishing turn reads a landed answer before ending, without waiting for missing ones."""
    from agent6 import paths
    from agent6.sessions import layout as sessions_layout
    from agent6.tools import dispatch

    repo = tmp_path / "repo"
    _metric_repo(repo)
    saved = sessions_layout.SessionLayout(paths.state_dir(repo), "finishing-answer")
    saved.ensure()
    prompts, log = _gate(saved.session_dir)
    sink = event_log.EventSink(log)
    cfg = config_model.Config.model_validate({"git": {"commit_per_turn": False}})
    dispatcher = dispatch.ToolDispatcher(
        root=repo,
        config=cfg,
        prompts=prompts,
        events=sink,
        session_dir=saved.session_dir,
        isolation="none",
    )
    snapshot_path = saved.session_dir / "loop_state.json"
    calls: list[list[dict[str, Any]]] = []

    class ProviderStub:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            calls.append(kwargs["messages"])
            if len(calls) == 1:
                return _tool_resp(
                    "ask_user", {"questions": [{"question": "Which DB?"}], "wait": False}
                )
            if len(calls) == 2:
                if land_answer:
                    assert ipc_questions.write_question_answers(
                        saved.session_dir, "question-1", ["pg"]
                    )
                return _tool_resp("finish_session", {"summary": "done"}, tool_id="finish-1")
            assert len(calls) == 3
            snap = loop_snapshot.load_session_snapshot(snapshot_path)
            assert snap.delivered_questions == ("question-1",)
            return _tool_resp("finish_session", {"summary": "Use pg."}, tool_id="finish-2")

    wf = _wf(
        root=repo,
        ref=None,
        per_turn=False,
        config=cfg,
        provider=ProviderStub(),
        dispatcher=dispatcher,
        prompts=prompts,
        events=sink,
        max_turns=3,
        resume_state_path=snapshot_path,
    )
    try:
        result = loop_drive.drive_loop(
            wf,
            system="s",
            conversation=loop_conversation.Conversation.from_wire(_TASK_WIRE),
            tool_calls=0,
            start_turn=1,
            root_task_id=None,
            original_task="t",
        )
    finally:
        dispatcher.close()
    assert result.reason == "finish_session"
    assert len(calls) == (3 if land_answer else 2)
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    delivered = [row for row in rows if row["type"] == "question.delivered"]
    if land_answer:
        notices = [
            block["text"]
            for message in calls[-1]
            if message["role"] == "user"
            for block in message["content"]
            if block["type"] == "text" and block["text"].startswith("OPERATOR ANSWERS")
        ]
        assert len(notices) == 1
        assert "question-1" in notices[0] and "Which DB?" in notices[0] and "pg" in notices[0]
        assert result.summary == "Use pg."
        assert [row["ids"] for row in delivered] == [["question-1"]]
        assert not ipc_questions.question_answers_written(saved.session_dir, "question-1")
    else:
        assert result.summary == "done" and delivered == []
    assert len([row for row in rows if row["type"] == "session.stop"]) == 1


def test_the_presence_notice_fires_once_and_on_change(tmp_path: pathlib.Path) -> None:
    """The model is told the operator's presence at the first boundary and when it changes."""
    import os

    prompts, _log = _gate(tmp_path)
    wf = _wf(prompts=prompts)
    state = _state()
    conversation = loop_conversation.Conversation.from_wire([])
    loop_steer.operator_boundary(wf, conversation, 1, state)
    loop_steer.operator_boundary(wf, conversation, 2, state)
    assert _texts(conversation) == [
        f'<harness topic="presence">OPERATOR PRESENCE: {prompts.presence()}.</harness>'
    ]
    assert "attached" in prompts.presence()
    process.register_frontend(tmp_path, os.getpid())
    loop_steer.operator_boundary(wf, conversation, 3, state)
    assert (
        _texts(conversation)[-1]
        == '<harness topic="presence">OPERATOR PRESENCE: a front-end is attached.</harness>'
    )


@pytest.mark.parametrize("wake", ["answer", "steer"])
def test_presence_flips_in_a_park_coalesce_at_the_turn_boundary(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, wake: str
) -> None:
    """A park journals every observed flip but tells the model only the boundary's presence."""
    import os

    from agent6 import paths
    from agent6.sessions import layout as sessions_layout

    saved = sessions_layout.SessionLayout(paths.state_dir(tmp_path), "presence")
    saved.ensure()
    prompts, log = _gate(saved.session_dir)
    wf = _wf(prompts=prompts, events=event_log.EventSink(log))
    state = _state()
    conversation = loop_conversation.Conversation()
    loop_steer.execution_opening(wf, conversation, 1, state, resuming=False)
    away = prompts.presence()
    conversation.assistant([{"type": "text", "text": "Waiting for your answer."}])
    prompts.ask((tools_schema.UserQuestion(question="Which DB?"),), wait=False)
    steers: list[str] = []
    wf.bridge = operator_bridge.OperatorBridge(
        steer_requested=lambda: bool(steers), steer_prompt=lambda: steers.pop(0)
    )
    harness_env.rebuild(wf)
    polls = 0

    def flip_tabs_then_wake(_seconds: float) -> None:
        nonlocal polls
        polls += 1
        if polls in (1, 3):
            process.register_frontend(saved.session_dir, os.getpid())
        elif polls == 2:
            process.unregister_frontend(saved.session_dir, os.getpid())
        elif polls == 4:
            if wake == "answer":
                assert ipc_questions.write_question_answers(saved.session_dir, "question-1", ["pg"])
            else:
                steers.append("Continue with pg.")
        else:
            pytest.fail("the park did not wake")

    monkeypatch.setattr(loop_steer.time, "sleep", flip_tabs_then_wake)
    assert loop_steer.park_for_steer(wf, conversation, state, turn=1, reason="quiet") is None
    assert loop_steer.operator_boundary(wf, conversation, 1, state) is None
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [row["presence"] for row in rows if row["type"] == "operator.presence"] == [
        away,
        "a front-end is attached",
        away,
        "a front-end is attached",
    ]
    assert [
        text
        for text in _texts(conversation)
        if text.startswith('<harness topic="presence">OPERATOR PRESENCE')
    ] == [
        f'<harness topic="presence">OPERATOR PRESENCE: {away}.</harness>',
        '<harness topic="presence">OPERATOR PRESENCE: a front-end is attached.</harness>',
    ]


def test_a_resume_opens_with_the_answers_and_the_pending_questions(tmp_path: pathlib.Path) -> None:
    """A resumed execution reads the answers it missed and the questions still open, first."""
    sink = event_log.EventSink(tmp_path / "logs.jsonl")
    old = (tools_schema.UserQuestion(question="Which DB?"),)
    prompts = operator_prompts.OperatorPrompts(
        journal=sink.emit,
        session_dir=tmp_path,
        first_question=6,
        pending=(
            operator_prompts.QuestionRequest(
                "question-5",
                (tools_schema.UserQuestion(question="Keep the cache?"),),
                None,
                wait=False,
            ),
        ),
        undelivered=(operator_prompts.LateAnswer("question-3", old, ("pg",)),),
    )
    wf = _wf(prompts=prompts)
    state = _state()
    conversation = loop_conversation.Conversation.from_wire([])
    loop_steer.resume_opening(wf, conversation, state)
    presence, answers, pending = _texts(conversation)
    assert (
        presence == f'<harness topic="presence">OPERATOR PRESENCE: {prompts.presence()}.</harness>'
    )
    assert answers.startswith("OPERATOR ANSWERS") and "question-3" in answers and "pg" in answers
    assert (
        pending.startswith('<harness topic="questions">QUESTIONS PENDING')
        and "question-5: Keep the cache?" in pending
    )
    assert state.delivered_questions == ["question-3"]


def test_a_parked_run_wakes_on_a_late_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A park ends when a queued question's answer lands, with the answer delivered."""
    prompts, _log = _gate(tmp_path)
    ev = _EventCapture()
    wf = _wf(prompts=prompts, events=ev)
    state = _state()
    conversation = loop_conversation.Conversation.from_wire([])
    prompts.ask((tools_schema.UserQuestion(question="q?"),), wait=False)

    polls: list[float] = []

    def land_the_answer(seconds: float) -> None:
        polls.append(seconds)
        if len(polls) > 3:
            pytest.fail("the park never woke on the landed answer")
        ipc_questions.write_question_answers(tmp_path, "question-1", ["x"])

    monkeypatch.setattr(loop_steer.time, "sleep", land_the_answer)
    assert loop_steer.park_for_steer(wf, conversation, state, turn=4, reason="quiet") is None
    assert [e["type"] for e in ev.events][-1] == "loop.parked.resumed"
    assert _texts(conversation)[-1].startswith("OPERATOR ANSWERS")


def test_a_parked_run_stays_parked_after_a_declined_undo(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A declined `/undo` woke the parked run, which called the model with nothing to do."""
    prompts, _log = _gate(tmp_path)
    ev = _EventCapture()
    steers = ["/undo"]
    declined: list[str] = []

    def decline() -> str:
        declined.append("undo")
        return "nothing to undo"

    wf = _wf(
        prompts=prompts,
        events=ev,
        bridge=operator_bridge.OperatorBridge(
            steer_requested=lambda: bool(steers),
            steer_prompt=lambda: steers.pop(0),
            undo_forker=decline,
        ),
    )
    polls: list[float] = []

    def steer_after_a_poll(seconds: float) -> None:
        polls.append(seconds)
        steers.append("Carry on.")

    monkeypatch.setattr(loop_steer.time, "sleep", steer_after_a_poll)
    conversation = loop_conversation.Conversation()
    assert loop_steer.park_for_steer(wf, conversation, _state(), turn=1, reason="quiet") is None
    assert declined == ["undo"] and len(polls) == 1
    assert [e["type"] for e in ev.events].count("loop.parked.resumed") == 1
    assert _texts(conversation)[-1].endswith("Carry on.")


def test_the_snapshot_carries_the_delivered_question_ids(tmp_path: pathlib.Path) -> None:
    """Delivered ids survive a resume, so an answer is neither repeated nor lost."""
    snap = _resume_snapshot(delivered_questions=("question-3",))
    state = _state()
    loop_state.restore_completion_state(state, snap)
    assert state.delivered_questions == ["question-3"]
    wf = _wf(resume_state_path=tmp_path / "loop_state.json")
    state.delivered_questions.append("question-4")
    loop_resume.save_resume_snapshot(wf, state, [], next_turn=2)
    saved = loop_snapshot.load_session_snapshot(tmp_path / "loop_state.json")
    assert saved.delivered_questions == ("question-3", "question-4")


def test_image_results_cap_the_text_but_keep_the_attachment_on_each_read() -> None:
    """Even a cut path keeps the attachment on the second read."""
    image = kinds.MediaAttachment(b"x" * 90000, "image/png", "x" * 70000 + ".png")
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.return_value = tools_results.ReadMediaResult(image)
    wf = _wf(mode="run", dispatcher=dispatcher)
    state = _state()
    for number in (1, 2):
        tu = loop_conversation.ToolUse(f"t{number}", "read_file", {"path": image.source_label})
        turn = _turn(number=number, assistant=loop_conversation.AssistantMessage((), (tu,)))
        loop_tools.turn_dispatch_tools(wf, state, turn, turn_context.turn_context())
        item = turn.tool_results[0]
        assert item.attachments == (image,)
        envelope = json.loads(item.content)
        assert envelope["_tool_result_truncated"] and envelope["tool"] == "read_file"
        assert ".png" in envelope["tail"]


@pytest.mark.parametrize(
    ("append_only", "advice"),
    [
        (False, "To see this image, call `read_file` on it in a later turn."),
        (True, "A later turn cannot deliver this image while the request holds four images."),
    ],
    ids=["the newest images stay", "the sent images stay"],
)
def test_the_advice_for_a_fifth_image_holds_in_the_next_turn(
    append_only: bool, advice: str
) -> None:
    """The advice depends on which images a request keeps; the next turn's read shows it true."""

    def dispatch(
        _name: str, tool_input: dict[str, str], **_kw: object
    ) -> tools_results.ReadMediaResult:
        image = kinds.MediaAttachment(b"x", "image/png", tool_input["path"])
        return tools_results.ReadMediaResult(image)

    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    dispatcher.dispatch.side_effect = dispatch
    endpoint = provider_types.EndpointCompaction(append_only, append_only)
    wf = _wf(
        dispatcher=dispatcher, compaction=compaction_window.CompactionSettings(endpoint=endpoint)
    )
    state = _state()
    conversation = loop_conversation.Conversation()

    def read(*names: str) -> loop_conversation.ToolResultItem:
        """Read the images in one turn, and return the last one's result as the request sends it."""
        uses = conversation.assistant(
            [
                {"type": "tool_use", "id": n, "name": "read_file", "input": {"path": n}}
                for n in names
            ]
        )
        turn = _turn(assistant=uses)
        loop_tools.turn_dispatch_tools(wf, state, turn, turn_context.turn_context())
        conversation.results(turn.tool_results)
        conversation.limit_attachments(append_only=append_only)
        sent = conversation.messages[-1]
        assert isinstance(sent, loop_conversation.UserMessage)
        item = sent.items[-1]
        assert isinstance(item, loop_conversation.ToolResultItem)
        return item

    refused = read("a", "b", "c", "d", "e")
    assert refused.attachments == () and advice in refused.content
    again = read("e")
    assert (again.attachments == ()) == append_only
    assert (advice in again.content) == append_only


@pytest.mark.parametrize("modality", ["image", "document"])
def test_media_recovery_updates_canonical_history_snapshot_and_execution_fact(
    tmp_path: pathlib.Path, modality: Literal["image", "document"]
) -> None:
    """A recognized rejection retries once without tools and persists the canonical refusal."""
    from agent6 import media
    from agent6.providers import provider_types

    conv = loop_conversation.Conversation()
    conv.notice("look")

    def add_media(tid: str) -> None:
        assistant = conv.assistant(
            [{"type": "tool_use", "id": tid, "name": "read_file", "input": {"path": "page.png"}}]
        )
        attachment = kinds.MediaAttachment(
            b"private pixels",
            "application/pdf" if modality == "document" else "image/png",
            "page.png",
        )
        conv.results(
            [
                loop_conversation.ToolResultItem(
                    tid, attachment.summary(), assistant.tool_uses[0], (attachment,)
                )
            ]
        )

    add_media("t1")
    provider = mock.MagicMock()
    provider.call.side_effect = [
        provider_types.MediaInputError(modality=modality, reason="unsupported"),
        _resp("seen"),
        _resp("again"),
    ]
    events = _EventCapture()
    dispatcher = mock.MagicMock(
        last_verification=None, execution_id="execution", verify_withheld=False
    )
    wf = _wf(
        root=tmp_path,
        provider=provider,
        dispatcher=dispatcher,
        events=events,
        media_input=media.InputCapabilities(kinds.ModelRoute("p", "m")),
        resume_state_path=tmp_path / "loop_state.json",
    )
    state = _state()
    state.system = "s"
    response = loop_drive.turn_provider_call(
        wf,
        conv,
        [],
        state,
        turn=1,
        ctx=loop_advice.turn_context(wf, state, turn=1, execution_start=1),
    )
    assert isinstance(response, provider_types.ProviderResponse) and response.text == "seen"
    assert provider.call.call_count == 2
    assert "Cannot deliver" in conv.to_wire()[-2]["content"][0]["content"]
    saved = json.loads((tmp_path / "loop_state.json").read_text())
    assert saved["messages"] == conv.to_wire()
    assert "cHJpdmF0ZSBwaXhlbHM=" not in json.dumps(saved)
    assert any(
        e["type"] == "media.refused" and e["provider_tool_call_id"] == "t1" for e in events.events
    )
    add_media("t2")
    loop_drive.turn_provider_call(
        wf,
        conv,
        [],
        state,
        turn=2,
        ctx=loop_advice.turn_context(wf, state, turn=2, execution_start=1),
    )
    assert provider.call.call_count == 3
    assert (
        "Cannot deliver" in provider.call.call_args.kwargs["messages"][-2]["content"][0]["content"]
    )
    dispatcher.dispatch.assert_not_called()


def test_media_recovery_is_one_shot_and_only_caches_unsupported() -> None:
    """Malformed media triggers one text retry without poisoning the route's capability."""
    from agent6 import media
    from agent6.providers import provider_types

    conv = loop_conversation.Conversation()
    assistant = conv.assistant(
        [{"type": "tool_use", "id": "t", "name": "read_file", "input": {"path": "p.png"}}]
    )
    conv.results(
        [
            loop_conversation.ToolResultItem(
                "t",
                "image",
                assistant.tool_uses[0],
                (kinds.MediaAttachment(b"x", "image/png", "p.png"),),
            )
        ]
    )
    send = mock.Mock(
        side_effect=[provider_types.MediaInputError(modality="image", reason="invalid")] * 2
    )
    recovery = provider_call.MediaRecovery(media.InputCapabilities(kinds.ModelRoute("p", "m")))
    with pytest.raises(provider_types.MediaInputError):
        provider_call.call_with_media_recovery(
            send, conv, recovery, emit=_noop, changed=lambda: None
        )
    assert send.call_count == 2
    assert not recovery.unsupported


def test_a_subject_that_cannot_read_git_reports_the_failed_commit(tmp_path: pathlib.Path) -> None:
    """The subject's own git read sits inside the commit's error boundary.

    A capture error there raised through the turn instead of reporting uncaptured work.
    """
    from agent6 import errors

    events: list[dict[str, Any]] = []
    wf = _wf(root=tmp_path, mode="run", per_turn=True)

    def _capture(event: journal.Event) -> None:
        events.append({"type": event.TYPE, **event.model_dump(exclude_unset=True)})

    wf.events = mock.MagicMock()
    wf.events.emit = _capture
    turn = _turn(number=3)
    turn.edited = True
    fault = errors.GitError("unable to read tree")
    with mock.patch.object(type(wf.parts.chain), "name_status", side_effect=fault):
        loop_tools.turn_auto_commit_and_metric(wf, _state(), turn)
    (evt,) = [e for e in events if e["type"] == "checkpoint.failed"]
    assert evt["commit_subject"] == "checkpoint" and "unable to read tree" in evt["error"]
    assert turn.committed is False
