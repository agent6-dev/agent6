# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A change of model or effort in a running session does what a stop and a resume would.

The pick is applied at the top of a turn. The execution's children, its commands, its budget,
its turn count and its clock go on.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib
import re
import threading
import types
from collections.abc import Callable, Iterator
from typing import Any
from unittest import mock

import pytest

from agent6 import kinds, paths
from agent6.app import execution_harness, role_providers
from agent6.app.machine import agent as machine_agent
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    loop,
    loop_conversation,
    loop_state,
    loop_steer,
    operator_bridge,
    run_chain,
)
from agent6.providers import claude_code, provider_calls
from agent6.sessions import event_log, ipc_requests, process
from tests import launch_env, price_env
from tests.unit import test_children_cli as children_cli
from tests.unit import test_pricing_preflight
from tests.unit import test_session_role as roles
from tests.unit.test_session_role import repo  # noqa: F401  # fixture

_CONTINUE: launch_env.Reply = ("read_file", {"path": "."})


@dataclasses.dataclass
class Endpoint:
    """The scripted provider of a test: its requests, and the steps that answer the next ones."""

    calls: list[dict[str, Any]]
    script: list[Callable[[dict[str, Any]], launch_env.Reply]]
    write: Callable[..., None]


@pytest.fixture
def endpoint(repo: pathlib.Path) -> Iterator[Endpoint]:  # noqa: F811
    """Serve both providers from one endpoint that finishes once its script has run out."""
    script: list[Callable[[dict[str, Any]], launch_env.Reply]] = []

    def reply(request: dict[str, Any]) -> launch_env.Reply:
        if script:
            return script.pop(0)(request)
        tools = {tool["function"]["name"] for tool in request.get("tools", ())}
        return launch_env.FINISH if "finish_session" in tools else "Done."

    with launch_env.scripted_provider(reply_for=reply) as (url, calls):

        def write(extra: str = "", *, max_turns: int = 4) -> None:
            config = paths.global_config_path()
            config.parent.mkdir(parents=True, exist_ok=True)
            provider = f'backend = "openai"\nbase_url = "{url}"\nauth_style = "none"\n'
            config.write_text(
                f"[providers.anthropic]\n{provider}[providers.chatgpt]\n{provider}"
                '[models.default]\nmodel = "anthropic/claude-base"\n'
                + roles._SMALL
                + roles._DEEP
                + '[sandbox]\nisolation = "none"\nrun_commands = "deny"\n'
                f'[git.worktree]\nbase_dir = "{repo.parent / "clones"}"\n'
                f"[harness]\nmax_turns = {max_turns}\n[harness.parallel]\njudges = []\n"
                '[harness.verify]\ncommand = []\n[review]\nwhen = "never"\n' + extra
            )

        write()
        yield Endpoint(calls, script, write)


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch) -> list[loop.Harness]:
    """Return every harness an execution of the test builds, oldest first."""
    harnesses: list[loop.Harness] = []
    build = execution_harness.build_harness

    def recording(*args: Any, **kwargs: Any) -> loop.Harness:
        harnesses.append(build(*args, **kwargs))
        return harnesses[-1]

    monkeypatch.setattr(execution_harness, "build_harness", recording)
    return harnesses


def picking(
    session_id: str = "s-AAAAAA", *picks: dict[str, str]
) -> Callable[[dict[str, Any]], launch_env.Reply]:
    """Return a step that queues picks while the model's call is open, then goes on."""

    def step(_request: dict[str, Any]) -> launch_env.Reply:
        for pick in picks:
            ipc_requests.request_driver(roles.directory(session_id), **pick)
        return _CONTINUE

    return step


def run(session_id: str = "s-AAAAAA", *argv: str) -> int:
    """Start a run under a session id."""
    return roles.cli("run", "--session-id", session_id, *argv, "Inspect it")


def journal(session_id: str = "s-AAAAAA") -> list[dict[str, Any]]:
    """Return a session's journal rows."""
    text = (roles.directory(session_id) / "logs.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def said(capsys: pytest.CaptureFixture[str]) -> str:
    """Return what the run printed: its console view and its notes."""
    captured = capsys.readouterr()
    return captured.out + captured.err


def facts(parts: driver_parts.DriverParts) -> dict[str, Any]:
    """Return what a driver's parts hold, without the objects that differ by session."""
    provider: Any = parts.provider
    spawner: Any = parts.child_spawner
    gate, caller = parts.gate, parts.caller
    return {
        "config": parts.config.model_dump(mode="json"),
        "provider": (
            type(provider).__name__,
            provider.actor,
            provider.provider_name,
            provider.model,
            type(provider.inner).__name__,
            provider.inner.model,
            provider.inner.reasoning_effort,
        ),
        "call": parts.call,
        "caller": (
            caller.provider is parts.provider,
            caller.retry_count,
            caller.retry_delay_s,
            caller.retry_max_delay_s,
            caller.temperature,
        ),
        "identity": parts.chain.identity,
        "checkpoints": (
            parts.checkpoints.style,
            parts.checkpoints.enabled,
            parts.checkpoints.provider is parts.provider,
            parts.checkpoints.chain is parts.chain,
        ),
        "media_input": parts.media_input,
        "context_window": parts.context_window,
        "compaction": dataclasses.replace(parts.compaction, helper=None),
        "compactor": type(parts.compactor).__name__,
        "driver": parts.driver,
        "gate": (
            gate.configured,
            gate.when,
            gate.role,
            gate.at_start,
            gate.retries,
            gate.timeout_s,
            gate.infer,
            gate.hide,
            gate.mode,
            gate.chain is parts.chain,
        ),
        "web_search": parts.web_search,
        "settings": parts.settings,
        "child_spawner": spawner.cfg.model_dump(mode="json") if spawner is not None else None,
    }


@pytest.mark.parametrize(
    ("picks", "argv", "ran"),
    [
        ([{"model": "deep"}], ["--model", "deep"], ("claude-opus-5-6", "high")),
        (
            [{"model": "chatgpt/gpt-6.3-astra"}],
            ["--model", "chatgpt/gpt-6.3-astra"],
            ("gpt-6.3-astra", None),
        ),
        ([{"effort": "high"}], ["--effort", "high"], ("claude-base", "high")),
        (
            [{"model": "small"}, {"effort": "max"}],
            ["--model", "small", "--effort", "max"],
            ("gpt-6.1-terra", "max"),
        ),
    ],
    ids=["role", "route", "effort", "both"],
)
def test_a_change_builds_the_parts_that_a_stop_and_a_resume_with_the_flags_build(
    endpoint: Endpoint,
    built: list[loop.Harness],
    picks: list[dict[str, str]],
    argv: list[str],
    ran: tuple[str, str | None],
) -> None:
    """Each part of the driver is what a resume with `--model` and `--effort` builds."""
    endpoint.script.append(picking("s-AAAAAA", *picks))
    assert run("s-AAAAAA") == 0
    assert roles.ran(endpoint.calls) == [("claude-base", None), ran]
    live = built[-1].parts
    assert run("s-BBBBBB") == 0
    assert roles.cli("resume", "s-BBBBBB", "--steer", "Go on", *argv) == 0
    assert roles.ran(endpoint.calls)[-1] == ran
    resumed = built[-1].parts
    assert facts(live) == facts(resumed)
    # A later resume reads the driver that the change recorded.
    assert roles.record("s-AAAAAA").models == roles.record("s-BBBBBB").models
    assert roles.record("s-AAAAAA").driver_role == roles.record("s-BBBBBB").driver_role


def test_the_driver_that_a_change_builds_streams(endpoint: Endpoint) -> None:
    """No stream after a change: the journal and its views lose the new driver's reasoning."""
    endpoint.script.append(picking("s-AAAAAA", {"model": "deep"}))
    endpoint.script.append(lambda _request: launch_env.Reasoned("I think A.", launch_env.FINISH))
    assert run() == 0
    assert [(call["model"], call.get("stream")) for call in endpoint.calls] == [
        ("claude-base", True),
        ("claude-opus-5-6", True),
    ]
    thoughts = [row["text"] for row in journal() if row["type"] == "model.thinking_delta"]
    assert thoughts == ["I think A."]


def _meters(request: dict[str, Any]) -> dict[str, str]:
    """Return the worker's `this execution:` line of a request, by meter."""
    found = re.findall(r"this execution: ([^<\n]*)", json.dumps(request["messages"]))
    return dict(meter.split("=", 1) for meter in found[-1].split("; ") if "=" in meter)


def test_the_execution_goes_on_across_a_change(
    endpoint: Endpoint, built: list[loop.Harness], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change starts no new execution: its turn count, its clock and its budget go on."""
    clock = [1000.0]
    monkeypatch.setattr("agent6.harness.guards.time.monotonic", lambda: clock[0])

    def later(_request: dict[str, Any]) -> launch_env.Reply:
        clock[0] += 180
        return picking("s-AAAAAA", {"model": "deep"})(_request)

    endpoint.script.append(later)
    assert run() == 0
    first, second = endpoint.calls
    assert (_meters(first)["turn"], _meters(second)["turn"]) == ("1/4", "2/4")
    assert (_meters(first)["elapsed"], _meters(second)["elapsed"]) == ("0 min", "3 min")
    wf = built[-1]
    assert wf.calls.attempts == 2  # both drivers' calls count for the one execution
    # One tracker meters both drivers: each scripted call reports one input token.
    assert wf.budget is not None and wf.budget.snapshot().input_total == 2
    starts = [row for row in journal() if row["type"] in ("session.start", "session.resume")]
    assert len(starts) == 1


_PLANS = '[providers.plan]\nbackend = "claude_code"\n[providers.work]\nbackend = "claude_code"\n'


@pytest.fixture
def plans(endpoint: Endpoint, monkeypatch: pytest.MonkeyPatch) -> Endpoint:
    """Use plan providers for the checks but send their requests to the scripted endpoint."""
    monkeypatch.setattr(claude_code, "login_status", test_pricing_preflight._signed_in)
    build = role_providers.build_role_provider

    def local(
        cfg: config_model.Config, role: kinds.BuiltinRole, **kwargs: Any
    ) -> provider_calls.Provider:
        providers = dict(cfg.providers)
        providers["plan"] = providers["work"] = providers["anthropic"]
        return build(cfg.model_copy(update={"providers": providers}), role, **kwargs)

    monkeypatch.setattr(role_providers, "build_role_provider", local)
    return endpoint


def test_a_pick_announces_only_new_plan_routes_in_this_execution(
    plans: Endpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    """An effort or role pick repeated the startup note, even on a return to the same route."""
    plans.write(_PLANS + '[models.twin]\nmodel = "plan/claude-one"\neffort = "low"\n', max_turns=7)
    plans.script.extend(
        [
            picking("s-AAAAAA", {"effort": "high"}),
            picking("s-AAAAAA", {"model": "twin"}),
            picking("s-AAAAAA", {"model": "plan/claude-two"}),
            picking("s-AAAAAA", {"model": "work/claude-two"}),
            picking("s-AAAAAA", {"model": "plan/claude-two"}),
            picking("s-AAAAAA", {"model": "plan/claude-one"}),
        ]
    )
    assert run("s-AAAAAA", "--model", "plan/claude-one", "--max-plan-points", "1") == 0
    assert [
        (row["role"], row["provider"], row["model"], row["effort"])
        for row in journal()
        if row["type"] == "driver.set"
    ] == [
        ("worker", "plan", "claude-one", "high"),
        ("twin", "plan", "claude-one", "low"),
        ("worker", "plan", "claude-two", None),
        ("worker", "work", "claude-two", None),
        ("worker", "plan", "claude-two", None),
        ("worker", "plan", "claude-one", None),
    ]
    notes = [line for line in said(capsys).splitlines() if "on a subscription plan" in line]
    assert [line.partition(" draw")[0] for line in notes] == [
        "[agent6] If called, 'claude-one' (twin, worker)",
        "[agent6] If called, 'claude-two' (worker)",
        "[agent6] If called, 'claude-two' (worker)",
    ]
    assert "max_plan_points 1 point per run" in notes[0] and "whole percents" in notes[0]
    plans.script.append(picking("s-AAAAAA", {"effort": "high"}))
    assert roles.resume() == 0
    assert roles.ran(plans.calls)[-2:] == [("claude-one", None), ("claude-one", "high")]
    assert said(capsys).count("'claude-one' (twin, worker) draws on a subscription plan") == 1


def test_a_priced_pick_does_not_repeat_another_roles_plan_note(
    plans: Endpoint, capsys: pytest.CaptureFixture[str]
) -> None:
    """The unchanged planner drew a second note when the priced driver changed."""
    plans.write(_PLANS + '[models.planner]\nmodel = "plan/claude-one"\n')
    cfg = session_setup.load_session_config(pathlib.Path.cwd(), (), mode="run").config
    price_env.write(
        {"claude-base": [1, 2], "claude-opus-5-6": [2, 3]},
        name="anthropic",
        entry=cfg.providers["anthropic"],
    )
    price_env.write({"gpt-6.1-terra": [1, 2]}, name="chatgpt", entry=cfg.providers["chatgpt"])
    plans.script.append(picking("s-AAAAAA", {"model": "deep"}))
    assert run("s-AAAAAA", "--max-tokens-fallback", "0") == 0
    assert roles.ran(plans.calls) == [("claude-base", None), ("claude-opus-5-6", "high")]
    output = said(capsys)
    assert "If called, 'claude-one' (planner) draws on a subscription plan" in output
    assert output.count("on a subscription plan") == 1


def test_a_zero_plan_cap_refuses_a_live_pick(
    plans: Endpoint, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan route first reached by a pick still needs a plan budget."""
    monkeypatch.setenv("AGENT6_DEBUG", "1")
    plans.write(_PLANS)
    plans.script.append(picking("s-AAAAAA", {"model": "plan/claude-one"}))
    assert run("s-AAAAAA", "--max-plan-points", "0") == 0
    output = said(capsys)
    assert "LOOP: refused model: the plan cap is 0" in output
    assert "'claude-one' (worker) routes through a subscription plan" in output
    assert "draws on a subscription plan" not in output
    assert roles.ran(plans.calls) == [("claude-base", None), ("claude-base", None)]


def test_two_picks_before_one_call_are_one_change(
    endpoint: Endpoint, built: list[loop.Harness], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model and an effort typed one after the other build the parts once."""
    builds: list[str] = []
    build = execution_harness.build_driver_parts

    def counting(wf: loop.Harness, **kwargs: Any) -> driver_parts.DriverParts:
        builds.append(kwargs["cfg"].models.effective("worker").model)
        return build(wf, **kwargs)

    monkeypatch.setattr(execution_harness, "build_driver_parts", counting)
    endpoint.script.append(picking("s-AAAAAA", {"model": "small"}, {"effort": "high"}))
    assert run() == 0
    assert builds == ["claude-base", "gpt-6.1-terra"]
    assert roles.ran(endpoint.calls) == [("claude-base", None), ("gpt-6.1-terra", "high")]
    cold = [row for row in journal() if row["type"] == "compact.cold_start"]
    assert [row["reason"] for row in cold] == ["route_changed"]


@pytest.mark.parametrize("mode", ["resend", "drop", "summarize", "truncate"])
def test_a_new_model_runs_the_configured_cold_start_and_an_effort_alone_runs_none(
    endpoint: Endpoint, mode: str
) -> None:
    """The step that a resume onto another model runs is reachable from a change too."""
    endpoint.write(f'[compaction]\ncold_start = "{mode}"\n')
    endpoint.script.append(picking("s-AAAAAA", {"effort": "high"}))
    endpoint.script.append(picking("s-AAAAAA", {"model": "deep"}))
    assert run() == 0
    cold = [row for row in journal() if row["type"] == "compact.cold_start"]
    assert [(row["reason"], row["mode"]) for row in cold] == [("route_changed", mode)]
    assert cold[0]["previous_route"] == "anthropic/claude-base"
    assert cold[0]["route"] == "anthropic/claude-opus-5-6"
    efforts = [effort for _model, effort in roles.ran(endpoint.calls) if _model != "claude-base"]
    assert efforts[-1] == "high"  # the role's own effort, picked anew with the model


def test_a_change_back_before_any_call_makes_no_cold_start(endpoint: Endpoint) -> None:
    """The last request went out on the route that the second pick returns to."""
    endpoint.script.append(picking("s-AAAAAA", {"model": "deep"}, {"model": "default"}))
    assert run() == 0
    assert roles.ran(endpoint.calls) == [("claude-base", None), ("claude-base", None)]
    assert [row for row in journal() if row["type"] == "compact.cold_start"] == []


def test_a_pick_that_equals_the_present_driver_builds_nothing(
    endpoint: Endpoint,
    built: list[loop.Harness],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pick of the driver that already runs says so and changes nothing."""
    monkeypatch.setenv("AGENT6_DEBUG", "1")
    endpoint.script.append(picking("s-AAAAAA", {"model": "anthropic/claude-base"}))
    assert run() == 0
    parts = built[-1].parts
    assert parts.provider is parts.caller.provider
    assert "driver unchanged: anthropic/claude-base, effort auto" in said(capsys)
    assert roles.ran(endpoint.calls) == [("claude-base", None), ("claude-base", None)]


@pytest.mark.parametrize(
    ("pick", "check", "refused"),
    [
        (
            {"model": "tiny"},
            "",
            'LOOP: refused model: "tiny": no such role (roles: deep, default, helper, planner,'
            " reviewer, small, worker); name a model as provider/model (configured providers:"
            " anthropic, chatgpt)",
        ),
        (
            {"model": "high:small"},
            "",
            "LOOP: refused model: 'high:small': --model takes a role or provider/model; set the"
            " effort with --effort",
        ),
        (
            {"model": "openrouter/x"},
            "",
            "LOOP: refused model: 'openrouter/x': unknown provider 'openrouter' (configured"
            " providers: anthropic, chatgpt).",
        ),
        ({"effort": "bogus"}, "", "LOOP: refused effort: 'bogus': not an effort (one of "),
        (
            {"model": "deep"},
            "agent6.app.session.setup.check_provider_keys",
            "LOOP: refused model: the start's own words",
        ),
        (
            {"model": "chatgpt/gpt-6.3-astra"},
            "agent6.app.role_providers.model_id_refusal",
            "LOOP: refused model: the start's own words",
        ),
        (
            {"model": "deep", "effort": "low"},
            "agent6.app.preflight.budget_preflight",
            "LOOP: refused model: the start's own words",
        ),
    ],
    ids=["role", "effort-prefix", "provider", "effort", "keys", "model-id", "budget"],
)
def test_a_refused_pick_leaves_the_execution_on_its_driver(
    endpoint: Endpoint,
    built: list[loop.Harness],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    pick: dict[str, str],
    check: str,
    refused: str,
) -> None:
    """A check that a start runs on a pick refuses with the start's text, and nothing changes."""
    monkeypatch.setenv("AGENT6_DEBUG", "1")
    queue = picking("s-AAAAAA", pick)

    def refusing(request: dict[str, Any]) -> launch_env.Reply:
        if check:
            # The start passed this check: from here on it refuses, as it would at a start.
            monkeypatch.setattr(check, mock.Mock(return_value="the start's own words"))
        return queue(request)

    endpoint.script.append(refusing)
    assert run() == 0
    assert refused in said(capsys)
    assert roles.ran(endpoint.calls) == [("claude-base", None), ("claude-base", None)]
    assert built[-1].parts.driver.model == "claude-base"
    recorded = roles.record().models.driver
    assert recorded is not None and recorded.model == "claude-base"
    assert [row for row in journal() if row["type"] == "compact.cold_start"] == []


def test_an_execution_without_a_pick_makes_the_calls_it_made_before(endpoint: Endpoint) -> None:
    """No request, no change: the two calls of the run go out on the one driver."""
    endpoint.script.append(lambda _request: _CONTINUE)
    assert run() == 0
    assert roles.ran(endpoint.calls) == [("claude-base", None), ("claude-base", None)]
    assert not ipc_requests.queue_path(roles.directory()).exists()


def test_the_next_execution_takes_a_pick_that_no_turn_took(endpoint: Endpoint) -> None:
    """A pick typed after the last call of an execution applies before the next one's first."""
    assert run() == 0
    ipc_requests.request_driver(roles.directory(), model="deep")
    roles.ran(endpoint.calls)
    assert roles.resume() == 0
    assert roles.ran(endpoint.calls) == [("claude-opus-5-6", "high")]
    assert roles.record().driver_role == "deep"


@pytest.mark.parametrize(
    ("verb", "sandbox", "held", "policy"),
    [("run", "", "auto", "ask"), ("ask", 'run_commands = "allow"\n', "ask", "ask")],
    ids=["the word auto resolved to", "the clamp of an ask"],
)
def test_a_change_keeps_the_command_policy_of_the_start(
    endpoint: Endpoint,
    built: list[loop.Harness],
    monkeypatch: pytest.MonkeyPatch,
    verb: str,
    sandbox: str,
    held: str,
    policy: str,
) -> None:
    """A pick replaces the models of the config: its `[sandbox]` is the one the start resolved."""
    config = paths.global_config_path()
    config.write_text(config.read_text().replace('run_commands = "deny"\n', sandbox))
    # Nobody answers, so the start needs an away mode; the script calls no command.
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "wait")

    def pick(_request: dict[str, Any]) -> launch_env.Reply:
        ipc_requests.request_driver(roles.directory("s-AAAAAA", verb), effort="high")
        return _CONTINUE

    endpoint.script.append(pick)
    assert roles.cli(verb, "--session-id", "s-AAAAAA", "Inspect it") == 0
    assert [effort for _model, effort in roles.ran(endpoint.calls)] == [None, "high"]
    harness = built[-1]
    assert harness.parts.config.sandbox.run_commands == held
    assert harness.dispatcher.command_policy() == policy
    assert roles.record("s-AAAAAA", verb).policy.run_commands == policy


def _loop_harness(
    tmp_path: pathlib.Path,
    picks: list[ipc_requests.DriverPick],
    said: list[str],
    **arguments: Any,
) -> loop.Harness:
    """Return a harness whose bridge hands the loop the given picks, one per turn."""
    bridge = arguments.pop("bridge", operator_bridge.OperatorBridge())
    return loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=config_model.Config(),
            provider=mock.MagicMock(name="first"),
            child_spawner=mock.MagicMock(name="spawner"),
        ),
        dispatcher=mock.MagicMock(execution_id="execution", verify_withheld=False),
        logger=said.append,
        bridge=dataclasses.replace(bridge, take_pick=lambda: picks.pop(0) if picks else None),
        **arguments,
    )


def test_the_children_and_the_commands_of_an_execution_stay_across_a_change(
    tmp_path: pathlib.Path,
) -> None:
    """The swap replaces the driver's parts and nothing that the execution owns."""
    said: list[str] = []
    spawner, second = mock.MagicMock(name="new spawner"), mock.MagicMock(name="second")

    def change(wf: loop.Harness, pick: ipc_requests.DriverPick) -> driver_parts.DriverParts:
        assert pick.model == "deep"
        chain = dataclasses.replace(wf.parts.chain, base_sha="b" * 40)
        return driver_parts.assemble(
            wf, config=wf.parts.config, provider=second, chain=chain, child_spawner=spawner
        )

    recorded: list[loop.Harness] = []
    wf = _loop_harness(
        tmp_path,
        [ipc_requests.DriverPick("deep", "", ("model deep",))],
        said,
        bridge=operator_bridge.OperatorBridge(change_driver=change, record_driver=recorded.append),
        budget=mock.MagicMock(),
    )
    first: Any = wf.parts.provider
    children, running = wf.parallel, mock.MagicMock(name="a running group")
    children.open["p1"] = running
    commands, budget, counter = wf.dispatcher, wf.budget, wf.calls
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.last_prompt = mock.MagicMock()
    clock = state.stagnation
    loop_steer.take_pick(wf, state, loop_conversation.Conversation())
    assert wf.parts.provider is second and wf.parts.caller.provider is second
    assert wf.parallel is children and children.open == {"p1": running}
    # A child started from now on reads the new driver's spawner and chain.
    assert children.child_spawner is spawner and children.chain is wf.parts.chain
    assert (wf.dispatcher, wf.budget, wf.calls) == (commands, budget, counter)
    assert wf.parts.caller.counter is counter
    assert state.stagnation is clock and state.last_prompt is None
    first.close.assert_called_once_with()
    second.close.assert_not_called()
    assert recorded == [wf] and said == []


@pytest.mark.parametrize(
    ("arguments", "pick", "line"),
    [
        (
            {"contract": types.SimpleNamespace(review_binding=object())},
            ipc_requests.DriverPick("deep", "high", ("model deep", "effort high")),
            "[agent6] LOOP: refused model: a reviewer keeps the model and effort it was started"
            " with; set review.reviewers or models.reviewer for the next one",
        ),
        (
            {"contract": types.SimpleNamespace(review_binding=None)},
            ipc_requests.DriverPick("", "high", ("effort high",)),
            "[agent6] LOOP: refused effort: a judge keeps the model and effort it was started"
            " with; set harness.parallel.judges or models.reviewer for the next one",
        ),
        (
            {
                "bridge": operator_bridge.OperatorBridge(
                    driver_fixed="a machine state keeps the model and effort it was started"
                    " with; set [states.build.config.models.default] for its next start"
                )
            },
            ipc_requests.DriverPick("deep", "", ("model deep",)),
            "[agent6] LOOP: refused model: a machine state keeps the model and effort it was"
            " started with; set [states.build.config.models.default] for its next start",
        ),
    ],
    ids=["reviewer", "judge", "machine state"],
)
def test_a_session_that_keeps_its_driver_refuses_a_pick(
    tmp_path: pathlib.Path, arguments: dict[str, Any], pick: ipc_requests.DriverPick, line: str
) -> None:
    """The reason names what the session is and the setting for the next one."""
    said: list[str] = []
    wf = _loop_harness(tmp_path, [pick], said, **arguments)
    parts = wf.parts
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    loop_steer.take_pick(wf, state, loop_conversation.Conversation())
    assert said == [line]
    assert wf.parts is parts


def test_a_machine_state_takes_the_picks_of_its_own_queue(tmp_path: pathlib.Path) -> None:
    """A pick typed at a machine state must be taken, or it would wait for ever unrefused."""
    instance, state_dir = tmp_path / "instance", tmp_path / "instance" / "state"
    state_dir.mkdir(parents=True)
    bridges = machine_agent._build_machine_bridges(
        instance, state_dir, event_log.EventSink(state_dir / "logs.jsonl")
    )
    ipc_requests.request_driver(state_dir, model="deep")
    assert bridges.take_pick() == ipc_requests.DriverPick("deep", "", ("model deep",))


_CHILD = "CHILD: do the part"


def _with_children(endpoint: Endpoint) -> None:
    """Offer the model the parallel tool and its commands."""
    config = paths.global_config_path()
    text = config.read_text().replace("judges = []", "judges = []\ntool = true")
    config.write_text(text.replace('run_commands = "deny"', 'run_commands = "allow"'))


def test_a_running_child_goes_on_across_a_change_of_its_parent(endpoint: Endpoint) -> None:
    """The same process ends the work, and its result reaches the parent's new driver."""
    _with_children(endpoint)
    ready, changed = threading.Event(), threading.Event()
    pids: list[int | None] = []
    models: list[str] = []
    reached: list[bool] = []

    def route(request: dict[str, Any]) -> launch_env.Reply:
        if _CHILD in children_cli._first_task(request):
            models.append(request["model"])
            ready.set()
            assert changed.wait(60)
            return ("finish_session", {"summary": "The part is done."})
        turn, ids = children_cli._turn(request), children_cli._started(request)
        if turn == 0:
            return ("parallel", {"task": _CHILD})
        child = roles.directory(ids[0])
        if turn == 1:
            assert ready.wait(60)
            pids.append(process.read_worker_pid(child))
            return picking("s-AAAAAA", {"model": "deep"})(request)
        if turn == 2:
            models.append(request["model"])
            pids.append(process.read_worker_pid(child) if process.worker_is_alive(child) else None)
            changed.set()
            return ("read_background", {"id": ids[0], "wait_s": 60})
        reached.append("The part is done." in json.dumps(request["messages"]))
        return launch_env.FINISH

    endpoint.script.extend([route] * 12)
    run()  # the task of the child stays open: its parent marks none here
    assert reached and reached[0]
    assert pids[0] is not None and pids[0] == pids[1]
    # A running child keeps its own driver; the parent's next call runs the new one.
    assert models == ["claude-base", "claude-opus-5-6"]
    assert [row["model"] for row in journal() if row["type"] == "driver.set"] == ["claude-opus-5-6"]


def test_a_background_command_goes_on_across_a_change(endpoint: Endpoint) -> None:
    """One process prints before and after the change, and the new driver reads both."""
    _with_children(endpoint)
    go = pathlib.Path.cwd() / "go"
    read: list[tuple[str, str]] = []
    models: list[str] = []
    script = f"echo before $$; while [ ! -e '{go}' ]; do sleep 0.1; done; echo after $$"

    def route(request: dict[str, Any]) -> launch_env.Reply:
        turn = children_cli._turn(request)
        if turn == 0:
            return ("run_command", {"argv": ["sh", "-c", script], "background": True})
        if turn == 1:
            return picking("s-AAAAAA", {"model": "deep"})(request)
        if turn == 2:
            models.append(request["model"])
            go.touch()
            return ("read_background", {"id": "bg1", "wait_s": 60})
        text = json.dumps(request["messages"])
        read.extend((word, pid) for word, pid in re.findall(r"(before|after) (\d+)", text))
        return launch_env.FINISH

    endpoint.script.extend([route] * 6)
    assert run() == 0
    assert models == ["claude-opus-5-6"]
    assert {word for word, _pid in read} == {"before", "after"}
    assert len({pid for _word, pid in read}) == 1, "one process printed both"
    rows = [row for row in journal() if row["type"].startswith("command.")]
    assert len({row["background_id"] for row in rows}) == 1


def test_a_child_that_starts_after_the_change_runs_the_new_driver(endpoint: Endpoint) -> None:
    _with_children(endpoint)
    models: list[str] = []

    def route(request: dict[str, Any]) -> launch_env.Reply:
        if _CHILD in children_cli._first_task(request):
            models.append(request["model"])
            return launch_env.FINISH
        turn, ids = children_cli._turn(request), children_cli._started(request)
        if turn == 0:
            return picking("s-AAAAAA", {"model": "deep"})(request)
        if turn == 1:
            return ("parallel", {"task": _CHILD})
        return ("read_background", {"id": ids[0], "wait_s": 60}) if turn == 2 else launch_env.FINISH

    endpoint.script.extend([route] * 8)
    run()  # the task of the child stays open: its parent marks none here
    assert models == ["claude-opus-5-6"]
