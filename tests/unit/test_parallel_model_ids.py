# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A `claude_code` model id the run's model names in the `parallel` tool, through the tool path."""

from __future__ import annotations

import functools
import json
import pathlib
import subprocess
from typing import Any
from unittest import mock

import pytest

from agent6 import budget as agent6_budget
from agent6 import child_records
from agent6.app.parallel import child_runtime
from agent6.app.parallel import children as app_children
from agent6.config import model as config_model
from agent6.graph import curator as graph_curator
from agent6.harness import driver_parts, loop, operator_bridge, provider_call, run_chain
from agent6.providers import provider_types
from agent6.sessions import journal
from agent6.sessions import layout as sessions_layout
from agent6.tools import dispatch
from agent6.ui.cli import parallel as parallel_cmd

_REFUSED = ["--x", "-x", ".x", "a b", "a/b", "a:b", "a@b", "", "c" * 43]
_STARTED = ["c" * 42, "opus", "claude-haiku-4-5-20251001"]


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


class _Events:
    def __init__(self, path: pathlib.Path) -> None:
        self.path = path

    def emit(self, event: journal.Event) -> None:
        del event


def _tool_call(spec: str) -> provider_types.ProviderResponse:
    args = {"task": "consult", "spec": spec}
    return provider_types.ProviderResponse(
        text="",
        tool_uses=({"id": "t1", "name": "parallel", "input": args},),
        stop_reason="tool_use",
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        raw={"content": [{"type": "tool_use", "id": "t1", "name": "parallel", "input": args}]},
    )


def _answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, spec: str
) -> tuple[dict[str, Any], list[str]]:
    """Run a parent turn whose model calls `parallel`; return its answer and the routes started."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    base = _git(repo, "rev-parse", "HEAD")
    started: list[str] = []

    def fake_child(spec: child_records.ChildSpec, task: str, **_: object) -> Any:
        del task
        started.append(spec.settings.route.spec if spec.settings is not None else "")
        end = child_records.ChildEnd("failed", error="not run")
        return child_records.ChildResult(spec, spec.worktree, f"agent6/{spec.session_id}", end)

    monkeypatch.setattr(child_runtime, "run_child_to_completion", fake_child)
    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "p": {"backend": "openai", "base_url": "http://localhost:1/v1"},
                "cc": {"backend": "claude_code"},
            },
            "models": {
                "default": {"model": "p/base"},
                "reviewer": {"model": "cc/sonnet[1m]"},
                "small": {"model": "cc/haiku[1m]"},
            },
            "harness": {"parallel": {"tool": True, "judges": []}},
        }
    )
    layout = sessions_layout.SessionLayout(state_dir=tmp_path / "state", session_id="run-abc")
    spawner = app_children.build_child_spawner(
        cfg,
        repo,
        tmp_path / "state",
        explicit_leaves=frozenset(),
        parent_session_id="run-abc",
        runtime=parallel_cmd.child_runtime(),
    )
    events: Any = _Events(layout.session_dir / "logs.jsonl")
    provider = mock.MagicMock()
    provider.call.side_effect = [
        _tool_call(spec),
        provider_types.ProviderResponse(
            text="done",
            tool_uses=(),
            stop_reason="end_turn",
            input_tokens=1,
            output_tokens=1,
            cache_read_tokens=0,
            cache_write_tokens=0,
            raw={"content": [{"type": "text", "text": "done"}]},
        ),
    ]
    loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(repo, ref="refs/agent6/parent", fallback_parent=base),
            config=cfg,
            provider=provider,
            call=provider_call.CallSettings(retry_count=0, retry_delay_s=0.0),
        ),
        dispatcher=dispatch.ToolDispatcher(
            root=repo, config=cfg, isolation="none", session_dir=layout.session_dir, events=None
        ),
        logger=lambda _m: None,
        events=events,
        curator=graph_curator.GraphCurator(layout),
        budget=agent6_budget.BudgetTracker(
            max_usd=10.0, max_tokens_fallback=-1, max_plan_points=-1
        ),
        resume_state_path=layout.session_dir / "loop_state.json",
        bridge=operator_bridge.OperatorBridge(child_spawner=spawner),
        max_turns=2,
    ).run("start")
    second = provider.call.call_args_list[1]
    messages = second.kwargs.get("messages") or second.args[1]
    (answer,) = [
        json.loads(block["content"])
        for message in messages
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    return answer, started


@pytest.mark.parametrize("model", _REFUSED)
def test_a_model_named_claude_code_id_outside_the_rule_is_refused_before_a_clone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """An id the run's model names reached the unjailed `claude --model` argument unchecked."""
    answer, started = _answer(tmp_path, monkeypatch, f"cc/{model}")
    assert not answer["dispatched"] and started == []
    assert not list((tmp_path / "xdg-state").rglob("*.git"))
    if model:
        assert "starts with a letter" in answer["message"]


@pytest.mark.parametrize("model", _STARTED)
def test_a_model_named_claude_code_id_inside_the_rule_starts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """An id of at most 42 letters, digits, `.`, `-` and `_` after a letter starts a child."""
    answer, started = _answer(tmp_path, monkeypatch, f"cc/{model}")
    assert answer["dispatched"] and started == [f"cc/{model}"]


def test_an_effort_on_a_route_does_not_bypass_the_id_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer, started = _answer(tmp_path, monkeypatch, "low:cc/sonnet[1m]")
    assert not answer["dispatched"] and started == []
    assert "starts with a letter" in answer["message"]


@pytest.mark.parametrize(
    ("selector", "route"),
    [
        ("reviewer", "cc/sonnet[1m]"),
        ("low:reviewer", "cc/sonnet[1m]"),
        ("small", "cc/haiku[1m]"),
        ("low:small", "cc/haiku[1m]"),
    ],
)
def test_a_role_set_to_an_id_of_another_form_starts_by_the_roles_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, selector: str, route: str
) -> None:
    """The operator's role id is outside the rule, and the run's model reaches it by name."""
    answer, started = _answer(tmp_path, monkeypatch, selector)
    assert answer["dispatched"] and started == [route]


def test_the_tool_refuses_an_unknown_word_with_the_roles(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run's model reads which roles there are, and nothing starts."""
    answer, started = _answer(tmp_path, monkeypatch, "smal")
    assert not answer["dispatched"] and started == []
    assert (
        '"smal": no such role (roles: default, helper, planner, reviewer, small, worker);'
        " name a model as provider/model (configured providers: cc, p)"
    ) in answer["message"]
