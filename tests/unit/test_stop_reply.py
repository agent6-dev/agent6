"""Stop a real run while the provider, dispatcher or finish still has the turn."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable
from typing import Any
from unittest import mock

import pytest

from agent6 import paths, portable
from agent6.app import role_providers, stop
from agent6.config import layer
from agent6.config import model as config_model
from agent6.providers import provider_types
from agent6.sessions import ipc
from agent6.tools import dispatch, results
from agent6.ui.cli import entry
from tests import launch_env
from tests.unit import test_children_background as background
from tests.unit import test_claude_code_provider as claude
from tests.unit import test_parent_stop as parent_stop


def prepare(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Enter a new repository and return the run's session directory."""
    repo = tmp_path / "repo"
    background._init_repo(repo)
    monkeypatch.chdir(repo)
    return paths.state_dir(repo) / "sessions" / "runs" / "parent-AAAAAA"


def run(
    parent: pathlib.Path,
    reply: Callable[[dict[str, Any]], launch_env.Reply],
    *flags: str,
    resume: bool = False,
    judges: tuple[str, ...] = (),
) -> int:
    """Run or resume a parent against a hand-driven provider, with child dispatch enabled."""
    tmp_path = pathlib.Path.cwd().parent
    with launch_env.scripted_provider(reply_for=reply) as (url, _calls):
        cfg = config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "openai", "base_url": url}},
                "models": {"default": {"model": "p/m"}},
                "git": {"worktree": {"base_dir": str(tmp_path / "clones")}},
                "sandbox": {"isolation": "none", "run_commands": "allow"},
                "harness": {
                    "parallel": {"tool": True, "judges": judges},
                    "verify": {"command": []},
                },
                "review": {"when": "never"},
            }
        )
        config = tmp_path / "config.toml"
        config.write_text(layer.materialize(cfg, explicit_leaves=frozenset()))
        if resume:
            return entry.cli_main(
                ["--config", str(config), "resume", parent.name, "--auto-approve"]
            )
        return entry.cli_main(
            [
                "--config",
                str(config),
                "run",
                "--auto-approve",
                *flags,
                "--session-id",
                parent.name,
                "PARENT: split",
            ]
        )


@pytest.mark.parametrize("when", ["reply", "legacy", "write_error", "list_dir", "finish_session"])
def test_stop_preempts_tools_and_finish(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """A stop could lose to a reply, a second tool or an already dispatched finish."""
    parent = prepare(tmp_path, monkeypatch)
    atomic_write = portable.atomic_write
    dispatch_tool = dispatch.ToolDispatcher.dispatch
    called: list[str] = []

    def fail_marker(path: pathlib.Path, *args: Any, **kwargs: Any) -> None:
        if path == parent / ipc.STOP_REQUEST_FILE:
            raise OSError("marker unavailable")
        atomic_write(path, *args, **kwargs)

    def record(
        dispatcher: dispatch.ToolDispatcher, name: str, *args: Any, **kwargs: Any
    ) -> results.ToolResult:
        called.append(name)
        result = dispatch_tool(dispatcher, name, *args, **kwargs)
        if when == name:
            assert stop.stop_session(parent, request_only=True).ok
        return result

    def reply(_body: dict[str, Any]) -> launch_env.Reply:
        if when == "legacy":
            (parent / ipc.STOP_REQUEST_FILE).write_text("now")
        elif when in ("reply", "write_error"):
            assert stop.stop_session(parent, request_only=True).ok == (when == "reply")
        if when == "finish_session":
            return [("list_dir", {}), launch_env.FINISH]
        return [
            ("list_dir", {}),
            ("apply_edit", {"path": "late", "new_string": "late"}),
            launch_env.FINISH,
        ]

    if when == "write_error":
        monkeypatch.setattr(portable, "atomic_write", fail_marker)
    monkeypatch.setattr(dispatch.ToolDispatcher, "dispatch", record)
    code = run(parent, reply)
    expected = {"list_dir": ["list_dir"], "finish_session": ["list_dir", "finish_session"]}
    assert called == expected.get(when, [])
    assert not pathlib.Path("late").exists()
    assert parent_stop._end(parent)["reason"] == "steer_abort"
    assert code == 130
    if not called:
        return

    resumed: list[dict[str, Any]] = []

    def finish(body: dict[str, Any]) -> launch_env.Reply:
        resumed.append(body)
        return launch_env.FINISH

    monkeypatch.setattr(dispatch.ToolDispatcher, "dispatch", dispatch_tool)
    assert run(parent, finish, resume=True) == 0
    messages = resumed[0]["messages"]
    (calls,) = [m["tool_calls"] for m in messages if m.get("tool_calls")]
    replies = [m for m in messages if m["role"] == "tool"]
    names = ["list_dir", "finish_session"]
    if when == "list_dir":
        names.insert(1, "apply_edit")
    assert [c["function"]["name"] for c in calls] == names
    assert [m["tool_call_id"] for m in replies] == [c["id"] for c in calls]
    assert "entries" in json.loads(replies[0]["content"])
    for name, message in zip(names[len(called) :], replies[len(called) :], strict=True):
        assert json.loads(message["content"]) == {
            "error": f"{name} was interrupted before it returned and was not re-run"
        }


def test_stop_cuts_a_busy_stream(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stream with no quiet interval never polled for an operator stop."""
    parent = prepare(tmp_path, monkeypatch)
    binary, capture = claude._install(
        tmp_path, {"turns": [[{"text": "streaming"}]], "rate_limit": {"when": "before_round"}}
    )
    provider = claude._provider(binary)
    outcomes: list[stop.StopOutcome] = []

    def stop_on_text(_text: str) -> None:
        outcomes.append(stop.stop_session(parent, request_only=True))

    class Worker:
        def call(self, **kwargs: Any) -> provider_types.ProviderResponse:
            kwargs["text_delta_callback"] = stop_on_text
            return provider.call(**kwargs)

    monkeypatch.setattr(role_providers, "build_role_provider", mock.Mock(return_value=Worker()))
    try:
        assert run(parent, lambda _: "unused") == 130
        assert outcomes and outcomes[0].ok
        assert "model call was cut short" in parent_stop._end(parent)["summary"]
        assert not claude._alive(claude._spawns(capture)[0]["pid"])
    finally:
        provider.close()
