from __future__ import annotations

import functools
import json
import pathlib
import subprocess
from typing import Any
from unittest import mock

import pytest

from agent6 import paths
from agent6.app import role_providers
from agent6.app.session import runtime as session_runtime
from agent6.config import model as config_model
from agent6.harness import (
    driver_parts,
    guards,
    loop,
    loop_conversation,
    loop_state,
    run_chain,
    tool_effects,
)
from agent6.providers import provider_types
from agent6.tools import dispatch, results
from agent6.ui.cli import entry
from tests.unit.turn_context import turn_context


def _dispatcher(tmp_path: pathlib.Path, checkin: float) -> dispatch.ToolDispatcher:
    root = tmp_path / "repo"
    root.mkdir(exist_ok=True)
    session_dir = tmp_path / "session"
    session_dir.mkdir(exist_ok=True)
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "allow"},
            "harness": {"command_checkin_s": checkin},
        }
    )
    return dispatch.ToolDispatcher(
        root=root,
        config=cfg,
        isolation="none",
        session_dir=session_dir,
        command_access=session_runtime.prepare_local_execution(cfg, root, "none"),
    )


@pytest.mark.parametrize(
    ("action", "idle"),
    [
        ("completed", 0),
        ("failed", 0),
        ("roster", 2),
        ("stopped", 2),
        ("exited_during_read", 2),
        ("live_poll", 1),
        ("handback", 0),
        ("detached", 0),
    ],
)
def test_settled_accounting_follows_the_actual_command_result(
    tmp_path: pathlib.Path, action: str, idle: int
) -> None:
    """A command restarts the streak, a live poll holds it, a roster or ended-job read counts."""
    d = _dispatcher(tmp_path, checkin=0.1 if action == "handback" else 30.0)
    wf = loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path / "repo"),
            config=config_model.Config(),
            provider=mock.MagicMock(),
        ),
        dispatcher=d,
        logger=lambda _line: None,
    )
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    state.verify.note_pass()
    state.settled = guards.SettledGuard(tree="tree", idle=1)
    turn = loop_state.TurnState(
        number=3, resp=mock.MagicMock(), assistant=loop_conversation.AssistantMessage((), ())
    )
    try:
        sibling = d.dispatch("run_command", {"argv": ["/bin/sleep", "60"], "background": True})
        assert isinstance(sibling, results.ExecResult) and sibling.background_id
        name = "run_command"
        raw: dict[str, Any] = {"argv": ["/bin/true"]}
        if action == "failed":
            raw = {"argv": ["/bin/false"]}
        elif action == "roster":
            name = "read_background"
            raw = {}
        elif action == "live_poll":
            name, raw = "read_background", {"id": sibling.background_id, "wait_s": 0}
        elif action in ("handback", "detached"):
            raw = {"argv": ["/bin/sleep", "60"], "background": action == "detached"}
        elif action in ("stopped", "exited_during_read"):
            selected = d.dispatch("run_command", {"argv": ["/bin/sleep", "1"], "background": True})
            assert isinstance(selected, results.ExecResult)
            if action == "stopped":
                d.dispatch("stop_background", {"id": selected.background_id})
            name, raw = "read_background", {"id": selected.background_id, "wait_s": 5}
        outcome = d.dispatch(name, raw)
        tool_effects.note(wf, state, turn, name, outcome, raw)
        guards.verify_settled(turn, state, turn_context(tree_sha=lambda: "tree"))
        assert state.settled.idle == idle
    finally:
        d.close()
    roster = d.dispatch("read_background", {}).to_wire()["shells"]
    assert roster and all("running" not in line for line in roster)


class _Scripted:
    def __init__(self, poll: bool) -> None:
        self.poll = poll
        self.calls = 0

    def call(self, **_kwargs: Any) -> provider_types.ProviderResponse:
        self.calls += 1
        assert self.calls <= 8, "the CLI requested a turn after the scripted finish"
        if self.calls == 1:
            name, raw = "apply_edit", {"path": "new.txt", "new_string": "work\n"}
        elif self.calls == 2:
            # Teardown must end this job, not a short sleep expiring under load.
            name, raw = "run_command", {"argv": ["/bin/sleep", "3600"], "background": True}
        elif self.calls == 8:
            name, raw = "finish_session", {"summary": "done"}
        elif self.poll:
            name, raw = "read_background", {"id": "bg1", "wait_s": 0}
        elif self.calls == 4:
            name, raw = "run_command", {"argv": ["git", "diff"]}
        else:
            name, raw = "read_file", {"path": "seed.txt"}
        tools = ({"type": "tool_use", "id": str(self.calls), "name": name, "input": raw},)
        return provider_types.ProviderResponse(
            text="",
            tool_uses=tools,
            stop_reason="tool_use",
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=0,
            cache_write_tokens=0,
            raw={"content": list(tools)},
        )


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.mark.parametrize(
    ("poll", "nudged"),
    [(False, True), (True, False)],
    ids=["reads-after-a-command", "selected-live-polls"],
)
def test_cli_nudges_on_command_free_turns_in_a_row(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    poll: bool,
    nudged: bool,
) -> None:
    """A command restarts the streak, selected zero-wait polls hold it, and three reads nudge."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "seed")
    base = _git(repo, "rev-parse", "HEAD")
    cfg = tmp_path / "config" / "agent6"
    cfg.mkdir(parents=True)
    (cfg / "config.toml").write_text(
        '[sandbox]\nisolation = "none"\nrun_commands = "allow"\n'
        '[models.default]\nmodel = "p/m"\nverify = "never"\nsettled_notice_after_turns = 3\n'
        '[models.worker]\nmodel = "p/m"\n'
        '[providers.p]\nbackend = "openai"\nbase_url = "http://127.0.0.1:1"\n'
        'api_key_env = "PROBE_KEY"\n[review]\nwhen = "never"\n'
        '[harness]\nverify.command = ["true"]\nverify.at_start = false\n'
        '[git]\ncontrol = "model"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg.parent))
    monkeypatch.setenv("PROBE_KEY", "test-key")
    monkeypatch.chdir(repo)
    provider = _Scripted(poll)

    def provider_factory(*_args: Any, **_kwargs: Any) -> _Scripted:
        return provider

    monkeypatch.setattr(role_providers, "build_role_provider", provider_factory)
    assert entry.cli_main(["run", "--session-id", "settled", "write work, then inspect it"]) == 0
    out = capsys.readouterr().out
    session_dir = paths.state_dir(repo) / "sessions" / "runs" / "settled"
    events = [json.loads(line) for line in (session_dir / "logs.jsonl").read_text().splitlines()]
    stop = next(event for event in events if event["type"] == "session.stop")
    job = json.loads((session_dir / "shells" / "bg1" / "result.json").read_text())
    assert job["running"] is False and not job["error"]
    assert isinstance(job["returncode"], int) and job["returncode"] != 0
    assert provider.calls == 8
    assert stop["last_turn"] == 8 and stop["reason"] == "finish_session"
    nudges = [event for event in events if event["type"] == "nudge.verify_settled"]
    assert nudges == ([{**nudges[0], "turn": 7, "idle": 3}] if nudged else [])
    assert stop["verification"] == "unverified"
    assert "committ" not in stop["summary"]
    assert not any(event["type"] == "verify.end" for event in events)
    tool_results = [event for event in events if event["type"] == "tool.result"]
    assert len(tool_results) == 8 and all(event["ok"] for event in tool_results)
    assert tool_results[1]["summary"].startswith("still running as bg1 ")
    if poll:
        assert [event["name"] for event in tool_results[2:]] == ["read_background"] * 5 + [
            "finish_session"
        ]
        assert all(event["summary"].startswith("[bg1] running:") for event in tool_results[2:-1])
    else:
        assert [event["name"] for event in tool_results[2:]] == ["read_file", "run_command"] + [
            "read_file"
        ] * 3 + ["finish_session"]
        assert tool_results[3]["summary"].startswith("exit=0 ")
    assert (repo / "new.txt").read_text() == "work\n"
    assert _git(repo, "rev-parse", "HEAD") == base
    assert _git(repo, "status", "--porcelain") == "?? new.txt"
    assert "nothing verified the final tree" in out
    assert 'resume and run the gate:  agent6 resume settled --steer "verify"' in out
    assert "git was model-controlled" in out and "new untracked files: 1" in out
    assert "changes merged" not in out and "changes are on" not in out
