from __future__ import annotations

import json
import pathlib
import secrets
import sys
from typing import Any

import pytest

from agent6 import paths
from agent6.app import role_providers
from agent6.providers import provider_types
from agent6.sessions import layout
from agent6.ui.cli import entry
from agent6.viewmodel import receipt
from tests import child_env
from tests.unit import test_harness

_RESULT = "result $HOME; *.txt"


class _Scripted:
    def __init__(self, expected: str) -> None:
        self.expected = expected
        self.calls = 0

    def call(
        self, *, messages: list[dict[str, Any]], **_kwargs: Any
    ) -> provider_types.ProviderResponse:
        self.calls += 1
        if self.calls == 1:
            script = (
                "import pathlib, sys; "
                "value = pathlib.Path('seed.txt').read_text(); "
                "pathlib.Path(sys.argv[1]).write_text(value); print(value)"
            )
            argv = [sys.executable, "-c", script, _RESULT]
            return test_harness._tool_resp("run_command", {"argv": argv}, tool_id="copy")

        assert self.calls == 2, "finish: the CLI requested another turn after finish_session"
        blocks = [block for message in messages for block in message["content"]]
        results = [b for b in blocks if b["type"] == "tool_result"]
        assert len(results) == 1 and results[0]["tool_use_id"] == "copy", (
            f"returned output: expected the result of the copy command, got {results}"
        )
        assert not results[0].get("is_error"), f"execution: run_command failed: {results[0]}"
        result = json.loads(results[0]["content"])
        assert result.get("returncode") == 0 and not result["exec_failed"], (
            f"execution: run_command failed: {result}"
        )
        assert result["stdout"] == self.expected + "\n", "returned output: stdout differs from seed"
        return test_harness._tool_resp(
            "finish_session", {"summary": "Copied seed"}, tool_id="finish"
        )


def test_none_task_returns_command_output_to_provider(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A CLI task under isolation none returns the supervised command's stdout before finishing."""
    repo = tmp_path / "repo"
    repo.mkdir()
    child_env.git(repo, "init", "-q", "-b", "main")
    seed = secrets.token_hex(16)
    (repo / "seed.txt").write_text(seed)
    child_env.git(repo, "add", "seed.txt")
    child_env.git(repo, "commit", "-qm", "seed")
    monkeypatch.chdir(repo)
    paths.global_config_dir().mkdir(parents=True, exist_ok=True)
    paths.global_config_path().write_text(
        '[sandbox]\nisolation = "none"\nrun_commands = "allow"\n'
        '[models.default]\nmodel = "p/m"\nverify = "never"\n[models.worker]\nmodel = "p/m"\n'
        '[providers.p]\nbackend = "openai"\nbase_url = "http://127.0.0.1:1"\n'
        'api_key_env = "PROBE_KEY"\n[review]\nwhen = "never"\n'
        "[harness.verify]\ncommand = []\nat_start = false\n"
        '[git]\ncontrol = "model"\n'
    )
    monkeypatch.setenv("PROBE_KEY", "test-key")
    monkeypatch.setenv("AGENT6_DEBUG", "1")
    if sys.platform == "darwin":
        monkeypatch.delenv("AGENT6_JAIL_BIN", raising=False)
    provider = _Scripted(seed)

    def provider_factory(*_args: Any, **_kwargs: Any) -> _Scripted:
        return provider

    monkeypatch.setattr(role_providers, "build_role_provider", provider_factory)

    code = entry.cli_main(["run", "--session-id", "smoke", "Copy seed.txt and print its contents."])
    output = capsys.readouterr()
    assert provider.calls, f"startup: CLI exited {code} before calling the provider: {output.err}"
    assert "UNSANDBOXED" in output.err, "startup: missing unconfined warning"
    assert (repo / _RESULT).is_file(), "execution: command did not create the literal result path"
    assert (repo / _RESULT).read_text() == seed, "execution: result file differs from seed"
    assert provider.calls == 2, "returned output: provider never received a second turn"
    assert code == 0, f"finish: CLI exited {code}: {output.err}"

    saved = layout.SessionLayout(paths.state_dir(repo), "smoke")
    events = [json.loads(line) for line in saved.logs_path.read_text().splitlines()]
    assert any(e["type"] == "jail.degraded" and "UNCONFINED" in e["detail"] for e in events), (
        "startup: journal lacks the supervisor's unconfined warning"
    )
    tools = [e for e in events if e["type"] == "tool.result"]
    assert [(e["name"], e["ok"]) for e in tools] == [
        ("run_command", True),
        ("finish_session", True),
    ]
    command, _ = tools
    assert command["exit_code"] == 0 and command["stdout_tail"] == seed + "\n"
    stops = [e for e in events if e["type"] == "session.stop"]
    assert [(e["reason"], e["last_turn"]) for e in stops] == [("finish_session", 2)], (
        "finish: expected finish_session on turn two"
    )
    view = receipt.read_receipt(saved.session_dir, repo)
    assert len(view.targets) == 1, "execution: expected one recorded supervisor"
    stamp = view.targets[0]
    assert stamp.execution_id == command["execution_id"] == stops[0]["execution_id"]
    assert stamp.target.transport == "local" and stamp.target.launcher_instance
    assert stamp.target.command_root == repo.resolve()
    assert [(job.target_id, job.outcome) for job in view.jobs] == [(stamp.target_id, "settled")], (
        "finish: the local supervisor did not confirm job cleanup"
    )
