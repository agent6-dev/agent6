# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A session an earlier release ended on its settled stop still lists and resumes.

The journals under `data/` are the ones that release's writer recorded through `agent6 run`,
their paths moved under `/work`: `settled_stop_green_logs.jsonl` ended `verify_settled` over a
green gate, and `settled_stop_gateless_logs.jsonl` ended `settled` with no gate, after setting
the removed `harness.settled_stop_after` that its `execution.settings` row still names.
"""

from __future__ import annotations

import asyncio
import json
import pathlib
import shutil
import subprocess
from typing import Any

import pytest

from agent6 import paths
from agent6.app import role_providers
from agent6.app.session import runtime as session_runtime
from agent6.providers import provider_types
from agent6.sessions import layout as sessions_layout
from agent6.ui.acp import session as acp_session
from agent6.ui.cli import entry as cli_entry
from agent6.ui.web import model as web_model
from agent6.viewmodel import listing

_DATA = pathlib.Path(__file__).parent / "data"

# Each journal, the session id its run took, and the end label it wrote at the time.
_OLD = (
    ("settled_stop_green_logs.jsonl", "old-verify-settled", "finished · settled"),
    ("settled_stop_gateless_logs.jsonl", "old-settled", "finished · unverified"),
)

_CONFIG = """
[sandbox]
isolation = "none"
run_commands = "allow"

[models.default]
model = "p/m"

[providers.p]
backend = "openai"
base_url = "http://127.0.0.1:1"
api_key_env = "PROBE_KEY"

[review]
when = "never"

[harness.verify]
command = ["true"]
"""


class _Scripted:
    """Answer each call with the next tool call in the script."""

    def __init__(self, *script: tuple[str, dict[str, Any]]) -> None:
        self.script = script
        self.calls = 0

    def call(self, **_kwargs: Any) -> provider_types.ProviderResponse:
        assert self.calls < len(self.script), "a turn past the script"
        name, tool_input = self.script[self.calls]
        self.calls += 1
        tools = ({"type": "tool_use", "id": f"t{self.calls}", "name": name, "input": tool_input},)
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


def _repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Return a seeded repository as the cwd, with private state and config homes."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    config_home = tmp_path / "config"
    (config_home / "agent6").mkdir(parents=True)
    (config_home / "agent6" / "config.toml").write_text(_CONFIG, encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    monkeypatch.setenv("PROBE_KEY", "sk-probe")
    monkeypatch.delenv("AGENT6_DETACHED_AWAY", raising=False)
    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (
        ("init", "-q", "-b", "main"),
        ("config", "user.email", "t@example.com"),
        ("config", "user.name", "t"),
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "seed.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "seed"], check=True)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(session_runtime, "select_isolation", _none_isolation)
    return repo


def _none_isolation(*_a: Any, **_k: Any) -> str:
    return "none"


def _no_prompt(_session: acp_session.Session, _text: str) -> str:
    raise AssertionError("the listing sends no prompt")


def _run_dir(repo: pathlib.Path, session_id: str) -> pathlib.Path:
    return sessions_layout.bucket_dir(paths.state_dir(repo), "runs") / session_id


def _use(monkeypatch: pytest.MonkeyPatch, provider: _Scripted) -> None:
    def _factory(*_a: Any, **_k: Any) -> _Scripted:
        return provider

    monkeypatch.setattr(role_providers, "build_role_provider", _factory)


@pytest.mark.parametrize(("journal", "session_id", "label"), _OLD)
def test_an_old_settled_end_lists_with_the_end_its_journal_recorded(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    journal: str,
    session_id: str,
    label: str,
) -> None:
    """`sessions list`, the web hub and the TUI hub show the end the old journal recorded."""
    from textual import widgets

    from agent6.ui.tui import home as tui_home

    repo = _repo(tmp_path, monkeypatch)
    run_dir = _run_dir(repo, session_id)
    run_dir.mkdir(parents=True)
    shutil.copyfile(_DATA / journal, run_dir / "logs.jsonl")

    assert cli_entry.cli_main(["sessions", "list"]) == 0
    (row,) = [line for line in capsys.readouterr().out.splitlines() if session_id in line]
    assert label in row
    (web_row,) = web_model.hub_payload(repo)["sessions"]
    assert (web_row["status"], web_row["status_label"]) == ("finished", label)

    async def scenario() -> str:
        app = tui_home.Agent6HomeApp(paths.state_dir(repo), repo)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            table = app.screen.query_one("#sessions", widgets.DataTable)
            return str(table.get_row_at(0)[1])

    assert asyncio.run(scenario()) == label


@pytest.mark.parametrize(("journal", "session_id", "label"), _OLD)
def test_an_old_settled_session_resumes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    journal: str,
    session_id: str,
    label: str,
) -> None:
    """`agent6 resume` continues a session whose journal ends on the settled stop.

    The run, its branch and its snapshot come from a run of the same task; its journal is the
    old one, so the resume reads every line that release wrote, and the listing reads the end
    the resume adds. An editor's `session/list` offers the session to reopen.
    """
    repo = _repo(tmp_path, monkeypatch)
    _use(
        monkeypatch,
        _Scripted(
            ("apply_edit", {"path": "new.txt", "new_string": "work\n"}),
            ("finish_session", {"summary": "wrote the work"}),
        ),
    )
    assert (
        cli_entry.cli_main(["run", "--session-id", session_id, "write work, then inspect it"]) == 0
    )
    logs = _run_dir(repo, session_id) / "logs.jsonl"
    old = (_DATA / journal).read_text(encoding="utf-8")
    logs.write_text(old, encoding="utf-8")
    listed = listing.summary_row(listing.summarize_session_dir(_run_dir(repo, session_id)))
    assert listed["status_label"] == label
    editor = acp_session.Sessions(run=_no_prompt, state_dir_for=paths.state_dir)
    offered = editor.list({"cwd": str(repo)})["sessions"]
    assert [row["sessionId"] for row in offered] == [session_id]

    resumed = _Scripted(
        ("run_verify_command", {}), ("finish_session", {"summary": "checked the work"})
    )
    _use(monkeypatch, resumed)
    assert cli_entry.cli_main(["resume", session_id]) == 0
    assert resumed.calls == 2
    text = logs.read_text(encoding="utf-8")
    assert text.startswith(old)
    added = [json.loads(line) for line in text[len(old) :].splitlines()]
    assert any(event["type"] == "session.resume" for event in added)
    (stop,) = [event for event in added if event["type"] == "session.stop"]
    assert stop["reason"] == "finish_session"
    listed = listing.summary_row(listing.summarize_session_dir(_run_dir(repo, session_id)))
    assert listed["status_label"] == "passed"
