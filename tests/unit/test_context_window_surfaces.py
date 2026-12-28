# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The context use each front-end shows for a provider that only its `--config` file holds.

A cached window counts only under the provider's current settings, so a front-end that dropped
the file would show no context use. The web's case is in `tests/web/test_web_server.py`.
"""

from __future__ import annotations

import io
import json
import pathlib
import time
from collections.abc import Iterator

import pytest

from agent6 import paths
from agent6.app import run
from agent6.app.session import setup as session_setup
from agent6.config import layer, layer_data, provider_config
from agent6.ui.acp import model as acp_model
from agent6.ui.acp import runner
from agent6.ui.acp import server as acp_server
from agent6.ui.acp import session as acp_session
from agent6.ui.cli import entry, steer_menu
from agent6.ui.tui import app as tui_app
from agent6.viewmodel import listing, tail
from agent6.viewmodel.session import state as session_state
from agent6.viewmodel.session import view as state_view
from tests import price_env, window_env


@pytest.fixture(params=list(window_env.WINDOWS))
def recorded(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[pathlib.Path]:
    """Enter a scratch workspace holding `gateway.toml` and yield its recorded run's directory."""
    monkeypatch.chdir(tmp_path)
    session = paths.state_dir(tmp_path) / "sessions" / "runs" / "windowed"
    session.mkdir(parents=True)
    rows = "".join(json.dumps(event) + "\n" for event in window_env.events(request.param))
    (session / "logs.jsonl").write_text(rows, encoding="utf-8")
    with window_env.listed(tmp_path, request.param):
        yield session


def _editor(
    recorded: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[runner.RunBridge, acp_session.Session, list[acp_model.Update]]:
    """Return a bridge under the workspace's config file, its session and the updates it sends."""
    sent: list[acp_model.Update] = []
    server = acp_server.ACPServer(stdin=io.BytesIO(), stdout=io.BytesIO())

    def send(_session_id: str, update: acp_model.Update) -> None:
        sent.append(update)

    monkeypatch.setattr(server, "update", send)
    cwd = pathlib.Path.cwd()
    bridge = runner.RunBridge(server=server, config_paths=(cwd / "gateway.toml",))
    return bridge, acp_session.Session(acp_id="s", cwd=cwd, session_id=recorded.name), sent


def _usage(sent: list[acp_model.Update]) -> list[acp_model.Update]:
    return [update for update in sent if isinstance(update, acp_model.UsageUpdate)]


def test_context_use_needs_the_config_that_holds_the_provider(recorded: pathlib.Path) -> None:
    """A listing cached under other settings, or for no provider, gave a wrong percent."""
    state = session_state.fold_session(tail.tail_events(recorded / "logs.jsonl", follow=False))
    config = pathlib.Path.cwd() / "gateway.toml"
    moved, broken = config.with_name("moved.toml"), config.with_name("broken.toml")
    moved.write_text(config.read_text().replace("127.0.0.1", "localhost"))
    broken.write_text("[providers", encoding="utf-8")
    assert state_view.context_fill(state, (config,)) == window_env.PERCENT
    for config_paths in ((), (moved,), (broken,), (config.with_name("missing.toml"),)):
        assert state_view.context_fill(state, config_paths) is None, config_paths


def test_context_use_counts_against_the_window_of_the_price_list(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No front-end showed the context use of a GPT model on the OpenAI API."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    config = tmp_path / "openai.toml"
    config.write_text(
        '[providers.o]\nbackend = "responses"\nbase_url = "https://api.openai.com/v1"\n'
        '[models.default]\nmodel = "o/gpt-x"\n',
        encoding="utf-8",
    )
    price_env.write_list(
        {"openai/gpt-x": [1, 2]},
        url=provider_config.DEFAULT_PRICE_LIST,
        windows={"openai/gpt-x": 1_050_000},
    )
    call = {"type": "model.call", "actor": "worker", "provider": "o", "model": "gpt-x"}
    done = {"type": "model.result", "actor": "worker", "ok": True, "input_tokens": 420_000}
    state = session_state.fold_session([window_env.START, call, done])
    assert state_view.context_fill(state, (config,)) == 40


def test_attach_json_and_the_pause_menu_read_their_config_files(
    recorded: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = pathlib.Path.cwd() / "gateway.toml"
    assert entry.main(["--config", str(config), "attach", recorded.name, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["context_used_percent"] == window_env.PERCENT
    readout = f" · ctx 41,000 tok ({window_env.PERCENT}%)"
    steer_menu.pause_line("/status", recorded, config_paths=(config,))
    assert readout in capsys.readouterr().out
    lines = iter(["/status", "/continue"])
    steer_menu.pause_menu(recorded, input_fn=lambda _prompt: next(lines), config_paths=(config,))
    assert readout in capsys.readouterr().out


def test_the_dashboard_reads_its_config_files(recorded: pathlib.Path) -> None:
    app = tui_app.Agent6TUI(recorded, config_paths=(pathlib.Path.cwd() / "gateway.toml",))
    app.state = session_state.fold_session(tail.tail_events(recorded / "logs.jsonl", follow=False))
    assert app.context_used_percent() == window_env.PERCENT


def test_an_editor_gets_a_live_runs_usage_under_the_servers_config_files(
    recorded: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An editor gets no usage update at all while the window is unknown."""
    bridge, session, sent = _editor(recorded, monkeypatch)
    log = recorded / "logs.jsonl"
    rows = log.read_bytes()
    log.unlink()

    def execute(*_args: object, **_kwargs: object) -> int:
        log.write_bytes(rows)
        return 0

    def loaded(*_args: object, **_kwargs: object) -> layer_data.EffectiveConfig:
        return layer.load_effective(session.cwd, bridge.config_paths)

    monkeypatch.setattr(run, "run_task", execute)
    monkeypatch.setattr(session_setup, "load_session_config", loaded)
    bridge._run(session, "t", resuming=False, started_at=time.time())
    assert _usage(sent) == [acp_model.UsageUpdate(41_000, 100_000, 0.0)]


def test_an_editor_gets_a_reopened_runs_usage_under_the_servers_config_files(
    recorded: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge, session, sent = _editor(recorded, monkeypatch)
    saved = session.layout(paths.state_dir(session.cwd))
    row = listing.summarize_session_dir(recorded)
    bridge.sessions()._replay(session, saved, row, sent.append)
    assert _usage(sent) == [acp_model.UsageUpdate(41_000, 100_000, 0.0)]
