# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""An execution records its settings without keeping credentials or applying old values."""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from agent6 import child_records, kinds, paths
from agent6.app import execution_harness, stamps, worktrees
from agent6.app.session import mcp_roster, setup
from agent6.config import layer
from agent6.config import model as config_model
from agent6.sessions import event_log, journal, layout, manifest, process
from agent6.ui.cli import entry, sessions_show
from agent6.viewmodel import execution_settings, receipt, telemetry
from agent6.viewmodel.session import log
from tests import launch_env, mcp_peer
from tests.unit import test_ask_followup


def test_settings_record_the_rows_config_show_prints(tmp_path: pathlib.Path) -> None:
    """A flag, a preset and an override file keep distinct origins.

    The record masked every free-form string, so a commit name read `***` beside a
    `config show` that printed it.
    """
    cfg = paths.repo_config_path(tmp_path)
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text('[agent6]\npreset = "small"\n[presets.small.models.default]\neffort="high"\n')
    extra = tmp_path / "extra.toml"
    extra.write_text(
        '[providers.p]\nbackend="openai"\nbase_url="http://localhost:1"\n'
        'token_command=["echo", "private-token"]\n[providers.p.extra_body]\n'
        'field="private-body"\n[models.default]\nmodel="p/example"\n[budget]\nmax_usd=9\n'
        '[git.commit]\nname="smoke"\n'
        '[mcp.servers.s]\nurl="https://example.org/mcp?key=VALUE"\n'
        '[mcp.servers.other]\nurl="https://example.org/other"\n'
    )
    eff = setup.load_session_config(
        tmp_path, (extra,), mode="run", budget_overrides=setup.BudgetOverrides(max_usd=3)
    )
    settings = execution_settings.observations(eff.config, eff)
    record = journal.ExecutionSettings(execution_id="one", settings=settings)
    saved = record.model_dump_json()
    assert "private-body" not in saved
    assert "VALUE" not in saved
    rows = {r.key: r for r in record.settings}
    assert rows["mcp.servers.s.url"].value == "***"
    assert rows["mcp.servers.other.url"].value == "https://example.org/other"
    assert rows["providers.p.extra_body.field"].value == "***"
    assert rows["providers.p.token_command"].value == '["echo", "private-token"]'
    assert rows["git.commit.name"].value == "smoke"
    assert rows["budget.max_usd"].value == 3 and rows["budget.max_usd"].source == "flag"
    assert rows["budget.max_usd"].file is None
    assert rows["models.default.effort"].source == "preset small"
    assert rows["models.default.effort"].file == str(cfg)
    assert rows["models.default.model"].file == str(extra)
    assert "web.metrics_route" not in rows


def test_resume_sends_the_current_mcp_query_without_recording_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The journal and `sessions show --json` exposed the key on every start."""
    with (
        launch_env.scripted_provider(["Done."]) as (provider, _calls),
        mcp_peer.endpoint(mcp_peer.MODERN) as peer,
    ):
        asks = test_ask_followup._prepare(tmp_path, monkeypatch, provider)
        assert peer.spec.http is not None
        config = paths.global_config_path()
        base = config.read_text() + "[mcp]\nenabled=true\n[mcp.servers.s]\n"
        config.write_text(base + f'url="{peer.spec.http.url}?key=VALUE"\n')
        assert entry.cli_main(["ask", "--session-id", "probe", "Check."]) == 0
        assert "/mcp?key=VALUE" in peer.paths
        config.write_text(base + f'url="{peer.spec.http.url}?key=NEW-VALUE"\n')
        assert entry.cli_main(["resume", "probe", "--steer", "Again."]) == 0
        assert "/mcp?key=NEW-VALUE" in peer.paths

    assert "VALUE" not in (asks / "probe" / layout.LOGS_NAME).read_text()
    capsys.readouterr()
    assert entry.cli_main(["sessions", "show", "probe", "--json"]) == 0
    shown = capsys.readouterr().out
    assert "mcp.servers.s.url" in shown and "VALUE" not in shown


def test_editor_evidence_keeps_only_position_and_transport_and_stays_local() -> None:
    """Arguments, headers and even a rejected name can contain private text."""
    servers = (
        kinds.AcpMcpServer(
            name="local",
            transport="stdio",
            command="/private",
            args=("arg",),
            env=(("KEY", "secret"),),
        ),
        kinds.AcpMcpServer(
            name="../private",
            transport="http",
            url="https://example.org/?q=value",
            headers=(("key", "secret"),),
        ),
    )
    rows = mcp_roster.observations(servers)
    assert rows == (
        journal.SettingObservation(key="mcpServers[0].transport", value="stdio", source="editor"),
        journal.SettingObservation(key="mcpServers[1].transport", value="http", source="editor"),
    )
    assert all(row.file is None for row in rows)
    assert execution_settings.export_settings([row.model_dump() for row in rows]) == []


def test_an_unset_effort_is_not_recorded_as_a_setting(tmp_path: pathlib.Path) -> None:
    """A run's first line listed `models.default.effort=auto`, the default, as a setting."""
    extra = tmp_path / "extra.toml"
    extra.write_text(
        '[providers.p]\nbackend="openai"\nbase_url="http://localhost:1"\n'
        '[models.default]\nmodel="p/example"\n'
    )
    eff = setup.load_session_config(tmp_path, (extra,), mode="run")
    keys = {r.key for r in execution_settings.observations(eff.config, eff)}
    assert "models.default.model" in keys
    assert not {key for key in keys if key.endswith(".effort")}


def test_an_explicit_flag_is_the_source_even_when_the_file_value_matches(
    tmp_path: pathlib.Path,
) -> None:
    cfg = paths.repo_config_path(tmp_path)
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        '[providers.p]\nbackend="openai"\nbase_url="http://localhost:1"\n'
        '[models.default]\nmodel="p/m"\n[models.worker]\nmodel="p/m"\n'
        '[budget]\nmax_usd=3\n[sandbox]\nrun_commands="deny"\n'
    )
    eff = setup.load_session_config(
        tmp_path,
        (),
        mode="run",
        model="p/m",
        budget_overrides=setup.BudgetOverrides(max_usd=3),
        sandbox_overrides=setup.SandboxOverrides(no_commands=True),
    )
    rows = {r.key: r for r in execution_settings.observations(eff.config, eff)}
    for key in ("budget.max_usd", "models.worker.model", "sandbox.run_commands"):
        assert rows[key].source == "flag" and rows[key].file is None


def test_each_execution_keeps_its_own_settings_in_show_receipt_and_telemetry(
    tmp_path: pathlib.Path,
) -> None:
    """A resumed execution keeps the earlier settings only as evidence."""
    config = paths.repo_config_path(tmp_path)
    config.parent.mkdir(parents=True, exist_ok=True)
    directory = tmp_path / "proof"
    directory.mkdir()
    events = event_log.EventSink(directory / "logs.jsonl")
    fold = telemetry.TelemetryFold("proof")
    starts = (
        journal.SessionStart(execution_id="one", user_task="work", mode="run"),
        journal.SessionResume(
            session_id="proof",
            execution_id="two",
            user_task="work",
            steer="",
            mode="run",
            turn=2,
            messages=1,
        ),
    )
    for cap, start in enumerate(starts, 1):
        config.write_text(f"[budget]\nmax_usd={cap}\n")
        eff = layer.load_effective(tmp_path)
        process.emit_session_start(
            events, directory, start, settings=execution_settings.observations(eff.config, eff)
        )
    scan = log.scan_session_log(events.path)
    assert [r.execution_id for r in scan.settings] == ["one", "two"]
    assert [r.settings[0].value for r in scan.settings] == [1, 2]
    view = receipt.read_receipt(directory, tmp_path)
    assert view.settings == scan.settings
    assert "budget.max_usd" in receipt.render(view)
    import json

    observed = [fold.feed(json.loads(line)) for line in events.path.read_text().splitlines()]
    assert "budget.max_usd" in str(observed)


_MORE = "more in sessions show --json"


def _config(models: dict[str, Any]) -> config_model.Config:
    """Return a config that sets these models, and the provider `p` where one of them names it."""
    raw: dict[str, Any] = {"models": models}
    if any(model["model"].startswith("p/") for model in models.values()):
        raw["providers"] = {"p": {"backend": "openai", "base_url": "http://127.0.0.1:9/v1"}}
    return config_model.Config.model_validate(raw)


def _child_rows(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, models: dict[str, Any], role: str
) -> tuple[journal.SettingObservation, ...]:
    """Return what a child on this role records at its start, read back from its launch file."""
    cfg = _config(models)
    spec = child_records.ChildSpec(1, "fan-l1", tmp_path / "child-1", settings=None)
    written = worktrees.write_child_config(
        cfg, spec, explicit_leaves=frozenset(), into=tmp_path / "launch"
    )
    launch_env.mark_child(
        monkeypatch, written.parent, config=written, settings=cfg.child_settings(role)
    )
    loaded = setup.load_session_config(spec.worktree, (written,), mode="run")
    return execution_settings.observations(loaded.config, loaded)


def _observed_child() -> tuple[journal.SettingObservation, ...]:
    """Return 36 settings of the shape a real child on `small` recorded."""
    models = {
        "default.model": "claude/claude-opus-5-6",
        "helper.effort": "low",
        "planner.effort": "low",
        "worker.effort": "low",
        "worker.model": "claude/claude-haiku-5-5",
        "worker.verify": "finish",
    }
    named = {f"models.{key}": value for key, value in models.items()}
    named |= {f"harness.setting_{n:02}": "on" for n in range(30)}
    return tuple(
        journal.SettingObservation(key=key, value=value, source="flag")
        for key, value in named.items()
    )


def test_a_childs_settings_line_starts_with_its_own_role(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It started with the parent's default and roles no child runs; its own fell under the rest.

    The driving role's settings print whole, past the 96 characters the others fit in.
    """
    assert execution_settings.summary(_observed_child(), "worker") == (
        "models.worker.effort=low, models.worker.model=claude/claude-haiku-5-5,"
        f" models.worker.verify=finish, 33 {_MORE}"
    )
    models = {"default": {"model": "p/m", "verify": "finish"}, "small": {"model": "p/tiny"}}
    rows = _child_rows(tmp_path, monkeypatch, models, "small")
    assert execution_settings.summary(rows, "worker") == (
        "models.worker.model=p/tiny, models.worker.verify=finish, models.default.model=p/m,"
        f" 8 {_MORE}"
    )


@pytest.mark.parametrize(
    ("models", "role", "line"),
    [
        (
            {"default": {"model": "chatgpt/gpt-6.3-astra"}},
            "worker",
            "models.default.model=chatgpt/gpt-6.3-astra",
        ),
        (
            {"default": {"model": "p/m"}, "worker": {"model": "p/other"}},
            "worker",
            f"models.worker.model=p/other, models.default.model=p/m, 3 {_MORE}",
        ),
        # Another role drives, or none is known: the order by name stays.
        (
            {"default": {"model": "p/m"}, "worker": {"model": "p/other"}},
            "planner",
            f"models.default.model=p/m, models.worker.model=p/other, 3 {_MORE}",
        ),
        (
            {"default": {"model": "p/m"}, "worker": {"model": "p/other"}},
            "",
            f"models.default.model=p/m, models.worker.model=p/other, 3 {_MORE}",
        ),
    ],
)
def test_a_top_level_settings_line_starts_with_the_role_that_drives_it(
    models: dict[str, Any], role: str, line: str
) -> None:
    rows = execution_settings.observations(_config(models), None)
    assert execution_settings.summary(rows, role) == line


@pytest.mark.parametrize(
    ("mode", "first"), [("run", "worker"), ("ask", "worker"), ("plan", "planner")]
)
def test_the_start_line_and_sessions_show_take_the_role_from_the_mode(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: kinds.LoopMode,
    first: str,
) -> None:
    """A session whose manifest cannot be read has no mode: its line keeps the order by name."""
    monkeypatch.chdir(tmp_path)
    models = {
        "default": {"model": "p/m"},
        "planner": {"model": "p/plans"},
        "worker": {"model": "p/works"},
    }
    rows = execution_settings.observations(_config(models), None)
    saved = layout.SessionLayout(
        paths.state_dir(tmp_path), "settings-AAAAAA", subdir=kinds.session_bucket(mode)
    )
    saved.ensure()
    stamps.write_manifest(
        saved.manifest_path, manifest.SessionManifest(session_id=saved.session_id, mode=mode)
    )
    events = event_log.EventSink(saved.logs_path)
    events.emit(journal.ExecutionSettings(execution_id="e1", settings=rows))
    lines: list[str] = []
    execution_harness.start_header(
        {"type": "session.start"},
        session_dir=saved.session_dir,
        settings=rows,
        mode=mode,
        log=lines.append,
    )
    assert lines[0].startswith(f"models.{first}.model=p/")

    def shown() -> str:
        assert sessions_show._cmd_status(saved.session_id) == 0
        out = capsys.readouterr().out.splitlines()
        return next(line for line in out if line.startswith("settings:"))

    assert shown().startswith(f"settings:   models.{first}.model=p/")
    saved.manifest_path.write_text("{", encoding="utf-8")
    assert shown().startswith("settings:   models.default.model=p/m, models.planner.model=p/plans")
