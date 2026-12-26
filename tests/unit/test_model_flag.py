# SPDX-License-Identifier: Apache-2.0
"""`--model`: the session's route over every config layer, for the role its mode runs.

The picker lists every route the config can run.
"""

from __future__ import annotations

import json
import pathlib
import subprocess

import pytest

from agent6 import kinds, paths
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.config import validation
from agent6.models import choices, validate
from agent6.ui import spawn
from tests import child_env

_GLOBAL = """\
[providers.anthropic]
backend = "anthropic"

[providers.openrouter]
backend = "openai"
base_url = "https://x/v1"

[models.default]
model = "anthropic/claude-x"

[models.worker]
model = "anthropic/claude-x"

[models.reviewer]
model = "openrouter/moonshotai/kimi-k2.6"
"""


@pytest.fixture
def repo(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> pathlib.Path:
    home = tmp_path / "xdg"
    (home / "config" / "agent6").mkdir(parents=True)
    (home / "config" / "agent6" / "config.toml").write_text(_GLOBAL, encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(home / "state"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / "cache"))
    repo = tmp_path / "repo"
    repo.mkdir()
    return repo


def test_the_flag_routes_the_modes_role(repo: pathlib.Path) -> None:
    """The flag routes the mode's role.

    Run and ask set the worker. Plan sets the planner. The flag takes precedence over the preset.
    """
    planned = session_setup.load_session_config(repo, (), mode="plan", model="openrouter/m").config
    assert planned.models.planner is not None
    assert (planned.models.planner.provider, planned.models.planner.model) == ("openrouter", "m")
    assert planned.models.worker is not None and planned.models.worker.model == "claude-x"
    asked = session_setup.load_session_config(
        repo, (), mode="ask", model="anthropic/claude-y"
    ).config
    assert asked.models.worker is not None
    assert (asked.models.worker.provider, asked.models.worker.model) == ("anthropic", "claude-y")
    no_review = session_setup.load_session_config(
        repo, (), mode="run", preset="no_review", model="anthropic/claude-z"
    ).config
    assert no_review.models.worker is not None and no_review.models.worker.model == "claude-z"


def test_route_choices_are_the_cached_listings_plus_the_configured_routes(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    cache = tmp_path / "xdg" / "cache" / "agent6" / "models"
    cache.mkdir(parents=True)
    (cache / "anthropic.json").write_text(json.dumps({"models": ["claude-a", "claude-x"]}))
    cfg = session_setup.load_session_config(repo, (), mode="ask").config
    assert choices.route_choices(cfg) == [
        "anthropic/claude-a",
        "anthropic/claude-x",
        "openrouter/moonshotai/kimi-k2.6",
    ]


def test_route_for_applies_the_default_fallback() -> None:
    cfg = config_model.Config.model_validate(
        {
            "providers": {"o": {"backend": "openai", "base_url": "https://x/v1"}},
            "models": {"default": {"model": "o/m"}},
        }
    )
    assert choices.route_for(cfg, "plan") == "o/m"
    assert choices.route_for(cfg, "run") == "o/m"
    assert choices.route_for(config_model.Config.model_validate({}), "run") == ""


def test_a_hubs_picker_follows_the_preset_and_lists_every_route(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A hub's picker follows the preset and lists every route.

    `default_route` is the mode's role under the preset (a preset that swaps the worker model moves
    the picker), `default_preset` the preset the config selects, `available_routes` every configured
    route; all degrade to nothing on a config error.
    """
    config = tmp_path / "xdg" / "config" / "agent6" / "config.toml"
    config.write_text(
        config.read_text(encoding="utf-8")
        + '\n[presets.fast.models.worker]\nmodel = "anthropic/claude-fast"\n',
        encoding="utf-8",
    )
    assert choices.default_route(repo, (), "run", "") == "anthropic/claude-x"
    assert choices.default_route(repo, (), "run", "fast") == "anthropic/claude-fast"
    assert choices.default_route(repo, (), "plan", "") == "anthropic/claude-x"
    assert choices.available_routes(repo, ()) == [
        "anthropic/claude-x",
        "openrouter/moonshotai/kimi-k2.6",
    ]
    assert choices.default_preset(repo, ()) == "none"
    config.write_text(
        '[agent6]\npreset = "fast"\n' + config.read_text(encoding="utf-8"), encoding="utf-8"
    )
    assert choices.default_preset(repo, ()) == "fast"
    config.write_text("[models.worker]\nprovider = 1\n", encoding="utf-8")
    assert choices.default_route(repo, (), "run", "") == ""
    assert choices.available_routes(repo, ()) == []
    config.write_text("preset = [\n", encoding="utf-8")
    assert choices.default_preset(repo, ()) == ""


def test_a_resume_rows_defaults_name_what_a_bare_resume_runs_under(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A resume row's defaults name what a bare resume runs under.

    The recorded model survives a config or preset change; an unreadable manifest names the
    config's route.
    """
    config = tmp_path / "xdg" / "config" / "agent6" / "config.toml"
    config.write_text(
        config.read_text(encoding="utf-8")
        + '\n[presets.fast.models.worker]\nmodel = "anthropic/claude-fast"\n',
        encoding="utf-8",
    )
    run = tmp_path / "run"
    run.mkdir()

    def manifest(**fields: object) -> None:
        body = {"session_id": "run", "mode": "run", **fields}
        (run / "manifest.json").write_text(json.dumps(body), encoding="utf-8")

    manifest(harness={"preset": "no_review"}, models={"driver": {"provider": "o", "model": "m"}})
    assert choices.resume_defaults(repo, (), run) == (
        "none (config default)",
        "o/m (as recorded)",
    )
    assert choices.resume_defaults(repo, (), run, preset="fast")[1] == "o/m (as recorded)"
    manifest(
        harness={"preset": "fast", "preset_from_flag": True},
        models={"driver": {"provider": "o", "model": "m"}, "driver_from_flag": True},
    )
    assert choices.resume_defaults(repo, (), run, preset="no_review") == (
        "fast (as recorded)",
        "o/m (as recorded)",
    )
    manifest(harness={"preset": "fast", "preset_from_flag": True})
    assert choices.resume_defaults(repo, (), run)[1] == "anthropic/claude-fast (config default)"
    (run / "manifest.json").unlink()
    assert choices.resume_defaults(repo, (), run) == (
        "none (config default)",
        "anthropic/claude-x (config default)",
    )


def test_a_refused_flag_route_names_the_flag_not_the_config(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused flag route names the flag, not the config.

    A `--model` typo refuses like a configured typo but says what the operator typed and which
    provider's listing lacks it; the config entry it never wrote is not the remedy.
    """
    from agent6.app import preflight
    from agent6.app import reporter as app_reporter
    from agent6.models import validate

    def _keys_ok(_cfg: object, extra: object = ()) -> None:
        return None

    def _refused(cfg: config_model.Config, role: kinds.BuiltinRole) -> validate.ModelValidation:
        route = cfg.models.resolve(role)
        assert route is not None
        model = route.model
        return validate.ModelValidation(
            unknown=(model,), suggestions={model: ("claude-x",)}, can_validate=True
        )

    monkeypatch.setattr(session_setup, "check_provider_keys", _keys_ok)
    monkeypatch.setattr(validate, "validate_configured_model", _refused)
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    flagged = session_setup.load_session_config(
        repo, (), mode="run", model="anthropic/claude-y"
    ).config
    assert (
        preflight.route_preflight(
            flagged, "worker", reporter=reporter, model_flag="anthropic/claude-y"
        )
        is False
    )
    assert said[-1].startswith(
        "REFUSING: --model 'anthropic/claude-y' is not in anthropic's model listing"
    )
    assert "Closest: claude-x" in said[-1] and "config" not in said[-1]
    configured = session_setup.load_session_config(repo, (), mode="run").config
    assert preflight.route_preflight(configured, "worker", reporter=reporter) is False
    assert "models.worker.model 'claude-x'" in said[-1]


def test_a_refused_flag_names_the_modes_provider_when_role_ids_collide(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A refused flag names the mode's provider when role ids collide.

    A planner flag refusal names the planner provider whose listing was checked, even when the
    worker already uses the same model id elsewhere.
    """
    from agent6.app import preflight
    from agent6.app import reporter as app_reporter
    from agent6.models import validate

    config = tmp_path / "xdg" / "config" / "agent6" / "config.toml"
    config.write_text(
        config.read_text(encoding="utf-8")
        + '\n[models.planner]\nmodel = "openrouter/planner-old"\n',
        encoding="utf-8",
    )

    def _keys_ok(_cfg: object) -> None:
        return None

    def _refused(_cfg: config_model.Config, _role: str) -> validate.ModelValidation:
        return validate.ModelValidation(unknown=("claude-x",), suggestions={}, can_validate=True)

    monkeypatch.setattr(session_setup, "check_provider_keys", _keys_ok)
    monkeypatch.setattr(validate, "validate_configured_model", _refused)
    said: list[str] = []
    cfg = session_setup.load_session_config(
        repo, (), mode="plan", model="openrouter/claude-x"
    ).config
    assert not preflight.route_preflight(
        cfg,
        "planner",
        reporter=app_reporter.Reporter(out=said.append, err=said.append),
        model_flag="openrouter/claude-x",
    )
    assert "openrouter's model listing" in said[-1]


def test_an_unknown_flag_provider_names_the_configured_providers(repo: pathlib.Path) -> None:
    with pytest.raises(
        validation.ConfigError, match=r"unknown provider 'openrouterr'.*anthropic, openrouter"
    ):
        session_setup.load_session_config(repo, (), mode="run", model="openrouterr/claude-x")


def test_a_flag_route_without_a_temperature_field_is_a_config_refusal(
    repo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A flag route that cannot take the inherited temperature raised a raw ValidationError."""
    config = tmp_path / "xdg" / "config" / "agent6" / "config.toml"
    config.write_text(
        '[providers.p]\nbackend = "openai"\nbase_url = "https://x/v1"\n'
        '[providers.plan]\nbackend = "chatgpt"\n'
        '[models.default]\nmodel = "p/m"\ntemperature = 0.2\n',
        encoding="utf-8",
    )
    with pytest.raises(validation.ConfigError) as error:
        session_setup.load_session_config(repo, (), mode="run", model="plan/gpt-x")
    message = str(error.value)
    assert message.startswith(
        "Config validation failed: (config with models.worker.model = 'plan/gpt-x')\n"
    )
    assert 'models.default.temperature = 0.2 reaches models.worker on backend "chatgpt"' in message


def test_a_fresh_run_records_its_model_flag(repo: pathlib.Path) -> None:
    """A fresh run records its model flag.

    The manifest carries the `--model` a run started with, so a resume without the flag runs on it,
    as a flag-selected preset is replayed.
    """
    from agent6.app import stamps
    from agent6.sessions import layout as sessions_layout
    from agent6.sessions import manifest as sessions_manifest

    cfg = session_setup.load_session_config(repo, (), mode="run", model="anthropic/claude-y").config
    layout = sessions_layout.SessionLayout(state_dir=repo / "state", session_id="run-1")
    layout.session_dir.mkdir(parents=True)
    stamps.write_session_manifest(
        layout,
        session_id="run-1",
        user_task="t",
        base_sha="",
        base_branch="",
        run_branch=None,
        cfg=cfg,
        driver_from_flag=True,
    )
    stamp = sessions_manifest.read_manifest(layout.session_dir)
    assert stamp.models.driver_from_flag is True
    assert stamp.models.driver is not None and stamp.models.driver.model == "claude-y"


@pytest.mark.parametrize(
    ("worker", "renames"),
    [
        ("", False),
        ('[models.worker]\neffort = "high"\n', False),
        ('[models.worker]\nmodel = "openrouter/old"\n', True),
    ],
    ids=["no-table", "no-model", "model"],
)
def test_a_missing_default_names_the_worker_table_only_when_it_holds_a_model(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, worker: str, renames: bool
) -> None:
    """The refusal said to rename a table that only `--model` created, or one without a model."""
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    monkeypatch.setenv("AGENT6_ALLOW_ROOT", "1")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    config = paths.global_config_path()
    config.parent.mkdir(parents=True)
    original = _GLOBAL.partition("[models.default]")[0] + worker
    config.write_text(original)
    result = subprocess.run(
        [spawn.agent6_exe(), "run", "--model", "openrouter/m", "task"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 2
    assert config.read_text() == original
    assert not paths.repo_config_path(repo).exists()
    expected = (
        "ERROR: No models.default.model configured. Run `agent6 model default PROVIDER/MODEL`"
        ' or add a [models.default] block with model = "PROVIDER/MODEL".'
    )
    if renames:
        expected += (
            " [models.worker] is an optional override, not the default;"
            " rename [models.worker] to [models.default] to keep it as the baseline."
        )
    assert result.stderr.strip() == expected
