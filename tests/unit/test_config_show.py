# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`agent6 config show` renders TOML an operator can copy back out."""

from __future__ import annotations

import json
import pathlib
import tomllib

import pydantic
import pytest

from agent6 import kinds, paths
from agent6.config import layer, layer_data, validation
from agent6.config import model as config_model
from agent6.models import choices as models_choices
from agent6.models import registry
from agent6.sandbox import detect
from agent6.ui.cli import entry as cli_entry
from agent6.ui.web import model
from agent6.viewmodel import config_view


@pytest.mark.parametrize("value", [None, 4, 0])
def test_mcp_search_threshold(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: int | None,
) -> None:
    """Inspection shows the threshold without starting the configured server."""
    monkeypatch.chdir(tmp_path)
    key = "mcp.tool_search_threshold"
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    setting = "" if value is None else f"tool_search_threshold = {value}\n"
    path.write_text(f'[mcp]\nenabled = true\n{setting}[mcp.servers.s]\ncommand = ["absent"]\n')
    expected, source = (10, "default") if value is None else (value, "global")
    assert cli_entry.main(["config", "show", "--json"]) == 0
    row = json.loads(capsys.readouterr().out)[key]
    assert (row["value"], row["default"], row["source"]) == (expected, 10, source)
    assert cli_entry.main(["config", "get", key]) == 0
    assert capsys.readouterr().out == f"{key} = {expected}  [{source}]\n"
    assert cli_entry.main(["config", "show"]) == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if key in line)
    assert line.split() == [key, str(expected), source]


@pytest.mark.parametrize("value", [-1, True, 1.5, "3"])
def test_mcp_search_threshold_is_an_unsigned_integer(value: object) -> None:
    """A typo cannot silently switch off search."""
    with pytest.raises(pydantic.ValidationError) as exc:
        config_model.Config.model_validate({"mcp": {"tool_search_threshold": value}})
    assert exc.value.errors()[0]["type"] in {"greater_than_equal", "int_type"}


@pytest.mark.parametrize("table", ["notify", "sandbox"])
def test_pass_env_shows_names_and_origin_but_not_values(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, table: str
) -> None:
    """Config inspection exposes names, never the credentials behind them."""
    monkeypatch.setenv("A6_PROBE", "private-value")
    key = f"{table}.pass_env"
    default = json.loads(config_view.render_show(layer.load_effective(tmp_path), as_json=True))
    assert (default[key]["value"], default[key]["source"]) == ([], "default")
    path = tmp_path / "env.toml"
    path.write_text(f'[{table}]\npass_env = ["A6_PROBE"]\n')
    output = config_view.render_show(layer.load_effective(tmp_path, (path,)), as_json=True)
    row = json.loads(output)[key]
    assert (row["value"], row["source"]) == (["A6_PROBE"], f"flag ({path})")
    assert "private-value" not in output


@pytest.mark.parametrize("isolation", ["auto", "full", "partial", "none", "container"])
@pytest.mark.parametrize(
    "name,reason",
    [("MY_KEY", "provider API key env var MY_KEY"), ("AGENT6_WEB_SECRET", "web sign-in secret")],
)
def test_sandbox_pass_env_refuses_agent6_secrets_at_load(
    isolation: str, name: str, reason: str
) -> None:
    """Even an isolation level that ignores the list cannot store forbidden names."""
    with pytest.raises(pydantic.ValidationError, match=reason) as exc:
        config_model.Config.model_validate(
            {
                "providers": {"p": {"backend": "anthropic", "api_key_env": "MY_KEY"}},
                "sandbox": {"isolation": isolation, "pass_env": [name]},
            }
        )
    assert exc.value.errors()[0]["loc"] == ("sandbox", "pass_env")


def test_descriptions_render_the_shared_choice_meanings(tmp_path: pathlib.Path) -> None:
    """CLI text and JSON expose the same value meanings as the config view."""
    effective = layer.load_effective(tmp_path)
    settings = config_view.build_config_view(effective).settings
    output = config_view.render_show(effective, descriptions=True)
    data = json.loads(config_view.render_show(effective, as_json=True))
    for setting in settings:
        assert data[setting.key]["choice_meanings"] == setting.choice_meanings
        for value in setting.choices or ():
            if meaning := setting.choice_meanings.get(value):
                assert f"      {value}: {meaning}\n" in output


@pytest.mark.parametrize(
    ("key", "default"),
    [
        ("task_stuck_notice_after_turns", 0),
        ("settled_notice_after_turns", 0),
        ("stagnation_notice_after_s", 0.0),
        ("task_finish_retries", 3),
    ],
)
def test_task_notice_settings(tmp_path: pathlib.Path, key: str, default: float) -> None:
    """Show both the built-in value and the file that sets another."""
    data = json.loads(config_view.render_show(layer.load_effective(tmp_path), as_json=True))
    row = data[f"models.worker.{key}"]
    assert (row["value"], row["source"]) == (default, "default")
    path = tmp_path / "tasks.toml"
    path.write_text(f"[models.worker]\n{key} = 7\n")
    changed = json.loads(
        config_view.render_show(layer.load_effective(tmp_path, (path,)), as_json=True)
    )
    row = changed[f"models.worker.{key}"]
    assert (row["value"], row["source"]) == (7, f"flag ({path})")
    with pytest.raises(pydantic.ValidationError, match=key):
        config_model.Config.model_validate({"models": {"worker": {key: -1}}})


def test_config_show_uses_compaction_keys(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Config show exposes compaction defaults and their origins under the editable section."""
    monkeypatch.chdir(tmp_path)
    assert cli_entry.main(["config", "show", "--json"]) == 0
    settings = json.loads(capsys.readouterr().out)
    assert settings["compaction.summary_max_tokens"]["value"] == 2048
    assert settings["compaction.summary_max_tokens"]["source"] == "default"
    checkoff = settings["models.default.task_checkoff"]
    assert (checkoff["value"], checkoff["source"]) == (True, "default")
    cold = settings["compaction.cold_start"]
    assert (cold["value"], cold["source"]) == ("drop", "default")
    assert set(cold["choices"]) == {"resend", "drop", "summarize", "truncate"}
    start = settings["compaction.clear_at_task_start"]
    assert (start["value"], start["source"]) == ("off", "default")
    assert start["choices"] == ["off", "queued", "top_level", "all"]
    for key in ("compaction.keep_operator_messages", "compaction.keep_recent_turns"):
        assert (settings[key]["value"], settings[key]["source"]) == (-1, "default")
    assert not any(key.startswith("context.") for key in settings)

    assert cli_entry.main(["config", "show"]) == 0
    assert "[compaction]" in capsys.readouterr().out

    path = tmp_path / "tasks.toml"
    path.write_text(
        '[compaction]\nclear_at_task_start = "queued"\n[models.default]\ntask_checkoff = false\n'
    )
    assert cli_entry.main(["--config", str(path), "config", "show", "--json"]) == 0
    settings = json.loads(capsys.readouterr().out)
    checkoff = settings["models.default.task_checkoff"]
    assert (checkoff["value"], checkoff["source"]) == (False, f"flag ({path})")
    start = settings["compaction.clear_at_task_start"]
    assert (start["value"], start["source"]) == ("queued", f"flag ({path})")


def test_config_show_prints_the_clamped_local_restart_cap(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The configured cap remains editable when a small worker window lowers it."""
    path = tmp_path / "small.toml"
    path.write_text('[providers.o]\nbackend = "openai"\n[models.worker]\nmodel = "o/small"\n')

    def small_window(_provider_name: str, _entry: object, _model_id: str) -> registry.ContextWindow:
        return registry.ContextWindow(32768, "listing")

    monkeypatch.setattr(registry, "known_window", small_window)
    monkeypatch.chdir(tmp_path)
    assert cli_entry.main(["--config", str(path), "config", "show"]) == 0
    row = next(
        line
        for line in capsys.readouterr().out.splitlines()
        if "compaction.keep_recent_chars" in line
    )
    assert row.split() == ["compaction.keep_recent_chars", "80000", "(32768)", "default"]


def test_provider_idle_compaction_defaults_and_origins(tmp_path: pathlib.Path) -> None:
    cfg = tmp_path / "routes.toml"
    cfg.write_text(
        '[providers.a]\nbackend = "anthropic"\n'
        '[providers.o]\nbackend = "openai"\n'
        '[providers.r]\nbackend = "responses"\nbase_url = "https://example.invalid/v1"\n'
        '[providers.g]\nbackend = "chatgpt"\n'
        '[providers.c]\nbackend = "claude_code"\n'
    )
    data = json.loads(config_view.render_show(layer.load_effective(tmp_path, (cfg,)), as_json=True))
    for name, seconds in (("a", 240), ("r", 240), ("o", -1), ("g", -1)):
        for key, expected in (("idle_compact_s", seconds), ("idle_compact_min_chars", 240000)):
            row = data[f"providers.{name}.{key}"]
            assert (row["value"], row["source"]) == (expected, "default")
    assert not any(key.startswith("providers.c.idle_compact") for key in data)
    cfg.write_text('[providers.a]\nbackend = "anthropic"\nidle_compact_s = -1\n')
    changed = json.loads(
        config_view.render_show(layer.load_effective(tmp_path, (cfg,)), as_json=True)
    )["providers.a.idle_compact_s"]
    assert changed["value"] == -1 and changed["source"] != "default"


@pytest.mark.parametrize("seconds", [0, -0.1, -2])
def test_only_minus_one_removes_the_idle_limit(seconds: float) -> None:
    with pytest.raises(pydantic.ValidationError, match="idle_compact_s"):
        config_model.Config.model_validate(
            {"providers": {"p": {"backend": "openai", "idle_compact_s": seconds}}}
        )


def test_config_presets_reads_the_explicit_config_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`config presets` honours `--config FILE` like every other config subcommand."""
    cfg = tmp_path / "custom.toml"
    cfg.write_text('[presets.myfast.sandbox]\nrun_commands = "allow"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert cli_entry.main(["--config", str(cfg), "config", "presets"]) == 0
    assert "myfast" in capsys.readouterr().out, "presets ignored the explicit config file"


def test_config_presets_names_the_key_first_and_ends_with_its_last_preset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first line said `preset`, no key, and a line on how to select closed the list."""
    cfg = tmp_path / "custom.toml"
    cfg.write_text('[presets.zz.sandbox]\nrun_commands = "allow"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert cli_entry.main(["--config", str(cfg), "config", "presets"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "agent6.preset = none  [default] (no preset selected)"
    assert lines[-1] == '  sandbox.run_commands = "allow"'

    selected = paths.global_config_path()
    selected.parent.mkdir(parents=True, exist_ok=True)
    selected.write_text('[agent6]\npreset = "review"\n', encoding="utf-8")
    assert cli_entry.main(["config", "presets"]) == 0
    assert capsys.readouterr().out.startswith("agent6.preset = review  [global]\n")


def test_a_materialized_config_can_be_used_as_an_explicit_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A materialized config holds no `preset` selector, so its file loads as a `--config`.

    A preset selects other leaves; once they are materialized the selector would apply twice.
    """
    written = tmp_path / "written.toml"
    written.write_text(layer.materialize(layer.load_effective(tmp_path).config), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    # The point: this must not raise.
    reloaded = layer.load_effective(tmp_path, (written,)).config
    assert reloaded.agent6.config_version == 1


def test_config_fill_keeps_the_presets_the_file_defines(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`config fill` keeps the `[presets.*]` tables the file defines.

    They are stripped before validation, so they are absent from the `Config` the snapshot is
    rendered from.
    """
    cfg_home = tmp_path / "cfg"
    (cfg_home / "agent6").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home))
    (cfg_home / "agent6" / "config.toml").write_text(
        '[agent6]\npreset = "myfast"\n\n[presets.myfast.sandbox]\nrun_commands = "allow"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    assert cli_entry.main(["config", "fill", "--force"]) == 0

    after = layer.load_effective(tmp_path)
    assert after.config.sandbox.run_commands == "allow", "the preset stopped applying"
    text = (cfg_home / "agent6" / "config.toml").read_text(encoding="utf-8")
    assert "[presets.myfast" in text, f"config fill deleted the operator's preset:\n{text}"
    # The selector survives and the preset's effect is not baked; the filled leaf is the default.
    assert 'preset = "myfast"' in text
    assert 'run_commands = "auto"' in text, f"the preset's effect was baked in:\n{text}"


# Each loads with the preset `team` and not without it.
_NEEDS_ITS_PRESET = {
    "judge": (
        '[providers.anthropic]\nbackend = "anthropic"\n[models.default]\nmodel = "anthropic/m"\n'
        '[harness.parallel]\njudges = ["tester"]\n'
        '[presets.team.models.tester]\nmodel = "anthropic/judge"\n'
    ),
    "route": (
        '[providers.anthropic]\nbackend = "anthropic"\n[models.default]\nmodel = "local/m"\n'
        '[presets.team.providers.local]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n'
    ),
    "rule-over-two-tables": (
        '[git]\ncontrol = "model"\n[sandbox]\nprotect_git = "on"\n'
        '[presets.team.sandbox]\nprotect_git = "auto"\n'
    ),
    "masked-value": "[budget]\nmax_usd = -5\n[presets.team.budget]\nmax_usd = 5\n",
    "partial-provider": (
        '[providers.local]\nbase_url = "http://localhost:1/v1"\n'
        '[presets.team.providers.local]\nbackend = "openai"\n'
    ),
}


@pytest.mark.parametrize("text", _NEEDS_ITS_PRESET.values(), ids=_NEEDS_ITS_PRESET)
def test_config_fill_checks_the_file_with_the_preset_it_selects(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    """A fill checked the file without its preset, so it refused a config that loads.

    It writes no value of the preset, which would stay in force once the preset is deselected.
    """
    monkeypatch.chdir(tmp_path)
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[agent6]\npreset = "team"\n' + text, encoding="utf-8")
    typed, before = tomllib.loads(path.read_text()), layer.load_effective(tmp_path).config

    assert cli_entry.main(["config", "fill", "--force"]) == 0

    filled = tomllib.loads(path.read_text(encoding="utf-8"))
    presets = typed.pop("presets")
    assert filled.pop("presets") == presets
    own, written = layer_data.flatten_leaves(typed), layer_data.flatten_leaves(filled)
    defaults = layer_data.flatten_leaves(config_model.Config().model_dump())
    assert {leaf: written[leaf] for leaf in own} == own
    for leaf in layer_data.flatten_leaves(presets["team"]):
        assert written.get(leaf) == own.get(leaf, defaults.get(leaf))
    assert written["budget.max_plan_points"] == defaults["budget.max_plan_points"]
    assert layer.load_effective(tmp_path).config == before


def test_config_fill_knows_a_preset_the_repo_config_defines(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The global file can select a repo's preset; the fill takes nothing else from that repo."""
    monkeypatch.chdir(tmp_path)
    path, repo = paths.global_config_path(), paths.repo_config_path(tmp_path)
    for file in (path, repo):
        file.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[agent6]\npreset = "team"\n[harness.parallel]\njudges = ["tester"]\n')
    repo.write_text('[presets.team.models.tester]\nmodel = "p/m"\n[budget]\nmax_usd = 3\n')

    assert cli_entry.main(["config", "fill", "--force"]) == 0

    filled = tomllib.loads(path.read_text(encoding="utf-8"))
    assert filled["harness"]["parallel"]["judges"] == ["tester"]
    assert filled["budget"]["max_usd"] == config_model.Config().budget.max_usd
    assert "presets" not in filled and filled["models"] == {}


@pytest.mark.parametrize(
    ("text", "why"),
    [
        (
            '[harness.parallel]\njudges = ["absent"]\n[presets.team.budget]\nmax_usd = 5\n',
            '"absent": no such role',
        ),
        (
            "[presets.team.budget]\nmax_usd = -5\n",
            "budget.max_usd: .*\n    set by the preset layer",
        ),
        ("", "unknown preset 'team'"),
    ],
    ids=["judge-in-neither", "preset-value", "no-such-preset"],
)
def test_config_fill_refuses_a_file_that_does_not_load_with_its_preset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, text: str, why: str
) -> None:
    """The refusal leaves the file as it was."""
    monkeypatch.chdir(tmp_path)
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[agent6]\npreset = "team"\n' + text, encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(validation.ConfigError, match=why):
        cli_entry.main(["config", "fill", "--force"])
    assert path.read_bytes() == before


@pytest.mark.parametrize("verb", ["get", "show"])
def test_mapping_setting_prints_its_contents(
    verb: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Inspecting a mapping leaf shows its entries rather than an opaque placeholder."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    assert cli_entry.main(["config", "set", "skills.state", '{debugging = "disabled"}']) == 0
    capsys.readouterr()

    assert cli_entry.main(["config", verb, "skills.state"]) == 0
    output = capsys.readouterr().out
    assert "skills.state.debugging" in output
    assert "disabled" in output
    assert "global" in output
    assert "{...}" not in output


def test_descriptions_mode_prints_the_meaning_under_each_row() -> None:
    """`--descriptions` adds each leaf's meaning; the default stays values-only."""
    eff = layer_data.EffectiveConfig(config=config_model.Config(), sources={}, layers=())
    assert "Cap on one execution's metered spend" not in config_view.render_show(eff)
    assert "Cap on one execution's metered spend" in config_view.render_show(eff, descriptions=True)


def test_key_detail_always_carries_the_meaning() -> None:
    """`config show <key>` carries the meaning with no flag."""
    eff = layer_data.EffectiveConfig(config=config_model.Config(), sources={}, layers=())
    detail = config_view.render_key_detail(eff, ["budget.max_usd"])
    assert "meaning: Cap on one execution's metered spend" in detail


def test_key_detail_takes_several_keys_in_the_order_asked() -> None:
    """`config show a b` prints a's leaves then b's.

    A key matching nothing raises KeyError naming it.

    A section prefix expands to its leaves; a leaf named twice prints once.
    """
    eff = layer_data.EffectiveConfig(config=config_model.Config(), sources={}, layers=())
    detail = config_view.render_key_detail(eff, ["sandbox.network", "budget", "sandbox.network"])
    heads = [line.strip() for line in detail.splitlines() if not line.startswith("    ")]
    assert heads[0] == "sandbox.network"
    assert "budget.max_usd" in heads
    assert heads.index("budget.max_usd") > 0
    assert heads.count("sandbox.network") == 1
    with pytest.raises(KeyError, match="nope"):
        config_view.render_key_detail(eff, ["budget.max_usd", "nope"])
    as_json = json.loads(config_view.render_key_detail(eff, ["sandbox.network"], as_json=True))
    assert list(as_json) == ["sandbox.network"]


def _adaptive(eff: layer_data.EffectiveConfig) -> dict[str, config_view.Resolved]:
    """Return the model settings a run works out, as `config show` takes them."""
    return {
        leaf: config_view.Resolved(value)
        for leaf, value in registry.resolved_adaptive_values(eff.config).items()
    }


def _effort_config(tmp_path: pathlib.Path, body: str) -> layer_data.EffectiveConfig:
    cfg = tmp_path / "config.toml"
    cfg.write_text(body, encoding="utf-8")
    return layer.load_effective(tmp_path, (cfg,))


def test_a_role_returns_to_auto_beside_a_default_effort(tmp_path: pathlib.Path) -> None:
    """A role could not leave `models.default.effort = "high"`: `"auto"` was refused."""
    eff = _effort_config(
        tmp_path,
        '[providers.openrouter]\nbackend = "openai"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        '[models.default]\nmodel = "openrouter/deepseek/deepseek-r1"\neffort = "high"\n'
        '[models.helper]\neffort = "auto"\n',
    )
    helper = eff.config.models.resolve("helper")
    assert helper is not None and helper.effort == "auto" and helper.level is None
    assert registry.model_effort(eff.config, helper) == "low"
    view = config_view.build_config_view(eff, resolved=_adaptive(eff))
    row = {s.key: s for s in view.settings}["models.helper.effort"]
    assert config_view.display_value(row) == '"auto"  (low)'


def test_a_role_value_names_the_extra_body_key_that_replaces_it(tmp_path: pathlib.Path) -> None:
    """A role's row read 0.2 while every call through its provider sent `extra_body`'s 0.7."""
    eff = _effort_config(
        tmp_path,
        '[providers.openrouter]\nbackend = "openai"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        "[providers.openrouter.extra_body]\ntemperature = 0.7\n"
        '[providers.openrouter.extra_body.reasoning]\neffort = "high"\nexclude = true\n'
        '[models.default]\nmodel = "openrouter/deepseek/deepseek-r1"\ntemperature = 0.2\n',
    )
    view = config_view.build_config_view(eff, resolved=_adaptive(eff))
    rows = {s.key: s for s in view.settings}
    temperature = "providers.openrouter.extra_body.temperature"
    assert rows["models.helper.temperature"].replaced_by == temperature
    assert config_view.display_value(rows["models.helper.temperature"]) == "0.2  (replaced: 0.7)"
    assert config_view.used_value(rows["models.helper.temperature"]) == f"0.7 from {temperature}"
    assert config_view.display_value(rows[temperature]) == "0.7"
    effort = "providers.openrouter.extra_body.reasoning.effort"
    assert config_view.display_value(rows["models.default.effort"]) == '"auto"  (replaced: high)'
    assert config_view.used_value(rows["models.default.effort"]) == f"high from {effort}"
    # The table holding the effort keeps its other keys masked.
    assert config_view.display_value(rows["providers.openrouter.extra_body.reasoning"]) == '"***"'


def test_an_extra_body_value_of_another_type_never_prints(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only a replacing number or effort word prints; any other `extra_body` value stays masked."""
    path = tmp_path / "config.toml"
    path.write_text(
        '[providers.a]\nbackend = "anthropic"\n'
        '[providers.a.extra_body]\ntemperature = "x7f3a-temperature"\n'
        'api_key = "x7f3a-key"\n'
        '[providers.a.extra_body.thinking]\ntype = "x7f3a-thinking"\n'
        '[models.default]\nmodel = "a/claude-test"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    assert cli_entry.main(["--config", str(path), "config", "show"]) == 0
    text = capsys.readouterr().out
    assert cli_entry.main(["--config", str(path), "config", "show", "--json"]) == 0
    settings = json.loads(capsys.readouterr().out)
    assert "x7f3a" not in text and "x7f3a" not in json.dumps(settings)
    row = settings["models.default.temperature"]
    assert row["replaced_by"] == "providers.a.extra_body.temperature"
    assert row["effective"] == "***"
    assert row["uses"] == "*** from providers.a.extra_body.temperature"
    assert settings["models.default.effort"]["uses"] == (
        "*** from providers.a.extra_body.thinking.type"
    )


def test_an_unset_effort_shows_what_the_openai_wire_actually_sends(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unset effort shows the `low` the OpenAI wire sends to a reasoning model, not `(unset)`."""
    eff = _effort_config(
        tmp_path,
        '[providers.openrouter]\nbackend = "openai"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        '[models.worker]\nmodel = "openrouter/moonshotai/kimi-k2.6"\n',
    )

    resolved = _adaptive(eff)

    assert resolved["models.worker.effort"].value == "low"
    assert "low" in config_view.render_show(eff, resolved=resolved)


def test_a_model_that_takes_no_reasoning_knob_keeps_the_unset_row(tmp_path: pathlib.Path) -> None:
    """Only a resolution the wire really applies replaces `(unset)`."""
    eff = _effort_config(
        tmp_path,
        '[providers.openrouter]\nbackend = "openai"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        '[models.worker]\nmodel = "openrouter/qwen/qwen3-coder"\n',
    )

    assert "models.worker.effort" not in registry.resolved_adaptive_values(eff.config)


def test_anthropic_auto_effort_leaves_the_model_default(tmp_path: pathlib.Path) -> None:
    """The Anthropic request leaves thinking unset, so the row has no resolved effort."""
    eff = _effort_config(
        tmp_path,
        '[providers.a]\nbackend = "anthropic"\n'
        '[models.worker]\nmodel = "a/claude-opus-5"\neffort = "auto"\n',
    )

    worker = eff.config.models.resolve("worker")
    assert worker is not None
    assert registry.model_effort(eff.config, worker) is None
    assert "models.worker.effort" not in registry.resolved_adaptive_values(eff.config)


def test_a_configured_effort_is_not_marked_resolved(tmp_path: pathlib.Path) -> None:
    """The row shows the operator's own value, with its layer, not a default."""
    eff = _effort_config(
        tmp_path,
        '[providers.openrouter]\nbackend = "openai"\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        '[models.worker]\nmodel = "openrouter/moonshotai/kimi-k2.6"\n'
        'effort = "high"\n',
    )

    assert "models.worker.effort" not in registry.resolved_adaptive_values(eff.config)


def test_an_empty_string_default_renders_a_visible_token(tmp_path: pathlib.Path) -> None:
    """An empty string default renders a visible token, not a blank cell."""
    eff = _effort_config(tmp_path, "")
    rows = config_view.render_show(eff, resolved=_adaptive(eff)).splitlines()
    prompt = next(
        line for line in rows if line.split()[:1] == ["harness.prompt.system_prompt_file"]
    )
    assert '""' in prompt, prompt
    preset = next(line for line in rows if line.split()[:1] == ["agent6.preset"])
    assert preset.split()[1:] == ['"none"', "default"]


def test_the_auto_sandbox_leaves_show_what_this_host_resolves_them_to(
    tmp_path: pathlib.Path,
) -> None:
    """`sandbox.home` and `sandbox.protect_git` printed a bare `"auto"` while a run used a value."""
    from agent6.app import confine as app_confine

    eff = _effort_config(tmp_path, "")
    view = config_view.build_config_view(
        eff, resolved=app_confine.resolved_config_values(eff.config, tmp_path)
    )
    rows = {s.key: s for s in view.settings}
    assert rows["sandbox.isolation"].effective_value in ("full", "partial", "none")
    assert rows["sandbox.network"].effective_value in ("session", "host")
    assert rows["sandbox.home"].effective_value in ("tmp", "cache", "host")
    assert rows["sandbox.protect_git"].effective_value in ("on", "off")
    for key in ("sandbox.isolation", "sandbox.network", "sandbox.home", "sandbox.protect_git"):
        assert config_view.display_value(rows[key]) == f'"auto"  ({rows[key].effective_value})'
    shown = config_view.render_show(
        eff, resolved=app_confine.resolved_config_values(eff.config, tmp_path)
    )
    assert config_view.display_value(rows["sandbox.home"]) in shown

    explicit = _effort_config(tmp_path, '[sandbox]\nisolation = "none"\n')
    view = config_view.build_config_view(
        explicit, resolved=app_confine.resolved_config_values(explicit.config, tmp_path)
    )
    row = {s.key: s for s in view.settings}["sandbox.isolation"]
    assert row.effective_value == row.value == "none"
    assert config_view.display_value(row) == '"none"'


def test_the_resolved_values_leave_the_sandbox_leaves_auto_without_a_jail_binary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Without a jail binary the config view keeps the sandbox leaves at `auto`.

    The probe raises JailBinaryError; a run here refuses, naming the binary.
    """
    from typing import NoReturn

    from agent6.app import confine
    from agent6.sandbox import jail_launcher

    def no_binary() -> NoReturn:
        raise jail_launcher.JailBinaryError("agent6-jail binary not found")

    monkeypatch.setattr(detect, "probed_environment", no_binary)
    cfg = config_model.Config()
    assert (cfg.sandbox.isolation, cfg.sandbox.network) == ("auto", "auto")
    resolved = confine.resolved_config_values(cfg, tmp_path)
    assert "sandbox.isolation" not in resolved and "sandbox.network" not in resolved
    base = str(paths.worktree_base("auto"))
    values = {leaf: worked.value for leaf, worked in resolved.items()}
    assert values == {**registry.resolved_adaptive_values(cfg), "git.worktree.base_dir": base}


def test_config_show_reports_each_mcp_tool_selection_without_starting_a_server(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A later layer replaces the set, and an omitted key differs from an empty list."""
    monkeypatch.chdir(tmp_path)
    base = tmp_path / "base.toml"
    base.write_text(
        '[mcp]\nenabled = true\n[mcp.servers.local]\ncommand = ["touch", "started"]\n'
        '[mcp.servers.remote]\nurl = "https://example.org/mcp"\ntools = ["old"]\n'
        '[mcp.servers.empty]\ncommand = ["touch", "started"]\ntools = []\n'
    )
    overlay = tmp_path / "overlay.toml"
    overlay.write_text('[mcp.servers.remote]\ntools = ["read.file", "all", "read.file"]\n')
    show = ["--config", str(base), "--config", str(overlay), "config", "show"]
    local = "mcp.servers.local.tools"
    remote = "mcp.servers.remote.tools"
    empty = "mcp.servers.empty.tools"

    assert cli_entry.main(show) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any(local in line and '"all"' in line and "default" in line for line in lines)
    assert any(
        remote in line and '["all", "read.file"]' in line and str(overlay) in line for line in lines
    )
    assert cli_entry.main([*show, local, remote]) == 0
    detail = capsys.readouterr().out
    assert f'{local}\n    value:   "all"\n    source:  default' in detail
    assert f'{remote}\n    value:   ["all", "read.file"]\n    default: "all"' in detail
    assert f"source:  flag ({overlay})" in detail

    for keys in ((), (local, remote, empty)):
        assert cli_entry.main([*show, *keys, "--json"]) == 0
        rows = json.loads(capsys.readouterr().out)
        assert [
            (rows[k]["value"], rows[k]["default"], rows[k]["source"])
            for k in (local, remote, empty)
        ] == [
            ("all", "all", "default"),
            (["all", "read.file"], "all", f"flag ({overlay})"),
            ([], "all", f"flag ({base})"),
        ]
    assert not (tmp_path / "started").exists()


@pytest.mark.parametrize("tools", ["read", 1, [1], [False], [""], ["  "], ["*"], ["r?"], ["[ab]"]])
def test_mcp_tools_refuses_invalid_selections_at_load(tools: object) -> None:
    """Only the literal string `all` or a list of exact, nonblank names selects tools."""
    with pytest.raises(pydantic.ValidationError) as caught:
        config_model.Config.model_validate(
            {"mcp": {"servers": {"s": {"command": ["server"], "tools": tools}}}}
        )
    (error,) = caught.value.errors()
    assert error["loc"] == ("mcp", "servers", "s", "tools")
    assert "server tool names" in error["msg"]


@pytest.mark.parametrize(
    "args", [["get", "mcp.servers.s.url"], ["show", "mcp"], ["show", "--json"]]
)
def test_mcp_query_values_stay_out_of_config_output(
    args: list[str], tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "mcp.toml"
    cfg.write_text(
        '[mcp.servers.s]\nurl = "https://example.org/mcp?q=private%2Dquery"\n'
        '[mcp.servers.other]\nurl = "https://example.org/other"\n',
        encoding="utf-8",
    )
    assert cli_entry.main(["--config", str(cfg), "config", *args]) == 0
    shown = capsys.readouterr().out
    assert "mcp.servers.s.url" in shown and "private%2Dquery" not in shown
    if args[0] == "show":
        assert "https://example.org/other" in shown


@pytest.mark.parametrize("entry", [False, True])
@pytest.mark.parametrize("verb", ["get", "show"])
@pytest.mark.parametrize("field", ["extra_body", "extra_headers", "extra_query"])
def test_mapping_credentials_are_masked(
    entry: bool,
    verb: str,
    field: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Unmarked mapping fields reveal keys but never credential values."""
    cfg = tmp_path / "credentials.toml"
    cfg.write_text(
        f'[providers.demo]\nbackend = "openai"\n{field} = {{ token = "secret-value" }}\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    key = f"providers.demo.{field}" + (".token" if entry else "")
    args = ["--config", str(cfg), "config", verb, key]
    assert cli_entry.main(args) == 0
    output = capsys.readouterr().out
    assert f"providers.demo.{field}.token" in output
    assert "***" in output
    assert "secret-value" not in output
    if verb == "show":
        assert cli_entry.main([*args, "--json"]) == 0
        assert "secret-value" not in capsys.readouterr().out


def test_mapping_entries_show_each_origin(tmp_path: pathlib.Path) -> None:
    """Text and JSON attribute each skill state to the layer that set it."""
    global_config = paths.global_config_path()
    global_config.parent.mkdir(parents=True, exist_ok=True)
    global_config.write_text('[skills.state]\nbeta = "always"\n', encoding="utf-8")
    repo_config = paths.repo_config_path(tmp_path)
    repo_config.parent.mkdir(parents=True, exist_ok=True)
    repo_config.write_text('[skills.state]\nalpha = "enabled"\n', encoding="utf-8")
    eff = layer.load_effective(tmp_path)

    rows = [line.split() for line in config_view.render_show(eff).splitlines()]
    assert ["skills.state.alpha", '"enabled"', "repo"] in rows
    assert ["skills.state.beta", '"always"', "global"] in rows
    payload = json.loads(config_view.render_show(eff, as_json=True))
    assert "skills.state" not in payload
    for name, source in (("alpha", "repo"), ("beta", "global")):
        setting = payload[f"skills.state.{name}"]
        assert setting["source"] == source
        assert setting["type"] == "choice"
        assert setting["choices"] == ["enabled", "disabled", "always"]
        assert setting["description"]


def test_empty_mapping_keeps_its_field_row(tmp_path: pathlib.Path) -> None:
    """An empty mapping still appears in text and JSON with its default origin."""
    eff = layer.load_effective(tmp_path)
    rows = [line.split() for line in config_view.render_show(eff).splitlines()]
    assert ["skills.state", "{}", "default"] in rows
    payload = json.loads(config_view.render_show(eff, as_json=True))
    assert payload["skills.state"]["value"] == {}
    assert payload["skills.state"]["source"] == "default"


def test_long_mapping_entry_keeps_table_width() -> None:
    """The unfiltered table truncates long mapping keys instead of widening the key column."""
    cfg = config_model.Config.model_validate({"skills": {"state": {"x" * 200: "disabled"}}})
    eff = layer_data.EffectiveConfig(config=cfg, sources={}, layers=())
    row = next(line for line in config_view.render_show(eff).splitlines() if "skills.state" in line)
    assert "…" in row
    assert "x" * 200 not in row
    assert "disabled" in row
    assert row.endswith("default")
    assert len(row) < 120


@pytest.mark.parametrize("display_safe", [False, True])
def test_json_and_text_mask_tables_inside_lists(display_safe: bool) -> None:
    """Text and JSON use the same masking policy for nested lists of tables."""
    value = [[{"token": "secret-value"}]]
    setting = config_view.ConfigSetting(
        key="example",
        section="example",
        value=value,
        effective_value=value,
        default=value,
        source="default",
        modified=False,
        py_type="list",
        choices=None,
        description="",
        display_safe=display_safe,
    )
    expected = value if display_safe else [[{"token": "***"}]]
    assert tomllib.loads("value = " + config_view.display_value(setting))["value"] == expected
    payload = config_view._leaf_json(setting)
    for key in ("value", "effective", "default"):
        assert payload[key] == expected


def test_mapping_display_handles_non_json_values() -> None:
    """A display-safe mapping stringifies values JSON cannot encode."""
    assert config_view.format_value({"path": pathlib.Path("example")}, display_safe=True) == (
        '{ path = "example" }'
    )


def test_repeated_config_show_names_each_winning_file(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each displayed value names the command-line file that last set it."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)
    first = tmp_path / "first.toml"
    second = tmp_path / "second.toml"
    first.write_text("[review]\ninterval_turns = 7\n[budget]\nmax_usd = 2\n", encoding="utf-8")
    second.write_text("[budget]\nmax_usd = 3\n", encoding="utf-8")
    assert cli_entry.main(["--config", str(first), "--config", str(second), "config", "show"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any("review.interval_turns" in line and str(first) in line for line in lines)
    assert any("budget.max_usd" in line and str(second) in line for line in lines)


@pytest.mark.parametrize(
    "value", ['a "quote"\n', "", 42, 1.5, True, [], ["env", "uv"], {"a.b": ["x"]}]
)
def test_config_values_are_toml(value: object) -> None:
    assert (
        tomllib.loads("value = " + config_view.format_value(value, display_safe=True))["value"]
        == value
    )


@pytest.mark.parametrize(
    "literal",
    ["2026-01-01", "07:32:00", "2026-01-01T07:32:00", "2026-01-01T07:32:00.5-07:00"],
)
def test_a_toml_date_or_time_prints_as_its_literal(literal: str) -> None:
    """`config fix`, `config get` and `config presets` stopped on a date: the writer refuses one."""
    value = tomllib.loads(f"value = {literal}")["value"]
    for shown in (value, [value], {"at": value}):
        printed = config_view.format_value(shown, display_safe=True)
        assert tomllib.loads(f"value = {printed}")["value"] == shown
    assert config_view.format_value(value) == value.isoformat()


@pytest.mark.parametrize(
    ("key", "literal"),
    [
        (
            "harness.prompt.system_prompt_file",
            '"a long file name with spaces and more than forty characters.md"',
        ),
        ("harness.max_turns", "42"),
        ("budget.max_usd", "1.5"),
        ("git.branch_per_run", "true"),
        (
            "git.worktree.setup_command",
            '["env", "AGENT6_SKIP_JAIL_BUILD=1", "uv", "sync", "--group", "dev"]',
        ),
        ("review.reviewers", '[{ focus = "security", effort = "off" }]'),
    ],
)
def test_config_surfaces_share_toml(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: str,
    literal: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    if key == "harness.prompt.system_prompt_file":
        (tmp_path / tomllib.loads("v = " + literal)["v"]).write_text("System prompt")
    config = tmp_path / "config.toml"
    config.write_text(f"{key} = {literal}\n")
    args = ["--config", str(config), "config"]
    assert cli_entry.main([*args, "get", key]) == 0
    shown = capsys.readouterr().out.split(" = ", 1)[1].rsplit("  [", 1)[0]
    assert tomllib.loads("v = " + shown)["v"] == tomllib.loads("v = " + literal)["v"]
    assert cli_entry.main([*args, "show"]) == 0
    assert shown in capsys.readouterr().out
    assert model.config_payload(tmp_path, (config,))[key]["display"] == shown
    assert cli_entry.main(["config", "set", key, shown, "--repo"]) == 0
    assert shown in capsys.readouterr().out


@pytest.mark.parametrize("role", kinds.BUILTIN_ROLES)
def test_every_role_opens_the_model_picker_from_its_model_key(role: str) -> None:
    """`models.default` and `models.helper` lacked the picker: two UIs named three roles by hand."""
    assert models_choices.model_picker_role(f"models.{role}") is None
    assert models_choices.model_picker_role(f"models.{role}.model") == role
    assert models_choices.model_picker_role(f"models.{role}.effort") is None
    # A role the key would add opens it too; a name no role can have does not.
    assert models_choices.model_picker_role("models.other.model") == "other"
    assert models_choices.model_picker_role("models.all.model") is None
    assert models_choices.model_picker_role("models") is None


def test_the_view_marks_the_model_picker_for_every_role(tmp_path: pathlib.Path) -> None:
    """The read model carries the role, so the TUI and the web open the picker from one rule."""
    eff = _effort_config(
        tmp_path,
        '[providers.openrouter]\nbackend = "openai"\nbase_url = "https://openrouter.ai/api/v1"\n'
        '[models.worker]\nmodel = "openrouter/moonshotai/kimi-k2.6"\n',
    )
    view = config_view.build_config_view(eff)
    by_key = {s.key: s for s in view.settings}
    assert by_key["models.default.model"].model_role == "default"
    assert by_key["models.worker.model"].model_role == "worker"
    assert by_key["models.worker.effort"].model_role == ""
    assert by_key["sandbox.isolation"].model_role == ""
    assert (
        json.loads(config_view.render_show(eff, as_json=True))["models.helper.model"]["model_role"]
        == "helper"
    )


def test_config_fill_writes_tables_by_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The filled file groups subtables under their top-level table in name order."""
    monkeypatch.chdir(tmp_path)
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[providers.demo]\nbackend = "openai"\n[models.worker]\nmodel = "demo/m"\n')
    assert cli_entry.main(["config", "fill", "--force"]) == 0
    filled = tomllib.loads(path.read_text(encoding="utf-8"))
    assert list(filled) == sorted(config_model.Config.model_fields)


def test_the_view_orders_sections_and_leaves_by_name(tmp_path: pathlib.Path) -> None:
    """The TUI and `config show` list tables by name regardless of model field order."""
    eff = _effort_config(
        tmp_path,
        '[providers.openrouter]\nbackend = "openai"\nbase_url = "https://openrouter.ai/api/v1"\n'
        '[models.worker]\nmodel = "openrouter/moonshotai/kimi-k2.6"\n',
    )
    view = config_view.build_config_view(eff)
    assert list(view.sections) == sorted(config_model.Config.model_fields)
    models = [s.key for s in view.settings if s.section == "models"]
    assert models == sorted(models) and models[0] == "models.default.decompose"
    payload = json.loads(config_view.render_show(eff, as_json=True))
    assert list(payload) == [s.key for s in view.settings]


def test_web_config_payload_orders_keys_by_table_name(tmp_path: pathlib.Path) -> None:
    """The web client starts a section whenever the table changes in payload order."""
    path = tmp_path / "config.toml"
    path.write_text('[providers.demo]\nbackend = "openai"\n[models.worker]\nmodel = "demo/m"\n')
    payload = model.config_payload(tmp_path, (path,))
    tables = [key.partition(".")[0] for key in payload]
    assert set(tables) == set(config_model.Config.model_fields)
    assert tables == sorted(tables)


def test_a_description_renders_one_point_per_line_everywhere(tmp_path: pathlib.Path) -> None:
    """A field's semicolon chain read as a wall of text in the TUI, the web and `--descriptions`."""
    chain = "**first** point; second `a; b` point; third"
    assert config_view.description_points(chain) == (
        "first point",
        "second `a",
        "b` point",
        "third",
    )
    assert config_view.plain_description("one; two") == "one\ntwo"
    eff = _effort_config(tmp_path, "")
    leaf = next(
        s
        for s in config_view.build_config_view(eff).settings
        if s.key == "sandbox.extra_read_paths"
    )
    points = json.loads(config_view.render_show(eff, as_json=True))["sandbox.extra_read_paths"][
        "description_points"
    ]
    assert points == list(config_view.description_points(leaf.description))
    assert points[1:] == [
        "grant only what the build needs",
        "each must be an absolute path with no `..` segment, or config load refuses",
    ]
    shown = config_view.render_show(eff, descriptions=True)
    assert "      " + points[1] in shown


def test_server_compaction_uses_the_entries_own_url_and_origin(tmp_path: pathlib.Path) -> None:
    """An explicit URL opts out even when it names the direct Anthropic host."""
    routes = tmp_path / "routes.toml"
    routes.write_text(
        '[providers.direct]\nbackend = "anthropic"\n'
        '[providers.proxy]\nbackend = "anthropic"\nbase_url = "https://api.anthropic.com/v1"\n'
        '[providers.vertex]\nbackend = "anthropic"\ndeployment = "vertex"\n'
        'base_url = "https://example.invalid"\n'
        '[providers.opt]\nbackend = "anthropic"\nserver_compaction = false\n'
        '[providers.o]\nbackend = "openai"\n'
    )
    rows = json.loads(
        config_view.render_show(layer.load_effective(tmp_path, (routes,)), as_json=True)
    )
    for name, value in (("direct", True), ("proxy", False), ("vertex", False), ("opt", False)):
        row = rows[f"providers.{name}.server_compaction"]
        assert row["value"] is value
        assert (row["source"] == "default") is (name != "opt")
    assert "providers.o.server_compaction" not in rows


def test_an_inherited_role_field_names_the_key_that_holds_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An inherited `models.helper.effort` read `global`, so Unset on it looked like a no-op."""
    gpath = paths.global_config_path()
    gpath.parent.mkdir(parents=True, exist_ok=True)
    gpath.write_text('[models.default]\nmodel = "o/m"\neffort = "high"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    view = config_view.build_config_view(layer.load_effective(tmp_path))
    helper = next(s for s in view.settings if s.key == "models.helper.effort")
    own = next(s for s in view.settings if s.key == "models.default.effort")
    assert (helper.source, helper.source_key) == ("global", "models.default.effort")
    assert helper.source_label == "models.default.effort (global)"
    assert (own.source_key, own.source_label) == ("models.default.effort", "global")

    assert cli_entry.main(["config", "show"]) == 0
    row = next(ln for ln in capsys.readouterr().out.splitlines() if "models.helper.effort" in ln)
    assert row.split() == ["models.helper.effort", '"high"', "models.default.effort", "(global)"]
    assert cli_entry.main(["config", "get", "models.helper.effort"]) == 0
    assert capsys.readouterr().out == (
        'models.helper.effort = "high"  [models.default.effort (global)]\n'
    )
    assert cli_entry.main(["config", "unset", "models.helper.effort"]) == 0
    assert capsys.readouterr().out == (
        f"models.helper.effort is not set in {gpath};"
        " its value comes from models.default.effort (global).\n"
    )


def test_an_entry_prints_its_own_default(tmp_path: pathlib.Path) -> None:
    """A Vertex entry's `server_compaction = true` printed `default: true`; its own is false."""
    cfg = tmp_path / "vertex.toml"
    cfg.write_text(
        '[providers.v]\nbackend = "anthropic"\ndeployment = "vertex"\n'
        'base_url = "https://vertex.example/v1"\nserver_compaction = true\n',
        encoding="utf-8",
    )
    eff = layer.load_effective(tmp_path, (cfg,))
    detail = config_view.render_key_detail(eff, ["providers.v.server_compaction"])
    assert "    value:   true\n    default: false\n" in detail
    data = json.loads(config_view.render_show(eff, as_json=True))
    assert data["providers.v.server_compaction"]["default"] is False


def test_an_entry_prints_its_own_default_for_a_key_it_leaves_out(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Vertex entry without `server_compaction` printed `default: true`; its own is false."""
    gpath = paths.global_config_path()
    gpath.parent.mkdir(parents=True, exist_ok=True)
    gpath.write_text(
        '[providers.v]\nbackend = "anthropic"\ndeployment = "vertex"\n'
        'base_url = "https://vertex.example/v1"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    key = "providers.v.server_compaction"

    assert cli_entry.main(["config", "show", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[key]["default"] is False
    assert model.config_payload(tmp_path)[key]["default_display"] == "false"
    view = config_view.build_config_view(layer.load_effective(tmp_path))
    assert next(s for s in view.settings if s.key == key).default is False


def test_small_preset_example(tmp_path: pathlib.Path) -> None:
    """The documented preset supplies both the smaller model and the finish gate."""
    page = (pathlib.Path(__file__).resolve().parents[2] / "docs/config.md").read_text()
    examples = [block.split("```", 1)[0] for block in page.split("```toml\n")[1:]]
    (example,) = [block for block in examples if "[presets.small.models.default]" in block]
    path = tmp_path / "small.toml"
    path.write_text(example)
    effective = layer.load_effective(tmp_path, (path,), preset="small")
    data = json.loads(config_view.render_show(effective, as_json=True))
    for key, value in (
        ("models.default.model", "openrouter/mistralai/mistral-small-3.2-24b-instruct"),
        ("models.default.verify", "finish"),
    ):
        assert data[key]["value"] == value
        assert data[key]["source"] == "preset"
