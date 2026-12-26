# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""`[models.<name>]`: a role the operator adds beside the five built-in ones."""

from __future__ import annotations

import pathlib
import tomllib
from typing import Any

import pytest

from agent6 import child_records, kinds, paths
from agent6.app import worktrees
from agent6.app.session import setup as session_setup
from agent6.config import child_snapshot, layer, layer_data, model, validation, write
from agent6.machine import schema, semantics
from agent6.ui.cli import entry
from agent6.viewmodel import config_view, execution_settings
from tests import launch_env
from tests.unit import test_machine_model

_PROVIDERS = (
    '[providers.p]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n'
    '[providers.g]\nbackend = "chatgpt"\n'
)
_BASE = (
    _PROVIDERS
    + '[models.default]\nmodel = "p/base"\neffort = "high"\ntemperature = 0.7\n'
    + '[models.worker]\nmodel = "p/work"\neffort = "low"\ntemperature = 0.1\n'
)
_NAME_REFUSALS = {
    "": "role name is required",
    "sm all": (
        "role name 'sm all' is not a valid TOML bare key"
        " (use only ASCII letters, digits, '-', '_')."
    ),
    "größe": (
        "role name 'größe' is not a valid TOML bare key (use only ASCII letters, digits, '-', '_')."
    ),
    "2": "role name '2' is all digits, which a parallel spec reads as a count (add a letter).",
    "all": (
        "role name 'all' is reserved: `agent6 model all` writes the built-in roles"
        " (use another name)."
    ),
}


def _global(text: str) -> pathlib.Path:
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _repo(repo: pathlib.Path, text: str) -> None:
    path = paths.repo_config_path(repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _settings(cfg: model.Config, role: str) -> tuple[str, object, object]:
    resolved = cfg.models.resolve(role)
    assert resolved is not None
    return resolved.model, resolved.effort, resolved.temperature


@pytest.mark.parametrize(
    ("table", "expected"),
    [
        ('model = "p/tiny"\n', ("tiny", "high", 0.7)),
        ('effort = "off"\n', ("base", "off", 0.7)),
        ("", ("base", "high", 0.7)),
    ],
    ids=["model", "effort", "empty"],
)
def test_an_added_role_takes_each_unset_field_from_default(
    tmp_path: pathlib.Path, table: str, expected: tuple[str, object, object]
) -> None:
    """An added role was refused; it never takes a field from the worker, whose values differ."""
    _global(_BASE + "[models.small]\n" + table)
    cfg = layer.load_effective(tmp_path).config
    assert _settings(cfg, "small") == expected
    assert list(cfg.models.roles) == [
        "default",
        "helper",
        "planner",
        "reviewer",
        "small",
        "worker",
    ]
    # A derived config keeps the role, an empty one included.
    copied = cfg.with_budget_overrides(max_usd=1)
    assert _settings(copied, "small") == expected and copied.models == cfg.models


def test_an_empty_built_in_table_still_sets_nothing(tmp_path: pathlib.Path) -> None:
    _global(_BASE + "[models.planner]\n")
    cfg = layer.load_effective(tmp_path).config
    assert cfg.models.planner is None and "small" not in cfg.models.roles


@pytest.mark.parametrize("name", ["copy", "baseline", "model_extra", "x-1_Y"])
def test_a_role_can_have_a_method_s_name(tmp_path: pathlib.Path, name: str) -> None:
    """Read by attribute, `[models.copy]` returned the model's method in place of the role."""
    _global(_BASE + f'[models.{name}]\nmodel = "p/tiny"\n')
    eff = layer.load_effective(tmp_path)
    assert _settings(eff.config, name) == ("tiny", "high", 0.7)
    leaves = layer_data.config_leaves(eff.config)
    assert leaves[f"models.{name}.model"] == "p/tiny" and f"models.{name}" not in leaves
    # Without any route a role's own fields still print, as a built-in role's do.
    alone = model.Config.model_validate({"models": {name: {"effort": "low"}}})
    shown = layer_data.config_leaves(alone)
    assert {key: value for key, value in shown.items() if key.startswith(f"models.{name}")} == {
        f"models.{name}.model": "",
        f"models.{name}.effort": "low",
        f"models.{name}.temperature": None,
    }


@pytest.mark.parametrize("name", list(_NAME_REFUSALS))
@pytest.mark.parametrize("table", ['model = "p/tiny"\n', ""], ids=["set", "empty"])
def test_a_bad_role_name_is_refused_at_its_key(
    tmp_path: pathlib.Path, name: str, table: str
) -> None:
    """Each text is whole, `config fix` drops the role alone, and the advice names that command."""
    quoted = f'"{name}"' if name in ("", "sm all", "größe") else name
    path = _global(_BASE + f"[models.{quoted}]\n{table}[models.small]\n")
    with pytest.raises(validation.ConfigError) as exc:
        layer.load_effective(tmp_path)
    advice = f"\n    set in the global config: {path}\n    fix: agent6 config fix"
    assert str(exc.value) == (
        "Config validation failed: (merged config layers)\n"
        f"  - models.{quoted}: Value error, {_NAME_REFUSALS[name]} (type=value_error)"
        + ("" if table else advice)
    )


@pytest.mark.parametrize("prefix", ["", "presets.x."])
def test_config_fix_drops_only_the_badly_named_role(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    monkeypatch.chdir(tmp_path)
    path = _global(
        _BASE
        + f'[{prefix}models.all]\nmodel = "p/m"\n[{prefix}models.small]\nmodel = "p/tiny"\n'
        + ('[agent6]\npreset = "x"\n' if prefix else "")
    )
    assert entry.main(["config", "fix"]) == 0
    held = tomllib.loads(path.read_text(encoding="utf-8"))
    roles = held["presets"]["x"]["models"] if prefix else held["models"]
    assert roles["small"] == {"model": "p/tiny"} and "all" not in roles
    assert _settings(layer.load_effective(tmp_path).config, "small")[0] == "tiny"


@pytest.mark.parametrize(
    ("table", "refusal"),
    [
        (
            'provider = "p"\nmodel = "m"\n',
            "  - models.small: Value error, [models.small] provider and model are one setting now:"
            ' model = "p/m" (type=value_error)',
        ),
        (
            'model = "bare"\n',
            "  - models.small.model: Value error, model must be fully qualified:"
            ' model = "provider/model" (type=value_error)',
        ),
        (
            'model = "absent/m"\n',
            "  - models.small.model: Value error, models.small.model = 'absent/m' but"
            " [providers.absent] is not configured. Known providers: g, p. (type=value_error)",
        ),
        (
            'model = "g/m"\n',
            "  - models.default.temperature: Value error, models.default.temperature = 0.7 reaches"
            ' models.small on backend "chatgpt", which has no temperature field; remove it, or set'
            " it only on roles whose provider takes it (type=value_error)",
        ),
        ("speed = 1\n", "  - models.small.speed: Extra inputs are not permitted"),
    ],
    ids=["split", "bare", "provider", "temperature", "key"],
)
def test_an_added_role_gets_a_built_in_role_s_load_checks(
    tmp_path: pathlib.Path, table: str, refusal: str
) -> None:
    _global(_BASE + "[models.small]\n" + table)
    with pytest.raises(validation.ConfigError) as exc:
        layer.load_effective(tmp_path)
    assert refusal in str(exc.value)


def test_a_layer_overrides_one_field_of_an_added_role(tmp_path: pathlib.Path) -> None:
    _global(_BASE + '[models.small]\nmodel = "p/tiny"\neffort = "low"\n')
    _repo(tmp_path, '[models.small]\neffort = "max"\n')
    eff = layer.load_effective(tmp_path)
    assert _settings(eff.config, "small") == ("tiny", "max", 0.7)
    assert {
        leaf: (eff.sources[leaf], layer_data.source_key(eff.config, leaf))
        for leaf in ("models.small.model", "models.small.effort", "models.small.temperature")
    } == {
        "models.small.model": ("global", "models.small.model"),
        "models.small.effort": ("repo", "models.small.effort"),
        "models.small.temperature": ("global", "models.default.temperature"),
    }


def test_a_preset_adds_a_role(tmp_path: pathlib.Path) -> None:
    _global(_BASE + '[presets.cheap.models.small]\nmodel = "p/tiny"\n')
    assert "small" not in layer.load_effective(tmp_path).config.models.roles
    eff = layer.load_effective(tmp_path, preset="cheap")
    assert _settings(eff.config, "small") == ("tiny", "high", 0.7)
    assert eff.sources["models.small.model"] == "preset"


@pytest.mark.parametrize("table", ["config", "states.classify.config"])
def test_a_machine_adds_a_role(tmp_path: pathlib.Path, table: str) -> None:
    _global(_BASE)
    path = tmp_path / "m.asm.toml"
    path.write_text(
        test_machine_model.VALID_MACHINE + f'\n[{table}.models.small]\nmodel = "p/tiny"\n'
    )
    spec = semantics.load_machine(path)
    state = spec.states["classify"]
    assert isinstance(state, schema.AgentState)
    eff = layer.load_effective_with_overlay(tmp_path, spec.config, state_overlay=state.config)
    assert _settings(eff.config, "small") == ("tiny", "high", 0.7)
    assert eff.sources["models.small.model"] == ("machine" if table == "config" else "state")


def _snapshot(
    cfg: model.Config, repo: pathlib.Path, into: pathlib.Path
) -> tuple[child_records.ChildSpec, pathlib.Path]:
    spec = child_records.ChildSpec(
        1, "fan-l1", repo / "child-1", settings=kinds.ModelSettings(kinds.ModelRoute("p", "child"))
    )
    written = worktrees.write_child_config(cfg, spec, explicit_leaves=frozenset(), into=into)
    return spec, written


def test_a_child_snapshot_carries_the_added_roles(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without them a child refused its parent's config: a judge there can name the role."""
    path = _global(
        _BASE
        + '[models.small]\nmodel = "p/tiny"\neffort = "low"\n[models.same]\n'
        + '[harness.parallel]\njudges = ["reviewer"]\n'
    )
    cfg = layer.load_effective(tmp_path).config
    spec, written = _snapshot(cfg, tmp_path, tmp_path / "launch")
    models = tomllib.loads(written.read_text())["models"]
    assert models["default"] == {"model": "p/base"}
    assert models["small"] == {"model": "p/tiny", "effort": "low", "temperature": 0.7}
    assert models["same"] == {"model": "p/base", "effort": "high", "temperature": 0.7}
    # The child reads the snapshot alone: a role its own global config adds later is not there.
    path.write_text(_PROVIDERS + '[models.later]\nmodel = "p/late"\n')
    assert spec.settings is not None
    launch_env.mark_child(monkeypatch, written.parent, config=written, settings=spec.settings)
    child = session_setup.load_session_config(spec.worktree, (written,), mode="run").config
    assert list(child.models.roles) == list(cfg.models.roles)
    for role in ("small", "same"):
        assert child.models.resolve(role) == cfg.models.resolve(role)


@pytest.mark.parametrize("broken", ["helper", "small"])
def test_a_child_snapshot_still_needs_every_role_resolved(
    tmp_path: pathlib.Path, broken: str
) -> None:
    """A missing built-in role and an added role without a route are both a broken snapshot."""
    _global(_BASE + '[models.small]\nmodel = "p/tiny"\n')
    cfg = layer.load_effective(tmp_path).config
    spec, written = _snapshot(cfg, tmp_path, tmp_path / "launch")
    assert child_snapshot.load(spec.worktree, written).config.models.resolve("small") is not None
    routes = {r: t["model"] for r, t in tomllib.loads(written.read_text())["models"].items()}
    if broken == "helper":
        del routes["helper"]
    written.write_text(
        _PROVIDERS
        + "".join(
            f"[models.{role}]\n" + ("" if role == broken else f'model = "{route}"\n')
            for role, route in routes.items()
        )
    )
    with pytest.raises(validation.ConfigError, match="must contain every resolved model role"):
        child_snapshot.load(spec.worktree, written)


def _exported(tmp_path: pathlib.Path, extra: str) -> tuple[list[str], list[dict[str, Any]]]:
    _global(
        _PROVIDERS
        + '[models.default]\nmodel = "p/base"\neffort = "high"\n[models.worker]\neffort = "low"\n'
        + extra
    )
    eff = layer.load_effective(tmp_path)
    rows = execution_settings.observations(eff.config, eff)
    exported = execution_settings.export_settings([row.model_dump() for row in rows])
    return [row.key for row in rows], exported


def test_the_settings_export_never_names_an_added_role(tmp_path: pathlib.Path) -> None:
    """The operator typed the name, so it can hold a secret; the five roles' rows stay."""
    _, before = _exported(tmp_path, "")
    recorded, after = _exported(tmp_path, '[models.s3cret]\nmodel = "p/tiny"\neffort = "low"\n')
    # The local journal holds the role; its `auto`-by-default fields are no rows of their own.
    assert "models.s3cret.model" in recorded and "models.s3cret.temperature" not in recorded
    assert after == before
    assert {"key": "models.worker.effort", "source": "global", "value": "low"} in after
    assert "s3cret" not in str(after)


def test_config_set_writes_an_added_role_as_its_own_table(tmp_path: pathlib.Path) -> None:
    """Written as one leaf, the role was an inline table no later leaf write could edit."""
    path = _global(_BASE)
    assert write.set_config_value(tmp_path, "models.small.effort", "low") is None
    whole = '{ model = "p/tiny", temperature = 0.2 }'
    assert write.set_config_value(tmp_path, "models.small", whole) is None
    assert write.set_config_value(tmp_path, "models.small.temperature", "0.3") is None
    assert (
        '[models.small]\neffort = "low"\nmodel = "p/tiny"\ntemperature = 0.3\n' in path.read_text()
    )
    # The last key takes the table, and the role with it.
    for leaf in ("effort", "temperature"):
        assert write.unset_config_value(tmp_path, f"models.small.{leaf}").error is None
    assert "small" in layer.load_effective(tmp_path).config.models.roles
    assert write.unset_config_value(tmp_path, "models.small.model").error is None
    assert "small" not in path.read_text()
    assert "small" not in layer.load_effective(tmp_path).config.models.roles


@pytest.mark.parametrize("name", [name for name in _NAME_REFUSALS if name])
@pytest.mark.parametrize("broken", [False, True], ids=["valid", "already-invalid"])
def test_config_set_refuses_a_bad_role_name_alone(
    tmp_path: pathlib.Path, name: str, broken: bool
) -> None:
    """A config another key had broken takes any edit, so the name is checked before the load."""
    path = _global(_BASE + ("[budget]\nmax_usd = -5\n" if broken else ""))
    before = path.read_text()
    for prefix in ("", "presets.x."):
        key = f'{prefix}models."{name}".model'
        assert write.set_config_value(tmp_path, key, "p/m") == _NAME_REFUSALS[name]
        assert (
            write.set_config_leaves(tmp_path, key.removesuffix(".model"), {"model": "p/m"})
            == _NAME_REFUSALS[name]
        )
    assert path.read_text() == before


def test_an_unset_takes_a_badly_named_role_away(tmp_path: pathlib.Path) -> None:
    path = _global(_BASE + '[models.all]\nmodel = "p/m"\n')
    assert write.unset_config_value(tmp_path, "models.all.model").error is None
    assert "models.all" not in path.read_text()


def test_config_fill_keeps_an_empty_role(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writer skipped an empty table, so a fill deleted the role."""
    monkeypatch.chdir(tmp_path)
    path = _global(_BASE + "[models.small]\n")
    assert entry.main(["config", "fill", "--force"]) == 0
    assert tomllib.loads(path.read_text())["models"]["small"] == {}
    assert _settings(layer.load_effective(tmp_path).config, "small") == ("base", "high", 0.7)


def test_every_added_role_has_the_one_description() -> None:
    schema_of = config_view.field_schema
    role = schema_of(model.Config, ["models", "small"])
    assert role is not None and (role.py_type, role.default) == ("table", None)
    assert role.description == (
        "model for a child or judge that names this role (`--parallel`, `/parallel`, the"
        " `parallel` tool, `harness.parallel.judges`); unset fields take `models.default`"
    )
    assert schema_of(model.Config, ["models", "small", "effort"]) == schema_of(
        model.Config, ["models", "worker", "effort"]
    )
    assert schema_of(model.Config, ["models", "small", "speed"]) is None
