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
from agent6.config import (
    child_snapshot,
    harness_config,
    layer,
    layer_data,
    model,
    validation,
    write,
)
from agent6.machine import schema, semantics
from agent6.models import choices
from agent6.ui.cli import entry
from agent6.ui.web import model as web_model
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
        f"models.{name}.{field}": value
        for field, value in (harness_config.RoleModel().model_dump() | {"effort": "low"}).items()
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
    keys = harness_config.RoleModel().model_dump(exclude={"model", "effort", "temperature"})
    assert models["small"] == {"model": "p/tiny", "effort": "low", "temperature": 0.7, **keys}
    assert models["same"] == {"model": "p/base", "effort": "high", "temperature": 0.7, **keys}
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


def _model(*args: str) -> int:
    return entry.main(["model", *args])


def test_agent6_model_adds_a_role_and_says_so(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The parser refused the name: `invalid choice: 'small'`."""
    monkeypatch.chdir(tmp_path)
    path = _global(_BASE)
    assert _model("small", "p/tiny") == 0
    assert capsys.readouterr().out == f"Added role small: [models.small] = p/tiny in {path}.\n"
    assert _model("small", "p/other", "--effort", "low") == 0
    assert capsys.readouterr().out == (f"Set [models.small] = p/other (effort=low) in {path}.\n")
    assert _model("quick", "p/q", "--effort", "off") == 0
    assert capsys.readouterr().out == (
        f"Added role quick: [models.quick] = p/q (effort=off) in {path}.\n"
    )
    # A built-in role is never new, set or not.
    assert _model("planner", "p/plan") == 0
    assert capsys.readouterr().out == f"Set [models.planner] = p/plan in {path}.\n"
    roles = tomllib.loads(path.read_text())["models"]
    assert roles["small"] == {"model": "p/other", "effort": "low"}
    assert roles["quick"] == {"model": "p/q", "effort": "off"}


@pytest.mark.parametrize("holder", ["global", "preset", "flag"])
def test_a_role_any_layer_holds_is_not_new(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    holder: str,
) -> None:
    """The write goes to the repo config, which does not hold the role itself."""
    monkeypatch.chdir(tmp_path)
    extra = tmp_path / "extra.toml"
    extra.write_text("[models.small]\n" if holder == "flag" else "")
    held = {
        "global": "[models.small]\n",
        "preset": '[agent6]\npreset = "x"\n[presets.x.models.small]\neffort = "low"\n',
        "flag": "",
    }
    _global(_BASE + held[holder])
    args = ["--config", str(extra), "model", "small", "p/tiny", "--repo"]
    assert entry.main(args) == 0
    target = paths.repo_config_path(tmp_path)
    assert capsys.readouterr().out == f"Set [models.small] = p/tiny in {target}.\n"


def test_all_writes_the_five_and_leaves_an_added_role(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`(all roles)` was false beside a role `all` does not write."""
    monkeypatch.chdir(tmp_path)
    path = _global(_BASE + '[models.small]\nmodel = "p/tiny"\n')
    assert _model("all", "p/m") == 0
    assert capsys.readouterr().out == (
        f"Set [models.*] (the five built-in roles) = p/m in {path}.\n"
    )
    routes = {r: t["model"] for r, t in tomllib.loads(path.read_text())["models"].items()}
    assert routes == {**dict.fromkeys(kinds.BUILTIN_ROLES, "p/m"), "small": "p/tiny"}


@pytest.mark.parametrize("name", [name for name in _NAME_REFUSALS if name != "all"])
def test_agent6_model_refuses_a_bad_name_before_it_reads_the_route(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    """The route is wrong too, and an explicit empty name is no request to list the roles."""
    monkeypatch.chdir(tmp_path)
    path = _global(_BASE)
    before = path.read_text()
    for route in (("nosuch/route",), ()):
        assert _model(name, *route) == 2
        shown = capsys.readouterr()
        assert (shown.out, shown.err) == ("", f"ERROR: {_NAME_REFUSALS[name]}\n")
    assert path.read_text() == before


def test_the_assignment_list_stays_aligned_for_a_long_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _global(
        '[providers.p]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n'
        'auth_style = "none"\n[models.default]\nmodel = "p/base"\neffort = "high"\n'
        '[models.a-much-longer-name]\neffort = "low"\n[models.small]\nmodel = "p/tiny"\n'
    )
    assert _model() == 0
    listed = capsys.readouterr().out.split("\n\n")[1]
    inherited = "[models.default.model (global)]"
    assert listed.splitlines() == [
        f"  a-much-longer-name  p/base  effort=low  {inherited}",
        "  default             p/base  effort=high  [global]",
        f"  helper              p/base  effort=high  {inherited}",
        f"  planner             p/base  effort=high  {inherited}",
        f"  reviewer            p/base  effort=high  {inherited}",
        "  small               p/tiny  effort=high  [global]",
        f"  worker              p/base  effort=high  {inherited}",
    ]


def test_the_role_argument_says_a_new_name_adds_a_role(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        _model("--help")
    shown = " ".join(capsys.readouterr().out.split())
    assert (
        "role Assignment to change: default, helper, planner, reviewer, worker, a role you added,"
        " or all. A new name adds a role (ASCII letters, digits, '-', '_'; not all digits). All"
        " writes the five built-in roles at the target layer. Default: show the current"
        " assignments. PROVIDER/MODEL Name the provider"
    ) in shown


def test_config_show_and_the_web_payload_print_an_added_role_s_origins(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An inherited field names the key that holds it, and an effort a call works out is shown."""
    monkeypatch.chdir(tmp_path)
    path = _global(
        '[providers.p]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n'
        "[providers.p.extra_body]\ntemperature = 0.9\n"
        '[models.default]\nmodel = "p/base"\ntemperature = 0.7\n'
        '[models.small]\nmodel = "p/moonshotai/kimi-k2.6"\n'
    )
    keys = [f"models.small.{field}" for field in ("effort", "model", "temperature")]
    assert entry.main(["config", "show", *keys]) == 0
    shown = capsys.readouterr().out
    sources = [line.strip() for line in shown.splitlines() if "source:" in line]
    assert sources == [
        "source:  default",
        "source:  global",
        "source:  models.default.temperature (global)",
    ]
    assert 'value:   "p/moonshotai/kimi-k2.6"' in shown and "uses:    low" in shown
    assert "uses:    0.9 from providers.p.extra_body.temperature" in shown
    payload = web_model.config_payload(tmp_path)
    row = payload["models.small.temperature"]
    assert (row["source_label"], row["source_key"]) == (
        "models.default.temperature (global)",
        "models.default.temperature",
    )
    assert row["uses"] == "0.9 from providers.p.extra_body.temperature"
    assert payload["models.small.model"]["model_role"] == "small"
    assert payload["models.small.effort"]["model_role"] == ""
    assert payload["models.small.model"]["edit_layer"] == "global" and path.is_file()


@pytest.mark.parametrize("role", ["small", "default", "helper", "worker", "new"])
def test_the_web_lists_one_provider_s_models_for_every_role(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    """A list of three role names in the web left out `default`, `helper` and every added role."""
    _global(_BASE + '[models.small]\nmodel = "p/tiny"\n')

    def served(_cfg: object, provider: str, **_: object) -> list[str]:
        return [f"{provider}-live"]

    monkeypatch.setattr(choices, "provider_model_choices", served)
    key = f"models.{role}.model"
    assert web_model.config_completions(tmp_path, key, provider="p") == ["p/p-live"]
    assert web_model.config_completions(tmp_path, key) == ["g/g-live", "p/p-live"]
    assert web_model.config_completions(tmp_path, f"models.{role}.effort", provider="p") == []
