"""Child snapshots preserve resolved sampling without inheriting child model overrides."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import tomllib
from unittest import mock

import pytest

from agent6 import child_records, kinds, paths
from agent6.app import role_providers, worktrees
from agent6.app.parallel import launch as child_launch
from agent6.app.session import setup as session_setup
from agent6.config import child_snapshot, harness_config, layer, validation
from agent6.config import model as config_model
from agent6.harness.parallel import rank
from agent6.sessions import layout, manifest
from agent6.ui.cli import child_agent
from agent6.vcs.git import policy as git_policy
from agent6.viewmodel import execution_settings
from tests import child_env, launch_env


@pytest.fixture
def child(tmp_path: pathlib.Path) -> child_records.ChildSpec:
    return child_records.ChildSpec(
        number=1,
        session_id="fan-l1",
        worktree=tmp_path / "child-1",
        settings=kinds.ModelSettings(kinds.ModelRoute("p", "child")),
    )


def resolved_config() -> config_model.Config:
    cfg = config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": "http://localhost:1/v1"}},
            "models": {
                "default": {"model": "p/base", "effort": "high", "temperature": 0.7},
                "planner": {"model": "p/plan", "effort": "off", "temperature": 0.0},
                "reviewer": {"effort": "low", "temperature": 0.2},
            },
        }
    )
    # A resolved in-memory selection, not a new TOML spelling for None.
    return cfg.model_copy(
        update={
            "models": cfg.models.model_copy(
                update={"worker": harness_config.RoleModel(effort=None, temperature=None)}
            )
        }
    )


def test_four_explicit_routes_without_default_are_not_runnable(
    child: child_records.ChildSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All executable roles configured still require the public default-route baseline."""
    cfg = config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": "http://localhost:1/v1"}},
            "models": {
                role: {"model": f"p/{role}"} for role in kinds.BUILTIN_ROLES if role != "default"
            },
        }
    )
    written = worktrees.write_child_config(
        cfg, child, explicit_leaves=frozenset(), into=child.worktree.parent / "launch"
    )
    assert "default" not in tomllib.loads(written.read_text())["models"]
    for name in (child_launch.ENV, "AGENT6_CHILD"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(validation.ConfigError, match=r"No models\.default\.model configured"):
        session_setup.load_session_config(child.worktree, (written,), mode="run")
    launch_env.mark_child(monkeypatch, written.parent, config=written)
    with pytest.raises(validation.ConfigError, match="child snapshot"):
        session_setup.load_session_config(child.worktree, (written,), mode="run")


def test_snapshot_writes_resolved_roles(child: child_records.ChildSpec) -> None:
    path = worktrees.write_child_config(
        resolved_config(), child, explicit_leaves=frozenset(), into=child.worktree.parent / "launch"
    )
    models = tomllib.loads(path.read_text())["models"]
    keys = harness_config.RoleModel().model_dump(exclude={"model", "effort", "temperature"})
    assert models == {
        "default": {"model": "p/base"},
        "worker": {"model": "p/base", **keys},
        "planner": {"model": "p/plan", "effort": "off", "temperature": 0.0, **keys},
        "reviewer": {"model": "p/base", "effort": "low", "temperature": 0.2, **keys},
        "helper": {"model": "p/base", "effort": "high", "temperature": 0.7, **keys},
    }


def test_a_selected_reviewer_keeps_the_parents_distinct_quorum_routes(
    child: child_records.ChildSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned reviewer must not replace the route of a reviewer that inherits its model."""
    cfg = config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": "http://localhost:1/v1"}},
            "models": {"default": {"model": "p/a"}},
            "review": {
                "block_on": "model_quorum",
                "reviewers": [{"focus": "tests"}, {"focus": "security", "model": "p/b"}],
            },
        }
    )
    spec = dataclasses.replace(child, mode="reviewer", settings=cfg.child_settings("p/b"))
    written = worktrees.write_child_config(
        cfg, spec, explicit_leaves=frozenset(), into=child.worktree.parent / "launch"
    )
    assert spec.settings is not None
    launch_env.mark_child(monkeypatch, written.parent, config=written, settings=spec.settings)
    loaded = session_setup.load_session_config(child.worktree, (written,), mode="reviewer")
    driver = loaded.config.models.resolve("reviewer")
    assert driver is not None and driver.model == "b"
    assert role_providers.resolve_reviewers(loaded.config) == role_providers.resolve_reviewers(cfg)


def test_a_child_snapshot_keeps_judges_on_the_parents_settings(
    child: child_records.ChildSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child selected with its own temperature failed its parent's judge temperature check."""
    cfg = config_model.Config.model_validate(
        {
            "providers": {
                "p": {"backend": "openai", "base_url": "http://localhost:1/v1"},
                "plan": {"backend": "chatgpt"},
            },
            "models": {"default": {"model": "p/base"}, "helper": {"temperature": 0.7}},
            "harness": {"parallel": {"judges": ["plan/judge"]}},
        }
    )
    spec = dataclasses.replace(child, settings=cfg.child_settings("helper"))
    written = worktrees.write_child_config(
        cfg,
        spec,
        explicit_leaves=frozenset({"harness.parallel.judges"}),
        into=child.worktree.parent / "launch",
    )
    assert spec.settings is not None
    launch_env.mark_child(monkeypatch, written.parent, config=written, settings=spec.settings)
    loaded = session_setup.load_session_config(child.worktree, (written,), mode="run")
    assert loaded.config.harness.parallel.judges == ("plan/judge",)
    assert rank.configured_judges(loaded.config, log=pytest.fail) == rank.configured_judges(
        cfg, log=pytest.fail
    )
    assert loaded.config.with_verify_command(()).role_settings("worker") == spec.settings
    # This worker can launch a panel of its own.
    panel = worktrees.write_child_config(
        loaded.config, spec, explicit_leaves=loaded.explicit_leaves, into=written.parent / "panel"
    )
    assert child_snapshot.load(child.worktree, panel).config.role_settings(
        "worker"
    ) == cfg.role_settings("worker")


def test_snapshot_reloads_resolved_sampling(
    child: child_records.ChildSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = resolved_config()
    path = worktrees.write_child_config(
        cfg, child, explicit_leaves=frozenset(), into=child.worktree.parent / "launch"
    )
    assert child.settings is not None
    launch_env.mark_child(monkeypatch, path.parent, config=path, settings=child.settings)
    effective = session_setup.load_session_config(child.worktree, (path,), mode="run")
    worker = effective.config.models.resolve("worker")
    assert worker is not None
    assert worker.effort == "auto"  # the selected None reloads as the word for it
    assert worker.temperature is None
    assert worker.model == "child"
    for role in ("planner", "reviewer", "helper"):
        assert effective.config.models.resolve(role) == cfg.models.resolve(role)


def test_snapshot_keeps_a_roles_auto_effort(
    child: child_records.ChildSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A role's `effort = "auto"` beside a default `"high"` reloads in the child as `"auto"`."""
    cfg = config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": "http://localhost:1/v1"}},
            "models": {
                "default": {"model": "p/base", "effort": "high"},
                "helper": {"effort": "auto"},
            },
        }
    )
    path = worktrees.write_child_config(
        cfg, child, explicit_leaves=frozenset(), into=child.worktree.parent / "launch"
    )
    assert tomllib.loads(path.read_text())["models"]["helper"]["effort"] == "auto"
    launch_env.mark_child(monkeypatch, path.parent, config=path)
    effective = session_setup.load_session_config(child.worktree, (path,), mode="run")
    helper = effective.config.models.resolve("helper")
    assert helper is not None and helper.effort == "auto"


@pytest.mark.parametrize("internal", [True, False])
def test_only_internal_snapshot_discards_global_model_contributions(
    child: child_records.ChildSpec, monkeypatch: pytest.MonkeyPatch, internal: bool
) -> None:
    global_path = paths.global_config_path()
    global_path.parent.mkdir(parents=True, exist_ok=True)
    global_path.write_text(
        '[models.default]\nmodel = "p/global"\neffort = "high"\ntemperature = 0.7\n'
        '[models.worker]\neffort = "max"\n'
        '[sandbox]\nisolation = "partial"\nprotect_git = "off"\n'
        "[budget]\nmax_usd = 19.0\n"
    )
    # Already-resolved snapshot shape isolates the loader loss from the writer loss.
    path = child.worktree.parent / "child-1-config.toml"
    path.write_text(
        '[providers.p]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n'
        + "".join(f'[models.{r}]\nmodel = "p/base"\n' for r in kinds.BUILTIN_ROLES)
        + '[sandbox]\nprotect_git = "on"\n[budget]\nmax_usd = 3.5\n'
    )
    monkeypatch.setenv("AGENT6_CHILD", "1")
    if internal:
        launch_env.mark_child(monkeypatch, path.parent, config=path)
    effective = session_setup.load_session_config(child.worktree, (path,), mode="run")
    worker = effective.config.models.resolve("worker")
    assert worker is not None
    assert worker.effort == ("auto" if internal else "max")
    assert worker.temperature == (None if internal else 0.7)
    assert effective.sources["models.worker.effort"] == ("default" if internal else "global")
    assert effective.config.sandbox.isolation == "partial"
    assert effective.sources["sandbox.isolation"] == "global"
    assert effective.config.sandbox.protect_git == "on"
    assert effective.sources["sandbox.protect_git"] == f"flag ({path})"
    assert "sandbox.home" not in effective.explicit_leaves
    assert effective.config.budget.max_usd == 3.5
    assert effective.sources["budget.max_usd"] == f"flag ({path})"


@pytest.mark.parametrize(
    "body",
    ['{"x.y" = 1, z = {}}', '{"x.y" = 1, x = {y = 2, "a.b" = {}}, rows = [{q = {}}]}'],
)
def test_child_round_trips_repository_extra_body(
    short_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    """Dotted keys and empty objects disappeared from the child's config."""
    repo, clone = short_repo / "origin", short_repo / "clone"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    config = paths.repo_config_path(repo)
    config.parent.mkdir(parents=True, exist_ok=True)
    with launch_env.scripted_provider() as (url, calls):
        config.write_text(
            f'[providers.p]\nbackend = "openai"\nbase_url = "{url}"\nextra_body = {body}\n'
            '[models.default]\nmodel = "p/base"\n'
            '[sandbox]\nisolation = "none"\nprotect_git = "off"\n'
        )
        cfg = layer.load_effective(repo).config
        _, launch = child_env.launch_worker(repo, clone, cfg, monkeypatch)
        assert child_agent.main() == 0
    expected = tomllib.loads(f"body = {body}")["body"]
    saved = child_snapshot.load(clone, launch.config).config.model_dump()
    assert saved["providers"]["p"]["extra_body"] == expected
    (request,) = calls
    # An empty table changes no request; the literal dotted key must reach the wire.
    assert request["x.y"] == 1 and "z" not in request


def test_child_git_preflight_uses_the_same_snapshot_as_the_worker(
    short_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Git preflight inherited the global temperature the worker had cleared."""
    repo, clone = short_repo / "origin", short_repo / "clone"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    global_path = paths.global_config_path()
    global_path.parent.mkdir(parents=True, exist_ok=True)
    global_path.write_text("[models.worker]\ntemperature = 0.7\n")
    with launch_env.scripted_provider() as (url, calls):
        path, launch = child_env.launch_worker(repo, clone, child_env.config(url), monkeypatch)
        temperatures: list[float | None] = []
        policy = session_setup.git_ops_policy

        def observe(cfg: config_model.Config) -> git_policy.GitPolicy:
            worker = cfg.models.resolve("worker")
            assert worker is not None
            temperatures.append(worker.temperature)
            return policy(cfg)

        monkeypatch.setattr(session_setup, "git_ops_policy", observe)
        for continuation in ("", "finish"):
            if continuation:
                child_launch.write(
                    path.parent, launch.model_copy(update={"continuation": continuation})
                )
            temperatures.clear()
            with mock.patch.object(child_snapshot, "load", wraps=child_snapshot.load) as load:
                assert child_agent.main() == 0
                assert temperatures and set(temperatures) == {None}, temperatures
                load.assert_called_once()
    assert len(calls) == 2 and all("temperature" not in body for body in calls)


@pytest.mark.parametrize("temperature", [None, 0.0, 0.6])
def test_snapshot_preserves_the_parents_worker_temperature(
    child: child_records.ChildSpec, temperature: float | None
) -> None:
    cfg = resolved_config()
    cfg = cfg.model_copy(
        update={
            "models": cfg.models.model_copy(
                update={"worker": harness_config.RoleModel(temperature=temperature)}
            )
        }
    )
    routed = child_records.ChildSpec(
        number=1,
        session_id="fan-l1",
        worktree=child.worktree,
        settings=cfg.child_settings("reviewer"),
    )
    written = worktrees.write_child_config(
        cfg, routed, explicit_leaves=frozenset(), into=routed.worktree.parent / "launch"
    )
    worker = tomllib.loads(written.read_text())["models"]["worker"]
    assert worker.get("temperature") == temperature


def test_snapshot_discards_preset_models_but_keeps_other_preset_values(
    child: child_records.ChildSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    global_path = paths.global_config_path()
    global_path.parent.mkdir(parents=True, exist_ok=True)
    global_path.write_text(
        '[agent6]\npreset = "custom"\n[presets.custom.models.worker]\neffort = "max"\n'
        '[presets.custom.sandbox]\nprotect_git = "off"\n'
    )
    written = worktrees.write_child_config(
        resolved_config(), child, explicit_leaves=frozenset(), into=child.worktree.parent / "launch"
    )
    launch_env.mark_child(monkeypatch, written.parent, config=written, preset="custom")
    effective = session_setup.load_session_config(child.worktree, (written,), mode="run")
    worker = effective.config.models.resolve("worker")
    assert worker is not None and worker.effort == "auto"
    assert effective.sources["models.worker.effort"] == "default"
    assert effective.config.sandbox.protect_git == "off"
    assert effective.sources["sandbox.protect_git"] == "preset"
    assert "custom" in effective.presets


@pytest.mark.parametrize("preset", ["none", "no_review", "only_in_the_parents_repo", ""])
def test_a_child_applies_the_preset_of_its_launch_and_selects_none(
    child: child_records.ChildSpec, monkeypatch: pytest.MonkeyPatch, preset: str
) -> None:
    """The global config's preset reached the child of a parent that ran with another or none."""
    global_path = paths.global_config_path()
    global_path.parent.mkdir(parents=True, exist_ok=True)
    global_path.write_text(
        '[agent6]\npreset = "wide"\n[presets.wide.harness]\nmax_turns = 7\n'
        '[presets.wide.sandbox]\nprotect_git = "off"\n'
    )
    written = worktrees.write_child_config(
        resolved_config(), child, explicit_leaves=frozenset(), into=child.worktree.parent / "launch"
    )
    launch_env.mark_child(monkeypatch, written.parent, config=written, preset=preset)
    effective = session_setup.load_session_config(child.worktree, (written,), mode="run")
    cfg, default = effective.config, config_model.Config()
    settings = {row.key: row for row in execution_settings.observations(cfg, effective)}
    if not preset:
        # A launch file written before the key: the child's own layers select.
        assert (cfg.agent6.preset, cfg.harness.max_turns, cfg.sandbox.protect_git) == (
            "wide",
            7,
            "off",
        )
        assert settings["agent6.preset"].source == "global"
        return
    assert cfg.agent6.preset == preset
    assert cfg.harness.max_turns == default.harness.max_turns
    assert cfg.sandbox.protect_git == default.sandbox.protect_git
    assert not {"harness.max_turns", "sandbox.protect_git"} & settings.keys()
    assert cfg.review.when == ("never" if preset == "no_review" else default.review.when)
    if preset != "none":
        # Nobody typed `--preset` for the child.
        assert (settings["agent6.preset"].source, settings["agent6.preset"].file) == (
            "launch",
            None,
        )


def test_a_child_of_a_parent_without_a_preset_starts_and_continues_without_the_global_one(
    short_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child's Git preflight, its run and its continuation took the global config's preset."""
    repo, clone = short_repo / "origin", short_repo / "clone"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    global_path = paths.global_config_path()
    global_path.parent.mkdir(parents=True, exist_ok=True)
    global_path.write_text('[agent6]\npreset = "wide"\n[presets.wide.harness]\nmax_turns = 7\n')
    with launch_env.scripted_provider() as (url, calls):
        path, launch = child_env.launch_worker(repo, clone, child_env.config(url), monkeypatch)
        launch = launch.model_copy(update={"preset": "none"})
        loaded: list[tuple[str, int]] = []
        policy = session_setup.git_ops_policy

        def observe(cfg: config_model.Config) -> git_policy.GitPolicy:
            loaded.append((cfg.agent6.preset, cfg.harness.max_turns))
            return policy(cfg)

        monkeypatch.setattr(session_setup, "git_ops_policy", observe)
        for continuation in ("", "finish"):
            child_launch.write(
                path.parent, launch.model_copy(update={"continuation": continuation})
            )
            loaded.clear()
            assert child_agent.main() == 0
            # The launch's own turn cap lands after the load, and the preset's 7 is below it.
            assert loaded and {name for name, _turns in loaded} == {"none"}
            assert 7 not in {turns for _name, turns in loaded}
            stamp = manifest.read_manifest(
                layout.bucket_dir(paths.state_dir(repo), kinds.session_bucket("run"))
                / launch.session_id
            ).harness
            assert (stamp.preset, stamp.preset_from_flag) == ("none", False)
    assert len(calls) == 2


def test_a_child_names_the_launch_as_the_source_of_what_its_parent_set(
    short_repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A child gave its config snapshot's path as a `--config` file the operator had typed."""
    repo, clone = short_repo / "origin", short_repo / "clone"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AGENT6_DETACHED_AWAY", "deny")
    with launch_env.scripted_provider() as (url, _calls):
        parent = child_env.config(url).model_dump(mode="python")
        parent["models"]["reviewer"] = {"effort": "low"}
        parent["budget"]["max_usd"] = 3.5
        parent["providers"]["p"]["extra_body"] = {"reasoning_effort": "low"}
        cfg = config_model.Config.model_validate(parent)
        path, launch = child_env.launch_worker(repo, clone, cfg, monkeypatch)
        assert child_agent.main() == 0
    session = (
        layout.bucket_dir(paths.state_dir(repo), kinds.session_bucket("run")) / launch.session_id
    )
    journal_text = (session / layout.LOGS_NAME).read_text()
    printed = capsys.readouterr()
    for text in (journal_text, (session / manifest.MANIFEST_NAME).read_text(), printed.err):
        assert str(path.parent) not in text and launch.config.name not in text
    start = next(row for row in map(json.loads, journal_text.splitlines()) if "settings" in row)
    settings = {row["key"]: (row["source"], row["file"]) for row in start["settings"]}
    for key in ("models.reviewer.effort", "budget.max_usd", "sandbox.protect_git"):
        assert settings[key] == ("launch", None), key
    # The launch's own turn cap landed after the load.
    assert settings["harness.max_turns"] == ("execution", None)
    exported = {
        row["key"]: row["source"] for row in execution_settings.export_settings(start["settings"])
    }
    assert exported["models.reviewer.effort"] == exported["budget.max_usd"] == "launch"
    models = manifest.read_manifest(session).models
    assert models.driver is not None and models.reviewer is not None
    assert models.driver.effort_source == "providers.p.extra_body.reasoning_effort (launch)"
    assert models.reviewer.effort_source == models.driver.effort_source


@pytest.mark.parametrize(
    ("broken", "refusal"),
    [
        ("path", "child snapshot"),
        ("envelope", "child launch"),
        ("lineage", "child launch"),
        ("models", "child snapshot"),
        ("default_sampling", "child snapshot"),
    ],
)
def test_marked_snapshot_refuses_mismatch_or_malformed_models(
    child: child_records.ChildSpec, monkeypatch: pytest.MonkeyPatch, broken: str, refusal: str
) -> None:
    path = worktrees.write_child_config(
        resolved_config(), child, explicit_leaves=frozenset(), into=child.worktree.parent / "launch"
    )
    envelope = launch_env.mark_child(monkeypatch, path.parent, config=path)
    if broken == "path":
        launch_env.mark_child(monkeypatch, path.parent, config=path.with_suffix(".other"))
    elif broken == "envelope":
        monkeypatch.setenv(child_launch.ENV, str(path.parent / "missing.json"))
    elif broken == "lineage":
        envelope.write_text(envelope.read_text().replace('"number": 1', '"number": 0'))
    elif broken == "models":
        path.write_text(
            '[providers.p]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n'
            '[models.default]\nmodel = "p/base"\n'
        )
    else:
        path.write_text(
            '[providers.p]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n'
            '[models.default]\nmodel = "p/base"\neffort = "max"\n'
            + "".join(
                f'[models.{r}]\nmodel = "p/base"\n' for r in kinds.BUILTIN_ROLES if r != "default"
            )
        )
    with pytest.raises(validation.ConfigError, match=refusal):
        session_setup.load_session_config(child.worktree, (path,), mode="run")
