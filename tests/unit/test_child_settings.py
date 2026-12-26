# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""One child selector resolver: a role name brings its settings whole, a route runs the worker's."""

from __future__ import annotations

import pathlib

import pytest

from agent6 import child_records, directive, kinds
from agent6.app import role_providers, worktrees
from agent6.app.session import setup as session_setup
from agent6.config import child_snapshot, layer, validation
from agent6.config import model as config_model
from agent6.harness.parallel import rank
from agent6.ui.cli import completers
from tests import launch_env


def _cfg() -> config_model.Config:
    return config_model.Config.model_validate(
        {
            "providers": {
                "o": {"backend": "openai", "base_url": "https://o.example/v1"},
                "p": {"backend": "openai", "base_url": "https://p.example/v1"},
            },
            "models": {
                "default": {"model": "o/base", "effort": "low", "temperature": 0.3},
                "worker": {"model": "o/worker-model", "effort": "medium"},
                "reviewer": {"model": "p/review-model", "effort": "xhigh", "temperature": 0.0},
            },
        }
    )


def test_a_selector_resolves_to_complete_settings() -> None:
    cfg = _cfg()
    worker = kinds.ModelSettings(kinds.ModelRoute("o", "worker-model"), "medium", 0.3)
    # No selection: the child runs the worker's own settings, its config unchanged.
    assert cfg.child_settings(None) is None and cfg.child_settings("") is None
    assert cfg.child_settings("worker") == worker
    # A role name brings the role's own effort and temperature, the explicit zero included.
    assert cfg.child_settings("reviewer") == kinds.ModelSettings(
        kinds.ModelRoute("p", "review-model"), "xhigh", 0.0
    )
    assert cfg.child_settings("default") == kinds.ModelSettings(
        kinds.ModelRoute("o", "base"), "low", 0.3
    )
    # A route runs the worker's effort and temperature.
    assert cfg.child_settings("p/other") == kinds.ModelSettings(
        kinds.ModelRoute("p", "other"), "medium", 0.3
    )
    assert cfg.child_settings("o/vendor/model@tag") == kinds.ModelSettings(
        kinds.ModelRoute("o", "vendor/model@tag"), "medium", 0.3
    )
    # A model named like a role is written with its provider.
    literal = cfg.child_settings("p/reviewer")
    assert literal is not None and literal.route == kinds.ModelRoute("p", "reviewer")


def test_each_prefix_changes_only_its_attempts_effort() -> None:
    cfg = _cfg()
    spec = directive.parse_spec("low:worker,max:p/org/m:free@high")
    assert [cfg.child_settings(selector) for selector in spec] == [
        kinds.ModelSettings(kinds.ModelRoute("o", "worker-model"), "low", 0.3),
        kinds.ModelSettings(kinds.ModelRoute("p", "org/m:free@high"), "max", 0.3),
    ]
    assert cfg.child_settings("p/org/m:free@high") == kinds.ModelSettings(
        kinds.ModelRoute("p", "org/m:free@high"), "medium", 0.3
    )
    assert cfg.child_settings("off:reviewer") == kinds.ModelSettings(
        kinds.ModelRoute("p", "review-model"), "off", 0.0
    )
    assert directive.parse_spec("") == [None]
    assert directive.parse_spec("2,high:worker") == [None, None, "high:worker"]


@pytest.mark.parametrize(
    "selector", ["low:2", "auto:", ":worker", "high:low:worker", "deep:p/m", "--help:worker"]
)
def test_a_bad_effort_selector_names_the_accepted_words(selector: str) -> None:
    with pytest.raises(validation.ConfigError, match="auto, off, low, medium, high, xhigh, max"):
        _cfg().child_settings(selector)


def test_a_role_without_a_route_refuses() -> None:
    assert config_model.Config().child_settings("") is None  # the worker's own, whatever it is
    with pytest.raises(validation.ConfigError, match=r"models\.worker: no model route"):
        config_model.Config().child_settings("worker")
    with pytest.raises(validation.ConfigError, match="name the provider"):
        _cfg().child_settings("p/")


@pytest.mark.parametrize(("prefix", "level"), [("auto", None), ("high", "high")])
def test_a_saved_child_does_not_reinherit_effort(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    prefix: str,
    level: kinds.EffortLevel | None,
) -> None:
    cfg = _cfg()
    spec = child_records.ChildSpec(
        1, "fan-l1", tmp_path / "child-1", settings=cfg.child_settings(f"{prefix}:reviewer")
    )
    written = worktrees.write_child_config(
        cfg, spec, explicit_leaves=frozenset(), into=tmp_path / "launch"
    )
    assert child_snapshot.load(spec.worktree, written).config.role_settings(
        "worker"
    ) == cfg.role_settings("worker")
    assert spec.settings is not None
    launch_env.mark_child(monkeypatch, written.parent, config=written, settings=spec.settings)
    saved = session_setup.load_session_config(spec.worktree, (written,), mode="run").config
    assert saved.role_settings("worker") == kinds.ModelSettings(
        kinds.ModelRoute("p", "review-model"), level, 0.0
    )


def test_the_parallel_completer_offers_role_names_before_routes() -> None:
    offered = completers._complete_parallel_models("rev")
    assert offered[:1] == ["reviewer"]
    assert completers._complete_parallel_models("o/x,wor")[:1] == ["o/x,worker"]
    assert completers._complete_parallel_models("low:o/x,auto:rev")[:1] == ["low:o/x,auto:reviewer"]


_OPENAI = 'providers.p.backend = "openai"\nmodels.default.model = "p/m"\n'
_ANTHROPIC = 'providers.p.backend = "anthropic"\nmodels.default.model = "p/m"\n'
_CHATGPT = 'providers.g.backend = "chatgpt"\n'


@pytest.mark.parametrize(
    "toml",
    [
        _OPENAI + _CHATGPT + 'review = {when = "finish", reviewers = [{focus = "a", '
        'temperature = 0.2}, {focus = "b", model = "g/m"}]}',
        _OPENAI + 'review = {when = "finish", reviewers = [{focus = "a", '
        'temperature = 0.2, effort = "high"}, {focus = "b"}]}',
        _ANTHROPIC + 'review = {when = "finish", reviewers = [{focus = "a", '
        'temperature = 0.2}, {focus = "b", effort = "high"}]}',
    ],
    ids=["pinned", "inherited", "thinking"],
)
def test_the_parent_refuses_temperature_on_a_reviewer_entry(
    tmp_path: pathlib.Path, toml: str
) -> None:
    """An entry's temperature reached other reviewers before the parent refused the key."""
    path = tmp_path / "parent.toml"
    path.write_text(toml)
    with pytest.raises(
        validation.ConfigError,
        match=r"removed config key temperature; set models\.reviewer\.temperature",
    ):
        layer.load_effective(tmp_path, (path,))


@pytest.mark.parametrize(
    "toml",
    [
        _OPENAI + _CHATGPT + "models.worker.temperature = 0.2\n"
        'harness.parallel.judges = ["worker"]\nreview.reviewers = [{focus = "b", model = "g/m"}]',
        _ANTHROPIC + 'providers.q.backend = "openai"\n'
        'models.reviewer = {temperature = 0.2, effort = "off"}\n'
        'review = {when = "finish", reviewers = [{focus = "a"}, '
        '{focus = "b", model = "q/m", effort = "high"}]}',
    ],
    ids=["judge", "pinned-effort"],
)
def test_each_child_drives_without_changing_the_roster(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, toml: str
) -> None:
    """One child's effort or temperature reached its siblings during snapshot validation."""
    path = tmp_path / "parent.toml"
    path.write_text(toml)
    parent = layer.load_effective(tmp_path, (path,))
    cfg = parent.config
    roster = role_providers.resolve_reviewers(cfg)
    choices = [r.settings for r in roster]
    if cfg.harness.parallel.judges == ("worker",):
        choices = [j.settings for j in rank.configured_judges(cfg, log=pytest.fail)]
        assert choices == [kinds.ModelSettings(kinds.ModelRoute("p", "m"), temperature=0.2)]
    for i, settings in enumerate(choices, 1):
        spec = child_records.ChildSpec(
            i, f"fan-l{i}", tmp_path / f"child-{i}", settings=settings, mode="reviewer"
        )
        written = worktrees.write_child_config(
            cfg, spec, explicit_leaves=parent.explicit_leaves, into=tmp_path / "launch"
        )
        launch_env.mark_child(
            monkeypatch, written.parent, config=written, number=i, settings=settings
        )
        child = session_setup.load_session_config(spec.worktree, (written,), mode="reviewer").config
        assert child.role_settings("reviewer") == settings
        assert role_providers.role_temperature(child, "reviewer") == settings.temperature
        assert role_providers.resolve_reviewers(child) == roster
        assert child.with_verify_command(()).role_settings("reviewer") == settings
        assert child.review.reviewers == cfg.review.reviewers


def test_pinned_reviewer_refusal_names_the_default_that_supplied_temperature(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "parent.toml"
    path.write_text(
        _OPENAI + _CHATGPT + "models.default.temperature = 0.2\n"
        'review.reviewers = [{focus = "b", model = "g/m"}]'
    )
    with pytest.raises(
        validation.ConfigError,
        match=r"models\.default\.temperature = 0.2 reaches review\.reviewers\.0",
    ):
        layer.load_effective(tmp_path, (path,))
