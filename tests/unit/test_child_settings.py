# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""One child selector resolver: a role name brings its settings whole, a route runs the worker's."""

from __future__ import annotations

import pathlib

import pytest

from agent6 import child_records, directive, kinds
from agent6.app import worktrees
from agent6.config import child_snapshot, layer, validation
from agent6.config import model as config_model
from agent6.ui.cli import completers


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
    spec = directive.parse_spec("low:worker,max:p/org/m:free@high", limit=2)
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
    assert directive.parse_spec("", limit=1) == [None]
    assert directive.parse_spec("2,high:worker", limit=3) == [None, None, "high:worker"]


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


def test_the_child_config_reads_back_the_selected_settings(tmp_path: pathlib.Path) -> None:
    """The written child config materializes every selected field; none re-inherits the worker."""
    cfg = _cfg()
    chosen = cfg.child_settings("reviewer")
    spec = child_records.ChildSpec(
        number=1, session_id="fan-l1", worktree=tmp_path / "children" / "child-1", settings=chosen
    )
    written = worktrees.write_child_config(
        cfg, spec, explicit_leaves=frozenset(), into=spec.worktree.parent / "launch"
    ).path
    child = layer.load_effective(spec.worktree, explicit_paths=(written,))
    assert child.config.role_settings("worker") == chosen
    assert child.config.models.worker is not None
    assert (
        child.config.models.worker.temperature == 0.0
        and child.config.models.worker.effort == "xhigh"
    )


@pytest.mark.parametrize(("prefix", "level"), [("auto", None), ("high", "high")])
def test_a_saved_child_does_not_reinherit_effort(
    tmp_path: pathlib.Path, prefix: str, level: kinds.EffortLevel | None
) -> None:
    cfg = _cfg()
    spec = child_records.ChildSpec(
        1, "fan-l1", tmp_path / "child-1", settings=cfg.child_settings(f"{prefix}:reviewer")
    )
    written = worktrees.write_child_config(
        cfg, spec, explicit_leaves=frozenset(), into=tmp_path / "launch"
    ).path
    saved = child_snapshot.load(spec.worktree, written).config
    assert saved.role_settings("worker") == kinds.ModelSettings(
        kinds.ModelRoute("p", "review-model"), level, 0.0
    )


def test_the_parallel_completer_offers_role_names_before_routes() -> None:
    offered = completers._complete_parallel_models("rev")
    assert offered[:1] == ["reviewer"]
    assert completers._complete_parallel_models("o/x,wor")[:1] == ["o/x,worker"]
    assert completers._complete_parallel_models("low:o/x,auto:rev")[:1] == ["low:o/x,auto:reviewer"]
