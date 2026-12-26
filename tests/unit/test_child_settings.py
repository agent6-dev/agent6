# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""One child selector resolver: a role name brings its settings whole, a route runs the worker's."""

from __future__ import annotations

import dataclasses
import pathlib

import pytest

from agent6 import child_records, directive, kinds, paths
from agent6.app import reporter, role_providers, worktrees
from agent6.app.parallel import children
from agent6.app.session import setup as session_setup
from agent6.config import child_snapshot, layer, validation
from agent6.config import model as config_model
from agent6.harness import toolset
from agent6.harness.parallel import rank
from agent6.models import validate
from agent6.ui.cli import completers, parallel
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


_ROLES = "default, helper, planner, reviewer, small, worker"
_NO_SUCH_ROLE = (
    f'"smal": no such role (roles: {_ROLES}); name a model as provider/model'
    " (configured providers: o, p)"
)


def _with_small(**parallel_keys: object) -> config_model.Config:
    data = _cfg().model_dump()
    data["models"]["small"] = {"model": "p/tiny", "effort": "off"}
    data["harness"]["parallel"].update(parallel_keys)
    return config_model.validate_config(data)


def test_an_added_role_is_a_selector_like_the_built_in_ones() -> None:
    """Its unset temperature is the default's 0.3; a model of the same name is still a route."""
    cfg = _with_small()
    small = kinds.ModelSettings(kinds.ModelRoute("p", "tiny"), "off", 0.3)
    assert cfg.child_settings("small") == small
    assert cfg.child_settings("low:small") == dataclasses.replace(small, effort="low")
    assert cfg.child_settings("auto:small") == dataclasses.replace(small, effort=None)
    assert [cfg.child_settings(s) for s in directive.parse_spec("small,small")] == [small, small]
    assert directive.parse_spec("2") == [None, None]
    assert cfg.child_settings("p/small") == kinds.ModelSettings(
        kinds.ModelRoute("p", "small"), "medium", 0.3
    )


@pytest.mark.parametrize("spec", ["smal", "low:smal", "small,smal"])
def test_every_spec_surface_refuses_an_unknown_word_with_the_roles(
    tmp_path: pathlib.Path, spec: str
) -> None:
    """`'smal': name the provider as provider/model` said nothing of the role the word misspelt."""
    cfg = _with_small()
    assert parallel.spec_refusal(cfg, spec) == _NO_SUCH_ROLE
    work = [child_records.ChildTask("fix", selector) for selector in directive.parse_spec(spec)]
    with pytest.raises(children.ParallelError) as exc:
        children.resolve(cfg, reporter.STDIO_REPORTER, work)
    assert str(exc.value) == _NO_SUCH_ROLE
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(layer.materialize(cfg))
    segments = directive.parse_directive(f"/parallel {spec} -- fix")
    assert segments is not None
    assert validate.directive_model_refusal(tmp_path, segments) == _NO_SUCH_ROLE


def test_the_refusal_lists_what_a_config_without_providers_has() -> None:
    with pytest.raises(validation.ConfigError) as exc:
        config_model.Config().child_settings("smal")
    assert str(exc.value) == (
        '"smal": no such role (roles: default, helper, planner, reviewer, worker);'
        " name a model as provider/model (configured providers: (none))"
    )


@pytest.mark.parametrize(
    ("word", "shown"), [('sm"al', r'"sm\"al"'), ("sm\nal", r'"sm\nal"'), ("größe", '"größe"')]
)
def test_the_refusal_quotes_a_word_on_one_line(word: str, shown: str) -> None:
    """The run's model writes the word, so a line break in it stays inside the quotes."""
    with pytest.raises(validation.ConfigError) as exc:
        _with_small().child_settings(word)
    assert str(exc.value).startswith(f"{shown}: no such role (roles: {_ROLES})")


def test_a_judge_is_an_added_role() -> None:
    cfg = _with_small(judges=["small", "2"])
    judges = rank.configured_judges(cfg, log=pytest.fail)
    assert [(j.selector, j.settings.route.spec) for j in judges] == [
        ("small", "p/tiny"),
        ("reviewer", "p/review-model"),
        ("reviewer", "p/review-model"),
    ]
    # A role no layer gives a route ranks nothing, as a built-in one does.
    bare = config_model.validate_config(
        {"models": {"small": {}}, "harness": {"parallel": {"judges": ["small"]}}}
    )
    assert rank.configured_judges(bare, log=pytest.fail) == ()


@pytest.mark.parametrize(("judge", "word"), [("smal", "smal"), ("low:small", "low:small")])
def test_a_judge_that_names_no_role_is_refused_with_the_roles(judge: str, word: str) -> None:
    """A judge takes no effort prefix, so the whole entry is the unknown word."""
    with pytest.raises(validation.ConfigError) as exc:
        _with_small(judges=[judge])
    assert str(exc.value) == (
        "Config validation failed: <config>\n  - harness.parallel.judges: Value error,"
        f" harness.parallel.judges: {_NO_SUCH_ROLE.replace('smal', word, 1)} (type=value_error)"
    )


def test_a_route_keeps_its_own_refusal() -> None:
    """`--model` and `agent6 model` take a route, where a role's name is no choice."""
    cfg = _with_small()
    for spec in ("smal", "small"):
        with pytest.raises(validation.ConfigError) as exc:
            cfg.model_route(spec)
        assert str(exc.value) == (
            f"{spec!r}: name the provider as provider/model (configured providers: o, p)."
        )


def test_the_tool_description_lists_an_added_role_as_it_lists_the_five() -> None:
    """Every sentence but the role list stays the same."""
    before = toolset.parallel_description(_cfg())
    after = toolset.parallel_description(_with_small())
    entry = "small: p/tiny, effort off, temperature 0.3 (temperature from default); "
    assert entry in after and after.replace(entry, "") == before
    assert after.index("reviewer: ") < after.index("small: ") < after.index("worker: ")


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
