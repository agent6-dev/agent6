# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A reviewer entry, `sessions review --model` and a judge name a role or a `provider/model`.

The tests drive the command line against one scripted provider, under the roles `small` and
`deep` that the operator added.
"""

from __future__ import annotations

import argparse
import pathlib
import re
from collections.abc import Callable
from typing import Any

import pytest

from agent6 import child_records, kinds, paths
from agent6.app import preflight, role_providers
from agent6.app.parallel import children
from agent6.app.session import setup as session_setup
from agent6.config import layer, validation, write
from agent6.config import model as config_model
from agent6.harness.parallel import rank
from agent6.models import choices
from agent6.sessions import manifest
from agent6.ui.cli import parser
from tests import launch_env
from tests.unit import test_session_role

repo = test_session_role.repo
configure = test_session_role.configure
calls = test_session_role.calls
executed = test_session_role.executed
cli = test_session_role.cli
record = test_session_role.record
start = test_session_role.start

Configure = Callable[..., None]
_SMALL = (
    '[models.small]\nmodel = "chatgpt/gpt-6.1-terra"\neffort = "low"\ntemperature = 0.5\n'
    'verify = "turn"\n'
)
_DEEP = '[models.deep]\nmodel = "anthropic/claude-opus-5-6"\neffort = "high"\n'
_REVIEWER = (
    '[models.reviewer]\nmodel = "anthropic/claude-critic"\neffort = "medium"\ntemperature = 0.1\n'
)
_ROLES = "deep, default, helper, planner, reviewer, small, worker"
_UNKNOWN = (
    f'"tiny": no such role (roles: {_ROLES}); name a model as provider/model'
    " (configured providers: anthropic, chatgpt)"
)


def _load(repo: pathlib.Path, *, preset: str = "") -> config_model.Config:
    return layer.load_effective(repo, (), preset=preset).config


def _roster(cfg: config_model.Config) -> list[tuple[str, str | None, float | None]]:
    """Return the model, the effort and the temperature of each reviewer, in order."""
    roster = role_providers.resolve_reviewers(cfg)
    return [(r.model, r.settings.effort, r.temperature) for r in roster]


def _edit(old: str, new: str) -> None:
    config = paths.global_config_path()
    text = config.read_text()
    assert old in text
    config.write_text(text.replace(old, new))


def test_an_entry_takes_its_roles_model_effort_and_temperature(
    configure: Configure, repo: pathlib.Path
) -> None:
    """An entry took a provider/model alone, and every pinned one ran at the reviewer's effort."""
    entries = (
        '{focus = "a", model = "small"}, {focus = "b", model = "small", effort = "high"},'
        ' {focus = "c", model = "small", effort = "auto"},'
        ' {focus = "d", model = "chatgpt/small"}, {focus = "e", effort = "max"}, {focus = "f"}'
    )
    configure(_SMALL, _DEEP, _REVIEWER, extra=f"reviewers = [{entries}]\n")
    assert _roster(_load(repo)) == [
        ("chatgpt/gpt-6.1-terra", "low", 0.5),
        ("chatgpt/gpt-6.1-terra", "high", 0.5),
        ("chatgpt/gpt-6.1-terra", None, 0.5),
        ("chatgpt/small", "medium", 0.1),
        ("anthropic/claude-critic", "max", 0.1),
        ("anthropic/claude-critic", "medium", 0.1),
    ]


def test_an_entry_reads_the_configured_role_not_the_sessions_driver(
    configure: Configure, repo: pathlib.Path, executed: list[config_model.Config]
) -> None:
    """The record also names the layer that set the role's effort, not the flag of the session."""
    worker = '[models.worker]\nmodel = "anthropic/claude-hand"\neffort = "medium"\n'
    entries = '{focus = "a", model = "worker"}, {focus = "b", model = "small"}'
    configure(_SMALL, _DEEP, worker, extra=f"reviewers = [{entries}]\n")
    _edit('when = "never"', 'when = "finish"')
    assert start("--model", "small", "--effort", "max") == 0
    (cfg,) = executed
    assert cfg.role_settings("worker").route.spec == "chatgpt/gpt-6.1-terra"
    assert _roster(cfg) == [
        ("anthropic/claude-hand", "medium", None),
        ("chatgpt/gpt-6.1-terra", "low", 0.5),
    ]
    stamped = record().models
    assert stamped.reviewers == {
        "reviewer 1 (a)": manifest.ModelBrief(
            provider="anthropic",
            model="claude-hand",
            effort="medium",
            effort_source="models.worker.effort (global)",
        ),
        "reviewer 2 (b)": manifest.ModelBrief(
            provider="chatgpt",
            model="gpt-6.1-terra",
            effort="low",
            effort_source="models.small.effort (global)",
        ),
    }
    assert stamped.driver is not None and stamped.driver.effort_source == "flag"


def test_the_record_names_the_layer_of_each_entrys_effort(
    configure: Configure, executed: list[config_model.Config]
) -> None:
    """The role's own key, the default it inherits from, or the entry's."""
    bare = '[models.bare]\nmodel = "chatgpt/gpt-6.1-terra"\n'
    entries = (
        '{focus = "a", model = "bare"}, {focus = "b", model = "small", effort = "high"},'
        ' {focus = "c", model = "chatgpt/x"}'
    )
    configure(_SMALL, _DEEP, _REVIEWER, bare, extra=f"reviewers = [{entries}]\n")
    _edit('model = "anthropic/claude-base"\n', 'model = "anthropic/claude-base"\neffort = "max"\n')
    _edit('when = "never"', 'when = "finish"')
    assert start() == 0
    assert executed
    briefs = record().models.reviewers.values()
    assert [(brief.effort, brief.effort_source) for brief in briefs] == [
        ("max", "models.default.effort (global)"),
        ("high", "global"),
        ("medium", "models.reviewer.effort (global)"),
    ]


def test_a_review_child_runs_and_records_the_role_of_its_entry(
    configure: Configure, repo: pathlib.Path
) -> None:
    """The whole path: the run's finish starts the panel, and each reviewer is its own session."""
    edit = ("apply_edit", {"path": "new.txt", "new_string": "one\n"})

    def reply(request: dict[str, Any]) -> launch_env.Reply:
        if not request["model"].startswith("claude-base"):
            return "Done."
        return launch_env.FINISH if (repo / "new.txt").exists() else edit

    entries = '{focus = "a", model = "small"}, {focus = "b", model = "chatgpt/x"}'
    configure(_SMALL, _DEEP, _REVIEWER, extra=f"reviewers = [{entries}]\n")
    _edit('when = "never"', 'when = "finish"')
    with launch_env.scripted_provider(reply_for=reply) as (url, calls):
        config = paths.global_config_path()
        config.write_text(re.sub(r'base_url = ".*"', f'base_url = "{url}"', config.read_text()))
        assert start() == 0
    asked = {
        (call["model"], call.get("reasoning", {}).get("effort"), call.get("temperature"))
        for call in calls
        if not call["model"].startswith("claude-base")
    }
    assert asked == {("gpt-6.1-terra", "low", 0.5), ("x", "medium", 0.1)}
    bucket = paths.state_dir(repo) / "sessions" / "reviewers"
    ran = {
        driver.model: saved.driver_role
        for saved in map(manifest.read_manifest, bucket.iterdir())
        if (driver := saved.models.driver) is not None
    }
    assert ran == {"gpt-6.1-terra": "small", "x": "reviewer"}


@pytest.mark.parametrize("model", ["small", "worker"])
def test_a_missing_key_of_an_entrys_provider_refuses_the_run_at_its_start(
    configure: Configure,
    executed: list[config_model.Config],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    model: str,
) -> None:
    """A session that runs as `deep` reaches the configured worker through its reviewer alone."""
    monkeypatch.delenv("LOCKED_KEY", raising=False)
    locked = (
        '[providers.locked]\nbackend = "openai"\nbase_url = "http://127.0.0.1:9/v1"\n'
        'api_key_env = "LOCKED_KEY"\n'
    )
    role = f'[models.{model}]\nmodel = "locked/m"\n'
    deep = '[models.deep]\nmodel = "anthropic/claude-opus-5-6"\n'
    configure(locked, role, deep, extra=f'reviewers = [{{focus = "a", model = "{model}"}}]\n')
    assert start("--model", "deep") == 2
    assert executed == []
    assert "its api_key_env, LOCKED_KEY, is not set" in capsys.readouterr().err


def test_the_budget_check_names_an_entry_that_names_a_role(
    configure: Configure, repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configure(_SMALL, _DEEP, extra='reviewers = [{focus = "a", model = "small"}, {focus = "b"}]\n')
    assert preflight.budget_preflight(_load(repo)) is None
    said = capsys.readouterr().err
    assert "'chatgpt/gpt-6.1-terra' (reviewer a, small)" in said
    assert "reviewer b" not in said  # it brings no route beside its role's


def test_distinct_models_of_two_roles_meet_the_quorum(
    configure: Configure, repo: pathlib.Path
) -> None:
    def roster(second: str) -> str:
        entries = f'{{focus = "a", model = "small"}}, {{focus = "b", model = "{second}"}}'
        return f'block_on = "model_quorum"\nreviewers = [{entries}]\n'

    configure(_SMALL, _DEEP, extra=roster("deep"))
    assert _load(repo).review.block_on == "model_quorum"
    configure(_SMALL, _DEEP, extra=roster("chatgpt/gpt-6.1-terra"))
    with pytest.raises(validation.ConfigError, match=r"needs >= 2 distinct .* resolved 1"):
        _load(repo)


def test_a_temperature_an_entrys_provider_cannot_take_names_the_roles_key(
    configure: Configure, repo: pathlib.Path
) -> None:
    """The entry's own effort turns on thinking, which its role's temperature does not allow."""
    small = '[models.small]\nmodel = "claude/m"\neffort = "off"\ntemperature = 0.5\n'
    claude = '[providers.claude]\nbackend = "anthropic"\n'
    configure(claude, small, extra='reviewers = [{focus = "a", model = "small"}]\n')
    assert _roster(_load(repo)) == [("claude/m", "off", 0.5)]
    entry = '{focus = "a", model = "small", effort = "high"}'
    configure(claude, small, extra=f"reviewers = [{entry}]\n")
    said = r"models\.small\.temperature = 0\.5 reaches review\.reviewers\.0 on backend"
    with pytest.raises(validation.ConfigError, match=said):
        _load(repo)


def test_a_word_that_names_no_role_is_refused_with_the_roles(
    configure: Configure, repo: pathlib.Path
) -> None:
    configure(_SMALL, _DEEP, extra='reviewers = [{focus = "a", model = "tiny"}]\n')
    with pytest.raises(validation.ConfigError) as refused:
        _load(repo)
    assert f"review.reviewers.0.model: {_UNKNOWN}" in str(refused.value)
    # A part of a config decides nothing: another part can hold the role.
    part = {"review": {"reviewers": [{"focus": "a", "model": "tiny"}]}}
    assert config_model.Config.model_validate(part, context=validation.PART).review.reviewers


def test_config_fix_keeps_a_roster_whose_role_another_file_holds(
    configure: Configure, repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It checks each part alone. One entry of a list is no key, so it drops no roster either."""
    configure(_SMALL, _DEEP)
    path = paths.repo_config_path(repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    for model, code in (("small", 0), ("tiny", 2)):
        text = f'[[review.reviewers]]\nfocus = "a"\nmodel = "{model}"\n'
        path.write_text(text, encoding="utf-8")
        assert cli("config", "fix") == code
        assert path.read_text(encoding="utf-8") == text
    assert f"review.reviewers.0.model: {_UNKNOWN}" in capsys.readouterr().err


def test_a_presets_reviewers_name_a_role_the_same_preset_adds(
    configure: Configure, repo: pathlib.Path
) -> None:
    """The role can come from another file or from the preset, so no part of a config decides."""
    entry = 'reviewers = [{focus = "a", model = "tiny"}]\n'
    team = f"[presets.team.review]\n{entry}"
    tiny = '[presets.team.models.tiny]\nmodel = "chatgpt/gpt-6.1-terra-mini"\neffort = "low"\n'
    configure(_SMALL, _DEEP, extra=team + tiny)
    assert _roster(_load(repo, preset="team")) == [("chatgpt/gpt-6.1-terra-mini", "low", None)]
    configure(_SMALL, _DEEP, extra=team)
    with pytest.raises(validation.ConfigError) as refused:
        _load(repo, preset="team")
    assert f"review.reviewers.0.model: {_UNKNOWN}" in str(refused.value)


@pytest.mark.parametrize("to_repo", [False, True])
def test_config_set_takes_a_reviewer_that_names_a_role_of_another_file(
    configure: Configure, repo: pathlib.Path, to_repo: bool
) -> None:
    configure(_SMALL, _DEEP)
    key = "review.reviewers"
    assert (
        write.set_config_value(repo, key, '[{focus="a", model="small"}]', to_repo=to_repo) is None
    )
    assert _roster(_load(repo))[0][0] == "chatgpt/gpt-6.1-terra"
    refusal = write.set_config_value(repo, key, '[{focus="a", model="tiny"}]', to_repo=to_repo)
    assert refusal is not None and f"review.reviewers.0.model: {_UNKNOWN}" in refusal
    malformed = write.set_config_value(repo, key, '[{focus="a", model="p/"}]', to_repo=to_repo)
    assert malformed is not None and "provider/model" in malformed


@pytest.mark.parametrize(
    ("selector", "asked"),
    [
        ("small", ("gpt-6.1-terra", "low", 0.5)),
        ("chatgpt/small", ("small", "medium", 0.1)),
        ("", ("claude-critic", "medium", 0.1)),
    ],
)
def test_sessions_review_runs_as_a_selector(
    configure: Configure,
    calls: list[dict[str, Any]],
    selector: str,
    asked: tuple[str, str, float],
) -> None:
    """The flag took a provider/model alone."""
    configure(_SMALL, _DEEP, _REVIEWER)
    assert start() == 0
    calls.clear()
    assert cli("sessions", "review", "s-AAAAAA", *(("--model", selector) if selector else ())) == 0
    (call,) = calls
    assert (call["model"], call["reasoning"]["effort"], call["temperature"]) == asked


@pytest.mark.parametrize(
    ("selector", "refusal"),
    [
        ("tiny", _UNKNOWN),
        ("high:small", "'high:small': --model takes a role or provider/model"),
        ("nope/m", "'nope/m': unknown provider 'nope' (configured providers: anthropic, chatgpt)."),
    ],
)
def test_sessions_review_refuses_a_selector_as_run_does(
    configure: Configure,
    calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    selector: str,
    refusal: str,
) -> None:
    """`sessions review` has no `--effort`, so its refusal of an effort names none."""
    configure(_SMALL, _DEEP)
    assert start() == 0
    calls.clear()
    capsys.readouterr()
    assert cli("sessions", "review", "s-AAAAAA", "--model", selector) == 2
    said = capsys.readouterr().err.strip().splitlines()[-1]
    assert said.removeprefix("[agent6] ").removeprefix("ERROR: ") == refusal
    assert calls == []


def test_the_flag_completes_every_role_then_every_model(
    configure: Configure, repo: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configure(_SMALL, _DEEP)
    sub: Any = parser.build_parser()
    for name in ("sessions", "review"):
        group = next(a for a in sub._actions if isinstance(a, argparse._SubParsersAction))
        sub = group.choices[name]
    flag = next(a for a in sub._actions if "--model" in a.option_strings)
    offered = flag.completer("")
    assert offered == choices.selector_choices(_load(repo))
    assert offered[:7] == _ROLES.split(", ")
    with pytest.raises(SystemExit):
        cli("sessions", "review", "--help")
    said = " ".join(capsys.readouterr().out.split())
    assert "--model SELECTOR Review as SELECTOR, over every config file. A role name takes" in said
    assert "PROVIDER/MODEL takes that model with the reviewer role's settings." in said


def test_a_judge_named_as_a_model_runs_as_a_reviewer(
    configure: Configure, repo: pathlib.Path
) -> None:
    """It took the worker's effort and temperature, though a judge is a reviewer."""
    worker = '[models.worker]\neffort = "max"\ntemperature = 0.9\n'
    configure(_SMALL, _DEEP, _REVIEWER, worker)
    _edit("judges = []", 'judges = ["chatgpt/x", "small", "worker", "2"]')
    cfg = _load(repo)
    judges = rank.configured_judges(cfg, log=pytest.fail)
    found = [(j.settings.route.spec, j.settings.effort, j.settings.temperature) for j in judges]
    critic = ("anthropic/claude-critic", "medium", 0.1)
    assert found == [
        ("chatgpt/x", "medium", 0.1),
        ("chatgpt/gpt-6.1-terra", "low", 0.5),
        ("anthropic/claude-base", "max", 0.9),
        critic,
        critic,
    ]
    tasks = rank.judge_tasks(
        judges,
        [child_records.CandidateBrief(f"a-{i}", "t", "", "passed", None) for i in range(2)],
        base="",
        max_turns=1,
        tools=None,
    )
    roles = [children.driver_role(cfg, task) for task in tasks]
    assert roles == ["reviewer", "small", "worker", "reviewer", "reviewer"]
    # A child of `--parallel` on the same model keeps the worker's other keys.
    attempt = cfg.child_settings("chatgpt/x")
    assert attempt is not None and (attempt.effort, attempt.temperature) == ("max", 0.9)
    assert children.driver_role(cfg, child_records.ChildTask("t", "chatgpt/x")) == "worker"


def test_the_check_of_a_judge_names_the_reviewers_temperature(
    configure: Configure, repo: pathlib.Path
) -> None:
    plan = '[providers.plan]\nbackend = "chatgpt"\n'
    worker = "[models.worker]\ntemperature = 0.9\n"
    configure(plan, worker)
    _edit("judges = []", 'judges = ["plan/x"]')
    assert rank.configured_judges(_load(repo), log=pytest.fail)[0].settings.temperature is None
    configure(plan, _REVIEWER)
    _edit("judges = []", 'judges = ["plan/x"]')
    said = r"  - harness\.parallel\.judges: models\.reviewer\.temperature = 0\.1 reaches plan/x"
    with pytest.raises(validation.ConfigError, match=said):
        _load(repo)


def test_every_reader_of_an_entry_knows_its_role(configure: Configure, repo: pathlib.Path) -> None:
    """One function resolves an entry; the start's key check asks it for the roster's providers."""
    small = '[models.small]\nmodel = "chatgpt/m"\n'
    configure(small, extra='reviewers = [{focus = "a", model = "small"}]\n')
    cfg = _load(repo)
    (entry,) = cfg.review.reviewers
    found = cfg.models.resolve_reviewer(entry)
    assert found is not None and (found.provider, found.model) == ("chatgpt", "m")
    assert session_setup.check_provider_keys(cfg) is None
    driven = cfg.with_session_driver("worker", kinds.SessionDriver("small"))
    assert driven.models.resolve_reviewer(entry) == found
