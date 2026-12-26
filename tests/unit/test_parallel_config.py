# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The `[harness.parallel]` and `[git.worktree]` config tables: defaults and repo overrides."""

from __future__ import annotations

import pathlib
import tomllib

import pytest

from agent6 import child_records, directive, kinds, paths
from agent6.app import confine, worktrees
from agent6.config import harness_config, layer, validation, write
from agent6.config import model as config_model
from agent6.ui.cli import entry


def _write_repo_config(repo: pathlib.Path, toml: str) -> None:
    p = paths.repo_config_path(repo)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(toml, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    r = tmp_path / "repo"
    r.mkdir()
    return r


def test_parallel_and_workspace_defaults() -> None:
    cfg = config_model.Config()
    assert cfg.harness.parallel.tool is True
    assert cfg.harness.parallel.max_children == 4
    assert cfg.git.worktree.base_dir == "auto"


def test_parallel_max_children_bounds() -> None:
    with pytest.raises(ValueError):
        harness_config.ParallelConfig(max_children=0)  # pyrefly: ignore[bad-argument-type]
    with pytest.raises(ValueError):
        harness_config.ParallelConfig(max_children=1025)  # pyrefly: ignore[bad-argument-type]
    assert harness_config.ParallelConfig(max_children=1024).max_children == 1024


@pytest.mark.parametrize(
    "judges", [["512", "513"], ["1023", "worker", "reviewer"], ["helper"] * 1025]
)
def test_judge_limit_counts_the_whole_roster(judges: list[str]) -> None:
    """Counts and names share one limit, even when a role has no route."""
    with pytest.raises(validation.ConfigError, match=r"harness.parallel.judges.*1025.*1024"):
        config_model.validate_config(
            {"harness": {"parallel": {"max_children": 3, "judges": judges}}}
        )


def test_judge_validation_checks_routes_without_building_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit route after a count is checked without expanding the count."""

    def refuse_expansion(spec: str, *, limit: int) -> list[str | None]:
        pytest.fail(f"config validation expanded {spec!r} with limit {limit}")

    monkeypatch.setattr(directive, "parse_spec", refuse_expansion)
    with pytest.raises(
        validation.ConfigError, match=r"harness.parallel.judges.*unknown provider 'absent'"
    ):
        config_model.validate_config({"harness": {"parallel": {"judges": [" 2 ", "absent/model"]}}})


def test_parallel_and_workspace_override_via_repo_config(repo: pathlib.Path) -> None:
    _write_repo_config(
        repo, '[harness.parallel]\nmax_children = 8\n[git.worktree]\nbase_dir = "/tmp/children"\n'
    )
    cfg = layer.load_effective(repo).config
    assert cfg.harness.parallel.max_children == 8
    assert cfg.git.worktree.base_dir == "/tmp/children"


@pytest.mark.parametrize("word", ["auto", "on"])
def test_child_config_carries_the_protect_git_word(repo: pathlib.Path, word: str) -> None:
    """A child under `partial` degrades `auto` and refuses `on`, as the origin run would."""
    toml = '[sandbox]\nisolation = "partial"\n'
    if word == "on":
        toml += "protect_git = 'on'\n"
    _write_repo_config(repo, toml)
    origin = layer.load_effective(repo)
    spec = child_records.ChildSpec(
        number=1,
        session_id="fan-l1",
        worktree=repo.parent / "children" / "child-1",
        settings=None,
    )

    config_path = worktrees.write_child_config(
        origin.config,
        spec,
        explicit_leaves=origin.explicit_leaves,
        into=spec.worktree.parent / "launch",
    )
    child = layer.load_effective(spec.worktree, explicit_paths=(config_path,))

    assert child.config.sandbox.isolation == "partial"
    assert child.config.sandbox.protect_git == word
    assert ("sandbox.protect_git" in child.explicit_leaves) is (word == "on")
    assert "sandbox.home" not in child.explicit_leaves
    refusal = confine.check_protect_git_support(child.config, "partial", spec.worktree)
    if word == "on":
        assert refusal is not None and "requires sandbox.isolation = 'full'" in refusal
    else:
        assert refusal is None


def test_child_config_keeps_an_explicit_reset_to_default(repo: pathlib.Path) -> None:
    """A repo's reset to default beats the global value when a child reloads it."""
    global_path = paths.global_config_path()
    global_path.parent.mkdir(parents=True, exist_ok=True)
    global_path.write_text("[sandbox]\nprotect_git = 'off'\n", encoding="utf-8")
    _write_repo_config(repo, "[sandbox]\nprotect_git = 'on'\n")
    origin = layer.load_effective(repo)
    spec = child_records.ChildSpec(
        number=1,
        session_id="fan-l1",
        worktree=repo.parent / "children" / "child-1",
        settings=None,
    )

    config_path = worktrees.write_child_config(
        origin.config,
        spec,
        explicit_leaves=origin.explicit_leaves,
        into=spec.worktree.parent / "launch",
    )
    written = tomllib.loads(config_path.read_text(encoding="utf-8"))
    child = layer.load_effective(spec.worktree, explicit_paths=(config_path,))

    assert written["sandbox"]["protect_git"] == "on"
    assert child.config.sandbox.protect_git == "on"
    assert child.sources["sandbox.protect_git"] == f"flag ({config_path})"


def test_child_config_keeps_worker_route_and_budget_override(repo: pathlib.Path) -> None:
    """Child routing and post-load budget changes survive a child config reload."""
    _write_repo_config(
        repo,
        '[providers.p]\nbackend = "openai"\nbase_url = "https://p.example/v1"\n'
        '[models.worker]\nmodel = "p/origin-model"\n',
    )
    origin = layer.load_effective(repo)
    cfg = origin.config.with_budget_overrides(max_usd=3.5)
    spec = child_records.ChildSpec(
        number=1,
        session_id="fan-l1",
        worktree=repo.parent / "children" / "child-1",
        settings=kinds.ModelSettings(kinds.ModelRoute("p", "child-model")),
    )

    config_path = worktrees.write_child_config(
        cfg, spec, explicit_leaves=origin.explicit_leaves, into=spec.worktree.parent / "launch"
    )
    written = tomllib.loads(config_path.read_text(encoding="utf-8"))
    child = layer.load_effective(spec.worktree, explicit_paths=(config_path,))

    assert written["models"]["worker"]["model"] == "p/origin-model"
    assert written["budget"]["max_usd"] == 3.5
    assert child.config.role_settings("worker") == cfg.role_settings("worker")
    assert child.config.budget.max_usd == 3.5


_JUDGES = (
    '[providers.p]\nbackend = "openai"\nbase_url = "http://localhost:1/v1"\n'
    '[models.default]\nmodel = "p/base"\n'
)


def _write_global_config(toml: str) -> pathlib.Path:
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(toml, encoding="utf-8")
    return path


@pytest.mark.parametrize("judge", ["small", "p/second"])
@pytest.mark.parametrize("key", ["harness.parallel.judges", "presets.x.harness.parallel.judges"])
def test_config_set_takes_a_judge_another_table_holds(
    repo: pathlib.Path, judge: str, key: str
) -> None:
    """Checked alone, the value had no `[models]` or `[providers]` to name, so each was refused."""
    path = _write_global_config(_JUDGES + '[models.small]\nmodel = "p/tiny"\n')
    assert write.set_config_value(repo, key, f'["{judge}"]') is None
    held = tomllib.loads(path.read_text(encoding="utf-8"))
    assert (held["presets"]["x"] if "presets" in held else held)["harness"]["parallel"] == {
        "judges": [judge]
    }


def test_config_set_refuses_an_unknown_judge_with_the_configs_own_roles(
    repo: pathlib.Path,
) -> None:
    """The refusal listed the five built-in roles and no provider, whatever the config held."""
    path = _write_global_config(_JUDGES + '[models.small]\nmodel = "p/tiny"\n')
    before = path.read_text(encoding="utf-8")
    assert write.set_config_value(repo, "harness.parallel.judges", '["smal"]') == (
        "Config validation failed: (merged config layers)\n  - harness.parallel.judges:"
        ' harness.parallel.judges: "smal": no such role (roles: default, helper, planner,'
        " reviewer, small, worker); name a model as provider/model (configured providers: p)"
    )
    # What the value alone shows is refused at its key, even where a higher layer masks it.
    _write_repo_config(repo, '[harness.parallel]\njudges = ["worker"]\n')
    for value, why in (
        (
            '[""]',
            "a judge is a role, a `provider/model` or a positive count; one entry is blank",
        ),
        ('["0"]', "harness.parallel.judges: parallel child count must be >= 1"),
    ):
        refusal = write.set_config_value(repo, "harness.parallel.judges", value)
        assert refusal == f"harness.parallel.judges: {why}"
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    "toml",
    [
        '[models.small]\nmodel = "p/tiny"\n[presets.x.harness.parallel]\njudges = ["small"]\n',
        '[presets.x.harness.parallel]\njudges = ["p/second"]\n',
        '[agent6]\npreset = "x"\n[harness.parallel]\njudges = ["small"]\n'
        '[presets.x.models.small]\nmodel = "p/tiny"\n',
    ],
    ids=["role-outside-the-preset", "provider-outside-the-preset", "role-in-the-preset"],
)
def test_config_fix_keeps_a_judge_another_table_holds(
    repo: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    toml: str,
) -> None:
    """On a config that loads, `config fix` deleted the judge: it checks each part alone."""
    monkeypatch.chdir(repo)
    path = _write_global_config(_JUDGES + toml)
    layer.load_effective(repo)
    assert entry.main(["config", "fix"]) == 0
    assert capsys.readouterr().out == "Config is valid; nothing to fix.\n"
    assert path.read_text(encoding="utf-8") == _JUDGES + toml


def test_config_fix_drops_a_judge_nothing_holds(
    repo: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(repo)
    path = _write_global_config(_JUDGES + '[harness.parallel]\njudges = ["smal"]\n')
    assert entry.main(["config", "fix"]) == 0
    assert "judges" not in path.read_text(encoding="utf-8")
    layer.load_effective(repo)
