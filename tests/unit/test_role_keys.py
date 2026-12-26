# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""The seven harness keys a role holds: their old paths, who inherits them, who reads them."""

from __future__ import annotations

import functools
import json
import pathlib
import tomllib
from typing import Any
from unittest import mock

import pytest

from agent6 import kinds, paths
from agent6.config import harness_config, layer, layer_data, validation
from agent6.config import model as config_model
from agent6.graph import curator
from agent6.harness import (
    driver_parts,
    loop,
    loop_advice,
    loop_conversation,
    loop_prepare,
    loop_state,
    run_chain,
)
from agent6.sessions import layout
from agent6.ui.cli import entry
from agent6.ui.web import actions
from agent6.viewmodel import config_view

# Each key's old path, its default, and three values off it: `default`'s, `worker`'s, `planner`'s.
_KEYS: dict[str, tuple[str, object, tuple[object, object, object]]] = {
    "verify": ("harness.verify.when", "never", ("turn", "finish", "turn")),
    "decompose": ("harness.prompt.decompose", "off", ("on", "off", "on")),
    "task_checkoff": ("compaction.task_checkoff", True, (False, True, False)),
    "settled_notice_after_turns": ("harness.settled_notice_after_turns", 0, (4, 5, 6)),
    "stagnation_notice_after_s": ("harness.stagnation_notice_after_s", 0.0, (4.0, 5.0, 6.0)),
    "task_finish_retries": ("harness.task_finish_retries", 3, (4, 5, 6)),
    "task_stuck_notice_after_turns": ("harness.task_stuck_notice_after_turns", 0, (4, 5, 6)),
}
# The three idle notices: what `agent6 config show --descriptions` says of each.
_NOTICE_DESCRIPTIONS = {
    "settled_notice_after_turns": (
        "Idle turns after an edit or a passing verify before one reminder to finish per idle "
        "streak; `0`, the default: off"
    ),
    "stagnation_notice_after_s": (
        "Seconds from the first turn after the start gate with no edit or verify before the "
        "model gets one notice against a recall spiral (few calls, long reasoning); `0`, the "
        "default: off; waits for the operator, a child or a background command do not count"
    ),
    "task_stuck_notice_after_turns": (
        "Turns between reminders to split or conclude the current task, up to three reminders "
        "per task; `0`, the default: off"
    ),
}
_MOVED = {old: f"models.default.{key}" for key, (old, _, _) in _KEYS.items()} | {
    "harness.verify_when": "models.default.verify"
}


def _global(text: str) -> pathlib.Path:
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _config(**roles: dict[str, object]) -> config_model.Config:
    return config_model.Config.model_validate({"models": roles})


@pytest.mark.parametrize("old", _MOVED)
def test_an_old_path_is_refused_with_its_new_one(tmp_path: pathlib.Path, old: str) -> None:
    """The refusal is one whole line a key, for a file loaded alone and for a layer."""
    table, _, leaf = old.rpartition(".")
    text = f'[{table}]\n{leaf} = "x"\n'
    alone = tmp_path / "alone.toml"
    alone.write_text(text)
    line = f"  - {old}: moved config key; use {_MOVED[old]} (type=extra_forbidden)"
    with pytest.raises(validation.ConfigError) as caught:
        config_model.load_config(alone)
    assert str(caught.value) == f"Config validation failed: {alone}\n{line}"
    path = _global(text)
    with pytest.raises(validation.ConfigError) as caught:
        layer.load_effective(tmp_path)
    assert str(caught.value) == (
        f"Config validation failed: (merged config layers)\n{line}\n"
        f"    set in the global config: {path}\n    fix: agent6 config fix"
    )


@pytest.mark.parametrize("key", _KEYS)
def test_a_role_takes_an_unset_key_from_default_then_its_own_default(key: str) -> None:
    """Never from the worker, and with no route anywhere."""
    _, unset, (base, worker, planner) = _KEYS[key]
    bare = config_model.Config().models
    assert {getattr(bare.effective(role), key) for role in bare.roles} == {unset}
    inherited = _config(default={key: base}).models
    assert {getattr(inherited.effective(role), key) for role in inherited.roles} == {base}
    own = _config(default={key: base}, worker={key: worker}, planner={key: planner}).models
    assert getattr(own.effective("worker"), key) == worker
    assert getattr(own.effective("planner"), key) == planner
    assert getattr(own.effective("reviewer"), key) == base
    alone = _config(worker={key: base}).models
    assert getattr(alone.effective("helper"), key) == unset


@pytest.mark.parametrize("key", _NOTICE_DESCRIPTIONS)
def test_an_idle_notice_is_off_by_default_and_its_description_says_so(key: str) -> None:
    """The role table and a child's record both hold 0, and the description names the default."""
    field = harness_config.RoleModel.model_fields[key]
    assert field.default == 0
    assert field.description == _NOTICE_DESCRIPTIONS[key]
    assert getattr(kinds.ModelSettings(kinds.ModelRoute("p", "m")), key) == 0


def test_a_key_needs_no_model_and_a_role_without_one_has_no_route() -> None:
    models = _config(default={"verify": "finish"}).models
    assert models.effective("worker").verify == "finish"
    assert models.effective("worker").model == ""
    assert models.resolve("worker") is None
    assert models.configured() == {}


def _harness(cfg: config_model.Config, mode: kinds.LoopMode, tmp_path: pathlib.Path) -> Any:
    return loop.Harness(
        build_parts=functools.partial(
            driver_parts.assemble,
            chain=run_chain.RunChain(tmp_path),
            config=cfg,
            provider=mock.MagicMock(),
        ),
        dispatcher=mock.MagicMock(last_verification=None, execution_id="e", verify_withheld=False),
        logger=lambda _message: None,
        curator=curator.GraphCurator(layout.SessionLayout(tmp_path / "state", "s")),
        mode=mode,
    )


@pytest.mark.parametrize(
    ("mode", "role"), [("run", "worker"), ("ask", "worker"), ("plan", "planner")]
)
@pytest.mark.parametrize("own", [True, False])
def test_a_session_reads_the_keys_of_the_role_it_runs(
    tmp_path: pathlib.Path, mode: kinds.LoopMode, role: str, own: bool
) -> None:
    """A worker reads `models.default`'s key unless `models.worker` sets one; a planner its own."""
    tables: dict[str, dict[str, object]] = {"default": {}, "worker": {}, "planner": {}}
    for key, (_, _, values) in _KEYS.items():
        for table, value in zip(tables.values(), values, strict=True):
            table[key] = value
    want = tables[role if own else "default"]
    cfg = _config(**tables if own else {"default": tables["default"]})
    harness = _harness(cfg, mode, tmp_path)
    state = loop_state.LoopState(original_task="t", tool_calls=0)
    ctx = loop_advice.turn_context(harness, state, turn=1, execution_start=1)
    assert ctx.verify == harness.parts.gate.when == want["verify"]
    for key in ("settled_notice_after_turns", "stagnation_notice_after_s", "task_finish_retries"):
        assert getattr(ctx, key) == want[key]
    context = loop_prepare.compaction_context(harness, loop_conversation.Conversation(), state, [])
    assert (context.curator is not None) is want["task_checkoff"]
    # The banner and the reminder are a run's; both read the same resolved role.
    assert harness.parts.driver.decompose == want["decompose"]
    assert (
        harness.parts.driver.task_stuck_notice_after_turns == want["task_stuck_notice_after_turns"]
    )


def test_config_set_and_the_web_form_write_a_role_key(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    path = _global('[models.worker]\neffort = "low"\n')
    assert entry.main(["config", "set", "models.worker.verify", "finish"]) == 0
    assert tomllib.loads(path.read_text()) == {
        "models": {"worker": {"effort": "low", "verify": "finish"}}
    }
    assert "Set models.worker.verify" in capsys.readouterr().out
    ok, message = actions.set_config(tmp_path, "models.worker.verify", "turn", repo=True)
    assert ok, message
    assert tomllib.loads(paths.repo_config_path(tmp_path).read_text()) == {
        "models": {"worker": {"verify": "turn"}}
    }
    ok, message = actions.set_config(tmp_path, "models.worker.verify", "sometimes", repo=True)
    assert not ok and "models.worker.verify" in message
    loaded = layer.load_effective(tmp_path)
    assert loaded.config.models.effective("worker").verify == "turn"


def test_config_show_prints_every_field_of_every_role_without_a_model(
    tmp_path: pathlib.Path,
) -> None:
    """A role without a route read `(unset)`, so no surface named the keys it runs with."""
    fields = {
        name for name, field in harness_config.RoleModel.model_fields.items() if not field.exclude
    }
    assert fields == {"model", "effort", "temperature", *_KEYS}

    def shown() -> dict[str, Any]:
        effective = layer.load_effective(tmp_path)
        rows = json.loads(config_view.render_show(effective, as_json=True))
        return {key: row for key, row in rows.items() if key.startswith("models.")}

    bare = shown()
    assert set(bare) == {f"models.{role}.{name}" for role in kinds.BUILTIN_ROLES for name in fields}
    assert {row["source"] for row in bare.values()} == {"default"}
    assert (bare["models.helper.model"]["value"], bare["models.helper.verify"]["value"]) == (
        "",
        "never",
    )

    path = _global('[models.default]\nverify = "finish"\n[models.small]\neffort = "low"\n')
    held = shown()
    assert {held[f"models.{role}.verify"]["value"] for role in (*kinds.BUILTIN_ROLES, "small")} == {
        "finish"
    }
    worker = held["models.worker.verify"]
    assert (worker["source"], worker["source_key"]) == ("global", "models.default.verify")
    assert worker["source_label"] == "models.default.verify (global)"
    assert held["models.small.model"]["value"] == ""
    assert path.is_file()


def test_config_show_cuts_no_built_in_key(tmp_path: pathlib.Path) -> None:
    """A role's longest keys ended in an ellipsis, which no grep finds and no `config set` takes."""
    effective = layer.load_effective(tmp_path)
    shown = [line.split(" ")[0] for line in config_view.render_show(effective).splitlines()]
    assert set(layer_data.config_leaves(effective.config)) <= set(shown)


def test_a_written_config_keeps_a_role_s_value_that_is_the_default(tmp_path: pathlib.Path) -> None:
    """Dropped as a default, the worker's `auto` and `never` became `models.default`'s values."""
    cfg = _config(
        default={"model": "p/m", "effort": "high", "verify": "finish"},
        worker={"effort": "auto", "verify": "never"},
    )
    path = tmp_path / "written.toml"
    path.write_text(layer.materialize(cfg, explicit_leaves=frozenset()))
    worker = config_model.load_config(path).models.effective("worker")
    assert (worker.effort, worker.verify) == ("auto", "never")
    leaves = layer_data.config_leaves(cfg)
    assert (leaves["models.worker.effort"], leaves["models.helper.effort"]) == ("auto", "high")
