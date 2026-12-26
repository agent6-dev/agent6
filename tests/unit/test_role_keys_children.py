# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A child runs with its own role's harness keys: from its selector, across a continuation."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import subprocess
import sys
import tomllib
from typing import Any

import pytest

from agent6 import child_records, kinds, paths
from agent6.app import role_providers, worktrees
from agent6.app.session import setup as session_setup
from agent6.config import harness_config, layer
from agent6.config import model as config_model
from agent6.harness import toolset
from agent6.sessions import child_dispatch
from agent6.ui.cli import entry
from agent6.viewmodel import execution_settings
from tests import child_env, launch_env
from tests.unit import test_children_cli as cli

_OFF: dict[str, Any] = {
    "verify": "finish",
    "decompose": "on",
    "task_checkoff": False,
    "settled_notice_after_turns": 5,
    "stagnation_notice_after_s": 60.0,
    "task_finish_retries": 1,
    "task_stuck_notice_after_turns": 7,
}
_PROVIDERS = {"p": {"backend": "openai", "base_url": "http://localhost:1/v1"}}


def _cfg(**roles: dict[str, Any]) -> config_model.Config:
    default = {"model": "p/m"} | roles.pop("default", {})
    return config_model.Config.model_validate(
        {"providers": _PROVIDERS, "models": {"default": default, **roles}}
    )


def _keys(settings: kinds.ModelSettings | None) -> dict[str, Any]:
    assert settings is not None
    held = dataclasses.asdict(settings)
    return {key: held[key] for key in _OFF}


def test_a_child_record_s_keys_default_as_the_config_s_do() -> None:
    """An older record, without the keys, runs with the values the schema documents."""
    bare = kinds.ModelSettings(kinds.ModelRoute("p", "m"))
    assert _keys(bare) == {key: getattr(harness_config.RoleModel(), key) for key in _OFF}
    names = {f.name for f in dataclasses.fields(kinds.ModelSettings)} - {"route"}
    schema = set(harness_config.RoleModel.model_fields) - {"provider", "model"}
    assert names == schema


def test_a_selector_takes_its_role_s_keys_and_a_route_the_worker_s() -> None:
    planner = {**_OFF, "verify": "turn"}
    cfg = _cfg(worker=_OFF, planner=planner, small={"model": "p/tiny", "effort": "low"})
    unset = _keys(harness_config.RoleModel().settings)
    assert _keys(cfg.child_settings("small")) == unset
    assert _keys(cfg.child_settings("planner")) == planner
    assert _keys(cfg.child_settings("p/other")) == _OFF
    small, route = cfg.child_settings("small"), cfg.child_settings("p/other")
    assert small is not None and route is not None
    assert cfg.child_settings("high:p/other") == dataclasses.replace(route, effort="high")
    assert cfg.child_settings("max:small") == dataclasses.replace(small, effort="max")
    assert cfg.child_settings("") is None
    # A route needs no route of the worker's to take its keys.
    bare = config_model.Config.model_validate(
        {"providers": _PROVIDERS, "models": {"worker": {"verify": "finish"}}}
    )
    assert _keys(bare.child_settings("p/other"))["verify"] == "finish"


def test_a_role_s_line_lists_its_keys_off_their_defaults() -> None:
    """The model reads what a child on the role runs with, whichever table set it."""
    cfg = _cfg(
        default={"effort": "low", "decompose": "on"},
        small={"model": "p/tiny", "temperature": 0.3, "verify": "finish"},
        worker={**_OFF, "decompose": "off", "stagnation_notice_after_s": 2.5},
        planner={"decompose": "off"},
    )
    text = toolset.parallel_description(cfg)
    lines = dict(
        line.split(": ", 1) for line in text.split(" Roles: ")[1].split(". ")[0].split("; ")
    )
    assert lines["small"] == (
        "p/tiny, effort low, temperature 0.3 (effort from default), decompose on, verify finish"
    )
    unset = "effort low, temperature the provider's default"
    assert lines["default"] == f"p/m, {unset}, decompose on"
    assert lines["helper"] == f"p/m, {unset} (as default), decompose on"
    assert lines["planner"] == f"p/m, {unset} (as default)"
    assert lines["worker"] == (
        f"p/m, {unset} (as default), settled_notice_after_turns 5, stagnation_notice_after_s 2.5,"
        " task_checkoff false, task_finish_retries 1, task_stuck_notice_after_turns 7,"
        " verify finish"
    )


def test_a_review_panel_s_children_carry_the_reviewer_role_s_keys() -> None:
    cfg = _cfg(reviewer=_OFF)
    panel = cfg.model_copy(
        update={
            "review": cfg.review.model_copy(
                update={
                    "reviewers": (
                        harness_config.ReviewerConfig(focus="a", model="p/other", effort="low"),
                        harness_config.ReviewerConfig(focus="b"),
                    )
                }
            )
        }
    )
    pinned, plain = role_providers.resolve_reviewers(panel)
    assert _keys(pinned.settings) == _keys(plain.settings) == _OFF
    assert (pinned.settings.route.spec, pinned.settings.effort) == ("p/other", "low")
    assert plain.settings == cfg.role_settings("reviewer")


@pytest.fixture
def spec(tmp_path: pathlib.Path) -> child_records.ChildSpec:
    return child_records.ChildSpec(1, "fan-l1", tmp_path / "child-1", settings=None)


def test_a_child_runs_with_the_settings_its_launch_file_holds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, spec: child_records.ChildSpec
) -> None:
    """The child applies them to its worker, and a surface names the parent as their source."""
    cfg = _cfg(small={"model": "p/tiny", **_OFF})
    written = worktrees.write_child_config(
        cfg, spec, explicit_leaves=frozenset(), into=tmp_path / "launch"
    )
    launch = launch_env.mark_child(
        monkeypatch, written.parent, config=written, settings=cfg.child_settings("small")
    )
    saved = json.loads(launch.read_text())["settings"]
    assert {key: saved[key] for key in _OFF} == _OFF
    loaded = session_setup.load_session_config(spec.worktree, (written,), mode="run")
    models = loaded.config.models
    assert _keys(models.effective("worker").settings) == _OFF
    assert models.effective("helper").verify == "never"
    rows = {row.key: row for row in execution_settings.observations(loaded.config, loaded)}
    for key, value in (_OFF | {"model": "p/tiny"}).items():
        row = rows[f"models.worker.{key}"]
        assert (row.value, row.source, row.file) == (value, "launch", None)


def test_a_snapshot_carries_each_role_s_resolved_keys_and_only_the_route_in_default(
    tmp_path: pathlib.Path, spec: child_records.ChildSpec
) -> None:
    """The child's judges and its own roles read them; nothing is left to inherit."""
    cfg = _cfg(default=_OFF, planner={"verify": "never"})
    written = worktrees.write_child_config(
        cfg, spec, explicit_leaves=frozenset(), into=tmp_path / "launch"
    )
    models = tomllib.loads(written.read_text())["models"]
    assert models["default"] == {"model": "p/m"}
    for role in ("helper", "reviewer", "worker"):
        assert {key: models[role][key] for key in _OFF} == _OFF
    assert models["planner"]["verify"] == "never"
    # A key no layer sets is written too, at the value the parent runs with.
    written = worktrees.write_child_config(
        _cfg(), spec, explicit_leaves=frozenset(), into=tmp_path / "unset"
    )
    unset = tomllib.loads(written.read_text())["models"]["worker"]
    assert {key: unset[key] for key in _OFF} == _keys(harness_config.RoleModel().settings)


@pytest.mark.parametrize("chosen", ["small", None])
def test_no_preset_the_child_selects_again_changes_its_keys(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: child_records.ChildSpec,
    chosen: str | None,
) -> None:
    """The global preset applies under the snapshot; its other keys still reach the child."""
    path = paths.global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '[agent6]\npreset = "strict"\n[presets.strict.models.default]\nverify = "turn"\n'
        '[presets.strict.models.worker]\nverify = "turn"\ndecompose = "on"\n'
        '[presets.strict.models.small]\nverify = "turn"\n'
        "[presets.strict.harness]\nmax_turns = 9\n"
    )
    cfg = _cfg(small={"verify": "finish"})  # the parent ran with `--preset none`
    written = worktrees.write_child_config(
        cfg, spec, explicit_leaves=frozenset(), into=tmp_path / "launch"
    )
    settings = cfg.child_settings(chosen) or cfg.role_settings("worker")
    launch_env.mark_child(monkeypatch, written.parent, config=written, settings=settings)
    loaded = session_setup.load_session_config(spec.worktree, (written,), mode="run")
    assert loaded.config.models.effective("worker").settings == settings
    assert (settings.verify, settings.decompose) == ("finish" if chosen else "never", "off")
    assert loaded.sources["harness.max_turns"] == "preset"


def _write(path: pathlib.Path, url: str, clones: pathlib.Path, **data: Any) -> None:
    """Write a parent's config: a gate its children never call themselves."""
    cfg = config_model.Config.model_validate(
        {
            "providers": {"p": {"backend": "openai", "base_url": url}},
            "sandbox": {"isolation": "none", "run_commands": "allow"},
            "harness": {"verify": {"command": ["test", "-f", "answer"]}},
            "review": {"when": "never"},
            "git": {"control": data.pop("control"), "worktree": {"base_dir": str(clones)}},
            **data,
        }
    )
    path.write_text(layer.materialize(cfg, explicit_leaves=frozenset()))


def _harness_gates(record: pathlib.Path) -> list[str]:
    rows = map(json.loads, (record / "logs.jsonl").read_text().splitlines())
    return [row["reason"] for row in rows if row["type"] == "verify.requested"]


def _edit(name: str) -> launch_env.Reply:
    return [("apply_edit", {"path": name, "old_string": "", "new_string": "done\n"})]


@pytest.mark.parametrize(
    ("spec_text", "roles", "gated"),
    [
        ("small", {"small": {"verify": "finish"}}, True),
        ("small", {"worker": {"verify": "finish"}, "small": {"model": "p/tiny"}}, False),
        ("p/tiny", {"worker": {"verify": "finish"}, "small": {"model": "p/tiny"}}, True),
        ("1", {"worker": {"verify": "finish"}, "small": {"model": "p/tiny"}}, True),
    ],
)
def test_a_child_s_gate_runs_at_its_finish_by_its_own_role(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    spec_text: str,
    roles: dict[str, Any],
    gated: bool,
) -> None:
    """The parent's `verify` decided it for every child, whatever role each ran."""
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        return [launch_env.FINISH] if cli._turn(body) else _edit("answer")

    with launch_env.scripted_provider(reply_for=reply) as (url, calls):
        config = tmp_path / "config.toml"
        models = {"default": {"model": "p/m"}, **roles}
        _write(config, url, tmp_path / "clones", control="agent6", models=models)
        argv = ["--config", str(config), "run", "--auto-approve", "--parallel", spec_text, "write"]
        entry.cli_main(argv)
    runs = paths.state_dir(repo) / "sessions" / "runs"
    (parent,) = [path for path in runs.iterdir() if (path / "dispatch").is_dir()]
    (record,) = child_dispatch.read_records(parent)
    (child,) = record.children
    assert _harness_gates(runs / child.session_id) == (["finish"] if gated else [])
    tiny = spec_text == "p/tiny" or (spec_text == "small" and "model" in roles["small"])
    assert {call["model"] for call in calls} == {"tiny" if tiny else "m"}
    capsys.readouterr()
    assert entry.cli_main(["sessions", "show", child.session_id, "--json"]) == 0
    (shown,) = json.loads(capsys.readouterr().out)["settings"]
    rows = {row["key"]: (row["value"], row["source"]) for row in shown["settings"]}
    assert rows.get("models.worker.verify") == (("finish", "launch") if gated else None)
    assert entry.cli_main(["sessions", "show", child.session_id]) == 0
    line = next(row for row in capsys.readouterr().out.splitlines() if "settings:" in row)
    # The line holds what fits: a second route in the roles takes the room of the last rows.
    assert ("models.worker.verify=finish" in line) is (gated and not tiny)


def test_a_continued_child_keeps_its_settings_after_the_config_changed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next execution of the child runs the gate its role had at dispatch."""
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    runs = paths.state_dir(repo) / "sessions" / "runs"
    child_script = [_edit("answer"), cli._commit(), [launch_env.FINISH]]
    child_script += [_edit("second"), cli._commit(), [launch_env.FINISH]]
    parent_calls = 0

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        nonlocal parent_calls
        if "PARENT:" not in cli._first_task(body):
            return child_script.pop(0) if child_script else [launch_env.FINISH]
        parent_calls += 1
        ids = cli._started(body)
        if not ids:
            return [("parallel", {"task": "CHILD: write", "spec": "small"})]
        if parent_calls == 1:  # the first call of the resumed parent
            return [("steer_child", {"id": ids[0], "text": "CHILD: write again"})]
        if parent_calls == 2 or '"running": true' in cli._text(body["messages"][-1]):
            return [("read_background", {"id": ids[0], "wait_s": 30})]
        return [launch_env.FINISH]

    with launch_env.scripted_provider(reply_for=reply) as (url, calls):
        config = tmp_path / "config.toml"
        small = {"model": "p/tiny", "verify": "finish", "task_finish_retries": 1}
        base = {"control": "model", "models": {"default": {"model": "p/m"}, "small": small}}
        _write(config, url, tmp_path / "clones", **base)
        agent6 = [str(pathlib.Path(sys.executable).with_name("agent6")), "--config", str(config)]
        task = ["run", "--auto-approve", "PARENT: send work"]
        subprocess.run([*agent6, *task], check=True, timeout=120)
        (parent,) = [path for path in runs.iterdir() if (path / "dispatch").is_dir()]
        (before,) = child_dispatch.read_records(parent)
        changed = {"default": {"model": "p/m"}, "small": {"model": "p/other"}}
        _write(config, url, tmp_path / "clones", control="model", models=changed)
        parent_calls = 0
        first_execution = len(calls)
        subprocess.run([*agent6, "resume", parent.name, "--steer", "go"], check=True, timeout=120)
    (after,) = child_dispatch.read_records(parent)
    (first,), (again,) = before.children, after.children
    assert again.continuation is not None and again.settings == first.settings
    assert again.settings is not None
    assert (again.settings.verify, again.settings.task_finish_retries) == ("finish", 1)
    assert "p/other" not in {call["model"] for call in calls[first_execution:]}
    assert _harness_gates(runs / again.session_id) == ["finish", "finish"]


@pytest.mark.parametrize("opening", [True, False])
def test_the_parent_s_own_gate_at_finish_covers_the_commits_it_merged(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, opening: bool
) -> None:
    """A child at `never` owes no verdict, so its work merges; the parent's gate then judges it.

    Only the child writes `answer`, the file the gate looks for.
    """
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        if "PARENT:" not in cli._first_task(body):
            return [launch_env.FINISH] if cli._turn(body) else _edit("answer")
        if not cli._turn(body):
            return [("parallel", {"task": "CHILD: write", "spec": "small"})]
        done = '<harness topic=\\"parallel\\">group' in json.dumps(body["messages"])
        return [launch_env.FINISH if done else ("read_background", {"wait_s": 30})]

    with launch_env.scripted_provider(reply_for=reply) as (url, _calls):
        config = tmp_path / "config.toml"
        models = {"default": {"model": "p/m", "verify": "finish"}, "small": {"verify": "never"}}
        _write(config, url, tmp_path / "clones", control="agent6", models=models)
        task = ["--parallel", "small", "write"] if opening else ["PARENT: send work"]
        assert entry.cli_main(["--config", str(config), "run", "--auto-approve", *task]) == 0
    runs = paths.state_dir(repo) / "sessions" / "runs"
    (parent,) = [path for path in runs.iterdir() if (path / "dispatch").is_dir()]
    (record,) = child_dispatch.read_records(parent)
    (child,) = record.children
    assert child.merge is not None and child.merge.status == "merged"
    assert _harness_gates(runs / child.session_id) == []
    assert _harness_gates(parent) == ["finish"]
    rows = [json.loads(line) for line in (parent / "logs.jsonl").read_text().splitlines()]
    (verified,) = [row for row in rows if row["type"] == "verify.end"]
    tree = cli._git(repo, "rev-parse", f"{child.merge.sha}^{{tree}}")
    assert (verified["outcome"], verified["tree_after"]) == ("passed", tree)
    assert "answer" in cli._git(repo, "ls-tree", "--name-only", tree)
    (stop,) = [row for row in rows if row["type"] == "session.stop"]
    assert stop["verification"] == "passed"


@pytest.mark.parametrize(
    ("parent_verify", "spec_text", "crowned"),
    [
        ("never", "small,quick", False),
        ("never", "quick,small", False),
        ("finish", "small,quick", False),
        ("finish", "quick,quick", True),
    ],
)
def test_ranking_judges_each_attempt_by_its_own_gate(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    parent_verify: str,
    spec_text: str,
    crowned: bool,
) -> None:
    """No attempt has a verdict: `small` owes one, so it is red, and `quick` does not.

    A red attempt with none passed leaves no winner, in either order and whatever the parent's
    own gate. Without a red one the first wins, and the parent's gate judges what it merged.
    """
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)

    def reply(body: dict[str, Any]) -> launch_env.Reply:
        return [launch_env.FINISH] if cli._turn(body) else _edit("answer")

    with launch_env.scripted_provider(reply_for=reply) as (url, _calls):
        config = tmp_path / "config.toml"
        _write(
            config,
            url,
            tmp_path / "clones",
            control="agent6",
            models={
                "default": {"model": "p/m", "verify": parent_verify},
                "small": {"verify": "finish"},
                "quick": {"verify": "never"},
            },
            # The gate outlasts its limit, so the attempt that runs it ends with no verdict.
            harness={
                "verify": {"command": ["sleep", "30"], "timeout_s": 0.5, "retries": 0},
                "parallel": {"judges": []},
            },
        )
        argv = ["--config", str(config), "run", "--auto-approve", "--parallel", spec_text, "write"]
        code = entry.cli_main(argv)
    runs = paths.state_dir(repo) / "sessions" / "runs"
    (parent,) = [path for path in runs.iterdir() if (path / "dispatch").is_dir()]
    (record,) = child_dispatch.read_records(parent)
    gates = [_harness_gates(runs / child.session_id) for child in record.children]
    assert gates == [["finish"] if role == "small" else [] for role in spec_text.split(",")]
    assert record.ranking is not None and len(record.ranking.order) == 2
    assert record.ranking.winner == (record.ranking.order[0] if crowned else "")
    assert _harness_gates(parent) == (["finish"] if crowned else [])
    assert code == 4  # no winner, or the parent's own gate timed out
