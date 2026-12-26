# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""A machine state's own config table, and the sandbox bound every overlay sits under."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import subprocess
import types
from typing import Any
from unittest import mock

import pytest

from agent6 import kinds, paths
from agent6.app import reporter as app_reporter
from agent6.app.machine import agent, host_preflight, run, state_configs
from agent6.config import model as config_model
from agent6.config import sandbox_config, validation
from agent6.machine import contracts, schema, semantics
from agent6.sandbox import detect, jail, jail_launcher
from agent6.tools import policy as tools_policy
from tests import link_env

# The probe before any fixture stubs it: the stub must never fill the real cache.
_REAL_NAMESPACES_WORK = jail.namespaces_work

# Two tool states and an agent state; the machine narrows, `scan` and `judge` set their own.
MACHINE = """
machine = "bounded"
version = 1
initial = "scan"

[budget]
max_transitions = 10

[vars.agent]
verdict = { type = "v" }

[schemas.v]
ok = "bool"

[config.sandbox]
extra_read_paths = []
extra_write_paths = []

[states.scan]
kind = "tool"
command = ["true"]
timeout_s = 5
on = { ok = "store", nonzero = "fail", timeout = "fail" }

[states.scan.config.sandbox]
extra_read_paths = ["/srv/inbox"]

[states.store]
kind = "tool"
command = ["true"]
timeout_s = 5
on = { ok = "judge", nonzero = "fail", timeout = "fail" }

[states.judge]
kind = "agent"
prompt = "judge"
output = "verdict"
timeout_s = 60
on = { ok = "done", failed = "fail", timeout = "fail", budget_exhausted = "fail" }

[states.judge.config.sandbox]
extra_write_paths = ["/srv/outbox"]

[states.judge.config.harness]
max_turns = 7

[states.done]
kind = "terminal"
status = "ok"
reason = "done"

[states.fail]
kind = "terminal"
status = "failed"
reason = "failed"
"""

# One tool state under the operator's own sandbox: no config table anywhere.
ONE_TOOL_STATE = """
machine = "bounded"
version = 1
initial = "scan"

[budget]
max_transitions = 10

[states.scan]
kind = "tool"
command = ["true"]
timeout_s = 5
on = { ok = "done", nonzero = "fail", timeout = "fail" }

[states.done]
kind = "terminal"
status = "ok"
reason = "done"

[states.fail]
kind = "terminal"
status = "failed"
reason = "failed"
"""

# A wait, then a mode="run" agent state and a tool state, with no config table anywhere.
RUN_STATE_AFTER_WAIT = """
machine = "writer"
version = 1
initial = "poll"

[budget]
max_transitions = 10

[schemas.r]
ok = "bool"

[vars.agent]
out = { type = "r" }

[states.poll]
kind = "wait"
delay_s = 3600
on = { tick = "work", signal = "work" }

[states.work]
kind = "agent"
mode = "run"
prompt = "fix it"
output = "out"
timeout_s = 60
on = { ok = "check", failed = "done", budget_exhausted = "done", timeout = "done" }

[states.check]
kind = "tool"
command = ["true"]
timeout_s = 5
on = { ok = "done", nonzero = "done", timeout = "done" }

[states.done]
kind = "terminal"
status = "ok"
reason = "done"
"""

OPERATOR = """
[providers.local]
backend = "openai"
base_url = "http://127.0.0.1:9"

[models.default]
model = "local/test-model"

[sandbox]
extra_read_paths = ["/srv/inbox", "/opt/toolchain"]
extra_write_paths = ["/srv/outbox"]
"""


def _write(tmp_path: pathlib.Path, text: str, name: str = "m.asm.toml") -> pathlib.Path:
    f = tmp_path / name
    f.write_text(text, encoding="utf-8")
    return f


def _operator(text: str = OPERATOR) -> None:
    """Write the operator's own (global) config; conftest isolates the XDG dirs per test."""
    target = paths.global_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _cfg(**sandbox: Any) -> config_model.Config:
    return config_model.Config.model_validate({"sandbox": sandbox})


def _widening(
    operator: config_model.Config,
    state: config_model.Config,
    isolation: kinds.IsolationLevel = "full",
) -> str:
    return "; ".join(state_configs.config_widening(operator, isolation, state, isolation).values())


@pytest.fixture
def working_jail(monkeypatch: pytest.MonkeyPatch) -> list[kinds.JailPolicy]:
    """Stub the jail and its namespace probe, so fake command results cannot fill the probe's cache.

    Returns:
        The policies the run handed the jail, in order.
    """
    ran: list[kinds.JailPolicy] = []

    def ok(policy: kinds.JailPolicy) -> kinds.CommandResult:
        ran.append(policy)
        return kinds.CommandResult(
            argv=policy.argv, returncode=0, stdout="", stderr="", duration_s=0.0
        )

    monkeypatch.setattr(jail, "run_in_jail", ok)
    monkeypatch.setattr(jail, "namespaces_work", lambda: jail.NamespaceProbe(True))
    return ran


# --- the grammar ------------------------------------------------------------------------------


@pytest.mark.parametrize("layer_name", ["operator", "machine", "state"])
def test_run_state_requires_commits_at_resolution_and_check(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    layer_name: str,
) -> None:
    """A run state's clone can merge work only through its committed chain."""
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)
    text = RUN_STATE_AFTER_WAIT
    if layer_name == "operator":
        _operator("[git]\ncommit_per_turn = false\n")
    else:
        table = "config" if layer_name == "machine" else "states.work.config"
        text += f"\n[{table}.git]\ncommit_per_turn = false\n"
    path = _write(tmp_path, text)
    spec = semantics.load_machine(path)
    with pytest.raises(
        validation.ConfigError, match=r"git\.commit_per_turn = true.*chain.*only.*clone"
    ):
        state_configs.resolve_configs(spec, tmp_path, detect.probed_environment())
    assert entry.main(["machine", "check", str(path)]) == 1
    output = capsys.readouterr().err
    assert "work" in output and "git.commit_per_turn" in output and "chain" in output


def test_read_only_states_allow_disabled_commits(tmp_path: pathlib.Path) -> None:
    """Read-only agent and tool states need no commit chain."""
    _operator("[git]\ncommit_per_turn = false\n")
    spec = semantics.load_machine(
        _write(tmp_path, RUN_STATE_AFTER_WAIT.replace('mode = "run"', 'mode = "read_only"'))
    )
    configs = state_configs.resolve_configs(spec, tmp_path, detect.probed_environment())
    assert not configs.states["work"].config.git.commit_per_turn
    assert not configs.states["check"].config.git.commit_per_turn


def test_agent_and_tool_states_take_a_config_table(tmp_path: pathlib.Path) -> None:
    spec = semantics.load_machine(_write(tmp_path, MACHINE))
    assert spec.states["scan"].config == {"sandbox": {"extra_read_paths": ["/srv/inbox"]}}  # pyrefly: ignore[missing-attribute]
    assert spec.states["judge"].config["harness"] == {"max_turns": 7}  # pyrefly: ignore[missing-attribute]
    assert spec.states["store"].config == {}  # pyrefly: ignore[missing-attribute]


def test_a_state_that_runs_nothing_takes_no_config_table(tmp_path: pathlib.Path) -> None:
    with pytest.raises(schema.MachineError, match="config"):
        semantics.load_machine(
            _write(tmp_path, MACHINE + "\n[states.done.config.harness]\nmax_turns = 3\n")
        )


@pytest.mark.parametrize(
    ("table", "needle"),
    [
        ('[states.judge.config.harness.metric]\ncommand = ["score"]\n', "--metric"),
        ('[states.judge.config.providers.x]\nbackend = "openai"\n', "providers"),
        ("[states.judge.config.mcp]\nenabled = true\n", "mcp"),
        ('[states.judge.config.machine]\nallowed_env = ["X"]\n', "machine"),
        ("[states.judge.config.machine]\nkeep_snapshots = 2\n", "read once for the whole machine"),
        (
            '[states.judge.config.git.worktree]\nbase_dir = "/tmp/x"\n',
            "read once for the whole machine",
        ),
        ('[states.judge.config.git.commit]\nname = "x"\n', "read once for the whole machine"),
        (
            "[states.judge.config.harness.parallel]\nparent_answers = true\n",
            "read once for the whole machine",
        ),
        ("[states.judge.config.git]\nrun_repo_hooks = true\n", "git.run_repo_hooks"),
        ('[states.judge.config.git]\nbackend = "gitoxide"\n', r"must not set git\.backend:"),
        (
            '[states.judge.config.harness.prompt]\nsystem_prompt_file = "/etc/passwd"\n',
            "system_prompt_file",
        ),
    ],
)
def test_a_state_table_carries_no_operator_only_key(
    tmp_path: pathlib.Path, table: str, needle: str
) -> None:
    with pytest.raises(schema.MachineError, match=needle):
        semantics.load_machine(_write(tmp_path, MACHINE + "\n" + table))


def test_a_machines_config_sets_who_answers_its_children(tmp_path: pathlib.Path) -> None:
    """`harness.parallel.parent_answers` is read once for the machine, as its `[config]` sets it."""
    _operator()
    table = "\n[config.harness.parallel]\nparent_answers = true\n"
    spec = semantics.load_machine(_write(tmp_path, MACHINE + table))
    configs = state_configs.resolve_configs(spec, tmp_path, detect.probed_environment())
    assert all(state.config.harness.parallel.parent_answers for state in configs.states.values())
    plain = semantics.load_machine(_write(tmp_path, MACHINE, "plain.asm.toml"))
    configs = state_configs.resolve_configs(plain, tmp_path, detect.probed_environment())
    assert not any(s.config.harness.parallel.parent_answers for s in configs.states.values())


@pytest.mark.parametrize(
    ("table", "needle"),
    [
        ('[config.skills]\nextra_dirs = ["/tmp/skills"]\n', r"skills\.extra_dirs"),
        ('[config.git.worktree]\nbase_dir = "/tmp/elsewhere"\n', r"git\.worktree\.base_dir"),
        ("[config.budget]\nallow_plan_overage = true\n", r"budget\.allow_plan_overage"),
        ('[states.judge.config.skills]\nextra_dirs = ["/tmp/skills"]\n', r"skills\.extra_dirs"),
        (
            "[states.judge.config.budget]\nallow_plan_overage = true\n",
            r"budget\.allow_plan_overage",
        ),
    ],
)
def test_an_overlay_reaches_neither_the_host_nor_the_operators_money(
    tmp_path: pathlib.Path, table: str, needle: str
) -> None:
    """A skill dir is read on the host, clones are made under the workdir, credits cost money."""
    with pytest.raises(schema.MachineError, match=needle):
        semantics.load_machine(_write(tmp_path, MACHINE + "\n" + table))


@pytest.mark.parametrize(
    ("table", "said"),
    [
        (
            '[states.judge.config.skills]\nextra_dirs = ["/tmp/skills"]\n',
            "[states.judge.config] must not set skills.extra_dirs:",
        ),
        (
            '[states.judge.config.providers.x]\nbackend = "openai"\n',
            "[states.judge.config] must not set providers.*:",
        ),
        (
            '[config.skills]\nextra_dirs = ["/tmp/skills"]\n',
            "machine [config] overlays must not set skills.extra_dirs:",
        ),
    ],
)
def test_an_operator_only_refusal_names_the_table_that_holds_the_key(
    tmp_path: pathlib.Path, table: str, said: str
) -> None:
    """A key in a state's table is reported under that state, never as the machine's."""
    with pytest.raises(schema.MachineError) as refused:
        semantics.load_machine(_write(tmp_path, MACHINE + "\n" + table))
    assert said in str(refused.value)
    assert str(refused.value).count("must not set") == 1


def test_a_state_table_cannot_select_a_preset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _operator()
    spec = semantics.load_machine(
        _write(
            tmp_path,
            MACHINE.replace(
                "max_turns = 7",
                'max_turns = 7\n\n[states.judge.config]\npreset = "review"',
            ),
        )
    )
    with pytest.raises(validation.ConfigError, match="preset"):
        state_configs.resolve_configs(spec, tmp_path, detect.probed_environment())


def test_state_cap_is_not_a_field_of_an_agent_state(tmp_path: pathlib.Path) -> None:
    """The schema rejects a cap outside the budget table."""
    budget = MACHINE.replace('prompt = "judge"', 'prompt = "judge"\nmax_usd = 1.0')
    with pytest.raises(schema.MachineError, match="max_usd"):
        semantics.load_machine(_write(tmp_path, budget))


@pytest.mark.parametrize("key", ["max_usd", "max_tokens_fallback", "max_plan_points"])
@pytest.mark.parametrize("where", ["config", "states.judge.config"])
def test_machine_cannot_raise_an_operator_budget_cap(
    tmp_path: pathlib.Path, key: str, where: str
) -> None:
    """An unlimited allowance in a machine file cannot cancel an operator cap."""
    _operator(OPERATOR + f"\n[budget]\n{key} = 3\n")
    spec = semantics.load_machine(_write(tmp_path, MACHINE + f"\n[{where}.budget]\n{key} = -1\n"))
    with pytest.raises(
        validation.ConfigError, match=rf"budget\.{key} = -1.*wider than your config's 3"
    ):
        state_configs.resolve_configs(spec, tmp_path, detect.probed_environment())


# --- the bound, key by key --------------------------------------------------------------------


def test_every_sandbox_key_has_a_rule() -> None:
    """A new sandbox key fails here until it gets a rule."""
    rules = set(state_configs._WITHIN) | set(state_configs._COVERS)
    assert rules | {"pass_env"} == set(sandbox_config.SandboxConfig.model_fields)


def test_sandbox_pass_env_must_match_the_operator_list_exactly() -> None:
    """The default rule rejects even a subset or a reordering."""
    operator = _cfg(pass_env=["A", "B"])
    assert not _widening(operator, _cfg(pass_env=["A", "B"]))
    for names in (["A"], ["A", "B", "C"], ["B", "A"]):
        assert "sandbox.pass_env" in _widening(operator, _cfg(pass_env=names))


def test_a_key_with_no_rule_must_equal_the_operators(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(state_configs._WITHIN, "memory_limit_mib")
    assert "sandbox.memory_limit_mib" in _widening(_cfg(), _cfg(memory_limit_mib=64))
    assert _widening(_cfg(memory_limit_mib=64), _cfg(memory_limit_mib=64)) == ""


@pytest.mark.parametrize(
    ("operator", "state"),
    [
        ({}, {}),
        ({"extra_read_paths": ["/a", "/b"]}, {"extra_read_paths": ["/a"]}),
        ({"extra_read_paths": ["/a"]}, {"extra_read_paths": []}),
        # Write implies read: a read entry may come from the operator's write list.
        ({"extra_write_paths": ["/w"]}, {"extra_write_paths": [], "extra_read_paths": ["/w"]}),
        # A path at or below a grant is within it, however either side spells it.
        ({"extra_read_paths": ["/a"]}, {"extra_read_paths": ["/a/"]}),
        ({"extra_read_paths": ["/a/"]}, {"extra_read_paths": ["/a"]}),
        ({"extra_read_paths": ["/a"]}, {"extra_read_paths": ["/a/sub"]}),
        ({"extra_write_paths": ["/w"]}, {"extra_write_paths": ["/w/sub/"]}),
        ({"extra_write_paths": ["/w"]}, {"extra_write_paths": [], "extra_read_paths": ["/w/sub"]}),
        ({"hide_paths": ["/h"]}, {"hide_paths": ["/h", "/more"]}),
        # Hiding an ancestor hides the operator's entry with it.
        ({"hide_paths": ["/h/secret"]}, {"hide_paths": ["/h"]}),
        ({"hide_paths": ["/h"]}, {"hide_paths": ["/h/"]}),
        ({"extra_device_paths": ["/dev/fuse"]}, {"extra_device_paths": ["/dev//fuse"]}),
        ({"run_commands": "allow"}, {"run_commands": "ask"}),
        ({"run_commands": "ask"}, {"run_commands": "deny"}),
        ({"hosts_unlisted": "ask"}, {"hosts_unlisted": "deny"}),
        ({"network": "host"}, {"network": "session"}),
        ({"network": "host"}, {"network": "auto"}),
        ({"network": "auto"}, {"network": "session"}),
        ({"network": "listed"}, {"network": "session"}),
        ({"network": "host"}, {"network": "listed"}),
        ({"memory_limit_mib": -1}, {"memory_limit_mib": 512}),
        ({"memory_limit_mib": 1024}, {"memory_limit_mib": 512}),
        ({"protect_git": "off"}, {"protect_git": "on"}),
        ({"protect_workspace": "off"}, {"protect_workspace": "auto"}),
        ({"protect_workspace": "auto"}, {"protect_workspace": "on"}),
        ({"home": "cache"}, {"home": "tmp"}),
        ({"home": "host"}, {"home": "cache"}),
        ({"hosts": ["*"]}, {"hosts": ["docs.python.org"]}),
        ({"hosts": [".readthedocs.io"]}, {"hosts": ["docs.readthedocs.io"]}),
        ({"hosts": [".readthedocs.io"]}, {"hosts": ["readthedocs.io", ".docs.readthedocs.io"]}),
        ({"hosts": [".Example.org."]}, {"hosts": [".example.org"]}),
        ({"hosts": ["example.org"]}, {"hosts": ["Example.org."]}),
        (
            {"hosts": ["a.example", "b.example"]},
            {"hosts": ["a.example"]},
        ),
        ({"isolation": "auto"}, {"isolation": "full"}),
    ],
)
def test_an_overlay_may_narrow(operator: dict[str, Any], state: dict[str, Any]) -> None:
    assert _widening(_cfg(**operator), _cfg(**{**operator, **state})) == ""


@pytest.mark.parametrize(
    ("operator", "state", "leaf"),
    [
        ({}, {"extra_read_paths": ["/a"]}, "extra_read_paths"),
        ({"extra_read_paths": ["/a"]}, {"extra_read_paths": ["/a", "/b"]}, "extra_read_paths"),
        # A sibling that shares the grant's spelling as a prefix, and the grant's parent.
        ({"extra_read_paths": ["/a"]}, {"extra_read_paths": ["/ab"]}, "extra_read_paths"),
        ({"extra_read_paths": ["/a/sub"]}, {"extra_read_paths": ["/a"]}, "extra_read_paths"),
        ({"extra_read_paths": ["/a"]}, {"extra_write_paths": ["/a"]}, "extra_write_paths"),
        ({"extra_read_paths": ["/a"]}, {"extra_write_paths": ["/a/sub"]}, "extra_write_paths"),
        ({}, {"extra_device_paths": ["/dev/fuse"]}, "extra_device_paths"),
        # A device is granted by its own node, never by a directory above it.
        (
            {"extra_device_paths": ["/dev/dri"]},
            {"extra_device_paths": ["/dev/dri/card0"]},
            "extra_device_paths",
        ),
        ({"hide_paths": ["/h"]}, {"hide_paths": []}, "hide_paths"),
        ({"hide_paths": ["/h"]}, {"hide_paths": ["/other"]}, "hide_paths"),
        # Hiding a subdirectory leaves the rest of the operator's entry visible.
        ({"hide_paths": ["/h"]}, {"hide_paths": ["/h/sub"]}, "hide_paths"),
        ({"run_commands": "ask"}, {"run_commands": "allow"}, "run_commands"),
        ({"run_commands": "deny"}, {"run_commands": "ask"}, "run_commands"),
        ({"hosts_unlisted": "deny"}, {"hosts_unlisted": "ask"}, "hosts_unlisted"),
        ({"network": "auto"}, {"network": "host"}, "network"),
        ({"network": "session"}, {"network": "host"}, "network"),
        ({"network": "session"}, {"network": "listed"}, "network"),
        ({"network": "auto"}, {"network": "listed"}, "network"),
        ({"network": "listed"}, {"network": "host"}, "network"),
        ({"memory_limit_mib": 512}, {"memory_limit_mib": -1}, "memory_limit_mib"),
        ({"memory_limit_mib": 512}, {"memory_limit_mib": 1024}, "memory_limit_mib"),
        ({"protect_git": "on"}, {"protect_git": "off"}, "protect_git"),
        ({"protect_workspace": "on"}, {"protect_workspace": "auto"}, "protect_workspace"),
        ({}, {"protect_workspace": "off"}, "protect_workspace"),
        ({"home": "tmp"}, {"home": "cache"}, "home"),
        ({}, {"home": "host"}, "home"),
        ({"home": "cache"}, {"home": "host"}, "home"),
        (
            {"hosts": ["a.example"]},
            {"hosts": ["*"]},
            "hosts",
        ),
        ({}, {"hosts": ["a.example"]}, "hosts"),
        ({"hosts": ["example.org"]}, {"hosts": [".example.org"]}, "hosts"),
        ({"hosts": [".docs.example.org"]}, {"hosts": [".example.org"]}, "hosts"),
        ({"hosts": [".example.org"]}, {"hosts": ["notexample.org"]}, "hosts"),
        ({"hosts": [".example.org"]}, {"hosts": [".notexample.org"]}, "hosts"),
    ],
)
def test_an_overlay_may_not_widen(
    operator: dict[str, Any], state: dict[str, Any], leaf: str
) -> None:
    problems = _widening(_cfg(**operator), _cfg(**{**operator, **state}))
    assert f"sandbox.{leaf} = " in problems and "wider than your config's" in problems


@pytest.mark.parametrize(
    ("operator", "state", "said", "command"),
    [
        (
            {},
            {"network": "host"},
            'sandbox.network = "host", wider than your config\'s "auto"',
            "`agent6 config set --repo sandbox.network host`",
        ),
        (
            {},
            {"protect_git": "off"},
            'sandbox.protect_git = "off", wider than your config\'s "auto"',
            "`agent6 config set --repo sandbox.protect_git off`",
        ),
        (
            {"memory_limit_mib": 512},
            {"memory_limit_mib": 1024},
            "sandbox.memory_limit_mib = 1024, wider than your config's 512",
            "`agent6 config set --repo sandbox.memory_limit_mib 1024`",
        ),
        (
            {"extra_read_paths": ["/a"]},
            {"extra_read_paths": ["/a", "/b c", "/d"]},
            'sandbox.extra_read_paths = ["/a", "/b c", "/d"], wider than your config\'s ["/a"]',
            "(`agent6 config add --repo sandbox.extra_read_paths '/b c'`,"
            " `agent6 config add --repo sandbox.extra_read_paths /d`, or",
        ),
        (
            {"hosts": ["a.example"]},
            {"hosts": ["*"]},
            'sandbox.hosts = ["*"], wider than your config\'s ["a.example"]',
            "(`agent6 config add --repo sandbox.hosts '*'`, or",
        ),
    ],
)
def test_the_refusal_prints_the_command_that_grants_the_value(
    operator: dict[str, Any], state: dict[str, Any], said: str, command: str
) -> None:
    """The values read as the operator writes them in TOML, the command as they type it."""
    problem = _widening(_cfg(**operator), _cfg(**{**operator, **state}))
    assert problem.startswith(said + ". Grant it in your own config (")
    assert command in problem
    assert problem.endswith(
        "or `agent6 --config FILE machine run` for this machine alone),"
        " or drop it from the machine file."
    )


def test_the_refusal_of_a_dropped_hide_path_points_at_the_machine_file() -> None:
    """Hiding is granted by the overlay, so no command on the operator's config restores it."""
    problem = _widening(_cfg(hide_paths=["/h", "/kept"]), _cfg(hide_paths=["/kept"]))
    assert problem == (
        'sandbox.hide_paths = ["/kept"], wider than your config\'s ["/h", "/kept"].'
        ' Keep "/h" in that list, or drop the key from the machine file.'
    )


def test_a_path_is_compared_by_where_it_really_is(tmp_path: pathlib.Path) -> None:
    """A symlink inside a granted tree that points outside it is a grant of the outside."""
    granted, outside = tmp_path / "granted", tmp_path / "outside"
    (granted / "sub").mkdir(parents=True)
    outside.mkdir()
    (granted / "escape").symlink_to(outside)
    (tmp_path / "alias").symlink_to(granted)
    for leaf in ("extra_read_paths", "extra_write_paths"):
        op = _cfg(**{leaf: [str(granted)]})
        assert f"sandbox.{leaf}" in _widening(op, _cfg(**{leaf: [str(granted / "escape")]}))
        assert _widening(op, _cfg(**{leaf: [str(tmp_path / "alias" / "sub")]})) == ""
    # A hidden path is masked where it is spelled, so only that path or one above it hides it.
    op = _cfg(hide_paths=[str(outside)])
    assert "sandbox.hide_paths" in _widening(op, _cfg(hide_paths=[str(granted / "escape")]))
    assert "sandbox.hide_paths" in _widening(op, _cfg(hide_paths=[str(granted)]))
    assert _widening(op, _cfg(hide_paths=[str(tmp_path)])) == ""


def test_a_tool_folder_is_covered_by_the_operators_tool_folders_and_grants(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A machine listed a folder of programs the operator's commands did not have."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    default = config_model.Config().sandbox.tool_paths
    assert _widening(_cfg(), _cfg(tool_paths=[*default, "/srv/tools"])) == (
        f"sandbox.tool_paths = {json.dumps([*default, '/srv/tools'])}, wider than your config's"
        f" {json.dumps(list(default))}. Grant it in your own config (`agent6 config add --repo"
        " sandbox.tool_paths /srv/tools`, or `agent6 --config FILE machine run` for this machine"
        " alone), or drop it from the machine file."
    )
    # Narrower, or below a folder the operator's commands read and run already.
    assert _widening(_cfg(), _cfg(tool_paths=["~/.local/bin", "~/.cargo/bin/sub"])) == ""
    for key in ("tool_paths", "extra_read_paths", "extra_write_paths"):
        operator = _cfg(**{key: ["/srv/tools"]})
        assert _widening(operator, _cfg(tool_paths=["/srv/tools/bin"])) == "", key
    assert _widening(_cfg(tool_paths=[]), _cfg()).startswith("sandbox.tool_paths = ")


def test_isolation_is_compared_by_the_level_it_resolves_to() -> None:
    op, st = _cfg(isolation="full"), _cfg(isolation="auto")
    assert state_configs.config_widening(op, "full", st, "full") == {}
    assert "sandbox.isolation" in state_configs.config_widening(op, "full", st, "partial")
    assert "sandbox.isolation" in state_configs.config_widening(
        _cfg(), "full", _cfg(isolation="none"), "none"
    )


def test_protect_git_is_compared_by_what_it_resolves_to() -> None:
    """A machine's `git.control = "model"` under the operator's `auto` turned protection off."""
    state = config_model.Config.model_validate({"git": {"control": "model"}})
    problems = state_configs.config_widening(_cfg(), "full", state, "full")
    assert "sandbox.protect_git" in problems and "git.control" in problems["sandbox.protect_git"]
    assert state_configs.config_widening(_cfg(protect_git="off"), "full", state, "full") == {}
    assert state_configs.config_widening(state, "full", config_model.Config(), "full") == {}


def test_network_is_compared_by_what_it_resolves_to() -> None:
    """Outside `full` every child shares the host network, so `auto` there is not a widening."""
    assert _widening(_cfg(network="host"), _cfg(network="auto"), "partial") == ""
    assert "sandbox.network" in _widening(_cfg(network="auto"), _cfg(network="host"), "full")


def test_run_commands_is_compared_by_what_it_resolves_to() -> None:
    """An overlay's `auto` under your `ask` runs commands unasked at `full`: wider, and refused."""
    wide = _widening(_cfg(run_commands="ask"), _cfg(run_commands="auto"), "full")
    assert wide.startswith('sandbox.run_commands = "auto", wider than your config\'s "ask".')
    assert "`agent6 config set --repo sandbox.run_commands auto`" in wide
    # Below `full`, and on the host network, that `auto` asks as your `ask` does.
    assert _widening(_cfg(run_commands="ask"), _cfg(run_commands="auto"), "partial") == ""
    host = {"run_commands": "ask", "network": "host"}
    assert _widening(_cfg(**host), _cfg(**{**host, "run_commands": "auto"}), "full") == ""
    # Under your `auto`: the same word is accepted, and so is a word it is as wide as or wider.
    for isolation in ("full", "partial"):
        assert _widening(_cfg(), _cfg(run_commands="auto"), isolation) == ""
        assert _widening(_cfg(), _cfg(run_commands="ask"), isolation) == ""
        assert _widening(_cfg(), _cfg(run_commands="deny"), isolation) == ""
    assert _widening(_cfg(), _cfg(run_commands="allow"), "full") == ""
    assert "sandbox.run_commands" in _widening(_cfg(), _cfg(run_commands="allow"), "partial")
    assert _widening(_cfg(run_commands="allow"), _cfg(run_commands="auto"), "partial") == ""


# --- one config per state ---------------------------------------------------------------------


def test_the_machine_narrows_and_a_state_widens_back_up_to_the_operators(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _operator()
    configs = state_configs.resolve_configs(
        semantics.load_machine(_write(tmp_path, MACHINE)), tmp_path, detect.probed_environment()
    )
    assert configs.operator.config.sandbox.extra_read_paths == ("/srv/inbox", "/opt/toolchain")
    assert configs.machine.config.sandbox.extra_read_paths == ()
    assert configs.states["scan"].config.sandbox.extra_read_paths == ("/srv/inbox",)
    assert configs.states["scan"].config.sandbox.extra_write_paths == ()
    # A state with no table of its own runs under the machine's.
    assert configs.states["store"] is configs.machine
    judge = configs.states["judge"].config
    assert (
        judge.sandbox.extra_write_paths == ("/srv/outbox",) and judge.sandbox.extra_read_paths == ()
    )
    assert judge.harness.max_turns == 7
    assert configs.machine.config.harness.max_turns != 7
    assert set(configs.states) == {"scan", "store", "judge"}


def test_a_state_wider_than_the_operator_is_refused_by_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _operator(OPERATOR.replace('extra_write_paths = ["/srv/outbox"]', "extra_write_paths = []"))
    spec = semantics.load_machine(_write(tmp_path, MACHINE))
    with pytest.raises(state_configs.ConfigWidenedError) as refused:
        state_configs.resolve_configs(spec, tmp_path, detect.probed_environment())
    said = str(refused.value)
    assert said.startswith('[states.judge.config] sets sandbox.extra_write_paths = ["/srv/outbox"]')
    assert "wider than your config's []" in said
    assert "`agent6 config add --repo sandbox.extra_write_paths /srv/outbox`" in said


@pytest.mark.parametrize("with_writers", [False, True])
@pytest.mark.usefixtures("working_jail")
def test_shared_regions_exclude_unused_operator_write_grants(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, with_writers: bool
) -> None:
    """An unused operator ceiling does not refuse a state's narrower read grant."""
    monkeypatch.chdir(tmp_path)
    _operator()
    text = MACHINE.replace(
        'extra_read_paths = ["/srv/inbox"]', 'extra_read_paths = ["/srv/outbox/in"]'
    ).replace('extra_write_paths = ["/srv/outbox"]', "extra_write_paths = []")
    if with_writers:
        text = text.replace(
            "[config.sandbox]\nextra_read_paths = []\nextra_write_paths = []",
            '[config.sandbox]\nextra_read_paths = []\nextra_write_paths = ["/srv/outbox/machine"]',
        ).replace(
            "[states.judge.config.sandbox]\nextra_write_paths = []",
            '[states.judge.config.sandbox]\nextra_write_paths = ["/srv/outbox/judge"]',
        )
    configs = state_configs.resolve_configs(
        semantics.load_machine(_write(tmp_path, text)), tmp_path, detect.probed_environment()
    )
    expected = (
        (pathlib.Path("/srv/outbox/judge"), pathlib.Path("/srv/outbox/machine"))
        if with_writers
        else ()
    )
    assert state_configs.shared_write_regions(configs, tmp_path) == expected
    assert configs.states["scan"].config.sandbox.extra_read_paths == ("/srv/outbox/in",)


def test_a_state_grant_under_a_region_the_machine_writes_is_refused_by_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`scan` reads below `/srv/outbox`, which `judge` writes: a planted link would lead it out."""
    monkeypatch.chdir(tmp_path)
    env = dataclasses.replace(detect.probed_environment(), userns_supported=True)
    _operator()
    nested = MACHINE.replace(
        'extra_read_paths = ["/srv/inbox"]', 'extra_read_paths = ["/srv/outbox/in"]'
    )
    with pytest.raises(state_configs.ConfigWidenedError) as refused:
        state_configs.resolve_configs(
            semantics.load_machine(_write(tmp_path, nested)), tmp_path, env
        )
    said = str(refused.value)
    assert said.startswith("[states.scan.config]: sandbox.extra_read_paths entry /srv/outbox/in")
    assert "which the machine's jailed commands write" in said
    assert "Grant /srv/outbox itself to this state instead." in said
    # The region itself is grantable: `judge` writes it, `scan` may read it.
    whole = MACHINE.replace(
        'extra_read_paths = ["/srv/inbox"]', 'extra_read_paths = ["/srv/outbox"]'
    )
    configs = state_configs.resolve_configs(
        semantics.load_machine(_write(tmp_path, whole)), tmp_path, env
    )
    assert state_configs.shared_write_regions(configs, tmp_path) == (pathlib.Path("/srv/outbox"),)


def test_a_state_grant_through_a_link_the_user_can_change_is_refused_by_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`scan` read through the operator's own link, and bound where it led at each start."""
    monkeypatch.chdir(tmp_path)
    env = dataclasses.replace(detect.probed_environment(), userns_supported=True)
    real, link = tmp_path / "srv" / "real", tmp_path / "srv" / "inbox"
    real.mkdir(parents=True)
    link.symlink_to(real, target_is_directory=True)
    _operator(OPERATOR.replace('"/srv/inbox"', f'"{link}"'))
    linked = MACHINE.replace('extra_read_paths = ["/srv/inbox"]', f'extra_read_paths = ["{link}"]')
    with pytest.raises(state_configs.ConfigWidenedError) as refused:
        state_configs.resolve_configs(
            semantics.load_machine(_write(tmp_path, linked)), tmp_path, env
        )
    assert str(refused.value) == (
        f"[states.scan.config]: sandbox.extra_read_paths entry {link} goes through a link you"
        f" can change: {link} -> {real}. A changed link would decide what commands reach. Set"
        f" the entry to the path it leads to: {real}."
    )


def test_a_grant_under_the_hosts_tmp_is_refused_when_any_state_writes_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A state off `full` writes the host's `/tmp`; a `full` state's grant there is bound from it.

    `scan` ran `full` with a private `/tmp` of its own, so its own check held no `/tmp` region,
    while `store` under `partial` could replace `/tmp/handoff` on the host with a link.
    """
    monkeypatch.chdir(tmp_path)
    env = dataclasses.replace(detect.probed_environment(), userns_supported=True)
    reads = 'extra_read_paths = ["/srv/inbox", "/opt/toolchain"]'
    _operator(OPERATOR.replace(reads, f'isolation = "partial"\n{reads[:-1]}, "/tmp/handoff"]'))
    mixed = MACHINE.replace(
        'extra_read_paths = ["/srv/inbox"]',
        'isolation = "full"\nextra_read_paths = ["/tmp/handoff"]',
    )
    with pytest.raises(state_configs.ConfigWidenedError) as refused:
        state_configs.resolve_configs(
            semantics.load_machine(_write(tmp_path, mixed)), tmp_path, env
        )
    said = str(refused.value)
    assert said.startswith("[states.scan.config]: sandbox.extra_read_paths entry /tmp/handoff")
    assert f"it sits inside {pathlib.Path('/tmp').resolve()}, which the machine's" in said


def test_the_ceiling_is_the_operators_layers_alone(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A grant the machine's own [config] writes is not a ceiling a state can then match."""
    monkeypatch.chdir(tmp_path)
    _operator(OPERATOR.replace('extra_read_paths = ["/srv/inbox", "/opt/toolchain"]', ""))
    widened = MACHINE.replace(
        "[config.sandbox]\nextra_read_paths = []",
        '[config.sandbox]\nextra_read_paths = ["/srv/inbox"]',
    )
    with pytest.raises(
        state_configs.ConfigWidenedError,
        match=r"the machine's \[config\] sets sandbox\.extra_read_paths",
    ):
        state_configs.resolve_configs(
            semantics.load_machine(_write(tmp_path, widened)), tmp_path, detect.probed_environment()
        )


def test_a_config_flag_file_is_part_of_the_ceiling(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _operator(OPERATOR.replace('extra_write_paths = ["/srv/outbox"]', "extra_write_paths = []"))
    ops = _write(tmp_path, '[sandbox]\nextra_write_paths = ["/srv/outbox"]\n', name="ops.toml")
    spec = semantics.load_machine(_write(tmp_path, MACHINE))
    configs = state_configs.resolve_configs(
        spec, tmp_path, detect.probed_environment(), config_paths=(ops,)
    )
    assert configs.states["judge"].config.sandbox.extra_write_paths == ("/srv/outbox",)
    # A state must not be able to rewrite its own ceiling: the file is read-only in every jail.
    assert ops.resolve() in host_preflight.machine_protect_paths(
        tmp_path / "m.asm.toml", tmp_path, (ops,)
    )
    assert ops.resolve() not in host_preflight.machine_protect_paths(
        tmp_path / "m.asm.toml", tmp_path
    )
    # Every `--config` file is part of the ceiling, so each is read-only.
    more = _write(tmp_path, "[review]\ninterval_turns = 7\n", name="more.toml")
    protected = host_preflight.machine_protect_paths(tmp_path / "m.asm.toml", tmp_path, (ops, more))
    assert ops.resolve() in protected and more.resolve() in protected


def test_agent_launch_keeps_state_and_operator_setting_origins(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full launch snapshot does not turn every setting's source into the machine."""
    monkeypatch.chdir(tmp_path)
    _operator(OPERATOR)
    path = _write(tmp_path, MACHINE)
    ops = _write(tmp_path, "[budget]\nmax_usd = 2\n", name="ops.toml")
    configs = state_configs.resolve_configs(
        semantics.load_machine(path), tmp_path, detect.probed_environment(), config_paths=(ops,)
    )
    snapshot = agent.state_overlay(configs.states["judge"], path)
    assert snapshot.setting_origins["budget.max_usd"] == ("flag", str(ops))
    assert snapshot.setting_origins["harness.max_turns"] == ("state", str(path))


def test_the_operator_flags_apply_after_the_overlays(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _operator(OPERATOR + 'run_commands = "ask"\n')
    spec = semantics.load_machine(
        _write(tmp_path, MACHINE + '\n[states.store.config.sandbox]\nrun_commands = "deny"\n')
    )
    configs = state_configs.resolve_configs(
        spec, tmp_path, detect.probed_environment(), auto_approve=True
    )
    assert configs.states["scan"].config.sandbox.run_commands == "allow"
    # A state's own `deny` stays: a flag never grants what the standing policy denied.
    assert configs.states["store"].config.sandbox.run_commands == "deny"


def test_no_commands_and_disable_sandbox_reach_every_resolved_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--no-commands` and `--disable-sandbox` land in the configs, not the env."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENT6_DISABLE_SANDBOX", raising=False)
    _operator(OPERATOR + 'run_commands = "allow"\nisolation = "full"\n')
    spec = semantics.load_machine(_write(tmp_path, MACHINE))
    configs = state_configs.resolve_configs(
        spec, tmp_path, detect.probed_environment(), disable_sandbox=True, no_commands=True
    )
    for resolved in (configs.operator, configs.machine, *configs.states.values()):
        assert resolved.isolation == "none"
        assert resolved.config.sandbox.isolation == "none"
        assert resolved.config.sandbox.run_commands == "deny"
    assert "AGENT6_DISABLE_SANDBOX" not in os.environ


# --- the two enforcement sites read the state's own config ------------------------------------


def test_each_tool_state_gets_its_own_jail_policy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _operator(OPERATOR + 'network = "host"\n')
    machine = (
        MACHINE.replace("[config.sandbox]\n", '[config.sandbox]\nnetwork = "session"\n')
        + '\n[states.store.config.sandbox]\nnetwork = "host"\n'
    )
    configs = state_configs.resolve_configs(
        semantics.load_machine(_write(tmp_path, machine)), tmp_path, detect.probed_environment()
    )
    build = run.machine_tool_policy_factory(
        configs.states, tmp_path, protect_paths=(), data_dir=None, shared_writes=()
    )
    scan, store = build("scan", ("true",), 5.0, ()), build("store", ("true",), 5.0, ())
    assert pathlib.Path("/srv/inbox") in scan.extra_ro_paths
    assert pathlib.Path("/srv/inbox") not in store.extra_ro_paths
    assert pathlib.Path("/opt/toolchain") not in scan.extra_ro_paths
    if configs.machine.isolation == "full":
        assert (scan.network, store.network) == ("none", "host")
    with pytest.raises(
        jail_launcher.JailUnavailableError, match="no config was resolved for state 'ghost'"
    ):
        build("ghost", ("true",), 5.0, ())


def test_a_states_write_grant_that_holds_the_repository_is_granted_where_it_leads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `tool` state's jail showed the repository a second time, with a writable `.git`."""
    disk, alias = tmp_path / "disk", tmp_path / "alias"
    repo = disk / "repo"
    (repo / ".git").mkdir(parents=True)
    alias.symlink_to(disk, target_is_directory=True)
    link_env.system_links(monkeypatch, alias)
    monkeypatch.setattr(tools_policy, "HOST_TMP", tmp_path / "host-tmp")
    cfg = config_model.Config.model_validate(
        {"sandbox": {"isolation": "full", "extra_write_paths": [str(alias)]}}
    )
    build = run.machine_tool_policy_factory(
        {"scan": state_configs.StateConfig(cfg, "full")},
        repo,
        protect_paths=(),
        data_dir=None,
        shared_writes=(disk,),
    )
    built = build("scan", ("true",), 5.0, ())
    assert disk in built.extra_rw_paths
    assert alias not in built.extra_rw_paths
    assert alias not in dict(built.grant_sources)


@pytest.mark.usefixtures("working_jail")
def test_each_agent_state_gets_its_own_overlay(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _operator()
    seen: dict[str, agent.StateOverlay] = {}
    built_with: dict[str, object] = {}

    def fake_build(overlays: dict[str, agent.StateOverlay], *_a: object, **_k: object) -> Any:
        seen.update(overlays)
        built_with.update(_k)

        def run_agent(*_a: object, **_k: object) -> contracts.AgentExecResult:
            return contracts.AgentExecResult(reason="finish_session", payload={"ok": True})

        return run_agent

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    assert run.run_machine(_write(tmp_path, MACHINE), reporter) == 0, said
    assert set(seen) == {"judge"}
    # The agent subprocess judges its grants against the regions the machine writes.
    assert built_with["shared_writes"] == (pathlib.Path("/srv/outbox"),)
    sandbox = seen["judge"].overlay["sandbox"]
    assert sandbox["extra_write_paths"] == ["/srv/outbox"] and sandbox["extra_read_paths"] == []
    assert seen["judge"].overlay["harness"]["max_turns"] == 7


@pytest.mark.usefixtures("working_jail")
def test_the_flags_reach_the_agent_subprocess_config_and_not_the_supervisors_env(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--no-commands` and `--disable-sandbox` ride the dispatched overlay only."""
    from agent6.app import role_providers
    from agent6.harness import loop as harness_loop
    from agent6.harness import loop_snapshot
    from agent6.machine import contracts
    from agent6.tools import dispatch

    keys = ("AGENT6_NO_COMMANDS", "AGENT6_DISABLE_SANDBOX")
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    _operator(OPERATOR + 'run_commands = "allow"\n')
    seen: dict[str, agent.StateOverlay] = {}

    def fake_build(overlays: dict[str, agent.StateOverlay], *_a: object, **_k: object) -> Any:
        seen.update(overlays)

        def run_agent(*_a: object, **_k: object) -> contracts.AgentExecResult:
            return contracts.AgentExecResult(reason="finish_session", payload={"ok": True})

        return run_agent

    monkeypatch.setattr(agent, "build_machine_agent_runner", fake_build)
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    code = run.run_machine(
        _write(tmp_path, MACHINE), reporter, disable_sandbox=True, no_commands=True
    )
    assert code == 0, said
    assert not any(key in os.environ for key in keys)
    assert seen["judge"].isolation == "none"

    # The subprocess side: the overlay the supervisor dispatched is the child's effective config.
    class _FakeWf:
        turns_reached = 1

        def __init__(self, **_kw: object) -> None:
            pass

        def run(
            self, _prompt: str, *, operator_task: str | None = None
        ) -> loop_snapshot.SessionResult:
            return loop_snapshot.SessionResult(
                reason="finish_session", completed=True, summary="d", turns=1, tool_calls=0
            )

    captured: dict[str, Any] = {}

    def _disp(**kw: object) -> object:
        captured.update(kw)
        return types.SimpleNamespace(close=lambda: None)  # the state closes its dispatcher

    def _prov(*_a: object, **_k: object) -> object:
        return object()

    monkeypatch.setattr(harness_loop, "Harness", _FakeWf)
    monkeypatch.setattr(role_providers, "build_role_provider", _prov)
    monkeypatch.setattr(role_providers, "side_actor_provider", _prov)
    monkeypatch.setattr(dispatch, "ToolDispatcher", _disp)
    req = agent.MachineAgentRequest(
        cwd=tmp_path,
        root=tmp_path,
        overlay=seen["judge"].overlay,
        isolation=seen["judge"].isolation,
        transcript_dir=tmp_path / "tr",
        request=contracts.AgentRequest(prompt="judge", timeout_s=5.0, state_name="judge"),
    )
    assert agent.run_one(req).reason == "finish_session"
    assert captured["config"].sandbox.run_commands == "deny"
    assert captured["config"].sandbox.isolation == "none"
    assert captured["isolation"] == "none"
    # The state runs its commands through a prepared session, as a run does (D38 g).
    access = captured["command_access"]
    assert access is not None and access.session is not None
    access.close()
    assert not any(key in os.environ for key in keys)


def test_an_agent_request_naming_no_state_ends_as_an_error(tmp_path: pathlib.Path) -> None:
    from agent6.machine import contracts

    runner = agent.build_machine_agent_runner(
        {"judge": agent.StateOverlay({}, "none")}, tmp_path, tmp_path / "tr"
    )
    result = runner(contracts.AgentRequest(prompt="p", timeout_s=5.0, state_name="ghost"), None)
    assert result.reason == "error: no config was resolved for state 'ghost'"


@pytest.mark.parametrize("clone", [False, True])
@pytest.mark.parametrize("warning", ["", "[agent6-jail] warning: skipped grant"])
def test_successful_tool_reports_only_the_launcher_warning(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, warning: str, *, clone: bool
) -> None:
    """A successful tool can hide a jail warning or print a lookalike on its own stderr."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(jail, "namespaces_work", lambda: jail.NamespaceProbe(True))
    _operator(OPERATOR.partition("[sandbox]")[0] + '[sandbox]\nisolation = "full"\n')
    child = "[agent6-jail] warning: from the command"
    seen: list[kinds.JailPolicy] = []

    def launch(policy: kinds.JailPolicy) -> kinds.CommandResult:
        seen.append(policy)
        result = kinds.CommandResult(policy.argv, 0, "", child, 0.1)
        return jail._with_launcher_warnings(result, warning)

    monkeypatch.setattr(jail, "run_in_jail", launch)
    if clone:
        spec = RUN_STATE_AFTER_WAIT.replace('initial = "poll"', 'initial = "check"').replace(
            'nonzero = "done"', 'nonzero = "poll"'
        )
        mfile = _write(tmp_path, spec)
        for argv in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-qm", "machine"]):
            subprocess.run(["git", "-C", str(tmp_path), *argv], check=True)
    else:
        mfile = _write(tmp_path, ONE_TOOL_STATE)
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    assert run.run_machine(mfile, reporter, auto_approve=True) == 0, said
    (policy,) = seen
    assert policy.isolation == "full" and (policy.cwd != tmp_path) == clone
    (journal,) = paths.state_dir(tmp_path).rglob("journal.jsonl")
    assert json.dumps(f"{child}\n{warning}".strip()) in journal.read_text(encoding="utf-8")
    state = "check" if clone else "scan"
    assert [line for line in said if "[agent6-jail]" in line] == (
        [f"[agent6] WARNING: state {state!r}: {warning}"] if warning else []
    )


@pytest.mark.usefixtures("working_jail")
def test_a_machine_run_prints_the_home_grant_warning(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A machine's states would run under a `$HOME` grant without the warning a run prints."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path.parent))
    _operator(f'[sandbox]\nextra_read_paths = ["{tmp_path.parent}"]\n')
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    assert run.run_machine(_write(tmp_path, ONE_TOOL_STATE), reporter) == 0, said
    warned = [line for line in said if "sandbox.extra_read_paths grants" in line]
    assert len(warned) == 1 and "which holds your home directory" not in warned[0], said
    assert f"grants {str(tmp_path.parent)!r}, your home directory" in warned[0]


@pytest.mark.usefixtures("working_jail")
def test_a_state_with_its_own_table_does_not_repeat_the_machines_warnings(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A state's own config table repeated every inherited warning under the state's tag."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path.parent))
    _operator(f'[sandbox]\nextra_read_paths = ["{tmp_path.parent}"]\n')
    mfile = _write(
        tmp_path, ONE_TOOL_STATE + '\n[states.scan.config.sandbox]\nrun_commands = "ask"\n'
    )
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    assert run.run_machine(mfile, reporter) == 0, said
    warned = [line for line in said if "sandbox.extra_read_paths grants" in line]
    assert len(warned) == 1 and "[states." not in warned[0], said


@pytest.mark.usefixtures("working_jail")
@pytest.mark.parametrize("path_folder", [False, True], ids=["home-grant", "path-folder"])
def test_two_states_with_the_same_own_warning_each_get_it_under_their_label(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path_folder: bool
) -> None:
    """Two state tables re-adding the operator's home grant drew one warning, under one label.

    The machine table drops the grant, so neither state inherits the warning. A PATH folder the
    machine grants and both states drop is named for each, though a command names one once.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path.parent))
    _operator(f'[sandbox]\nextra_read_paths = ["{tmp_path.parent}"]\n')
    two = ONE_TOOL_STATE.replace(
        'on = { ok = "done", nonzero = "fail", timeout = "fail" }',
        'on = { ok = "again", nonzero = "fail", timeout = "fail" }\n\n'
        "[states.again]\n"
        'kind = "tool"\ncommand = ["true"]\ntimeout_s = 5\n'
        'on = { ok = "done", nonzero = "fail", timeout = "fail" }',
    )
    machine_reads, state_reads = "", f'"{tmp_path.parent}"'
    text = "sandbox.extra_read_paths grants"
    if path_folder:
        folder = tmp_path.parent / f"{tmp_path.name}-tools"
        folder.mkdir()
        monkeypatch.setenv("PATH", f"{folder}:{os.environ['PATH']}")
        monkeypatch.setattr(tools_policy, "HOST_TMP", tmp_path / "host-tmp")
        machine_reads, state_reads = f'"{folder}"', ""
        text = f"Commands cannot run programs from {folder} on PATH"
    two += f"\n[config.sandbox]\nextra_read_paths = [{machine_reads}]\n"
    for state in ("scan", "again"):
        two += f"\n[states.{state}.config.sandbox]\nextra_read_paths = [{state_reads}]\n"
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    assert run.run_machine(_write(tmp_path, two), reporter) == 0, said
    warned = [line for line in said if text in line]
    assert [line[line.rindex("(") :] for line in warned] == [
        "([states.scan.config])",
        "([states.again.config])",
    ], said


@pytest.mark.parametrize("agents_md", ["", "## Setup command\n\n```sh\ntrue\n```\n"])
@pytest.mark.usefixtures("working_jail")
def test_a_writing_machine_warns_once_for_the_states_without_a_config_table(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, agents_md: str
) -> None:
    """A mode='run' machine repeated each warning per table-less state, naming its absent table."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path.parent))
    grant = f'[sandbox]\nextra_read_paths = ["{tmp_path.parent}"]\n'
    _operator(OPERATOR.partition("[sandbox]")[0] + grant)
    mfile = _write(tmp_path, RUN_STATE_AFTER_WAIT)
    if agents_md:
        _write(tmp_path, agents_md, name="AGENTS.md")
    for argv in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-qm", "machine"]):
        subprocess.run(["git", "-C", str(tmp_path), *argv], check=True)
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    assert run.run_machine(mfile, reporter, exit_on_wait=True, auto_approve=True) == 0, said
    warned = [line for line in said if "sandbox.extra_read_paths grants" in line]
    assert len(warned) == 1 and "[states." not in warned[0], said


@pytest.mark.usefixtures("working_jail")
def test_a_state_with_its_own_table_still_refuses_setup_under_ask(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A state whose own table narrows run_commands to ask refuses the inferred setup command."""
    monkeypatch.chdir(tmp_path)
    _operator(OPERATOR.partition("[sandbox]")[0] + '[sandbox]\nrun_commands = "allow"\n')
    own_table = RUN_STATE_AFTER_WAIT.replace(
        "[states.done]\n", '[states.check.config.sandbox]\nrun_commands = "ask"\n\n[states.done]\n'
    )
    mfile = _write(tmp_path, own_table)
    _write(tmp_path, "## Setup command\n\n```sh\ntrue\n```\n", name="AGENTS.md")
    for argv in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-qm", "machine"]):
        subprocess.run(["git", "-C", str(tmp_path), *argv], check=True)
    said: list[str] = []
    reporter = app_reporter.Reporter(out=said.append, err=said.append)
    assert run.run_machine(mfile, reporter, exit_on_wait=True) == 2, said
    assert any("state 'check' needs workspace setup" in line for line in said), said


@pytest.mark.usefixtures("working_jail")
def test_a_stubbed_jail_leaves_no_namespace_verdict_in_the_process() -> None:
    """A stubbed run leaves the real `jail.namespaces_work`'s process-wide cache empty."""
    _REAL_NAMESPACES_WORK.cache_clear()
    try:
        assert detect.probed_environment().userns_supported is True
        assert _REAL_NAMESPACES_WORK.cache_info().currsize == 0
    finally:
        _REAL_NAMESPACES_WORK.cache_clear()


# --- the refusal reaches the operator at check and at run ------------------------------------


def test_run_and_check_refuse_a_widening_before_anything_runs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    working_jail: list[kinds.JailPolicy],
) -> None:
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)
    _operator(OPERATOR.replace('extra_read_paths = ["/srv/inbox", "/opt/toolchain"]', ""))
    mfile = _write(tmp_path, MACHINE)
    assert entry.main(["machine", "check", str(mfile)]) == 1
    assert (
        '[states.scan.config] sets sandbox.extra_read_paths = ["/srv/inbox"]'
        in capsys.readouterr().err
    )
    reporter = mock.MagicMock()
    assert run.run_machine(mfile, reporter) == 2
    said = " ".join(str(c.args[0]) for c in reporter.refuse.call_args_list)
    assert '[states.scan.config] sets sandbox.extra_read_paths = ["/srv/inbox"]' in said
    assert working_jail == []


def test_check_and_run_report_every_tables_widening(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One check lists each widening under the table that sets it, one line each."""
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)
    _operator(OPERATOR.partition("[sandbox]")[0])
    mfile = _write(
        tmp_path,
        MACHINE.replace("[config.sandbox]\n", "[config.sandbox]\nprotect_git = 'off'\n")
        + "\n[states.store.config.sandbox]\nprotect_git = 'off'\n",
    )
    expected = [
        'the machine\'s [config] sets sandbox.protect_git = "off",',
        '[states.scan.config] sets sandbox.extra_read_paths = ["/srv/inbox"],',
        # `store` sets the key itself; `scan` and `judge` only carry the machine's value.
        '[states.store.config] sets sandbox.protect_git = "off",',
        '[states.judge.config] sets sandbox.extra_write_paths = ["/srv/outbox"],',
    ]
    assert entry.main(["machine", "check", str(mfile)]) == 1
    bullets = [line for line in capsys.readouterr().err.splitlines() if line.startswith("  - ")]
    assert [b.removeprefix("  - ").partition(" wider")[0] for b in bullets] == expected
    reporter = mock.MagicMock()
    assert run.run_machine(mfile, reporter) == 2
    refused = [str(c.args[0]).partition(" wider")[0] for c in reporter.refuse.call_args_list]
    assert refused == expected


def test_check_prints_each_sandbox_overlay(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agent6.ui.cli import entry

    monkeypatch.chdir(tmp_path)
    _operator()
    assert entry.main(["machine", "check", str(_write(tmp_path, MACHINE))]) == 0
    out = capsys.readouterr().out
    assert (
        "[config] sets the sandbox of every state: extra_read_paths = [], extra_write_paths = []"
        in out
    )
    assert "[states.scan] sets its own sandbox: extra_read_paths = ['/srv/inbox']" in out
    assert "[states.judge] sets its own sandbox: extra_write_paths = ['/srv/outbox']" in out


def test_a_state_this_host_cannot_honor_refuses_by_name(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each state's config passes the host checks a plain run's does, at startup."""
    monkeypatch.chdir(tmp_path)
    _operator()
    partial = dataclasses.replace(detect.probed_environment(), userns_supported=False)
    if partial.detected_isolation != "partial":
        pytest.skip("this host cannot stand in for a partial one")
    monkeypatch.setattr(detect, "probed_environment", lambda: partial)
    mfile = _write(tmp_path, MACHINE + '\n[states.store.config.sandbox]\nnetwork = "session"\n')
    reporter = mock.MagicMock()
    assert run.run_machine(mfile, reporter) == 2
    said = " ".join(str(c.args[0]) for c in reporter.refuse.call_args_list)
    assert said.startswith(
        "[states.store.config]: sandbox.network = 'session' requires sandbox.isolation = 'full'"
    )


def test_resolve_configs_keeps_the_resolved_isolation_per_state(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _operator()
    env = detect.probed_environment()
    configs = state_configs.resolve_configs(
        semantics.load_machine(_write(tmp_path, MACHINE)), tmp_path, env
    )
    expected = detect.resolve_isolation("auto", env)
    assert {s.isolation for s in configs.states.values()} == {expected}
    assert isinstance(configs.states["scan"], state_configs.StateConfig)
