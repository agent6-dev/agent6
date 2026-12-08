# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""What a process agent6 spawns outside the jail inherits.

One owner for the notify hooks and the MCP servers, so a provider key reaches neither.
"""

from __future__ import annotations

import pathlib
import subprocess

import pytest

from agent6 import child_env
from agent6.config import model as config_model
from agent6.sandbox import jail
from agent6.tools import policy as tools_policy


def test_a_provider_key_never_reaches_a_spawned_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider key never reaches a spawned child; an MCP server may log or forward its env."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret")
    monkeypatch.setenv("PATH", "/usr/bin")

    env = child_env.curated_env()

    assert env["PATH"] == "/usr/bin"
    assert not [k for k in env if "API_KEY" in k or "TOKEN" in k]


def test_a_server_gets_exactly_the_variables_it_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server gets exactly the variables it names, and nobody writes a provider key down."""
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")

    env = child_env.curated_env(passthrough=("GITHUB_TOKEN",))

    assert env["GITHUB_TOKEN"] == "ghp-x"
    assert "ANTHROPIC_API_KEY" not in env


def test_a_name_that_is_not_set_is_simply_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty string would read as "configured but blank" to a server."""
    monkeypatch.delenv("NOT_SET_ANYWHERE", raising=False)
    assert "NOT_SET_ANYWHERE" not in child_env.curated_env(passthrough=("NOT_SET_ANYWHERE",))


def test_the_callers_facts_win_over_the_inherited_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT6_SESSION_ID", "stale")
    assert (
        child_env.curated_env(extra={"AGENT6_SESSION_ID": "fresh"})["AGENT6_SESSION_ID"] == "fresh"
    )


def test_an_unconfined_child_never_inherits_the_web_secret() -> None:
    """`AGENT6_WEB_SECRET` signs a browser in to `agent6 web`; a command the model runs gets none.

    Under `isolation = "none"` a command inherits the environment minus the provider keys;
    unless dropped with them, the secret would ride along.
    """
    from agent6 import child_env

    kept = child_env.without_provider_keys({"AGENT6_WEB_SECRET": "six-words-here", "PATH": "/bin"})

    assert kept == {"PATH": "/bin"}


_GIT_LOCATION = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_PREFIX",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_GRAFT_FILE",
    "GIT_SHALLOW_FILE",
    "GIT_NAMESPACE",
)


def test_an_unjailed_command_inherits_no_git_repository_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Started by a git hook, agent6 passed `GIT_DIR` on: a command's git used that repository.

    git's config variables stay, the operator sets them on purpose, and a value the policy sets
    itself stays.
    """
    for name in _GIT_LOCATION:
        monkeypatch.setenv(name, "/elsewhere")
    config = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "a.b", "GIT_CONFIG_PARAMETERS": "'c.d'"}
    for name, value in config.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("UNJAILED_KEY", "secret")
    monkeypatch.setenv(child_env.WEB_SECRET_ENV, "six-words-here")
    monkeypatch.setattr("agent6.child_env._provider_key_env", {"UNJAILED_KEY"})

    env = child_env.unjailed_env({"GIT_DIR": "/the/policy/own", "LANG": "C"})

    assert not set(_GIT_LOCATION[1:]) & set(env)
    assert env["GIT_DIR"] == "/the/policy/own" and env["LANG"] == "C"
    assert {k: env[k] for k in config} == config
    assert "UNJAILED_KEY" not in env and child_env.WEB_SECRET_ENV not in env


def test_a_command_with_no_jail_runs_git_on_its_own_checkout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `none`, `GIT_DIR` and `GIT_INDEX_FILE` from a git hook sent `git add` elsewhere."""
    repo, other = tmp_path / "repo", tmp_path / "other"
    for each in (repo, other):
        subprocess.run(["git", "init", "-q", str(each)], check=True)
    (repo / "f.txt").write_text("f\n", encoding="utf-8")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))
    cfg = config_model.Config.model_validate({"sandbox": {"isolation": "none"}})
    script = "git rev-parse --git-dir && git add f.txt"
    policy = tools_policy.jail_policy(repo, cfg, "none", ("sh", "-c", script))
    result = jail.run_in_jail(policy)
    assert (result.returncode, result.stdout) == (0, ".git\n"), result.stderr
    monkeypatch.delenv("GIT_DIR")
    monkeypatch.delenv("GIT_INDEX_FILE")

    def staged(checkout: pathlib.Path) -> str:
        argv = ["git", "-C", str(checkout), "ls-files", "--cached"]
        return subprocess.run(argv, check=True, capture_output=True, text=True).stdout

    assert (staged(repo), staged(other)) == ("f.txt\n", "")
