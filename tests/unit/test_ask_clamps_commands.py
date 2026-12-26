# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""An `ask` or a `plan` runs a command unasked only where its jail holds the workspace read-only."""

from __future__ import annotations

import pathlib
import time
from typing import Any, Literal
from unittest import mock

import pytest

from agent6 import kinds
from agent6.app import preflight
from agent6.app import run as run_mod
from agent6.app.session import runtime as session_runtime
from agent6.app.session import setup as session_setup
from agent6.config import model as config_model
from agent6.sandbox import jail_launcher
from agent6.tools import policy as tools_policy
from agent6.tools import target_policy
from tests import child_env


def _cfg(run_commands: str) -> config_model.Config:
    return config_model.Config.model_validate({"sandbox": {"run_commands": run_commands}})


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, pathlib.Path]]:
    """End each start where it selects its level; hold the word and the checkout it got there."""
    reached: list[tuple[str, pathlib.Path]] = []

    def capture(cfg: config_model.Config, *, cwd: pathlib.Path, **_kw: object) -> str:
        reached.append((cfg.sandbox.run_commands, cwd))
        raise preflight.SessionRefusedError(2)

    monkeypatch.setattr(session_runtime, "select_isolation", capture)
    return reached


def _level(monkeypatch: pytest.MonkeyPatch, level: kinds.IsolationLevel | None) -> None:
    """Set the level a start resolves to on this host, before it selects one."""

    def resolved(requested: str) -> kinds.IsolationLevel | None:
        return "none" if requested in ("none", "container") else level

    monkeypatch.setattr(tools_policy, "startup_isolation", resolved)


def _start(cfg: config_model.Config, mode: Literal["run", "plan", "ask"], **kwargs: Any) -> int:
    return run_mod.run_task(
        cfg, "q", started_at=time.time(), frontend=mock.MagicMock(), mode=mode, **kwargs
    )


@pytest.mark.parametrize("word", ["allow", "auto"])
def test_auto_approval_becomes_a_prompt_in_ask(word: str) -> None:
    """The clamp turns a standing `allow`, and an `auto`, into a prompt.

    An ask is a question with the operator sitting there; `run_commands = "allow"` could run the
    command it was asked to write.
    """
    assert _cfg(word).with_run_commands_clamped().sandbox.run_commands == "ask"


@pytest.mark.parametrize("setting", ["ask", "deny"])
def test_the_clamp_only_ever_tightens(setting: str) -> None:
    """`deny` stays refused: a run may narrow a boundary the operator set, never widen one."""
    assert _cfg(setting).with_run_commands_clamped().sandbox.run_commands == setting


def test_the_clamp_leaves_the_rest_of_the_config_alone() -> None:
    cfg = config_model.Config.model_validate(
        {
            "sandbox": {"run_commands": "allow", "protect_git": "on"},
            "agent6": {"preset": "no_review"},
        }
    )
    clamped = cfg.with_run_commands_clamped()
    assert clamped.sandbox.protect_git == "on"
    assert clamped.agent6.preset == "no_review"
    assert cfg.sandbox.run_commands == "allow"  # the operator's config is untouched


@pytest.mark.parametrize(
    ("level", "mode", "expected"),
    [
        ("partial", "ask", "ask"),
        ("partial", "plan", "ask"),
        ("none", "ask", "ask"),
        (None, "ask", "ask"),
        ("full", "ask", "allow"),
        ("full", "plan", "allow"),
        ("partial", "run", "allow"),
        ("full", "run", "allow"),
    ],
)
def test_the_lifecycle_decides_the_clamp_before_anything_reads_the_knob(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    seen: list[tuple[str, pathlib.Path]],
    level: kinds.IsolationLevel | None,
    mode: Literal["run", "plan", "ask"],
    expected: str,
) -> None:
    """An ask or a plan clamps where commands can write the workspace, and nowhere else.

    The session is built from the config the clamp left, so every reader of the knob agrees.
    """
    _level(monkeypatch, level)
    monkeypatch.chdir(tmp_path)
    _start(_cfg("allow"), mode)
    assert [word for word, _cwd in seen] == [expected]


def test_no_commands_pins_the_knob_shut() -> None:
    """--no-commands is the symmetric flag to --auto-approve: one knob, two per-invocation pins."""
    for start in ("allow", "ask", "auto", "deny"):
        cfg = config_model.Config.model_validate({"sandbox": {"run_commands": start}})
        assert cfg.with_sandbox_overrides(no_commands=True).sandbox.run_commands == "deny"


def test_tightening_needs_no_permission_but_widening_does() -> None:
    """Tightening needs no permission but widening does.

    --auto-approve never resurrects a withheld "deny"; --no-commands always may tighten.
    """
    withheld = config_model.Config.model_validate({"sandbox": {"run_commands": "deny"}})
    assert withheld.with_sandbox_overrides(auto_approve=True).sandbox.run_commands == "deny"
    asked = config_model.Config.model_validate({"sandbox": {"run_commands": "ask"}})
    assert asked.with_sandbox_overrides(auto_approve=True).sandbox.run_commands == "allow"


@pytest.mark.parametrize("level", ["partial", "full"])
def test_an_explicit_auto_approve_survives_the_ask_clamp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    seen: list[tuple[str, pathlib.Path]],
    level: kinds.IsolationLevel,
) -> None:
    """An explicit --auto-approve survives the ask clamp.

    The clamp stops an ask inheriting a standing `run_commands = "allow"`; the flag typed on this
    invocation is the most specific layer and unreachable by the LLM.
    """
    _level(monkeypatch, level)
    monkeypatch.chdir(tmp_path)
    _start(_cfg("ask"), "ask", sandbox_overrides=session_setup.SandboxOverrides(auto_approve=True))
    assert [word for word, _cwd in seen] == ["allow"], "the operator's own flag was undone"


@pytest.mark.parametrize(("level", "lifted"), [("full", True), ("partial", False)])
def test_a_start_in_its_own_worktree_lifts_the_clamp_only_where_its_jail_protects_the_worktree(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    seen: list[tuple[str, pathlib.Path]],
    level: kinds.IsolationLevel,
    lifted: bool,
) -> None:
    """The clamp is decided before the worktree exists; its level is selected in the worktree.

    Both read `workspace_protected`, so the word that reaches the worktree's jail is unclamped
    exactly where that jail binds the worktree read-only. A plan stands for both modes: an ask
    gets a worktree of its own only as a `/review`, by the same two steps.
    """
    mode: Literal["plan"] = "plan"
    _level(monkeypatch, level)
    repo = tmp_path / "repo"
    child_env.init_repo(repo)
    monkeypatch.chdir(repo)
    cfg = config_model.Config.model_validate(
        {"git": {"worktree": {"base_dir": str(tmp_path / "trees"), "setup_command": []}}}
    )
    _start(cfg, mode, worktree=True, cwd=repo)
    ((word, worktree),) = seen
    assert worktree != repo and worktree.is_relative_to(tmp_path / "trees")
    assert word == ("auto" if lifted else "ask")
    session = session_setup.session_config(cfg, mode)
    assert target_policy.workspace_protected(session, level, mode) is lifted
    # The jail of that session, at the level the worktree selected.
    asked: list[tuple[pathlib.Path, ...]] = []

    def policy_of(*_args: object, **kwargs: Any) -> kinds.JailPolicy:
        asked.append(kwargs["extra_protect_paths"])
        raise jail_launcher.JailUnavailableError("stopped once the policy's paths are known")

    monkeypatch.setattr(tools_policy, "jail_policy", policy_of)
    with pytest.raises(jail_launcher.JailUnavailableError):
        session_runtime.prepare_local_execution(session, worktree, level, mode=mode)
    assert asked == [(worktree.resolve(),) if lifted else ()]


def test_a_level_that_changes_between_the_clamp_and_the_jail_fails_the_start(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clamp lifted for `full` meets a jail at `partial`: the guard refuses to run unasked."""
    _level(monkeypatch, "full")
    lifted = session_setup.session_config(_cfg("allow"), "ask")
    assert lifted.sandbox.run_commands == "allow"
    policy = kinds.JailPolicy(cwd=tmp_path, argv=(), isolation="partial")
    with pytest.raises(jail_launcher.JailUnavailableError, match="No command ran"):
        session_runtime.require_read_only_workspace(
            lifted, "ask", "partial", policy, tmp_path, auto_approved=False
        )
